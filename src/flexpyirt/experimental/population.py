r"""Consensus of hierarchical item populations across calibration periods (experimental).

DESIGN.md §49.7–§49.10. Periods of an item bank, each calibrated with the hierarchical prior
:math:`(\log a_j,b_j)\sim N_2(\mathbf B^\top\mathbf x_j,\boldsymbol\Sigma)` of
``gibbs_logistic_2pl(..., item_covariates=)`` (or the probit sampler), are linked to one scale
and combined as Jewsbury, Nydick, Liao & Chen (2026) propose: the coefficients by a product of
Gaussian summaries with each period's prior removed and one prior kept, the covariance by a
weighted Fréchet mean in log-Cholesky coordinates (Lin, 2019), and then the items by
a Gaussian combination with the period populations as the priors to remove and the consensus
population as the prior to keep.

.. warning::
   Experimental: the API may change without a deprecation period. There is no external reference
   implementation; the checks are those of DESIGN.md §49.11.
"""

from __future__ import annotations

import warnings
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from flexpyirt.errors import SpecificationError
from flexpyirt.experimental import _consensus
from flexpyirt.experimental._warnings import ExperimentalWarning
from flexpyirt.experimental.consensus import PeriodLinks
from flexpyirt.experimental.gibbs import GibbsResult

__all__ = [
    "ConsensusPopulation",
    "coefficient_prior",
    "consensus_population",
    "gaussian_summary",
    "item_coordinates",
    "link_items",
    "link_population",
    "log_cholesky_mean",
    "population_from_items",
]

_MIN_DRAWS_PER_DIMENSION = 10
"""Fewest draws per coordinate for a Gaussian summary (DESIGN.md §49.10)."""


def item_coordinates(a: ArrayLike, d: ArrayLike) -> NDArray[np.float64]:
    r"""Map slopes and intercepts to the coordinates :math:`(\log a_j,b_j)`, :math:`b_j=-d_j/a_j`.

    Parameters
    ----------
    a, d : array_like
        Slopes (positive) and intercepts of the same shape, for example the draws
        ``GibbsResult.a`` and ``GibbsResult.d`` of shape (n_chains, n_draws, n_items).

    Returns
    -------
    numpy.ndarray
        Shape ``a.shape + (2,)``: the last axis is (:math:`\log a`, :math:`b`).
    """
    a_arr = np.asarray(a, dtype=float)
    d_arr = np.asarray(d, dtype=float)
    if a_arr.shape != d_arr.shape:
        raise SpecificationError(
            f"a and d must have the same shape; got {a_arr.shape}, {d_arr.shape}"
        )
    if np.any(a_arr <= 0):
        raise SpecificationError("the slopes must be positive")
    return np.stack([np.log(a_arr), -d_arr / a_arr], axis=-1)


def _link_constants(scale: ArrayLike, shift: ArrayLike) -> tuple[NDArray[np.float64], ...]:
    scale_arr = np.asarray(scale, dtype=float)
    shift_arr = np.asarray(shift, dtype=float)
    if np.any(~np.isfinite(scale_arr)) or np.any(scale_arr <= 0):
        raise SpecificationError("the link scale A must be finite and positive")
    if np.any(~np.isfinite(shift_arr)):
        raise SpecificationError("the link shift B must be finite")
    return scale_arr, shift_arr


def link_items(xi: ArrayLike, *, scale: ArrayLike, shift: ArrayLike) -> NDArray[np.float64]:
    r"""Move item coordinates :math:`(\log a,b)` to the scale :math:`\theta^*=A\theta+B`.

    :math:`\log a^*=\log a-\log A` and :math:`b^*=Ab+B` (DESIGN.md §49.7), the linear
    transformation of item parameters (Kolen & Brennan, 2014, §6.2) in log-slope coordinates.

    Parameters
    ----------
    xi : array_like, shape (..., 2)
        Item coordinates, for example (n_chains, n_draws, n_items, 2) from
        :func:`item_coordinates`.
    scale, shift : array_like
        :math:`A>0` and :math:`B`: scalars (one link) or arrays that broadcast against
        ``xi.shape[:-1]`` with trailing axes added, for example one value per draw of shape
        (n_chains, n_draws).

    Returns
    -------
    numpy.ndarray
        The linked coordinates, shape of ``xi``.
    """
    xi_arr = np.asarray(xi, dtype=float)
    if xi_arr.shape[-1:] != (2,):
        raise SpecificationError(f"xi must have a last axis of length 2; got {xi_arr.shape}")
    a_link, b_link = _link_constants(scale, shift)
    lead = xi_arr.ndim - 1
    a_link = a_link.reshape(a_link.shape + (1,) * (lead - a_link.ndim))
    b_link = b_link.reshape(b_link.shape + (1,) * (lead - b_link.ndim))
    return np.stack([xi_arr[..., 0] - np.log(a_link), a_link * xi_arr[..., 1] + b_link], axis=-1)


def _constant_vector(n_features: int, constant: ArrayLike | None) -> NDArray[np.float64]:
    if constant is None:
        c = np.zeros(n_features)
        c[0] = 1.0
        return c
    c = np.asarray(constant, dtype=float)
    if c.shape != (n_features,):
        raise SpecificationError(f"constant must have shape ({n_features},); got {c.shape}")
    return c


def link_population(
    coefficients: ArrayLike,
    item_covariance: ArrayLike,
    *,
    scale: ArrayLike,
    shift: ArrayLike,
    constant: ArrayLike | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Move the item population :math:`N(\mathbf B^\top\mathbf x,\boldsymbol\Sigma)` to a scale.

    With :math:`\theta^*=A\theta+B` and :math:`\mathbf X\mathbf c=\mathbf 1` (DESIGN.md §49.7):

    .. math::
       \mathbf B^*_{\cdot1}=\mathbf B_{\cdot1}-(\log A)\mathbf c,\quad
       \mathbf B^*_{\cdot2}=A\mathbf B_{\cdot2}+B\mathbf c,\quad
       \boldsymbol\Sigma^*=\mathbf D\boldsymbol\Sigma\mathbf D,\ \mathbf D=\operatorname{diag}(1,A),

    exactly the population of the items linked by :func:`link_items` (the population link of
    Jewsbury, Nydick, Liao & Chen, 2026).

    Parameters
    ----------
    coefficients : array_like, shape (..., n_covariates, 2)
        :math:`\mathbf B` (draws), columns (:math:`\log a`, :math:`b`), as
        ``GibbsResult.coefficients``.
    item_covariance : array_like, shape (..., 2, 2)
        :math:`\boldsymbol\Sigma` (draws), as ``GibbsResult.item_covariance``.
    scale, shift : array_like
        :math:`A>0` and :math:`B`, scalars or one value per draw (shape
        ``coefficients.shape[:-2]``).
    constant : array_like, optional, shape (n_covariates,)
        :math:`\mathbf c` with :math:`\mathbf X\mathbf c=\mathbf 1`; defaults to the first unit
        vector, right when the first covariate is the intercept (``intercept=True``).

    Returns
    -------
    coefficients, item_covariance : numpy.ndarray
        The linked :math:`\mathbf B^*` and :math:`\boldsymbol\Sigma^*`, shapes of the inputs.
    """
    coef = np.asarray(coefficients, dtype=float)
    cov = np.asarray(item_covariance, dtype=float)
    if coef.ndim < 2 or coef.shape[-1] != 2:
        raise SpecificationError(f"coefficients must have shape (..., p, 2); got {coef.shape}")
    if cov.shape[-2:] != (2, 2) or cov.shape[:-2] != coef.shape[:-2]:
        raise SpecificationError(
            f"item_covariance must have shape {(*coef.shape[:-2], 2, 2)}; got {cov.shape}"
        )
    c = _constant_vector(coef.shape[-2], constant)
    a_link, b_link = _link_constants(scale, shift)
    lead = coef.ndim - 2
    a_link = np.broadcast_to(
        a_link.reshape(a_link.shape + (1,) * (lead - a_link.ndim)), coef.shape[:-2]
    )
    b_link = np.broadcast_to(
        b_link.reshape(b_link.shape + (1,) * (lead - b_link.ndim)), coef.shape[:-2]
    )
    new_coef = np.empty_like(coef)
    new_coef[..., 0] = coef[..., 0] - np.log(a_link)[..., None] * c
    new_coef[..., 1] = a_link[..., None] * coef[..., 1] + b_link[..., None] * c
    diag = np.stack([np.ones_like(a_link), a_link], axis=-1)
    new_cov = cov * diag[..., :, None] * diag[..., None, :]
    return new_coef, new_cov


def coefficient_prior(
    n_covariates: int,
    *,
    coefficient_sd: float,
    scale: float = 1.0,
    shift: float = 0.0,
    constant: ArrayLike | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Return the coefficient prior :math:`N(\mathbf 0,\tau^{-1}\mathbf I)` on a linked scale.

    :func:`link_population` maps :math:`\operatorname{vec}\mathbf B` affinely,
    :math:`\operatorname{vec}\mathbf B^*=\mathbf T\operatorname{vec}\mathbf B+\mathbf t` with
    :math:`\mathbf T=\operatorname{diag}(\mathbf I_p,A\mathbf I_p)` and
    :math:`\mathbf t=(-(\log A)\mathbf c,\,B\mathbf c)`, so the prior becomes
    :math:`N(\mathbf t,\tau^{-1}\mathbf T\mathbf T^\top)` (DESIGN.md §49.8): the prior a period was
    fitted with, on the common scale, as Jewsbury et al. (2026) remove it. ``vec`` stacks the
    columns, the :math:`\log a` coefficients first.

    Returns
    -------
    mean : numpy.ndarray, shape (2 * n_covariates,)
    precision : numpy.ndarray, shape (2 * n_covariates, 2 * n_covariates)
    """
    if coefficient_sd <= 0:
        raise SpecificationError(f"coefficient_sd must be positive; got {coefficient_sd!r}")
    a_link, b_link = (float(v) for v in _link_constants(scale, shift))
    c = _constant_vector(n_covariates, constant)
    mean = np.concatenate([-np.log(a_link) * c, b_link * c])
    tau = 1.0 / coefficient_sd**2
    precision = np.diag(
        np.concatenate([np.full(n_covariates, tau), np.full(n_covariates, tau / a_link**2)])
    )
    return mean, precision


def gaussian_summary(draws: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Mean and precision (inverse sample covariance) of draws along the first axis.

    DESIGN.md §49.10: the sample mean and the inverse of the sample covariance (``ddof=1``), no
    shrinkage. Needs at least 10 draws per coordinate.

    Parameters
    ----------
    draws : array_like, shape (n_draws, ..., k)
        Draws pooled over chains (reshape (n_chains, n_draws, ...) to (n_chains * n_draws, ...)).

    Returns
    -------
    mean : numpy.ndarray, shape (..., k)
    precision : numpy.ndarray, shape (..., k, k)
    """
    x = np.asarray(draws, dtype=float)
    if x.ndim < 2:
        raise SpecificationError(f"draws must have shape (n_draws, ..., k); got {x.shape}")
    n, k = x.shape[0], x.shape[-1]
    if n < _MIN_DRAWS_PER_DIMENSION * k:
        raise SpecificationError(
            f"a Gaussian summary of {k} coordinates needs at least "
            f"{_MIN_DRAWS_PER_DIMENSION * k} draws; got {n}"
        )
    mean = x.mean(axis=0)
    centred = x - mean
    cov = np.einsum("n...i,n...j->...ij", centred, centred) / (n - 1)
    return mean, np.linalg.inv(cov)


def _check_spd(matrices: NDArray[np.float64], name: str) -> None:
    if matrices.shape[-1] != matrices.shape[-2]:
        raise SpecificationError(f"{name} must hold square matrices; got {matrices.shape}")
    if not np.allclose(matrices, np.swapaxes(matrices, -1, -2), rtol=1e-10, atol=1e-12):
        raise SpecificationError(f"{name} must be symmetric")
    if np.any(np.linalg.eigvalsh(matrices) <= 0):
        raise SpecificationError(f"{name} must be positive definite")


def log_cholesky_mean(matrices: ArrayLike, weights: ArrayLike | None = None) -> NDArray[np.float64]:
    r"""Weighted Fréchet mean of SPD matrices under the log-Cholesky metric (Lin, 2019).

    With :math:`\boldsymbol\Sigma_m=\mathbf L_m\mathbf L_m^\top` and weights :math:`w_m` summing
    to 1,

    .. math::
       \mathbf L^*=\sum_mw_m\lfloor\mathbf L_m\rfloor+\exp\Big(\sum_mw_m\log\mathbb D(\mathbf L_m)
       \Big),\qquad\boldsymbol\Sigma^*=\mathbf L^*\mathbf L^{*\top},

    the minimiser of :math:`\sum_mw_md^2(\boldsymbol\Sigma,\boldsymbol\Sigma_m)` with
    :math:`d^2=\lVert\lfloor\mathbf L_1\rfloor-\lfloor\mathbf L_2\rfloor\rVert_F^2+
    \lVert\log\mathbb D(\mathbf L_1)-\log\mathbb D(\mathbf L_2)\rVert_F^2` (strictly lower part
    :math:`\lfloor\cdot\rfloor`, diagonal :math:`\mathbb D`; DESIGN.md §49.8). The result depends
    on the order of the coordinates.

    Parameters
    ----------
    matrices : array_like, shape (M, k, k)
        Symmetric positive definite matrices.
    weights : array_like, optional, shape (M,)
        Non-negative weights, not all 0 (normalised here); equal weights by default.

    Returns
    -------
    numpy.ndarray, shape (k, k)
    """
    mats = np.asarray(matrices, dtype=float)
    if mats.ndim != 3:
        raise SpecificationError(f"matrices must have shape (M, k, k); got {mats.shape}")
    _check_spd(mats, "matrices")
    if weights is None:
        w = np.full(mats.shape[0], 1.0 / mats.shape[0])
    else:
        w = np.asarray(weights, dtype=float)
        if w.shape != (mats.shape[0],) or np.any(~np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0:
            raise SpecificationError(
                "weights must be finite, non-negative, not all 0, one per matrix"
            )
        w = w / w.sum()
    chol = np.linalg.cholesky(mats)
    k = mats.shape[-1]
    lower = np.tril(np.ones((k, k), dtype=bool), -1)
    mean_lower = np.einsum("m,mij->ij", w, np.where(lower, chol, 0.0))
    mean_log_diag = np.einsum("m,mi->i", w, np.log(np.diagonal(chol, axis1=1, axis2=2)))
    chol_mean = mean_lower + np.diag(np.exp(mean_log_diag))
    result: NDArray[np.float64] = chol_mean @ chol_mean.T
    return result


def _combine_gaussian(
    means: ArrayLike,
    precisions: ArrayLike,
    prior_means: ArrayLike,
    prior_precisions: ArrayLike,
    *,
    prior_mean: ArrayLike,
    prior_precision: ArrayLike,
    present: ArrayLike | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Combine Gaussian posterior summaries of periods, each period's prior removed, one kept.

    Broadcasts and validates the inputs, then calls stage 2's
    :func:`flexpyirt.experimental._consensus.combine_gaussian` (DESIGN.md §47.17, §49.9). Unlike
    that function, which falls back to the kept prior with a flag, it raises where the result is
    not positive definite.

    For each item :math:`j` (DESIGN.md §49.9),

    .. math::
       \boldsymbol\Lambda_{c,j}=\sum_{m\ni j}(\boldsymbol\Lambda_{mj}-\boldsymbol\Omega_{mj})+
       \boldsymbol\Omega_{*j},\quad
       \boldsymbol\mu_{c,j}=\boldsymbol\Lambda_{c,j}^{-1}\Big(\sum_{m\ni j}(\boldsymbol\Lambda_{mj}
       \boldsymbol\mu_{mj}-\boldsymbol\Omega_{mj}\mathbf m_{mj})+\boldsymbol\Omega_{*j}
       \mathbf m_{*j}\Big).

    If each period's posterior is its likelihood times its prior and all are Gaussian, this is
    the posterior of all periods' data under the kept prior (Jewsbury et al., 2026). A fixed prior
    common to every period (:math:`\boldsymbol\Omega_{mj}=\boldsymbol\Omega_{*j}=
    \boldsymbol\Omega`, :math:`\mathbf m_{mj}=\mathbf m_{*j}`) gives
    :math:`\boldsymbol\Lambda_c=\sum_m\boldsymbol\Lambda_m-(M-1)\boldsymbol\Omega`. The function
    does not know the coordinates; summaries and priors must use the same ones.

    Parameters
    ----------
    means : array_like, shape (M, J, k)
        :math:`\boldsymbol\mu_{mj}` (any value, NaN included, where the item is absent).
    precisions : array_like, shape (M, J, k, k)
        :math:`\boldsymbol\Lambda_{mj}`.
    prior_means : array_like, shape (M, J, k) or (M, k)
        :math:`\mathbf m_{mj}`, the priors the periods were fitted with (on the common scale).
    prior_precisions : array_like, shape (M, J, k, k) or (M, k, k)
        :math:`\boldsymbol\Omega_{mj}`.
    prior_mean : array_like, shape (J, k) or (k,)
        :math:`\mathbf m_{*j}`, the prior kept once.
    prior_precision : array_like, shape (J, k, k) or (k, k)
        :math:`\boldsymbol\Omega_{*j}`.
    present : array_like of bool, optional, shape (M, J)
        Which items each period calibrated; all by default.

    Returns
    -------
    mean : numpy.ndarray, shape (J, k)
    precision : numpy.ndarray, shape (J, k, k)

    Raises
    ------
    SpecificationError
        Shapes that do not match, or a combined precision that is not positive definite (Monte
        Carlo noise or non-Gaussian period posteriors can cause it).
    """
    mu = np.asarray(means, dtype=float)
    lam = np.asarray(precisions, dtype=float)
    if mu.ndim != 3:
        raise SpecificationError(f"means must have shape (M, J, k); got {mu.shape}")
    n_periods, n_items, k = mu.shape
    if lam.shape != (n_periods, n_items, k, k):
        raise SpecificationError(
            f"precisions must have shape {(n_periods, n_items, k, k)}; got {lam.shape}"
        )
    pm = np.asarray(prior_means, dtype=float)
    if pm.shape == (n_periods, k):
        pm = np.broadcast_to(pm[:, None, :], mu.shape)
    pp = np.asarray(prior_precisions, dtype=float)
    if pp.shape == (n_periods, k, k):
        pp = np.broadcast_to(pp[:, None], lam.shape)
    km = np.asarray(prior_mean, dtype=float)
    if km.shape == (k,):
        km = np.broadcast_to(km, (n_items, k))
    kp = np.asarray(prior_precision, dtype=float)
    if kp.shape == (k, k):
        kp = np.broadcast_to(kp, (n_items, k, k))
    for name, arr, shape in (
        ("prior_means", pm, mu.shape),
        ("prior_precisions", pp, lam.shape),
        ("prior_mean", km, (n_items, k)),
        ("prior_precision", kp, (n_items, k, k)),
    ):
        if arr.shape != shape:
            raise SpecificationError(f"{name} must have shape {shape}; got {arr.shape}")
    if present is None:
        here = np.ones((n_periods, n_items), dtype=bool)
    else:
        here = np.asarray(present, dtype=bool)
        if here.shape != (n_periods, n_items):
            raise SpecificationError(
                f"present must have shape {(n_periods, n_items)}; got {here.shape}"
            )
    mean, precision, positive_definite = _consensus.combine_gaussian(
        jnp.asarray(mu, dtype=float),
        jnp.asarray(lam, dtype=float),
        jnp.asarray(pm, dtype=float),
        jnp.asarray(pp, dtype=float),
        jnp.asarray(km, dtype=float),
        jnp.asarray(kp, dtype=float),
        jnp.asarray(here),
    )
    bad = np.flatnonzero(~np.asarray(positive_definite))
    if bad.size:
        raise SpecificationError(
            f"the combined precision is not positive definite for item(s) {bad.tolist()}; the "
            "period summaries are too noisy or too far from Gaussian for this combination"
        )
    return np.asarray(mean), np.asarray(precision)


def population_from_items(
    likelihood_shift: ArrayLike,
    likelihood_precision: ArrayLike,
    covariates: ArrayLike,
    *,
    coefficient_sd: float,
    covariance_df: float,
    covariance_scale: ArrayLike,
    n_iter: int = 4000,
    n_burn: int | None = None,
    seed: int = 0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Posterior draws of :math:`(\mathbf B,\boldsymbol\Sigma)` from Gaussian item likelihoods.

    The normal–normal hierarchical model (DESIGN.md §49.13) with each item's likelihood summarised
    by a Gaussian in canonical form, :math:`\exp(\mathbf h_j^\top\boldsymbol\xi_j-\tfrac12
    \boldsymbol\xi_j^\top\mathbf K_j\boldsymbol\xi_j)`, and the prior of
    ``gibbs_*_2pl(..., item_covariates=)``: :math:`\boldsymbol\xi_j\sim N(\mathbf B^\top
    \mathbf x_j,\boldsymbol\Sigma)`, :math:`\operatorname{vec}\mathbf B\sim N(\mathbf 0,
    \tau^{-1}\mathbf I)`, :math:`\boldsymbol\Sigma\sim\mathcal{IW}(\nu_0,\boldsymbol\Psi_0)`.
    A Gibbs sampler in NumPy: :math:`\boldsymbol\xi_j\mid\cdot\sim N((\mathbf K_j+
    \boldsymbol\Omega)^{-1}(\mathbf h_j+\boldsymbol\Omega\mathbf B^\top\mathbf x_j),
    (\mathbf K_j+\boldsymbol\Omega)^{-1})`, then :math:`\mathbf B` and :math:`\boldsymbol\Sigma`
    from the conditionals of DESIGN.md §49.4 (the conjugate Gibbs sampler of the hierarchical
    multivariate regression; Gelman et al., 2013, ch. 15). Each item enters once,
    however many periods calibrated it.

    Parameters
    ----------
    likelihood_shift, likelihood_precision : array_like, shapes (J, 2) and (J, 2, 2)
        :math:`\mathbf h_j` and :math:`\mathbf K_j` (positive definite).
    covariates : array_like, shape (J, p)
    coefficient_sd, covariance_df, covariance_scale
        :math:`\tau^{-1/2}`, :math:`\nu_0` and :math:`\boldsymbol\Psi_0` (2, 2).
    n_iter, n_burn : int
        Kept iterations (at least 1) and the discarded ones before them (non-negative; default
        ``n_iter // 4``).
    seed : int
        Seed of NumPy's generator.

    Returns
    -------
    coefficients : numpy.ndarray, shape (n_iter, p, 2)
    item_covariance : numpy.ndarray, shape (n_iter, 2, 2)
    """
    h = np.asarray(likelihood_shift, dtype=float)
    k_lik = np.asarray(likelihood_precision, dtype=float)
    x = np.asarray(covariates, dtype=float)
    n_items, n_features = x.shape
    if h.shape != (n_items, 2) or k_lik.shape != (n_items, 2, 2):
        raise SpecificationError("the item likelihood summaries must have shapes (J, 2), (J, 2, 2)")
    bad = np.flatnonzero(np.min(np.linalg.eigvalsh(k_lik), axis=-1) <= 0)
    if bad.size:
        raise SpecificationError(
            f"the likelihood precision of item(s) {bad.tolist()} is not positive definite (a "
            "period's posterior is no more precise than its prior); use population='periods'"
        )
    if isinstance(n_iter, bool) or not isinstance(n_iter, int) or n_iter < 1:
        raise SpecificationError(f"n_iter must be a positive integer; got {n_iter!r}")
    if n_burn is not None and (
        isinstance(n_burn, bool) or not isinstance(n_burn, int) or n_burn < 0
    ):
        raise SpecificationError(f"n_burn must be a non-negative integer; got {n_burn!r}")
    psi = np.asarray(covariance_scale, dtype=float)
    tau = 1.0 / coefficient_sd**2
    burn = n_iter // 4 if n_burn is None else n_burn
    rng = np.random.default_rng(seed)
    gram = x.T @ x
    xi = np.linalg.solve(k_lik, h[..., None])[..., 0]
    coef = np.linalg.lstsq(x, xi, rcond=None)[0]
    cov = np.cov((xi - x @ coef).T) + 0.1 * psi
    coef_out = np.empty((n_iter, n_features, 2))
    cov_out = np.empty((n_iter, 2, 2))
    for it in range(burn + n_iter):
        omega = np.linalg.inv(cov)
        prec = k_lik + omega
        mean = np.linalg.solve(prec, (h + (x @ coef) @ omega)[..., None])[..., 0]
        chol = np.linalg.cholesky(np.linalg.inv(prec))
        xi = mean + np.einsum("jkl,jl->jk", chol, rng.standard_normal((n_items, 2)))
        full = np.kron(omega, gram) + tau * np.eye(2 * n_features)
        rhs = (x.T @ xi @ omega).T.reshape(-1)
        full_chol = np.linalg.cholesky(full)
        vec = np.linalg.solve(full, rhs) + np.linalg.solve(
            full_chol.T, rng.standard_normal(2 * n_features)
        )
        coef = vec.reshape(2, n_features).T
        resid = xi - x @ coef
        cov = stats.invwishart(df=covariance_df + n_items, scale=psi + resid.T @ resid).rvs(
            random_state=rng
        )
        if it >= burn:
            coef_out[it - burn] = coef
            cov_out[it - burn] = cov
    return coef_out, cov_out


@dataclass(frozen=True)
class ConsensusPopulation:
    r"""Result of :func:`consensus_population` (DESIGN.md §49.8–§49.9), on the reference scale.

    Attributes
    ----------
    covariate_names : tuple of str
        Columns of :math:`\mathbf X`.
    coefficients : numpy.ndarray, shape (n_covariates, 2)
        :math:`\boldsymbol\beta^*` as a matrix, columns (:math:`\log a`, :math:`b`).
    coefficient_precision : numpy.ndarray, shape (2 * n_covariates, 2 * n_covariates)
        :math:`\boldsymbol\Lambda_\beta^*` (``vec`` stacks the columns).
    item_covariance : numpy.ndarray, shape (2, 2)
        :math:`\boldsymbol\Sigma^*`, the item-count-weighted log-Cholesky mean.
    item_names : tuple of str
        Every item calibrated in some period, in order of first appearance.
    item_mean : numpy.ndarray, shape (n_items, 2)
        Consensus means of :math:`(\log a_j,b_j)`.
    item_precision : numpy.ndarray, shape (n_items, 2, 2)
        Consensus precisions.
    period_coefficients : numpy.ndarray, shape (n_periods, n_covariates, 2)
        Each period's posterior mean of the linked :math:`\mathbf B`.
    period_item_covariance : numpy.ndarray, shape (n_periods, 2, 2)
        Each period's log-Cholesky mean of the linked :math:`\boldsymbol\Sigma` draws.
    present : numpy.ndarray of bool, shape (n_periods, n_items)
        Which items each period calibrated.
    """

    covariate_names: tuple[str, ...]
    coefficients: NDArray[np.float64]
    coefficient_precision: NDArray[np.float64]
    item_covariance: NDArray[np.float64]
    item_names: tuple[str, ...]
    item_mean: NDArray[np.float64]
    item_precision: NDArray[np.float64]
    period_coefficients: NDArray[np.float64]
    period_item_covariance: NDArray[np.float64]
    present: NDArray[np.bool_]

    @property
    def item_sd(self) -> NDArray[np.float64]:
        r"""Consensus posterior SDs of :math:`(\log a_j,b_j)`, shape (n_items, 2)."""
        cov = np.linalg.inv(self.item_precision)
        return np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1))


def _linking_constants(links: PeriodLinks, label: Hashable) -> NDArray[np.float64]:
    """Per-draw constants of a period; of the reference, the mean of its links per anchor set."""
    if label != links.reference:
        return links.constants[label]
    own = np.stack(list(links.reference_constants.values()))
    mean: NDArray[np.float64] = own.mean(axis=0)
    return mean


def _per_draw(value: ArrayLike, shape: tuple[int, int], name: str) -> NDArray[np.float64]:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return np.full(shape, float(arr))
    if arr.shape != shape:
        raise SpecificationError(f"{name} must be a scalar or have shape {shape}; got {arr.shape}")
    return arr


def _target_uncertainty(
    weights: NDArray[np.float64],
    shifts: NDArray[np.float64],
    reference: int,
    reference_draws: NDArray[np.float64],
    reference_linked: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Errors of a linear consensus that come from the reference's draws (DESIGN.md §49.14).

    A consensus :math:`\hat{\boldsymbol\xi}_j=\sum_m\mathbf W_{mj}\hat{\boldsymbol\xi}_{mj}+c_j`
    of periods linked onto the reference's posterior means moves with the error of those means.
    For draw :math:`s` of the reference,

    .. math::
        \mathbf u_{sj}=\sum_{m\ne r}\mathbf W_{mj}\,\boldsymbol\delta_{msj}
        +\mathbf W_{rj}\boldsymbol\xi_{rsj},\qquad
        \mathbf u^{\mathrm L}_{sj}=\mathbf W_{rj}\boldsymbol\xi^{\mathrm L}_{rsj},

    with :math:`\boldsymbol\delta_{msj}` the change of the consensus when the link of draw
    :math:`s` onto the means (on period :math:`m`'s anchors) is undone, :math:`\boldsymbol\xi_{rs}`
    the draw and :math:`\boldsymbol\xi^{\mathrm L}_{rs}` the draw after its link. The combination
    counts :math:`\operatorname{Cov}(\mathbf u^{\mathrm L})`; the difference
    :math:`\operatorname{Cov}(\mathbf u)-\operatorname{Cov}(\mathbf u^{\mathrm L})` is missing.

    Parameters
    ----------
    weights : numpy.ndarray, shape (M, J, k, k)
        :math:`\mathbf W_{mj}`, zero where period :math:`m` does not have item :math:`j`.
    shifts : numpy.ndarray, shape (M, S, J, k)
        :math:`\boldsymbol\delta_{msj}` (the reference's row is ignored).
    reference : int
        :math:`r`.
    reference_draws, reference_linked : numpy.ndarray, shape (S, J, k)
        :math:`\boldsymbol\xi_{rs}` and :math:`\boldsymbol\xi^{\mathrm L}_{rs}`; any finite
        value for items the reference does not have.

    Returns
    -------
    total, linked : numpy.ndarray, shape (S, J, k)
        :math:`\mathbf u` and :math:`\mathbf u^{\mathrm L}`, centred over the draws.
    """
    others = [m for m in range(weights.shape[0]) if m != reference]
    total = np.einsum("mjkl,msjl->sjk", weights[others], shifts[others])
    total = total + np.einsum("jkl,sjl->sjk", weights[reference], reference_draws)
    linked = np.einsum("jkl,sjl->sjk", weights[reference], reference_linked)
    return total - total.mean(axis=0), linked - linked.mean(axis=0)


def _covariance_difference(
    total: NDArray[np.float64], linked: NDArray[np.float64]
) -> NDArray[np.float64]:
    """``Cov(total) - Cov(linked)`` over the first axis, for centred draws (S, ..., k)."""
    n = total.shape[0]
    difference: NDArray[np.float64] = (
        np.einsum("s...k,s...l->...kl", total, total)
        - np.einsum("s...k,s...l->...kl", linked, linked)
    ) / (n - 1)
    return difference


def _check_links(links: object, labels: list[Hashable]) -> PeriodLinks:
    if not isinstance(links, PeriodLinks):
        raise SpecificationError(
            f"links must be the result of link_periods(); got {type(links).__name__}"
        )
    if set(links.period_names) != set(labels):
        raise SpecificationError(
            f"links are for the periods {list(links.period_names)}; got periods {labels}"
        )
    if any(label not in links.reference_constants for label in links.constants):
        raise SpecificationError("links must hold the reference's own links (link_periods())")
    return links


def consensus_population(
    periods: Sequence[GibbsResult] | Mapping[Any, GibbsResult],
    *,
    links: PeriodLinks | None = None,
    scales: Sequence[ArrayLike] | None = None,
    shifts: Sequence[ArrayLike] | None = None,
    coefficient_sd: float | None = None,
    population: Literal["items", "periods"] = "items",
    n_iter: int = 4000,
    seed: int = 0,
) -> ConsensusPopulation:
    r"""Combine hierarchical calibrations of several periods into one consensus (experimental).

    DESIGN.md §49.7–§49.10. Each period is a result of ``gibbs_logistic_2pl`` or
    ``gibbs_probit_2pl`` with ``item_covariates=`` (all from the same sampler, with the same
    covariate columns and, for an item calibrated in several periods, the same covariate values).
    Steps:

    1. Link each period's draws to the reference scale (:func:`link_items`,
       :func:`link_population`) with :math:`\theta^*=A_m\theta+B_m`. The population moves through
       :math:`\mathbf c` with :math:`\mathbf X\mathbf c=\mathbf 1`, solved from the covariates of
       all items, so the intercept may be any column; without a constant in the span of
       :math:`\mathbf X` (``intercept=False`` and no column of ones) only identity links are
       accepted.
    2. Population (``population="items"``, the default): each item's prior-free likelihood
       summary :math:`\sum_{m\ni j}(\boldsymbol\Lambda_{mj}-\boldsymbol\Omega_m)` enters the
       normal–normal hierarchical model of :func:`population_from_items` once, so an anchor
       item shared by several periods counts once (DESIGN.md §49.13); :math:`\boldsymbol\beta^*`
       and its precision come from the draws of :math:`\mathbf B`, :math:`\boldsymbol\Sigma^*`
       is their log-Cholesky mean.
    3. Population (``population="periods"``, the paper's combination): the Gaussian summary of
       the linked :math:`\operatorname{vec}\mathbf B` draws per period, combined by
       :func:`_combine_gaussian` with each period's own prior :math:`N(\mathbf 0,\tau_m^{-1}
       \mathbf I)` mapped by its link (:func:`coefficient_prior`, with the mean
       :math:`(A_m,B_m)` when they vary by draw) removed and :math:`N(\mathbf 0,\tau^{-1}
       \mathbf I)` kept; with identity links :math:`\boldsymbol\beta^*=(\sum\mathbf V_m^{-1}-
       (M-1)\tau\mathbf I)^{-1}\sum\mathbf V_m^{-1}\mathbf b_m`. :math:`\boldsymbol\Sigma^*` is
       the log-Cholesky mean of the periods' log-Cholesky means, weighted by their item counts.
    4. Items: the Gaussian summaries of the linked :math:`(\log a_j,b_j)` draws, combined with
       each period's population (posterior mean of :math:`\mathbf B_m`, log-Cholesky mean
       :math:`\boldsymbol\Sigma_m`) removed and the consensus population
       :math:`N(\boldsymbol\beta^{*\top}\mathbf x_j,\boldsymbol\Sigma^*)` kept.

    Parameters
    ----------
    periods : sequence of GibbsResult, or mapping of period label to GibbsResult
        At least two hierarchical fits; the first defines the order of the items.
    links : PeriodLinks, optional
        Per-draw links of the same periods from
        :func:`~flexpyirt.experimental.link_periods` (``periods`` must then be the mapping given
        to it). Each linked draw keeps its own link, the result is on the scale of
        ``links.reference``, and the posterior SDs of the items and coefficients include the
        uncertainty of the links: that of a period's anchors through its draws, and that of the
        reference's anchors, common to every period, added once (DESIGN.md §49.14).
    scales, shifts : sequence of array_like, optional
        Instead of ``links``, known constants per period: :math:`A_m>0` and :math:`B_m`, scalars or
        one value per draw (shape (n_chains, n_draws), one per draw of that period). Identity
        links by default (periods already on one scale). Their uncertainty is not added.
    coefficient_sd : float, optional
        SD of the coefficient prior kept once; defaults to the first period's
        ``priors.coefficient_sd``.
    population : {"items", "periods"}
        How :math:`(\boldsymbol\beta^*,\boldsymbol\Sigma^*)` are found: ``"items"`` (default)
        from the item likelihood summaries, each item once (with the first period's covariance
        prior); ``"periods"`` by the paper's combination of the periods' population posteriors,
        which counts an item shared by :math:`k` periods :math:`k` times and is then overconfident.
    n_iter, seed : int
        Iterations and seed of the sampler of :func:`population_from_items` (``"items"`` only).

    Returns
    -------
    ConsensusPopulation

    Warns
    -----
    ExperimentalWarning
        Always.
    """
    warnings.warn(
        "consensus_population is experimental; its API may change without notice",
        ExperimentalWarning,
        stacklevel=2,
    )
    if population not in ("items", "periods"):
        raise SpecificationError(f"population must be 'items' or 'periods'; got {population!r}")
    if links is not None and (scales is not None or shifts is not None):
        raise SpecificationError("give links= or scales= / shifts=, not both")
    if isinstance(periods, Mapping):
        labels: list[Hashable] = list(periods)
        periods = [periods[label] for label in labels]
    else:
        if links is not None:
            raise SpecificationError(
                "links= needs periods as the mapping (period label -> result) given to "
                "link_periods()"
            )
        periods = list(periods)
        labels = list(range(len(periods)))
    if links is not None:
        links = _check_links(links, labels)
    n_periods = len(periods)
    if n_periods < 2:
        raise SpecificationError("consensus_population needs at least two periods")
    for m, result in enumerate(periods):
        if (
            result.coefficients is None
            or result.item_covariance is None
            or result.covariates is None
        ):
            raise SpecificationError(f"period {m} was not fitted with item_covariates=")
    link_functions = [r.settings.get("link") for r in periods]
    if any(link != link_functions[0] for link in link_functions):
        # Logit and probit item parameters are on different scales (a by about 1.7).
        raise SpecificationError(
            f"every period must come from the same sampler (logit or probit); got {link_functions}"
        )
    names = periods[0].covariate_names
    assert names is not None
    if any(r.covariate_names != names for r in periods):
        raise SpecificationError("every period must have the same covariate columns")
    scales_list = [1.0] * n_periods if scales is None else list(scales)
    shifts_list = [0.0] * n_periods if shifts is None else list(shifts)
    if len(scales_list) != n_periods or len(shifts_list) != n_periods:
        raise SpecificationError("scales and shifts need one entry per period")
    item_names: list[str] = []
    covariate_rows: dict[str, NDArray[np.float64]] = {}
    for result in periods:
        assert result.covariates is not None
        for j, item in enumerate(result.item_names):
            row = result.covariates[j]
            if item in covariate_rows:
                if not np.allclose(covariate_rows[item], row, rtol=0, atol=1e-12):
                    raise SpecificationError(
                        f"item {item!r} has different covariates in two periods"
                    )
            else:
                covariate_rows[item] = row
                item_names.append(item)
    index = {item: j for j, item in enumerate(item_names)}
    n_items, n_features = len(item_names), len(names)
    covariates = np.stack([covariate_rows[item] for item in item_names])
    # c with X c = 1 (DESIGN.md §49.7): the coefficients that carry a change of level.
    ones = np.ones(n_items)
    constant = np.linalg.lstsq(covariates, ones, rcond=None)[0]
    has_constant = bool(np.allclose(covariates @ constant, ones, rtol=0, atol=1e-10))
    if not has_constant:
        constant = np.zeros(n_features)
    k_coef = 2 * n_features
    coef_mean = np.empty((n_periods, 1, k_coef))
    coef_prec = np.empty((n_periods, 1, k_coef, k_coef))
    coef_prior_mean = np.empty((n_periods, 1, k_coef))
    coef_prior_prec = np.empty((n_periods, 1, k_coef, k_coef))
    period_coef = np.empty((n_periods, n_features, 2))
    period_cov = np.empty((n_periods, 2, 2))
    item_mean = np.zeros((n_periods, n_items, 2))
    item_prec = np.broadcast_to(np.eye(2), (n_periods, n_items, 2, 2)).copy()
    present = np.zeros((n_periods, n_items), dtype=bool)
    counts = np.zeros(n_periods)
    for m, result in enumerate(periods):
        assert result.coefficients is not None and result.item_covariance is not None
        own_a, own_d = result.a, result.d
        own_coef, own_cov = result.coefficients, result.item_covariance
        if links is None:
            draw_shape = result.coefficients.shape[:2]
            a_link = _per_draw(scales_list[m], draw_shape, "scales[m]")
            b_link = _per_draw(shifts_list[m], draw_shape, "shifts[m]")
        else:
            constants = _linking_constants(links, labels[m])
            kept = links.draw_index[labels[m]]
            n_draws = own_a.shape[0] * own_a.shape[1]
            if kept.size != constants.shape[0] or kept.max() >= n_draws:
                raise SpecificationError(f"links do not match the draws of period {labels[m]!r}")
            # The linked draws only, as one chain.
            own_a, own_d, own_coef, own_cov = (
                x.reshape(-1, *x.shape[2:])[kept][None] for x in (own_a, own_d, own_coef, own_cov)
            )
            a_link, b_link = constants[None, :, 0], constants[None, :, 1]
        if not has_constant and (np.any(a_link != 1.0) or np.any(b_link != 0.0)):
            raise SpecificationError(
                "a link other than the identity needs a constant in the span of the item "
                "covariates (fit with intercept=True or include a column of ones)"
            )
        coef, cov = link_population(
            own_coef,
            own_cov,
            scale=a_link,
            shift=b_link,
            constant=constant,
        )
        flat_coef = coef.reshape(-1, n_features, 2)
        vec = np.concatenate([flat_coef[..., 0], flat_coef[..., 1]], axis=-1)
        coef_mean[m, 0], coef_prec[m, 0] = gaussian_summary(vec)
        coef_prior_mean[m, 0], coef_prior_prec[m, 0] = coefficient_prior(
            n_features,
            coefficient_sd=result.priors.coefficient_sd,
            scale=float(a_link.mean()),
            shift=float(b_link.mean()),
            constant=constant,
        )
        period_coef[m] = flat_coef.mean(axis=0)
        period_cov[m] = log_cholesky_mean(cov.reshape(-1, 2, 2))
        xi_own = item_coordinates(own_a, own_d)
        xi = link_items(xi_own, scale=a_link, shift=b_link)
        means_m, precs_m = gaussian_summary(xi.reshape(-1, *xi.shape[2:]))
        columns = [index[item] for item in result.item_names]
        item_mean[m, columns] = means_m
        item_prec[m, columns] = precs_m
        present[m, columns] = True
        counts[m] = len(columns)
        if links is not None and labels[m] == links.reference:
            n_kept = xi.shape[1]
            reference_xi = np.zeros((2, n_kept, n_items, 2))
            reference_xi[0][:, columns] = xi_own[0]
            reference_xi[1][:, columns] = xi[0]
            own_vec = np.concatenate([own_coef[0, ..., 0], own_coef[0, ..., 1]], axis=-1)
            reference_coef = np.stack([own_vec, vec])[:, :, None, :]
    kept_sd = periods[0].priors.coefficient_sd if coefficient_sd is None else coefficient_sd
    period_prior_mean = np.einsum("jp,mpc->mjc", covariates, period_coef)
    period_prior_prec = np.broadcast_to(
        np.linalg.inv(period_cov)[:, None], (n_periods, n_items, 2, 2)
    )
    if population == "periods":
        # The paper's combination (DESIGN.md §49.8): a shared item enters every period's B.
        kept_mean, kept_prec = coefficient_prior(n_features, coefficient_sd=kept_sd)
        beta_vec, beta_prec = _combine_gaussian(
            coef_mean,
            coef_prec,
            coef_prior_mean,
            coef_prior_prec,
            prior_mean=kept_mean,
            prior_precision=kept_prec,
        )
        beta = beta_vec[0].reshape(2, n_features).T
        coefficient_precision = beta_prec[0]
        coef_weights = np.einsum("kl,mjln->mjkn", np.linalg.inv(beta_prec[0]), coef_prec)
        sigma = log_cholesky_mean(period_cov, counts)
    else:
        # population == "items" (checked on entry). Each item once (DESIGN.md §49.13): its
        # prior-free likelihood summary.
        here = present[..., None, None]
        lik_prec = np.sum(here * (item_prec - period_prior_prec), axis=0)
        lik_shift = np.sum(
            present[..., None]
            * (
                np.einsum("mjkl,mjl->mjk", item_prec, item_mean)
                - np.einsum("mjkl,mjl->mjk", period_prior_prec, period_prior_mean)
            ),
            axis=0,
        )
        priors0 = periods[0].priors
        coef_draws, cov_draws = population_from_items(
            lik_shift,
            lik_prec,
            covariates,
            coefficient_sd=kept_sd,
            covariance_df=priors0.covariance_df,
            covariance_scale=np.diag(
                [priors0.covariance_scale_log_slope, priors0.covariance_scale_difficulty]
            ),
            n_iter=n_iter,
            seed=seed,
        )
        beta = coef_draws.mean(axis=0)
        vec = np.concatenate([coef_draws[..., 0], coef_draws[..., 1]], axis=-1)
        coefficient_precision = gaussian_summary(vec)[1]
        sigma = log_cholesky_mean(cov_draws)
    mean, precision = _combine_gaussian(
        item_mean,
        item_prec,
        period_prior_mean,
        period_prior_prec,
        prior_mean=covariates @ beta,
        prior_precision=np.linalg.inv(sigma),
        present=present,
    )
    if links is not None:
        # The uncertainty of the reference's posterior means, the target of every link
        # (DESIGN.md §49.14).
        r = labels.index(links.reference)

        def undone(m: int, xi: NDArray[np.float64]) -> NDArray[np.float64]:
            """Change of ``xi`` (J, 2) when each reference draw's link is undone: (S, J, 2)."""
            assert links is not None
            c = links.reference_constants[labels[m]]
            back = link_items(
                np.broadcast_to(xi, (c.shape[0], *xi.shape)),
                scale=1.0 / c[:, 0],
                shift=-c[:, 1] / c[:, 0],
            )
            return back - xi

        others = [m for m in range(n_periods) if m != r]
        n_kept = reference_xi.shape[1]
        here = present[..., None, None]
        item_cov = np.linalg.inv(precision)
        item_weights = np.einsum("jkl,mjln->mjkn", item_cov, here * item_prec)
        item_shifts = np.zeros((n_periods, n_kept, n_items, 2))
        for m in others:
            item_shifts[m] = undone(m, mean)
        item_cov = item_cov + _covariance_difference(
            *_target_uncertainty(item_weights, item_shifts, r, *reference_xi)
        )
        coef_cov = np.linalg.inv(coefficient_precision)
        if population == "periods":
            coef_shifts = np.zeros((n_periods, n_kept, 1, k_coef))
            for m in others:
                c = links.reference_constants[labels[m]]
                back, _ = link_population(
                    np.broadcast_to(beta, (n_kept, *beta.shape)),
                    np.broadcast_to(sigma, (n_kept, 2, 2)),
                    scale=1.0 / c[:, 0],
                    shift=-c[:, 1] / c[:, 0],
                    constant=constant,
                )
                coef_shifts[m, :, 0] = np.concatenate([back[..., 0], back[..., 1]], axis=-1)
            errors = _target_uncertainty(coef_weights, coef_shifts, r, *reference_coef)
            coef_cov = coef_cov + _covariance_difference(*errors)[0]
        else:
            # Errors of the item likelihoods, carried to vec(B) by generalised least squares.
            lik_cov = np.linalg.inv(lik_prec)
            lik_mean = np.einsum("jkl,jl->jk", lik_cov, lik_shift)
            lik_weights = np.einsum("jkl,mjln->mjkn", lik_cov, here * item_prec)
            for m in others:
                item_shifts[m] = undone(m, lik_mean)
            errors = _target_uncertainty(lik_weights, item_shifts, r, *reference_xi)
            design = np.einsum("kl,jp->jklp", np.eye(2), covariates).reshape(n_items, 2, k_coef)
            info = np.linalg.inv(sigma + lik_cov)
            left = np.einsum("jka,jkl->jal", design, info)
            gls = np.linalg.solve(
                np.einsum("jal,jlb->ab", left, design) + np.eye(k_coef) / kept_sd**2,
                left.transpose(1, 0, 2).reshape(k_coef, -1),
            )
            coef_cov = coef_cov + _covariance_difference(
                *(e.reshape(n_kept, -1) @ gls.T for e in errors)
            )
        for name, cov in (("item", item_cov), ("coefficient", coef_cov)):
            if np.any(np.linalg.eigvalsh(cov) <= 0):
                raise SpecificationError(
                    f"the {name} covariance with the uncertainty of the links is not positive "
                    "definite; link more draws (n_link_draws)"
                )
        precision = np.linalg.inv(item_cov)
        coefficient_precision = np.linalg.inv(coef_cov)
    return ConsensusPopulation(
        covariate_names=names,
        coefficients=beta,
        coefficient_precision=coefficient_precision,
        item_covariance=sigma,
        item_names=tuple(item_names),
        item_mean=mean,
        item_precision=precision,
        period_coefficients=period_coef,
        period_item_covariance=period_cov,
        present=present,
    )
