r"""WAIC and PSIS-LOO from a pointwise log-likelihood (DESIGN.md §54.7).

Both take the array of :meth:`~flexpyirt.experimental.GibbsResult.person_loglik`, shape
``(n_chains, n_draws, n_persons)``: the log *marginal* likelihood of each person at each posterior
draw. The unit of prediction is then a person, and the criteria estimate the expected log
predictive density of the responses of a new person (Merkle, Furr & Rabe-Hesketh, 2019). Plain
NumPy, outside jit; ArviZ is not needed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import logsumexp

from flexpyirt.errors import SpecificationError
from flexpyirt.experimental.diagnostics import ess_basic

__all__ = ["PsisLooResult", "WaicResult", "psis_loo", "waic"]

_Float = NDArray[np.float64]

_MIN_TAIL = 5
"""Fewest tail draws for the generalized Pareto fit; with fewer the ratios are left as they are."""

_PRIOR_DRAWS = 10
"""Weight, in draws, of the prior shrinking the Pareto shape to 0.5 (Vehtari et al., 2024)."""


@dataclass(frozen=True)
class WaicResult:
    r"""The widely applicable information criterion (Watanabe, 2010).

    Attributes
    ----------
    elpd : float
        :math:`\widehat{\mathrm{elpd}}_\text{WAIC}=\mathrm{lppd}-p_\text{WAIC}`, the estimated
        expected log pointwise predictive density (larger is better).
    elpd_se : float
        Its standard error, :math:`\sqrt{N\operatorname{Var}_i(\widehat{\mathrm{elpd}}_i)}`.
    p_waic : float
        Effective number of parameters: the sum over persons of the posterior variance of the
        log-likelihood.
    lppd : float
        Log pointwise predictive density, :math:`\sum_i\log\frac1S\sum_se^{\ell_{si}}`.
    waic : float
        :math:`-2\,\widehat{\mathrm{elpd}}`, on the scale of the deviance (smaller is better).
    waic_se : float
        Standard error of ``waic`` (twice ``elpd_se``).
    elpd_pointwise, p_waic_pointwise : numpy.ndarray, shape (n_persons,)
        The contribution of each person.
    """

    elpd: float
    elpd_se: float
    p_waic: float
    lppd: float
    waic: float
    waic_se: float
    elpd_pointwise: _Float
    p_waic_pointwise: _Float


@dataclass(frozen=True)
class PsisLooResult:
    r"""Leave-one-out cross-validation by Pareto smoothed importance sampling.

    Attributes
    ----------
    elpd : float
        :math:`\widehat{\mathrm{elpd}}_\text{LOO}`, the estimated expected log pointwise
        predictive density of a person left out (larger is better).
    elpd_se : float
        Its standard error, :math:`\sqrt{N\operatorname{Var}_i(\widehat{\mathrm{elpd}}_i)}`.
    p_loo : float
        Effective number of parameters, :math:`\mathrm{lppd}-\widehat{\mathrm{elpd}}`.
    lppd : float
        Log pointwise predictive density, :math:`\sum_i\log\frac1S\sum_se^{\ell_{si}}`.
    looic : float
        :math:`-2\,\widehat{\mathrm{elpd}}`, on the scale of the deviance (smaller is better).
    looic_se : float
        Standard error of ``looic`` (twice ``elpd_se``).
    elpd_pointwise : numpy.ndarray, shape (n_persons,)
        The contribution of each person.
    pareto_k : numpy.ndarray, shape (n_persons,)
        Shape :math:`\hat k` of the generalized Pareto distribution fitted to the largest
        importance ratios of each person. Below 0.7 the estimate for that person is reliable
        (Vehtari et al., 2024); above it the person is influential and the estimate may be too
        optimistic. ``inf`` when there were too few distinct tail draws to fit; 0 for a person
        whose log-likelihood is the same at every draw (no responses).
    """

    elpd: float
    elpd_se: float
    p_loo: float
    lppd: float
    looic: float
    looic_se: float
    elpd_pointwise: _Float
    pareto_k: _Float


def _as_log_likelihood(log_likelihood: ArrayLike) -> _Float:
    """Return the array as ``(n_chains, n_draws, n_persons)`` float64, validated."""
    values = np.asarray(log_likelihood, dtype=np.float64)
    if values.ndim != 3:
        raise SpecificationError(
            "log_likelihood must have shape (n_chains, n_draws, n_persons), as returned by "
            f"GibbsResult.person_loglik(); got shape {values.shape}"
        )
    if values.shape[0] * values.shape[1] < 2 or values.shape[2] < 1:
        raise SpecificationError(
            f"log_likelihood needs at least two draws and one person; got shape {values.shape}"
        )
    if not np.all(np.isfinite(values)):
        raise SpecificationError("log_likelihood must be finite")
    return values


def _standard_error(pointwise: _Float) -> float:
    n = pointwise.shape[0]
    return float(np.sqrt(n * np.var(pointwise, ddof=1))) if n > 1 else float("nan")


def _lppd(draws: _Float) -> _Float:
    """``(n_persons,)`` log mean predictive density from ``(S, n_persons)`` log-likelihoods."""
    out: _Float = logsumexp(draws, axis=0) - np.log(draws.shape[0])
    return out


def waic(log_likelihood: ArrayLike) -> WaicResult:
    r"""Return the WAIC of a pointwise log-likelihood.

    .. math::
        \mathrm{lppd}_i=\log\frac1S\sum_se^{\ell_{si}},\qquad
        p_{\mathrm{WAIC},i}=\operatorname{Var}_s(\ell_{si}),\qquad
        \widehat{\mathrm{elpd}}_i=\mathrm{lppd}_i-p_{\mathrm{WAIC},i},

    with the sample variance over the :math:`S` draws, and
    :math:`\mathrm{WAIC}=-2\sum_i\widehat{\mathrm{elpd}}_i` (Watanabe, 2010; Gelman, Hwang &
    Vehtari, 2014).

    Parameters
    ----------
    log_likelihood : array_like, shape (n_chains, n_draws, n_persons)
        :meth:`GibbsResult.person_loglik`.

    Returns
    -------
    WaicResult

    Raises
    ------
    SpecificationError
        If the array does not have three axes, has fewer than two draws, or is not finite.
    """
    values = _as_log_likelihood(log_likelihood)
    draws = values.reshape(-1, values.shape[2])
    lppd = _lppd(draws)
    p_pointwise = np.var(draws, axis=0, ddof=1)
    elpd_pointwise = lppd - p_pointwise
    elpd = float(elpd_pointwise.sum())
    elpd_se = _standard_error(elpd_pointwise)
    return WaicResult(
        elpd=elpd,
        elpd_se=elpd_se,
        p_waic=float(p_pointwise.sum()),
        lppd=float(lppd.sum()),
        waic=-2.0 * elpd,
        waic_se=2.0 * elpd_se,
        elpd_pointwise=elpd_pointwise,
        p_waic_pointwise=p_pointwise,
    )


def _generalized_pareto_fit(tail: _Float) -> tuple[float, float]:
    r"""Fit a generalized Pareto distribution to sorted positive exceedances.

    The empirical Bayes estimate of Zhang & Stephens (2009): with :math:`b=k/\sigma`, the profile
    likelihood :math:`n(\log(-b/\bar k(b))-\bar k(b)-1)`,
    :math:`\bar k(b)=\frac1n\sum_i\log(1-bx_i)`, is averaged over
    :math:`m=30+\lfloor\sqrt n\rfloor` quadrature points of their data-dependent prior,
    :math:`\hat b=\sum_jw_jb_j`, :math:`\hat k=\bar k(\hat b)`, :math:`\hat\sigma=-\hat k/\hat b`.
    :math:`\hat k` is then shrunk towards 0.5 with the weight of 10 draws (Vehtari, Simpson,
    Gelman, Yao & Gabry, 2024).

    Returns
    -------
    k, sigma : float
        Shape (in the sign convention where a heavier tail has a larger ``k``) and scale.
    """
    n = tail.shape[0]
    n_points = 30 + int(np.sqrt(n))
    points = 1.0 - np.sqrt(n_points / (np.arange(1, n_points + 1) - 0.5))
    points = points / (3.0 * tail[int(n / 4.0 + 0.5) - 1]) + 1.0 / tail[-1]
    shapes = np.mean(np.log1p(-points[:, None] * tail[None, :]), axis=1)
    profile = n * (np.log(-points / shapes) - shapes - 1.0)
    weights = np.exp(profile - logsumexp(profile))
    keep = weights >= 10.0 * np.finfo(np.float64).eps
    weights, points = weights[keep], points[keep]
    weights = weights / weights.sum()
    b = float(np.sum(points * weights))
    k = float(np.mean(np.log1p(-b * tail)))
    sigma = -k / b
    k = (n * k + _PRIOR_DRAWS * 0.5) / (n + _PRIOR_DRAWS)
    return k, sigma


def _generalized_pareto_quantile(p: _Float, k: float, sigma: float) -> _Float:
    r"""Quantile function :math:`\sigma((1-p)^{-k}-1)/k` (:math:`-\sigma\log(1-p)` at ``k = 0``)."""
    if abs(k) < 1e-12:
        out: _Float = -sigma * np.log1p(-p)
    else:
        out = sigma * np.expm1(-k * np.log1p(-p)) / k
    return out


def _smoothed_log_weights(log_ratios: _Float, relative_efficiency: float) -> tuple[_Float, float]:
    r"""Pareto smooth the importance ratios of one person (Vehtari et al., 2024).

    The :math:`M=\min(\lceil0.2S\rceil,\lceil3\sqrt{S/r_\text{eff}}\rceil)` largest ratios are
    replaced by the expected order statistics :math:`F^{-1}((z-1/2)/M)` of the generalized Pareto
    distribution fitted to their exceedances over the largest ratio outside the tail, and
    truncated at the largest raw ratio.

    Returns
    -------
    log_weights : (S,) numpy.ndarray
        Normalized log weights.
    k : float
        The fitted shape, ``inf`` when fewer than 5 draws exceed the cutoff, 0 when the ratios
        are all equal.
    """
    n = log_ratios.shape[0]
    shifted = log_ratios - log_ratios.max()
    if np.ptp(shifted) == 0.0:
        return np.full(n, -np.log(n)), 0.0
    tail_length = int(min(np.ceil(0.2 * n), np.ceil(3.0 * np.sqrt(n / relative_efficiency))))
    order = np.argsort(shifted, kind="stable")
    cutoff = max(shifted[order[-tail_length - 1]], np.log(np.finfo(np.float64).tiny))
    in_tail = np.flatnonzero(shifted > cutoff)
    k = float("inf")
    if in_tail.shape[0] >= _MIN_TAIL:
        tail_order = np.argsort(shifted[in_tail], kind="stable")
        exceedances = np.exp(shifted[in_tail][tail_order]) - np.exp(cutoff)
        k, sigma = _generalized_pareto_fit(exceedances)
        if np.isfinite(k):
            probabilities = (np.arange(in_tail.shape[0]) + 0.5) / in_tail.shape[0]
            smoothed = _generalized_pareto_quantile(probabilities, k, sigma) + np.exp(cutoff)
            shifted = shifted.copy()
            shifted[in_tail[tail_order]] = np.minimum(np.log(smoothed), 0.0)
        else:
            k = float("inf")
    return shifted - logsumexp(shifted), k


def _relative_efficiency(values: _Float) -> _Float:
    r"""``(n_persons,)`` :math:`\mathrm{ESS}(e^{\ell_{si}})/S`, at most 1; 1 with one chain."""
    n_chains, n_draws, n_persons = values.shape
    out = np.ones(n_persons)
    if n_chains == 1:
        return out
    for person in range(n_persons):
        likelihood = np.exp(values[:, :, person] - values[:, :, person].max())
        ess = ess_basic(likelihood)
        if np.isfinite(ess):
            out[person] = min(ess / (n_chains * n_draws), 1.0)
    return out


def psis_loo(
    log_likelihood: ArrayLike, *, relative_efficiency: float | None = None
) -> PsisLooResult:
    r"""Return the leave-one-out cross-validation estimate by Pareto smoothed importance sampling.

    For each person :math:`i` the importance ratios of the draws are
    :math:`r_s=1/p(\mathbf y_i\mid\boldsymbol\eta^{(s)})=e^{-\ell_{si}}`; their largest values are
    smoothed with a generalized Pareto distribution and

    .. math::
        \widehat{\mathrm{elpd}}_i=\log\frac{\sum_s\tilde w_se^{\ell_{si}}}{\sum_s\tilde w_s}

    with the smoothed weights :math:`\tilde w_s` (Vehtari, Gelman & Gabry, 2017; Vehtari,
    Simpson, Gelman, Yao & Gabry, 2024; the generalized Pareto fit of Zhang & Stephens, 2009).
    No model is refitted.

    Parameters
    ----------
    log_likelihood : array_like, shape (n_chains, n_draws, n_persons)
        :meth:`GibbsResult.person_loglik`.
    relative_efficiency : float, optional
        Relative efficiency :math:`r_\text{eff}` of the draws, which sets the number of smoothed
        ratios. By default it is computed for each person as the effective sample size of
        :math:`e^{\ell_{si}}` (:func:`~flexpyirt.experimental.ess_basic`) over the number of
        draws, at most 1. A number in :math:`(0, 1]` is used for every person.

    Returns
    -------
    PsisLooResult
        With ``pareto_k`` per person: values above 0.7 mark persons for whom the estimate is not
        reliable.

    Raises
    ------
    SpecificationError
        If the array does not have three axes, has fewer than two draws, or is not finite, or if
        ``relative_efficiency`` is not in :math:`(0, 1]`.
    """
    values = _as_log_likelihood(log_likelihood)
    n_persons = values.shape[2]
    if relative_efficiency is None:
        efficiency = _relative_efficiency(values)
    else:
        if isinstance(relative_efficiency, bool) or not 0.0 < float(relative_efficiency) <= 1.0:
            raise SpecificationError(
                f"relative_efficiency must be in (0, 1]; got {relative_efficiency!r}"
            )
        efficiency = np.full(n_persons, float(relative_efficiency))
    draws = values.reshape(-1, n_persons)
    elpd_pointwise = np.empty(n_persons)
    pareto_k = np.empty(n_persons)
    for person in range(n_persons):
        log_weights, pareto_k[person] = _smoothed_log_weights(
            -draws[:, person], float(efficiency[person])
        )
        elpd_pointwise[person] = logsumexp(log_weights + draws[:, person])
    lppd = float(_lppd(draws).sum())
    elpd = float(elpd_pointwise.sum())
    elpd_se = _standard_error(elpd_pointwise)
    return PsisLooResult(
        elpd=elpd,
        elpd_se=elpd_se,
        p_loo=lppd - elpd,
        lppd=lppd,
        looic=-2.0 * elpd,
        looic_se=2.0 * elpd_se,
        elpd_pointwise=elpd_pointwise,
        pareto_k=pareto_k,
    )
