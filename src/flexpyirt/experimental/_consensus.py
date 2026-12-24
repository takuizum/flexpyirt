r"""Pure JAX core of consensus calibration (experimental; DESIGN.md §47.11–§47.19).

Two pieces, both free of names, DataFrames and Python-level validation:

- :func:`link_draws`: the robust Haebara link of DESIGN.md §47.2 solved for many posterior draws at
  once, by ``jax.vmap`` over the stage 1 kernel :func:`flexpyirt._linking.solve_linking`.
- :func:`combine_gaussian`: the product of Gaussian summaries of item posteriors with each prior
  counted once (Jewsbury et al., 2026; Tresp, 2000). Stage 3 (DESIGN.md §49) reuses it with a
  hierarchical consensus prior.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.special import log_ndtr

from flexpyirt._linking import (
    LinkingFamily,
    LinkingProblem,
    LinkLoss,
    linking_criterion,
    newton_minimize,
    solve_linking,
)
from flexpyirt.experimental._gibbs import _log_prob_between
from flexpyirt.items import DichotomousKernel, GradedKernel, ItemKernel, _linear_predictor

__all__ = [
    "GradedProbitKernel",
    "ProbitKernel",
    "combine_gaussian",
    "link_draws",
    "mean_mean_start",
    "shift_draws",
    "transform_draws",
]


@dataclass(frozen=True)
class ProbitKernel(DichotomousKernel):
    r"""Normal-ogive 2PL kernel in slope–intercept form, for linking only (DESIGN.md §47.14).

    .. math::
        P(y=1\mid\theta)=\Phi(a\theta+d)

    (Lord, 1952; the model of :func:`~flexpyirt.experimental.gibbs_probit_2pl`). It subclasses
    :class:`~flexpyirt.items.DichotomousKernel` so that the parameter transform of
    :func:`flexpyirt._linking.transform_kernel_params` (:math:`a^*=a/A`, :math:`d^*=d-aB/A`), which
    does not depend on the response function, applies unchanged.
    """

    def log_prob(self, theta: Array, params: Array) -> Array:
        """Return ``(Q, 2)`` log-probabilities of responses 0 and 1."""
        z = _linear_predictor(theta, params[: self.n_factors], self.n_factors)
        z = z + params[self.n_factors]
        return jnp.stack([log_ndtr(-z), log_ndtr(z)], axis=-1)


_CUT_LIMIT = 1.0e3
"""Finite stand-in for the infinite outer cut points inside differentiated code."""


@dataclass(frozen=True)
class GradedProbitKernel(GradedKernel):
    r"""Normal-ogive graded kernel in slope–intercept form, for linking only (DESIGN.md §47.23).

    .. math::
        P(y\ge k\mid\theta)=\Phi(a\theta+d_k),\quad k=1,\dots,K-1,\qquad d_1>\dots>d_{K-1}

    (Samejima, 1969; the model of :func:`~flexpyirt.experimental.gibbs_probit_graded`). With
    :math:`K=2` it is :class:`ProbitKernel`.
    """

    def log_prob(self, theta: Array, params: Array) -> Array:
        """Return ``(Q, n_categories)`` category log-probabilities."""
        z = _linear_predictor(theta, params[: self.n_factors], self.n_factors)
        z = z[:, None] + params[None, self.n_factors :]
        outer = jnp.full((z.shape[0], 1), _CUT_LIMIT, dtype=z.dtype)
        lower = jnp.concatenate([z, -outer], axis=1)
        upper = jnp.concatenate([outer, z], axis=1)
        # Phi(u) - Phi(l) = Phi(-l) - Phi(-u): the side where both terms are small, so that far
        # nodes give a finite logarithm and finite derivatives.
        flip = lower + upper > 0.0
        return _log_prob_between(jnp.where(flip, -upper, lower), jnp.where(flip, -lower, upper))


def mean_mean_start(sources: tuple[Array, ...], targets: tuple[Array, ...]) -> Array:
    r"""Mean–mean starting constants of one draw (Loyd & Hoover, 1980).

    .. math::
        A_0=\frac{\sum_j|a_j^{\mathrm{src}}|}{\sum_j|a_j^{\mathrm{tgt}}|},\qquad
        B_0=\bar b^{\mathrm{tgt}}-A_0\,\bar b^{\mathrm{src}},\qquad b_j=-\bar d_j/a_j,

    the formula of :func:`flexpyirt.linking.link` for dichotomous anchors; for a graded item
    :math:`\bar d_j` is the mean of its thresholds.

    Parameters
    ----------
    sources, targets : tuple of Array, shape (J_f, K_f)
        Anchor parameters :math:`(a_j, d_{j1}, \dots)` on the source and target scales, one array
        per number of categories :math:`K_f`.

    Returns
    -------
    Array, shape (2,)
        :math:`(A_0, B_0)`; :math:`(1, 0)` where the formula is not finite or :math:`A_0\le0`.
    """

    def slope_and_difficulty(families: tuple[Array, ...]) -> tuple[Array, Array]:
        slope = jnp.concatenate([params[:, 0] for params in families])
        intercept = jnp.concatenate([jnp.mean(params[:, 1:], axis=1) for params in families])
        return slope, -intercept / slope

    a_src, b_src = slope_and_difficulty(sources)
    a_tgt, b_tgt = slope_and_difficulty(targets)
    a0 = jnp.sum(jnp.abs(a_src)) / jnp.sum(jnp.abs(a_tgt))
    a0 = jnp.where(jnp.isfinite(a0) & (a0 > 0.0), a0, 1.0)
    b0 = jnp.mean(b_tgt) - a0 * jnp.mean(b_src)
    b0 = jnp.where(jnp.isfinite(b0), b0, 0.0)
    return jnp.stack([a0, b0])


@functools.partial(jax.jit, static_argnames=("kernels", "loss"))
def link_draws(
    kernels: tuple[ItemKernel, ...],
    draws: tuple[Array, ...],
    targets: tuple[Array, ...],
    nodes: Array,
    weights: Array,
    start: Array,
    loss_params: Array | None,
    *,
    loss: LinkLoss,
    tol: Array,
    max_iter: Array,
) -> tuple[Array, Array, Array]:
    r"""Haebara links of many posterior draws onto one fixed target (DESIGN.md §47.14).

    For each draw :math:`s`, :math:`(A_s, B_s)` minimises

    .. math::
        H_\rho(A,B)=\sum_q w_q\sum_{j}\sum_{k=0}^{K_j-1}
        \rho\Big(P_{jk}(\theta_q;\xi_j^{\mathrm{tgt}})
        -P_{jk}\big((\theta_q-B)/A;\xi_{sj}\big)\Big)

    (Haebara, 1980; the robust loss :math:`\rho` of DESIGN.md §47.2), one direction, by the
    Newton solver of :func:`flexpyirt._linking.solve_linking` vmapped over the draws. Every
    anchor parameter of a draw is free (its ``eta_s``); the target is fixed.

    Parameters
    ----------
    kernels : tuple of ItemKernel
        Static item kernels, one per number of categories :math:`K_f`.
    draws : tuple of Array, shape (S, J_f, K_f)
        Anchor parameters :math:`(a, d_1, \dots)` of each draw on its own scale, per kernel.
    targets : tuple of Array, shape (J_f, K_f)
        Anchor parameters on the target scale, per kernel.
    nodes, weights : Array, shape (Q,)
        Target-scale nodes and weights summing to 1.
    start : Array, shape (S, 2)
        Starting constants :math:`(A, B)` of each draw.
    loss_params : Array, shape (2,), or None
        Traced loss parameters of :func:`flexpyirt._linking.linking_loss`.
    loss : {"squared", "power", "pseudo_huber"}
        Static loss.
    tol, max_iter : Array
        Gradient tolerance and iteration cap of the solver (traced).

    Returns
    -------
    constants : Array, shape (S, 2)
        :math:`(A_s, B_s)`.
    criterion : Array, shape (S,)
        Criterion at the solution.
    converged : Array, shape (S,), bool
        Whether each solve met the gradient tolerance.
    """
    families = []
    offset = 0
    for kernel, target in zip(kernels, targets, strict=True):
        free_index = offset + jnp.arange(target.size, dtype=jnp.int32).reshape(target.shape)
        offset += target.size
        families.append(
            LinkingFamily(
                kernel=kernel,
                src_params=jnp.zeros_like(target),
                tgt_params=target,
                src_free_index=free_index,
                tgt_free_index=jnp.full_like(free_index, -1),
            )
        )
    problem = LinkingProblem(
        families=tuple(families),
        tgt_nodes=nodes,
        tgt_weights=weights,
        src_nodes=nodes,
        src_weights=weights,
    )
    eta_t = jnp.zeros((0,), dtype=nodes.dtype)
    eta_s = jnp.concatenate([d.reshape(d.shape[0], -1) for d in draws], axis=1)

    def one(draw: Array, ab0: Array) -> tuple[Array, Array, Array]:
        ab, crit, _, _, conv = solve_linking(
            problem,
            draw,
            eta_t,
            ab0,
            method="haebara",
            symmetric=False,
            tol=tol,
            max_iter=max_iter,
            loss=loss,
            loss_params=loss_params,
        )
        return ab, crit, conv

    return jax.vmap(one)(eta_s, start)


@functools.partial(jax.jit, static_argnames=("loss",))
def shift_draws(
    draws: Array,
    target: Array,
    nodes: Array,
    weights: Array,
    start: Array,
    loss_params: Array | None,
    *,
    loss: LinkLoss,
    tol: Array,
    max_iter: Array,
) -> tuple[Array, Array, Array]:
    r"""Shift-only Haebara links of many Rasch draws (DESIGN.md §47.24).

    Minimises :math:`H_\rho(1,B)` of :func:`link_draws` over :math:`B` alone, with the logistic
    kernel and :math:`a_j=1`. Every period has unit slopes, so :math:`\theta^*=\theta+B`,
    :math:`d_j^*=d_j-B` are the only links that stay within the Rasch model.

    Parameters
    ----------
    draws : Array, shape (S, J)
        Anchor intercepts :math:`d_j` of each draw.
    target : Array, shape (J,)
        Anchor intercepts on the target scale.
    nodes, weights, loss_params, loss, tol, max_iter
        As :func:`link_draws`.
    start : Array, shape (S,)
        Starting shift of each draw.

    Returns
    -------
    shift, criterion, converged : Array, shape (S,)
    """
    n_anchors = target.shape[0]
    free_index = jnp.arange(2 * n_anchors, dtype=jnp.int32).reshape(n_anchors, 2)
    ones = jnp.ones_like(target)
    params = jnp.stack([ones, target], axis=-1)
    problem = LinkingProblem(
        families=(
            LinkingFamily(
                kernel=DichotomousKernel(),
                src_params=jnp.zeros_like(params),
                tgt_params=params,
                src_free_index=free_index,
                tgt_free_index=jnp.full_like(free_index, -1),
            ),
        ),
        tgt_nodes=nodes,
        tgt_weights=weights,
        src_nodes=nodes,
        src_weights=weights,
    )
    eta_t = jnp.zeros((0,), dtype=target.dtype)

    def one(draw: Array, b0: Array) -> tuple[Array, Array, Array]:
        eta_s = jnp.stack([ones, draw], axis=-1).reshape(-1)

        def criterion_at(shift: Array) -> Array:
            return linking_criterion(
                jnp.stack([jnp.ones_like(shift[0]), shift[0]]),
                eta_s,
                eta_t,
                problem,
                method="haebara",
                symmetric=False,
                loss=loss,
                loss_params=loss_params,
            )

        shift, crit, _, _, conv = newton_minimize(
            criterion_at, b0[None], tol=tol, max_iter=max_iter
        )
        return shift[0], crit, conv

    return jax.vmap(one)(draws, start)


def transform_draws(draws: Array, constants: Array) -> Array:
    r"""Put draws on the target scale: :math:`a^*=a/A_s`, :math:`d_k^*=d_k-aB_s/A_s`.

    The slope–intercept transform of :func:`flexpyirt._linking.transform_kernel_params` under
    :math:`\theta^*=A\theta+B` (Kolen & Brennan, 2014), one :math:`(A_s,B_s)` per draw.

    Parameters
    ----------
    draws : Array, shape (S, J, P)
        :math:`(a, d)`, or :math:`(a, d_1, \dots)` of the graded model, of each item in each
        draw; NaN beyond an item's last threshold stays NaN.
    constants : Array, shape (S, 2)
        :math:`(A_s, B_s)` of each draw.

    Returns
    -------
    Array, shape (S, J, P)
    """
    a_const = constants[:, 0, None]
    b_const = constants[:, 1, None]
    slope = draws[..., 0] / a_const
    shift = slope * b_const
    return jnp.concatenate([slope[..., None], draws[..., 1:] - shift[..., None]], axis=-1)


@jax.jit
def combine_gaussian(
    means: Array,
    precisions: Array,
    prior_means: Array,
    prior_precisions: Array,
    consensus_mean: Array,
    consensus_precision: Array,
    present: Array,
) -> tuple[Array, Array, Array]:
    r"""Combine Gaussian posterior summaries with each prior counted once (DESIGN.md §47.17).

    For item :math:`j` and the set :math:`P_j` of periods :math:`m` with ``present[m, j]``:

    .. math::
        \Lambda_{cj}=\sum_{m\in P_j}\Lambda_{mj}-\sum_{m\in P_j}\Omega_{mj}+\Omega^*_j,\qquad
        \mathbf b_{cj}=\sum_{m\in P_j}\Lambda_{mj}\mu_{mj}-\sum_{m\in P_j}\Omega_{mj}\mathbf m_{mj}
        +\Omega^*_j\mathbf m^*_j,\qquad \mu_{cj}=\Lambda_{cj}^{-1}\mathbf b_{cj}.

    If each period's posterior is :math:`N(\mu_{mj},\Lambda_{mj}^{-1})` under the prior
    :math:`N(\mathbf m_{mj},\Omega_{mj}^{-1})` and the periods' data are independent given the item,
    the product of the likelihoods :math:`\prod_m p_m/\pi_m` times the consensus prior is this
    Gaussian (Jewsbury et al., 2026; the Bayesian committee machine of Tresp, 2000). With one prior
    :math:`\Omega` everywhere it is :math:`\sum_m\Lambda_m-(|P_j|-1)\Omega`.

    Where :math:`\Lambda_{cj}` is not positive definite (smallest eigenvalue :math:`\le0` or not
    finite), the item falls back to the consensus prior :math:`(\mathbf m^*_j,\Omega^*_j)`, as in
    the paper.

    Parameters
    ----------
    means : Array, shape (M, J, P)
        Posterior means :math:`\mu_{mj}`; entries of absent (period, item) pairs are ignored (may
        be NaN).
    precisions : Array, shape (M, J, P, P)
        Posterior precisions :math:`\Lambda_{mj}`; absent entries ignored.
    prior_means : Array, shape (M, J, P)
        Prior means :math:`\mathbf m_{mj}` that each period's posterior carries.
    prior_precisions : Array, shape (M, J, P, P)
        Prior precisions :math:`\Omega_{mj}`.
    consensus_mean : Array, shape (J, P)
        Mean :math:`\mathbf m^*_j` of the consensus prior.
    consensus_precision : Array, shape (J, P, P)
        Precision :math:`\Omega^*_j` of the consensus prior.
    present : Array, shape (M, J), bool
        Whether item :math:`j` was calibrated in period :math:`m`.

    Returns
    -------
    mean : Array, shape (J, P)
        :math:`\mu_{cj}` (the consensus prior mean where it fell back).
    precision : Array, shape (J, P, P)
        :math:`\Lambda_{cj}` (the consensus prior precision where it fell back).
    positive_definite : Array, shape (J,), bool
        ``False`` where the item fell back to the prior.
    """
    mask_vec = present[..., None]
    mask_mat = present[..., None, None]
    zero_vec = jnp.zeros_like(means)
    zero_mat = jnp.zeros_like(precisions)
    lam = jnp.where(mask_mat, precisions, zero_mat)
    omega = jnp.where(mask_mat, prior_precisions, zero_mat)
    mu = jnp.where(mask_vec, means, zero_vec)
    m0 = jnp.where(mask_vec, prior_means, zero_vec)
    precision = jnp.sum(lam - omega, axis=0) + consensus_precision
    shift = jnp.sum(
        jnp.einsum("mjpq,mjq->mjp", lam, mu) - jnp.einsum("mjpq,mjq->mjp", omega, m0), axis=0
    ) + jnp.einsum("jpq,jq->jp", consensus_precision, consensus_mean)
    precision = 0.5 * (precision + jnp.swapaxes(precision, -1, -2))
    finite = jnp.all(jnp.isfinite(precision), axis=(-2, -1)) & jnp.all(jnp.isfinite(shift), axis=-1)
    eye = jnp.broadcast_to(jnp.eye(precision.shape[-1], dtype=precision.dtype), precision.shape)
    safe = jnp.where(finite[:, None, None], precision, eye)
    smallest = jnp.linalg.eigvalsh(safe)[:, 0]
    positive_definite = finite & (smallest > 0.0)
    safe = jnp.where(positive_definite[:, None, None], safe, eye)
    solved = jnp.linalg.solve(safe, jnp.where(positive_definite[:, None], shift, 0.0)[..., None])
    mean = jnp.where(positive_definite[:, None], solved[..., 0], consensus_mean)
    precision = jnp.where(positive_definite[:, None, None], precision, consensus_precision)
    return mean, precision, positive_definite
