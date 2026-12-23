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

from flexpyirt._linking import LinkingFamily, LinkingProblem, LinkLoss, solve_linking
from flexpyirt.items import DichotomousKernel, _linear_predictor

__all__ = [
    "ProbitKernel",
    "combine_gaussian",
    "link_draws",
    "mean_mean_start",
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


def mean_mean_start(source: Array, target: Array) -> Array:
    r"""Mean–mean starting constants of one 2PL draw (Loyd & Hoover, 1980).

    .. math::
        A_0=\frac{\sum_j|a_j^{\mathrm{src}}|}{\sum_j|a_j^{\mathrm{tgt}}|},\qquad
        B_0=\bar b^{\mathrm{tgt}}-A_0\,\bar b^{\mathrm{src}},\qquad b_j=-d_j/a_j,

    the formula of :func:`flexpyirt.linking.link` for dichotomous anchors.

    Parameters
    ----------
    source, target : Array, shape (J, 2)
        Anchor parameters :math:`(a_j, d_j)` on the source and target scales.

    Returns
    -------
    Array, shape (2,)
        :math:`(A_0, B_0)`; :math:`(1, 0)` where the formula is not finite or :math:`A_0\le0`.
    """
    a_src, a_tgt = source[:, 0], target[:, 0]
    a0 = jnp.sum(jnp.abs(a_src)) / jnp.sum(jnp.abs(a_tgt))
    a0 = jnp.where(jnp.isfinite(a0) & (a0 > 0.0), a0, 1.0)
    b0 = jnp.mean(-target[:, 1] / a_tgt) - a0 * jnp.mean(-source[:, 1] / a_src)
    b0 = jnp.where(jnp.isfinite(b0), b0, 0.0)
    return jnp.stack([a0, b0])


@functools.partial(jax.jit, static_argnames=("kernel", "loss"))
def link_draws(
    kernel: DichotomousKernel,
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
    r"""Haebara links of many posterior draws onto one fixed target (DESIGN.md §47.14).

    For each draw :math:`s`, :math:`(A_s, B_s)` minimises

    .. math::
        H_\rho(A,B)=\sum_q w_q\sum_{j}\sum_{k=0}^{1}
        \rho\Big(P_{jk}(\theta_q;\xi_j^{\mathrm{tgt}})
        -P_{jk}\big((\theta_q-B)/A;\xi_{sj}\big)\Big)

    (Haebara, 1980; the robust loss :math:`\rho` of DESIGN.md §47.2), one direction, by the
    Newton solver of :func:`flexpyirt._linking.solve_linking` vmapped over the draws. Every
    anchor parameter of a draw is free (its ``eta_s``); the target is fixed.

    Parameters
    ----------
    kernel : DichotomousKernel
        Static item kernel (logistic, or :class:`ProbitKernel`).
    draws : Array, shape (S, J, 2)
        Anchor parameters :math:`(a, d)` of each draw on its own scale.
    target : Array, shape (J, 2)
        Anchor parameters on the target scale.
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
    n_anchors = target.shape[0]
    free_index = jnp.arange(2 * n_anchors, dtype=jnp.int32).reshape(n_anchors, 2)
    problem = LinkingProblem(
        families=(
            LinkingFamily(
                kernel=kernel,
                src_params=jnp.zeros_like(target),
                tgt_params=target,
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

    def one(draw: Array, ab0: Array) -> tuple[Array, Array, Array]:
        ab, crit, _, _, conv = solve_linking(
            problem,
            draw.reshape(-1),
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

    return jax.vmap(one)(draws, start)


def transform_draws(draws: Array, constants: Array) -> Array:
    r"""Put 2PL draws on the target scale: :math:`a^*=a/A_s`, :math:`d^*=d-aB_s/A_s`.

    The slope–intercept transform of :func:`flexpyirt._linking.transform_kernel_params` under
    :math:`\theta^*=A\theta+B` (Kolen & Brennan, 2014), one :math:`(A_s,B_s)` per draw.

    Parameters
    ----------
    draws : Array, shape (S, J, 2)
        :math:`(a, d)` of each item in each draw.
    constants : Array, shape (S, 2)
        :math:`(A_s, B_s)` of each draw.

    Returns
    -------
    Array, shape (S, J, 2)
    """
    a_const = constants[:, 0, None]
    b_const = constants[:, 1, None]
    slope = draws[..., 0] / a_const
    return jnp.stack([slope, draws[..., 1] - slope * b_const], axis=-1)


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
