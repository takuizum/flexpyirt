r"""Information, expected-score and summed-score EAP kernels (Core layer, DESIGN.md §18.2, §18.3).

Pure JAX functions on :class:`~flexpyirt._core.CompiledProblem` pytrees. The information
kernel serves unidimensional and multidimensional models (§18.3); the summed-score EAP is
unidimensional. The item information comes from automatic differentiation of the category
log-probabilities of each item kernel; there are no hand-written item-family derivatives.
"""

from __future__ import annotations

import math
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from flexpyirt._core import (
    CompiledProblem,
    _copula_cell_tables,
    _expand,
    _item_log_probs,
    _latent_log_weights,
    _regression_log_weights,
    testlet_information,
)
from flexpyirt.items import ItemKernel
from flexpyirt.sumscore import summed_score_distribution

__all__ = ["category_probabilities", "item_curves", "summed_score_eap"]


def item_curves(prob: CompiledProblem, eta: Array, theta: Array) -> tuple[Array, Array]:
    r"""Return the item information matrices and expected item scores of every group.

    .. math::
        \mathbf I_j(\boldsymbol\theta)=\sum_{k=0}^{K_j-1}P_{jk}(\boldsymbol\theta)\,
            \nabla\log P_{jk}(\boldsymbol\theta)\,\nabla\log P_{jk}(\boldsymbol\theta)^\top,
        \qquad E_j(\boldsymbol\theta)=\sum_{k=0}^{K_j-1}k\,P_{jk}(\boldsymbol\theta)

    (Birnbaum, 1968; Samejima, 1969; Reckase, 2009). ``theta`` has shape ``(T, D)`` with ``D``
    the number of factors of the model (``D = 1`` for unidimensional models). The information
    has shape ``(G, T, J, D, D)`` and the expected score ``(G, T, J)``, items in column order.
    """
    n_items = prob.y.shape[1]
    n_points, n_dims = theta.shape
    information = jnp.zeros((prob.n_groups, n_points, n_items, n_dims, n_dims), dtype=theta.dtype)
    expected = jnp.zeros((prob.n_groups, n_points, n_items), dtype=theta.dtype)
    for fam in prob.families:
        xi = _expand(eta, fam.fixed_values, fam.free_index)  # (G, J_f, P_f)
        scores = jnp.arange(fam.kernel.n_categories, dtype=theta.dtype)

        def at_theta(
            t: Array, p: Array, k: ItemKernel = fam.kernel, s: Array = scores
        ) -> tuple[Array, Array]:
            def log_prob_at(u: Array) -> Array:
                return k.log_prob(u.reshape(1, -1), p)[0]

            log_p = log_prob_at(t)
            d_log_p = jax.jacfwd(log_prob_at)(t)  # (K, D)
            p_cat = jnp.exp(log_p)
            matrix = jnp.einsum("k,km,kn->mn", p_cat, d_log_p, d_log_p)
            # Exactly symmetric (the contraction order may differ in the last bit).
            return 0.5 * (matrix + matrix.T), jnp.sum(s * p_cat)

        def per_item(p: Array) -> tuple[Array, Array]:
            return jax.vmap(lambda t: at_theta(t, p))(theta)

        info_f, exp_f = jax.vmap(jax.vmap(per_item))(xi)  # (G, J_f, T, D, D), (G, J_f, T)
        information = information.at[:, :, fam.columns].set(jnp.swapaxes(info_f, 1, 2))
        expected = expected.at[:, :, fam.columns].set(jnp.swapaxes(exp_f, 1, 2))
    return information, expected


def testlet_information_curve(prob: CompiledProblem, eta: Array, theta: Array) -> Array:
    """``(G, T)`` information of the testlets' joint responses at ``theta`` ``(T,)`` (§40.6).

    See :func:`flexpyirt._core.testlet_information`; 0 without testlets.
    """
    groups = jnp.arange(prob.n_groups)
    return jax.vmap(lambda g: jax.vmap(lambda t: testlet_information(prob, eta, t, g))(theta))(
        groups
    )


def category_probabilities(prob: CompiledProblem, eta: Array, theta: Array) -> Array:
    r"""Return the category probabilities :math:`P_{jk}(\theta)` of every group at ``theta``.

    .. math::
        P_{jk}(\theta)=\Pr(Y_j=k\mid\theta),\qquad k=0,\dots,K_j-1

    from each item kernel (the trace lines of Lord, 1980). ``theta`` has shape ``(T,)``; the
    result has shape ``(G, T, J, K_max)`` with items in column order and categories above an
    item's own :math:`K_j-1` padded with 0.
    """
    n_items = prob.y.shape[1]
    k_max = max(fam.kernel.n_categories for fam in prob.families)
    out = jnp.zeros((prob.n_groups, theta.shape[0], n_items, k_max), dtype=theta.dtype)
    for fam in prob.families:
        xi = _expand(eta, fam.fixed_values, fam.free_index)  # (G, J_f, P_f)

        def per_item(p: Array, k: ItemKernel = fam.kernel) -> Array:
            return jnp.exp(k.log_prob(theta.reshape(-1, 1), p))  # (T, K_f)

        p_f = jax.vmap(jax.vmap(per_item))(xi)  # (G, J_f, T, K_f)
        out = out.at[:, :, fam.columns, : fam.kernel.n_categories].set(jnp.swapaxes(p_f, 1, 2))
    return out


def _collapse_testlets(
    prob: CompiledProblem, eta: Array, log_probs: list[Array], probs: Array
) -> Array:
    r"""Replace the items of each testlet by one pseudo-item scored by their sum (§40.6).

    Under a copula the testlet's items are not independent given :math:`\theta`, but the
    testlets and the other items are. The Lord–Wingersky recursion then runs over the items
    outside testlets and, for each testlet, the distribution of its summed score
    :math:`P(\sum_{j\in c}Y_j=s\mid\theta)` from the cell table. ``probs`` is
    ``(G, Q, J, K)``; the result is ``(G, Q, J + C, K')``, where the testlet items always score
    0 and ``C`` pseudo-items are appended.
    """
    tables = _copula_cell_tables(prob, eta, log_probs)  # per testlet (G, Q, K_1, ..., K_m)
    widths = [sum(k - 1 for k in table.shape[2:]) + 1 for table in tables]
    k_new = max(probs.shape[-1], *widths)
    probs = jnp.pad(probs, ((0, 0), (0, 0), (0, len(tables)), (0, k_new - probs.shape[-1])))
    n_items = prob.y.shape[1]
    for c, (block, table, width) in enumerate(zip(prob.copulas, tables, widths, strict=True)):
        sizes = table.shape[2:]
        scores = np.sum(np.stack(np.unravel_index(np.arange(math.prod(sizes)), sizes)), axis=0)
        to_score = jnp.asarray(np.eye(width)[scores], dtype=probs.dtype)  # (cells, width)
        cells = table.reshape(*table.shape[:2], -1)
        cells = cells / jnp.sum(cells, axis=-1, keepdims=True)
        degenerate = jnp.zeros(k_new, dtype=probs.dtype).at[0].set(1.0)
        probs = probs.at[:, :, block.member_columns, :].set(degenerate)
        probs = probs.at[:, :, n_items + c, :width].set(cells @ to_score)
    return probs


def score_block_probabilities(prob: CompiledProblem, eta: Array, theta: Array) -> Array:
    """Category probabilities of the independent score blocks at ``theta`` ``(T,)`` (§40.6).

    :func:`category_probabilities` without testlets; otherwise ``(G, T, J + C, K')`` with the
    testlet items scoring 0 and one pseudo-item per testlet (:func:`_collapse_testlets`).
    """
    probs = category_probabilities(prob, eta, theta)
    if not prob.copulas:
        return probs
    at_theta = replace(prob, nodes=theta.reshape(-1, 1))
    return _collapse_testlets(at_theta, eta, _item_log_probs(at_theta, eta), probs)


def summed_score_likelihood(prob: CompiledProblem, eta: Array) -> Array:
    r"""``(G, Q, S)`` Lord–Wingersky likelihood :math:`L_g(s\mid\theta_q)` of every summed score.

    ``S = J (K_max - 1) + 1``; testlets with a copula enter as one composite item each.
    """
    n_items = prob.y.shape[1]
    n_nodes = prob.nodes.shape[0]
    k_max = max(fam.kernel.n_categories for fam in prob.families)
    probs = jnp.zeros((prob.n_groups, n_nodes, n_items, k_max), dtype=prob.nodes.dtype)
    log_probs = _item_log_probs(prob, eta)
    for fam, log_p in zip(prob.families, log_probs, strict=True):
        p_f = jnp.exp(jnp.swapaxes(log_p, 1, 2))  # (G, Q, J_f, K_f)
        probs = probs.at[:, :, fam.columns, : fam.kernel.n_categories].set(p_f)
    n_scores = n_items * (k_max - 1) + 1
    if prob.copulas:
        probs = _collapse_testlets(prob, eta, log_probs, probs)
    lik = summed_score_distribution(probs)[..., :n_scores]  # (G, Q, S)
    out: Array = lik
    return out


def summed_score_eap(prob: CompiledProblem, eta: Array) -> tuple[Array, Array, Array]:
    r"""Return the summed-score distribution, EAP and posterior SD of every group.

    With the quadrature nodes :math:`\theta_q`, the latent weights :math:`w_{gq}` and the
    Lord–Wingersky likelihood :math:`L_g(s\mid\theta_q)`
    (:func:`~flexpyirt.sumscore.summed_score_distribution`),

    .. math::
        P_g(s)=\sum_qL_g(s\mid\theta_q)w_{gq},\qquad
        \hat\theta_g(s)=\frac{\sum_q\theta_qL_g(s\mid\theta_q)w_{gq}}{P_g(s)},\qquad
        \mathrm{SD}_g(s)^2=\frac{\sum_q(\theta_q-\hat\theta_g(s))^2L_g(s\mid\theta_q)w_{gq}}{P_g(s)}

    (Thissen, Pommerich, Billeaud & Williams, 1995). The three results have shape
    ``(G, J (K_max - 1) + 1)``; scores above the largest possible score have probability 0, and
    scores with probability 0 have NaN EAP and SD.
    """
    lik = summed_score_likelihood(prob, eta)  # (G, Q, S)
    weights = jnp.exp(_latent_log_weights(prob, eta))
    weights = weights / jnp.sum(weights, axis=1, keepdims=True)
    joint = lik * weights[:, :, None]
    nodes = prob.nodes[:, 0]
    p_score = jnp.sum(joint, axis=1)  # (G, S)
    positive = p_score > 0.0
    denom = jnp.where(positive, p_score, 1.0)
    mean = jnp.einsum("q,gqs->gs", nodes, joint) / denom
    var = jnp.sum((nodes[None, :, None] - mean[:, None, :]) ** 2 * joint, axis=1) / denom
    sd = jnp.sqrt(jnp.maximum(var, 0.0))
    return p_score, jnp.where(positive, mean, jnp.nan), jnp.where(positive, sd, jnp.nan)


def summed_score_eap_by_pattern(
    prob: CompiledProblem, eta: Array, sums: Array
) -> tuple[Array, Array]:
    r"""``(P,)`` summed-score EAP and posterior SD with each pattern's own prior (§34.14).

    Under a latent regression the prior of pattern :math:`p` is :math:`w_{pq}`
    (:func:`~flexpyirt._core._regression_log_weights`), so

    .. math::
        \hat\theta_p=\frac{\sum_q\theta_qL_{g(p)}(s_p\mid\theta_q)w_{pq}}
            {\sum_qL_{g(p)}(s_p\mid\theta_q)w_{pq}}

    with the summed score :math:`s_p` of the pattern: the posterior given the summed score and
    the covariates (Thissen, Pommerich, Billeaud & Williams, 1995; Mislevy, 1985).
    """
    lik = summed_score_likelihood(prob, eta)  # (G, Q, S)
    own = lik[prob.group, :, sums]  # (P, Q)
    joint = own * jnp.exp(_regression_log_weights(prob, eta))
    total = jnp.sum(joint, axis=1)
    positive = total > 0.0
    denom = jnp.where(positive, total, 1.0)
    nodes = prob.nodes[:, 0] if prob.nodes.ndim == 2 else prob.nodes
    mean = joint @ nodes / denom
    var = jnp.sum((nodes[None, :] - mean[:, None]) ** 2 * joint, axis=1) / denom
    return (
        jnp.where(positive, mean, jnp.nan),
        jnp.where(positive, jnp.sqrt(jnp.maximum(var, 0.0)), jnp.nan),
    )
