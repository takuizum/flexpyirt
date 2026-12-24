r"""Adaptive quasi-Monte Carlo quadrature: per-pattern nodes for many factors (DESIGN.md §41.11).

Each response pattern :math:`p` gets its own nodes
:math:`\boldsymbol\theta_{pq}=\hat{\boldsymbol\mu}_p+\hat{\mathbf L}_p\mathbf z_q`, with the
standard QMC points :math:`\mathbf z_q` and the posterior mean and Cholesky factor of the
posterior covariance of :math:`p` (Schilling & Bock, 2005, with QMC points). The weights are the
importance weights

.. math::
    \log w_{pq}=-\log Q+\tfrac D2\log2\pi+\tfrac12\lVert\mathbf z_q\rVert^2
    +\log|\hat{\mathbf L}_p|+\log\phi(\boldsymbol\theta_{pq};\boldsymbol\mu,\boldsymbol\Sigma),

so :math:`\tilde L_p=\sum_q w_{pq}L_p(\boldsymbol\theta_{pq})` estimates the marginal likelihood
of :math:`p`. Within a stage the nodes are fixed, so the stage's discretized likelihood is a
fixed smooth function, maximized by L-BFGS on JAX gradients; the centers move only between
stages: each stage centers every pattern at
its MAP estimate with the inverse negative Hessian (Laplace) under the current parameters. The
Laplace centers are deterministic; recentering on importance-sampled posterior moments was less
accurate (their covariance is biased low with few points, which narrows the proposal). The
latent distribution has no free parameters here (exploratory models, or
confirmatory models with fixed means, variances and correlations).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax import Array
from scipy.stats import qmc

from flexpyirt._compile import LATENT_ITEM, Prepared
from flexpyirt._scoring import _mvn_mean_cov
from flexpyirt.errors import ConvergenceWarning, FlexpyirtWarning, SpecificationError
from flexpyirt.items import ItemKernel
from flexpyirt.priors import eval_log_prior

if TYPE_CHECKING:
    from flexpyirt.method import BAEM
    from flexpyirt.model import Model
    from flexpyirt.quadrature import Quadrature
    from flexpyirt.result import FitResult

__all__ = [
    "adaptive_eap",
    "adaptive_loglik",
    "adaptive_plausible_values",
    "adaptive_point_scores",
    "fit_adaptive",
    "standard_points",
]

# Scrambling seed of the QMC sequence: fixed, so a fit is deterministic (DESIGN.md §41.11).
_SEED = 20261201
# Memory target per block of patterns (float64 entries of the (B, Q, J, K) item tables).
_BLOCK_ENTRIES = 2**24
# Newton iterations for the stage-1 centers (MAP per pattern).
_MAP_STEPS = 40
# A pattern whose effective sample size falls below this fraction of Q gives a warning.
_ESS_WARN_FRACTION = 0.05


def standard_points(n_points: int, n_factors: int, sequence: str = "sobol") -> np.ndarray:
    r"""Return ``(Q, D)`` standard normal QMC points :math:`\mathbf z_q=\Phi^{-1}(\mathbf u_q)`.

    Scrambled Sobol (Owen scrambling; Sobol', 1967) or scrambled Halton points with a fixed seed,
    from ``scipy.stats.qmc``; scrambling keeps high-dimensional projections uniform and avoids
    the point at the origin of the cube.
    """
    if sequence == "sobol":
        engine: qmc.QMCEngine = qmc.Sobol(n_factors, scramble=True, seed=_SEED)
    elif sequence == "halton":
        engine = qmc.Halton(n_factors, scramble=True, seed=_SEED)
    else:
        raise SpecificationError(f"Unknown QMC sequence {sequence!r}.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Sobol balance warning for non-powers of two
        u = engine.random(n_points)
    u = np.clip(u, 1e-12, 1.0 - 1e-12)
    from scipy.special import ndtri

    z: np.ndarray = ndtri(u)
    return z


@dataclass(frozen=True)
class _Family:
    """Items sharing one kernel: column indices, free map and fixed values per group."""

    kernel: ItemKernel
    columns: np.ndarray  # (J_f,)
    free_index: np.ndarray  # (G, J_f, P_f), -1 for fixed
    fixed: np.ndarray  # (G, J_f, P_f)


@dataclass(frozen=True)
class _Latent:
    """Normal latent parameters per group, in ``latent_param_names`` order (DESIGN.md §41.11)."""

    free_index: np.ndarray  # (G, L), -1 for fixed
    fixed: np.ndarray  # (G, L)
    n_factors: int


def _group_names(model: Model, table: pd.DataFrame) -> tuple[str, ...]:
    """Return the groups in code order (the model's groups, or the single group)."""
    if model.groups is not None:
        return tuple(name for name, _ in model.groups)
    return (str(table["group"].iloc[0]),)


def _families(model: Model, table: pd.DataFrame) -> list[_Family]:
    groups = _group_names(model, table)
    rows = table[table["item"] != LATENT_ITEM]
    lookup = {
        (str(g), i, p): (bool(f), int(fid), float(v))
        for g, i, p, f, fid, v in zip(
            rows["group"],
            rows["item"],
            rows["param"],
            rows["free"],
            rows["free_id"],
            rows["value"],
            strict=True,
        )
    }
    by_kernel: dict[ItemKernel, list[int]] = {}
    for j, (_, item_model) in enumerate(model.items):
        by_kernel.setdefault(model.item_kernel(item_model), []).append(j)
    out = []
    for kernel, cols in by_kernel.items():
        names = kernel.param_names
        free_index = np.full((len(groups), len(cols), len(names)), -1, dtype=int)
        fixed = np.zeros((len(groups), len(cols), len(names)))
        for gi, g in enumerate(groups):
            for a, j in enumerate(cols):
                item = model.item_names[j]
                for b, p in enumerate(names):
                    is_free, fid, val = lookup[(g, item, p)]
                    fixed[gi, a, b] = val
                    if is_free:
                        free_index[gi, a, b] = fid
        out.append(_Family(kernel, np.asarray(cols), free_index, fixed))
    return out


def _latent(model: Model, table: pd.DataFrame) -> _Latent:
    """Latent parameter map of a multidimensional Normal model, free or fixed per group."""
    from flexpyirt.latent import latent_param_names

    groups = _group_names(model, table)
    d = model.n_factors
    names = latent_param_names(d)
    rows = table[table["item"] == LATENT_ITEM]
    lookup = {
        (str(g), p): (bool(f), int(fid), float(v))
        for g, p, f, fid, v in zip(
            rows["group"], rows["param"], rows["free"], rows["free_id"], rows["value"], strict=True
        )
    }
    free_index = np.full((len(groups), len(names)), -1, dtype=int)
    fixed = np.zeros((len(groups), len(names)))
    for gi, g in enumerate(groups):
        for k, p in enumerate(names):
            is_free, fid, val = lookup[(g, p)]
            fixed[gi, k] = val
            if is_free:
                free_index[gi, k] = fid
    return _Latent(free_index, fixed, d)


def _latent_moments(model: Model, table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return the first group's latent mean and covariance at the table's values."""
    lat = _latent(model, table)
    mean, cov = _mvn_mean_cov(jnp.asarray(lat.fixed[0]), lat.n_factors)
    return np.asarray(mean), np.asarray(cov)


def _take(free_index: np.ndarray, fixed: np.ndarray, eta: Array) -> Array:
    free = jnp.asarray(free_index >= 0)
    idx = jnp.asarray(np.where(free_index >= 0, free_index, 0))
    return jnp.where(free, eta[idx], jnp.asarray(fixed))


def _item_params(families: list[_Family], eta: Array) -> list[Array]:
    """Item parameters per family, ``(G, J_f, P_f)``; shared free indices map to one value."""
    return [_take(fam.free_index, fam.fixed, eta) for fam in families]


def _latent_params(latent: _Latent, eta: Array) -> Array:
    """Latent parameters per group, ``(G, L)``."""
    return _take(latent.free_index, latent.fixed, eta)


def _mvn(params: Array, n_factors: int) -> tuple[Array, Array]:
    r"""Mean and Cholesky factor of :math:`\Sigma_{ij}=\rho_{ij}\sqrt{v_iv_j}` (NaN if not PD)."""
    mean, cov = _mvn_mean_cov(params, n_factors)
    chol: Array = jnp.linalg.cholesky(cov)
    return mean, chol


def _pattern_loglik(families: list[_Family], params: list[Array], y: Array, nodes: Array) -> Array:
    r"""Return :math:`\log L_p(\boldsymbol\theta_{pq})`, ``(B, Q)``, for patterns ``y`` ``(B, J)``.

    ``params`` are one group's item parameters, ``(J_f, P_f)`` per family; ``nodes`` is
    ``(B, Q, D)``; missing responses (``-1``) contribute nothing.
    """
    b, q, d = nodes.shape
    flat = nodes.reshape(b * q, d)
    total = jnp.zeros((b, q), dtype=nodes.dtype)
    for fam, par in zip(families, params, strict=True):
        logp = jax.vmap(fam.kernel.log_prob, in_axes=(None, 0))(flat, par)  # (J_f, BQ, K)
        logp = logp.reshape(len(fam.columns), b, q, -1)
        y_f = y[:, fam.columns].T  # (J_f, B)
        picked = jnp.take_along_axis(logp, jnp.maximum(y_f, 0)[:, :, None, None], axis=3)[..., 0]
        total = total + jnp.sum(jnp.where((y_f >= 0)[:, :, None], picked, 0.0), axis=0)
    return total


def _log_mvn(theta: Array, mean: Array, chol: Array) -> Array:
    """Log density of ``N(mean, chol chol^T)`` at ``theta`` ``(..., D)``."""
    diff = theta - mean
    sol = jax.scipy.linalg.solve_triangular(chol, diff.reshape(-1, diff.shape[-1]).T, lower=True)
    quad = jnp.sum(sol**2, axis=0).reshape(diff.shape[:-1])
    d = theta.shape[-1]
    return -0.5 * quad - jnp.sum(jnp.log(jnp.diag(chol))) - 0.5 * d * math.log(2.0 * math.pi)


class _Model(NamedTuple):
    """What the objective needs besides the stage: item families, latent map and priors."""

    families: list[_Family]
    latent: _Latent
    prior_kind: Array  # (n_free,)
    prior_p1: Array
    prior_p2: Array


class _Stage(NamedTuple):
    """Fixed nodes of one stage, blocked: ``(n_blocks, B, ...)``; each block is one group."""

    y: Array  # (nb, B, J) int
    counts: Array  # (nb, B)
    group: Array  # (nb,) int
    nodes: Array  # (nb, B, Q, D)
    log_proposal: Array  # (nb, B, Q): -log Q + D/2 log 2 pi + |z|^2/2 + log|s L_p|


def _blocks(n_patterns: int, n_points: int, n_items: int, n_cat: int) -> int:
    return max(1, min(n_patterns, _BLOCK_ENTRIES // max(1, n_points * n_items * n_cat)))


def _make_stage(
    y_blocks: Array, counts: Array, group: Array, mu: Array, chol: Array, z: Array
) -> _Stage:
    nodes = mu[:, :, None, :] + jnp.einsum("nbde,qe->nbqd", chol, z)
    q = z.shape[0]
    log_det = jnp.sum(jnp.log(jnp.diagonal(chol, axis1=-2, axis2=-1)), axis=-1)
    d = z.shape[1]
    base = (
        -math.log(q)
        + 0.5 * d * math.log(2.0 * math.pi)
        + 0.5 * jnp.sum(z**2, axis=1)[None, None, :]
        + log_det[:, :, None]
    )
    return _Stage(y_blocks, counts, group, nodes, base)


def _loglik_terms(mod: _Model, stage: _Stage, eta: Array) -> tuple[Array, Array]:
    r"""Return per-pattern log marginal likelihoods ``(nb, B)`` and log joints ``(nb, B, Q)``.

    The joint adds :math:`\log\phi(\boldsymbol\theta_{pq};\boldsymbol\mu_g,\boldsymbol\Sigma_g)`
    at the current latent parameters to the stage's fixed proposal terms, so free latent means,
    variances and correlations enter the importance weights (DESIGN.md §41.11).
    """
    params = _item_params(mod.families, eta)
    lat = _latent_params(mod.latent, eta)
    d = mod.latent.n_factors

    def one(args: tuple[Array, Array, Array, Array]) -> tuple[Array, Array]:
        y, g, nodes, base = args
        mean, chol = _mvn(lat[g], d)
        par_g = [p[g] for p in params]
        joint = base + _log_mvn(nodes, mean, chol) + _pattern_loglik(mod.families, par_g, y, nodes)
        return jax.scipy.special.logsumexp(joint, axis=1), joint

    # Checkpointed so that reverse-mode derivatives keep one block of residuals at a time.
    out: tuple[Array, Array] = jax.lax.map(
        jax.checkpoint(one), (stage.y, stage.group, stage.nodes, stage.log_proposal)
    )
    return out


def _log_prior(mod: _Model, eta: Array) -> Array:
    if eta.shape[0] == 0:
        return jnp.zeros(())
    return jnp.sum(eval_log_prior(eta, mod.prior_kind, mod.prior_p1, mod.prior_p2))


def _marginal_loglik(mod: _Model, stage: _Stage, eta: Array) -> Array:
    ll, _ = _loglik_terms(mod, stage, eta)
    return jnp.sum(stage.counts * ll)


def _log_posterior(mod: _Model, stage: _Stage, eta: Array) -> Array:
    """Return the stage's objective: discretized log-likelihood plus log priors (§4.7)."""
    return _marginal_loglik(mod, stage, eta) + _log_prior(mod, eta)


def _hessian(mod: _Model, stage: _Stage, eta: Array) -> Array:
    """Hessian of the stage's log posterior, one column (a JVP of the gradient) at a time.

    ``jax.hessian`` pushes every tangent through at once, which multiplies the memory of the
    pattern blocks by the number of parameters.
    """
    grad = jax.grad(partial(_log_posterior, mod, stage))

    def column(v: Array) -> Array:
        tangent: Array = jax.jvp(grad, (eta,), (v,))[1]
        return tangent

    cols: Array = jax.lax.map(column, jnp.eye(eta.shape[0], dtype=eta.dtype))
    sym: Array = 0.5 * (cols + cols.T)
    return sym


def _pattern_scores(mod: _Model, stage: _Stage, eta: Array) -> Array:
    r"""Per-pattern scores :math:`\mathbf s_p=\nabla\log\tilde L_p`, ``(nb, B, n_free)``.

    Forward mode, one block at a time (a JVP per parameter): the scores of the sandwich and
    cross-product covariances (DESIGN.md §17.5, §41.11).
    """

    def block(args: tuple[Array, Array, Array, Array]) -> Array:
        y, g, nodes, base = args
        one = _Stage(y[None], jnp.ones((1, y.shape[0])), g[None], nodes[None], base[None])

        def ll(e: Array) -> Array:
            return _loglik_terms(mod, one, e)[0][0]

        jac: Array = jax.jacfwd(ll)(eta)
        return jac

    out: Array = jax.lax.map(block, (stage.y, stage.group, stage.nodes, stage.log_proposal))
    return out


def _posterior_moments(mod: _Model, stage: _Stage, eta: Array) -> tuple[Array, Array]:
    """Posterior means ``(nb, B, D)`` and covariances ``(nb, B, D, D)`` on the stage's nodes."""
    ll, joint = _loglik_terms(mod, stage, eta)
    w = jnp.exp(joint - ll[..., None])
    mu = jnp.einsum("nbq,nbqd->nbd", w, stage.nodes)
    diff = stage.nodes - mu[:, :, None, :]
    cov = jnp.einsum("nbq,nbqd,nbqe->nbde", w, diff, diff)
    return mu, cov


def _ess(mod: _Model, stage: _Stage, eta: Array) -> Array:
    ll, joint = _loglik_terms(mod, stage, eta)
    w = jnp.exp(joint - ll[..., None])
    return 1.0 / jnp.sum(w**2, axis=-1)


def _one_loglik(mod: _Model, params: list[Array], theta: Array, y: Array) -> Array:
    r"""Return :math:`\log L(\boldsymbol\theta\mid y)` of one pattern at one point."""
    return _pattern_loglik(mod.families, params, y[None, :], theta[None, None, :])[0, 0]


def _map_centers(mod: _Model, y_blocks: Array, group: Array, eta: Array) -> tuple[Array, Array]:
    """Stage centers: per-pattern MAP and the inverse negative Hessian (Laplace)."""
    params = _item_params(mod.families, eta)
    lat = _latent_params(mod.latent, eta)
    d = mod.latent.n_factors

    def one(args: tuple[Array, Array]) -> tuple[Array, Array]:
        y, g = args
        mean, chol = _mvn(lat[g], d)
        par_g = [p[g] for p in params]

        def log_post(theta: Array) -> Array:
            return _one_loglik(mod, par_g, theta, y) + _log_mvn(theta[None, :], mean, chol)[0]

        def body(_: int, theta: Array) -> Array:
            grad = jax.grad(log_post)(theta)
            hess = jax.hessian(log_post)(theta)
            step = jnp.linalg.solve(-hess, grad)
            step = jnp.where(jnp.all(jnp.isfinite(step)), step, 0.1 * grad)
            f0 = log_post(theta)

            def cond(k: Array) -> Array:
                fc = log_post(theta + 2.0 ** (-k.astype(theta.dtype)) * step)
                return (k < 20) & ~(jnp.isfinite(fc) & (fc >= f0))

            k = jax.lax.while_loop(cond, lambda k: k + 1, jnp.asarray(0))
            return jnp.where(k < 20, theta + 2.0 ** (-k.astype(theta.dtype)) * step, theta)

        theta = jax.lax.fori_loop(0, _MAP_STEPS, body, mean)
        hess = jax.hessian(log_post)(theta)
        cov = jnp.linalg.inv(-hess)
        cov = 0.5 * (cov + cov.T)
        ok = jnp.all(jnp.isfinite(cov)) & jnp.all(jnp.linalg.eigvalsh(cov) > 0)
        prior_cov = chol @ chol.T
        return theta, jnp.where(ok, cov, prior_cov)

    nb, b = y_blocks.shape[:2]
    flat_y = y_blocks.reshape(-1, y_blocks.shape[-1])
    flat_g = jnp.repeat(group, b)
    mu, cov = jax.lax.map(one, (flat_y, flat_g))
    return mu.reshape(nb, b, d), cov.reshape(nb, b, d, d)


def _cholesky(cov: Array) -> Array:
    d = cov.shape[-1]
    sym = 0.5 * (cov + jnp.swapaxes(cov, -1, -2)) + 1e-10 * jnp.eye(d)
    chol: Array = jnp.linalg.cholesky(sym)
    return chol


class _Patterns(NamedTuple):
    """Unique (group, pattern) rows, blocked so that each block holds one group's patterns."""

    y: Array  # (nb, B, J)
    counts: Array  # (nb, B): sum of the rows' weights
    group: Array  # (nb,)
    position: np.ndarray  # (N,): row -> flat position (block * B + slot)


def _pack(
    y: np.ndarray,
    group: np.ndarray,
    weights: np.ndarray | None,
    n_groups: int,
    block_size: int | None,
    n_points: int,
    n_cat: int,
) -> _Patterns:
    """Compress rows to (group, pattern) cells and block them per group (DESIGN.md §17.4)."""
    w = np.ones(y.shape[0]) if weights is None else np.asarray(weights, dtype=float)
    keyed = np.column_stack([group.astype(int), y.astype(int)])
    uniq, inverse = np.unique(keyed, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    counts = np.bincount(inverse, weights=w, minlength=uniq.shape[0]).astype(float)
    per_group = [np.flatnonzero(uniq[:, 0] == g) for g in range(n_groups)]
    largest = max((len(rows) for rows in per_group), default=1)
    block = block_size or _blocks(max(1, largest), n_points, y.shape[1], n_cat)
    ys, cs, gs = [], [], []
    position = np.zeros(uniq.shape[0], dtype=int)
    n_blocks = 0
    for g, rows in enumerate(per_group):
        if rows.size == 0:
            continue
        nb = -(-rows.size // block)
        pad = nb * block - rows.size
        ys.append(np.concatenate([uniq[rows, 1:], np.full((pad, y.shape[1]), -1, dtype=int)]))
        cs.append(np.concatenate([counts[rows], np.zeros(pad)]))
        gs.extend([g] * nb)
        position[rows] = n_blocks * block + np.arange(rows.size)
        n_blocks += nb
    y_all = np.concatenate(ys).reshape(n_blocks, block, y.shape[1])
    c_all = np.concatenate(cs).reshape(n_blocks, block)
    return _Patterns(
        jnp.asarray(y_all),
        jnp.asarray(c_all),
        jnp.asarray(np.asarray(gs, dtype=int)),
        position[inverse],
    )


def _priors(table: pd.DataFrame, n_free: int) -> tuple[Array, Array, Array]:
    """Return the encoded priors of the free parameters (one per free index; DESIGN.md §4.7)."""
    from flexpyirt.priors import encode_prior

    kind = np.zeros(n_free, dtype=np.int32)
    p1 = np.zeros(n_free)
    p2 = np.ones(n_free)
    free = table[table["free"].astype(bool)].drop_duplicates("free_id")
    for fid, pri in zip(free["free_id"], free["prior"], strict=True):
        k, a, b = encode_prior(pri)
        kind[int(fid)], p1[int(fid)], p2[int(fid)] = k, a, b
    return jnp.asarray(kind), jnp.asarray(p1), jnp.asarray(p2)


# Finite bounds are moved inside by this much (relative) for L-BFGS-B, whose bounds are closed:
# a variance of exactly 0 or an asymptote of exactly 0 or 1 has no finite log-likelihood.
_BOUND_MARGIN = 1e-8


def _bounds(table: pd.DataFrame, n_free: int) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper bounds of the free parameters (open bounds moved slightly inside)."""
    lo = np.full(n_free, -np.inf)
    hi = np.full(n_free, np.inf)
    free = table[table["free"].astype(bool)]
    for fid, a, b in zip(free["free_id"], free["lower"], free["upper"], strict=True):
        lo[int(fid)] = max(lo[int(fid)], float(a))
        hi[int(fid)] = min(hi[int(fid)], float(b))
    fin_lo, fin_hi = np.isfinite(lo), np.isfinite(hi)
    lo[fin_lo] += _BOUND_MARGIN * (1.0 + np.abs(lo[fin_lo]))
    hi[fin_hi] -= _BOUND_MARGIN * (1.0 + np.abs(hi[fin_hi]))
    return lo, hi


# Proposal scales (DESIGN.md §41.11): the default, and the default when a latent variance or
# correlation is free (their scores weight the posterior tails).
_SCALE = 1.2
_SCALE_FREE_LATENT = 1.5


def resolve_quadrature(quadrature: Quadrature, model: Model, table: pd.DataFrame) -> Quadrature:
    """Return ``quadrature`` with its default ``proposal_scale`` (``None``) resolved."""
    from dataclasses import replace

    if quadrature.proposal_scale is not None:
        return quadrature
    lat = _latent(model, table)
    d = lat.n_factors
    free_shape = bool((lat.free_index[:, d:] >= 0).any())
    return replace(quadrature, proposal_scale=_SCALE_FREE_LATENT if free_shape else _SCALE)


def _model_terms(model: Model, table: pd.DataFrame, n_free: int) -> _Model:
    kind, p1, p2 = _priors(table, n_free)
    return _Model(_families(model, table), _latent(model, table), kind, p1, p2)


def check_adaptive(model: Model, prep: Prepared, *, n_starts: int, se: str | None) -> None:
    """Raise for options adaptive QMC does not support (DESIGN.md §41.11)."""
    if not model.is_multidimensional or model.is_reduced:
        raise SpecificationError(
            "Adaptive QMC quadrature is for exploratory and confirmatory multidimensional models "
            "(not unidimensional, bifactor or two-tier models)."
        )
    if model.is_davidian or model.is_mixture or model.is_empirical_histogram:
        raise SpecificationError(
            "Adaptive QMC quadrature supports Normal latent distributions only."
        )
    latent_rows = prep.table[(prep.table["item"] == LATENT_ITEM) & prep.table["free"]]
    if any(p is not None for p in latent_rows["prior"]):
        raise SpecificationError(
            "Adaptive QMC quadrature does not support priors on latent-distribution parameters "
            "(DESIGN.md §53)."
        )
    if model.has_item_design or model.has_latent_regression:
        raise SpecificationError(
            "Adaptive QMC quadrature does not support item designs or latent regressions."
        )
    if getattr(model, "copulas", None):
        raise SpecificationError("Adaptive QMC quadrature does not support testlet copulas.")
    if se not in (None, "oakes", "hessian", "sandwich", "crossprod"):
        raise SpecificationError(
            "Adaptive QMC quadrature supports se='oakes' or 'hessian' (both are the observed "
            "information of the last stage), 'sandwich', 'crossprod' or None, "
            f"got {se!r}."
        )
    del n_starts, prep


def fit_adaptive(
    model: Model,
    prep: Prepared,
    *,
    method: BAEM,
    quadrature: Quadrature,
    se: str | None,
    eta0: np.ndarray,
    n_starts: int = 1,
    start_scale: float = 0.5,
    key: Array | None = None,
) -> FitResult:
    """Fit ``model`` with adaptive QMC quadrature (DESIGN.md §41.11).

    With ``n_starts > 1`` the stages run from each start in turn (start 1 is ``eta0``, the others
    are perturbed as by BA-EM, DESIGN.md §30.7) and the highest log posterior wins.
    """
    from flexpyirt.result import FitResult

    table = prep.table
    quadrature = resolve_quadrature(quadrature, model, table)
    n_free = int(eta0.shape[0])
    mod = _model_terms(model, table, n_free)
    lo, hi = _bounds(table, n_free)
    n_groups = len(_group_names(model, table))
    n_cat = max(int(f.kernel.n_categories) for f in mod.families)
    pats = _pack(prep.y, prep.group, prep.weights, n_groups, None, quadrature.n_points, n_cat)
    z = jnp.asarray(standard_points(quadrature.n_points, model.n_factors, quadrature.sequence))
    starts_eta = _start_points(eta0, lo, hi, n_starts, start_scale, key)
    runs = [
        _run_stages(mod, pats, z, jnp.asarray(e), lo, hi, method, quadrature) for e in starts_eta
    ]
    starts_table = None
    best = 0
    if n_starts > 1:
        best, starts_table = _choose_start(runs)
    run = runs[best]
    if not run.settled:
        warnings.warn(
            f"Adaptive QMC stages did not settle in {quadrature.max_stages} stages of at most "
            f"{quadrature.stage_iterations} L-BFGS iterations (gain on recentered nodes >= "
            f"{quadrature.stage_tol}).",
            ConvergenceWarning,
            stacklevel=3,
        )
    if not run.converged:
        warnings.warn(
            "The adaptive QMC fit did not converge (L-BFGS and Newton on the last stage, "
            f"tol={method.tol}).",
            ConvergenceWarning,
            stacklevel=3,
        )
    stage, eta, hess_np = run.stage, run.eta, run.hessian
    if model.exploratory:
        from flexpyirt.fit import _reflect_exploratory, _warn_weak_anchors

        reflected = _reflect_exploratory(np.asarray(eta), table, model)
        _warn_weak_anchors(reflected, table, model, stacklevel=4)
        if not np.array_equal(reflected, np.asarray(eta)):
            # A reflection of a factor maps the stage's nodes to their mirror image too.
            slopes_old = _slope_signs(np.asarray(eta), table, model)
            slopes_new = _slope_signs(reflected, table, model)
            flip = np.where(slopes_old * slopes_new < 0, -1.0, 1.0)
            stage = stage._replace(nodes=stage.nodes * jnp.asarray(flip))
            eta = jnp.asarray(reflected)
            hess_np = None
    ess = np.asarray(jax.jit(partial(_ess, mod))(stage, eta))
    valid = np.asarray(pats.counts) > 0
    min_ess = float(ess[valid].min()) if valid.any() else float("nan")
    if min_ess < _ESS_WARN_FRACTION * quadrature.n_points:
        warnings.warn(
            f"The smallest effective number of QMC points of a pattern is {min_ess:.1f} of "
            f"{quadrature.n_points}; the importance weights may have heavy tails. Consider more "
            "points.",
            FlexpyirtWarning,
            stacklevel=3,
        )
    loglik = float(_marginal_loglik(mod, stage, eta))
    log_post = loglik + float(_log_prior(mod, eta))
    vcov = None
    se_values = np.full(n_free, np.nan)
    if se is not None and n_free > 0:
        vcov = _covariance(mod, stage, eta, hess_np, se, prep, pats)
        if vcov is not None:
            se_values = np.sqrt(np.clip(np.diag(vcov), 0.0, None))
    params = table.copy()
    free = params["free"].to_numpy(dtype=bool)
    fid = params["free_id"].to_numpy()
    est = params["value"].to_numpy(dtype=float).copy()
    se_col = np.full(len(params), np.nan)
    eta_np = np.asarray(eta)
    est[free] = eta_np[fid[free]]
    se_col[free] = se_values[fid[free]]
    params["estimate"] = est
    params["se"] = se_col
    hist = pd.DataFrame(run.history, columns=["iter", "stage", "loglik", "max_change"])
    hist["log_posterior"] = hist["loglik"]
    hist["loglik"] = np.nan if mod.prior_kind.any() else hist["loglik"]
    hist["em_evaluations"] = np.arange(1, len(hist) + 1)
    hist["safeguard"] = False
    hist = hist[
        ["iter", "loglik", "log_posterior", "max_change", "em_evaluations", "safeguard", "stage"]
    ]
    return FitResult(
        parameters=params,
        loglik=loglik,
        log_posterior=log_post,
        converged=run.converged,
        n_iter=run.n_iter,
        n_em_evaluations=run.n_iter,
        n_safeguards=0,
        history=hist,
        vcov=vcov,
        se_method=se,
        n_obs=int(prep.y.shape[0]),
        _model=model,
        _eta=eta_np,
        _quadrature=quadrature,
        _method=method,
        _n_clusters=prep.n_clusters if se == "sandwich" else None,
        _starts=starts_table,
    )


class _Run(NamedTuple):
    """The stages from one start."""

    eta: Array
    stage: _Stage
    hessian: np.ndarray | None
    log_posterior: float
    loglik: float
    settled: bool
    converged: bool
    n_iter: int
    history: list[tuple[int, int, float, float]]


def _run_stages(
    mod: _Model,
    pats: _Patterns,
    z: Array,
    eta: Array,
    lo: np.ndarray,
    hi: np.ndarray,
    method: BAEM,
    quadrature: Quadrature,
) -> _Run:
    """Short L-BFGS stages on recentered nodes, then Newton on the last stage (§41.11)."""
    centers = jax.jit(partial(_map_centers, mod))
    make = jax.jit(_make_stage)
    scale = quadrature.proposal_scale
    assert scale is not None
    history: list[tuple[int, int, float, float]] = []
    n_iter_total = 0
    stage = None
    settled = False
    mu, cov = centers(pats.y, pats.group, eta)
    stage_no = 0
    for stage_no in range(1, quadrature.max_stages + 1):
        stage = make(pats.y, pats.counts, pats.group, mu, scale * _cholesky(cov), z)
        eta, start_lp, lp, n_iter, stage_converged = _lbfgs_stage(
            mod, stage, eta, lo, hi, history, stage_no, quadrature.stage_iterations
        )
        n_iter_total += n_iter
        # Settled: on nodes recentered at the current estimate, the stage gained less than
        # stage_tol (or L-BFGS converged with no more gain). The Newton steps below converge from
        # there; L-BFGS alone is slow along the nearly flat rotation directions of exploratory
        # models.
        settled = lp - start_lp < quadrature.stage_tol or (
            stage_converged and lp - start_lp < 10 * quadrature.stage_tol
        )
        if settled or stage_no == quadrature.max_stages:
            break
        mu, cov = centers(pats.y, pats.group, eta)
    assert stage is not None
    converged, eta, lp, n_newton, hess_np = _newton_polish(
        mod, stage, eta, lo, hi, method, history, stage_no
    )
    return _Run(
        eta=eta,
        stage=stage,
        hessian=hess_np,
        log_posterior=lp,
        loglik=float(_marginal_loglik(mod, stage, eta)),
        settled=settled,
        converged=converged,
        n_iter=n_iter_total + n_newton,
        history=history,
    )


def _start_points(
    eta0: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    n_starts: int,
    scale: float,
    key: Array | None,
) -> np.ndarray:
    r"""Return starting values ``(n_starts, n_free)``: ``eta0`` and perturbations (§30.7).

    As :func:`flexpyirt._batch.perturbed_starts`: each free parameter is perturbed by
    :math:`s\,\varepsilon`, :math:`\varepsilon\sim N(0,1)`, on the scale on which its bounds
    vanish, so every start stays inside the bounds.
    """
    out = np.tile(np.asarray(eta0, dtype=float), (n_starts, 1))
    if n_starts <= 1 or eta0.shape[0] == 0:
        return out
    assert key is not None
    from flexpyirt._newton import _to_natural, _to_unconstrained, _transform_kind

    e0 = jnp.asarray(eta0, dtype=float)
    lo_j, hi_j = jnp.asarray(lo), jnp.asarray(hi)
    kind = _transform_kind(jnp.ones(e0.shape, dtype=jnp.bool_), lo_j, hi_j)
    z0 = _to_unconstrained(e0, kind, lo_j, hi_j)
    noise = jax.random.normal(key, (n_starts - 1, e0.shape[0]), dtype=float)
    eta = jax.vmap(lambda v: _to_natural(v, kind, lo_j, hi_j))(z0[None, :] + scale * noise)
    ok = np.isfinite(np.asarray(z0))[None, :] & np.isfinite(np.asarray(eta))
    out[1:] = np.where(ok, np.asarray(eta), out[1:])
    return out


def _choose_start(runs: list[_Run]) -> tuple[int, pd.DataFrame]:
    """Pick the run with the highest log posterior, as BA-EM's multi-start (§30.7)."""
    from flexpyirt.fit import START_TIE_RTOL, START_TIE_TOL

    lp = np.array([r.log_posterior for r in runs])
    conv = np.array([r.converged for r in runs])
    pool = np.flatnonzero(conv & np.isfinite(lp))
    if pool.size == 0:
        pool = np.flatnonzero(np.isfinite(lp))
    if pool.size == 0:
        pool = np.arange(len(runs))
    score = np.where(np.isfinite(lp[pool]), lp[pool], -np.inf)
    top = float(np.max(score))
    tie = max(START_TIE_TOL, START_TIE_RTOL * abs(top)) if np.isfinite(top) else 0.0
    best = int(pool[np.flatnonzero(score >= top - tie)[0]])
    table = pd.DataFrame(
        {
            "start": np.arange(1, len(runs) + 1),
            "loglik": [r.loglik for r in runs],
            "log_posterior": lp,
            "converged": conv,
            "n_iter": [r.n_iter for r in runs],
            "best": np.arange(len(runs)) == best,
        }
    )
    return best, table


def _covariance(
    mod: _Model,
    stage: _Stage,
    eta: Array,
    hess_np: np.ndarray | None,
    se: str,
    prep: Prepared,
    pats: _Patterns,
) -> np.ndarray | None:
    r"""Covariance of the estimates on the last stage's nodes (DESIGN.md §41.11, §17.5).

    ``"oakes"`` / ``"hessian"``: the inverse negative Hessian of the discretized log posterior
    (at its maximum Oakes' identity gives the same matrix for fixed nodes). ``"crossprod"``:
    the inverse of :math:`\sum_p c_p\mathbf s_p\mathbf s_p^\top-\nabla^2\log\pi`.
    ``"sandwich"``: :math:`\mathbf H^{-1}\mathbf B\mathbf H^{-1}` with the meat of BA-EM's
    sandwich — :math:`\sum_i w_i^2\mathbf s_i\mathbf s_i^\top` (unweighted: the counts), or
    :math:`\frac{G}{G-1}\sum_c\mathbf u_c\mathbf u_c^\top`, :math:`\mathbf u_c=\sum_{i\in c}w_i
    \mathbf s_i` with clusters (Binder, 1983) — plus the prior curvature.
    """
    n_free = int(eta.shape[0])
    prior_curv = -np.asarray(jax.hessian(partial(_log_prior, mod))(eta))
    hess = None
    if se in ("oakes", "hessian", "sandwich"):
        hess = (
            hess_np
            if hess_np is not None
            else np.asarray(jax.jit(partial(_hessian, mod))(stage, eta))
        )
    if se in ("crossprod", "sandwich"):
        scores = np.asarray(jax.jit(partial(_pattern_scores, mod))(stage, eta))
        scores = scores.reshape(-1, n_free)
        row_scores = scores[pats.position]  # (N, n_free)
        w = np.ones(prep.y.shape[0]) if prep.weights is None else np.asarray(prep.weights, float)
        if se == "crossprod":
            counts = np.asarray(stage.counts).reshape(-1)
            meat = scores.T @ (counts[:, None] * scores)
        elif prep.cluster is None or prep.n_clusters is None:
            meat = row_scores.T @ ((w**2)[:, None] * row_scores)
        else:
            g = prep.n_clusters
            totals = np.zeros((g, n_free))
            np.add.at(totals, prep.cluster, w[:, None] * row_scores)
            meat = (g / (g - 1)) * totals.T @ totals
        meat = 0.5 * (meat + meat.T) + prior_curv
    try:
        if se == "crossprod":
            vcov = np.linalg.inv(meat)
        else:
            assert hess is not None
            bread = np.linalg.inv(-0.5 * (hess + hess.T))
            vcov = bread @ meat @ bread if se == "sandwich" else bread
    except np.linalg.LinAlgError:
        warnings.warn(
            "The information matrix is singular; standard errors are NaN.",
            FlexpyirtWarning,
            stacklevel=4,
        )
        return None
    out: np.ndarray = 0.5 * (vcov + vcov.T)
    return out


def _slope_signs(eta: np.ndarray, table: pd.DataFrame, model: Model) -> np.ndarray:
    """Return the sign of each factor's slope column sum at ``eta``."""
    from flexpyirt.fit import _slope_matrix

    return np.sign(_slope_matrix(eta, table, model).sum(axis=0))


def _lbfgs_stage(
    mod: _Model,
    stage: _Stage,
    eta: Array,
    lo: np.ndarray,
    hi: np.ndarray,
    history: list[tuple[int, int, float, float]],
    stage_no: int,
    max_iter: int,
) -> tuple[Array, float, float, int, bool]:
    r"""Ascend one stage's discretized log posterior on its fixed nodes by L-BFGS-B.

    Within a stage the objective is a fixed smooth function of the parameters (autodiff
    gradients; scipy's L-BFGS-B within the parameter bounds; a non-finite value, e.g. disordered
    GRM thresholds or a covariance that is not positive definite, is rejected by its line
    search). At most ``max_iter`` iterations: far from the parameters the nodes were centered
    for, the importance weights degenerate and the fixed-node objective can be raised by fitting
    each pattern at a few nodes (a joint-ML-like solution), so the stage stops early and the
    nodes are recentered (DESIGN.md §41.11). Returns ``(eta, objective at the start, objective at
    the end, n_iter, converged)``, ``converged`` meaning that L-BFGS met its own criterion within
    ``max_iter``.
    """
    from scipy.optimize import minimize

    value_and_grad = jax.jit(jax.value_and_grad(partial(_log_posterior, mod), argnums=1))
    total = float(jnp.sum(stage.counts))
    start = float(_log_posterior(mod, stage, eta))
    if int(eta.shape[0]) == 0:
        return eta, start, start, 0, True

    def objective(x: np.ndarray) -> tuple[float, np.ndarray]:
        val, grad = value_and_grad(stage, jnp.asarray(x))
        val_f = float(val)
        if not np.isfinite(val_f):
            return float("inf"), np.zeros_like(x)
        return -val_f / total, -np.asarray(grad) / total

    previous = np.asarray(eta, dtype=float)

    def record(x: np.ndarray) -> None:
        nonlocal previous
        val, _ = value_and_grad(stage, jnp.asarray(x))
        history.append(
            (len(history) + 1, stage_no, float(val), float(np.max(np.abs(x - previous))))
        )
        previous = np.array(x, copy=True)

    x0 = np.clip(np.asarray(eta, dtype=float), lo, hi)
    bounds = [
        (float(a) if np.isfinite(a) else None, float(b) if np.isfinite(b) else None)
        for a, b in zip(lo, hi, strict=True)
    ]
    opt = minimize(
        objective,
        x0,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        callback=record,
        options={"maxiter": max_iter, "gtol": 1e-9, "ftol": 1e-14, "maxcor": 30},
    )
    x = jnp.asarray(opt.x)
    end = float(_log_posterior(mod, stage, x))
    return x, start, end, int(opt.nit), bool(opt.success) and int(opt.nit) < max_iter


def _newton_polish(
    mod: _Model,
    stage: _Stage,
    x: Array,
    lo: np.ndarray,
    hi: np.ndarray,
    method: BAEM,
    history: list[tuple[int, int, float, float]],
    stage_no: int,
) -> tuple[bool, Array, float, int, np.ndarray | None]:
    """Newton steps on the last stage until every coordinate of the step is below ``tol``.

    Steps are halved until they increase the log posterior and stay inside the bounds. Returns
    ``(converged, eta, log posterior, n_steps, hessian)``, the Hessian taken at ``eta``.
    """
    value_and_grad = jax.jit(jax.value_and_grad(partial(_log_posterior, mod), argnums=1))
    hessian = jax.jit(partial(_hessian, mod))
    if int(x.shape[0]) == 0:
        return True, x, float(_log_posterior(mod, stage, x)), 0, np.zeros((0, 0))
    n_iter = 0
    converged = False
    hess = None
    for _ in range(20):
        val, grad = value_and_grad(stage, x)
        hess = np.asarray(hessian(stage, x))
        try:
            step = np.linalg.solve(-hess, np.asarray(grad))
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)) or np.dot(np.asarray(grad), step) <= 0.0:
            break
        if float(np.max(np.abs(step))) < method.tol:
            converged = True
            break
        for k in range(30):
            cand = np.asarray(x) + 2.0**-k * step
            if np.any(cand < lo) or np.any(cand > hi):
                continue
            val_c = float(_log_posterior(mod, stage, jnp.asarray(cand)))
            if np.isfinite(val_c) and val_c >= float(val):
                break
        else:
            break
        history.append(
            (len(history) + 1, stage_no, val_c, float(np.max(np.abs(cand - np.asarray(x)))))
        )
        x = jnp.asarray(cand)
        n_iter += 1
    lp = float(_log_posterior(mod, stage, x))
    return converged, x, lp, n_iter, hess


# ---- scoring ----------------------------------------------------------------------------------


def _scoring_terms(
    fit: FitResult, y: np.ndarray, group: np.ndarray
) -> tuple[_Model, Array, _Patterns, _Stage, Array]:
    """Return the fitted model's terms and a stage centered at each row's Laplace approximation."""
    model = fit._model
    table = fit.parameters.copy()
    table["value"] = table["estimate"]
    eta = jnp.asarray(np.asarray(fit._eta, dtype=float))
    mod = _model_terms(model, table, int(eta.shape[0]))
    quadrature = resolve_quadrature(fit._quadrature, model, table)
    assert quadrature.proposal_scale is not None
    n_cat = max(int(f.kernel.n_categories) for f in mod.families)
    n_groups = len(_group_names(model, table))
    pats = _pack_rows(y, group, n_groups, quadrature.n_points, n_cat)
    z = jnp.asarray(standard_points(quadrature.n_points, model.n_factors, quadrature.sequence))
    mu, cov = jax.jit(partial(_map_centers, mod))(pats.y, pats.group, eta)
    stage = _make_stage(
        pats.y, pats.counts, pats.group, mu, quadrature.proposal_scale * _cholesky(cov), z
    )
    return mod, eta, pats, stage, mu


def _pack_rows(
    y: np.ndarray, group: np.ndarray, n_groups: int, n_points: int, n_cat: int
) -> _Patterns:
    """One slot per row (no compression), blocked per group, for scoring."""
    w = np.ones(y.shape[0])
    order = np.lexsort((np.arange(y.shape[0]), group))
    block = _blocks(max(1, y.shape[0]), n_points, y.shape[1], n_cat)
    ys, cs, gs = [], [], []
    position = np.zeros(y.shape[0], dtype=int)
    n_blocks = 0
    for g in range(n_groups):
        rows = order[group[order] == g]
        if rows.size == 0:
            continue
        nb = -(-rows.size // block)
        pad = nb * block - rows.size
        ys.append(np.concatenate([y[rows], np.full((pad, y.shape[1]), -1, dtype=int)]))
        cs.append(np.concatenate([w[rows], np.zeros(pad)]))
        gs.extend([g] * nb)
        position[rows] = n_blocks * block + np.arange(rows.size)
        n_blocks += nb
    return _Patterns(
        jnp.asarray(np.concatenate(ys).reshape(n_blocks, block, y.shape[1]).astype(int)),
        jnp.asarray(np.concatenate(cs).reshape(n_blocks, block)),
        jnp.asarray(np.asarray(gs, dtype=int)),
        position,
    )


def adaptive_eap(
    fit: FitResult, y: np.ndarray, group: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    r"""EAP estimates and posterior SDs on adaptive nodes for the rows of ``y`` (``-1`` missing).

    Each row's nodes are centered at its MAP estimate with the Laplace covariance (as in the
    fit); the EAP and posterior SD are the importance-weighted moments on those nodes, under the
    row's group's estimated latent distribution (DESIGN.md §41.11).
    """
    group = np.zeros(y.shape[0], dtype=int) if group is None else np.asarray(group, dtype=int)
    mod, eta, pats, stage, _ = _scoring_terms(fit, y.astype(int), group)
    mu, cov = jax.jit(partial(_posterior_moments, mod))(stage, eta)
    d = fit._model.n_factors
    mu_np = np.asarray(mu).reshape(-1, d)[pats.position]
    sd_np = np.sqrt(
        np.clip(
            np.diagonal(np.asarray(cov), axis1=-2, axis2=-1).reshape(-1, d)[pats.position],
            0.0,
            None,
        )
    )
    return mu_np, sd_np


def _info_matrix(mod: _Model, params: list[Array], theta: Array, y: Array) -> Array:
    r"""Observed-item Fisher test information :math:`\mathbf I(\boldsymbol\theta)`, ``(D, D)``.

    As :func:`flexpyirt._scoring._pattern_info_matrix`:
    :math:`\sum_{j:\,y_j\ge0}\sum_kP_{jk}\nabla\log P_{jk}\nabla\log P_{jk}^\top`.
    """
    d = theta.shape[0]
    total = jnp.zeros((d, d), dtype=theta.dtype)
    for fam, par in zip(mod.families, params, strict=True):
        y_f = y[fam.columns]

        def item_info(p: Array, k: ItemKernel = fam.kernel) -> Array:
            def lp_fn(t: Array) -> Array:
                return k.log_prob(t[None, :], p)[0]

            prob = jnp.exp(lp_fn(theta))
            jac = jax.jacfwd(lp_fn)(theta)
            info: Array = jnp.einsum("k,km,kn->mn", prob, jac, jac)
            return info

        infos = jax.vmap(item_info)(par)
        total = total + jnp.sum(jnp.where((y_f >= 0)[:, None, None], infos, 0.0), axis=0)
    return total


def _flags(mod: _Model, y: Array) -> tuple[Array, Array, Array]:
    """``(all_missing, all_low, all_high)`` on raw categories, as mirt does for ``D > 1``."""
    n_obs = jnp.asarray(0, dtype=jnp.int32)
    n_low = jnp.asarray(0, dtype=jnp.int32)
    n_high = jnp.asarray(0, dtype=jnp.int32)
    for fam in mod.families:
        y_f = y[fam.columns]
        obs = y_f >= 0
        n_obs = n_obs + jnp.sum(obs, dtype=jnp.int32)
        n_low = n_low + jnp.sum(obs & (y_f == 0), dtype=jnp.int32)
        n_high = n_high + jnp.sum(obs & (y_f == fam.kernel.n_categories - 1), dtype=jnp.int32)
    return n_obs == 0, (n_obs > 0) & (n_low == n_obs), (n_obs > 0) & (n_high == n_obs)


def _point_scores(
    mod: _Model,
    eta: Array,
    y: Array,
    group: Array,
    start: Array,
    z: Array,
    method: str,
    multimodal: bool = False,
) -> tuple[Array, Array]:
    r"""MAP / ML / WLE estimates and SEs of the rows ``y`` ``(R, J)`` (no quadrature needed).

    The same objectives, Newton iterations and SE rules as the fixed-node multidimensional scorers
    of :mod:`flexpyirt._scoring` (DESIGN.md §15.39, §15.41), started at ``start``. With
    ``multimodal``, when the objective can have several local maxima, a second search starts from
    the best of the points :math:`\boldsymbol\mu_g+\mathbf L_g\mathbf z_q` (the standard points
    ``z`` under the row's group's latent distribution), as the fixed-node scorers do from their
    nodes (DESIGN.md §15.53, §15.55).
    """
    from flexpyirt._scoring import (
        _MAX_THETA,
        _ML_MAX_SE,
        _global_newton_nd,
        _inv_neg_hessian_se,
        _newton_nd,
        concave_kernels,
        start_nodes,
    )

    params = _item_params(mod.families, eta)
    lat = _latent_params(mod.latent, eta)
    d = mod.latent.n_factors
    # ML and MAP search from the standard points too only when log L can be multimodal; WLE
    # whenever multimodal is set (its penalty is not concave).
    concave = not multimodal or concave_kernels(fam.kernel for fam in mod.families)

    def one(args: tuple[Array, Array, Array]) -> tuple[Array, Array]:
        y_p, g_p, t0 = args
        par_g = [p[g_p] for p in params]
        all_missing, all_low, all_high = _flags(mod, y_p)
        all_dims = jnp.ones((d,), dtype=bool)
        prior_mean, prior_chol = _mvn(lat[g_p], d)
        prior_points = prior_mean[None, :] + z @ prior_chol.T  # (Q, D)
        if method == "MAP":
            mean, cov = _mvn_mean_cov(lat[g_p], d)
            prec = jnp.linalg.inv(cov)

            def map_objective(t: Array) -> Array:
                dev = t - mean
                quad: Array = dev @ prec @ dev
                return _one_loglik(mod, par_g, t, y_p) - 0.5 * quad

            if concave:
                theta_hat = _newton_nd(map_objective, t0)
            else:
                theta_hat = _global_newton_nd(map_objective, t0, start_nodes(prior_points))
            h = jax.hessian(map_objective)(theta_hat)
            se, nd = _inv_neg_hessian_se(h, all_dims)
            return theta_hat, jnp.where(nd, se, jnp.nan)
        t0c = jnp.clip(t0, -_MAX_THETA + 1e-3, _MAX_THETA - 1e-3)
        starts = start_nodes(prior_points, _MAX_THETA)
        if method == "ML":

            def ml_objective(t: Array) -> Array:
                return _one_loglik(mod, par_g, t, y_p)

            if concave:
                theta_hat = _newton_nd(ml_objective, t0c, bound=_MAX_THETA)
            else:
                theta_hat = _global_newton_nd(ml_objective, t0c, starts, bound=_MAX_THETA)
            h = jax.hessian(ml_objective)(theta_hat)
            se_full, nd_full = _inv_neg_hessian_se(h, all_dims)
            near = jnp.abs(theta_hat) >= _MAX_THETA - 1e-2
            diverged = near | (nd_full & (se_full > _ML_MAX_SE))
            se_kept, nd_kept = _inv_neg_hessian_se(h, ~diverged)
            sign = jnp.where(theta_hat < 0.0, -jnp.inf, jnp.inf)
            theta_out = jnp.where(diverged, sign, theta_hat)
            se_out = jnp.where(diverged | ~nd_kept, jnp.nan, se_kept)
            extreme = all_low | all_high
            ext_val = jnp.where(all_low, -jnp.inf, jnp.inf)
            theta_out = jnp.where(all_missing, jnp.nan, jnp.where(extreme, ext_val, theta_out))
            se_out = jnp.where(all_missing | extreme, jnp.nan, se_out)
            return theta_out, se_out

        def wle_objective(t: Array) -> Array:
            info = _info_matrix(mod, par_g, t, y_p)
            sign, logdet = jnp.linalg.slogdet(info)
            log_det = jnp.where(sign > 0.0, logdet, jnp.nan)
            return _one_loglik(mod, par_g, t, y_p) + 0.5 * log_det

        if multimodal:
            theta_hat = _global_newton_nd(wle_objective, t0c, starts, bound=_MAX_THETA)
        else:
            theta_hat = _newton_nd(wle_objective, t0c, bound=_MAX_THETA)
        h = jax.hessian(wle_objective)(theta_hat)
        se, nd = _inv_neg_hessian_se(h, all_dims)
        ok = (~all_missing) & nd & jnp.all(jnp.isfinite(theta_hat))
        return jnp.where(all_missing, jnp.nan, theta_hat), jnp.where(ok, se, jnp.nan)

    out: tuple[Array, Array] = jax.lax.map(one, (y, group, start), batch_size=64)
    return out


def adaptive_point_scores(
    fit: FitResult, y: np.ndarray, group: np.ndarray, method: str, *, multimodal: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """MAP, ML or WLE scores of the rows of ``y`` for a fit with adaptive QMC quadrature.

    These need no quadrature: each row's objective is maximized by the Newton iterations of the
    fixed-node scorers, started at its adaptive EAP (as those start at the EAP) and, with
    ``multimodal`` when the objective can have several local maxima, at the best of the quadrature's
    standard points under the row's group's latent distribution (DESIGN.md §15.53, §15.55).
    """
    eap, _ = adaptive_eap(fit, y, group)
    model = fit._model
    table = fit.parameters.copy()
    table["value"] = table["estimate"]
    eta = jnp.asarray(np.asarray(fit._eta, dtype=float))
    mod = _model_terms(model, table, int(eta.shape[0]))
    z = standard_points(fit._quadrature.n_points, model.n_factors, fit._quadrature.sequence)
    theta, se = jax.jit(partial(_point_scores, mod, method=method, multimodal=multimodal))(
        eta,
        jnp.asarray(y.astype(int)),
        jnp.asarray(group.astype(int)),
        jnp.asarray(eap),
        jnp.asarray(z),
    )
    return np.asarray(theta), np.asarray(se)


def adaptive_plausible_values(
    fit: FitResult, y: np.ndarray, group: np.ndarray, key: Array, n_draws: int
) -> np.ndarray:
    r"""Plausible values ``(N, n_draws, D)`` by sampling–importance resampling on adaptive nodes.

    Each row's nodes are centered at its Laplace approximation (as for EAP); each draw picks node
    :math:`q` with probability :math:`w_{pq}L_p(\boldsymbol\theta_{pq})/\tilde L_p`, the
    normalized importance weights (Rubin, 1987; Smith & Gelfand, 1992), so the draws follow the
    weighted-node approximation of the posterior whose moments are the adaptive EAP and SD.
    """
    mod, eta, pats, stage, _ = _scoring_terms(fit, y.astype(int), group.astype(int))
    _, joint = jax.jit(partial(_loglik_terms, mod))(stage, eta)
    d = fit._model.n_factors
    q = stage.nodes.shape[2]
    logits = joint.reshape(-1, q)[pats.position]  # (N, Q)
    nodes = stage.nodes.reshape(-1, q, d)[pats.position]  # (N, Q, D)
    keys = jax.random.split(key, y.shape[0])

    def draw(args: tuple[Array, Array, Array]) -> Array:
        k, lg, nd = args
        idx = jax.random.categorical(k, lg, shape=(n_draws,))
        out: Array = nd[idx]
        return out

    draws = jax.lax.map(draw, (keys, jnp.asarray(logits), jnp.asarray(nodes)), batch_size=256)
    return np.asarray(draws)


def _fixed_latent(table: pd.DataFrame) -> pd.DataFrame:
    """Copy of ``table`` with the latent rows fixed at their ``value`` (estimated moments)."""
    out = table.copy()
    out.loc[out["item"] == LATENT_ITEM, "free"] = False
    return out


def adaptive_loglik(
    model: Model,
    table: pd.DataFrame,
    eta: np.ndarray,
    quadrature: Quadrature,
    y: np.ndarray,
    group: np.ndarray | None = None,
) -> float:
    r"""Marginal log-likelihood at ``eta`` on adaptive nodes, one stage (DESIGN.md §42.5).

    ``table`` holds the estimates in ``value``. Every pattern is centered at its MAP estimate with
    the Laplace covariance under ``eta`` (as the first stage of a fit), and
    :math:`\sum_p n_p\log\sum_q w_{pq}L_p(\boldsymbol\theta_{pq})` is returned.
    """
    eta_j = jnp.asarray(np.asarray(eta, dtype=float))
    quadrature = resolve_quadrature(quadrature, model, table)
    assert quadrature.proposal_scale is not None
    mod = _model_terms(model, table, int(eta_j.shape[0]))
    n_cat = max(int(f.kernel.n_categories) for f in mod.families)
    n_groups = len(_group_names(model, table))
    group = np.zeros(y.shape[0], dtype=int) if group is None else np.asarray(group, dtype=int)
    pats = _pack(y, group, None, n_groups, None, quadrature.n_points, n_cat)
    z = jnp.asarray(standard_points(quadrature.n_points, model.n_factors, quadrature.sequence))
    mu, cov = jax.jit(partial(_map_centers, mod))(pats.y, pats.group, eta_j)
    stage = _make_stage(
        pats.y, pats.counts, pats.group, mu, quadrature.proposal_scale * _cholesky(cov), z
    )
    return float(jax.jit(partial(_marginal_loglik, mod))(stage, eta_j))
