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
from flexpyirt.errors import ConvergenceWarning, FlexpyirtWarning, SpecificationError
from flexpyirt.items import ItemKernel

if TYPE_CHECKING:
    from flexpyirt.method import BAEM
    from flexpyirt.model import Model
    from flexpyirt.quadrature import Quadrature
    from flexpyirt.result import FitResult

__all__ = ["adaptive_eap", "adaptive_loglik", "fit_adaptive", "standard_points"]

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
    """Items sharing one kernel: column indices, free map and fixed values."""

    kernel: ItemKernel
    columns: np.ndarray  # (J_f,)
    free_index: np.ndarray  # (J_f, P_f), -1 for fixed
    fixed: np.ndarray  # (J_f, P_f)


def _families(model: Model, table: pd.DataFrame) -> list[_Family]:
    rows = table[table["item"] != LATENT_ITEM]
    lookup = {
        (i, p): (bool(f), int(fid), float(v))
        for i, p, f, fid, v in zip(
            rows["item"], rows["param"], rows["free"], rows["free_id"], rows["value"], strict=True
        )
    }
    by_kernel: dict[ItemKernel, list[int]] = {}
    for j, (_, item_model) in enumerate(model.items):
        by_kernel.setdefault(model.item_kernel(item_model), []).append(j)
    out = []
    for kernel, cols in by_kernel.items():
        names = kernel.param_names
        free_index = np.full((len(cols), len(names)), -1, dtype=int)
        fixed = np.zeros((len(cols), len(names)))
        for a, j in enumerate(cols):
            item = model.item_names[j]
            for b, p in enumerate(names):
                is_free, fid, val = lookup[(item, p)]
                fixed[a, b] = val
                if is_free:
                    free_index[a, b] = fid
        out.append(_Family(kernel, np.asarray(cols), free_index, fixed))
    return out


def _latent_moments(model: Model, table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return the fixed latent mean and covariance (no latent parameter may be free)."""
    rows = table[table["item"] == LATENT_ITEM]
    if bool(rows["free"].any()):
        raise SpecificationError(
            "Adaptive QMC quadrature needs a latent distribution without free parameters "
            "(exploratory models, or confirmatory models with fixed correlations; DESIGN.md "
            "§41.11)."
        )
    vals = dict(zip(rows["param"], rows["value"].astype(float), strict=True))
    d = model.n_factors
    mean = np.array([vals[f"mean_{m}"] for m in range(1, d + 1)])
    sd = np.sqrt([vals[f"var_{m}"] for m in range(1, d + 1)])
    cor = np.eye(d)
    for i in range(d):
        for k in range(i + 1, d):
            cor[i, k] = cor[k, i] = vals[f"cor_{i + 1}{k + 1}"]
    return mean, cor * np.outer(sd, sd)


def _item_params(families: list[_Family], eta: Array) -> list[Array]:
    out = []
    for fam in families:
        free = jnp.asarray(fam.free_index >= 0)
        idx = jnp.asarray(np.where(fam.free_index >= 0, fam.free_index, 0))
        out.append(jnp.where(free, eta[idx], jnp.asarray(fam.fixed)))
    return out


def _pattern_loglik(families: list[_Family], params: list[Array], y: Array, nodes: Array) -> Array:
    r"""Return :math:`\log L_p(\boldsymbol\theta_{pq})`, ``(B, Q)``, for patterns ``y`` ``(B, J)``.

    ``nodes`` is ``(B, Q, D)``; missing responses (``-1``) contribute nothing.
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


class _Stage(NamedTuple):
    """Fixed nodes of one stage, blocked: ``(n_blocks, B, ...)``."""

    y: Array  # (nb, B, J) int
    counts: Array  # (nb, B)
    nodes: Array  # (nb, B, Q, D)
    log_base: Array  # (nb, B, Q): -log Q + |z|^2/2 + log|L_p| + log phi(theta)


def _blocks(n_patterns: int, n_points: int, n_items: int, n_cat: int) -> int:
    return max(1, min(n_patterns, _BLOCK_ENTRIES // max(1, n_points * n_items * n_cat)))


def _make_stage(
    y_blocks: Array, counts: Array, mu: Array, chol: Array, z: Array, mean: Array, lchol: Array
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
        + _log_mvn(nodes, mean, lchol)
    )
    return _Stage(y_blocks, counts, nodes, base)


def _loglik_terms(families: list[_Family], stage: _Stage, eta: Array) -> tuple[Array, Array]:
    """Return per-pattern log marginal likelihoods ``(nb, B)`` and log joints ``(nb, B, Q)``."""
    params = _item_params(families, eta)

    def one(args: tuple[Array, Array, Array]) -> tuple[Array, Array]:
        y, nodes, base = args
        joint = base + _pattern_loglik(families, params, y, nodes)
        return jax.scipy.special.logsumexp(joint, axis=1), joint

    # Checkpointed so that reverse-mode derivatives keep one block of residuals at a time.
    out: tuple[Array, Array] = jax.lax.map(
        jax.checkpoint(one), (stage.y, stage.nodes, stage.log_base)
    )
    return out


def _marginal_loglik(families: list[_Family], stage: _Stage, eta: Array) -> Array:
    ll, _ = _loglik_terms(families, stage, eta)
    return jnp.sum(stage.counts * ll)


def _hessian(families: list[_Family], stage: _Stage, eta: Array) -> Array:
    """Hessian of the stage's log-likelihood, one column (a JVP of the gradient) at a time.

    ``jax.hessian`` pushes every tangent through at once, which multiplies the memory of the
    pattern blocks by the number of parameters.
    """
    grad = jax.grad(partial(_marginal_loglik, families, stage))

    def column(v: Array) -> Array:
        tangent: Array = jax.jvp(grad, (eta,), (v,))[1]
        return tangent

    cols: Array = jax.lax.map(column, jnp.eye(eta.shape[0], dtype=eta.dtype))
    sym: Array = 0.5 * (cols + cols.T)
    return sym


def _posterior_moments(families: list[_Family], stage: _Stage, eta: Array) -> tuple[Array, Array]:
    """Posterior means ``(nb, B, D)`` and covariances ``(nb, B, D, D)`` on the stage's nodes."""
    ll, joint = _loglik_terms(families, stage, eta)
    w = jnp.exp(joint - ll[..., None])
    mu = jnp.einsum("nbq,nbqd->nbd", w, stage.nodes)
    diff = stage.nodes - mu[:, :, None, :]
    cov = jnp.einsum("nbq,nbqd,nbqe->nbde", w, diff, diff)
    return mu, cov


def _ess(families: list[_Family], stage: _Stage, eta: Array) -> Array:
    ll, joint = _loglik_terms(families, stage, eta)
    w = jnp.exp(joint - ll[..., None])
    return 1.0 / jnp.sum(w**2, axis=-1)


def _map_centers(
    families: list[_Family], y_blocks: Array, eta: Array, mean: Array, lchol: Array
) -> tuple[Array, Array]:
    """Stage-1 centers: per-pattern MAP and the inverse negative Hessian (Laplace)."""
    params = _item_params(families, eta)
    d = mean.shape[0]

    def log_post(theta: Array, y: Array) -> Array:
        return (
            _pattern_loglik(families, params, y[None, :], theta[None, None, :])[0, 0]
            + _log_mvn(theta[None, :], mean, lchol)[0]
        )

    def one(y: Array) -> tuple[Array, Array]:
        def body(_: int, theta: Array) -> Array:
            g = jax.grad(log_post)(theta, y)
            h = jax.hessian(log_post)(theta, y)
            step = jnp.linalg.solve(-h, g)
            step = jnp.where(jnp.all(jnp.isfinite(step)), step, 0.1 * g)
            f0 = log_post(theta, y)

            def cond(k: Array) -> Array:
                fc = log_post(theta + 2.0 ** (-k.astype(theta.dtype)) * step, y)
                return (k < 20) & ~(jnp.isfinite(fc) & (fc >= f0))

            k = jax.lax.while_loop(cond, lambda k: k + 1, jnp.asarray(0))
            return jnp.where(k < 20, theta + 2.0 ** (-k.astype(theta.dtype)) * step, theta)

        theta = jax.lax.fori_loop(0, _MAP_STEPS, body, mean)
        h = jax.hessian(log_post)(theta, y)
        cov = jnp.linalg.inv(-h)
        cov = 0.5 * (cov + cov.T)
        ok = jnp.all(jnp.isfinite(cov)) & jnp.all(jnp.linalg.eigvalsh(cov) > 0)
        return theta, jnp.where(ok, cov, jnp.eye(d))

    flat_y = y_blocks.reshape(-1, y_blocks.shape[-1])
    mu, cov = jax.lax.map(one, flat_y)
    return mu.reshape(*y_blocks.shape[:2], d), cov.reshape(*y_blocks.shape[:2], d, d)


def _cholesky(cov: Array) -> Array:
    d = cov.shape[-1]
    sym = 0.5 * (cov + jnp.swapaxes(cov, -1, -2)) + 1e-10 * jnp.eye(d)
    chol: Array = jnp.linalg.cholesky(sym)
    return chol


def _pack(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the unique response patterns and their counts."""
    patterns, counts = np.unique(y, axis=0, return_counts=True)
    return patterns.astype(int), counts.astype(float)


def _blocked(patterns: np.ndarray, counts: np.ndarray, block: int) -> tuple[Array, Array]:
    n = patterns.shape[0]
    nb = -(-n // block)
    pad = nb * block - n
    y = np.concatenate([patterns, np.full((pad, patterns.shape[1]), -1, dtype=int)])
    c = np.concatenate([counts, np.zeros(pad)])
    return jnp.asarray(y.reshape(nb, block, -1)), jnp.asarray(c.reshape(nb, block))


def check_adaptive(model: Model, prep: Prepared, *, n_starts: int, se: str | None) -> None:
    """Raise for options adaptive QMC does not support (DESIGN.md §41.11)."""
    if not model.is_multidimensional or model.is_reduced:
        raise SpecificationError(
            "Adaptive QMC quadrature is for exploratory and confirmatory multidimensional models "
            "(not unidimensional, bifactor or two-tier models)."
        )
    if model.is_multigroup:
        raise SpecificationError("Adaptive QMC quadrature supports a single group only.")
    if model.has_item_design or model.has_latent_regression:
        raise SpecificationError(
            "Adaptive QMC quadrature does not support item designs or latent regressions."
        )
    if prep.weights is not None or prep.cluster is not None:
        raise SpecificationError("Adaptive QMC quadrature does not support weights or clusters.")
    if n_starts != 1:
        raise SpecificationError("Adaptive QMC quadrature does not support n_starts > 1.")
    if se not in (None, "oakes", "hessian"):
        raise SpecificationError(
            "Adaptive QMC quadrature supports se='oakes' or 'hessian' (both are the observed "
            f"information of the last stage), got {se!r}."
        )
    if any(p is not None for p in prep.table.loc[prep.table["free"], "prior"]):
        raise SpecificationError("Adaptive QMC quadrature does not support priors yet.")
    free = prep.table[prep.table["free"]]
    if free["free_id"].duplicated().any():
        raise SpecificationError(
            "Adaptive QMC quadrature does not support parameters shared across items yet."
        )
    _latent_moments(model, prep.table)


def fit_adaptive(
    model: Model,
    prep: Prepared,
    *,
    method: BAEM,
    quadrature: Quadrature,
    se: str | None,
    eta0: np.ndarray,
) -> FitResult:
    """Fit ``model`` with adaptive QMC quadrature (DESIGN.md §41.11)."""
    from flexpyirt.result import FitResult

    table = prep.table
    families = _families(model, table)
    mean_np, cov_np = _latent_moments(model, table)
    mean, lchol = jnp.asarray(mean_np), jnp.asarray(np.linalg.cholesky(cov_np))
    patterns, counts = _pack(prep.y)
    n_cat = max(int(f.kernel.n_categories) for f in families)
    block = _blocks(patterns.shape[0], quadrature.n_points, patterns.shape[1], n_cat)
    y_blocks, c_blocks = _blocked(patterns, counts, block)
    z = jnp.asarray(standard_points(quadrature.n_points, model.n_factors, quadrature.sequence))
    eta = jnp.asarray(np.asarray(eta0, dtype=float))
    n_free = int(eta.shape[0])
    scale = quadrature.proposal_scale

    centers = jax.jit(partial(_map_centers, families))
    make = jax.jit(_make_stage)

    mu, cov = centers(y_blocks, eta, mean, lchol)
    history: list[tuple[int, int, float, float]] = []
    converged = False
    n_iter_total = 0
    stage = None
    hess_np: np.ndarray | None = None
    settled = False
    for stage_no in range(1, quadrature.max_stages + 1):
        stage = make(y_blocks, c_blocks, mu, scale * _cholesky(cov), z, mean, lchol)
        eta, start_ll, ll, n_iter, stage_converged = _lbfgs_stage(
            families, stage, eta, method, history, stage_no, quadrature.stage_iterations
        )
        n_iter_total += n_iter
        # Settled: on nodes recentered at the current estimate, the stage gained less than
        # stage_tol (or L-BFGS converged with no more gain). The Newton steps below converge from
        # there; L-BFGS alone is slow along the nearly flat rotation directions of exploratory
        # models.
        settled = ll - start_ll < quadrature.stage_tol or (
            stage_converged and ll - start_ll < 10 * quadrature.stage_tol
        )
        if settled or stage_no == quadrature.max_stages:
            break
        mu, cov = centers(y_blocks, eta, mean, lchol)
    assert stage is not None
    if not settled:
        warnings.warn(
            f"Adaptive QMC stages did not settle in {quadrature.max_stages} stages of at most "
            f"{quadrature.stage_iterations} L-BFGS iterations (gain on recentered nodes >= "
            f"{quadrature.stage_tol}).",
            ConvergenceWarning,
            stacklevel=3,
        )
    converged, eta, ll, n_newton, hess_np = _newton_polish(
        families, stage, eta, method, history, stage_no
    )
    n_iter_total += n_newton
    if not converged:
        warnings.warn(
            "The adaptive QMC fit did not converge (L-BFGS and Newton on the last stage, "
            f"tol={method.tol}).",
            ConvergenceWarning,
            stacklevel=3,
        )
    assert stage is not None
    if model.exploratory:
        from flexpyirt.fit import _reflect_exploratory, _warn_weak_anchors

        reflected = _reflect_exploratory(np.asarray(eta), table, model)
        _warn_weak_anchors(reflected, table, model, stacklevel=4)
        if not np.array_equal(reflected, np.asarray(eta)):
            # A reflection of a factor maps the stage's nodes to their mirror image too.
            slopes_old = _slope_signs(np.asarray(eta), table, model)
            slopes_new = _slope_signs(reflected, table, model)
            flip = np.where(slopes_old * slopes_new < 0, -1.0, 1.0)
            f = jnp.asarray(flip)
            stage = stage._replace(nodes=stage.nodes * f)
            eta = jnp.asarray(reflected)
            hess_np = None
    ess = np.asarray(jax.jit(partial(_ess, families))(stage, eta))
    valid = np.asarray(c_blocks) > 0
    min_ess = float(ess[valid].min()) if valid.any() else float("nan")
    if min_ess < _ESS_WARN_FRACTION * quadrature.n_points:
        warnings.warn(
            f"The smallest effective number of QMC points of a pattern is {min_ess:.1f} of "
            f"{quadrature.n_points}; the importance weights may have heavy tails. Consider more "
            "points.",
            FlexpyirtWarning,
            stacklevel=3,
        )
    loglik = float(_marginal_loglik(families, stage, eta))
    vcov = None
    se_values = np.full(n_free, np.nan)
    if se is not None and n_free > 0:
        hess = (
            hess_np
            if hess_np is not None
            else np.asarray(jax.jit(partial(_hessian, families))(stage, eta))
        )
        info = -0.5 * (hess + hess.T)
        try:
            vcov = np.linalg.inv(info)
            vcov = 0.5 * (vcov + vcov.T)
            se_values = np.sqrt(np.clip(np.diag(vcov), 0.0, None))
        except np.linalg.LinAlgError:
            warnings.warn(
                "The information matrix is singular; standard errors are NaN.",
                FlexpyirtWarning,
                stacklevel=3,
            )
            vcov = None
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
    hist = pd.DataFrame(history, columns=["iter", "stage", "loglik", "max_change"])
    hist["log_posterior"] = hist["loglik"]
    hist["em_evaluations"] = np.arange(1, len(hist) + 1)
    hist["safeguard"] = False
    hist = hist[
        ["iter", "loglik", "log_posterior", "max_change", "em_evaluations", "safeguard", "stage"]
    ]
    return FitResult(
        parameters=params,
        loglik=loglik,
        log_posterior=loglik,
        converged=converged,
        n_iter=n_iter_total,
        n_em_evaluations=n_iter_total,
        n_safeguards=0,
        history=hist,
        vcov=vcov,
        se_method=se,
        n_obs=int(prep.y.shape[0]),
        _model=model,
        _eta=eta_np,
        _quadrature=quadrature,
        _method=method,
    )


def _slope_signs(eta: np.ndarray, table: pd.DataFrame, model: Model) -> np.ndarray:
    """Return the sign of each factor's slope column sum at ``eta``."""
    from flexpyirt.fit import _slope_matrix

    return np.sign(_slope_matrix(eta, table, model).sum(axis=0))


def _lbfgs_stage(
    families: list[_Family],
    stage: _Stage,
    eta: Array,
    method: BAEM,
    history: list[tuple[int, int, float, float]],
    stage_no: int,
    max_iter: int,
) -> tuple[Array, float, float, int, bool]:
    r"""Ascend one stage's discretized log-likelihood on its fixed nodes by L-BFGS.

    Within a stage the objective is a fixed smooth function of the item parameters (autodiff
    gradients; scipy's L-BFGS-B, no bounds; a non-finite value, e.g. disordered GRM thresholds,
    is rejected by its line search). At most ``max_iter`` iterations: far from the parameters the
    nodes were centered for, the importance weights degenerate and the fixed-node objective can
    be raised by fitting each pattern at a few nodes (a joint-ML-like solution), so the stage
    stops early and the nodes are recentered (DESIGN.md §41.11). Returns ``(eta, loglik at the
    start, loglik at the end, n_iter, converged)``, ``converged`` meaning that L-BFGS met its own
    criterion within ``max_iter``.
    """
    from scipy.optimize import minimize

    value_and_grad = jax.jit(jax.value_and_grad(partial(_marginal_loglik, families), argnums=1))
    total = float(jnp.sum(stage.counts))
    start_ll = float(_marginal_loglik(families, stage, eta))
    if int(eta.shape[0]) == 0:
        return eta, start_ll, start_ll, 0, True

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

    opt = minimize(
        objective,
        np.asarray(eta, dtype=float),
        jac=True,
        method="L-BFGS-B",
        callback=record,
        options={"maxiter": max_iter, "gtol": 1e-9, "ftol": 1e-14, "maxcor": 30},
    )
    x = jnp.asarray(opt.x)
    end_ll = float(_marginal_loglik(families, stage, x))
    return x, start_ll, end_ll, int(opt.nit), bool(opt.success) and int(opt.nit) < max_iter


def _newton_polish(
    families: list[_Family],
    stage: _Stage,
    x: Array,
    method: BAEM,
    history: list[tuple[int, int, float, float]],
    stage_no: int,
) -> tuple[bool, Array, float, int, np.ndarray | None]:
    """Newton steps on the last stage until every coordinate of the step is below ``tol``.

    Returns ``(converged, eta, loglik, n_steps, hessian)``, the Hessian taken at ``eta``.
    """
    value_and_grad = jax.jit(jax.value_and_grad(partial(_marginal_loglik, families), argnums=1))
    hessian = jax.jit(partial(_hessian, families))
    if int(x.shape[0]) == 0:
        return True, x, float(_marginal_loglik(families, stage, x)), 0, np.zeros((0, 0))
    n_iter = 0
    converged = False
    hess = None
    for _ in range(20):
        val, grad = value_and_grad(stage, x)
        hess_j = hessian(stage, x)
        hess = np.asarray(hess_j)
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
            cand = x + 2.0**-k * jnp.asarray(step)
            val_c = float(_marginal_loglik(families, stage, cand))
            if np.isfinite(val_c) and val_c >= float(val):
                break
        else:
            break
        history.append(
            (len(history) + 1, stage_no, val_c, float(np.max(np.abs(np.asarray(cand - x)))))
        )
        x = cand
        n_iter += 1
    ll = float(_marginal_loglik(families, stage, x))
    return converged, x, ll, n_iter, hess


def adaptive_eap(fit: FitResult, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""EAP estimates and posterior SDs on adaptive nodes for the rows of ``y`` (``-1`` missing).

    Each pattern's nodes are centered at its MAP estimate with the Laplace covariance (as in the
    fit); the EAP and posterior SD are the importance-weighted moments on those nodes
    (DESIGN.md §41.11).
    """
    model = fit._model
    table = fit.parameters.copy()
    table["value"] = table["estimate"]
    families = _families(model, table)
    mean_np, cov_np = _latent_moments(model, _fixed_latent(table))
    mean, lchol = jnp.asarray(mean_np), jnp.asarray(np.linalg.cholesky(cov_np))
    quadrature = fit._quadrature
    eta = jnp.asarray(np.asarray(fit._eta, dtype=float))
    n_cat = max(int(f.kernel.n_categories) for f in families)
    n = y.shape[0]
    block = _blocks(n, quadrature.n_points, y.shape[1], n_cat)
    y_blocks, c_blocks = _blocked(y.astype(int), np.ones(n), block)
    z = jnp.asarray(standard_points(quadrature.n_points, model.n_factors, quadrature.sequence))
    mu, cov = jax.jit(partial(_map_centers, families))(y_blocks, eta, mean, lchol)
    scale = quadrature.proposal_scale
    stage = _make_stage(y_blocks, c_blocks, mu, scale * _cholesky(cov), z, mean, lchol)
    mu, cov = jax.jit(partial(_posterior_moments, families))(stage, eta)
    d = model.n_factors
    mu_np = np.asarray(mu).reshape(-1, d)[:n]
    sd_np = np.sqrt(
        np.clip(np.diagonal(np.asarray(cov), axis1=-2, axis2=-1).reshape(-1, d)[:n], 0.0, None)
    )
    return mu_np, sd_np


def _fixed_latent(table: pd.DataFrame) -> pd.DataFrame:
    """Copy of ``table`` with the latent rows fixed at their ``value`` (estimated moments)."""
    out = table.copy()
    out.loc[out["item"] == LATENT_ITEM, "free"] = False
    return out


def adaptive_loglik(
    model: Model, table: pd.DataFrame, eta: np.ndarray, quadrature: Quadrature, y: np.ndarray
) -> float:
    r"""Marginal log-likelihood at ``eta`` on adaptive nodes, one stage (DESIGN.md §42.5).

    ``table`` holds the estimates in ``value``. Every pattern is centered at its MAP estimate with
    the Laplace covariance under ``eta`` (as the first stage of a fit), and
    :math:`\sum_p n_p\log\sum_q w_{pq}L_p(\boldsymbol\theta_{pq})` is returned.
    """
    families = _families(model, table)
    mean_np, cov_np = _latent_moments(model, _fixed_latent(table))
    mean, lchol = jnp.asarray(mean_np), jnp.asarray(np.linalg.cholesky(cov_np))
    patterns, counts = _pack(y)
    n_cat = max(int(f.kernel.n_categories) for f in families)
    block = _blocks(patterns.shape[0], quadrature.n_points, patterns.shape[1], n_cat)
    y_blocks, c_blocks = _blocked(patterns, counts, block)
    z = jnp.asarray(standard_points(quadrature.n_points, model.n_factors, quadrature.sequence))
    eta_j = jnp.asarray(np.asarray(eta, dtype=float))
    mu, cov = jax.jit(partial(_map_centers, families))(y_blocks, eta_j, mean, lchol)
    stage = _make_stage(
        y_blocks, c_blocks, mu, quadrature.proposal_scale * _cholesky(cov), z, mean, lchol
    )
    return float(jax.jit(partial(_marginal_loglik, families))(stage, eta_j))
