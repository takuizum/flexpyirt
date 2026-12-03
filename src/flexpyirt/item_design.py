r"""Item parameters as linear functions of item features: LLTM and its 2PL form (DESIGN.md §39).

The model's usual free-parameter vector :math:`\boldsymbol\psi` (one entry per ``free_id`` of the
parameter table) is written as :math:`\boldsymbol\psi=\mathbf D\boldsymbol\eta`: the structured
entries are :math:`\psi_j=\mathbf q_j^\top\boldsymbol\beta` and every other entry is one
coordinate of :math:`\boldsymbol\eta`. EM runs in :math:`\boldsymbol\eta`: the E-step at
:math:`\mathbf D\boldsymbol\eta`, the M-step a joint masked Newton on
:math:`Q(\mathbf D\boldsymbol\eta)` (Fischer, 1973; De Boeck & Wilson, 2004). The core is used
unchanged.
"""

from __future__ import annotations

import importlib
import warnings
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax import Array

from flexpyirt import _batch, _core
from flexpyirt._compile import Compiled, Prepared
from flexpyirt._newton import newton_ascent
from flexpyirt.errors import ConvergenceWarning, FlexpyirtWarning, IdentificationError
from flexpyirt.method import BAEM
from flexpyirt.model import Model
from flexpyirt.quadrature import Quadrature
from flexpyirt.result import FitResult

__all__ = ["DesignEMResult", "design_em", "fit_design"]


class DesignEMResult(NamedTuple):
    """Output of :func:`design_em`."""

    eta: Array
    loglik: Array
    log_posterior: Array
    n_iter: Array
    converged: Array
    loglik_history: Array
    log_posterior_history: Array
    change_history: Array
    eval_history: Array
    safeguard_history: Array


@partial(jax.jit, static_argnames=("max_iter", "n_newton"))
def design_em(
    prob: _core.CompiledProblem,
    design: Array,
    eta0: Array,
    lower: Array,
    upper: Array,
    tol: Array,
    *,
    max_iter: int,
    n_newton: int,
) -> DesignEMResult:
    r"""EM in :math:`\boldsymbol\eta` for :math:`\boldsymbol\psi=\mathbf D\boldsymbol\eta` (§39).

    .. math::
        \boldsymbol\eta^{(t+1)}=\arg\max_{\boldsymbol\eta}\ Q(\mathbf D\boldsymbol\eta\mid
        \mathbf D\boldsymbol\eta^{(t)})+\log\pi(\mathbf D\boldsymbol\eta)

    approximated by ``n_newton`` steps of the masked Newton of DESIGN §13.1 over all of
    :math:`\boldsymbol\eta` (bounds ``lower`` / ``upper``), which never decreases the objective, so
    EM stays monotone (Dempster, Laird & Rubin, 1977). Stops when the largest change is at most
    ``tol`` or after ``max_iter`` iterations.
    """
    mask = jnp.ones(eta0.shape, dtype=jnp.bool_)
    dtype = eta0.dtype

    def objective(e: Array, counts: _core.ExpectedCounts) -> Array:
        psi = design @ e
        out: Array = _core.expected_complete_loglik(prob, psi, counts) + _core.log_prior(prob, psi)
        return out

    State = tuple[Array, Array, Array, Array, Array, Array]

    def cond(state: State) -> Array:
        _, it, change, _, _, _ = state
        return (it < max_iter) & (change > tol)

    def body(state: State) -> State:
        eta, it, _, ll_hist, lp_hist, ch_hist = state
        psi = design @ eta
        counts, loglik = _core.e_step(prob, psi)
        new = newton_ascent(lambda e: objective(e, counts), eta, mask, lower, upper, n_newton)
        change = jnp.max(jnp.abs(new - eta))
        return (
            new,
            it + 1,
            change,
            ll_hist.at[it].set(loglik),
            lp_hist.at[it].set(loglik + _core.log_prior(prob, psi)),
            ch_hist.at[it].set(change),
        )

    init = (
        eta0,
        jnp.asarray(0),
        jnp.asarray(jnp.inf, dtype=dtype),
        jnp.full((max_iter,), jnp.nan, dtype=dtype),
        jnp.full((max_iter,), jnp.nan, dtype=dtype),
        jnp.full((max_iter,), jnp.nan, dtype=dtype),
    )
    eta, n_iter, change, ll_hist, lp_hist, ch_hist = jax.lax.while_loop(cond, body, init)
    psi = design @ eta
    return DesignEMResult(
        eta=eta,
        loglik=_core.marginal_loglik(prob, psi),
        log_posterior=_core.log_posterior(prob, psi),
        n_iter=n_iter,
        converged=change <= tol,
        loglik_history=ll_hist,
        log_posterior_history=lp_hist,
        change_history=ch_hist,
        eval_history=jnp.where(jnp.arange(max_iter) < n_iter, 1, 0).astype(jnp.int32),
        safeguard_history=jnp.zeros((max_iter,), dtype=jnp.bool_),
    )


_SQUAREM_MAX_BACKTRACK = 10


@partial(jax.jit, static_argnames=("max_iter", "n_newton"))
def design_squarem(
    prob: _core.CompiledProblem,
    design: Array,
    eta0: Array,
    lower: Array,
    upper: Array,
    tol: Array,
    *,
    max_iter: int,
    n_newton: int,
) -> DesignEMResult:
    r"""SQUAREM-accelerated design EM (Varadhan & Roland, 2008, scheme S3; DESIGN.md §39.11).

    With the design EM map :math:`F` of :func:`design_em`, each iteration forms
    :math:`\boldsymbol\eta_1=F(\boldsymbol\eta_0)`, :math:`\boldsymbol\eta_2=F(\boldsymbol\eta_1)`,
    :math:`\mathbf r=\boldsymbol\eta_1-\boldsymbol\eta_0`, :math:`\mathbf v=\boldsymbol\eta_2-
    2\boldsymbol\eta_1+\boldsymbol\eta_0` and

    .. math::
        \alpha=\min(-\lVert\mathbf r\rVert/\lVert\mathbf v\rVert,-1),\qquad
        \boldsymbol\eta'=\boldsymbol\eta_0-2\alpha\mathbf r+\alpha^2\mathbf v.

    Safeguard as in the core (DESIGN.md §4.6): while :math:`\boldsymbol\eta'` leaves the open
    bounds or its log posterior is below that of :math:`\boldsymbol\eta_1`,
    :math:`\alpha\leftarrow(\alpha-1)/2` (at most 10 times). An accepted candidate is followed
    by one stabilizing EM step; otherwise :math:`\boldsymbol\eta_2` is used. The objective never
    falls below that of :math:`\boldsymbol\eta_1`, so the iteration is monotone. Stops when the
    largest change is at most ``tol``.
    """
    mask = jnp.ones(eta0.shape, dtype=jnp.bool_)
    dtype = eta0.dtype

    def em_map(e: Array) -> tuple[Array, Array, Array]:
        psi = design @ e
        counts, loglik = _core.e_step(prob, psi)

        def objective(x: Array) -> Array:
            p = design @ x
            out: Array = _core.expected_complete_loglik(prob, p, counts) + _core.log_prior(prob, p)
            return out

        new = newton_ascent(objective, e, mask, lower, upper, n_newton)
        return new, loglik, loglik + _core.log_prior(prob, psi)

    def log_post(e: Array) -> Array:
        inside = jnp.all((e > lower) & (e < upper))
        value = _core.log_posterior(prob, design @ e)
        return jnp.where(inside & jnp.isfinite(value), value, -jnp.inf)

    State = tuple[Array, Array, Array, Array, Array, Array, Array, Array]

    def cond(state: State) -> Array:
        _, it, change = state[:3]
        return (it < max_iter) & (change > tol)

    def body(state: State) -> State:
        eta, it, _, ll_hist, lp_hist, ch_hist, ev_hist, sg_hist = state
        eta1, ll0, lp0 = em_map(eta)
        eta2, _, lp1 = em_map(eta1)
        r = eta1 - eta
        v = eta2 - 2.0 * eta1 + eta
        norm_v = jnp.linalg.norm(v)
        alpha0 = jnp.where(norm_v > 0, jnp.minimum(-jnp.linalg.norm(r) / norm_v, -1.0), -1.0)

        def backtrack(k: int, carry: tuple[Array, Array]) -> tuple[Array, Array]:
            alpha, found = carry
            cand = eta - 2.0 * alpha * r + alpha**2 * v
            ok = log_post(cand) >= lp1
            take = ok & ~found
            return jnp.where(found | ok, alpha, (alpha - 1.0) / 2.0), found | take

        alpha, found = jax.lax.fori_loop(
            0, _SQUAREM_MAX_BACKTRACK, backtrack, (alpha0, jnp.asarray(False))
        )
        cand = eta - 2.0 * alpha * r + alpha**2 * v
        stabilized = jax.lax.cond(found, lambda c: em_map(c)[0], lambda _c: eta2, cand)
        new = jnp.where(found, stabilized, eta2)
        change = jnp.max(jnp.abs(new - eta))
        return (
            new,
            it + 1,
            change,
            ll_hist.at[it].set(ll0),
            lp_hist.at[it].set(lp0),
            ch_hist.at[it].set(change),
            ev_hist.at[it].set(jnp.where(found, 3, 2)),
            sg_hist.at[it].set(~found | (alpha != alpha0)),
        )

    init = (
        eta0,
        jnp.asarray(0),
        jnp.asarray(jnp.inf, dtype=dtype),
        jnp.full((max_iter,), jnp.nan, dtype=dtype),
        jnp.full((max_iter,), jnp.nan, dtype=dtype),
        jnp.full((max_iter,), jnp.nan, dtype=dtype),
        jnp.zeros((max_iter,), dtype=jnp.int32),
        jnp.zeros((max_iter,), dtype=jnp.bool_),
    )
    eta, n_iter, change, ll_hist, lp_hist, ch_hist, ev_hist, sg_hist = jax.lax.while_loop(
        cond, body, init
    )
    psi = design @ eta
    return DesignEMResult(
        eta=eta,
        loglik=_core.marginal_loglik(prob, psi),
        log_posterior=_core.log_posterior(prob, psi),
        n_iter=n_iter,
        converged=change <= tol,
        loglik_history=ll_hist,
        log_posterior_history=lp_hist,
        change_history=ch_hist,
        eval_history=ev_hist,
        safeguard_history=sg_hist,
    )


def _design_matrix(
    spec: Model, table: pd.DataFrame, n_psi: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Return ``D``, the structured ``free_id``s, their rows of ``Q`` and the plain ``free_id``s."""
    structured: list[int] = []
    q_matrix = []
    for item, param, values in spec.item_design:
        # One row per group; the default table gives them one common free_id (§39.9).
        rows = table[(table["item"] == item) & (table["param"] == param)]
        fids = rows["free_id"].to_numpy(dtype=np.int64)
        fid = int(fids[0])
        same_id = table[table["free_id"] == fid] if fid >= 0 else table.iloc[:0]
        if (
            np.any(fids != fid)
            or fid < 0
            or len(same_id) != len(rows)
            or not same_id.index.equals(rows.index)
        ):
            raise IdentificationError(
                f"{item}.{param} must be a free parameter of its own, common to all groups, to be "
                "given by the item design (it is fixed, differs across groups or is shared with "
                "another parameter in the parameter table)."
            )
        if any(p is not None for p in rows["prior"]):
            raise IdentificationError(
                f"{item}.{param} has a prior; priors on design-structured parameters are not "
                "supported."
            )
        structured.append(fid)
        q_matrix.append(values)
    q = np.asarray(q_matrix, dtype=np.float64)
    if np.linalg.matrix_rank(q) < q.shape[1]:
        raise IdentificationError(
            "The item design matrix does not have full column rank; its coefficients are not "
            "identified."
        )
    plain = [f for f in range(n_psi) if f not in set(structured)]
    n_eta = len(plain) + q.shape[1]
    design = np.zeros((n_psi, n_eta))
    for col, fid in enumerate(plain):
        design[fid, col] = 1.0
    for row, fid in enumerate(structured):
        design[fid, len(plain) :] = q[row]
    return design, np.asarray(structured, dtype=np.int64), q, plain


def _best_start(batch: DesignEMResult, n_starts: int) -> tuple[DesignEMResult, pd.DataFrame]:
    """Pick the best of a batch of starts by the rule of ``fit()`` and tabulate the starts."""
    from flexpyirt.fit import START_TIE_RTOL, START_TIE_TOL

    lp = np.asarray(batch.log_posterior, dtype=np.float64)
    conv = np.asarray(batch.converged, dtype=bool)
    pool = np.flatnonzero(conv & np.isfinite(lp))
    if pool.size == 0:
        pool = np.flatnonzero(np.isfinite(lp))
    if pool.size == 0:
        pool = np.arange(n_starts)
    score = np.where(np.isfinite(lp[pool]), lp[pool], -np.inf)
    top = float(np.max(score))
    tie = max(START_TIE_TOL, START_TIE_RTOL * abs(top)) if np.isfinite(top) else 0.0
    best = int(pool[np.flatnonzero(score >= top - tie)[0]])
    table = pd.DataFrame(
        {
            "start": np.arange(1, n_starts + 1),
            "loglik": np.asarray(batch.loglik, dtype=np.float64),
            "log_posterior": lp,
            "converged": conv,
            "n_iter": np.asarray(batch.n_iter, dtype=np.int64),
            "best": np.arange(n_starts) == best,
        }
    )
    return DesignEMResult(*(leaf[best] for leaf in batch)), table


def _design_information(
    problem: _core.CompiledProblem,
    prep: Prepared,
    design: np.ndarray,
    psi: np.ndarray,
    se: str,
) -> tuple[np.ndarray, np.ndarray | None]:
    r"""Information (or bread) and sandwich middle matrix in :math:`\boldsymbol\eta` (§39.10).

    Every per-pattern score in :math:`\boldsymbol\eta` is :math:`\mathbf D^\top\mathbf s_p`, so
    each matrix of the usual problem at :math:`\boldsymbol\psi=\mathbf D\hat{\boldsymbol\eta}`
    maps exactly as :math:`\mathbf D^\top\mathbf M\mathbf D`: the Oakes / Hessian / cross-product
    information, and for ``se="sandwich"`` the Oakes bread with the (weighted, cluster-robust)
    middle matrix of DESIGN.md §17.5–§17.6 (Huber, 1967; Binder, 1983). Returns ``(info, meat)``
    with ``meat`` ``None`` unless ``se == "sandwich"``.
    """
    _fit = importlib.import_module("flexpyirt.fit")  # the module (flexpyirt.fit is the function)

    psi_j = jnp.asarray(psi)
    meat_psi = None
    if se == "sandwich" and prep.weights is None and prep.cluster is None:
        info_j, cross = _fit._oakes_and_cross_product(problem, psi_j)
        info_psi = np.asarray(info_j, dtype=np.float64)
        meat_psi = np.asarray(cross, dtype=np.float64)
    elif se == "sandwich":
        info_psi = np.asarray(_fit._information["oakes"](problem, psi_j), dtype=np.float64)
        meat_psi = np.asarray(_fit._sandwich_meat(problem, psi_j, prep), dtype=np.float64)
    else:
        info_psi = np.asarray(_fit._information[se](problem, psi_j), dtype=np.float64)
    info = design.T @ info_psi @ design
    meat = None if meat_psi is None else design.T @ meat_psi @ design
    return info, meat


def fit_design(
    spec: Model,
    prep: Prepared,
    compiled: Compiled,
    *,
    method: BAEM,
    quadrature: Quadrature,
    se: str | None,
    n_starts: int = 1,
    start_scale: float = 0.5,
    key: Array | None = None,
) -> FitResult:
    r"""Fit a model with an item design and build its :class:`FitResult` (DESIGN.md §39).

    ``BAEM(squarem=True)`` uses :func:`design_squarem`. With ``n_starts > 1`` the starting
    values of the usual problem are perturbed as by ``fit()`` (``_batch.perturbed_starts``),
    each is mapped to :math:`\boldsymbol\eta` (plain coordinates, least-squares
    :math:`\boldsymbol\beta`), the starts run together (``vmap``) and the best one is kept by the
    rule of ``fit()`` (§39.11).
    """
    table = prep.table
    problem = compiled.problem
    psi0 = np.asarray(compiled.eta0, dtype=np.float64)
    design, structured, q, plain = _design_matrix(spec, table, psi0.shape[0])
    beta0 = np.linalg.lstsq(q, psi0[structured], rcond=None)[0]
    eta0 = np.concatenate([psi0[plain], beta0])
    lo_psi, hi_psi = (np.asarray(b) for b in _core._eta_bounds(problem, jnp.asarray(psi0)))
    lower = np.concatenate([lo_psi[plain], np.full(q.shape[1], -np.inf)])
    upper = np.concatenate([hi_psi[plain], np.full(q.shape[1], np.inf)])
    eta0 = np.clip(eta0, np.nextafter(lower, np.inf), np.nextafter(upper, -np.inf))
    runner = partial(
        design_squarem if method.squarem else design_em,
        max_iter=method.max_iter,
        n_newton=method.m_step_newton_steps,
    )
    args = (jnp.asarray(design), jnp.asarray(lower), jnp.asarray(upper), jnp.asarray(method.tol))
    starts = None
    if n_starts == 1:
        out = runner(problem, args[0], jnp.asarray(eta0), *args[1:])
    else:
        assert key is not None
        psi_starts = _batch.perturbed_starts(
            problem, psi0, n_starts=n_starts, scale=float(start_scale), key=key
        )
        beta_starts = np.linalg.lstsq(q, psi_starts[:, structured].T, rcond=None)[0].T
        eta_starts = np.concatenate([psi_starts[:, plain], beta_starts], axis=1)
        eta_starts[0] = eta0
        eta_starts = np.clip(eta_starts, np.nextafter(lower, np.inf), np.nextafter(upper, -np.inf))
        batch = jax.vmap(lambda e: runner(problem, args[0], e, *args[1:]))(jnp.asarray(eta_starts))
        out, starts = _best_start(batch, n_starts)
    eta = np.asarray(out.eta, dtype=np.float64)
    n_iter = int(out.n_iter)
    converged = bool(out.converged)
    if not converged:
        warnings.warn(
            f"EM did not converge in {method.max_iter} iterations (tol={method.tol}).",
            ConvergenceWarning,
            stacklevel=3,
        )
    psi = design @ eta
    vcov_eta = None
    if se is not None:
        info_eta, meat_eta = _design_information(problem, prep, design, psi, se)
        try:
            vcov_eta = np.linalg.inv(0.5 * (info_eta + info_eta.T))
            if meat_eta is not None:
                vcov_eta = vcov_eta @ (0.5 * (meat_eta + meat_eta.T)) @ vcov_eta
                vcov_eta = 0.5 * (vcov_eta + vcov_eta.T)
            if not np.all(np.isfinite(vcov_eta)) or np.any(np.diag(vcov_eta) <= 0):
                raise np.linalg.LinAlgError
        except np.linalg.LinAlgError:
            warnings.warn(
                "The information matrix is not positive definite; standard errors are NaN.",
                FlexpyirtWarning,
                stacklevel=3,
            )
            vcov_eta = None
    se_eta = (
        np.sqrt(np.clip(np.diag(vcov_eta), 0.0, None))
        if vcov_eta is not None
        else np.full(eta.shape[0], np.nan)
    )
    se_psi = (
        np.sqrt(np.clip(np.diag(design @ vcov_eta @ design.T), 0.0, None))
        if vcov_eta is not None
        else np.full(psi.shape[0], np.nan)
    )

    # Parameter table: the structured rows are derived (fixed at Q beta with delta-method SEs);
    # the other free rows are renumbered in eta order.
    params = table.copy()
    renumber = {old: new for new, old in enumerate(plain)}
    fid_old = params["free_id"].to_numpy()
    estimate = params["value"].to_numpy(dtype=float).copy()
    se_column = np.full(len(params), np.nan)
    free_rows = fid_old >= 0
    estimate[free_rows] = psi[fid_old[free_rows]]
    se_column[free_rows] = se_psi[fid_old[free_rows]]
    is_structured = np.isin(fid_old, structured)
    params["value"] = np.where(is_structured, estimate, params["value"].to_numpy(dtype=float))
    params["free"] = free_rows & ~is_structured
    params["free_id"] = [renumber.get(int(f), -1) if f >= 0 else -1 for f in fid_old]
    params["estimate"] = estimate
    params["se"] = se_column
    n_plain = len(plain)
    item_design = pd.DataFrame(
        {
            "feature": list(spec.design_features),
            "estimate": eta[n_plain:],
            "se": se_eta[n_plain:],
        }
    )
    history = pd.DataFrame(
        {
            "iter": np.arange(1, n_iter + 1, dtype=np.int64),
            "loglik": np.asarray(out.loglik_history)[:n_iter],
            "log_posterior": np.asarray(out.log_posterior_history)[:n_iter],
            "max_change": np.asarray(out.change_history)[:n_iter],
            "em_evaluations": np.cumsum(np.asarray(out.eval_history)[:n_iter]).astype(np.int32),
            "safeguard": np.asarray(out.safeguard_history)[:n_iter],
        }
    )
    return FitResult(
        parameters=params,
        loglik=float(out.loglik),
        log_posterior=float(out.log_posterior),
        converged=converged,
        n_iter=n_iter,
        n_em_evaluations=int(np.sum(np.asarray(out.eval_history)[:n_iter])),
        n_safeguards=int(np.sum(np.asarray(out.safeguard_history)[:n_iter])),
        history=history,
        vcov=None if vcov_eta is None else vcov_eta[:n_plain, :n_plain],
        se_method=se,
        n_obs=int(prep.y.shape[0]),
        _model=spec,
        _eta=eta[:n_plain],
        _quadrature=quadrature,
        _method=method,
        _item_design=item_design,
        _design_vcov=vcov_eta,
        _sum_weights=None if prep.weights is None else float(prep.weights.sum()),
        _n_clusters=prep.n_clusters if se == "sandwich" else None,
        _starts=starts,
    )
