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

from flexpyirt import _core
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
) -> FitResult:
    """Fit a model with an item design and build its :class:`FitResult` (DESIGN.md §39)."""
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
    out = design_em(
        problem,
        jnp.asarray(design),
        jnp.asarray(eta0),
        jnp.asarray(lower),
        jnp.asarray(upper),
        jnp.asarray(method.tol),
        max_iter=method.max_iter,
        n_newton=method.m_step_newton_steps,
    )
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
            "em_evaluations": np.arange(1, n_iter + 1, dtype=np.int32),
            "safeguard": np.zeros(n_iter, dtype=bool),
        }
    )
    return FitResult(
        parameters=params,
        loglik=float(out.loglik),
        log_posterior=float(out.log_posterior),
        converged=converged,
        n_iter=n_iter,
        n_em_evaluations=n_iter,
        n_safeguards=0,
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
    )
