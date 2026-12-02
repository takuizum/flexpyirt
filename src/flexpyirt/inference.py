r"""Wald tests of general hypotheses and profile-likelihood confidence intervals (DESIGN.md §37).

Result / Python shell layer behind :meth:`FitResult.wald` and :meth:`FitResult.profile_ci`.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import scipy.optimize
import scipy.stats

from flexpyirt._compile import LATENT_ITEM, TABLE_COLUMNS, compile_problem, prepare
from flexpyirt._precision import check_x64
from flexpyirt.errors import ConvergenceWarning, SpecificationError
from flexpyirt.method import BAEM, MHRM
from flexpyirt.result import FitResult

__all__ = ["free_parameter_labels", "profile_ci", "wald"]

_PROFILE_TOL = 1e-9
"""EM tolerance of the refits behind a profile likelihood (on the largest parameter change)."""
_ROOT_XTOL = 1e-7
"""Absolute tolerance of the interval end points (Brent's method)."""
_MAX_EXPAND = 40
"""Largest number of steps when searching for an end point."""
_FIXED_STEPS = 8
"""Steps of half the Wald half-width before the step starts doubling."""
_ABOVE_MAX_TOL = 1e-6
"""A restricted refit above the maximum by more than this (deviance units) is noticed."""
_REANCHOR_TOL = 1e-2
"""Excess up to which the maximum is moved to the refit and the search restarted (DESIGN §37)."""
_MAX_REANCHOR = 5


class _AboveMaximumError(Exception):
    """A restricted refit reached a higher log posterior than the unrestricted maximum."""

    def __init__(self, log_posterior: float) -> None:
        super().__init__(log_posterior)
        self.log_posterior = log_posterior


def free_parameter_labels(res: FitResult) -> tuple[list[str], dict[str, int]]:
    """Return one label per free parameter (``free_id`` order) and every accepted label.

    A parameter is ``item.param`` (``latent.param`` for the latent distribution), with the
    group first (``group.item.param``) in a multiple-group model. A parameter shared by several
    rows (equality constraints) is named by its first row; every row's label is accepted.
    """
    multigroup = res._model.is_multigroup
    free = res.parameters[res.parameters["free"]]
    names: list[str] = [""] * int(res._eta.shape[0])
    lookup: dict[str, int] = {}
    for g, item, param, fid in zip(
        free["group"], free["item"], free["param"], free["free_id"], strict=True
    ):
        base = f"{'latent' if item == LATENT_ITEM else item}.{param}"
        label = f"{g}.{base}" if multigroup else base
        fid = int(fid)
        lookup.setdefault(label, fid)
        if not names[fid]:
            names[fid] = label
    return names, lookup


def _row(spec: Mapping[str, float], lookup: Mapping[str, int], n_free: int) -> np.ndarray:
    row = np.zeros(n_free)
    for label, coef in spec.items():
        if label not in lookup:
            raise SpecificationError(
                f"Unknown free parameter {label!r}; see FitResult.free_parameter_names."
            )
        row[lookup[label]] += float(coef)
    return row


def wald(
    res: FitResult,
    hypothesis: Any,
    *,
    rhs: Any = None,
) -> pd.DataFrame:
    r"""Wald test of :math:`H_0:\ g(\boldsymbol\eta)=\mathbf c` (see :meth:`FitResult.wald`)."""
    check_x64()
    if res.vcov is None:
        raise SpecificationError(
            "wald() needs the covariance matrix of the estimates; fit with se= (not None)."
        )
    names, lookup = free_parameter_labels(res)
    n_free = len(names)
    eta = np.asarray(res._eta, dtype=np.float64)
    vcov = np.asarray(res.vcov, dtype=np.float64)
    if callable(hypothesis):

        def g(e: jax.Array) -> jax.Array:
            params = {name: e[k] for k, name in enumerate(names)}
            params.update({label: e[k] for label, k in lookup.items()})
            return jnp.atleast_1d(jnp.asarray(hypothesis(params), dtype=jnp.float64))

        e_j = jnp.asarray(eta)
        value = np.asarray(g(e_j), dtype=np.float64)
        jac = np.asarray(jax.jacobian(g)(e_j), dtype=np.float64).reshape(value.size, n_free)
    else:
        if isinstance(hypothesis, Mapping):
            rows = [_row(hypothesis, lookup, n_free)]
            jac = np.vstack(rows)
        elif isinstance(hypothesis, np.ndarray) or (
            isinstance(hypothesis, Sequence)
            and hypothesis
            and not isinstance(hypothesis[0], Mapping)
        ):
            jac = np.atleast_2d(np.asarray(hypothesis, dtype=np.float64))
            if jac.shape[1] != n_free:
                raise SpecificationError(
                    f"A hypothesis matrix needs {n_free} columns (the free parameters in "
                    f"FitResult.free_parameter_names order), got {jac.shape[1]}."
                )
        elif isinstance(hypothesis, Sequence) and hypothesis:
            jac = np.vstack([_row(h, lookup, n_free) for h in hypothesis])
        else:
            raise SpecificationError(
                "hypothesis must be a mapping {parameter: coefficient}, a list of them, an "
                "(r, n_free) matrix, or a callable params -> value."
            )
        value = jac @ eta
    r = value.size
    try:
        c = np.zeros(r) if rhs is None else np.atleast_1d(np.asarray(rhs, dtype=np.float64))
    except (TypeError, ValueError) as exc:
        raise SpecificationError("rhs must be a number or a 1-D array of numbers.") from exc
    if c.shape != (r,):
        raise SpecificationError(f"rhs must have {r} value(s), got shape {c.shape}.")
    if not np.all(np.isfinite(jac)) or not np.all(np.isfinite(value)):
        raise SpecificationError("The hypothesis or its derivative is not finite at the estimates.")
    diff = value - c
    middle = jac @ vcov @ jac.T
    rank = int(np.linalg.matrix_rank(middle))
    if rank < r:
        raise SpecificationError(
            f"The {r} hypothesis rows are linearly dependent (rank {rank} of L V L'); drop the "
            "redundant ones."
        )
    stat = float(diff @ np.linalg.solve(middle, diff))
    return pd.DataFrame({"W": [stat], "df": [r], "p": [float(scipy.stats.chi2.sf(stat, r))]})


def _fixed_table(table: pd.DataFrame, fid: int, value: float) -> pd.DataFrame:
    """``table`` with free parameter ``fid`` fixed at ``value`` and the later ids renumbered."""
    out = table.copy()
    rows = out["free_id"] == fid
    out.loc[rows, "free"] = False
    out.loc[rows, "value"] = value
    out.loc[rows, "free_id"] = -1
    later = out["free_id"] > fid
    out.loc[later, "free_id"] = out.loc[later, "free_id"] - 1
    return out


def _end_point(
    deviance: Any, estimate: float, direction: float, bound: float, step: float, critical: float
) -> tuple[float, bool]:
    """Return one end point of a profile interval and whether it is the parameter's bound.

    Walks away from the estimate (steps of half the Wald half-width, doubling after
    :data:`_FIXED_STEPS`) to the first point whose deviance reaches the cut-off, then solves
    within that last step by Brent's method, so the end point is the first crossing: the
    interval is the connected region around the estimate (DESIGN.md §37).
    """
    inner = float(estimate)
    width = 0.5 * math.sqrt(critical) * step
    for k in range(_MAX_EXPAND):
        outer = inner + direction * width
        clipped = (direction < 0 and outer <= bound) or (direction > 0 and outer >= bound)
        if clipped:
            # Stay strictly inside the parameter space.
            outer = bound - direction * 1e-8 * (1.0 + abs(bound))
        above = deviance(outer) >= 0.0
        if clipped and not above:
            # The deviance stays below the cut-off up to the bound.
            return float(bound), True
        if above:
            lo, hi = sorted((inner, outer))
            root = scipy.optimize.brentq(deviance, lo, hi, xtol=_ROOT_XTOL, rtol=1e-12)
            return float(root), False
        inner = outer
        if k >= _FIXED_STEPS:
            width *= 2.0
    return math.nan, False


def profile_ci(
    res: FitResult,
    data: Any,
    *,
    params: Iterable[str] | None = None,
    level: float = 0.95,
    group: Any = None,
    item_names: list[str] | None = None,
) -> pd.DataFrame:
    r"""Profile-likelihood confidence intervals (see :meth:`FitResult.profile_ci`)."""
    from flexpyirt.fit import _run_em

    check_x64()
    if isinstance(level, bool) or not isinstance(level, (int, float)) or not 0.0 < level < 1.0:
        raise SpecificationError(f"level must be a number in (0, 1), got {level!r}.")
    if res._model.is_empirical_histogram:
        raise SpecificationError(
            "profile_ci() is not available with an EmpiricalHistogram latent distribution."
        )
    if res._sum_weights is not None:
        raise SpecificationError(
            "profile_ci() is not available for fits with sampling weights (weights=)."
        )
    names, lookup = free_parameter_labels(res)
    chosen = list(names) if params is None else list(params)
    unknown = [p for p in chosen if p not in lookup]
    if unknown:
        raise SpecificationError(
            f"Unknown free parameters {unknown}; see FitResult.free_parameter_names."
        )
    spec = res._model
    labels_group = group
    table = res.parameters[list(TABLE_COLUMNS)].copy()
    table["value"] = res.parameters["estimate"].to_numpy()
    prep = prepare(spec, data, group=labels_group, item_names=item_names, table=table)
    if prep.y.shape[0] != res.n_obs:
        raise SpecificationError(
            f"data has {prep.y.shape[0]} rows but the fit used {res.n_obs}; pass the fitting data."
        )
    if isinstance(res._method, MHRM):
        # The profile of the marginal likelihood on the result's quadrature (the one its loglik
        # uses), maximized by BA-EM: deterministic, unlike MH-RM refits (DESIGN.md §42.9).
        if res._quadrature.kind == "adaptive_qmc":
            raise SpecificationError(
                "profile_ci() of an MH-RM fit refits by BA-EM on the result's quadrature, which "
                "is adaptive here (6 or more factors); it needs fixed nodes."
            )
        base = BAEM()
    else:
        base = res._baem
    method = replace(base, tol=min(base.tol, _PROFILE_TOL), warmup_dtype=None)
    quad = res._quadrature

    # The maximum itself, refitted tightly from the estimates.
    full = compile_problem(spec, prep.y, prep.group, prep.table, quad)
    best, _ = _run_em(full.problem, np.asarray(res._eta, dtype=np.float64), method)
    eta_hat = np.asarray(best.eta, dtype=np.float64)
    top_ref = [float(best.log_posterior)]  # moved up when a refit finds a higher maximum
    critical = float(scipy.stats.chi2.ppf(level, 1))
    se = np.full(eta_hat.shape[0], np.nan)
    free = res.parameters[res.parameters["free"]].drop_duplicates("free_id")
    se[free["free_id"].to_numpy(dtype=int)] = free["se"].to_numpy(dtype=float)
    bounds = res.parameters[res.parameters["free"]].drop_duplicates("free_id")
    lower_bound = np.full(eta_hat.shape[0], -np.inf)
    upper_bound = np.full(eta_hat.shape[0], np.inf)
    lower_bound[bounds["free_id"].to_numpy(dtype=int)] = bounds["lower"].to_numpy(dtype=float)
    upper_bound[bounds["free_id"].to_numpy(dtype=int)] = bounds["upper"].to_numpy(dtype=float)

    rows = []
    for label in chosen:
        fid = lookup[label]
        start = np.delete(eta_hat, fid)

        def deviance(value: float, fid: int = fid, start: np.ndarray = start) -> float:
            t = _fixed_table(prep.table, fid, value)
            prob = compile_problem(spec, prep.y, prep.group, t, quad).problem
            run, _ = _run_em(prob, start, method)
            dev = 2.0 * (top_ref[0] - float(run.log_posterior))
            if dev < -_ABOVE_MAX_TOL:
                raise _AboveMaximumError(float(run.log_posterior))
            return dev - critical

        step = se[fid] if np.isfinite(se[fid]) and se[fid] > 0 else 0.1 * (1.0 + abs(eta_hat[fid]))
        ends = []
        for direction, bound in ((-1.0, lower_bound[fid]), (1.0, upper_bound[fid])):
            try:
                for attempt in range(_MAX_REANCHOR + 1):
                    try:
                        ends.append(
                            _end_point(deviance, eta_hat[fid], direction, bound, step, critical)
                        )
                        break
                    except _AboveMaximumError as above:
                        # EM stopped short of a maximum on a bound (slow creep): a little
                        # higher is the maximum; move to it and search again.
                        excess = 2.0 * (above.log_posterior - top_ref[0])
                        if excess > _REANCHOR_TOL or attempt == _MAX_REANCHOR:
                            raise
                        top_ref[0] = above.log_posterior
            except _AboveMaximumError:
                warnings.warn(
                    f"profile_ci(): a refit with {label} fixed reached a higher log-likelihood "
                    "than the maximum (another local maximum, or numerical trouble at extreme "
                    "parameter values); that end of the interval is NaN.",
                    ConvergenceWarning,
                    stacklevel=3,
                )
                ends.append((math.nan, False))
        (lower, lower_hit), (upper, upper_hit) = ends
        rows.append(
            {
                "parameter": label,
                "estimate": float(eta_hat[fid]),
                "lower": lower,
                "upper": upper,
                "lower_at_bound": lower_hit,
                "upper_at_bound": upper_hit,
            }
        )
    return pd.DataFrame(rows)
