r"""Wald tests of general hypotheses and profile-likelihood confidence intervals (DESIGN.md §37).

Result / Python shell layer behind :meth:`FitResult.wald` and :meth:`FitResult.profile_ci`.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import scipy.optimize
import scipy.stats
from jax import Array

from flexpyirt import _core
from flexpyirt._compile import LATENT_ITEM, TABLE_COLUMNS, Prepared, compile_problem, prepare
from flexpyirt._precision import check_precision, full_precision
from flexpyirt.errors import ConvergenceWarning, FlexpyirtWarning, SpecificationError
from flexpyirt.method import BAEM, MHRM, SOMALA
from flexpyirt.priors import eval_log_prior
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
_PROFILE_MAX_ITER = 2000
"""Smallest iteration budget of one EM run behind a profile likelihood (the fit's, if larger)."""
_PROFILE_RESTARTS = 4
"""Times an EM run that used up its budget is continued from where it stopped."""
_SCORE_TOL = 1e-6
"""Largest scaled, box-projected score of a refit that is accepted (DESIGN.md §37.9)."""
_ROUND_OFF = 64.0
"""Multiples of the machine epsilon by which a log posterior may fall from rounding alone."""


_information_oakes = jax.jit(_core.information_oakes)
_score = jax.jit(jax.grad(_core.log_posterior, argnums=1))


def prepare_design(
    res: FitResult,
    what: str,
    data: Any,
    *,
    group: Any,
    item_names: list[str] | None,
    table: pd.DataFrame,
    weights: Any,
    cluster: Any,
) -> Prepared:
    """Prepare the fitting data with the fit's sampling design (DESIGN.md §37.8, §38.8).

    Checks that ``weights`` are given exactly for a weighted fit and are the fit's (same total and
    number of rows with a positive weight), and that ``cluster`` has the fit's number of clusters;
    warns when a clustered fit is analysed without ``cluster``.
    """
    if res._sum_weights is not None and weights is None:
        raise SpecificationError(
            f"The fit used sampling weights; pass the same weights= to {what}."
        )
    if res._sum_weights is None and weights is not None:
        raise SpecificationError(
            "weights= is only for a fit with sampling weights; this fit has none."
        )
    if cluster is None and res._n_clusters is not None:
        warnings.warn(
            f"The fit used cluster=; without cluster= {what} treats respondents as independent. "
            "Pass the same cluster= for the cluster-robust correction.",
            FlexpyirtWarning,
            stacklevel=4,
        )
    prep = prepare(
        res._model,
        data,
        group=group,
        item_names=item_names,
        table=table,
        weights=weights,
        cluster=cluster,
    )
    if prep.y.shape[0] != res.n_obs:
        raise SpecificationError(
            f"data has {prep.y.shape[0]} rows (with a positive weight) but the fit used "
            f"{res.n_obs}; pass the fitting data."
        )
    if res._sum_weights is not None:
        assert prep.weights is not None
        total = float(prep.weights.sum())
        if not np.isclose(total, res._sum_weights, rtol=1e-10, atol=0.0):
            raise SpecificationError(
                f"The weights sum to {total:.10g} but the fit's sum to {res._sum_weights:.10g}; "
                "pass the fit's weights."
            )
    if (
        res._n_clusters is not None
        and prep.n_clusters is not None
        and prep.n_clusters != res._n_clusters
    ):
        raise SpecificationError(
            f"cluster= has {prep.n_clusters} clusters but the fit had {res._n_clusters}; "
            "pass the fit's clusters."
        )
    return prep


def design_matrices(
    problem: _core.CompiledProblem, eta: np.ndarray, prep: Prepared
) -> tuple[np.ndarray, np.ndarray]:
    r"""Return the inverse weighted information and the design-based covariance at ``eta``.

    :math:`\mathbf H_w^{-1}` and :math:`\mathbf V=\mathbf H_w^{-1}\mathbf B_w\mathbf H_w^{-1}`
    (DESIGN.md §17.6, §37.8): :math:`\mathbf H_w` is the Oakes information of the weighted log
    posterior and :math:`\mathbf B_w` the middle matrix of ``fit(se="sandwich")`` with the same
    weights and clusters (Binder, 1983).
    """
    from flexpyirt.fit import _sandwich_meat

    eta_j = jnp.asarray(eta)
    info = np.asarray(_information_oakes(problem, eta_j), dtype=np.float64)
    info = 0.5 * (info + info.T)
    meat = np.asarray(_sandwich_meat(problem, eta_j, prep), dtype=np.float64)
    inverse = np.linalg.inv(info)
    vcov = inverse @ meat @ inverse
    return inverse, 0.5 * (vcov + vcov.T)


class _AboveMaximumError(Exception):
    """A restricted refit reached a higher log posterior than the unrestricted maximum."""

    def __init__(self, log_posterior: float) -> None:
        super().__init__(log_posterior)
        self.log_posterior = log_posterior


class _UnconvergedError(Exception):
    """A refit behind a profile likelihood did not converge within its iteration budget."""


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


@full_precision
def wald(
    res: FitResult,
    hypothesis: Any,
    *,
    rhs: Any = None,
) -> pd.DataFrame:
    r"""Wald test of :math:`H_0:\ g(\boldsymbol\eta)=\mathbf c` (see :meth:`FitResult.wald`)."""
    check_precision()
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
            return jnp.atleast_1d(jnp.asarray(hypothesis(params), dtype=float))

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


def _projected_score(problem: _core.CompiledProblem, eta: Array) -> float:
    r"""Largest scaled, box-projected score of the log posterior at ``eta`` (DESIGN.md §37.9).

    At a maximum of :math:`f=\ell+\log\pi` over the box :math:`l\le\eta\le u`, the score
    :math:`g=\nabla f` is 0 for a parameter inside its bounds, :math:`\le0` at a lower bound and
    :math:`\ge0` at an upper bound (the Karush–Kuhn–Tucker conditions; Bertsekas, 1982). With
    :math:`s_i=1+|\eta_i|`, :math:`x_i=\eta_i/s_i` and :math:`v_i=s_ig_i/N` (:math:`N` the
    total count, at least 1), the projected-gradient residual

    .. math::
        r_i=\operatorname{clip}(x_i+v_i,\ l_i/s_i,\ u_i/s_i)-x_i

    is 0 exactly under those conditions. Returns :math:`\max_i|r_i|`, or ``inf`` when the score
    is not finite or ``eta`` is outside its bounds. Dividing by :math:`N` makes it the score
    per observation, so it does not depend on the scale of the weights.
    """
    if eta.shape[0] == 0:
        return 0.0
    lower, upper = (np.asarray(b, dtype=float) for b in _core._eta_bounds(problem, eta))
    score = np.asarray(_score(problem, eta), dtype=float)
    value = np.asarray(eta, dtype=float)
    if not np.isfinite(score).all() or np.any(value < lower) or np.any(value > upper):
        return math.inf
    scale = 1.0 + np.abs(value)
    total = max(1.0, float(np.sum(np.asarray(problem.counts))))
    scaled = value / scale
    residual = np.clip(scaled + scale * score / total, lower / scale, upper / scale) - scaled
    return float(np.max(np.abs(residual)))


def _converged_em(
    problem: _core.CompiledProblem, start: np.ndarray, method: BAEM
) -> _core.EMResult:
    """Run EM until its log posterior can be used in a profile likelihood (DESIGN.md §37.9).

    A profile likelihood needs the maximum over the other parameters; a run that stopped short
    of it gives a log posterior that is too low. A run is accepted when

    - its log posterior and parameters are finite, and the log posterior did not fall, within
      the run or from the run it continues (beyond :data:`_ROUND_OFF` machine epsilons);
    - its projected score (:func:`_projected_score`) is at most :data:`_SCORE_TOL`; and
    - it met ``method.tol``, or it continues an earlier run. EM creeping to a maximum on a
      bound never meets ``tol``, but it reaches a point where the projected score vanishes.

    A run that is not accepted is continued from where it stopped, at most
    :data:`_PROFILE_RESTARTS` times; then, or as soon as the first condition fails,
    :class:`_UnconvergedError` is raised. A log posterior that has merely stopped rising is not
    accepted. The projected score is a necessary first-order condition, not a proof of a
    global maximum over the other parameters.
    """
    from flexpyirt.fit import _run_em

    def allowance(reference: np.ndarray | float) -> np.ndarray:
        eps = float(np.finfo(np.asarray(problem.counts).dtype).eps)
        return np.asarray(_ROUND_OFF * eps * (1.0 + np.abs(reference)))

    def sound(run: _core.EMResult) -> bool:
        history = np.asarray(run.log_posterior_history, dtype=float)[: int(run.n_iter)]
        finite = (
            np.isfinite(float(run.log_posterior))
            and np.isfinite(np.asarray(run.eta)).all()
            and np.isfinite(history).all()
        )
        return bool(finite and not np.any(np.diff(history) < -allowance(history[:-1])))

    run, _ = _run_em(problem, start, method)
    for attempt in range(_PROFILE_RESTARTS + 1):
        if not sound(run):
            break
        met = bool(run.converged) or attempt > 0
        if met and _projected_score(problem, jnp.asarray(run.eta)) <= _SCORE_TOL:
            return run
        if attempt == _PROFILE_RESTARTS:
            break
        before = float(run.log_posterior)
        run, _ = _run_em(problem, np.asarray(run.eta, dtype=float), method)
        if not float(run.log_posterior) >= before - float(allowance(before)):
            break
    raise _UnconvergedError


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


@full_precision
def profile_ci(
    res: FitResult,
    data: Any,
    *,
    params: Iterable[str] | None = None,
    level: float = 0.95,
    group: Any = None,
    item_names: list[str] | None = None,
    weights: Any = None,
    cluster: Any = None,
) -> pd.DataFrame:
    r"""Profile-likelihood confidence intervals (see :meth:`FitResult.profile_ci`).

    With ``weights`` or ``cluster`` the profiled function is the weighted log pseudo-likelihood
    and the cut-off of parameter :math:`k` is :math:`\delta_k\chi^2_{1,\text{level}}`,
    :math:`\delta_k=[\mathbf H_w^{-1}\mathbf B_w\mathbf H_w^{-1}]_{kk}/[\mathbf H_w^{-1}]_{kk}`
    (Rao & Scott, 1984; DESIGN.md §37.8).
    """
    check_precision()
    if isinstance(level, bool) or not isinstance(level, (int, float)) or not 0.0 < level < 1.0:
        raise SpecificationError(f"level must be a number in (0, 1), got {level!r}.")
    if res._model.is_empirical_histogram:
        raise SpecificationError(
            "profile_ci() is not available with an EmpiricalHistogram latent distribution."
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
    prep = prepare_design(
        res,
        "profile_ci()",
        data,
        group=labels_group,
        item_names=item_names,
        table=table,
        weights=weights,
        cluster=cluster,
    )
    design = weights is not None or cluster is not None
    if isinstance(res._method, SOMALA):
        raise SpecificationError(
            "profile_ci() is not available for a SOMALA fit yet; refit with method=MHRM() or "
            "method=BAEM() first."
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
    method = replace(
        base,
        tol=min(base.tol, _PROFILE_TOL),
        max_iter=max(base.max_iter, _PROFILE_MAX_ITER),
        warmup_dtype=None,
        e_step_dtype=None,
    )
    quad = res._quadrature

    # The maximum itself, refitted tightly from the estimates.
    full = compile_problem(spec, prep.y, prep.group, prep.table, quad, weights=prep.weights)
    try:
        best = _converged_em(full.problem, np.asarray(res._eta, dtype=np.float64), method)
    except _UnconvergedError:
        warnings.warn(
            "profile_ci(): the refit of the maximum from the estimates did not converge to "
            f"tol={method.tol:g} within {(_PROFILE_RESTARTS + 1) * method.max_iter} EM "
            "iterations, so there is no maximum to profile from; every interval is NaN.",
            ConvergenceWarning,
            stacklevel=3,
        )
        frame = pd.DataFrame(
            {
                "parameter": chosen,
                "estimate": [float(res._eta[lookup[label]]) for label in chosen],
                "lower": math.nan,
                "upper": math.nan,
                "lower_at_bound": False,
                "upper_at_bound": False,
            }
        )
        if design:
            frame["design_effect"] = math.nan
        return frame
    eta_hat = np.asarray(best.eta, dtype=np.float64)
    top_ref = [float(best.log_posterior)]  # moved up when a refit finds a higher maximum
    critical = float(scipy.stats.chi2.ppf(level, 1))
    se = np.full(eta_hat.shape[0], np.nan)
    free = res.parameters[res.parameters["free"]].drop_duplicates("free_id")
    se[free["free_id"].to_numpy(dtype=int)] = free["se"].to_numpy(dtype=float)
    scale = np.ones(eta_hat.shape[0])
    if design:
        # Rao-Scott scaling of each profile (DESIGN.md §37.8); the step uses sqrt([H_w^-1]_kk).
        inverse, vcov = design_matrices(full.problem, eta_hat, prep)
        scale = np.diag(vcov) / np.diag(inverse)
        se = np.sqrt(np.diag(inverse))
    bounds = res.parameters[res.parameters["free"]].drop_duplicates("free_id")
    lower_bound = np.full(eta_hat.shape[0], -np.inf)
    upper_bound = np.full(eta_hat.shape[0], np.inf)
    lower_bound[bounds["free_id"].to_numpy(dtype=int)] = bounds["lower"].to_numpy(dtype=float)
    upper_bound[bounds["free_id"].to_numpy(dtype=int)] = bounds["upper"].to_numpy(dtype=float)

    priors = full.problem.priors
    rows = []
    for label in chosen:
        fid = lookup[label]
        start = np.delete(eta_hat, fid)
        cut = critical * float(scale[fid])

        def own_log_prior(value: float, fid: int = fid) -> float:
            # Fixing the parameter takes it, and its prior, out of the restricted problem; the
            # log posterior at the trial value still has that term (once per free_id, in the
            # coordinate of eta).
            return float(
                eval_log_prior(
                    jnp.asarray(value, dtype=priors.param1.dtype),
                    priors.kind[fid],
                    priors.param1[fid],
                    priors.param2[fid],
                )
            )

        def deviance(
            value: float,
            fid: int = fid,
            start: np.ndarray = start,
            cut: float = cut,
            own_log_prior: Callable[[float], float] = own_log_prior,
        ) -> float:
            t = _fixed_table(prep.table, fid, value)
            prob = compile_problem(spec, prep.y, prep.group, t, quad, weights=prep.weights).problem
            run = _converged_em(prob, start, method)
            log_posterior = float(run.log_posterior) + own_log_prior(value)
            dev = 2.0 * (top_ref[0] - log_posterior)
            if dev < -_ABOVE_MAX_TOL:
                raise _AboveMaximumError(log_posterior)
            return dev - cut

        step = se[fid] if np.isfinite(se[fid]) and se[fid] > 0 else 0.1 * (1.0 + abs(eta_hat[fid]))
        ends = []
        for direction, bound in ((-1.0, lower_bound[fid]), (1.0, upper_bound[fid])):
            try:
                for attempt in range(_MAX_REANCHOR + 1):
                    try:
                        ends.append(_end_point(deviance, eta_hat[fid], direction, bound, step, cut))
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
            except _UnconvergedError:
                side = "lower" if direction < 0 else "upper"
                warnings.warn(
                    f"profile_ci(): a refit with {label} fixed did not converge to "
                    f"tol={method.tol:g} within {(_PROFILE_RESTARTS + 1) * method.max_iter} EM "
                    f"iterations while searching for the {side} end; that end of the interval "
                    "is NaN.",
                    ConvergenceWarning,
                    stacklevel=3,
                )
                ends.append((math.nan, False))
        (lower, lower_hit), (upper, upper_hit) = ends
        row = {
            "parameter": label,
            "estimate": float(eta_hat[fid]),
            "lower": lower,
            "upper": upper,
            "lower_at_bound": lower_hit,
            "upper_at_bound": upper_hit,
        }
        if design:
            row["design_effect"] = float(scale[fid])
        rows.append(row)
    return pd.DataFrame(rows)
