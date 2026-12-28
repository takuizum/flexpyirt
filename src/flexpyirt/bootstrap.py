r"""Parametric and nonparametric bootstrap of a fitted model (DESIGN.md §36).

Result / Python shell layer. :func:`bootstrap` draws ``n_replicates`` data sets from a fit,
re-estimates the model on all of them together with the batched estimator (DESIGN.md §30) and
returns the replicate estimates, bootstrap standard errors, percentile intervals and, for a
user statistic, its bootstrap distribution and :math:`p`-value (Efron & Tibshirani, 1993).
"""

from __future__ import annotations

import html
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal, get_args

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from flexpyirt import _batch, _core, _verbose
from flexpyirt._compile import (
    LATENT_ITEM,
    TABLE_COLUMNS,
    Prepared,
    coerce_groups,
    coerce_responses,
    compile_problem,
    prepare,
)
from flexpyirt._precision import check_precision, full_precision
from flexpyirt._progress import ProgressLine, check_progress, progress_line
from flexpyirt._warnings import warn_user
from flexpyirt.errors import FlexpyirtWarning, SpecificationError
from flexpyirt.method import MHRM, SOMALA
from flexpyirt.result import _HTML_STYLE, FitResult, _frame_to_html_table, _is_prng_key

__all__ = ["BootstrapKind", "BootstrapResult", "bootstrap"]

BootstrapKind = Literal["parametric", "nonparametric"]
"""Kinds of :func:`bootstrap`."""
Alternative = Literal["greater", "less", "two_sided"]
"""Alternatives of :meth:`BootstrapResult.p_value`."""


def _labels(parameters: pd.DataFrame, n_free: int, multigroup: bool) -> list[str]:
    """One label per free parameter (``free_id``): ``item.param`` (``group.item.param``)."""
    free = parameters[parameters["free"]].drop_duplicates("free_id").sort_values("free_id")
    labels = [""] * n_free
    for g, item, param, fid in zip(
        free["group"], free["item"], free["param"], free["free_id"], strict=True
    ):
        name = f"{item}.{param}" if item != LATENT_ITEM else f"latent.{param}"
        labels[int(fid)] = f"{g}.{name}" if multigroup else name
    return labels


@dataclass(frozen=True)
class BootstrapResult:
    r"""Result of :meth:`FitResult.bootstrap` / :func:`flexpyirt.bootstrap.bootstrap`.

    Attributes
    ----------
    kind : {"parametric", "nonparametric"}
        How the data sets were drawn.
    replicates : DataFrame
        One row per replicate and one column per free parameter (``item.param``, with the group
        first for a multiple-group fit): the replicate estimates. Replicates that did not
        converge or could not be fitted are rows of NaN.
    converged : ndarray of bool
        Whether each replicate converged.
    parameters : DataFrame
        One row per free parameter: ``parameter``, ``estimate`` (the original fit), ``se`` (its
        standard error, NaN without one), ``boot_mean``, ``boot_se`` (the standard deviation of
        the converged replicates), ``bias`` (``boot_mean - estimate``), and ``lower`` /
        ``upper``, the percentile interval at ``level``.
    level : float
        Level of the intervals in ``parameters``.
    statistics : ndarray or None
        ``statistic`` of every replicate, shape ``(n_replicates, ...)`` (NaN for failed
        replicates); ``None`` without a statistic.
    observed : ndarray or None
        ``statistic`` of the original fit.
    """

    kind: BootstrapKind
    replicates: pd.DataFrame
    converged: np.ndarray
    parameters: pd.DataFrame
    level: float
    statistics: np.ndarray | None = None
    observed: np.ndarray | None = None

    @property
    def n_replicates(self) -> int:
        """Number of replicates drawn."""
        return int(self.converged.shape[0])

    @property
    def n_converged(self) -> int:
        """Number of replicates that converged (the ones used)."""
        return int(self.converged.sum())

    def interval(self, level: float = 0.95) -> pd.DataFrame:
        r"""Return percentile intervals of the parameters at ``level``.

        The :math:`\alpha/2` and :math:`1-\alpha/2` quantiles of the converged replicates,
        :math:`\alpha=1-\text{level}` (Efron & Tibshirani, 1993, ch. 13).

        Returns
        -------
        DataFrame
            ``parameter``, ``lower``, ``upper``.
        """
        lower, upper = _percentile_interval(self.replicates.to_numpy()[self.converged], level)
        return pd.DataFrame(
            {"parameter": list(self.replicates.columns), "lower": lower, "upper": upper}
        )

    def p_value(self, alternative: Alternative = "greater") -> np.ndarray:
        r"""Return the bootstrap :math:`p`-value of the statistic.

        For ``"greater"``, :math:`p=(1+\#\{b:T_b^*\ge T\})/(1+B)` over the :math:`B` converged
        replicates with a finite statistic (Davison & Hinkley, 1997, eq. 4.11); ``"less"``
        counts :math:`T_b^*\le T`, and ``"two_sided"`` is twice the smaller of the two, at most
        1. With a parametric bootstrap from the fitted model this is the parametric bootstrap
        goodness-of-fit test (Tollenaar & Mooijaart, 2003). Elementwise for a vector statistic.

        Raises
        ------
        SpecificationError
            Without a statistic, or for an unknown ``alternative``.
        """
        if self.statistics is None or self.observed is None:
            raise SpecificationError("p_value() needs bootstrap(..., statistic=...).")
        if alternative not in get_args(Alternative):
            raise SpecificationError(
                f"Unknown alternative={alternative!r}; use one of {list(get_args(Alternative))}."
            )
        stats = self.statistics[self.converged]
        valid = np.isfinite(stats)
        n_valid = valid.sum(axis=0)
        ge = np.sum(valid & (stats >= self.observed), axis=0)
        le = np.sum(valid & (stats <= self.observed), axis=0)
        p_ge = (1.0 + ge) / (1.0 + n_valid)
        p_le = (1.0 + le) / (1.0 + n_valid)
        if alternative == "greater":
            return np.asarray(p_ge)
        if alternative == "less":
            return np.asarray(p_le)
        return np.asarray(np.minimum(1.0, 2.0 * np.minimum(p_ge, p_le)))

    def summary(self, *, digits: int = 4) -> str:
        """Return a readable plain-text summary with the parameter table."""
        if isinstance(digits, bool) or not isinstance(digits, int) or digits < 0:
            raise SpecificationError(f"digits must be a non-negative integer, got {digits!r}.")
        lines = [
            f"flexpyirt BootstrapResult ({self.kind})",
            f"  Replicates:  {self.n_converged} converged / {self.n_replicates}",
            f"  Intervals:   percentile, level {self.level:g}",
            "",
            self.parameters.to_string(
                index=False, float_format=lambda v: f"{v:.{digits}f}", na_rep="NaN"
            ),
        ]
        return "\n".join(lines)

    def __str__(self) -> str:
        """Concise one-line summary."""
        return (
            f"BootstrapResult(kind={self.kind!r}, {self.n_converged}/{self.n_replicates} "
            f"converged, {self.replicates.shape[1]} parameters)"
        )

    def _repr_html_(self) -> str:
        """HTML summary for Jupyter notebooks."""
        meta = [
            ("Kind", self.kind),
            ("Replicates", f"{self.n_converged} converged / {self.n_replicates}"),
            ("Intervals", f"percentile, level {self.level:g}"),
        ]
        rows = "".join(
            f"<tr><th>{html.escape(k)}</th><td>{html.escape(v)}</td></tr>" for k, v in meta
        )
        return (
            f"{_HTML_STYLE}"
            '<div class="flexpyirt-result">'
            '<div class="flexpyirt-header">flexpyirt BootstrapResult</div>'
            f'<table class="flexpyirt-meta"><tbody>{rows}</tbody></table>'
            f"{_frame_to_html_table(self.parameters, digits=4)}"
            "</div>"
        )


def _percentile_interval(values: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(level, bool) or not isinstance(level, (int, float)) or not 0.0 < level < 1.0:
        raise SpecificationError(f"level must be a number in (0, 1), got {level!r}.")
    alpha = 1.0 - float(level)
    if values.shape[0] == 0:
        nan = np.full(values.shape[1], np.nan)
        return nan, nan
    lower = np.quantile(values, alpha / 2.0, axis=0)
    upper = np.quantile(values, 1.0 - alpha / 2.0, axis=0)
    return np.asarray(lower), np.asarray(upper)


def _pad_problem(problem: _core.CompiledProblem, n_rows: int) -> _core.CompiledProblem:
    """Pad the pattern rows to ``n_rows`` with zero-count rows (as ``pad_patterns``, §4.1)."""
    extra = n_rows - int(problem.y.shape[0])
    if extra == 0:
        return problem
    return replace(
        problem,
        y=jnp.concatenate([problem.y, jnp.zeros((extra, problem.y.shape[1]), problem.y.dtype)]),
        counts=jnp.concatenate([problem.counts, jnp.zeros((extra,), problem.counts.dtype)]),
        group=jnp.concatenate([problem.group, jnp.zeros((extra,), problem.group.dtype)]),
    )


def _run_all(
    problems: list[_core.CompiledProblem],
    eta0: np.ndarray,
    res: FitResult,
    batch_size: int | None,
    line: ProgressLine | None = None,
) -> list[_core.EMResult | None]:
    """Estimate every replicate: together when they stack, else one by one (DESIGN.md §36.4)."""
    from flexpyirt.fit import _run_em, _run_options

    method = res._baem
    if not problems:
        return []
    n_rows = max(int(p.y.shape[0]) for p in problems)
    padded = [_pad_problem(p, n_rows) for p in problems]
    stack = (
        _batch.stack_problems(padded, [eta0] * len(padded))
        if method.warmup_dtype is None
        and method.e_step_dtype is None
        and all(p.blocks is None for p in padded)
        # Testlets with a copula have per-replicate sub-pattern tables: one by one (§40.6).
        and not padded[0].copulas
        else None
    )
    if stack is not None:
        _note(line, f"estimating {len(problems)} replicates together", force=True)
        _verbose.info(f"bootstrap: estimating {len(problems)} replicates together (batched EM)")
        runs: list[_core.EMResult | None] = list(
            _batch.run_batch(
                stack, problem=padded[0], batch_size=batch_size, **_run_options(method)
            )
        )
        return runs
    out: list[_core.EMResult | None] = []
    _verbose.info(f"bootstrap: estimating {len(problems)} replicates one by one")
    for b, prob in enumerate(problems):
        _note(line, f"estimating replicate {b + 1}/{len(problems)}")
        with _verbose.quiet():
            run, _ = _run_em(prob, eta0, method)
        out.append(run)
    return out


def _log_replicate(b: int, n_replicates: int, converged: bool, n_iter: int, loglik: float) -> None:
    """Report one replicate at verbose level 2 (DESIGN.md §50)."""
    _verbose.debug(
        f"replicate {b + 1}/{n_replicates}: {'converged' if converged else 'not converged'} "
        f"after {n_iter} iterations, log-lik {loglik:.6f}"
    )


def _observed_data(
    res: FitResult, data: Any, group: Any, item_names: list[str] | None
) -> tuple[np.ndarray, np.ndarray]:
    y = coerce_responses(data, res._model, item_names=item_names)
    codes, _ = coerce_groups(group, res._model, y.shape[0])
    if y.shape[0] != res.n_obs:
        raise SpecificationError(
            f"data has {y.shape[0]} rows but the fit used {res.n_obs}; pass the fitting data."
        )
    return y, codes


def _design_strata(group: np.ndarray, psu: np.ndarray) -> np.ndarray:
    """Return the strata of the design-based bootstrap (DESIGN.md §36.8).

    The model's groups when every primary sampling unit lies in one group, else one stratum.
    """
    keyed = np.unique(np.column_stack([psu, group]), axis=0)
    if np.unique(keyed[:, 0]).size == keyed.shape[0]:
        return np.asarray(group, dtype=np.int64)
    return np.zeros(group.shape[0], dtype=np.int64)


def _design_draws(
    key: jax.Array, strata: np.ndarray, psu: np.ndarray, n_replicates: int
) -> tuple[np.ndarray, np.ndarray]:
    r"""Draw the rescaling-bootstrap counts of every row (Rao, Wu & Yue, 1992; DESIGN.md §36.8).

    In each stratum :math:`h` with :math:`n_h` primary sampling units (PSUs), :math:`n_h-1` PSUs
    are drawn with replacement; :math:`r_{hc}` is the number of times PSU :math:`c` is drawn.

    Returns
    -------
    counts : ndarray of int, shape (n_replicates, N)
        :math:`r_{hc}` of each row's PSU.
    factor : ndarray, shape (N,)
        :math:`n_h/(n_h-1)` of each row's stratum, so that the replicate weight of row
        :math:`i` in PSU :math:`c` of stratum :math:`h` is
        :math:`w_i^{(b)}=w_i\,\frac{n_h}{n_h-1}\,r_{hc}^{(b)}`.
    """
    n_rows = psu.shape[0]
    counts = np.zeros((n_replicates, n_rows), dtype=np.int64)
    factor = np.ones(n_rows)
    stratum_ids = np.unique(strata)
    units = []
    for h in stratum_ids:
        members = strata == h
        u, local = np.unique(psu[members], return_inverse=True)
        if u.size < 2:
            raise SpecificationError(
                "The design-based bootstrap needs at least two primary sampling units (clusters, "
                "or rows without cluster=) in every stratum (group)."
            )
        factor[members] = u.size / (u.size - 1.0)
        units.append((members, local.reshape(-1), u.size))
    keys = jax.random.split(key, n_replicates)
    for b in range(n_replicates):
        sub = jax.random.split(keys[b], len(units))
        for k, (members, local, n_h) in enumerate(units):
            draw = np.asarray(jax.random.randint(sub[k], (n_h - 1,), 0, n_h))
            r = np.bincount(draw, minlength=n_h)
            counts[b, members] = r[local]
    return counts, factor


@full_precision
@_verbose.reports
def bootstrap(
    res: FitResult,
    data: Any,
    *,
    n_replicates: int = 200,
    key: jax.Array,
    kind: BootstrapKind = "parametric",
    group: Any = None,
    item_names: list[str] | None = None,
    statistic: Callable[[FitResult, pd.DataFrame], Any] | None = None,
    level: float = 0.95,
    batch_size: int | None = None,
    weights: Any = None,
    cluster: Any = None,
    progress: bool = True,
    verbose: bool | int = False,
) -> BootstrapResult:
    r"""Bootstrap a fitted model: replicate estimates, standard errors and statistic distributions.

    Each replicate data set has the size and the design of the fitting data (DESIGN.md §36):

    - ``"parametric"``: responses simulated from the fitted model (:func:`simulate_responses`;
      latent traits from each group's fitted distribution), with each group's number of
      respondents and each respondent's missing responses as in ``data``;
    - ``"nonparametric"``: respondents resampled with replacement within each group (Efron &
      Tibshirani, 1993, ch. 6). With sampling weights or clusters it is the design-based
      rescaling bootstrap (Rao & Wu, 1988; Rao, Wu & Yue, 1992): in every stratum (the groups,
      or one stratum when clusters span groups) :math:`n_h-1` of the :math:`n_h` primary
      sampling units (clusters, else respondents) are drawn with replacement, and the model is
      refitted with the replicate weights :math:`w_i^{(b)}=w_i\,\frac{n_h}{n_h-1}\,r_{hc}^{(b)}`,
      :math:`r_{hc}^{(b)}` the number of times unit :math:`c` was drawn (DESIGN.md §36.8). The
      replicate standard deviation then estimates the design-based variance of the weighted
      estimator, like ``fit(..., se="sandwich")``.

    The model is re-estimated on every replicate with the fit's parameter table (fixed values,
    equalities, priors and bounds), starting from the estimates, with the fit's EM settings.
    The replicates are estimated together by the batched estimator (DESIGN.md §30) when their
    problems can be stacked (always for ``"nonparametric"``, whose replicates differ only in
    the pattern counts), and one by one otherwise. A replicate in which a category is never
    observed or an item is all missing cannot be fitted and counts as not converged.
    The replicates of an MH-RM or SOMALA fit are refitted one at a time by the same method with
    its settings, each with its own key, so the bootstrap standard errors include its Monte Carlo
    error (DESIGN.md §42.9, §46.15).

    The bootstrap standard error is the standard deviation of the converged replicates, the
    interval the percentile interval (Efron & Tibshirani, 1993, ch. 13). With ``statistic``,
    each replicate is turned into a :class:`FitResult` (without standard errors) and
    ``statistic(fit, data)`` is recorded, with the replicate's own responses as ``data`` (a
    DataFrame with the item names as columns, NaN for missing; pass ``group`` yourself for a
    multiple-group fit through a closure); :meth:`BootstrapResult.p_value` then gives the bootstrap
    :math:`p`-value of the observed statistic, a parametric bootstrap goodness-of-fit test for
    ``"parametric"`` (Tollenaar & Mooijaart, 2003).

    Parameters
    ----------
    res : FitResult
        The fit.
    data : DataFrame or array-like
        The data ``res`` was fitted to (same rows).
    n_replicates : int, default 200
        Number of bootstrap replicates :math:`B`.
    key : jax.Array
        JAX PRNG key; the same key gives the same replicates.
    kind : {"parametric", "nonparametric"}, default "parametric"
        How replicates are drawn.
    group : array-like, optional
        Group labels, as in :func:`fit`.
    item_names : list of str, optional
        Column names when ``data`` is an array.
    statistic : callable, optional
        ``statistic(fit, data) -> float or array`` evaluated on the original fit and data and on
        every replicate (a :class:`FitResult` without standard errors and the replicate's
        responses), for example ``lambda fit, data: fit.m2(data)["m2"].iloc[0]``.
    level : float, default 0.95
        Level of the percentile intervals in ``BootstrapResult.parameters``.
    batch_size : int, optional
        Models estimated together per chunk on GPU / TPU (default: from the memory budget).
    weights : array-like, optional
        The sampling weights of the fit (required for a fit with ``weights=``, and an error
        otherwise); ``kind="nonparametric"`` only. Rows of weight 0 are ignored, as in
        :func:`fit`.
    cluster : array-like, optional
        Cluster (primary sampling unit) of each row, as in :func:`fit`; clusters are resampled
        instead of respondents. ``kind="nonparametric"`` only.
    progress : bool, default True
        If ``True``, show on ``sys.stderr`` the stage (drawing the replicate data sets,
        estimating them, evaluating ``statistic``) with its replicate count, then a summary line
        (one line rewritten in place). The result is unchanged.
    verbose : bool or int, default False
        Report through the ``"flexpyirt"`` :mod:`logging` logger (DESIGN.md §50). ``1`` (or
        ``True``): the kind and number of replicates, whether they are estimated together, and
        how many converged, with timings. ``2``: also one line per replicate (convergence,
        iterations, log-likelihood). The replicates' own fits report nothing. Without a handler
        configured, the lines go to ``sys.stderr``. The result is unchanged.

    Returns
    -------
    BootstrapResult

    Raises
    ------
    SpecificationError
        Invalid arguments, data or weights that are not the fitting data's, a parametric bootstrap
        of a weighted or clustered design, fewer than two sampling units in a stratum, or a
        bifactor / two-tier model (whose replicates cannot be stacked).
    """
    check_precision()
    check_progress(progress)
    if kind not in get_args(BootstrapKind):
        raise SpecificationError(
            f"Unknown kind={kind!r}; use one of {list(get_args(BootstrapKind))}."
        )
    if isinstance(n_replicates, bool) or not isinstance(n_replicates, int) or n_replicates < 2:
        raise SpecificationError(f"n_replicates must be an integer >= 2, got {n_replicates!r}.")
    if not _is_prng_key(key):
        raise SpecificationError("bootstrap() needs a JAX PRNG key (e.g. key=jax.random.key(0)).")
    if statistic is not None and not callable(statistic):
        raise SpecificationError("statistic must be a callable statistic(fit, data).")
    _percentile_interval(np.zeros((1, 1)), level)  # validates level
    if res._sum_weights is not None and weights is None:
        raise SpecificationError(
            "The fit used sampling weights; pass the same weights= to bootstrap()."
        )
    if res._sum_weights is None and weights is not None:
        raise SpecificationError(
            "weights= is only for a fit with sampling weights; this fit has none."
        )
    design = weights is not None or cluster is not None
    if design and kind != "nonparametric":
        raise SpecificationError(
            "With sampling weights or clusters only kind='nonparametric' (the design-based "
            "bootstrap) is available; a parametric bootstrap ignores the sampling design."
        )
    if kind == "nonparametric" and cluster is None and res._n_clusters is not None:
        warn_user(
            "The fit used cluster=; without cluster= the bootstrap resamples respondents and "
            "ignores the clustering. Pass the same cluster= to resample clusters.",
            FlexpyirtWarning,
        )
    if res._model.is_reduced:
        raise SpecificationError("bootstrap() does not support bifactor and two-tier models yet.")

    begin = time.perf_counter()
    _verbose.info(
        f"bootstrap: {kind}, {n_replicates} replicates of a {type(res._method).__name__} fit"
        + (", resampling the sampling design" if design else "")
    )
    with progress_line("Bootstrap", enabled=progress) as line:
        result = _bootstrap_impl(
            res,
            data,
            n_replicates=n_replicates,
            key=key,
            kind=kind,
            group=group,
            item_names=item_names,
            statistic=statistic,
            level=level,
            batch_size=batch_size,
            weights=weights,
            cluster=cluster,
            design=design,
            line=line,
        )
        line.close(f"{n_replicates} replicates, {result.n_converged} converged")
    _verbose.info(
        f"bootstrap: {result.n_converged}/{n_replicates} replicates converged, "
        f"{time.perf_counter() - begin:.2f} s"
    )
    return result


def _note(line: ProgressLine | None, text: str, *, force: bool = False) -> None:
    """Show ``text`` on the status line, if there is one (DESIGN.md §33)."""
    if line is not None:
        line.update(text, force=force)


def _bootstrap_impl(
    res: FitResult,
    data: Any,
    *,
    n_replicates: int,
    key: jax.Array,
    kind: BootstrapKind,
    group: Any,
    item_names: list[str] | None,
    statistic: Callable[[FitResult, pd.DataFrame], Any] | None,
    level: float,
    batch_size: int | None,
    weights: Any,
    cluster: Any,
    design: bool,
    line: ProgressLine,
) -> BootstrapResult:
    """Draw, estimate and summarize the replicates of :func:`bootstrap` (arguments checked)."""
    from flexpyirt.simulate import simulate_responses

    spec = res._model
    if isinstance(res._method, (MHRM, SOMALA)):
        # fit() refuses such a model; a result saved before it did ignored the copulas (#420).
        spec.require_no_copulas(f"bootstrap() of a {type(res._method).__name__} fit")
        if design:
            raise SpecificationError(
                f"bootstrap() of a {type(res._method).__name__} fit does not support clusters: "
                "the design-based replicates are weighted, and the method takes no weights. "
                "Refit with method=BAEM() first."
            )
        return _stochastic_bootstrap(
            res,
            data,
            n_replicates=n_replicates,
            key=key,
            kind=kind,
            group=group,
            item_names=item_names,
            statistic=statistic,
            level=level,
            line=line,
        )
    if design:
        return _design_bootstrap(
            res,
            data,
            n_replicates=n_replicates,
            key=key,
            group=group,
            item_names=item_names,
            statistic=statistic,
            level=level,
            batch_size=batch_size,
            weights=weights,
            cluster=cluster,
            line=line,
        )
    y, codes = _observed_data(res, data, group, item_names)
    group_names = [g for g, _ in spec.resolved_groups()]
    table = res.parameters.copy()
    table["value"] = table["estimate"]
    table = table[list(TABLE_COLUMNS)]
    eta0 = np.asarray(res._eta, dtype=np.float64)
    quad = res._quadrature
    keys = jax.random.split(key, n_replicates)

    preps: list[Prepared | None] = []
    problems: list[_core.CompiledProblem] = []
    replicate_data: list[np.ndarray | None] = []
    y_data = np.where(y < 0, np.nan, y.astype(np.float64))
    labels_obs = np.asarray(group_names, dtype=object)[codes] if spec.is_multigroup else None
    if kind == "nonparametric":
        base = prepare(
            spec, y_data, group=labels_obs, item_names=list(spec.item_names), table=table
        )
        compiled = compile_problem(spec, base.y, base.group, base.table, quad)
        n_pat = int(compiled.problem.counts.shape[0])
        for b in range(n_replicates):
            _note(line, f"drawing replicate {b + 1}/{n_replicates}")
            rows = np.empty(y.shape[0], dtype=np.int64)
            sub = jax.random.split(keys[b], len(group_names))
            for g in range(len(group_names)):
                members = np.flatnonzero(codes == g)
                draw = np.asarray(jax.random.randint(sub[g], (members.size,), 0, members.size))
                rows[members] = members[draw]
            counts = np.bincount(compiled.inverse[rows], minlength=n_pat).astype(np.float64)
            problems.append(replace(compiled.problem, counts=jnp.asarray(counts)))
            preps.append(base)
            replicate_data.append(y_data[rows] if statistic is not None else None)
    else:
        missing = y < 0
        sizes = {g: int(np.sum(codes == k)) for k, g in enumerate(group_names)}
        for b in range(n_replicates):
            _note(line, f"simulating replicate {b + 1}/{n_replicates}")
            sim = simulate_responses(
                res, n_obs=sizes if spec.is_multigroup else y.shape[0], key=keys[b]
            )
            draws = sim.responses.to_numpy(dtype=np.float64)
            y_b = np.empty(y.shape, dtype=np.float64)
            for k, g_name in enumerate(group_names):
                members = np.flatnonzero(codes == k)
                source = draws[np.asarray(sim.group) == g_name] if sim.group is not None else draws
                y_b[members] = source[: members.size]
            y_b[missing] = np.nan
            try:
                prep_b = prepare(
                    spec, y_b, group=labels_obs, item_names=list(spec.item_names), table=table
                )
                compiled_b = compile_problem(spec, prep_b.y, prep_b.group, prep_b.table, quad)
            except SpecificationError:
                preps.append(None)
                replicate_data.append(None)
                continue
            problems.append(compiled_b.problem)
            preps.append(prep_b)
            replicate_data.append(y_b if statistic is not None else None)

    return _collect(
        res,
        kind,
        problems,
        preps,
        replicate_data,
        y_data,
        eta0,
        statistic=statistic,
        level=level,
        batch_size=batch_size,
        line=line,
    )


def _collect(
    res: FitResult,
    kind: BootstrapKind,
    problems: list[_core.CompiledProblem],
    preps: list[Prepared | None],
    replicate_data: list[np.ndarray | None],
    y_data: np.ndarray,
    eta0: np.ndarray,
    *,
    statistic: Callable[[FitResult, pd.DataFrame], Any] | None,
    level: float,
    batch_size: int | None,
    line: ProgressLine | None = None,
) -> BootstrapResult:
    """Estimate the replicates and summarize them (DESIGN.md §36.4–36.6).

    ``preps[b]`` is ``None`` for a replicate that could not be compiled; ``problems`` holds the
    others in order.
    """
    from flexpyirt.fit import _finish

    spec = res._model
    quad = res._quadrature
    n_replicates = len(preps)
    runs = iter(_run_all(problems, eta0, res, batch_size, line))
    problem_iter = iter(problems)
    n_free = eta0.shape[0]
    estimates = np.full((n_replicates, n_free), np.nan)
    converged = np.zeros(n_replicates, dtype=bool)
    columns = list(spec.item_names)
    observed = (
        None
        if statistic is None
        else np.asarray(statistic(res, pd.DataFrame(y_data, columns=columns)), dtype=np.float64)
    )
    stats = None if observed is None else np.full((n_replicates, *observed.shape), np.nan)
    for b, prep_r in enumerate(preps):
        if prep_r is None:
            continue
        run = next(runs)
        prob = next(problem_iter)
        if statistic is not None:
            _note(line, f"statistic, replicate {b + 1}/{n_replicates}")
        if run is None:
            continue
        eta_b = np.asarray(run.eta, dtype=np.float64)
        ok = bool(run.converged) and bool(np.all(np.isfinite(eta_b)))
        converged[b] = ok
        if _verbose.enabled(_verbose.DEBUG):
            _log_replicate(b, n_replicates, ok, int(run.n_iter), float(run.loglik))
        if not ok:
            continue
        estimates[b] = eta_b
        if statistic is not None and stats is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit_b = _finish(
                    spec,
                    prep_r,
                    prob,
                    run,
                    method=res._baem,
                    quadrature=quad,
                    se=None,
                )
            data_b = pd.DataFrame(replicate_data[b], columns=columns)
            stats[b] = np.asarray(statistic(fit_b, data_b), dtype=np.float64)
    if converged.sum() < n_replicates:
        warn_user(
            f"{n_replicates - int(converged.sum())} of {n_replicates} bootstrap replicates did "
            "not converge or could not be fitted; they are left out.",
            FlexpyirtWarning,
        )
    return _summarize(res, kind, estimates, converged, eta0, level, stats, observed)


def _summarize(
    res: FitResult,
    kind: BootstrapKind,
    estimates: np.ndarray,
    converged: np.ndarray,
    eta0: np.ndarray,
    level: float,
    stats: np.ndarray | None,
    observed: np.ndarray | None,
) -> BootstrapResult:
    """Build the :class:`BootstrapResult` from the replicate estimates (DESIGN.md §36.6)."""
    n_free = eta0.shape[0]
    spec = res._model
    labels = _labels(res.parameters, n_free, spec.is_multigroup)
    replicates = pd.DataFrame(estimates, columns=labels)
    used = estimates[converged]
    se = np.full(n_free, np.nan)
    free = res.parameters[res.parameters["free"]].drop_duplicates("free_id")
    se[free["free_id"].to_numpy(dtype=int)] = free["se"].to_numpy(dtype=float)
    boot_mean = used.mean(axis=0) if used.shape[0] else np.full(n_free, np.nan)
    boot_se = used.std(axis=0, ddof=1) if used.shape[0] > 1 else np.full(n_free, np.nan)
    lower, upper = _percentile_interval(used, level)
    parameters = pd.DataFrame(
        {
            "parameter": labels,
            "estimate": eta0,
            "se": se,
            "boot_mean": boot_mean,
            "boot_se": boot_se,
            "bias": boot_mean - eta0,
            "lower": lower,
            "upper": upper,
        }
    )
    return BootstrapResult(
        kind=kind,
        replicates=replicates,
        converged=converged,
        parameters=parameters,
        level=float(level),
        statistics=stats,
        observed=observed,
    )


def _design_bootstrap(
    res: FitResult,
    data: Any,
    *,
    n_replicates: int,
    key: jax.Array,
    group: Any,
    item_names: list[str] | None,
    statistic: Callable[[FitResult, pd.DataFrame], Any] | None,
    level: float,
    batch_size: int | None,
    weights: Any,
    cluster: Any,
    line: ProgressLine | None = None,
) -> BootstrapResult:
    r"""Design-based rescaling bootstrap with sampling weights and/or clusters (DESIGN.md §36.8).

    The data are compiled once with the fit's weights; replicate :math:`b` changes only the
    pattern counts, :math:`c_p^{(b)}=\sum_{i:\,y_i=p}w_i\frac{n_h}{n_h-1}r_{hc(i)}^{(b)}`
    (Rao, Wu & Yue, 1992).
    """
    spec = res._model
    y_raw = coerce_responses(data, spec, item_names=item_names)
    codes_raw, group_names = coerce_groups(group, spec, y_raw.shape[0])
    labels = np.asarray(group_names, dtype=object)[codes_raw] if spec.is_multigroup else None
    table = res.parameters.copy()
    table["value"] = table["estimate"]
    table = table[list(TABLE_COLUMNS)]
    y_in = np.where(y_raw < 0, np.nan, y_raw.astype(np.float64))
    base = prepare(
        spec,
        y_in,
        group=labels,
        item_names=list(spec.item_names),
        table=table,
        weights=weights,
        cluster=cluster,
    )
    n_rows = base.y.shape[0]
    if n_rows != res.n_obs:
        raise SpecificationError(
            f"data has {n_rows} rows (with a positive weight) but the fit used {res.n_obs}; pass "
            "the fitting data and weights."
        )
    if res._sum_weights is not None:
        assert base.weights is not None
        total = float(base.weights.sum())
        if not np.isclose(total, res._sum_weights, rtol=1e-10, atol=0.0):
            raise SpecificationError(
                f"The weights sum to {total:.10g} but the fit's sum to {res._sum_weights:.10g}; "
                "pass the fit's weights."
            )
    if (
        res._n_clusters is not None
        and base.n_clusters is not None
        and base.n_clusters != res._n_clusters
    ):
        raise SpecificationError(
            f"cluster= has {base.n_clusters} clusters but the fit had {res._n_clusters}; "
            "pass the fit's clusters."
        )
    w = np.ones(n_rows) if base.weights is None else np.asarray(base.weights, dtype=np.float64)
    psu = np.arange(n_rows) if base.cluster is None else np.asarray(base.cluster, dtype=np.int64)
    strata = _design_strata(np.asarray(base.group, dtype=np.int64), psu)
    draws, factor = _design_draws(key, strata, psu, n_replicates)
    compiled = compile_problem(
        spec, base.y, base.group, base.table, res._quadrature, weights=base.weights
    )
    n_pat = int(compiled.problem.counts.shape[0])
    y_data = np.where(base.y < 0, np.nan, base.y.astype(np.float64))
    eta0 = np.asarray(res._eta, dtype=np.float64)
    problems: list[_core.CompiledProblem] = []
    preps: list[Prepared | None] = []
    replicate_data: list[np.ndarray | None] = []
    for b in range(n_replicates):
        _note(line, f"preparing replicate {b + 1}/{n_replicates}")
        w_b = w * factor * draws[b]
        counts = np.bincount(compiled.inverse, weights=w_b, minlength=n_pat)
        problems.append(replace(compiled.problem, counts=jnp.asarray(counts, dtype=float)))
        preps.append(replace(base, weights=w_b))
        replicate_data.append(
            np.repeat(y_data, draws[b], axis=0) if statistic is not None else None
        )
    return _collect(
        res,
        "nonparametric",
        problems,
        preps,
        replicate_data,
        y_data,
        eta0,
        statistic=statistic,
        level=level,
        batch_size=batch_size,
        line=line,
    )


def _stochastic_bootstrap(
    res: FitResult,
    data: Any,
    *,
    n_replicates: int,
    key: jax.Array,
    kind: BootstrapKind,
    group: Any,
    item_names: list[str] | None,
    statistic: Callable[[FitResult, pd.DataFrame], Any] | None,
    level: float,
    line: ProgressLine | None = None,
) -> BootstrapResult:
    r"""Bootstrap an MH-RM or SOMALA fit by refits with its method (DESIGN.md §42.9, §46.15).

    Replicate :math:`b` is drawn as for a BA-EM fit (rows resampled within the groups, or
    responses simulated with the data's missing cells) with ``split(key)[b]``'s first half, and
    refitted by :func:`flexpyirt._mhrm.fit_mhrm` or :func:`flexpyirt._somala.fit_somala` with the
    fit's settings, the estimates as starting values, no standard errors and the second half as
    its key. The replicate estimates therefore include the method's own Monte Carlo error, as the
    original estimate does. The log-likelihood of a replicate is evaluated only when a
    ``statistic`` may use it.
    """
    from flexpyirt import _mhrm, _somala
    from flexpyirt.simulate import simulate_responses

    spec = res._model
    method = res._method
    assert isinstance(method, (MHRM, SOMALA))
    if statistic is None:
        method = replace(method, loglik=None)
    y, codes = _observed_data(res, data, group, item_names)
    group_names = [g for g, _ in spec.resolved_groups()]
    labels = np.asarray(group_names, dtype=object)[codes] if spec.is_multigroup else None
    members = [np.flatnonzero(codes == g) for g in range(len(group_names))]
    table = res.parameters.copy()
    table["value"] = table["estimate"]
    table = table[list(TABLE_COLUMNS)]
    eta0 = np.asarray(res._eta, dtype=np.float64)
    y_data = np.where(y < 0, np.nan, y.astype(np.float64))
    columns = list(spec.item_names)
    n_free = eta0.shape[0]
    estimates = np.full((n_replicates, n_free), np.nan)
    converged = np.zeros(n_replicates, dtype=bool)
    observed = (
        None
        if statistic is None
        else np.asarray(statistic(res, pd.DataFrame(y_data, columns=columns)), dtype=np.float64)
    )
    stats = None if observed is None else np.full((n_replicates, *observed.shape), np.nan)
    keys = jax.random.split(key, n_replicates)
    for b in range(n_replicates):
        _note(line, f"replicate {b + 1}/{n_replicates}")
        k_draw, k_fit = jax.random.split(keys[b])
        if kind == "nonparametric":
            rows = np.empty(y.shape[0], dtype=np.int64)
            subkeys = jax.random.split(k_draw, len(members)) if spec.is_multigroup else [k_draw]
            for k_group, own in zip(subkeys, members, strict=True):
                rows[own] = own[np.asarray(jax.random.randint(k_group, (own.size,), 0, own.size))]
            y_b = y_data[rows]
        else:
            sizes = {g: own.size for g, own in zip(group_names, members, strict=True)}
            sim = simulate_responses(
                res, n_obs=sizes if spec.is_multigroup else y.shape[0], key=k_draw
            )
            draws = sim.responses.to_numpy(dtype=np.float64)
            y_b = np.empty(y.shape, dtype=np.float64)
            for g, own in zip(group_names, members, strict=True):
                y_b[own] = draws if sim.group is None else draws[np.asarray(sim.group) == g]
            y_b[y < 0] = np.nan
        try:
            prep_b = prepare(spec, y_b, group=labels, item_names=columns, table=table)
            with warnings.catch_warnings(), _verbose.quiet():
                warnings.simplefilter("ignore")
                if isinstance(method, SOMALA):
                    fit_b = _somala.fit_somala(
                        spec,
                        prep_b,
                        method=method,
                        quadrature=res._quadrature,
                        se=None,
                        eta0=eta0,
                        key=k_fit,
                        data_start=False,
                    )
                else:
                    fit_b = _mhrm.fit_mhrm(
                        spec,
                        prep_b,
                        method=method,
                        quadrature=res._quadrature,
                        se=None,
                        eta0=eta0,
                        key=k_fit,
                    )
        except SpecificationError:
            continue
        eta_b = np.asarray(fit_b._eta, dtype=np.float64)
        ok = bool(fit_b.converged) and bool(np.all(np.isfinite(eta_b)))
        converged[b] = ok
        _log_replicate(b, n_replicates, ok, fit_b.n_iter, fit_b.loglik)
        if not ok:
            continue
        estimates[b] = eta_b
        if statistic is not None and stats is not None:
            stats[b] = np.asarray(
                statistic(fit_b, pd.DataFrame(y_b, columns=columns)), dtype=np.float64
            )
    if converged.sum() < n_replicates:
        warn_user(
            f"{n_replicates - int(converged.sum())} of {n_replicates} bootstrap replicates did "
            "not converge or could not be fitted; they are left out.",
            FlexpyirtWarning,
        )
    return _summarize(res, kind, estimates, converged, eta0, level, stats, observed)
