r"""IRT true-score and observed-score equating and raw-to-scale tables (DESIGN.md §23).

Result / Python shell layer. :func:`irt_equate` converts the summed scores of a new form to the
summed-score scale of an old form once both are on one :math:`\theta` scale (Lord, 1980; Lord &
Wingersky, 1984; Kolen & Brennan, 2014, §6.5–6.6); :func:`score_distribution` returns the
model-implied summed-score distribution of a form; :func:`scale_table` maps each summed score to
a linear transformation of :math:`\theta`.
"""

from __future__ import annotations

import html
import math
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal, get_args

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from flexpyirt import _equating
from flexpyirt._compile import LATENT_ITEM
from flexpyirt._equating import Form, FormFamily, FormTestlet
from flexpyirt._names import names_of
from flexpyirt._precision import check_precision, full_precision
from flexpyirt.errors import ConvergenceWarning, SpecificationError
from flexpyirt.items import ItemKernel
from flexpyirt.linking import LinkResult, Sensitivity, _extract_item_table, _fitted_grid, delta_vcov
from flexpyirt.result import _HTML_STYLE, FitResult, _frame_to_html_table

__all__ = [
    "EquatingMethod",
    "EquatingPopulation",
    "IRTEquatingResult",
    "ScaleMethod",
    "irt_equate",
    "scale_table",
    "score_distribution",
]

EquatingMethod = Literal["true_score", "observed_score"]
"""Methods of :func:`irt_equate`."""
EquatingPopulation = Literal["new", "old", "synthetic"]
"""Populations of observed-score equating in :func:`irt_equate`."""
ScaleMethod = Literal["true_score", "EAPsum"]
"""Methods of :func:`scale_table`."""

_ASYMPTOTE_THETA = 1e8
r"""Own-scale :math:`|\theta|` at which the TCC's asymptotes are evaluated (DESIGN.md §23.2)."""
_MONOTONE_GRID = np.linspace(-20.0, 20.0, 801)
"""Own-scale grid on which true-score methods check that the TCC does not decrease."""
_MONOTONE_TOL = 1e-10
_START_BRACKET = 10.0
_MAX_BRACKET = 1e6
_SCORE_TOL = 1e-13
_MAX_ITER = 300

_form_probs = jax.jit(_equating.form_probs)
_tcc = jax.jit(_equating.test_characteristic)
_information = jax.jit(_equating.form_information)
_solve = jax.jit(_equating.solve_true_score, static_argnames=("score_tol", "max_iter"))
_distribution = jax.jit(_equating.score_distribution)
_eap = jax.jit(_equating.summed_score_eap)


# --------------------------------------------------------------------------------------------
# Forms
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _FormSpec:
    """A form built from one group of one fit, with its population on the common scale."""

    form: Form
    items: tuple[str, ...]
    max_score: int
    nodes: np.ndarray
    weights: np.ndarray


def _require_fit(
    res: Any, role: str, *, allow_regression: bool = False, multidimensional: bool = False
) -> FitResult:
    if not isinstance(res, FitResult):
        raise SpecificationError(f"{role} must be a FitResult, got {type(res).__name__}.")
    if multidimensional:
        if res._model.is_reduced:
            raise SpecificationError(
                f"{role} is a bifactor or two-tier model; summed-score distributions of these "
                "models are not supported (DESIGN.md §35.17)."
            )
    elif res._model.n_factors != 1:
        raise SpecificationError(
            f"{role} has {res._model.n_factors} factors; IRT equating supports unidimensional "
            "models only."
        )
    if res._model.has_latent_regression and not allow_regression:
        raise SpecificationError(
            f"{role} is a latent-regression model; observed-score equating and summed-score "
            "distributions need one population latent distribution, which a latent regression "
            "does not have (one prior per person). True-score equating uses the item parameters "
            "only and is available (DESIGN.md §34.14)."
        )
    return res


def _resolve_group(res: FitResult, group: str | None, argument: str) -> str:
    """Return the name of the group selected by ``group`` (the only group of a single-group fit)."""
    names = [g for g, _ in res._model.resolved_groups()]
    if res._model.is_multigroup:
        if group is None:
            raise SpecificationError(
                f"A multiple-group FitResult needs {argument}=; choose one of {names}."
            )
        if not isinstance(group, str) or group not in names:
            raise SpecificationError(f"Unknown {argument}={group!r}; available groups: {names}.")
        return group
    if group is not None:
        raise SpecificationError(f"{argument}= is only valid for a multiple-group FitResult.")
    return names[0]


def _resolve_items(res: FitResult, items: Iterable[str] | None, argument: str) -> list[str]:
    names = list(res._model.item_names)
    if items is None:
        return names
    if isinstance(items, str):
        raise SpecificationError(f"{argument} must be a list of item names, not a str.")
    chosen = names_of(items, what=argument, noun="item")
    if not chosen:
        raise SpecificationError(f"{argument} must name at least one item.")
    duplicated = sorted({i for i in chosen if chosen.count(i) > 1})
    if duplicated:
        raise SpecificationError(f"Duplicate items in {argument}: {duplicated}.")
    unknown = [i for i in chosen if i not in names]
    if unknown:
        raise SpecificationError(f"Unknown items in {argument}: {unknown}.")
    return chosen


def _build_form(
    res: FitResult,
    items: list[str],
    group: str,
    *,
    slope: float | np.ndarray = 1.0,
    intercept: float | np.ndarray = 0.0,
) -> _FormSpec:
    r"""Build the form of ``items`` in ``group`` on the scale :math:`A\theta+B` of ``res``.

    For a model with :math:`D>1` factors ``slope`` and ``intercept`` are the ``(D, D)`` matrix
    :math:`\mathbf A` and ``(D,)`` vector :math:`\boldsymbol\beta` (the defaults 1 and 0 stand
    for the identity and zero), and the population's nodes are the ``(Q, D)`` grid.
    """
    estimates, _ = _extract_item_table(res, group)
    n_factors = res._model.n_factors
    if n_factors > 1 and np.ndim(slope) == 0:
        slope = float(slope) * np.eye(n_factors)
        intercept = np.full(n_factors, float(intercept))
    lookup = dict(res._model.items)
    by_kernel: dict[ItemKernel, list[int]] = {}
    kernels: list[ItemKernel] = []
    for position, name in enumerate(items):
        kernel = res._model.item_kernel(lookup[name])
        if not np.all(np.isfinite(estimates[name])):
            raise SpecificationError(f"Item {name!r} has no estimates in group {group!r}.")
        kernels.append(kernel)
        by_kernel.setdefault(kernel, []).append(position)
    families = tuple(
        FormFamily(
            kernel=kernel,
            params=jnp.asarray(np.stack([estimates[items[c]] for c in cols]), dtype=float),
            columns=tuple(cols),
        )
        for kernel, cols in by_kernel.items()
    )
    form = Form(
        families=families,
        n_items=len(items),
        max_categories=max(k.n_categories for k in kernels),
        slope=jnp.asarray(slope, dtype=float),
        intercept=jnp.asarray(intercept, dtype=float),
        testlets=_form_testlets(res, items, group),
    )
    group_index = [g for g, _ in res._model.resolved_groups()].index(group)
    nodes, weights = _fitted_grid(res, group, group_index)
    nodes = np.asarray(nodes, dtype=np.float64)
    moved = nodes @ np.asarray(slope).T if n_factors > 1 else slope * nodes
    return _FormSpec(
        form=form,
        items=tuple(items),
        max_score=sum(k.n_categories - 1 for k in kernels),
        nodes=moved + intercept,
        weights=np.asarray(weights, dtype=np.float64),
    )


def _form_testlets(res: FitResult, items: list[str], group: str) -> tuple[FormTestlet, ...]:
    """Testlets of ``res`` restricted to ``items`` (DESIGN.md §40.6).

    The items of a testlet that are in the form keep its copula and dependence parameter (a
    margin of these copulas is the same family with the same parameter); a testlet with fewer
    than two items in the form drops out.
    """
    copulas = res.copulas
    if copulas is None:
        return ()
    if "group" in copulas:
        copulas = copulas[copulas["group"] == group]
    deltas = dict(zip(copulas["testlet"], copulas["delta"].to_numpy(dtype=float), strict=True))
    out = []
    for name, members, family in res._model.copulas:
        columns = tuple(items.index(m) for m in members if m in items)
        if len(columns) >= 2:
            out.append(
                FormTestlet(
                    columns=columns,
                    copula=family,
                    delta=jnp.asarray(deltas[name], dtype=float),
                )
            )
    return tuple(out)


def _form_maker(res: FitResult, items: tuple[str, ...], group: str) -> Any:
    r"""Return ``make(eta, slope, intercept) -> Form``: the form as a function of ``res._eta``.

    Free item parameters are read from ``eta`` (by their ``free_id``), fixed ones keep their
    values, so derivatives of the equated scores with respect to the fit's free parameters can be
    taken by autodiff (DESIGN.md §35). The dependence parameters of the form's testlets are read
    the same way (DESIGN.md §40.6).
    """
    estimates, free_ids = _extract_item_table(res, group)
    testlet_parts = _testlet_parts(res, items, group)
    lookup = dict(res._model.items)
    by_kernel: dict[ItemKernel, list[int]] = {}
    for position, name in enumerate(items):
        by_kernel.setdefault(res._model.item_kernel(lookup[name]), []).append(position)
    parts = [
        (
            kernel,
            tuple(cols),
            np.stack([estimates[items[c]] for c in cols]),
            np.stack([free_ids[items[c]] for c in cols]),
        )
        for kernel, cols in by_kernel.items()
    ]
    max_categories = max(kernel.n_categories for kernel, *_ in parts)

    def make(eta: jax.Array, slope: jax.Array, intercept: jax.Array) -> Form:
        families = tuple(
            FormFamily(
                kernel=kernel,
                params=jnp.where(fids >= 0, eta[np.maximum(fids, 0)], fixed),
                columns=cols,
            )
            for kernel, cols, fixed, fids in parts
        )
        testlets = tuple(
            FormTestlet(
                columns=columns,
                copula=family,
                delta=eta[fid] if fid >= 0 else jnp.asarray(value, dtype=float),
            )
            for columns, family, value, fid in testlet_parts
        )
        return Form(
            families=families,
            n_items=len(items),
            max_categories=max_categories,
            slope=slope,
            intercept=intercept,
            testlets=testlets,
        )

    return make


def _testlet_parts(
    res: FitResult, items: tuple[str, ...], group: str
) -> list[tuple[tuple[int, ...], Any, float, int]]:
    """Per testlet with two or more items in the form: columns, copula, estimate and free id."""
    if not res._model.has_copulas:
        return []
    table = res.parameters
    rows = table[(table["group"] == group) & (table["item"] == LATENT_ITEM)]
    by_param = {
        str(param): (float(est), int(fid) if bool(free) else -1)
        for param, est, fid, free in zip(
            rows["param"], rows["estimate"], rows["free_id"], rows["free"], strict=True
        )
    }
    out = []
    for name, members, family in res._model.copulas:
        columns = tuple(items.index(m) for m in members if m in items)
        if len(columns) >= 2:
            value, fid = by_param[f"delta_{name}"]
            out.append((columns, family, value, fid))
    return out


def _equated_se(
    new: FitResult,
    old: FitResult,
    new_spec: _FormSpec,
    old_spec: _FormSpec,
    groups: tuple[str, str],
    link: LinkResult | None,
    equated_fn: Any,
) -> np.ndarray:
    r"""Delta-method standard errors of equated scores (Ogasawara, 2001, 2003; DESIGN.md §35).

    ``equated_fn(make_new, make_old, eta_new, eta_old, ab)`` returns the equated scores as a JAX
    function of the two fits' free parameters and the link constants
    :math:`\kappa=(\operatorname{vec}\mathbf A,\boldsymbol\beta)` (:math:`(A,B)` for one
    factor). Its derivatives are
    combined with the link's derivatives :math:`\partial\kappa/\partial\eta` and each fit's
    covariance matrix by :func:`~flexpyirt.linking.delta_vcov` (one gradient per fit, so a
    concurrent calibration or a fit that also enters the link keeps its correlations). The
    quadrature weights of the populations are held fixed, as in the link's standard errors.
    """
    # rotate() fixes the slopes in the table and drops them from vcov (DESIGN.md §41.7).
    used = [new, old, *(f for f, _, _ in link._sensitivity)] if link is not None else [new, old]
    if any(f._rotation is not None for f in used):
        raise SpecificationError(
            "se=True is not available for a rotated exploratory fit: its covariance matrix leaves "
            "out the slopes. Use the unrotated fit; rotation does not change the summed-score "
            "distributions."
        )
    make_new = _form_maker(new, new_spec.items, groups[0])
    make_old = _form_maker(old, old_spec.items, groups[1])
    eta_new = jnp.asarray(new._eta, dtype=float)
    eta_old = jnp.asarray(old._eta, dtype=float)
    ab = jnp.asarray(
        np.concatenate([np.ravel(new_spec.form.slope), np.ravel(new_spec.form.intercept)]),
        dtype=float,
    )

    def fn(e_new: jax.Array, e_old: jax.Array, c: jax.Array) -> jax.Array:
        out: jax.Array = equated_fn(make_new, make_old, e_new, e_old, c)
        return out

    jac_new, jac_old, jac_ab = (
        np.asarray(j, dtype=np.float64)
        for j in jax.jacrev(fn, argnums=(0, 1, 2))(eta_new, eta_old, ab)
    )
    n_rows = jac_new.shape[0]
    contributions: list[Sensitivity] = [
        (new, np.arange(eta_new.shape[0]), jac_new),
        (old, np.arange(eta_old.shape[0]), jac_old),
    ]
    if link is not None:
        if not link._sensitivity:
            raise SpecificationError(
                "se=True with a link needs the link's derivatives: pass the result of "
                "link(), link_chain() or link_multiple() computed from fits with standard errors."
            )
        contributions += [(f, fids, jac_ab @ jac) for f, fids, jac in link._sensitivity]
    vcov = delta_vcov(contributions, n_rows)
    if vcov is None:
        raise SpecificationError(
            "se=True needs the covariance matrices of the fits (fit with se='oakes', "
            "'hessian', 'sandwich' or 'crossprod', not se=None)."
        )
    return np.sqrt(np.clip(np.diag(vcov), 0.0, None))


def _bucket(n: int) -> int:
    """Return the padded length of ``n`` points: at least 1024 and a power of 2."""
    return max(1024, 1 << max(n - 1, 0).bit_length())


def _on_grid(fn: Any, form: Form, theta: np.ndarray) -> np.ndarray:
    """Evaluate a jitted curve ``fn(form, theta)`` with ``theta`` padded to a bucket length.

    Padding keeps the number of compilations per form small (one per bucket) when the curves are
    evaluated at arrays of many different lengths.
    """
    n = theta.shape[0]
    padded = np.zeros(_bucket(n), dtype=np.float64)
    padded[:n] = theta
    return np.asarray(fn(form, jnp.asarray(padded)), dtype=np.float64)[:n]


def _asymptotes(spec: _FormSpec) -> tuple[float, float]:
    r"""Return :math:`(\tau_{\mathrm{lo}},\tau_{\mathrm{hi}})` of the form's TCC."""
    form = spec.form
    own = np.array([-_ASYMPTOTE_THETA, _ASYMPTOTE_THETA])
    lo, hi = _on_grid(_tcc, form, float(form.slope) * own + float(form.intercept))
    return float(lo), float(hi)


def _check_monotone(spec: _FormSpec, role: str) -> None:
    """Raise if the TCC decreases on the own-scale grid (true-score methods need it monotone)."""
    form = spec.form
    theta = float(form.slope) * _MONOTONE_GRID + float(form.intercept)
    tau = _on_grid(_tcc, form, theta)
    drop = float(np.max(tau[:-1] - tau[1:]))
    if drop > _MONOTONE_TOL * (1.0 + spec.max_score):
        raise SpecificationError(
            f"The test characteristic curve of {role} decreases (by {drop:.3g}) somewhere in "
            "[-20, 20]; true-score methods need a non-decreasing curve (check for negative "
            "slopes or nominal items whose expected score is not monotone)."
        )


def _true_score_theta(spec: _FormSpec, scores: np.ndarray, role: str) -> np.ndarray:
    r"""Solve :math:`\tau(\theta)=x` on the common scale for scores strictly inside the TCC's range.

    Scores at or below the lower asymptote get :math:`-\infty`, scores at or above the upper one
    :math:`+\infty` (DESIGN.md §23.3).
    """
    lo_asym, hi_asym = _asymptotes(spec)
    theta = np.where(scores <= lo_asym, -np.inf, np.inf)
    inside = (scores > lo_asym) & (scores < hi_asym)
    if not np.any(inside):
        return theta
    targets = scores[inside].astype(np.float64)
    form = spec.form
    centre = float(form.intercept)
    half = _START_BRACKET * float(form.slope)
    while True:
        tau_lo, tau_hi = _on_grid(_tcc, form, np.array([centre - half, centre + half]))
        if (tau_lo < targets.min() and tau_hi > targets.max()) or half >= _MAX_BRACKET:
            break
        half *= 2.0
    if not (tau_lo < targets.min() and tau_hi > targets.max()):
        raise SpecificationError(
            f"Some scores of {role} have true-score solutions beyond |theta| = {_MAX_BRACKET:g} "
            "(scores within about 1e-12 of an asymptote of the test characteristic curve)."
        )
    n = targets.size
    solution, residual, _ = _solve(
        form,
        jnp.asarray(targets),
        jnp.full((n,), centre - half, dtype=float),
        jnp.full((n,), centre + half, dtype=float),
        score_tol=_SCORE_TOL * (1.0 + spec.max_score),
        max_iter=_MAX_ITER,
    )
    residual = np.asarray(residual, dtype=np.float64)
    worst = float(np.max(np.abs(residual)))
    if worst > 1e-8 * (1.0 + spec.max_score):
        warnings.warn(
            f"Solving tau(theta) = x for {role} did not converge (largest |tau - x| = "
            f"{worst:.3e}).",
            ConvergenceWarning,
            stacklevel=3,
        )
    theta[inside] = np.asarray(solution, dtype=np.float64)
    return theta


def _tcc_values(spec: _FormSpec, theta: np.ndarray) -> np.ndarray:
    finite = np.isfinite(theta)
    out = np.full(theta.shape, np.nan)
    if np.any(finite):
        out[finite] = _on_grid(_tcc, spec.form, theta[finite])
    return out


# --------------------------------------------------------------------------------------------
# Result
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class IRTEquatingResult:
    r"""Result of :func:`flexpyirt.irt_equate`.

    Attributes
    ----------
    table : DataFrame
        The conversion table: ``score`` (summed score on the new form, ``0..X``), ``equated``
        (its equivalent on the summed-score scale of the old form) and, for the true-score
        method, ``theta`` (the :math:`\theta` on the old form's scale with
        :math:`\tau_X(\theta)=x`; :math:`-\infty` / :math:`+\infty` for scores at or beyond the
        lower / upper asymptote of the new form's test characteristic curve, which are equated
        by the linear interpolation of Kolen & Brennan, 2014, §6.5).
    method : {"true_score", "observed_score"}
        Equating method.
    new_items, old_items : tuple of str
        Items of the new and the old form.
    new_range, old_range : tuple of float
        Lower and upper asymptotes :math:`(\tau_{\mathrm{lo}},\tau_{\mathrm{hi}})` of the test
        characteristic curves of the two forms (NaN for multidimensional models).
    population : {"new", "old", "synthetic"} or None
        Population of observed-score equating (``None`` for the true-score method).
    synthetic_weight : float or None
        Weight :math:`w_1` of the new form's population in the synthetic population (1 for
        ``"new"``, 0 for ``"old"``; ``None`` for the true-score method).
    new_distribution, old_distribution : DataFrame or None
        Model-implied summed-score distributions (``score``, ``probability``) of the two forms in
        the synthetic population (observed-score method only).
    """

    table: pd.DataFrame
    method: EquatingMethod
    new_items: tuple[str, ...]
    old_items: tuple[str, ...]
    new_range: tuple[float, float]
    old_range: tuple[float, float]
    population: EquatingPopulation | None = None
    synthetic_weight: float | None = None
    new_distribution: pd.DataFrame | None = None
    old_distribution: pd.DataFrame | None = None

    def _meta(self) -> list[tuple[str, str]]:
        rows = [
            ("Method", self.method),
            ("New form", f"{len(self.new_items)} items, scores 0..{len(self.table) - 1}"),
            ("Old form", f"{len(self.old_items)} items"),
        ]
        if self.population is not None:
            rows.append(("Population", f"{self.population} (w_new = {self.synthetic_weight:g})"))
        return rows

    def summary(self, *, digits: int = 4) -> str:
        """Return a readable plain-text summary with the conversion table.

        Parameters
        ----------
        digits : int, default 4
            Number of decimal places for floating-point values.

        Returns
        -------
        str
        """
        if isinstance(digits, bool) or not isinstance(digits, int) or digits < 0:
            raise SpecificationError(f"digits must be a non-negative integer, got {digits!r}.")
        lines = ["flexpyirt IRTEquatingResult"]
        lines += [f"  {k + ':':<12}{v}" for k, v in self._meta()]
        lines += ["", self.table.to_string(index=False, float_format=lambda v: f"{v:.{digits}f}")]
        return "\n".join(lines)

    def __str__(self) -> str:
        """Concise one-line summary."""
        return (
            f"IRTEquatingResult(method={self.method!r}, {len(self.table)} scores, "
            f"{len(self.new_items)} -> {len(self.old_items)} items)"
        )

    def _repr_html_(self) -> str:
        """HTML summary for Jupyter notebooks."""
        meta_rows = "".join(
            f"<tr><th>{html.escape(k)}</th><td>{html.escape(v)}</td></tr>" for k, v in self._meta()
        )
        return (
            f"{_HTML_STYLE}"
            '<div class="flexpyirt-result">'
            '<div class="flexpyirt-header">flexpyirt IRTEquatingResult</div>'
            f'<table class="flexpyirt-meta"><tbody>{meta_rows}</tbody></table>'
            f"{_frame_to_html_table(self.table, digits=4)}"
            "</div>"
        )


# --------------------------------------------------------------------------------------------
# Public functions
# --------------------------------------------------------------------------------------------


def _link_constants(
    link: LinkResult | None,
    group: str,
    items: list[str],
    role: str,
    group_argument: str,
    factor_names: tuple[str, ...] = (),
) -> tuple[Any, Any]:
    r"""Validate a link whose source is ``group`` of the form ``role`` and return ``(A, B)``.

    ``factor_names`` are the form's factors if the model has two or more, else empty; then
    :math:`\mathbf A` and :math:`\boldsymbol\beta` are returned as arrays.
    """
    if link is None:
        return 1.0, 0.0
    if not isinstance(link, LinkResult):
        raise SpecificationError(f"link must be a LinkResult, got {type(link).__name__}.")
    if not factor_names and link._factor_names:
        raise SpecificationError("link must be a unidimensional LinkResult.")
    if factor_names and link._factor_names != factor_names:
        raise SpecificationError(
            f"link has factors {list(link._factor_names) or 'of a unidimensional model'}, but "
            f"{role} has factors {list(factor_names)}; pass a link with {role} as its source."
        )
    if link._source_group != group:
        raise SpecificationError(
            f"link maps group {link._source_group!r}, but {role} is in {group_argument} "
            f"{group!r}; pass a link with {role} as its source."
        )
    missing = [i for i in items if i not in set(link.items["item"])]
    if missing:
        raise SpecificationError(
            f"link does not contain the {role} form's items {missing}; pass a link with {role} "
            "as its source."
        )
    if factor_names:
        return np.asarray(link.A, dtype=np.float64), np.asarray(link.B, dtype=np.float64)
    return float(link.A), float(link.B)


def _true_score_equate(new: _FormSpec, old: _FormSpec) -> tuple[pd.DataFrame, tuple[float, ...]]:
    """Conversion table of true-score equating with the Kolen–Brennan boundary rules."""
    new_lo, new_hi = _asymptotes(new)
    old_lo, old_hi = _asymptotes(old)
    scores = np.arange(new.max_score + 1, dtype=np.float64)
    theta = _true_score_theta(new, scores, "the new form")
    equated = _tcc_values(old, theta)
    below = scores <= new_lo
    if new_lo > 0.0:
        equated[below] = scores[below] * old_lo / new_lo
    else:
        equated[below] = 0.0
    above = scores >= new_hi
    span = new.max_score - new_hi
    if span > 0.0:
        equated[above] = old_hi + (scores[above] - new_hi) * (old.max_score - old_hi) / span
    else:
        equated[above] = float(old.max_score)
    table = pd.DataFrame({"score": scores.astype(np.int64), "theta": theta, "equated": equated})
    return table, (new_lo, new_hi, old_lo, old_hi)


def _true_score_function(new: _FormSpec, old: _FormSpec, table: pd.DataFrame) -> Any:
    r"""Return the true-score conversion of ``table`` as a JAX function (:func:`_equated_se`).

    With :math:`\hat\theta_x` held at its solution, one Newton correction
    :math:`\theta_x=\hat\theta_x-(\tau_X(\hat\theta_x)-x)/\tau_X'(\hat\theta_x)` has the
    derivative of the implicit solution of :math:`\tau_X(\theta_x)=x`, so
    :math:`e_Y(x)=\tau_Y(\theta_x)` differentiates as in Ogasawara (2001). The boundary scores
    use the Kolen–Brennan interpolation between the asymptotes, whose derivatives (with respect
    to the guessing and upper asymptotes) are kept.
    """
    scores = table["score"].to_numpy(dtype=np.float64)
    theta_hat = table["theta"].to_numpy(dtype=np.float64)
    inside = np.isfinite(theta_hat)
    theta0 = jnp.asarray(np.where(inside, theta_hat, 0.0))
    new_lo, new_hi = _asymptotes(new)
    below = scores <= new_lo
    above = scores >= new_hi
    x = jnp.asarray(scores)
    far = jnp.asarray([-_ASYMPTOTE_THETA, _ASYMPTOTE_THETA])

    def equated(make_new: Any, make_old: Any, e_new: Any, e_old: Any, ab: Any) -> Any:
        one, zero = jnp.ones((), dtype=ab.dtype), jnp.zeros((), dtype=ab.dtype)
        form_x = make_new(e_new, ab[0], ab[1])
        form_y = make_old(e_old, one, zero)

        def tau_x(t: Any) -> Any:
            return _equating.test_characteristic(form_x, t)

        value, slope = jax.jvp(tau_x, (theta0,), (jnp.ones_like(theta0),))
        slope = jnp.where(slope > 0.0, slope, 1.0)
        theta = theta0 - (value - x) / slope
        e_inside = _equating.test_characteristic(form_y, theta)
        lo_x, hi_x = _equating.test_characteristic(form_x, ab[0] * far + ab[1])
        lo_y, hi_y = _equating.test_characteristic(form_y, far)
        e_below = x * lo_y / lo_x if new_lo > 0.0 else jnp.zeros_like(x)
        if new.max_score - new_hi > 0.0:
            e_above = hi_y + (x - hi_x) * (old.max_score - hi_y) / (new.max_score - hi_x)
        else:
            e_above = jnp.full_like(x, float(old.max_score))
        return jnp.where(below, e_below, jnp.where(above, e_above, e_inside))

    return equated


def _observed_score_function(
    new: _FormSpec, old: _FormSpec, weight: float, f_new: np.ndarray, g_old: np.ndarray
) -> Any:
    r"""Return the observed-score conversion as a JAX function (:func:`_equated_se`).

    The synthetic distributions are differentiated through the Lord–Wingersky recursion; the new
    population's nodes move with the link (:math:`A\theta+B`), and its weights and the old
    population's nodes and weights are held fixed. The equipercentile step keeps the intervals
    found at the estimates (:func:`~flexpyirt._equating.equipercentile_at`; Ogasawara, 2003).
    """
    a0 = np.asarray(new.form.slope, dtype=np.float64)
    b0 = np.asarray(new.form.intercept, dtype=np.float64)
    matrix = a0.ndim == 2
    # The new population's nodes on its own scale.
    new_own = np.linalg.solve(a0, (new.nodes - b0).T).T if matrix else (new.nodes - b0) / a0
    indices = _equating.equipercentile_indices(f_new, g_old)

    def equated(make_new: Any, make_old: Any, e_new: Any, e_old: Any, ab: Any) -> Any:
        one, zero = jnp.ones((), dtype=ab.dtype), jnp.zeros((), dtype=ab.dtype)
        if matrix:
            d = a0.shape[0]
            a, b = ab[: d * d].reshape(d, d), ab[d * d :]
            form_x = make_new(e_new, a, b)
            form_y = make_old(e_old, jnp.eye(d, dtype=ab.dtype), jnp.zeros(d, dtype=ab.dtype))
            moved = jnp.asarray(new_own) @ a.T + b
        else:
            form_x = make_new(e_new, ab[0], ab[1])
            form_y = make_old(e_old, one, zero)
            moved = ab[0] * jnp.asarray(new_own) + ab[1]
        populations = (
            (weight, moved, jnp.asarray(new.weights)),
            (1.0 - weight, jnp.asarray(old.nodes), jnp.asarray(old.weights)),
        )

        def synthetic(form: Form, max_score: int) -> Any:
            total: Any = 0.0
            for w_pop, nodes, wts in populations:
                if w_pop == 0.0:
                    continue
                dist = _equating.score_distribution(form, nodes, wts)[: max_score + 1]
                total = total + w_pop * dist
            return total

        return _equating.equipercentile_at(
            synthetic(form_x, new.max_score), synthetic(form_y, old.max_score), *indices
        )

    return equated


def _observed_score_equate(
    new: _FormSpec, old: _FormSpec, weight: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the equated scores and the two distributions in the synthetic population."""

    def synthetic(spec: _FormSpec) -> np.ndarray:
        parts = []
        for w_pop, pop in ((weight, new), (1.0 - weight, old)):
            if w_pop == 0.0:
                continue
            dist = _distribution(spec.form, jnp.asarray(pop.nodes), jnp.asarray(pop.weights))
            parts.append(w_pop * np.asarray(dist, dtype=np.float64)[: spec.max_score + 1])
        return np.asarray(np.sum(parts, axis=0), dtype=np.float64)

    f_new = synthetic(new)
    g_old = synthetic(old)
    return _equating.equipercentile(f_new, g_old), f_new, g_old


@full_precision
def irt_equate(
    new: FitResult,
    old: FitResult,
    *,
    method: EquatingMethod = "true_score",
    new_items: Iterable[str] | None = None,
    old_items: Iterable[str] | None = None,
    link: LinkResult | None = None,
    new_group: str | None = None,
    old_group: str | None = None,
    population: EquatingPopulation = "new",
    synthetic_weight: float | None = None,
    se: bool = False,
) -> IRTEquatingResult:
    r"""Equate the summed scores of a new form to an old form by IRT true or observed scores.

    Both forms must be on one :math:`\theta` scale: separate fits after FIPC, a concurrent
    calibration (the same fit twice, with ``new_items`` / ``old_items``), or a ``link`` that
    maps the scale of ``new`` onto that of ``old``, :math:`\theta_Y=A\theta_X+B`. The common
    scale is the old form's; with a link the new form's items are evaluated at
    :math:`(\theta-B)/A` (DESIGN.md §23).

    **True-score equating** (Lord, 1980; Kolen & Brennan, 2014, §6.5). With the test
    characteristic curves :math:`\tau_X(\theta)=\sum_j\sum_kk\,P_{jk}(\theta)` of the two forms,

    .. math:: e_Y(x)=\tau_Y(\theta_x),\qquad \tau_X(\theta_x)=x,

    solved by safeguarded Newton for :math:`\tau_X^{\mathrm{lo}}<x<\tau_X^{\mathrm{hi}}` (the
    sums of the lower and upper asymptotes). Other scores are equated linearly between
    :math:`(0,0)` and :math:`(\tau_X^{\mathrm{lo}},\tau_Y^{\mathrm{lo}})`, and between
    :math:`(\tau_X^{\mathrm{hi}},\tau_Y^{\mathrm{hi}})` and :math:`(X,Y)` (the maximum scores).

    **Observed-score equating** (Lord & Wingersky, 1984; Kolen & Brennan, 2014, §6.6). The
    model-implied summed-score distributions of both forms in the synthetic population
    :math:`w_1\cdot\text{new}+(1-w_1)\cdot\text{old}`,

    .. math:: f(x)=\sum_{p\in\{1,2\}}w_p\sum_qL_X(x\mid\theta_{pq})\,w_{pq},

    with the Lord–Wingersky likelihood :math:`L_X` (:func:`summed_score_distribution`) and the
    fitted latent distribution :math:`\{(\theta_{pq},w_{pq})\}` of each population, are
    equated by the equipercentile method :math:`e_Y(x)=Q^{-1}(P(x))` with the percentile-rank
    functions of Kolen & Brennan (2014, ch. 2).

    Validated against equateIRT, SNSequate, mirt and the equate package (VALIDATION.md V51).

    **Multidimensional models** (observed-score equating only; DESIGN.md §35.17). With
    :math:`D>1` factors the sum over nodes above runs over the :math:`(Q,D)` quadrature grid of
    each population, and a multidimensional ``link``
    (:math:`\boldsymbol\theta_Y=\mathbf A\boldsymbol\theta_X+\boldsymbol\beta`) evaluates the
    new form's items at :math:`\mathbf A^{-1}(\boldsymbol\theta-\boldsymbol\beta)` and moves the
    new population's nodes to :math:`\mathbf A\boldsymbol\theta_q+\boldsymbol\beta`. True-score
    equating is not defined, since :math:`\tau_X(\boldsymbol\theta)=x` is a
    :math:`(D-1)`-dimensional set on which :math:`\tau_Y` is not constant. Both forms need the
    same number of factors; without a ``link`` also the same factor names. No reference
    implementation is known: checked against the unidimensional computation, brute-force
    enumeration and central differences (VALIDATION.md V103).

    **Standard errors** (``se=True``; Ogasawara, 2001, 2003). The equated scores are functions of
    the item parameters of both forms and, with a ``link``, of :math:`(A,B)`, which in turn
    depend on the common-item parameters of the fits they were computed from. The delta method
    combines these derivatives (by automatic differentiation) with each fit's ``vcov``: one
    gradient per :class:`FitResult`, so a concurrent calibration (``new`` is ``old``) or a fit
    that also enters the link keeps its correlations, and distinct fits are independent
    calibrations (DESIGN.md §35). The populations' quadrature weights are held fixed, as in
    equateIRT. Scores on the boundary rules get the derivatives of the interpolation (0 for a
    form without guessing below its lowest true score). Validated against
    ``equateIRT::score(se = TRUE)`` (VALIDATION.md V63).

    Parameters
    ----------
    new : FitResult
        Fit containing the new form :math:`X` (unidimensional for ``"true_score"``).
    old : FitResult
        Fit containing the old form :math:`Y` (may be ``new``), with as many factors as ``new``.
    method : {"true_score", "observed_score"}, default "true_score"
        Equating method.
    new_items, old_items : list of str, optional
        Items of each form; default all items of the fit.
    link : LinkResult, optional
        Result of ``link(new, old)`` (``source=new``, ``target=old``), with as many factors as
        the fits.
    new_group, old_group : str, optional
        Group of each form's parameters and population; required for a multiple-group fit.
    population : {"new", "old", "synthetic"}, default "new"
        Population of observed-score equating: the new form's population (:math:`w_1=1`),
        the old form's (:math:`w_1=0`) or the synthetic population with
        :math:`w_1=` ``synthetic_weight``.
    synthetic_weight : float, optional
        Weight :math:`w_1\in[0,1]` of the new form's population; required with
        ``population="synthetic"`` and not allowed otherwise.
    se : bool, default False
        Add the delta-method standard error of each equated score (column ``equated_se``). Needs
        the fits' ``vcov`` and, with a ``link``, a link computed by :func:`link` or
        :func:`link_chain` from fits with standard errors. Not available for a rotated
        exploratory fit (:meth:`FitResult.rotate`), whose ``vcov`` leaves out the slopes.

    Returns
    -------
    IRTEquatingResult
        The conversion table and, for observed-score equating, the two distributions.

    Raises
    ------
    SpecificationError
        For unknown or duplicated items, a missing or unknown group, fits with different numbers
        of factors, a bifactor or two-tier model, a ``link`` that is not a ``LinkResult`` of the
        same factors between these groups or that does not cover the new form's items, invalid
        ``population`` / ``synthetic_weight``, or (true-score method) a multidimensional fit or a
        test characteristic curve that decreases.
    """
    check_precision()
    if method not in get_args(EquatingMethod):
        raise SpecificationError(
            f"Unknown method={method!r}; use one of {list(get_args(EquatingMethod))}."
        )
    if method == "true_score":
        for role, res in (("new", new), ("old", old)):
            if isinstance(res, FitResult) and res._model.n_factors != 1:
                raise SpecificationError(
                    f"{role} has {res._model.n_factors} factors; true-score equating is defined "
                    "for unidimensional models only (tau(theta) = x has no single solution with "
                    'more factors). Use method="observed_score".'
                )
    # True-score equating uses the item parameters only (DESIGN.md §34.14).
    regression, multi = method == "true_score", method == "observed_score"
    new = _require_fit(new, "new", allow_regression=regression, multidimensional=multi)
    old = _require_fit(old, "old", allow_regression=regression, multidimensional=multi)
    if not isinstance(se, bool):
        raise SpecificationError(f"se must be a bool, got {se!r}.")
    n_factors = new._model.n_factors
    if old._model.n_factors != n_factors:
        raise SpecificationError(
            f"new has {n_factors} factor(s) and old has {old._model.n_factors}; both forms need "
            "the same number of factors."
        )
    factor_names = new._model.factor_names if n_factors > 1 else ()
    if factor_names and link is None and old._model.factor_names != factor_names:
        raise SpecificationError(
            f"new has factors {list(factor_names)} and old has factors "
            f"{list(old._model.factor_names)}; without a link= the factors must be the same, in "
            "the same order."
        )
    if population not in get_args(EquatingPopulation):
        raise SpecificationError(
            f"Unknown population={population!r}; use one of {list(get_args(EquatingPopulation))}."
        )
    new_group_name = _resolve_group(new, new_group, "new_group")
    old_group_name = _resolve_group(old, old_group, "old_group")
    new_names = _resolve_items(new, new_items, "new_items")
    old_names = _resolve_items(old, old_items, "old_items")
    slope, intercept = _link_constants(
        link, new_group_name, new_names, "new", "new_group", factor_names
    )
    if link is not None and link._target_group != old_group_name:
        raise SpecificationError(
            f"link maps group {link._source_group!r} onto {link._target_group!r}, but the "
            f"forms are in groups {new_group_name!r} (new) and {old_group_name!r} (old); "
            "pass the result of link(new, old)."
        )
    if method == "observed_score":
        if population == "synthetic":
            if synthetic_weight is None:
                raise SpecificationError('population="synthetic" needs synthetic_weight=.')
            if (
                isinstance(synthetic_weight, bool)
                or not isinstance(synthetic_weight, (int, float))
                or not 0.0 <= float(synthetic_weight) <= 1.0
            ):
                raise SpecificationError(
                    f"synthetic_weight must be a number in [0, 1], got {synthetic_weight!r}."
                )
            weight = float(synthetic_weight)
        else:
            if synthetic_weight is not None:
                raise SpecificationError(
                    'synthetic_weight= is only used with population="synthetic".'
                )
            weight = 1.0 if population == "new" else 0.0
    elif synthetic_weight is not None or population != "new":
        raise SpecificationError(
            'population= and synthetic_weight= are only used with method="observed_score".'
        )

    new_spec = _build_form(new, new_names, new_group_name, slope=slope, intercept=intercept)
    old_spec = _build_form(old, old_names, old_group_name)

    if method == "true_score":
        _check_monotone(new_spec, "the new form")
        _check_monotone(old_spec, "the old form")
        table, (new_lo, new_hi, old_lo, old_hi) = _true_score_equate(new_spec, old_spec)
        if se:
            table["equated_se"] = _equated_se(
                new,
                old,
                new_spec,
                old_spec,
                (new_group_name, old_group_name),
                link,
                _true_score_function(new_spec, old_spec, table),
            )
        return IRTEquatingResult(
            table=table,
            method=method,
            new_items=new_spec.items,
            old_items=old_spec.items,
            new_range=(new_lo, new_hi),
            old_range=(old_lo, old_hi),
        )

    equated, f_new, g_old = _observed_score_equate(new_spec, old_spec, weight)
    if n_factors == 1:
        new_lo, new_hi = _asymptotes(new_spec)
        old_lo, old_hi = _asymptotes(old_spec)
    else:  # the TCC is a surface: no asymptotes, and the observed-score method needs none
        new_lo = new_hi = old_lo = old_hi = math.nan
    ose_table = pd.DataFrame({"score": np.arange(new_spec.max_score + 1), "equated": equated})
    if se:
        ose_table["equated_se"] = _equated_se(
            new,
            old,
            new_spec,
            old_spec,
            (new_group_name, old_group_name),
            link,
            _observed_score_function(new_spec, old_spec, weight, f_new, g_old),
        )
    return IRTEquatingResult(
        table=ose_table,
        method=method,
        new_items=new_spec.items,
        old_items=old_spec.items,
        new_range=(new_lo, new_hi),
        old_range=(old_lo, old_hi),
        population=population,
        synthetic_weight=weight,
        new_distribution=pd.DataFrame(
            {"score": np.arange(new_spec.max_score + 1), "probability": f_new}
        ),
        old_distribution=pd.DataFrame(
            {"score": np.arange(old_spec.max_score + 1), "probability": g_old}
        ),
    )


@full_precision
def score_distribution(
    res: FitResult, *, items: Iterable[str] | None = None, group: str | None = None
) -> pd.DataFrame:
    r"""Return the model-implied summed-score distribution of a form.

    .. math:: f(x)=\sum_qL(x\mid\theta_q)\,w_q

    with the Lord–Wingersky likelihood :math:`L(x\mid\theta)` of the form's items
    (:func:`summed_score_distribution`; Lord & Wingersky, 1984) and the fitted latent
    distribution :math:`\{(\theta_q,w_q)\}` of the group (any latent family). For all items of a
    fit with a ``Normal`` latent distribution it is the ``probability`` column of
    :func:`summed_score_table`, i.e. mirt's ``fscores(method = "EAPsum", full.scores = FALSE)``
    ``expected`` column divided by :math:`N`.

    Parameters
    ----------
    res : FitResult
        A fitted model. With :math:`D>1` factors :math:`\boldsymbol\theta_q` are the nodes of
        the :math:`D`-dimensional quadrature grid; bifactor and two-tier models are not
        supported.
    items : list of str, optional
        Items of the form; default all items.
    group : str, optional
        Group whose parameters and population are used; required for a multiple-group model.

    Returns
    -------
    DataFrame
        Columns ``score`` (``0..X``) and ``probability``.

    Raises
    ------
    SpecificationError
        For a bifactor, two-tier or latent-regression model, a fit whose quadrature has no
        shared grid (adaptive QMC), unknown or duplicated items, or a missing or unknown
        ``group``.
    """
    check_precision()
    res = _require_fit(res, "res", multidimensional=True)
    spec = _build_form(
        res, _resolve_items(res, items, "items"), _resolve_group(res, group, "group")
    )
    dist = _distribution(spec.form, jnp.asarray(spec.nodes), jnp.asarray(spec.weights))
    return pd.DataFrame(
        {
            "score": np.arange(spec.max_score + 1),
            "probability": np.asarray(dist, dtype=np.float64)[: spec.max_score + 1],
        }
    )


def _check_number(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise SpecificationError(f"{name} must be a finite number, got {value!r}.")
    if positive and value <= 0:
        raise SpecificationError(f"{name} must be positive, got {value!r}.")
    return float(value)


def _conversion_se(
    res: FitResult,
    spec: _FormSpec,
    group: str,
    link: LinkResult | None,
    method: ScaleMethod,
    theta: np.ndarray,
) -> np.ndarray:
    r"""Delta-method standard errors of :math:`\theta(x)` from item-parameter estimation.

    :math:`\theta(x)` is rebuilt as a JAX function of the fit's free parameters and the link
    constants (DESIGN.md §35): for ``"true_score"`` one Newton correction
    :math:`\theta_x=\hat\theta_x-(\tau(\hat\theta_x)-x)/\tau'(\hat\theta_x)` from the solution
    (the derivative of the implicit solution of :math:`\tau(\theta_x)=x`; Ogasawara, 2001), for
    ``"EAPsum"`` the summed-score EAP with the population's nodes moving with the link and its
    weights held fixed. The derivatives are combined with ``res.vcov`` and the link's derivatives
    by :func:`~flexpyirt.linking.delta_vcov`. Scores with an infinite :math:`\theta` get NaN.
    """
    make = _form_maker(res, spec.items, group)
    eta = jnp.asarray(res._eta, dtype=float)
    a0, b0 = float(spec.form.slope), float(spec.form.intercept)
    ab = jnp.asarray([a0, b0], dtype=float)
    finite = np.isfinite(theta)
    scores = jnp.asarray(np.arange(theta.size, dtype=np.float64))
    theta0 = jnp.asarray(np.where(finite, theta, 0.0))
    own_nodes = jnp.asarray((spec.nodes - b0) / a0)
    weights = jnp.asarray(spec.weights)

    def conversion(e: jax.Array, c: jax.Array) -> jax.Array:
        form = make(e, c[0], c[1])
        if method == "true_score":
            value, slope = jax.jvp(
                lambda t: _equating.test_characteristic(form, t),
                (theta0,),
                (jnp.ones_like(theta0),),
            )
            slope = jnp.where(slope > 0.0, slope, 1.0)
            corrected: jax.Array = theta0 - (value - scores) / slope
            return corrected
        _, eap, _ = _equating.summed_score_eap(form, c[0] * own_nodes + c[1], weights)
        return eap[: theta.size]

    jac_eta, jac_ab = (
        np.asarray(j, dtype=np.float64) for j in jax.jacrev(conversion, argnums=(0, 1))(eta, ab)
    )
    jac_eta = np.where(finite[:, None], jac_eta, 0.0)
    jac_ab = np.where(finite[:, None], jac_ab, 0.0)
    contributions: list[Sensitivity] = [(res, np.arange(eta.shape[0]), jac_eta)]
    if link is not None:
        if not link._sensitivity:
            raise SpecificationError(
                "se=True with a link needs the link's derivatives: pass a result of link(), "
                "link_chain() or link_multiple() computed from fits with standard errors."
            )
        contributions += [(f, fids, jac_ab @ jac) for f, fids, jac in link._sensitivity]
    vcov = delta_vcov(contributions, theta.size)
    if vcov is None:
        raise SpecificationError(
            "se=True needs the covariance matrices of the fits (fit with se='oakes', "
            "'hessian', 'sandwich' or 'crossprod', not se=None)."
        )
    out = np.sqrt(np.clip(np.diag(vcov), 0.0, None))
    return np.where(finite, out, np.nan)


def _scale_theta(spec: _FormSpec, method: ScaleMethod) -> tuple[np.ndarray, np.ndarray]:
    r"""Return :math:`\theta(x)` and its standard error for every summed score of the form."""
    if method == "true_score":
        _check_monotone(spec, "the form")
        scores = np.arange(spec.max_score + 1, dtype=np.float64)
        theta = _true_score_theta(spec, scores, "the form")
        theta_se = np.full(theta.shape, np.nan)
        finite = np.isfinite(theta)
        if np.any(finite):
            info = _on_grid(_information, spec.form, theta[finite])
            with np.errstate(divide="ignore"):
                theta_se[finite] = 1.0 / np.sqrt(info)
        return theta, theta_se
    _, eap, sd = _eap(spec.form, jnp.asarray(spec.nodes), jnp.asarray(spec.weights))
    return (
        np.asarray(eap, dtype=np.float64)[: spec.max_score + 1],
        np.asarray(sd, dtype=np.float64)[: spec.max_score + 1],
    )


@full_precision
def scale_table(
    res: FitResult,
    *,
    slope: float,
    intercept: float,
    method: ScaleMethod = "true_score",
    items: Iterable[str] | None = None,
    group: str | None = None,
    lowest: float | None = None,
    highest: float | None = None,
    n_digits: int = 0,
    link: LinkResult | None = None,
    se: bool = False,
) -> pd.DataFrame:
    r"""Return a raw-to-scale conversion table for the summed scores of a form.

    Each summed score :math:`x=0,\dots,X` gets a :math:`\theta` and its standard error, and the
    scale score

    .. math::
        s(x)=\min\{\max\{\text{slope}\cdot\theta(x)+\text{intercept},\ \text{lowest}\},
            \ \text{highest}\},\qquad \mathrm{SE}_s(x)=\text{slope}\cdot\mathrm{SE}_\theta(x).

    - ``method="true_score"``: :math:`\theta(x)` solves :math:`\tau(\theta)=x` on the test
      characteristic curve of the form (Lord, 1980; Kolen & Brennan, 2014, §6.5;
      :math:`-\infty` / :math:`+\infty` at or beyond its lower / upper asymptote) and
      :math:`\mathrm{SE}_\theta=I(\theta)^{-1/2}` with the test information of the form's items.
    - ``method="EAPsum"``: :math:`\theta(x)` is the summed-score EAP and :math:`\mathrm{SE}_\theta`
      the posterior SD under the group's fitted latent distribution (Thissen, Pommerich,
      Billeaud & Williams, 1995), as in :func:`summed_score_table`.

    With a ``link`` (from :func:`~flexpyirt.link`, :func:`~flexpyirt.link_chain` or
    :func:`~flexpyirt.link_multiple`, with ``res`` as its source), :math:`\theta` is on the link's
    target scale, :math:`A\theta+B`: the form's items are evaluated at :math:`(\theta-B)/A` and,
    for ``"EAPsum"``, the population's nodes are moved to :math:`A\theta_q+B`. So the scale of a
    base form can be used for the scores of a new form.

    ``theta_se`` and ``scale_score_se`` are measurement errors (of a person's :math:`\theta`
    given the score). ``se=True`` adds the other source of error, the estimation of the
    conversion itself: ``theta_conversion_se`` and ``scale_score_conversion_se``
    (:math:`=\text{slope}\cdot` ``theta_conversion_se``), the delta-method standard errors of
    :math:`\theta(x)` from the item parameters of ``res`` and, with a link, of every fit the link
    was computed from (Ogasawara, 2001; DESIGN.md §35). With a link and true-score conversion
    these are the standard errors of the score's true-score equating onto the base scale,
    taken to :math:`\theta`. The population's weights are held fixed, as in
    :func:`irt_equate`.

    Parameters
    ----------
    res : FitResult
        A fitted unidimensional model; :math:`\theta` is on its scale.
    slope : float
        Positive slope of the linear transformation of :math:`\theta`.
    intercept : float
        Intercept of the linear transformation.
    method : {"true_score", "EAPsum"}, default "true_score"
        How each summed score is mapped to :math:`\theta`.
    items : list of str, optional
        Items of the form; default all items.
    group : str, optional
        Group whose parameters (and, for ``"EAPsum"``, population) are used; required for a
        multiple-group model.
    lowest, highest : float, optional
        Bounds the scale scores are clipped to (no clipping on a side without a bound, so an
        infinite :math:`\theta` gives an infinite scale score).
    n_digits : int, default 0
        Decimal places of ``scale_score_rounded`` (NumPy ``round``, half to even).
    link : LinkResult, optional
        Unidimensional link with ``res`` (and ``group``) as its source; :math:`\theta` is then on
        its target scale.
    se : bool, default False
        Add ``theta_conversion_se`` and ``scale_score_conversion_se``. Needs ``res.vcov`` and,
        with a ``link``, a link with derivatives (computed from fits with standard errors).

    Returns
    -------
    DataFrame
        Columns ``score``, ``theta``, ``theta_se`` (NaN where :math:`\theta` is infinite),
        ``scale_score``, ``scale_score_se`` (not clipped) and ``scale_score_rounded``; with
        ``se=True`` also ``theta_conversion_se`` and ``scale_score_conversion_se`` (NaN where
        :math:`\theta` is infinite).

    Raises
    ------
    SpecificationError
        For a multidimensional model, unknown or duplicated items, a missing or unknown
        ``group``, a non-positive ``slope``, ``lowest >= highest``, a negative ``n_digits``, a
        ``link`` that does not start from this form's group or items, ``se=True`` without the
        covariances it needs, or (``"true_score"``) a test characteristic curve that decreases.
    """
    check_precision()
    res = _require_fit(res, "res")
    if method not in get_args(ScaleMethod):
        raise SpecificationError(
            f"Unknown method={method!r}; use one of {list(get_args(ScaleMethod))}."
        )
    slope_value = _check_number(slope, "slope", positive=True)
    intercept_value = _check_number(intercept, "intercept")
    low = -np.inf if lowest is None else _check_number(lowest, "lowest")
    high = np.inf if highest is None else _check_number(highest, "highest")
    if low >= high:
        raise SpecificationError(f"lowest ({lowest}) must be below highest ({highest}).")
    if isinstance(n_digits, bool) or not isinstance(n_digits, int) or n_digits < 0:
        raise SpecificationError(f"n_digits must be a non-negative integer, got {n_digits!r}.")
    if not isinstance(se, bool):
        raise SpecificationError(f"se must be a bool, got {se!r}.")
    group_name = _resolve_group(res, group, "group")
    names = _resolve_items(res, items, "items")
    link_slope, link_intercept = _link_constants(link, group_name, names, "res", "group")
    spec = _build_form(res, names, group_name, slope=link_slope, intercept=link_intercept)
    scores = np.arange(spec.max_score + 1)
    theta, theta_se = _scale_theta(spec, method)
    scale = np.clip(slope_value * theta + intercept_value, low, high)
    table = pd.DataFrame(
        {
            "score": scores,
            "theta": theta,
            "theta_se": theta_se,
            "scale_score": scale,
            "scale_score_se": slope_value * theta_se,
            "scale_score_rounded": np.round(scale, n_digits),
        }
    )
    if se:
        conversion_se = _conversion_se(res, spec, group_name, link, method, theta)
        table["theta_conversion_se"] = conversion_se
        table["scale_score_conversion_se"] = slope_value * conversion_se
    return table
