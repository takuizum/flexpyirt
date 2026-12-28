"""Model specification (Spec layer, DESIGN.md §2 ①)."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

import pandas as pd

from flexpyirt._names import names_of, require_str_names
from flexpyirt._values import to_float_array
from flexpyirt.copulas import Copula, Frank
from flexpyirt.errors import IdentificationError, SpecificationError
from flexpyirt.items import (
    GPCM,
    GRM,
    PCM,
    FourPL,
    GPCMKernel,
    ItemKernel,
    ItemModel,
    Nominal,
    NominalKernel,
    Rasch,
    ThreePL,
    TwoPL,
    check_item_model,
    is_builtin_item_model,
)
from flexpyirt.latent import (
    DavidianCurve,
    EmpiricalHistogram,
    LatentSpec,
    Normal,
    NormalMixture,
    latent_param_names,
)
from flexpyirt.priors import PRIOR_TYPES, InverseWishartPrior, ItemPrior, NormalPrior, Prior
from flexpyirt.quadrature import (
    MAX_ADAPTIVE_FACTORS,
    MAX_FACTORS,
    MAX_KERNEL_FACTORS,
    MAX_QMC_FACTORS,
)

__all__ = ["LATENT_ITEM", "SINGLE_GROUP", "Model"]

LATENT_ITEM = "__latent__"
SINGLE_GROUP = "all"
_ITEM_NAME_HINT = "Model.uniform(..., items=[str(c) for c in df.columns])"

ItemSelector = Iterable[Any] | Callable[[str], bool] | None

# Item models supported by exploratory models (DESIGN.md §41.3): those with the linear predictor
# a'theta + d and one slope per factor.
_EXPLORATORY_ITEM_MODELS: tuple[type, ...] = (TwoPL, ThreePL, FourPL, GRM, GPCM, Nominal)


@dataclass(frozen=True)
class Model:
    r"""Immutable specification of an IRT model.

    Build with :meth:`uniform` or :meth:`from_items`. Builder methods return a new ``Model``; an
    existing instance is never mutated.

    Attributes
    ----------
    items : tuple of (name, ItemModel)
        Items in order.
    fixed : tuple of (item, param, value)
        Parameters fixed in every group by :meth:`fix` or :meth:`fix_from`.
    latent : Normal or None
        Latent distribution of a single-group model. ``None`` means the default:
        :math:`N(0,\sigma^2)` with the variance estimated when every item is Rasch or PCM,
        otherwise :math:`N(0,1)` (DESIGN.md §4.5, §15.8).
    groups : tuple of (group, Normal) or None
        Groups and their latent distributions for a multiple-group model; the first is the
        reference group (DESIGN.md §14.4).
    equal : tuple of (items, params or None)
        Across-group equality constraints from :meth:`equal_across_groups`.
    equal_items : tuple of (items, params)
        Across-item equality constraints from :meth:`equal_across_items` (each parameter in
        ``params`` is shared by ``items`` within every group; DESIGN.md §16.1).
    priors : tuple of (item, param, Prior)
        Prior distributions on item parameters from :meth:`prior` (applied across all groups;
        shared parameters are counted once and fixed parameters ignore their prior).
    latent_priors : tuple of (group or None, param, Prior)
        Priors on the groups' latent distributions from :meth:`latent_prior`, in the order given
        (a later entry wins; DESIGN.md §53). ``None`` means every group; ``param`` is ``"mean"``
        (every factor), ``"mean_<m>"`` or ``"covariance"``.
    factors : tuple of (factor, tuple of item names) or None
        Confirmatory loading pattern from :meth:`with_factors` for 2–9 dimensional models.
        ``None`` means unidimensional.
    correlated_factors : bool
        Whether factor correlations are free by default when ``factors`` is set.
    bifactor : bool
        Whether ``factors`` is a bifactor structure from :meth:`with_bifactor` (the first factor
        is the general factor; the E-step uses Gibbons–Hedeker dimension reduction, DESIGN.md
        §17.1).
    n_primary_factors : int
        Number of leading primary factors of a two-tier structure from :meth:`with_two_tier`
        (DESIGN.md §17.2); 0 for every other model.
    latent_regression : tuple of str
        Covariate names of a latent regression from :meth:`with_latent_regression`
        (DESIGN.md §34); empty without one.
    item_design : tuple of (item, param, tuple of float)
        Rows of the item design matrix :math:`\mathbf Q` from :meth:`with_item_design`, one per
        structured item parameter (DESIGN.md §39); empty without one.
    design_features : tuple of str
        Column names of :math:`\mathbf Q`.
    copulas : tuple of (testlet, tuple of item names, Copula)
        Testlets with residual dependence from :meth:`with_copula` (DESIGN.md §40); empty
        without one.
    exploratory : bool
        Whether ``factors`` is the echelon pattern of an exploratory model from
        :meth:`with_exploratory_factors` (DESIGN.md §41).
    """

    items: tuple[tuple[str, ItemModel], ...]
    fixed: tuple[tuple[str, str, float], ...] = ()
    latent: LatentSpec | None = None
    groups: tuple[tuple[str, LatentSpec], ...] | None = None
    equal: tuple[tuple[tuple[str, ...], tuple[str, ...] | None], ...] = ()
    equal_items: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = ()
    priors: tuple[tuple[str, str, Prior], ...] = ()
    factors: tuple[tuple[str, tuple[str, ...]], ...] | None = None
    correlated_factors: bool = True
    bifactor: bool = False
    n_primary_factors: int = 0
    latent_regression: tuple[str, ...] = ()
    item_design: tuple[tuple[str, str, tuple[float, ...]], ...] = ()
    design_features: tuple[str, ...] = ()
    copulas: tuple[tuple[str, tuple[str, ...], Copula], ...] = ()
    exploratory: bool = False
    latent_priors: tuple[tuple[str | None, str, Prior], ...] = ()

    def __post_init__(self) -> None:
        """Validate item names and group latent-distribution consistency."""
        if not self.items:
            raise SpecificationError("A model needs at least one item.")
        if self.bifactor and self.factors is None:
            raise SpecificationError("A bifactor model needs factors; use with_bifactor().")
        if self.n_primary_factors < 0 or (self.bifactor and self.n_primary_factors):
            raise SpecificationError(
                "n_primary_factors must be 0 for bifactor models and non-negative otherwise."
            )
        if self.n_primary_factors and (
            self.factors is None or len(self.factors) <= self.n_primary_factors
        ):
            raise SpecificationError(
                "A two-tier model needs primary and specific factors; use with_two_tier()."
            )
        if self.is_reduced and self.groups is not None:
            raise SpecificationError(
                "Bifactor and two-tier models do not support multiple groups yet (DESIGN.md "
                "§17.1, §17.2)."
            )
        names = require_str_names(
            (name for name, _ in self.items), what="Item names", hint=_ITEM_NAME_HINT
        )
        if LATENT_ITEM in names:
            raise SpecificationError(f"Item name {LATENT_ITEM!r} is reserved.")
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            raise SpecificationError(f"Duplicated item names: {dup}.")
        for name, item_model in self.items:
            check_item_model(name, item_model)
        if self.groups is not None:
            _check_group_latent_family(self.groups)
        if self.latent_regression:
            self._check_latent_regression()
        if self.item_design:
            self._check_item_design()
        if self.copulas:
            self._check_copulas()
        if self.exploratory:
            self._check_exploratory()
        if self.latent_priors:
            self._check_latent_priors()

    # ---- constructors ------------------------------------------------------------------------

    @classmethod
    def uniform(cls, item_model: ItemModel, *, items: Iterable[str]) -> Model:
        """Return a model where every item in ``items`` uses ``item_model``.

        Item names must be ``str``; convert numeric labels first (e.g.
        ``items=[str(c) for c in df.columns]``). Raises :class:`SpecificationError` otherwise.
        """
        names = require_str_names(items, what="Item names", hint=_ITEM_NAME_HINT)
        return cls(items=tuple((name, item_model) for name in names))

    @classmethod
    def from_items(cls, items: Mapping[str, ItemModel]) -> Model:
        """Return a model from a mapping ``item name -> item model`` (order is kept).

        Item names (the keys) must be ``str``. Raises :class:`SpecificationError` otherwise.
        """
        names = require_str_names(items.keys(), what="Item names", hint=_ITEM_NAME_HINT)
        return cls(items=tuple(zip(names, items.values(), strict=True)))

    # ---- queries -----------------------------------------------------------------------------

    @property
    def item_names(self) -> tuple[str, ...]:
        """Item names in order."""
        return tuple(name for name, _ in self.items)

    @property
    def is_multigroup(self) -> bool:
        """Whether groups were declared with :meth:`with_groups`."""
        return self.groups is not None

    @property
    def is_empirical_histogram(self) -> bool:
        """Whether this model uses an :class:`~flexpyirt.EmpiricalHistogram` latent distribution."""
        return isinstance(self.resolved_groups()[0][1], EmpiricalHistogram)

    @property
    def is_davidian(self) -> bool:
        """Whether this model uses a :class:`~flexpyirt.DavidianCurve` latent distribution."""
        return isinstance(self.resolved_groups()[0][1], DavidianCurve)

    @property
    def davidian_degree(self) -> int:
        """Polynomial degree of the Davidian curve, or ``0`` for non-Davidian models."""
        dist = self.resolved_groups()[0][1]
        return dist.degree if isinstance(dist, DavidianCurve) else 0

    @property
    def is_mixture(self) -> bool:
        """Whether this model uses a :class:`~flexpyirt.NormalMixture` latent distribution."""
        return isinstance(self.resolved_groups()[0][1], NormalMixture)

    @property
    def mixture_components(self) -> int:
        """Number of normal-mixture components, or ``0`` for non-mixture models."""
        dist = self.resolved_groups()[0][1]
        return dist.n_components if isinstance(dist, NormalMixture) else 0

    @property
    def is_multidimensional(self) -> bool:
        """Whether confirmatory factors were declared with :meth:`with_factors`."""
        return self.factors is not None

    @property
    def n_factors(self) -> int:
        """Number of latent factors (1 for unidimensional, 2 to 9 with :meth:`with_factors`)."""
        return 1 if self.factors is None else len(self.factors)

    @property
    def factor_names(self) -> tuple[str, ...]:
        """Declared factor names in order (empty tuple for a unidimensional model)."""
        return () if self.factors is None else tuple(name for name, _ in self.factors)

    @property
    def anchor_items(self) -> tuple[str, ...]:
        r"""Anchor items of an exploratory model, in order (empty tuple otherwise).

        Anchor :math:`i=1,\dots,D-1` has its slopes on factors :math:`m>i` fixed at 0
        (DESIGN.md §41.2).
        """
        if not self.exploratory or self.factors is None:
            return ()
        sets = [set(assigned) for _, assigned in self.factors]
        return tuple(
            next(item for item in self.item_names if item in sets[m] and item not in sets[m + 1])
            for m in range(len(sets) - 1)
        )

    @property
    def has_latent_regression(self) -> bool:
        """Whether covariates were declared with :meth:`with_latent_regression`."""
        return bool(self.latent_regression)

    @property
    def is_reduced(self) -> bool:
        """Whether the E-step uses dimension reduction (bifactor or two-tier; DESIGN.md §17)."""
        return self.bifactor or self.n_primary_factors > 0

    @property
    def n_primary(self) -> int:
        """Number of primary factors of a reduced model.

        1 for bifactor (the general factor), ``n_primary_factors`` for two-tier, and 0 for
        models without dimension reduction.
        """
        return 1 if self.bifactor else self.n_primary_factors

    @property
    def quadrature_dimension(self) -> int:
        """Dimension of the quadrature grid the E-step integrates over.

        ``n_factors`` for product grids; ``n_primary + 1`` for bifactor and two-tier models,
        whose E-step uses the grid of the primary factors and one specific factor (DESIGN.md
        §17.1, §17.2).
        """
        return self.n_primary + 1 if self.is_reduced else self.n_factors

    def latent_parameter_names(self) -> tuple[str, ...]:
        """Return the names of the Normal latent parameters of each group (DESIGN.md §15.30).

        ``("mean", "var")`` for one factor, ``(mean_1..D, var_1..D, cor_ij...)`` for 2 or more
        factors, ``(mean_1..D, var_1..D)`` for bifactor models, whose factors are orthogonal
        (DESIGN.md §17.1), and ``(mean_1..D, var_1..D, cor_ij...)`` with correlations among the
        primary factors only (``i < j <= P``) for two-tier models (DESIGN.md §17.2).
        """
        if self.is_reduced:
            d = self.n_factors
            n_primary = self.n_primary
            return (
                *(f"mean_{m}" for m in range(1, d + 1)),
                *(f"var_{m}" for m in range(1, d + 1)),
                *(
                    f"cor_{i}{j}"
                    for i in range(1, n_primary + 1)
                    for j in range(i + 1, n_primary + 1)
                ),
            )
        return (*latent_param_names(self.n_factors), *self.regression_parameter_names())

    def regression_parameter_names(self) -> tuple[str, ...]:
        r"""Return the latent-regression coefficient names (DESIGN.md §34).

        ``beta_<covariate>`` for one factor; ``beta_<covariate>_<m>`` for factor ``m`` of a
        multidimensional model, factor by factor (the rows of :math:`B^\top`, §34.12).
        """
        if self.factors is None:
            return tuple(f"beta_{name}" for name in self.latent_regression)
        return tuple(
            f"beta_{name}_{m}"
            for m in range(1, self.n_factors + 1)
            for name in self.latent_regression
        )

    def item_kernel(self, item_model: ItemModel) -> ItemKernel:
        """Return ``item_model``'s kernel adapted to this model's dimensionality."""
        if self.factors is None:
            return item_model.kernel
        return item_model.kernel.with_factors(len(self.factors))

    def item_factors(self, item: str) -> tuple[int, ...]:
        """Return 0-based factor indices that ``item`` loads on."""
        if self.factors is None:
            return (0,)
        return tuple(idx for idx, (_, assigned) in enumerate(self.factors) if item in assigned)

    def resolved_latent(self) -> LatentSpec:
        """Return the single-group latent distribution, applying DESIGN.md §4.5's default rule."""
        if self.latent is not None:
            return self.latent
        if all(isinstance(m, (Rasch, PCM)) for _, m in self.items):
            return Normal(free_var=True)
        return Normal.standard()

    def resolved_groups(self) -> tuple[tuple[str, LatentSpec], ...]:
        """Return ``(group, latent)`` pairs; a single-group model has one group named ``"all"``."""
        if self.groups is None:
            return ((SINGLE_GROUP, self.resolved_latent()),)
        return self.groups

    def _select(self, items: ItemSelector) -> tuple[str, ...]:
        if items is None:
            return self.item_names
        if callable(items):
            return tuple(n for n in self.item_names if items(n))
        chosen = tuple(names_of(items, what="items", noun="item"))
        unknown = [i for i in chosen if i not in self.item_names]
        if unknown:
            raise SpecificationError(f"Unknown items: {unknown}.")
        return chosen

    # ---- builders ----------------------------------------------------------------------------

    def fix(self, *, item: str, **values: float) -> Model:
        """Return a model with parameters of ``item`` fixed in every group.

        Values use the internal (slope–intercept) parameterization, e.g.
        ``fix(item="q01", a=1.2, d=0.3)``.
        """
        lookup = dict(self.items)
        if item not in lookup:
            raise SpecificationError(f"Cannot fix unknown item {item!r}.")
        if not values:
            raise SpecificationError("fix() needs at least one parameter value.")
        params = self.item_kernel(lookup[item]).param_names
        new = {(i, p): v for i, p, v in self.fixed}
        for param, value in values.items():
            if param not in params:
                raise SpecificationError(
                    f"Item {item!r} ({lookup[item].name}) has no parameter {param!r}; "
                    f"available: {list(params)}."
                )
            if not math.isfinite(float(value)):
                raise SpecificationError(f"Fixed value for {item!r}.{param} must be finite.")
            new[(item, param)] = float(value)
        return replace(self, fixed=tuple((i, p, v) for (i, p), v in new.items()))

    def fix_from(
        self,
        bank: pd.DataFrame,
        *,
        items: ItemSelector = None,
        parameterization: Literal["slope_intercept", "irt"] = "slope_intercept",
    ) -> Model:
        r"""Return a model with item parameters fixed from an item bank (FIPC, DESIGN.md §14.6).

        Parameters
        ----------
        bank : DataFrame
            One row per item with an ``item`` column and parameter columns: ``a``, ``d`` (or
            ``d1..``) for ``"slope_intercept"``; ``a``, ``b`` (or ``b1..``) for ``"irt"``,
            converted with :math:`d=-ab` (or :math:`d_k=-a\sum_{c=1}^{k} b_c` for GPCM/PCM step
            difficulties). ``a`` may be omitted (or NaN) for Rasch and PCM items, or when already
            fixed on the model via :meth:`fix` (whose fixed slope is used to convert ``b`` to
            ``d``). Asymptotes ``g`` (3PL/4PL) and ``u`` (4PL) are given as they are in both
            parameterizations; ``u`` may be omitted (or NaN) for 3PL items (it stays 1), and any
            asymptote already fixed via :meth:`fix` may also be omitted (or NaN). ``Nominal``
            items take ``a``, ``ak1..ak{K-2}``, and ``d1..d{K-1}`` and support only
            ``"slope_intercept"`` (DESIGN.md §16.6). NaN cells are treated as not given.
        items : list of str or callable, optional
            Items to fix (default: every bank item that is in the model).
        parameterization : {"slope_intercept", "irt"}

        Raises
        ------
        SpecificationError
            If the bank lacks a needed column or item, if it has several rows for an item to
            fix (e.g. the ``items`` table of a multiple-group fit), if ``parameterization="irt"``
            is used with a multidimensional model, or if ``parameterization="irt"`` is used for a
            ``Nominal`` item (the nominal model has no IRT thresholds).
        """
        if self.is_multidimensional and parameterization == "irt":
            raise SpecificationError(
                "parameterization='irt' is only supported for unidimensional models; "
                "use parameterization='slope-intercept' for multidimensional models."
            )
        if "item" not in bank.columns:
            raise SpecificationError("The item bank needs an 'item' column.")
        require_str_names(
            bank["item"].dropna().unique(),
            what="Item labels in the bank's 'item' column",
            hint='bank.astype({"item": str})',
        )
        rows = {r["item"]: r for r in bank.to_dict("records")}
        chosen = (
            tuple(i for i in self.item_names if i in rows) if items is None else self._select(items)
        )
        counts = bank["item"].value_counts()
        duplicated = [i for i in chosen if counts.get(i, 0) > 1]
        if duplicated:
            raise SpecificationError(
                f"The item bank has several rows for {duplicated}; it needs one row per item "
                "(from the items table of a multiple-group fit, keep the rows of one group)."
            )
        missing = [i for i in chosen if i not in rows]
        if missing:
            raise SpecificationError(f"Items not found in the bank: {missing}.")

        def _has_value(row: Mapping[Any, Any], key: str) -> bool:
            return key in row and bool(pd.notna(row[key]))

        def _missing_message(item: str, row: Mapping[Any, Any], key: str) -> str:
            if key not in row:
                return f"Bank row for {item!r} has no column {key!r}."
            return f"Bank row for {item!r} has missing (NaN) value in column {key!r}."

        lookup = dict(self.items)
        prior_fixed = {(i, p): v for i, p, v in self.fixed}
        model = self
        for item in chosen:
            row = rows[item]
            item_model = lookup[item]
            kernel = self.item_kernel(item_model)
            if parameterization == "irt" and not is_builtin_item_model(item_model):
                raise SpecificationError(
                    f"parameterization='irt' is not supported for the user-defined item model "
                    f"{item_model.name!r} of item {item!r}; use parameterization='slope_intercept'."
                )
            if parameterization == "irt" and isinstance(kernel, NominalKernel):
                raise SpecificationError(
                    f"parameterization='irt' is not supported for Nominal item {item!r}; "
                    "use parameterization='slope-intercept'."
                )
            slope = float(row["a"]) if _has_value(row, "a") else prior_fixed.get((item, "a"), 1.0)
            is_gpcm = isinstance(kernel, GPCMKernel)
            cum_b = 0.0
            base_free = item_model.default_free()
            loaded_set = set(self.item_factors(item))
            free_defaults = (
                tuple(m in loaded_set and base_free[0] for m in range(self.n_factors))
                + base_free[1:]
            )
            values: dict[str, float] = {}
            for p, free_default in zip(kernel.param_names, free_defaults, strict=True):
                if p in kernel.slope_params:
                    if _has_value(row, p):
                        values[p] = float(row[p])
                    elif free_default and (item, p) not in prior_fixed:
                        raise SpecificationError(_missing_message(item, row, p))
                    continue
                if p in kernel.intercept_params:
                    if parameterization == "slope_intercept":
                        key = p
                    elif parameterization == "irt":
                        key = "b" + p[1:]
                    else:
                        raise SpecificationError(f"Unknown parameterization {parameterization!r}.")
                    if not _has_value(row, key):
                        raise SpecificationError(_missing_message(item, row, key))
                    value = float(row[key])
                    if parameterization == "slope_intercept":
                        values[p] = value
                    elif is_gpcm:
                        cum_b += value
                        values[p] = -slope * cum_b
                    else:
                        values[p] = -slope * value
                    continue
                # Other parameters (asymptotes g, u) are the same in both parameterizations. A
                # parameter fixed by default (u of a 3PL item) or already fixed via fix() may be
                # omitted or NaN.
                if _has_value(row, p):
                    values[p] = float(row[p])
                elif free_default and (item, p) not in prior_fixed:
                    raise SpecificationError(_missing_message(item, row, p))
            model = model.fix(item=item, **values)
        return model

    def with_factors(
        self,
        factors: Mapping[str, ItemSelector],
        *,
        correlated: bool = True,
    ) -> Model:
        r"""Return a confirmatory multidimensional model with 2 to 9 latent factors (DESIGN §4.9).

        Each entry ``factor_name: items`` declares which items load on that factor; an item may
        load on multiple factors (cross-loading), and slopes on factors an item does not load on
        are fixed at 0. Item parameters become ``a1``..``aD`` and ``d`` (or ``d1``.. for GRM /
        GPCM / PCM), matching mirt (Chalmers, 2012).

        The latent distribution is multivariate normal with means fixed at 0 and variances fixed
        at 1 (or variances free when every item is :class:`Rasch` or :class:`PCM`), and
        correlations free by default when ``correlated=True`` (as in mirt's ``COV = F1*F2``) or
        fixed at 0 when ``correlated=False``.

        Parameters
        ----------
        factors : mapping of str to iterable of item names or callable
            Factor names (in order, 2 to 9 factors) mapped to the items loading on each factor.
            Every factor must have at least one item, and every model item must load on at least
            one factor.
        correlated : bool, default True
            Whether off-diagonal factor correlations are estimated by default.

        Notes
        -----
        The default quadrature is a product grid for 2 or 3 factors; with 4 or more factors
        :func:`~flexpyirt.fit` needs ``quadrature=Quadrature.qmc()`` (up to 6 factors) or
        ``Quadrature.adaptive_qmc()`` (up to 9).

        Raises
        ------
        SpecificationError
            If the number of factors is outside ``2..9``, factor names are empty or duplicated,
            any factor is empty or lists unknown/duplicated items, any model item loads on no
            factor, or ``with_groups()`` / ``with_latent()`` is already set.
        """
        if self.is_reduced:
            raise SpecificationError(
                "This model is a bifactor or two-tier model; with_factors() cannot be combined "
                "with with_bifactor() or with_two_tier()."
            )
        if self.exploratory:
            raise SpecificationError(
                "This model is exploratory; with_factors() cannot be combined with "
                "with_exploratory_factors()."
            )
        if self.groups is not None and any(
            isinstance(dist, EmpiricalHistogram) for _, dist in self.groups
        ):
            raise SpecificationError(
                "EmpiricalHistogram is only supported for unidimensional models."
            )
        if self.latent is not None:
            raise SpecificationError(
                "with_latent() is only supported for unidimensional models; configure factor "
                "correlations with with_factors(..., correlated=...) or edit the ParameterTable."
            )
        if not isinstance(factors, Mapping):
            raise SpecificationError("with_factors() requires a mapping of factor name -> items.")
        n_factors = len(factors)
        if not (2 <= n_factors <= MAX_ADAPTIVE_FACTORS):
            raise SpecificationError(
                f"with_factors() supports 2 to {MAX_ADAPTIVE_FACTORS} factors, got {n_factors} "
                f"(product grids up to {MAX_FACTORS}, Quadrature.qmc() up to {MAX_QMC_FACTORS}, "
                "Quadrature.adaptive_qmc() beyond)."
            )
        resolved: list[tuple[str, tuple[str, ...]]] = []
        seen_factors: set[str] = set()
        assigned_all: set[str] = set()
        factors_names = names_of(factors, what="with_factors()", noun="factor")
        for name, selector in zip(factors_names, factors.values(), strict=True):
            if not name.strip():
                raise SpecificationError("Factor names must be non-empty strings.")
            if name in seen_factors:
                raise SpecificationError(f"Duplicated factor name: {name!r}.")
            seen_factors.add(name)
            if isinstance(selector, str):
                raise SpecificationError(
                    f"Factor {name!r} items must be an iterable of item names or a callable, "
                    f"not a single string {selector!r}."
                )
            chosen = self._select(selector)
            if not chosen:
                raise SpecificationError(f"Factor {name!r} must have at least one item.")
            if len(set(chosen)) != len(chosen):
                dup = sorted({i for i in chosen if chosen.count(i) > 1})
                raise SpecificationError(f"Factor {name!r} lists duplicated items: {dup}.")
            resolved.append((name, chosen))
            assigned_all.update(chosen)

        unassigned = [i for i in self.item_names if i not in assigned_all]
        if unassigned:
            raise SpecificationError(f"Items not assigned to any factor: {unassigned}.")

        candidate = replace(self, factors=tuple(resolved), correlated_factors=bool(correlated))
        self._check_parameter_names(candidate, "with_factors")
        return candidate

    def with_exploratory_factors(
        self,
        n_factors: int,
        *,
        anchors: Iterable[Any] | None = None,
    ) -> Model:
        r"""Return an exploratory multidimensional model with ``n_factors`` factors (DESIGN.md §41).

        Every item loads on every factor and the latent distribution is
        :math:`N(\mathbf 0,\mathbf I_D)` with nothing estimated. The likelihood is invariant
        under :math:`\mathbf A\mapsto\mathbf A\mathbf R` for orthogonal :math:`\mathbf R`, so
        :math:`D(D-1)/2` slopes are fixed at 0 in echelon form: anchor item
        :math:`i=1,\dots,D-1` has

        .. math::
            a_{im}=0\quad\text{for } m>i

        (Bock, Gibbons & Muraki, 1988; the identification of mirt's ``mirt(data, D)``,
        Chalmers, 2012). The zeros are a parameterization, not a restriction: the
        log-likelihood and any rotated solution do not depend on which items are the anchors.
        Factors are named ``F1``, ..., ``FD`` and item parameters are ``a1``..``aD`` and ``d``
        (or ``d1``..), as in :meth:`with_factors`.

        Parameters
        ----------
        n_factors : int
            Number of factors, 2 to 9 (product grids up to 3; 4 and 5 need
            :meth:`Quadrature.qmc`, more :meth:`Quadrature.adaptive_qmc`).
        anchors : iterable of item names, optional
            The :math:`D-1` anchor items, in order. Default: the last item, then the one
            before it, and so on (mirt's ``mirt(data, D)`` fixes :math:`a_{J,m}=0` for
            :math:`m\ge2`, :math:`a_{J-1,m}=0` for :math:`m\ge3`, ...). An anchor whose own
            slope is near 0 identifies the orientation weakly.

        Returns
        -------
        Model

        Raises
        ------
        SpecificationError
            If ``n_factors`` is not an integer in 2..9, the anchors are not :math:`D-1`
            distinct model items, a factor structure, groups, a latent distribution, a latent
            regression or an item design is already set, an item model is not 2PL, 3PL, 4PL,
            GRM, GPCM or nominal, or a slope is fixed or constrained equal across items.
        """
        if isinstance(n_factors, bool) or not isinstance(n_factors, int):
            raise SpecificationError(f"n_factors must be an integer, got {n_factors!r}.")
        if not (2 <= n_factors <= MAX_ADAPTIVE_FACTORS):
            raise SpecificationError(
                f"with_exploratory_factors() supports 2 to {MAX_ADAPTIVE_FACTORS} factors, got "
                f"{n_factors} (product grids up to {MAX_FACTORS}, Quadrature.qmc() up to "
                f"{MAX_QMC_FACTORS}, Quadrature.adaptive_qmc() beyond)."
            )
        if self.factors is not None:
            raise SpecificationError(
                "This model already has a factor structure; with_exploratory_factors() cannot be "
                "combined with with_factors(), with_bifactor() or with_two_tier()."
            )
        if len(self.items) < n_factors + 1:
            raise SpecificationError(
                f"An exploratory model with {n_factors} factors needs at least {n_factors + 1} "
                f"items, got {len(self.items)}."
            )
        if anchors is None:
            chosen = tuple(reversed(self.item_names))[: n_factors - 1]
        else:
            if isinstance(anchors, str):
                raise SpecificationError(
                    f"anchors must be an iterable of item names, not a single string {anchors!r}."
                )
            chosen = self._select(anchors)
            if len(chosen) != n_factors - 1 or len(set(chosen)) != len(chosen):
                raise SpecificationError(
                    f"anchors must list {n_factors - 1} distinct items for {n_factors} factors, "
                    f"got {list(chosen)}."
                )
        pattern = tuple(
            (f"F{m + 1}", tuple(i for i in self.item_names if i not in chosen[:m]))
            for m in range(n_factors)
        )
        candidate = replace(self, factors=pattern, correlated_factors=False, exploratory=True)
        self._check_parameter_names(candidate, "with_exploratory_factors")
        return candidate

    def _check_exploratory(self) -> None:
        """Validate an exploratory model (DESIGN.md §41.2–§41.3)."""
        if self.factors is None or self.is_reduced:
            raise SpecificationError(
                "An exploratory model needs the echelon factor pattern of "
                "with_exploratory_factors()."
            )
        n_factors = len(self.factors)
        if not (2 <= n_factors <= MAX_ADAPTIVE_FACTORS) or self.correlated_factors:
            raise SpecificationError(
                f"An exploratory model has 2 to {MAX_ADAPTIVE_FACTORS} uncorrelated factors."
            )
        expected_names = tuple(f"F{m + 1}" for m in range(n_factors))
        if self.factor_names != expected_names:
            raise SpecificationError(
                f"Exploratory factors are named {list(expected_names)}, got "
                f"{list(self.factor_names)}."
            )
        names = self.item_names
        dropped: list[str] = []
        for m, (_, assigned) in enumerate(self.factors):
            if m > 0:
                prev = set(self.factors[m - 1][1])
                gone = [i for i in names if i in prev and i not in assigned]
                if len(gone) != 1:
                    raise SpecificationError(
                        "The factor pattern of an exploratory model must drop exactly one anchor "
                        "item per factor (echelon form)."
                    )
                dropped.extend(gone)
            if assigned != tuple(i for i in names if i not in dropped):
                raise SpecificationError(
                    "The factor pattern of an exploratory model must be in echelon form."
                )
        bad = [name for name, m in self.items if type(m) not in _EXPLORATORY_ITEM_MODELS]
        if bad:
            raise SpecificationError(
                "Exploratory models support 2PL, 3PL, 4PL, GRM, GPCM and nominal items (DESIGN.md "
                f"§41.3); other item models: {bad}."
            )
        if self.groups is not None:
            raise SpecificationError(
                "Exploratory models do not support multiple groups (DESIGN.md §41.3)."
            )
        if self.latent is not None:
            raise SpecificationError(
                "The latent distribution of an exploratory model is fixed at N(0, I); "
                "with_latent() is not supported."
            )
        if self.latent_regression:
            raise SpecificationError(
                "Exploratory models do not support a latent regression (DESIGN.md §41.3)."
            )
        if self.item_design:
            raise SpecificationError(
                "Exploratory models do not support item designs (DESIGN.md §41.3)."
            )
        if self.copulas:
            raise SpecificationError(
                "Exploratory models do not support testlet copulas (DESIGN.md §41.3)."
            )
        lookup = dict(self.items)
        fixed_slopes = sorted(
            f"{item}.{param}"
            for item, param, _ in self.fixed
            if param in self.item_kernel(lookup[item]).slope_params
        )
        if fixed_slopes:
            raise SpecificationError(
                "Slopes of an exploratory model cannot be fixed (the echelon zeros are its "
                f"only fixed slopes); fixed: {fixed_slopes}."
            )
        for eq_items, eq_params in self.equal_items:
            slopes = self.item_kernel(lookup[eq_items[0]]).slope_params
            if any(p in slopes for p in eq_params):
                raise SpecificationError(
                    "Slopes of an exploratory model cannot be constrained equal across items."
                )

    def _check_parameter_names(self, candidate: Model, builder: str) -> None:
        """Check that fixed values, priors and equalities name parameters of ``candidate``."""
        n_factors = candidate.n_factors
        lookup = dict(self.items)
        for item, param, _ in self.fixed:
            valid = candidate.item_kernel(lookup[item]).param_names
            if param not in valid:
                raise SpecificationError(
                    f"Fixed parameter {item!r}.{param} is not valid for a {n_factors}-factor "
                    f"model (available: {list(valid)}); call {builder}() before fix()."
                )
        for item, param, _ in self.priors:
            valid = candidate.item_kernel(lookup[item]).param_names
            if param not in valid:
                raise SpecificationError(
                    f"Prior on {item!r}.{param} is not valid for a {n_factors}-factor model "
                    f"(available: {list(valid)}); call {builder}() before prior()."
                )
        for eq_items, eq_params in self.equal_items:
            for item in eq_items:
                valid = candidate.item_kernel(lookup[item]).param_names
                bad = [p for p in eq_params if p not in valid]
                if bad:
                    raise SpecificationError(
                        f"Equality on {item!r}.{bad} is not valid for a {n_factors}-factor model "
                        f"(available: {list(valid)}); call {builder}() before "
                        "equal_across_items()."
                    )

    def with_bifactor(
        self,
        *,
        specific: Mapping[str, ItemSelector],
        general: str = "general",
    ) -> Model:
        r"""Return a bifactor model: one general factor plus specific factors (DESIGN.md §17.1).

        Every item loads on the general factor and on at most one specific factor; items listed
        under no specific factor load on the general factor only. Factors are orthogonal
        standard normals. Item parameters are ``a1`` (general), ``a2``..``aD`` (specific, in the
        order of ``specific``; slopes on other specific factors are fixed at 0) and ``d`` (or
        ``d1``..), matching the columns of mirt's ``bfactor()`` (Chalmers, 2012).

        The marginal likelihood is integrated by Gibbons and Hedeker's (1992) dimension
        reduction: because item :math:`j` depends on :math:`(\theta_0, \theta_{s(j)})` only,

        .. math::
            L_p=\sum_g w^{(0)}_g\prod_{s}\Big[\sum_t w^{(s)}_t
            \prod_{j\in s}P_j(y_{pj}\mid\theta_g,\theta_t)\Big],

        so each E-step needs one :math:`(1+1)`-dimensional grid per specific factor instead of a
        :math:`(1+S)`-dimensional product grid.

        Parameters
        ----------
        specific : mapping of str to iterable of item names or callable
            Specific factor names (in order, at least one) mapped to their items; each needs at
            least two items and an item may appear under at most one specific factor.
        general : str, default "general"
            Name of the general factor.

        Raises
        ------
        SpecificationError
            If factor names are empty or duplicated, a specific factor has fewer than two items or
            lists unknown items, an item is under two specific factors, the model already has
            factors, groups or a latent distribution, or any item is :class:`Rasch` or
            :class:`PCM` (the factor variances would have to be free; not supported yet).
        """
        if self.factors is not None:
            raise SpecificationError(
                "This model already has factors; call with_bifactor() on a model without "
                "with_factors(), with_bifactor() or with_two_tier()."
            )
        self._check_reducible("with_bifactor", "Bifactor", specific)
        if not isinstance(general, str) or not general.strip():
            raise SpecificationError("The general factor name must be a non-empty string.")
        resolved: list[tuple[str, tuple[str, ...]]] = [(general, self.item_names)]
        resolved.extend(self._resolve_specific(specific, {general}))
        if len(resolved) > MAX_KERNEL_FACTORS:
            raise SpecificationError(
                f"with_bifactor() supports at most {MAX_KERNEL_FACTORS - 1} specific factors, got "
                f"{len(resolved) - 1}."
            )
        candidate = replace(self, factors=tuple(resolved), correlated_factors=False, bifactor=True)
        self._check_parameter_names(candidate, "with_bifactor")
        return candidate

    def _check_reducible(self, builder: str, label: str, specific: object) -> None:
        """Run the checks shared by :meth:`with_bifactor` and :meth:`with_two_tier`."""
        if self.groups is not None:
            raise SpecificationError(
                f"{label} models do not support multiple groups yet (DESIGN.md §17.1, §17.2)."
            )
        if self.latent is not None:
            raise SpecificationError(
                f"with_latent() is not supported for {label.lower()} models; their factors are "
                "standard normals."
            )
        if not isinstance(specific, Mapping) or len(specific) == 0:
            raise SpecificationError(
                f"{builder}() requires a non-empty mapping specific factor name -> items."
            )
        rasch_like = [name for name, m in self.items if isinstance(m, (Rasch, PCM))]
        if rasch_like:
            raise SpecificationError(
                f"{label} models need free slopes; Rasch / PCM items {rasch_like} are not "
                "supported yet (their factor variances would have to be free)."
            )

    def _resolve_specific(
        self, specific: Mapping[str, ItemSelector], seen: set[str]
    ) -> list[tuple[str, tuple[str, ...]]]:
        """Resolve specific factors: at least two items each, each item under at most one."""
        seen = set(seen)
        resolved: list[tuple[str, tuple[str, ...]]] = []
        owner: dict[str, str] = {}
        specific_names = names_of(specific, what="specific", noun="factor")
        for name, selector in zip(specific_names, specific.values(), strict=True):
            if not name.strip():
                raise SpecificationError("Factor names must be non-empty strings.")
            if name in seen:
                raise SpecificationError(f"Duplicated factor name: {name!r}.")
            seen.add(name)
            if isinstance(selector, str):
                raise SpecificationError(
                    f"Factor {name!r} items must be an iterable of item names or a callable, "
                    f"not a single string {selector!r}."
                )
            chosen = self._select(selector)
            if len(set(chosen)) != len(chosen):
                dup = sorted({i for i in chosen if chosen.count(i) > 1})
                raise SpecificationError(f"Factor {name!r} lists duplicated items: {dup}.")
            if len(chosen) < 2:
                raise SpecificationError(
                    f"Specific factor {name!r} needs at least two items, got {len(chosen)} "
                    "(a one-item specific slope is not identified)."
                )
            for item in chosen:
                if item in owner:
                    raise SpecificationError(
                        f"Item {item!r} is listed under specific factors {owner[item]!r} and "
                        f"{name!r}; each item loads on at most one specific factor."
                    )
                owner[item] = name
            resolved.append((name, chosen))
        return resolved

    def with_two_tier(
        self,
        *,
        primary: Mapping[str, ItemSelector],
        specific: Mapping[str, ItemSelector],
        correlated: bool = True,
    ) -> Model:
        r"""Return a two-tier model: correlated primary factors plus specific factors (§17.2).

        Every item loads on at least one primary factor (cross-loadings among primary factors
        are allowed) and on at most one specific factor. Primary factors are standard normal
        and may correlate with each other; specific factors are standard normal and orthogonal
        to every other factor. Item parameters are ``a1``..``aP`` (primary, in the order of
        ``primary``), ``a(P+1)``..``aD`` (specific, in the order of ``specific``; slopes an item
        does not load on are fixed at 0) and ``d`` (or ``d1``..), matching the columns of mirt's
        ``bfactor(data, model, model2 = )`` (Chalmers, 2012).

        The marginal likelihood is integrated with Cai's (2010) dimension reduction: with the
        primary product grid :math:`\boldsymbol\theta_g` and its multivariate-normal weights
        :math:`w^{(0)}_g`,

        .. math::
            L_p=\sum_g w^{(0)}_g\prod_{s}\Big[\sum_t w^{(s)}_t
            \prod_{j\in s}P_j(y_{pj}\mid\boldsymbol\theta_g,\theta_t)\Big],

        so each E-step needs one :math:`(P+1)`-dimensional grid per specific factor instead of a
        :math:`(P+S)`-dimensional product grid. A bifactor model (:meth:`with_bifactor`) is the
        case of one primary factor on every item.

        Parameters
        ----------
        primary : mapping of str to iterable of item names or callable
            Primary factor names (in order, 1 or 2 factors) mapped to the items loading on each.
            Every model item must load on at least one primary factor.
        specific : mapping of str to iterable of item names or callable
            Specific factor names (in order, at least one) mapped to their items; each needs at
            least two items and an item may appear under at most one specific factor.
        correlated : bool, default True
            Whether the correlations among primary factors are estimated (mirt's ``COV =
            F1*F2`` in ``model2``); ``False`` fixes them at 0.

        Raises
        ------
        SpecificationError
            If there are no or more than two primary factors, factor names are empty or
            duplicated, a primary factor is empty or lists unknown/duplicated items, an item
            loads on no primary factor, a specific factor has fewer than two items, an item is
            under two specific factors, the model already has factors, groups or a latent
            distribution, or any item is :class:`Rasch` or :class:`PCM`.
        """
        if self.factors is not None:
            raise SpecificationError(
                "This model already has factors; call with_two_tier() on a model without "
                "with_factors(), with_bifactor() or with_two_tier()."
            )
        self._check_reducible("with_two_tier", "Two-tier", specific)
        if not isinstance(primary, Mapping) or len(primary) == 0:
            raise SpecificationError(
                "with_two_tier() requires a non-empty mapping primary factor name -> items."
            )
        if len(primary) > MAX_FACTORS - 1:
            raise SpecificationError(
                f"with_two_tier() supports 1 to {MAX_FACTORS - 1} primary factors, got "
                f"{len(primary)} (the reduced grid has one more dimension than the primary "
                "factors; DESIGN.md §17.2)."
            )
        resolved: list[tuple[str, tuple[str, ...]]] = []
        seen: set[str] = set()
        assigned_all: set[str] = set()
        primary_names = names_of(primary, what="primary", noun="factor")
        for name, selector in zip(primary_names, primary.values(), strict=True):
            if not name.strip():
                raise SpecificationError("Factor names must be non-empty strings.")
            if name in seen:
                raise SpecificationError(f"Duplicated factor name: {name!r}.")
            seen.add(name)
            if isinstance(selector, str):
                raise SpecificationError(
                    f"Factor {name!r} items must be an iterable of item names or a callable, "
                    f"not a single string {selector!r}."
                )
            chosen = self._select(selector)
            if not chosen:
                raise SpecificationError(f"Factor {name!r} must have at least one item.")
            if len(set(chosen)) != len(chosen):
                dup = sorted({i for i in chosen if chosen.count(i) > 1})
                raise SpecificationError(f"Factor {name!r} lists duplicated items: {dup}.")
            resolved.append((name, chosen))
            assigned_all.update(chosen)
        unassigned = [i for i in self.item_names if i not in assigned_all]
        if unassigned:
            raise SpecificationError(f"Items not assigned to any primary factor: {unassigned}.")
        n_primary = len(resolved)
        resolved.extend(self._resolve_specific(specific, seen))
        if len(resolved) > MAX_KERNEL_FACTORS:
            raise SpecificationError(
                f"with_two_tier() supports at most {MAX_KERNEL_FACTORS} factors in total, got "
                f"{len(resolved)}."
            )
        candidate = replace(
            self,
            factors=tuple(resolved),
            correlated_factors=bool(correlated) and n_primary > 1,
            n_primary_factors=n_primary,
        )
        self._check_parameter_names(candidate, "with_two_tier")
        return candidate

    def with_latent(self, dist: LatentSpec) -> Model:
        """Return a single-group model with latent distribution ``dist``."""
        if not isinstance(dist, (Normal, EmpiricalHistogram, DavidianCurve, NormalMixture)):
            raise SpecificationError(f"Unsupported latent distribution {dist!r}.")
        if self.groups is not None:
            raise SpecificationError("This model has groups; set latents with with_groups().")
        if self.is_multidimensional:
            raise SpecificationError(
                "with_latent() is only supported for unidimensional models; configure factor "
                "correlations with with_factors(..., correlated=...) or edit the ParameterTable."
            )
        return replace(self, latent=dist)

    def with_latent_regression(self, covariates: Iterable[str]) -> Model:
        r"""Return a model whose latent trait is regressed on person covariates (DESIGN.md §34).

        .. math::
            \theta_i\sim N\big(\mu+\mathbf x_i^\top\boldsymbol\beta,\ \sigma^2\big)

        (Mislevy, 1985). The latent ``mean`` row becomes the intercept :math:`\mu` and ``var`` the
        residual variance :math:`\sigma^2`; both keep their defaults (fixed at 0 and 1 unless every
        item is Rasch or PCM), which identifies the scale as in mirt
        (``mirt(..., covdata =, formula =)`` with the intercept fixed at 0 and ``COV_11`` at 1).
        Each covariate adds a free row ``beta_<name>`` to the parameter table. Pass the covariate
        values with ``fit(..., covariates=)``; they are used as given (not centered). Factors and
        interactions are not expanded: give dummy and product columns explicitly.

        With :meth:`with_groups`, each group has its own intercept (``mean``) and residual
        variance (``var``), set by its ``Normal`` as without covariates, and the coefficients are
        shared by the groups: each ``beta_<name>`` row has one ``free_id`` in every group. Give a
        group its own coefficients by editing the parameter table (a distinct ``free_id``, or
        ``-1`` for a fresh one, on that group's ``beta_<name>`` rows) and passing it as
        ``fit(..., table=)``. DESIGN.md §34.11.

        With 2 or 3 confirmatory factors (:meth:`with_factors`),
        :math:`\boldsymbol\theta_i\sim N(\boldsymbol\mu+B^\top\mathbf x_i,\ \Sigma)`: the
        ``mean_m`` rows are the intercepts, ``var_m`` and ``cor_ij`` the residual covariance
        :math:`\Sigma`, and each covariate adds one row ``beta_<name>_<m>`` per factor ``m``. Fix a
        row at 0 in the parameter table to leave a covariate out of a factor's regression
        (mirt's per-factor ``formula`` list). DESIGN.md §34.12.

        Supported for unidimensional models and confirmatory models with 2 or 3 factors (not
        bifactor, two-tier or exploratory), with a ``Normal`` latent distribution in every group
        and a product quadrature grid (not ``Quadrature.qmc()`` or ``adaptive_qmc()``).

        Parameters
        ----------
        covariates : iterable of str
            Names of the covariate columns, in order.
        """
        names = tuple(names_of(covariates, what="with_latent_regression()", noun="covariate"))
        if not names:
            raise SpecificationError("with_latent_regression() needs at least one covariate.")
        return replace(self, latent_regression=names)

    def _check_latent_regression(self) -> None:
        """Raise unless the latent regression is supported for this model (DESIGN.md §34)."""
        names = self.latent_regression
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            raise SpecificationError(f"Duplicated latent-regression covariates: {dup}.")
        if self.groups is not None:
            other = sorted({type(d).__name__ for _, d in self.groups if not isinstance(d, Normal)})
            if other:
                raise SpecificationError(
                    f"Latent regression needs a Normal latent distribution in every group, not "
                    f"{other} (DESIGN.md §34)."
                )
        if self.factors is not None and (
            self.is_reduced or self.exploratory or not 2 <= self.n_factors <= 3
        ):
            raise SpecificationError(
                "Latent regression is supported for unidimensional models and confirmatory "
                "models with 2 or 3 factors (not bifactor, two-tier or exploratory models; "
                "DESIGN.md §34.12)."
            )
        if self.latent is not None and not isinstance(self.latent, Normal):
            raise SpecificationError(
                "Latent regression needs a Normal latent distribution, not "
                f"{type(self.latent).__name__} (DESIGN.md §34)."
            )

    @property
    def has_copulas(self) -> bool:
        """Whether testlets were declared with :meth:`with_copula`."""
        return bool(self.copulas)

    def require_no_copulas(self, what: str) -> None:
        """Raise for a model with testlet copulas (``what`` assumes local independence; §40.6)."""
        if self.copulas:
            raise SpecificationError(
                f"{what} is not available for models with testlet copulas (with_copula()) yet: "
                "it assumes local independence (DESIGN.md §40.6)."
            )

    def require_unidimensional_copulas(self, what: str) -> None:
        """Raise for a multidimensional model with testlet copulas (DESIGN.md §40.6)."""
        if self.copulas and self.is_multidimensional:
            raise SpecificationError(
                f"{what} is not available for multidimensional models with testlet copulas "
                "(with_copula() with with_factors(), with_bifactor() or with_two_tier()) yet "
                "(DESIGN.md §40.6)."
            )

    def copula_parameter_names(self) -> tuple[str, ...]:
        """Return the dependence parameter names ``delta_<testlet>`` (DESIGN.md §40.3)."""
        return tuple(f"delta_{name}" for name, _, _ in self.copulas)

    def with_copula(
        self,
        *,
        testlets: Mapping[str, ItemSelector],
        copula: Copula | Mapping[str, Copula] | None = None,
    ) -> Model:
        r"""Return a model with residual dependence inside testlets (DESIGN.md §40).

        Conditional on :math:`\theta`, the items of a testlet are no longer independent: their
        joint distribution is a copula of the cumulative category probabilities
        :math:`F_j(k\mid\theta)` (Braeken, Tuerlinckx & De Boeck, 2007),

        .. math::
            P(\mathbf Y_c\le\mathbf y\mid\theta)
            =C_c\big(F_1(y_1\mid\theta),\dots,F_m(y_m\mid\theta);\delta_c\big).

        The marginal item response functions, and so the meaning of the item parameters, are
        unchanged. Each testlet adds one row ``delta_<testlet>`` to the latent rows of the
        parameter table. sirt's ``rasch.copula2(itemcluster = , copula.type = )`` fits the same
        model for binary items.

        Each group has its own ``delta_<testlet>`` row; give the rows of two groups, or of two
        testlets, the same ``free_id`` in the parameter table to make the dependence equal.

        Can be combined with every latent distribution, with several groups, with
        :meth:`equal_across_items` (also across testlets, and between testlet items and other
        items) and with multidimensional models, where the copula is conditional on the whole
        vector :math:`\boldsymbol\theta`. With :meth:`with_bifactor` or :meth:`with_two_tier`
        the items of a testlet may load on at most one specific factor between them: the
        dimension reduction needs the likelihood given the primary factors to be a product over
        the specific factors, which a testlet across two of them breaks (:meth:`with_factors`
        has no such restriction). A specific factor and a copula on the same items compete for
        the same residual dependence, so the dependence parameter of a testlet that covers most
        of a specific factor is poorly determined. Not supported: latent regression, item
        designs, exploratory models, and estimation with :class:`MHRM` or :class:`SOMALA`.

        Parameters
        ----------
        testlets : mapping of str to iterable of item names or callable
            Testlet names mapped to their items; each needs at least two items and an item may
            be in at most one testlet. Items in no testlet stay locally independent.
        copula : Copula or mapping of str to Copula, optional
            Copula family of every testlet, or of each testlet by name
            (:class:`~flexpyirt.copulas.Frank` by default).

        Raises
        ------
        SpecificationError
            If the model already has testlets, a name is empty or duplicated, a testlet has
            fewer than two items, unknown or repeated items, a nominal item with more than two
            categories or too many joint response cells, an item is in two testlets, a testlet
            has items on two specific factors of a bifactor or two-tier model, or the model
            structure is not supported.
        IdentificationError
            If one testlet holds every item.
        """
        if self.copulas:
            raise SpecificationError(
                "This model already has testlets; declare all of them in one with_copula() call."
            )
        if not testlets:
            raise SpecificationError("with_copula() needs at least one testlet.")
        names = names_of(testlets, what="with_copula()", noun="testlet")
        if isinstance(copula, Mapping):
            family_names = names_of(copula, what="copula", noun="testlet")
            families = dict(zip(family_names, copula.values(), strict=True))
            if set(families) != set(names):
                raise SpecificationError(
                    f"copula must name every testlet exactly; got {sorted(families)} for "
                    f"testlets {sorted(names)}."
                )
        else:
            families = dict.fromkeys(names, Frank() if copula is None else copula)
        resolved: list[tuple[str, tuple[str, ...], Copula]] = []
        for name, selector in zip(names, testlets.values(), strict=True):
            if isinstance(selector, str):
                raise SpecificationError(
                    f"Testlet {name!r} items must be an iterable of item names or a callable, "
                    f"not a single string {selector!r}."
                )
            resolved.append((name, self._select(selector), families[name]))
        return replace(self, copulas=tuple(resolved))

    def _check_copulas(self) -> None:
        """Raise unless the testlets are valid and supported for this model (DESIGN.md §40.3)."""
        from flexpyirt._copula import MAX_CELLS

        owner: dict[str, str] = {}
        n_categories = {name: m.kernel.n_categories for name, m in self.items}
        seen: set[str] = set()
        for name, members, family in self.copulas:
            if not name.strip():
                raise SpecificationError("Testlet names must be non-empty strings.")
            if name in seen:
                raise SpecificationError(f"Duplicated testlet name: {name!r}.")
            seen.add(name)
            if not isinstance(family, Copula):
                raise SpecificationError(
                    f"Testlet {name!r} needs a copula from flexpyirt.copulas, got {family!r}."
                )
            unknown = [i for i in members if i not in n_categories]
            if unknown:
                raise SpecificationError(f"Testlet {name!r} lists unknown items: {unknown}.")
            if len(set(members)) != len(members):
                dup = sorted({i for i in members if members.count(i) > 1})
                raise SpecificationError(f"Testlet {name!r} lists duplicated items: {dup}.")
            if len(members) < 2:
                raise SpecificationError(
                    f"Testlet {name!r} needs at least two items, got {len(members)}."
                )
            for item in members:
                if item in owner:
                    raise SpecificationError(
                        f"Item {item!r} is in testlets {owner[item]!r} and {name!r}; an item "
                        "belongs to at most one testlet."
                    )
                owner[item] = name
            kernels = dict(self.items)
            unordered = [
                i
                for i in members
                if isinstance(kernels[i].kernel, NominalKernel) and n_categories[i] > 2
            ]
            if unordered:
                raise SpecificationError(
                    f"Testlet {name!r} has nominal items {unordered}: the copula is applied to "
                    "cumulative category probabilities, which need ordered categories "
                    "(DESIGN.md §40.1)."
                )
            n_cells = math.prod(n_categories[i] for i in members)
            if n_cells > MAX_CELLS:
                raise SpecificationError(
                    f"Testlet {name!r} has {n_cells} joint response cells; the limit is "
                    f"{MAX_CELLS} (DESIGN.md §40.4)."
                )
            if self.is_reduced:
                assert self.factors is not None
                specific = [
                    factor
                    for factor, assigned in self.factors[self.n_primary :]
                    if set(assigned) & set(members)
                ]
                if len(specific) > 1:
                    raise SpecificationError(
                        f"Testlet {name!r} has items on the specific factors {specific}: with "
                        "a bifactor or two-tier dimension reduction a testlet must lie within "
                        "one specific factor (its joint probability would not factor over the "
                        "specific factors; DESIGN.md §40.3). Use with_factors() for such a "
                        "model."
                    )
            if len(members) == len(self.items):
                raise IdentificationError(
                    f"Testlet {name!r} holds every item: residual dependence and the latent "
                    "trait cannot be separated (DESIGN.md §40.5)."
                )
        unsupported = [
            (self.has_latent_regression, "latent regression"),
            (self.has_item_design, "item designs"),
        ]
        for present, what in unsupported:
            if present:
                raise SpecificationError(
                    f"with_copula() does not support {what} yet (DESIGN.md §40.3)."
                )

    @property
    def has_item_design(self) -> bool:
        """Whether an item design was declared with :meth:`with_item_design`."""
        return bool(self.item_design)

    @property
    def design_params(self) -> tuple[str, ...]:
        """The item parameters given by the item design, in order of first appearance."""
        return tuple(dict.fromkeys(param for _, param, _ in self.item_design))

    def with_item_design(self, design: pd.DataFrame, *, param: str | None = None) -> Model:
        r"""Return a model whose item parameters are linear functions of item features.

        .. math:: \xi_{j,p}=\sum_k q_{(j,p),k}\beta_k

        for every structured item parameter :math:`(j, p)` in ``design``: the linear logistic
        test model for Rasch intercepts (Fischer, 1973), its 2PL form (Embretson, 1999), and the
        linear partial credit model for the category intercepts of PCM / GPCM / GRM items
        (Fischer & Ponocny, 1994). The coefficients :math:`\boldsymbol\beta` are estimated;
        parameters not in ``design`` keep their own value. Add a column of ones for an
        intercept. With the default latent distribution (mean 0; variance free for Rasch / PCM
        items, else 1) the coefficients are identified when :math:`\mathbf Q` has full column
        rank. DESIGN.md §39.

        Supported for single-group unidimensional models.

        Parameters
        ----------
        design : DataFrame
            :math:`\mathbf Q`: one column per feature, finite numbers, and one row per structured
            parameter. With a plain index (item names) every row gives the parameter ``param`` of
            that item. With a two-level index ``(item, param)`` each row names its parameter, so
            one design can structure several parameters of an item (the thresholds ``d1``,
            ``d2``, ... of a polytomous item, or a slope and an intercept).
        param : str, optional
            The item parameter for a plain index (``"d"`` when omitted). Must be omitted for a
            two-level index.
        """
        if not isinstance(design, pd.DataFrame):
            raise SpecificationError(
                "design must be a DataFrame (index: items or (item, param); columns: features)."
            )
        if design.empty:
            raise SpecificationError("design needs at least one item and one feature.")
        features = tuple(names_of(design.columns, what="design columns", noun="feature"))
        values = to_float_array(design, what="design", columns=[f"Feature {f!r}" for f in features])
        if isinstance(design.index, pd.MultiIndex):
            if design.index.nlevels != 2:
                raise SpecificationError(
                    "A design with a MultiIndex needs exactly two levels: (item, param)."
                )
            if param is not None:
                raise SpecificationError(
                    "param= is only for a design indexed by item; a (item, param) index names "
                    "the parameter of each row."
                )
            items = names_of(design.index.get_level_values(0), what="design index", noun="item")
            params = design.index.get_level_values(1)
            keys = [(item, str(p)) for item, p in zip(items, params, strict=True)]
        else:
            name = "d" if param is None else str(param)
            items = names_of(design.index, what="design index", noun="item")
            keys = [(item, name) for item in items]
        rows = tuple(
            (item, p, tuple(float(v) for v in row))
            for (item, p), row in zip(keys, values, strict=True)
        )
        return replace(self, item_design=rows, design_features=features)

    def _check_item_design(self) -> None:
        """Raise unless the item design is valid for this model (DESIGN.md §39)."""
        keys = [(item, param) for item, param, _ in self.item_design]
        dup = sorted({k for k in keys if keys.count(k) > 1})
        if dup:
            raise SpecificationError(f"Parameters listed twice in the item design: {dup}.")
        lookup = dict(self.items)
        unknown = sorted({item for item, _ in keys if item not in lookup})
        if unknown:
            raise SpecificationError(f"The item design lists unknown items {unknown}.")
        width = len(self.design_features)
        if width == 0 or any(len(v) != width for _, _, v in self.item_design):
            raise SpecificationError("Every row of the item design needs one value per feature.")
        if any(not math.isfinite(x) for _, _, v in self.item_design for x in v):
            raise SpecificationError("The item design must be finite.")
        for item, param in keys:
            names = self.item_kernel(lookup[item]).param_names
            if param not in names:
                raise SpecificationError(
                    f"Item {item!r} has no parameter {param!r} (it has {list(names)})."
                )
        if self.latent_regression:
            raise SpecificationError(
                "An item design cannot be combined with a latent regression yet (DESIGN.md §39)."
            )

    def with_groups(
        self, groups: Mapping[str, LatentSpec] | None = None, /, **latents: LatentSpec
    ) -> Model:
        """Return a multiple-group model; keyword order defines the groups, the first is reference.

        The groups are given either as keywords or as one positional mapping (insertion order),
        which suits many groups and labels that are not Python identifiers (DESIGN.md §26):
        ``with_groups({"ref": Normal.standard()} | {s: Normal.free() for s in schools})``.
        A key that is not a ``str`` names the group ``str(key)`` (``1`` is the group ``"1"``), as
        the labels in ``group=`` do; two keys with the same name, such as ``1`` and ``"1"``, raise
        :class:`~flexpyirt.errors.SpecificationError` (§15.57).

        Every group uses the same latent family: ``Normal``, ``EmpiricalHistogram``,
        :class:`~flexpyirt.DavidianCurve` (same ``degree``) or :class:`~flexpyirt.NormalMixture`
        (same ``n_components``); mixing them raises :class:`~flexpyirt.errors.SpecificationError`
        (DESIGN.md §4.4, §27). In a Davidian model, a group that should stay normal gets its
        ``phi_*`` rows fixed at 0 in the parameter table (a Davidian curve with all angles 0 is the
        normal density).

        Examples
        --------
        ``with_groups(ref=Normal.standard(), focal=Normal.free())``
        ``with_groups(ref=EmpiricalHistogram(), focal=EmpiricalHistogram())``

        With :meth:`with_factors` (in either order), each group's ``Normal`` applies to every
        factor: ``Normal.free()`` frees all of that group's factor means and variances, and the
        factor correlations follow ``with_factors(correlated=...)`` in every group (§15.43).
        """
        if groups is not None:
            if latents:
                raise SpecificationError(
                    "with_groups() takes the groups as one mapping or keywords, not both."
                )
            if not isinstance(groups, Mapping):
                raise SpecificationError("with_groups() expects a mapping of group name to latent.")
            names = names_of(groups, what="with_groups()", noun="group")
            latents = dict(zip(names, groups.values(), strict=True))
        if len(latents) < 2:
            raise SpecificationError("with_groups() needs at least two groups.")
        for name, dist in latents.items():
            if not isinstance(dist, (Normal, EmpiricalHistogram, DavidianCurve, NormalMixture)):
                raise SpecificationError(f"Unsupported latent distribution for group {name!r}.")
        kinds = {type(dist) for dist in latents.values()}
        if self.is_multidimensional and kinds != {Normal}:
            raise SpecificationError(
                "EmpiricalHistogram, DavidianCurve and NormalMixture are only supported for "
                "unidimensional models."
            )
        _check_group_latent_family(tuple(latents.items()))
        if self.latent is not None:
            raise SpecificationError("Use with_groups() instead of with_latent() for groups.")
        return replace(self, groups=tuple(latents.items()))

    def equal_across_groups(
        self, *, items: ItemSelector, params: Iterable[str] | None = None
    ) -> Model:
        """Return a model whose ``params`` (default: all) of ``items`` are equal across groups.

        These are the anchor items that link the groups' scales (DESIGN.md §4.5, §14.1).
        """
        chosen = self._select(items)
        if not chosen:
            raise SpecificationError("equal_across_groups() selected no items.")
        param_tuple = None if params is None else tuple(params)
        if param_tuple is not None:
            lookup = dict(self.items)
            for item in chosen:
                bad = [
                    p for p in param_tuple if p not in self.item_kernel(lookup[item]).param_names
                ]
                if bad:
                    raise SpecificationError(f"Item {item!r} has no parameters {bad}.")
        return replace(self, equal=(*self.equal, (chosen, param_tuple)))

    def equal_across_items(self, *, items: ItemSelector, params: Iterable[str]) -> Model:
        r"""Return a model where each of ``params`` is one common parameter for ``items``.

        For example ``equal_across_items(items=None, params=["a"])`` gives every item the same
        slope (a "1PL" with the latent variance fixed). The constraint applies within each group
        (as mirt's ``CONSTRAIN``); combine it with :meth:`equal_across_groups` to share across
        groups too. Fixed parameters are not affected. The M-step solves the items connected by
        such constraints jointly (DESIGN.md §4.3, §16.1).

        Parameters
        ----------
        items : iterable of str or callable, or None
            At least two items (``None`` selects every item).
        params : iterable of str
            Internal parameter names (e.g. ``"a"``, ``"a1"``, ``"d"``, ``"d1"``, ``"g"``) that every
            selected item has. Each name is one separate common parameter.
        """
        chosen = self._select(items)
        if len(chosen) < 2:
            raise SpecificationError("equal_across_items() needs at least two items.")
        if isinstance(params, str):
            raise SpecificationError("params must be an iterable of parameter names, not a str.")
        param_tuple = tuple(dict.fromkeys(str(p) for p in params))
        if not param_tuple:
            raise SpecificationError("equal_across_items() needs at least one parameter.")
        lookup = dict(self.items)
        for item in chosen:
            bad = [p for p in param_tuple if p not in self.item_kernel(lookup[item]).param_names]
            if bad:
                raise SpecificationError(f"Item {item!r} has no parameters {bad}.")
        return replace(self, equal_items=(*self.equal_items, (chosen, param_tuple)))

    def prior(
        self,
        *,
        param: str,
        dist: ItemPrior,
        items: ItemSelector = None,
    ) -> Model:
        """Return a model with prior ``dist`` attached to ``param`` of the selected items.

        The prior is evaluated on the natural parameter scale without a Jacobian term
        (DESIGN.md §4.7). In a multiple-group model it applies to every group; a parameter shared
        across groups (same ``free_id``) is counted once, and a fixed parameter ignores its prior.
        Priors on latent-distribution parameters (``"mean"``, ``"var"``, ``"mean_*"``,
        ``"var_*"``, ``"cor_*"``, ``"phi_*"``, ``"rmean_*"``, ``"rvar_*"``, ``"logit_*"``) are not
        set here; use :meth:`latent_prior`.

        Parameters
        ----------
        param : str
            Internal item parameter name (e.g. ``"a"``, ``"a1"``, ``"d"``, ``"g"``, ``"u"``,
            ``"d1"``).
        dist : NormalPrior, LogNormalPrior, BetaPrior, or LogitNormalPrior
            Prior distribution on the natural parameter scale.
        items : iterable of str or callable, optional
            Items to attach the prior to (default: every item in the model).
        """
        if not isinstance(dist, PRIOR_TYPES):
            raise SpecificationError(
                f"Unsupported prior distribution {dist!r}; "
                "use NormalPrior, LogNormalPrior, BetaPrior or LogitNormalPrior."
            )
        latent_prefixes = ("mean_", "var_", "cor_", "phi_", "rmean_", "rvar_", "logit_")
        if param in ("mean", "var") or param.startswith(latent_prefixes):
            raise SpecificationError(
                f"prior() is for item parameters, not {param!r}; use latent_prior() for the mean "
                "and variance of a group's latent distribution."
            )
        chosen = self._select(items)
        if not chosen:
            raise SpecificationError("prior() selected no items.")
        lookup = dict(self.items)
        for item in chosen:
            params = self.item_kernel(lookup[item]).param_names
            if param not in params:
                raise SpecificationError(
                    f"Item {item!r} ({lookup[item].name}) has no parameter {param!r}; "
                    f"available: {list(params)}."
                )
        new = {(i, p): d for i, p, d in self.priors}
        for item in chosen:
            new[(item, param)] = dist
        return replace(self, priors=tuple((i, p, d) for (i, p), d in new.items()))

    def latent_prior(
        self,
        *,
        mean: NormalPrior | Mapping[str, NormalPrior] | None = None,
        covariance: InverseWishartPrior | None = None,
        groups: Iterable[str] | None = None,
    ) -> Model:
        r"""Return a model with priors on the groups' latent means and variances (DESIGN.md §53).

        The mean and the variance have independent priors, and either may be left out (that side is
        then estimated by maximum likelihood):

        .. math::
            \mu_{gm}\sim N(m_m,s_m^2),\qquad \sigma_g^2\sim\mathcal{IW}(\nu_0,\Lambda_0).

        :func:`~flexpyirt.fit` then finds the joint posterior mode (MAP) of
        :math:`(\mu_g,\sigma_g^2)` and the item parameters, as for :meth:`prior`. The priors steady
        the estimates of small groups. A prior on the mean also pulls the group differences towards
        its center: when these are what you study, leave ``mean`` out or vary its strength.

        A parameter that is not estimated ignores its prior, so a reference group fixed at
        :math:`N(0,1)` is unaffected. A parameter that groups share (same ``free_id``) needs the
        same prior in all of them, and it is counted once. Needs ``Normal`` latent distributions;
        not available with bifactor, two-tier or exploratory models, latent regression, item
        designs or testlet copulas. ``covariance`` needs a unidimensional model.

        Parameters
        ----------
        mean : NormalPrior or mapping of factor name to NormalPrior, optional
            Prior of the latent mean; one ``NormalPrior`` applies to every factor.
        covariance : InverseWishartPrior, optional
            Prior of the latent variance, e.g. ``InverseWishartPrior.from_mode(1.0, weight=5.0)``.
        groups : iterable of str, optional
            Groups the priors apply to (default: every group). Repeated calls set different priors
            for different groups; a later call replaces only what it gives.

        Examples
        --------
        >>> model = (
        ...     Model.uniform(TwoPL(), items=items)
        ...     .with_groups(ref=Normal.standard(), focal=Normal.free())
        ...     .equal_across_groups()
        ...     .latent_prior(
        ...         mean=NormalPrior(0.0, 1.0),
        ...         covariance=InverseWishartPrior.from_mode(1.0, weight=5.0),
        ...     )
        ... )
        """
        if mean is None and covariance is None:
            raise SpecificationError("latent_prior() needs mean=, covariance= or both.")
        entries: list[tuple[str, Prior]] = []
        if isinstance(mean, Mapping):
            names = names_of(mean, what="mean=", noun="factor")
            unknown = [n for n in names if n not in self.factor_names]
            if unknown or not names or not self.is_multidimensional:
                raise SpecificationError(
                    f"latent_prior(mean=) names unknown factors {unknown}; the model's factors are "
                    f"{list(self.factor_names) if self.is_multidimensional else []}. Pass one "
                    "NormalPrior for every factor, or call with_factors() first."
                )
            entries.extend(
                (f"mean_{self.factor_names.index(name) + 1}", dist)
                for name, dist in zip(names, mean.values(), strict=True)
            )
        elif mean is not None:
            entries.append(("mean", mean))
        for _, mean_prior in entries:
            if not isinstance(mean_prior, NormalPrior):
                raise SpecificationError(
                    f"The prior of a latent mean must be a NormalPrior, got {mean_prior!r}."
                )
        if covariance is not None:
            if not isinstance(covariance, InverseWishartPrior):
                raise SpecificationError(
                    "The prior of a latent variance must be an InverseWishartPrior, got "
                    f"{covariance!r}."
                )
            entries.append(("covariance", covariance))
        chosen: list[str | None] = [None]
        if groups is not None:
            if isinstance(groups, str):
                raise SpecificationError(
                    f"groups must be an iterable of group names, not a str; use [{groups!r}]."
                )
            chosen = list(names_of(groups, what="groups=", noun="group"))
            if not chosen:
                raise SpecificationError("latent_prior() selected no groups.")
        added = tuple((g, param, dist) for g in chosen for param, dist in entries)
        return replace(self, latent_priors=(*self.latent_priors, *added))

    def latent_priors_of(self, group: str) -> dict[str, Prior]:
        """Return the priors of ``group`` by table row (``mean``, ``mean_1``, ``var``)."""
        n_factors = self.n_factors
        out: dict[str, Prior] = {}
        for name, param, dist in self.latent_priors:
            if name is not None and name != group:
                continue
            if param == "covariance":
                out["var"] = dist
            elif param == "mean" and self.is_multidimensional:
                out.update({f"mean_{m}": dist for m in range(1, n_factors + 1)})
            else:
                out[param] = dist
        return out

    def latent_prior_obstacle(self) -> str | None:
        """Return why this model cannot have latent-distribution priors, or ``None`` (§53)."""
        reasons = (
            (self.exploratory, "exploratory models"),
            (self.is_reduced, "bifactor and two-tier models"),
            (self.has_latent_regression, "a latent regression"),
            (self.has_item_design, "an item design"),
            (self.has_copulas, "testlet copulas"),
            (
                self.is_empirical_histogram or self.is_davidian or self.is_mixture,
                "latent distributions other than Normal",
            ),
        )
        return next((what for holds, what in reasons if holds), None)

    def _check_latent_priors(self) -> None:
        """Raise unless the latent-distribution priors are supported (DESIGN.md §53)."""
        obstacle = self.latent_prior_obstacle()
        if obstacle is not None:
            raise SpecificationError(
                f"latent_prior() is not supported with {obstacle} (DESIGN.md §53)."
            )
        groups = [g for g, _ in self.resolved_groups()]
        unknown = sorted({g for g, _, _ in self.latent_priors if g is not None} - set(groups))
        if unknown:
            raise SpecificationError(
                f"latent_prior() names unknown groups {unknown}; the model's groups are {groups}. "
                "Call with_groups() before latent_prior(groups=...)."
            )
        if self.is_multidimensional and any(p == "covariance" for _, p, _ in self.latent_priors):
            raise SpecificationError(
                "latent_prior(covariance=) is supported for unidimensional models only so far; "
                "with factors, only mean= is available (DESIGN.md §53)."
            )

    def parameter_table(
        self, data: Any, *, group: Any = None, item_names: Iterable[str] | None = None
    ) -> pd.DataFrame:
        """Return the default parameter table (DESIGN.md §5.1) for ``data``.

        Edit ``value``, ``free``, ``lower``, ``upper``, ``prior`` or ``free_id`` and pass it back
        with ``fit(..., table=edited)``.
        """
        from flexpyirt._compile import prepare

        return prepare(
            self,
            data,
            group=group,
            item_names=None if item_names is None else list(item_names),
            table=None,
            require_covariates=False,
        ).table


def _check_group_latent_family(groups: tuple[tuple[str, LatentSpec], ...]) -> None:
    """Raise unless every group uses one latent family (and one degree / size; DESIGN.md §27)."""
    kinds = {type(dist) for _, dist in groups}
    if len(kinds) > 1:
        names = ", ".join(sorted(k.__name__ for k in kinds))
        hint = (
            " To keep a group normal in a Davidian model, use DavidianCurve for every group and "
            "fix that group's phi_* rows at 0 in the parameter table (DESIGN.md §27)."
            if DavidianCurve in kinds
            else ""
        )
        raise SpecificationError(
            f"Every group must use the same latent distribution family; got {names}.{hint}"
        )
    sizes = {
        dist.degree if isinstance(dist, DavidianCurve) else dist.n_components
        for _, dist in groups
        if isinstance(dist, (DavidianCurve, NormalMixture))
    }
    if len(sizes) > 1:
        what = "degree" if DavidianCurve in kinds else "n_components"
        raise SpecificationError(f"Every group must use the same {what}; got {sorted(sizes)}.")
