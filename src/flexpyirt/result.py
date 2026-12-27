"""Estimation result (Result layer, DESIGN.md §2 ④)."""

from __future__ import annotations

import html
import os
import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from typing import TYPE_CHECKING, Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax import Array

from flexpyirt import (
    _core,
    _information,
    _itemfit,
    _local_dependence,
    _m2,
    _personfit,
    _scoring,
)
from flexpyirt._compile import (
    LATENT_ITEM,
    coerce_covariates,
    coerce_groups,
    coerce_responses,
    compile_problem,
    eh_param_count,
)
from flexpyirt._criteria import information_criteria
from flexpyirt._json import dump_fit_result, load_fit_result
from flexpyirt._precision import check_precision, float_dtype, full_precision
from flexpyirt._progress import ProgressLine, check_progress, progress_line
from flexpyirt.errors import FlexpyirtWarning, SpecificationError
from flexpyirt.items import ItemKernel, irt_dependency_indices, irt_names, irt_thresholds
from flexpyirt.latent import (
    davidian_param_names,
    eh_moments,
    mixture_components,
    mixture_param_names,
)
from flexpyirt.method import BAEM, MHRM, SOMALA
from flexpyirt.quadrature import MAX_FACTORS, Quadrature

if TYPE_CHECKING:
    from flexpyirt._dif import DIFScheme, DIFTest, PAdjust
    from flexpyirt._exploratory import Loadings
    from flexpyirt.bootstrap import BootstrapResult
    from flexpyirt.dimensionality import JSIMethod, JSIResult, LocalDependenceResult
    from flexpyirt.model import Model

__all__ = ["FitResult"]

_JSI_APPROXIMATION_MIN_ITEMS = 10
"""Below this many items ``jsi(method="newton" | "one_step")`` warns (DESIGN.md §16.17)."""

ScoreMethod = Literal["EAP", "MAP", "ML", "WLE", "PV", "EAPsum"]
_SCORE_METHODS: tuple[str, ...] = ("EAP", "MAP", "ML", "WLE", "PV", "EAPsum")

_eap = jax.jit(_core.eap)
_map = jax.jit(_scoring.map_scores, static_argnames=("n_grid", "n_steep_items", "multimodal"))
_ml = jax.jit(_scoring.ml_scores, static_argnames=("n_grid", "n_steep_items", "multimodal"))
_wle = jax.jit(_scoring.wle_scores, static_argnames=("n_grid", "n_steep_items", "multimodal"))
_pv = jax.jit(_scoring.plausible_values, static_argnames=("n_draws",))
_pattern_loglik = jax.jit(_core.pattern_loglik)
_summed_score_eap = jax.jit(_information.summed_score_eap)
_summed_score_eap_by_pattern = jax.jit(_information.summed_score_eap_by_pattern)
_person_statistics = jax.jit(_personfit.pattern_statistics, static_argnames=("correction",))

PersonFitStatistic = Literal["lz", "lz_star", "infit", "outfit"]
_PERSON_FIT_STATISTICS: tuple[str, ...] = ("lz", "lz_star", "infit", "outfit")
ItemFitStatistic = Literal["s_x2", "infit", "outfit"]
_ITEM_FIT_STATISTICS: tuple[str, ...] = ("s_x2", "infit", "outfit")
_RESIDUAL_FIT_METHODS: tuple[str, ...] = ("EAP", "MAP", "ML", "WLE")
_LZ_STAR_CORRECTION = {
    "ML": _personfit.CORRECTION_ML,
    "MAP": _personfit.CORRECTION_MAP,
    "WLE": _personfit.CORRECTION_WLE,
}


def _is_prng_key(key: Any) -> bool:
    """Return True iff ``key`` is a JAX PRNG key (``jax.random.key`` or ``PRNGKey``)."""
    if not isinstance(key, jax.Array):
        return False
    if jnp.issubdtype(key.dtype, jax.dtypes.prng_key):
        return key.ndim == 0
    return bool(key.dtype == jnp.uint32 and key.shape == (2,))


@jax.jit
def _mixture_val_and_jac(params: Array) -> tuple[Array, Array]:
    """Standardized mixture components ``(pi, means, variances)`` stacked, and their Jacobian."""

    def fn(p: Array) -> Array:
        return jnp.concatenate(mixture_components(p))

    return fn(params), jax.jacfwd(fn)(params)


def _mixture_derived(
    names: Sequence[str], est: np.ndarray, fids: np.ndarray, vcov: np.ndarray | None
) -> dict[str, float]:
    r"""Standardized components of a fitted ``NormalMixture`` with delta-method SEs (§16.7).

    Returns ``pi_c``, ``mean_c``, ``var_c`` (:math:`c=1,\dots,k`) and their ``*_se`` from
    :math:`J\Sigma J^\top` restricted to the free latent parameters (Jacobian by JAX forward-mode
    autodiff; Oehlert, 1992). SEs are NaN without ``vcov``.
    """
    k = (len(names) + 1) // 3
    vals, jac = _mixture_val_and_jac(jnp.asarray(est, dtype=float))
    vals_np = np.asarray(vals, dtype=float)
    jac_np = np.asarray(jac, dtype=float)
    free = fids >= 0
    ses = np.full(vals_np.shape, np.nan)
    if vcov is not None and free.any():
        j_free = jac_np[:, free]
        v_free = vcov[np.ix_(fids[free], fids[free])]
        ses = np.sqrt(np.clip(np.diag(j_free @ v_free @ j_free.T), 0.0, None))
    out: dict[str, float] = {}
    for block, label in enumerate(("pi", "mean", "var")):
        for c in range(k):
            out[f"{label}_{c + 1}"] = float(vals_np[block * k + c])
            out[f"{label}_{c + 1}_se"] = float(ses[block * k + c])
    return out


@cache
def _irt_val_and_jac(kernel: ItemKernel) -> Callable[[Array], tuple[Array, Array]]:
    """Return a jitted ``(irt_thresholds, jacfwd(irt_thresholds))`` pair for ``kernel``."""

    def thresholds(params: Array) -> Array:
        return irt_thresholds(kernel, params)

    jac_fn = jax.jacfwd(thresholds)

    @jax.jit
    def fn(params: Array) -> tuple[Array, Array]:
        return thresholds(params), jac_fn(params)

    return fn


def _delta_irt_thresholds(
    kernel: ItemKernel,
    xi: np.ndarray,
    fids: np.ndarray,
    vcov: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Compute display IRT thresholds and delta-method SEs for one item (DESIGN.md §7).

    For display transformation :math:`g(\xi)` with Jacobian :math:`J = \partial g / \partial\xi`
    computed via JAX forward-mode automatic differentiation, the asymptotic variance of each
    threshold is

    .. math::
        \operatorname{Var}\big(g_m(\hat\xi)\big) \approx J_m\,\Sigma_\xi\,J_m^\top,

    restricted to the free parameters entering :math:`g_m` (fixed parameters contribute zero
    variance; if no parameter entering :math:`g_m` is free, or ``vcov`` is ``None``, the SE is
    NaN). Casella & Berger (2002); Oehlert (1992).
    """
    vals_j, jac_j = _irt_val_and_jac(kernel)(jnp.asarray(xi, dtype=float))
    b_vals = np.asarray(vals_j, dtype=float)
    jac = np.asarray(jac_j, dtype=float)
    b_ses = np.full(b_vals.shape, np.nan, dtype=float)
    if vcov is None:
        return b_vals, b_ses
    for m, deps in enumerate(irt_dependency_indices(kernel)):
        active = [p for p in deps if fids[p] >= 0]
        if not active:
            continue
        active_fids = [int(fids[p]) for p in active]
        j_m = jac[m, active]
        v_m = vcov[np.ix_(active_fids, active_fids)]
        var_m = float(j_m @ v_m @ j_m)
        b_ses[m] = np.nan if np.isnan(var_m) else float(np.sqrt(max(var_m, 0.0)))
    return b_vals, b_ses


_PRIORS_IC_NOTE = (
    "Note: Priors are active (MAP); AIC and BIC use the marginal log-likelihood evaluated at the "
    "MAP estimate rather than the MLE."
)

_HTML_STYLE = """<style>
.flexpyirt-result {
  font-family: system-ui, -apple-system, sans-serif;
  font-size: 13px;
  line-height: 1.45;
  margin: 0.5em 0;
}
.flexpyirt-result h4 {
  margin: 0.8em 0 0.35em 0;
  font-size: 13px;
  font-weight: 600;
}
.flexpyirt-result .flexpyirt-header {
  font-size: 15px;
  font-weight: 600;
  margin-bottom: 0.5em;
}
.flexpyirt-result .flexpyirt-meta {
  border-collapse: collapse;
  margin-bottom: 0.6em;
}
.flexpyirt-result .flexpyirt-meta th {
  text-align: left;
  font-weight: 600;
  padding: 2px 12px 2px 0;
  opacity: 0.8;
  white-space: nowrap;
}
.flexpyirt-result .flexpyirt-meta td {
  text-align: left;
  padding: 2px 16px 2px 0;
}
.flexpyirt-result .flexpyirt-note {
  margin: 0.4em 0 0.6em 0;
  padding: 6px 10px;
  border-left: 3px solid #d29922;
  background: rgba(210, 153, 34, 0.12);
  font-size: 12px;
}
.flexpyirt-result .flexpyirt-table-wrap {
  overflow-x: auto;
  max-height: 420px;
  margin-bottom: 0.6em;
}
.flexpyirt-result table.flexpyirt-table {
  border-collapse: collapse;
  font-variant-numeric: tabular-nums;
}
.flexpyirt-result table.flexpyirt-table th,
.flexpyirt-result table.flexpyirt-table td {
  padding: 3px 8px;
  border-bottom: 1px solid rgba(127, 127, 127, 0.25);
  white-space: nowrap;
}
.flexpyirt-result table.flexpyirt-table th {
  background: rgba(127, 127, 127, 0.10);
  font-weight: 600;
  text-align: right;
}
.flexpyirt-result table.flexpyirt-table th.text,
.flexpyirt-result table.flexpyirt-table td.text {
  text-align: left;
}
.flexpyirt-result table.flexpyirt-table td.num {
  text-align: right;
}
.flexpyirt-result table.flexpyirt-table td.na {
  text-align: right;
  opacity: 0.55;
}
</style>"""


def _check_statistics(
    statistics: Sequence[str] | str, allowed: tuple[str, ...], what: str
) -> tuple[str, ...]:
    """Validate a ``statistics=`` argument; a single string counts as one statistic."""
    stats = (statistics,) if isinstance(statistics, str) else tuple(statistics)
    if not stats:
        raise SpecificationError(f"{what}: statistics must name at least one of {allowed}.")
    unknown = [s for s in stats if s not in allowed]
    if unknown:
        raise SpecificationError(f"{what}: unknown statistics {unknown!r}; use any of {allowed}.")
    return stats


def _frame_to_html_table(df: pd.DataFrame, *, digits: int = 4) -> str:
    """Render a DataFrame as an escaped plain HTML table with tabular numeric formatting."""
    is_num = [pd.api.types.is_numeric_dtype(df[col].dtype) for col in df.columns]
    head_cells = [
        f'<th class="{"num" if num else "text"}">{html.escape(str(col))}</th>'
        for col, num in zip(df.columns, is_num, strict=True)
    ]
    body_rows: list[str] = []
    for row in df.itertuples(index=False, name=None):
        cells: list[str] = []
        for val, num in zip(row, is_num, strict=True):
            if num:
                fval = float(val)
                if np.isnan(fval):
                    cells.append('<td class="na">NaN</td>')
                else:
                    cells.append(f'<td class="num">{fval:.{digits}f}</td>')
            else:
                cells.append(f'<td class="text">{html.escape(str(val))}</td>')
        body_rows.append(f"<tr>{''.join(cells)}</tr>")
    return (
        '<div class="flexpyirt-table-wrap"><table class="flexpyirt-table">'
        f"<thead><tr>{''.join(head_cells)}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div>"
    )


def _format_fit_value(value: float, digits: int) -> str:
    """Format a log-likelihood; a stochastic fit with ``loglik=None`` leaves it unevaluated."""
    return "not evaluated" if np.isnan(value) else f"{value:.{digits}f}"


@dataclass(frozen=True)
class FitResult:
    r"""Result of :func:`flexpyirt.fit`.

    Attributes
    ----------
    parameters : DataFrame
        The parameter table (DESIGN.md §5.1) with ``estimate`` and ``se`` columns added.
    loglik : float
        Marginal log-likelihood at the estimates (likelihood only, excluding priors).
    log_posterior : float
        Log posterior (marginal log-likelihood plus sum of free-parameter log priors) at the
        estimates; equals ``loglik`` when no priors are active (DESIGN.md §4.7).
    converged : bool
        Whether the EM convergence criterion was met.
    n_iter : int
        Number of accepted EM (or SQUAREM / Anderson) iterations.
    n_em_evaluations : int
        Total number of EM map evaluations (E-step + M-step). Equal to ``n_iter`` for plain EM,
        2 or 3 per accepted iterate for SQUAREM, and one per iteration for Anderson acceleration.
    n_safeguards : int
        Number of SQUAREM iterations on which the monotonicity/feasibility safeguard fired, or of
        restarts of Anderson acceleration (0 for plain EM).
    history : DataFrame
        Columns ``iter``, ``loglik`` (at the parameters entering the iteration),
        ``log_posterior`` (at the parameters entering the iteration; equals ``loglik`` without
        priors and is non-decreasing across iterations), ``max_change``, ``em_evaluations``
        (cumulative EM map evaluations through the iteration), and ``safeguard`` (whether the
        SQUAREM safeguard fired, or Anderson acceleration restarted, on that iteration).
    vcov : ndarray or None
        Covariance matrix of the free parameters in ``free_id`` order (``None`` if ``se=None``).
    se_method : str or None
        How ``vcov`` was computed.
    n_obs : int
        Number of respondents (with ``weights=``, the rows with a positive weight).
    n_warmup_iter : int
        Number of iterations of the ``float32`` warmup of ``BAEM(warmup_dtype="float32")``
        (0 without warmup). They are not counted in ``n_iter``, ``n_em_evaluations`` or
        ``history``, which describe the ``float64`` stage that produced the estimates.
    dtype : {"float64", "float32"}
        Floating-point precision of the fit: ``"float64"`` when JAX ran with
        ``jax_enable_x64``, else ``"float32"`` (DESIGN.md §44).

    Notes
    -----
    A fit with sampling weights (``fit(..., weights=...)``) keeps the sum of the weights
    :math:`W=\sum_i w_i`; BIC then uses :math:`\log W` in place of :math:`\log N` (as mirt does
    with ``survey.weights``; DESIGN.md §17.4), and the data-based diagnostics (``item_fit``,
    ``m2``, ``local_dependence``, ``jsi``, ``dif``) raise ``SpecificationError``. A fit with
    ``fit(..., cluster=..., se="sandwich")`` keeps the number of clusters, shown by ``summary()``
    (DESIGN.md §17.6).
    """

    parameters: pd.DataFrame
    loglik: float
    log_posterior: float
    converged: bool
    n_iter: int
    n_em_evaluations: int
    n_safeguards: int
    history: pd.DataFrame
    vcov: np.ndarray | None
    se_method: str | None
    n_obs: int
    _model: Model = field(repr=False)
    _eta: np.ndarray = field(repr=False)
    _quadrature: Quadrature = field(repr=False)
    _method: BAEM | MHRM | SOMALA = field(default_factory=BAEM, repr=False)
    _eh_weights: np.ndarray | None = field(default=None, repr=False)
    _sum_weights: float | None = field(default=None, repr=False)
    _n_clusters: int | None = field(default=None, repr=False)
    _starts: pd.DataFrame | None = field(default=None, repr=False)
    _n_warmup_iter: int = field(default=0, repr=False)
    _item_design: pd.DataFrame | None = field(default=None, repr=False)
    _design_vcov: np.ndarray | None = field(default=None, repr=False)
    _rotation: Any = field(default=None, repr=False)
    _dtype: str = field(default_factory=float_dtype, repr=False)
    _trace: pd.DataFrame | None = field(default=None, repr=False)

    @property
    def trace(self) -> pd.DataFrame | None:
        """Free parameters after every EM iteration, MH-RM cycle or SOMALA epoch, or ``None``.

        Set by ``fit(..., track="params")`` (DESIGN.md §51): the column ``iter`` (as in
        ``history``) and one column per free parameter in ``free_id`` order, labelled
        ``item:param`` (``group:item:param`` when that is ambiguous). SOMALA rows are the iterates
        after each epoch, not the averaged estimate; an exploratory MH-RM or SOMALA fit traces the
        chain before reflection and rotation. Not saved by :meth:`to_json`.
        """
        return None if self._trace is None else self._trace.copy()

    @property
    def starts(self) -> pd.DataFrame | None:
        """Every start of a multi-start fit (``fit(n_starts=...)``), or ``None`` for one start.

        Columns ``start`` (1 is the usual starting value), ``loglik``, ``log_posterior``,
        ``converged``, ``n_iter`` and ``best`` (the start this result reports). Not saved by
        :meth:`to_json`.
        """
        return None if self._starts is None else self._starts.copy()

    # ---- summaries ---------------------------------------------------------------------------

    def _se_label(self) -> str:
        """Return the standard-error method shown by ``summary()`` (with the clusters, §17.6)."""
        if self.se_method is None:
            return "None"
        if self._n_clusters is not None:
            return f"{self.se_method} (cluster-robust, {self._n_clusters} clusters)"
        return self.se_method

    @property
    def dtype(self) -> str:
        """Floating-point precision of the fit, ``"float64"`` or ``"float32"`` (DESIGN.md §44).

        It is the precision JAX ran in (``jax_enable_x64`` on or off). Methods called later
        compute in the precision JAX runs in at that time.
        """
        return self._dtype

    @property
    def n_warmup_iter(self) -> int:
        """Number of ``float32`` warmup iterations (0 without warmup; DESIGN.md §29)."""
        return self._n_warmup_iter

    @property
    def _has_priors(self) -> bool:
        """Whether at least one free parameter has an active prior."""
        free = self.parameters[self.parameters["free"]]
        return any(p is not None for p in free["prior"])

    @property
    def n_params(self) -> int:
        """Number of free parameters (including EH latent-weight parameters; DESIGN §4.8).

        With an item design (DESIGN.md §39) the design coefficients count; the item parameters
        they determine do not.
        """
        if self._rotation is not None:
            # A rotated result fixes the slopes in its table; it has the parameters of the fit
            # it was rotated from (DESIGN.md §41.7).
            return self._unrotated.n_params
        n_design = 0 if self._item_design is None else len(self._item_design)
        return (
            int(self._eta.shape[0])
            + n_design
            + eh_param_count(self.parameters, self._model, self._quadrature)
        )

    @property
    def item_design(self) -> pd.DataFrame | None:
        r"""Item design coefficients :math:`\boldsymbol\beta` (DESIGN.md §39), or ``None``.

        One row per feature of :meth:`Model.with_item_design`: ``feature``, ``estimate``, ``se``.
        The item parameters they determine are rows of :attr:`parameters` with ``free`` false,
        their estimates :math:`\mathbf q_j^\top\hat{\boldsymbol\beta}` and delta-method SEs.
        :attr:`vcov` and the other methods treat those rows as fixed.
        """
        return None if self._item_design is None else self._item_design.copy()

    @property
    def _criteria_size(self) -> float:
        """:math:`N` of BIC, SABIC and HQ: ``n_obs``, or the sum of the sampling weights (§17.4)."""
        return float(self.n_obs) if self._sum_weights is None else float(self._sum_weights)

    def _criteria(self) -> dict[str, float]:
        """AIC, SABIC, HQ and BIC without the MAP warning (DESIGN.md §54.4)."""
        return information_criteria(float(self.loglik), self.n_params, self._criteria_size)

    def _aic_value(self) -> float:
        return self._criteria()["aic"]

    def _bic_value(self) -> float:
        return self._criteria()["bic"]

    def _warn_map_criterion(self, name: str) -> None:
        """Warn that criterion ``name`` is evaluated at a MAP estimate (DESIGN.md §54.4)."""
        if self._has_priors:
            warnings.warn(
                f"{name} uses the marginal log-likelihood evaluated at the MAP estimate rather "
                "than the MLE; interpret with caution when priors are present.",
                FlexpyirtWarning,
                stacklevel=3,
            )

    @property
    def _is_weighted(self) -> bool:
        """Whether the model was fitted with sampling weights (DESIGN.md §17.4)."""
        return self._sum_weights is not None

    @property
    def _unrotated(self) -> FitResult:
        """The fit a rotated result was rotated from; the fit itself otherwise (§41.7).

        A rotated result has only the intercepts in ``_eta`` and as free rows, so statistics that
        count the free parameters or differentiate with respect to them must read this fit.
        """
        if self._rotation is None:
            return self
        unrotated: FitResult = self._rotation.unrotated
        return unrotated

    def _require_unrotated(self, what: str) -> None:
        """Raise for methods that refit or need an identified parameterization (§41.7)."""
        if self._rotation is not None:
            raise SpecificationError(
                f"{what} is not available for a rotated result (FitResult.rotate()); call it "
                "on the unrotated exploratory fit."
            )

    @property
    def _baem(self) -> BAEM:
        """The EM settings of a BA-EM fit, for methods that refit (raises for MH-RM)."""
        self._require_em("This method")
        assert isinstance(self._method, BAEM)
        return self._method

    def _require_em(self, what: str) -> None:
        """Raise for methods that refit, on an MH-RM or SOMALA result (DESIGN.md §42.6)."""
        if isinstance(self._method, (MHRM, SOMALA)):
            name = "an MH-RM" if isinstance(self._method, MHRM) else "a SOMALA"
            raise SpecificationError(
                f"{what} refits the model and is not available for {name} fit yet; refit with "
                "method=BAEM() first."
            )

    # ---- exploratory models (DESIGN.md §41) -------------------------------------------------

    def loadings(
        self,
        *,
        rotation: str = "oblimin",
        se: bool = False,
        **options: Any,
    ) -> Loadings:
        r"""Return the standardized loadings of an exploratory fit, rotated (DESIGN.md §41.6).

        The unrotated standardized loadings are
        :math:`\boldsymbol\lambda_j=(\mathbf a_j/1.702)/\sqrt{1+\lVert\mathbf a_j/1.702
        \rVert^2}` (as mirt's ``summary()``); they are rotated by :func:`flexpyirt.rotate`.

        Parameters
        ----------
        rotation : str, default "oblimin"
            A method of :func:`flexpyirt.rotate`, or ``"none"`` for the unrotated loadings.
            mirt: ``summary(fit, rotate = )``.
        se : bool, default False
            Add delta-method standard errors of the pattern loadings and factor correlations
            (implicit differentiation of the rotation; needs a fit with a covariance matrix).
        **options
            Passed to :func:`flexpyirt.rotate` (``oblique``, ``gamma``, ``delta``, ``kappa``,
            ``target``, ``normalize``, ``n_starts``, ``key``, ``tol``, ``max_iter``).

        Returns
        -------
        Loadings

        Raises
        ------
        SpecificationError
            For a confirmatory or an already rotated fit, or invalid rotation options.
        """
        from flexpyirt._exploratory import loadings_of

        return loadings_of(self, rotation, se=se, options=options)

    def rotate(self, rotation: str = "oblimin", *, se: bool = True, **options: Any) -> FitResult:
        r"""Return the equivalent rotated model of an exploratory fit (DESIGN.md §41.7).

        With the rotation :math:`\mathbf T` of :meth:`loadings` and
        :math:`\boldsymbol\theta^*=\mathbf T^\top\boldsymbol\theta`, the rotated model has
        slopes :math:`\mathbf A^*=\mathbf A\mathbf T^{-\top}` (oblique) or
        :math:`\mathbf A\mathbf T` (orthogonal), the same intercepts and the latent
        distribution :math:`N(\mathbf 0,\boldsymbol\Phi)`; its likelihood is the same.
        Scores, information, plots and simulation then refer to the rotated factors
        (mirt: ``coef(fit, rotate = )``, ``fscores(fit, rotate = )``). The slopes and
        :math:`\boldsymbol\Phi` are fixed in the parameter table; with ``se=True`` their
        ``se`` column holds delta-method standard errors. :attr:`vcov` keeps only the intercepts,
        so :func:`link` and :func:`link_multiple` report no standard errors for a rotated result.
        ``bootstrap()``, ``profile_ci()``,
        ``lagrange()``, ``project()`` and ``to_json()`` raise on the rotated result: use the
        unrotated fit. ``item_fit()`` and ``m2()`` do not depend on the rotation and are computed
        from the unrotated fit, whose slopes are among the free parameters they count.

        Parameters
        ----------
        rotation : str, default "oblimin"
            A method of :func:`flexpyirt.rotate`.
        se : bool, default True
            Compute delta-method standard errors of the rotated slopes and correlations (when
            the fit has a covariance matrix).
        **options
            Passed to :func:`flexpyirt.rotate`.

        Returns
        -------
        FitResult
        """
        from flexpyirt._exploratory import rotated_fit

        return rotated_fit(self, rotation, se=se, options=options)

    def _require_unweighted(self, what: str) -> None:
        """Raise for a fit with sampling weights (statistics not validated under weights)."""
        if self._is_weighted:
            raise SpecificationError(
                f"{what} is not available for a model fitted with sampling weights (weights=): "
                "the statistic and its reference distribution are defined for unweighted data."
            )

    def _data_label(self) -> str:
        n_items = len(self._model.item_names)
        weighted = ""
        if self._sum_weights is not None:
            weighted = f" (weighted, sum of weights {self._sum_weights:.6g})"
        return (
            f"{self.n_obs} observations{weighted}, {n_items} items, {self.n_params} free parameters"
        )

    @property
    def aic(self) -> float:
        r""":math:`-2\ell+2k` (warns with ``FlexpyirtWarning`` under MAP)."""
        self._warn_map_criterion("AIC")
        return self._aic_value()

    @property
    def bic(self) -> float:
        r""":math:`-2\ell+k\log N` (warns with ``FlexpyirtWarning`` under MAP).

        For a fit with sampling weights, :math:`N` is the sum of the weights.
        """
        self._warn_map_criterion("BIC")
        return self._bic_value()

    @property
    def sabic(self) -> float:
        r"""Sample-size adjusted BIC :math:`-2\ell+k\log\{(N+2)/24\}` (Sclove, 1987).

        Warns with ``FlexpyirtWarning`` under MAP. :math:`N` is as in :attr:`bic` (mirt:
        ``SABIC``; DESIGN.md §54.4).
        """
        self._warn_map_criterion("SABIC")
        return self._criteria()["sabic"]

    @property
    def hq(self) -> float:
        r"""Hannan–Quinn criterion :math:`-2\ell+2k\log\log N` (Hannan & Quinn, 1979).

        Warns with ``FlexpyirtWarning`` under MAP. :math:`N` is as in :attr:`bic` (mirt: ``HQ``;
        DESIGN.md §54.4).
        """
        self._warn_map_criterion("HQ")
        return self._criteria()["hq"]

    @full_precision
    def person_loglik(
        self,
        data: Any,
        *,
        group: Any = None,
        covariates: Any = None,
        item_names: list[str] | None = None,
    ) -> np.ndarray:
        r"""Log marginal likelihood of each respondent at the estimates (DESIGN.md §54.3).

        .. math::
            \ell_i=\log\sum_q w_{g(i)q}\prod_jP_j(y_{ij}\mid\boldsymbol\theta_q,
            \hat{\boldsymbol\eta})

        on the quadrature of the fit (Bock & Aitkin, 1981): the latent trait is integrated out
        over the latent distribution of the respondent's own group (the estimated weights of an
        ``EmpiricalHistogram``; the respondent's own prior
        :math:`N(\mu_g+\mathbf x_i^\top\boldsymbol\beta,\sigma_g^2)` under a latent regression).
        Missing responses are left out of the product; a row that is all missing gives 0.

        With the data of the fit, :math:`\sum_i\ell_i` is :attr:`loglik` (with sampling weights,
        :math:`\sum_iw_i\ell_i`; the vector itself is not weighted). With other respondents it
        is their log predictive density under the fitted model. This is the pointwise
        likelihood to use for criteria that assess the prediction of new respondents; the
        likelihood conditional on a respondent's :math:`\theta_i` assesses new responses of the
        same respondents instead (Merkle, Furr & Rabe-Hesketh, 2019).

        Parameters
        ----------
        data : DataFrame or array-like
            Responses, laid out as for :func:`flexpyirt.fit`.
        group : array-like, optional
            Group of each row; required for a multiple-group model.
        covariates : DataFrame or array-like, optional
            Covariates of each row; required for a latent-regression model.
        item_names : list of str, optional
            Column names when ``data`` has none.

        Returns
        -------
        ndarray of shape (n_rows,)
            In the order of the rows of ``data``.

        Raises
        ------
        SpecificationError
            For a fit with ``Quadrature.adaptive_qmc()``, whose nodes differ by response
            pattern (not supported yet).

        Notes
        -----
        For an MH-RM or SOMALA fit the values are computed on the quadrature the result
        carries. Their sum equals :attr:`loglik` when the fit used ``loglik="quadrature"``;
        ``loglik="importance"`` reports a Monte Carlo estimate instead. For a MAP fit the values
        are the likelihood at the MAP estimate, without the prior.
        """
        check_precision()
        if self._quadrature.kind == "adaptive_qmc":
            raise SpecificationError(
                "person_loglik() is not available for a fit with Quadrature.adaptive_qmc() yet: "
                "its quadrature nodes differ by response pattern."
            )
        y = coerce_responses(data, self._model, item_names=item_names)
        codes, _ = coerce_groups(group, self._model, y.shape[0], require_all=False)
        x = coerce_covariates(covariates, self._model, y.shape[0])
        compiled = compile_problem(
            self._model,
            y,
            codes,
            self.parameters,
            self._quadrature,
            eh_weights=self._eh_weights,
            covariates=x,
        )
        per_pattern = np.asarray(_pattern_loglik(compiled.problem, jnp.asarray(self._eta)))
        out: np.ndarray = per_pattern[compiled.inverse]
        return out

    @property
    def items(self) -> pd.DataFrame:
        r"""One row per item (per group in a multiple-group model).

        Estimates and SEs by internal parameter, plus the display IRT thresholds and their
        delta-method SEs (DESIGN.md §7): :math:`b = -d/a` (2PL/Rasch/3PL/4PL),
        :math:`b_k = -d_k/a` (GRM), and step difficulties :math:`b_k = -(d_k - d_{k-1})/a` with
        :math:`d_0 = 0` (GPCM/PCM), with corresponding ``b_se`` / ``bk_se`` columns computed from
        :attr:`vcov` using JAX automatic differentiation for the Jacobian. Fixed parameters
        contribute no variance; when ``vcov`` is ``None`` or all parameters entering a threshold
        are fixed, its SE is NaN.
        """
        p = self.parameters[self.parameters["item"] != LATENT_ITEM]
        index = ["group", "item"]
        est = p.pivot(index=index, columns="param", values="estimate")
        se = p.pivot(index=index, columns="param", values="se").add_suffix("_se")
        fids_piv = p.pivot(index=index, columns="param", values="free_id")
        params = list(dict.fromkeys(p["param"]))
        groups = list(dict.fromkeys(p["group"]))
        order = pd.MultiIndex.from_product([groups, list(self._model.item_names)], names=index)
        out = pd.concat([est[params], se[[f"{c}_se" for c in params]]], axis=1).loc[order]
        models = p.drop_duplicates(index).set_index(index)["model"]
        out.insert(0, "model", models.loc[order])

        kernels = {name: self._model.item_kernel(m) for name, m in self._model.items}
        irt_cols = list(
            dict.fromkeys(
                name for _, m in self._model.items for name in irt_names(self._model.item_kernel(m))
            )
        )
        if irt_cols:
            b_data: dict[str, np.ndarray] = {
                col: np.full(len(order), np.nan, dtype=float)
                for col in (*irt_cols, *(f"{c}_se" for c in irt_cols))
            }
            est_ord = est.loc[order]
            fids_ord = fids_piv.loc[order]
            for row_idx, (grp, itm) in enumerate(order):
                kernel = kernels[itm]
                p_names = list(kernel.param_names)
                xi = est_ord.loc[(grp, itm), p_names].to_numpy(dtype=float)
                fids = fids_ord.loc[(grp, itm), p_names].to_numpy(dtype=int)
                b_vals, b_ses = _delta_irt_thresholds(kernel, xi, fids, self.vcov)
                for name, val, se_val in zip(irt_names(kernel), b_vals, b_ses, strict=True):
                    b_data[name][row_idx] = val
                    b_data[f"{name}_se"][row_idx] = se_val
            for col, arr in b_data.items():
                out[col] = arr

        out.columns.name = None
        out = out.reset_index()
        if not self._model.is_multigroup:
            out = out.drop(columns="group")
        return out

    @property
    def latent(self) -> pd.DataFrame:
        r"""Latent distribution summary per group.

        For ``Normal`` models: latent means, variances, correlations (for D > 1) and their SEs.
        For ``NormalMixture`` models: ``mean``, ``var`` and the raw shape ``rmean_c``, ``rvar_c``,
        ``logit_c`` with SEs, followed by the standardized components ``pi_c``, ``mean_c``,
        ``var_c`` (:math:`c=1,\dots,k`, on the :math:`\theta` scale) with delta-method SEs
        (DESIGN.md §16.7).
        For ``EmpiricalHistogram`` models: columns ``group``, ``mean``, ``var``, ``sd``,
        ``skewness``, ``kurtosis`` (Fisher's excess kurtosis :math:`\mu_4/\sigma^4 - 3`, 0 for
        a normal distribution; DESIGN.md §15.38). See :attr:`latent_weights` for the full
        ``(group, node, weight)`` table.
        """
        if self._model.is_empirical_histogram:
            assert self._eh_weights is not None
            nodes = self._quadrature.nodes()
            groups = [g for g, _ in self._model.resolved_groups()]
            rows = []
            for idx, g_name in enumerate(groups):
                mean, var, sd, skew, kurt = eh_moments(nodes, self._eh_weights[idx])
                rows.append(
                    {
                        "group": g_name,
                        "mean": mean,
                        "var": var,
                        "sd": sd,
                        "skewness": skew,
                        "kurtosis": kurt,
                    }
                )
            return pd.DataFrame(rows)
        p = self.parameters[self.parameters["item"] == LATENT_ITEM]
        groups = list(dict.fromkeys(p["group"]))
        if self._model.is_davidian:
            lat_cols = list(davidian_param_names(self._model.davidian_degree))
        elif self._model.is_mixture:
            lat_cols = list(mixture_param_names(self._model.mixture_components))
        else:
            lat_cols = list(self._model.latent_parameter_names())
        est = p.pivot(index="group", columns="param", values="estimate")[lat_cols]
        se = p.pivot(index="group", columns="param", values="se")[lat_cols].add_suffix("_se")
        out = pd.concat([est, se], axis=1).loc[groups]
        out.columns.name = None
        out = out.reset_index()
        if self._model.is_mixture:
            fid = p.pivot(index="group", columns="param", values="free_id")[lat_cols]
            derived = [
                _mixture_derived(
                    lat_cols,
                    est.loc[g].to_numpy(dtype=float),
                    fid.loc[g].to_numpy(dtype=int),
                    self.vcov,
                )
                for g in groups
            ]
            out = pd.concat([out, pd.DataFrame(derived)], axis=1)
        return out

    @property
    def copulas(self) -> pd.DataFrame | None:
        r"""Residual-dependence copulas of the testlets (DESIGN.md §40), or ``None`` without one.

        One row per testlet (and group, with a ``group`` column, for a multiple-group model):
        ``testlet``, ``copula``, ``items``, the dependence parameter
        ``delta`` with ``delta_se``, and ``kendall_tau`` with ``kendall_tau_se`` (delta method).
        Kendall's :math:`\tau` is that of the bivariate copula with continuous margins (Nelsen,
        2006): a scale-free reading of ``delta``, not the :math:`\tau` of the discrete
        responses.
        """
        if not self._model.has_copulas:
            return None
        latent = self.parameters[self.parameters["item"] == LATENT_ITEM]
        keys = list(zip(latent["group"], latent["param"], strict=True))
        estimates = dict(zip(keys, latent["estimate"].to_numpy(dtype=float), strict=True))
        errors = dict(zip(keys, latent["se"].to_numpy(dtype=float), strict=True))
        testlets = list(zip(self._model.copula_parameter_names(), self._model.copulas, strict=True))
        rows = []
        for group, _ in self._model.resolved_groups():
            for param, (name, items, family) in testlets:
                delta = float(estimates[(group, param)])
                delta_se = float(errors[(group, param)])
                tau, slope = jax.value_and_grad(family.kendall_tau)(jnp.asarray(delta))
                row: dict[str, object] = {"group": group} if self._model.is_multigroup else {}
                row.update(
                    {
                        "testlet": name,
                        "copula": family.name,
                        "items": ", ".join(items),
                        "delta": delta,
                        "delta_se": delta_se,
                        "kendall_tau": float(tau),
                        "kendall_tau_se": abs(float(slope)) * delta_se,
                    }
                )
                rows.append(row)
        return pd.DataFrame(rows)

    @property
    def latent_weights(self) -> pd.DataFrame | None:
        """Per-group EH weights ``(group, node, weight)``, or ``None`` for ``Normal`` models."""
        if not self._model.is_empirical_histogram:
            return None
        assert self._eh_weights is not None
        nodes = self._quadrature.nodes()
        groups = [g for g, _ in self._model.resolved_groups()]
        n_nodes = len(nodes)
        return pd.DataFrame(
            {
                "group": np.repeat(groups, n_nodes),
                "node": np.tile(nodes, len(groups)),
                "weight": self._eh_weights.reshape(-1),
            }
        )

    # ---- scoring -----------------------------------------------------------------------------

    @full_precision
    def score(
        self,
        data: Any,
        *,
        method: ScoreMethod = "EAP",
        group: Any = None,
        item_names: list[str] | None = None,
        key: Array | None = None,
        n_draws: int = 5,
        covariates: Any = None,
        multimodal: bool = False,
        progress: bool = True,
    ) -> pd.DataFrame:
        r"""Score respondents on the fitted model.

        Supports six scoring methods (DESIGN.md §8, §15.21–§15.25, §18.2). All but ``"EAPsum"``
        drop missing responses from the likelihood:

        - ``"EAP"``: expected a posteriori :math:`\hat\theta=\sum_q\theta_q h_{pq}` and posterior
          SD on the fitted model's quadrature grid using the respondent's group's estimated latent
          distribution as prior (Bock & Mislevy, 1982).
        - ``"MAP"``: Bayes modal estimate maximizing
          :math:`\log L(\theta\mid y) + \log\phi(\theta;\mu_g,\sigma_g^2)` with the group's
          estimated normal latent distribution as a continuous prior, and SE
          :math:`(-\partial^2/\partial\theta^2)^{-1/2}` at the mode. All-missing rows return
          :math:`(\mu_g, \sigma_g)`. For multidimensional models the prior is the estimated
          multivariate normal and SEs are the square roots of the diagonal of
          :math:`(-\nabla^2)^{-1}` at the mode.
        - ``"ML"``: maximum likelihood estimate maximizing :math:`\log L(\theta\mid y)`, with
          observed-information SE :math:`(-\partial^2\log L/\partial\theta^2)^{-1/2}`. Patterns
          with no finite maximum (all lowest / all highest observed categories, or diverging
          3PL/4PL tails) return ``-inf`` / ``+inf`` with SE ``NaN``; all-missing rows return
          ``NaN`` with SE ``NaN``.

          ``"MAP"``, ``"ML"`` and ``"WLE"`` run safeguarded Newton from each pattern's EAP
          estimate, as mirt's ``fscores()`` runs ``nlm()`` from it. With 3PL / 4PL items,
          testlets or custom items (and for ``"WLE"`` with any items) the objective can have
          several local maxima, and that search returns the one EAP leads to; pass
          ``multimodal=True`` to search for the highest (DESIGN.md §15.52, §15.53, §15.55).
        - ``"WLE"``: weighted likelihood estimate (Warm, 1989; Firth, 1993) solving
          :math:`\partial\log L/\partial\theta + J(\theta)/(2I(\theta)) = 0` with observed-item
          Fisher test information :math:`I(\theta)` and :math:`J(\theta)=\partial I/\partial\theta`
          from JAX autodiff, equivalently maximizing
          :math:`\log L(\theta\mid y) + \tfrac{1}{2}\log I(\theta)`. Finite on extreme patterns;
          all-missing rows return ``NaN`` with SE ``NaN``. SE is the inverse square root of the
          negative second derivative of the WLE objective (matching mirt's default).
        - ``"PV"``: ``n_draws`` independent plausible values per respondent drawn from the
          posterior on a fine equispaced grid with piecewise-linear inverse-CDF interpolation
          (Mislevy, 1991). Requires an explicit JAX PRNG ``key`` and is deterministic given
          ``key``.
        - ``"EAPsum"``: summed-score EAP (Thissen, Pommerich, Billeaud & Williams, 1995): the
          posterior mean and SD of :math:`\theta` given the respondent's summed score, looked up
          in :func:`flexpyirt.summed_score_table` (of the respondent's group). A respondent with
          any missing response gets ``NaN`` (as in mirt), because a summed score over fewer
          items is not on the scale of the table. Unidimensional models with ``Normal`` latent
          distributions only.

        Parameters
        ----------
        data : DataFrame or array-like
            Responses on the fitted items (NaN is missing).
        method : {"EAP", "MAP", "ML", "WLE", "PV", "EAPsum"}, default "EAP"
            Scoring method.
        group : array-like, optional
            Group labels (required for a multiple-group model).
        item_names : list of str, optional
            Column names when ``data`` is an array.
        key : jax.Array, optional
            JAX PRNG key (e.g. ``jax.random.key(0)``). Required when ``method="PV"``; must be
            ``None`` for deterministic methods.
        n_draws : int, default 5
            Number of plausible values per respondent when ``method="PV"`` (must be ``>= 1``).
        covariates : DataFrame or array-like, optional
            Latent-regression covariates of each respondent (required for a model from
            :meth:`Model.with_latent_regression`, as in :func:`fit`). ``"EAP"``, ``"MAP"`` and
            ``"PV"`` then use each respondent's own prior
            :math:`N(\mu+\mathbf x_i^\top\boldsymbol\beta,\sigma^2)`, so the plausible values
            are conditioned on the covariates (Mislevy, 1991; DESIGN.md §34). ``"EAPsum"`` is not
            available for these models.
        multimodal : bool, default False
            ``"MAP"``, ``"ML"`` and ``"WLE"`` only. When the objective can have several local
            maxima, also search from the highest point of a grid on :math:`[-20, 20]` (for
            unidimensional models; its spacing follows the largest slope down to 0.03125, and a
            2PL / 3PL / 4PL item with a slope above 16 adds start points across its own
            transition) or from the best quadrature node (for multidimensional models), and
            return the higher maximum. Slower, and for ``"WLE"`` it can move an estimate to a
            narrow peak of :math:`\tfrac12\log I(\theta)` next to a very steep item. Models
            whose objective is concave (2PL / Rasch, graded, (generalized) partial credit and
            nominal items without testlets, for ``"MAP"`` and ``"ML"``) give the same scores
            either way.
        progress : bool, default True
            Show the stage (coding the responses, then the method on the distinct response
            patterns) and a summary line on ``sys.stderr`` (DESIGN.md §33.7). Each scorer is one
            compiled call, so the line names the stage rather than counting respondents.

        Returns
        -------
        DataFrame
            For unidimensional ``"EAP"``, ``"MAP"``, ``"ML"``, ``"WLE"`` and ``"EAPsum"``: columns
            ``theta`` and ``se``. For unidimensional ``"PV"``: columns ``pv1`` ..
            ``pv{n_draws}``. For multidimensional ``"EAP"`` and ``"MAP"``: columns
            ``theta_<factor>`` and ``se_<factor>`` for each declared factor (``"ML"``, ``"WLE"``
            and ``"PV"`` raise :class:`SpecificationError` for ``D > 1``). One row per
            respondent; index follows ``data`` when it is a DataFrame.

        Raises
        ------
        SpecificationError
            If ``method`` is unknown, ``key`` is missing or invalid for ``"PV"``, ``key`` is
            supplied for a non-PV method, ``multimodal=True`` is given for a method other than
            ``"MAP"``, ``"ML"`` and ``"WLE"``, ``n_draws`` is not a positive integer, or
            ``method="EAPsum"`` is used with a multidimensional model or a latent distribution
            other than ``Normal``.
        """
        check_precision()
        check_progress(progress)
        if method not in _SCORE_METHODS:
            raise SpecificationError(
                f"Unsupported scoring method {method!r}; use one of {_SCORE_METHODS}."
            )
        if method == "MAP" and self._model.is_empirical_histogram:
            raise SpecificationError(
                "method='MAP' requires a continuous latent prior and is not supported with "
                "EmpiricalHistogram; use method='EAP', 'ML', 'WLE', or 'PV'."
            )
        if method == "MAP" and self._model.is_davidian:
            raise SpecificationError(
                "method='MAP' is not supported with DavidianCurve (the density can be multimodal "
                "and vanish at polynomial roots); use method='EAP', 'ML', 'WLE', or 'PV'."
            )
        if method == "MAP" and self._model.is_mixture:
            raise SpecificationError(
                "method='MAP' is not supported with NormalMixture (the mixture prior can be "
                "multimodal, so the posterior mode need not be unique); use method='EAP', 'ML', "
                "'WLE', or 'PV'."
            )
        if method == "EAPsum" and (
            self._model.is_multidimensional
            or self._model.is_empirical_histogram
            or self._model.is_davidian
            or self._model.is_mixture
        ):
            raise SpecificationError(
                "method='EAPsum' supports unidimensional models with Normal latent "
                "distributions only."
            )
        if method == "PV":
            if (
                self._model.n_factors > MAX_FACTORS
                and not self._model.is_reduced
                and self._quadrature.kind != "adaptive_qmc"
            ):
                raise SpecificationError(
                    f"method='PV' supports up to {MAX_FACTORS} factors, got "
                    f"{self._model.n_factors} (its per-pattern lattice grows as n**D; "
                    "DESIGN.md §31)."
                )
            if key is None:
                raise SpecificationError(
                    "method='PV' requires an explicit JAX PRNG key (e.g. key=jax.random.key(0))."
                )
            if not _is_prng_key(key):
                raise SpecificationError(
                    "key must be a JAX PRNG key from jax.random.key() or jax.random.PRNGKey()."
                )
            if isinstance(n_draws, bool) or not isinstance(n_draws, int) or n_draws < 1:
                raise SpecificationError(f"n_draws must be a positive integer, got {n_draws!r}.")
        elif key is not None:
            raise SpecificationError(f"key= is only used with method='PV', not {method!r}.")
        if not isinstance(multimodal, bool):
            raise SpecificationError(f"multimodal must be True or False, got {multimodal!r}.")
        if multimodal and method not in ("MAP", "ML", "WLE"):
            raise SpecificationError(
                f"multimodal=True is only used with method='MAP', 'ML' or 'WLE', not {method!r}."
            )

        if self._model.is_reduced and method != "EAP":
            raise SpecificationError(
                f"method={method!r} is not supported for bifactor and two-tier models yet; use "
                "method='EAP' (DESIGN.md §17.1, §17.2)."
            )
        with progress_line(f"Scoring ({method})", enabled=progress) as line:
            line.update("coding the responses", force=True)
            scores = self._score_compute(
                data,
                method=method,
                group=group,
                item_names=item_names,
                key=key,
                n_draws=n_draws,
                covariates=covariates,
                multimodal=multimodal,
                line=line,
            )
            line.close(f"{len(scores)} respondents")
        return scores

    def _score_compute(
        self,
        data: Any,
        *,
        method: ScoreMethod,
        group: Any,
        item_names: list[str] | None,
        key: Array | None,
        n_draws: int,
        covariates: Any,
        multimodal: bool,
        line: ProgressLine,
    ) -> pd.DataFrame:
        """Compute the scores of :meth:`score` after its checks; ``line`` shows the stage."""
        if self._quadrature.kind == "adaptive_qmc":
            return self._score_adaptive(
                data,
                method=method,
                group=group,
                item_names=item_names,
                key=key,
                n_draws=n_draws,
                multimodal=multimodal,
                line=line,
            )
        y = coerce_responses(data, self._model, item_names=item_names)
        codes, _ = coerce_groups(group, self._model, y.shape[0], require_all=False)
        x = coerce_covariates(covariates, self._model, y.shape[0])
        compiled = compile_problem(
            self._model,
            y,
            codes,
            self.parameters,
            self._quadrature,
            eh_weights=self._eh_weights,
            covariates=x,
        )
        eta = jnp.asarray(self._eta)
        n = compiled.n_patterns
        inverse = compiled.inverse
        line.update(f"{method} on {n} response patterns ({y.shape[0]} respondents)")
        index = data.index if isinstance(data, pd.DataFrame) else None

        if method == "PV":
            assert key is not None
            n_obs = int(inverse.shape[0])
            bucket = max(8, 1 << (n_obs - 1).bit_length())
            inv_pad = np.zeros(bucket, dtype=np.int32)
            inv_pad[:n_obs] = inverse
            draws = np.asarray(
                _pv(compiled.problem, eta, jnp.asarray(inv_pad), key, n_draws=n_draws)
            )[:n_obs]
            if self._model.is_multidimensional:
                fnames = self._model.factor_names
                cols_md = {
                    f"pv{m}_{f}": draws[:, m - 1, i]
                    for m in range(1, n_draws + 1)
                    for i, f in enumerate(fnames)
                }
                return pd.DataFrame(cols_md, index=index)
            cols = [f"pv{m}" for m in range(1, n_draws + 1)]
            return pd.DataFrame(draws, columns=cols, index=index)

        if method == "EAPsum" and compiled.problem.covariates is not None:
            # Each respondent's own prior: the posterior given the summed score and the
            # covariates (DESIGN.md §34.14).
            pat_y = np.asarray(compiled.problem.y)
            pat_sums = np.where(pat_y >= 0, pat_y, 0).sum(axis=1)
            theta_p, se_p = (
                np.asarray(a)
                for a in _summed_score_eap_by_pattern(
                    compiled.problem, eta, jnp.asarray(pat_sums, dtype=jnp.int32)
                )
            )
            complete = (y >= 0).all(axis=1)
            return pd.DataFrame(
                {
                    "theta": np.where(complete, theta_p[:n][inverse], np.nan),
                    "se": np.where(complete, se_p[:n][inverse], np.nan),
                },
                index=index,
            )
        if method == "EAPsum":
            _, table_theta, table_se = (
                np.asarray(a) for a in _summed_score_eap(compiled.problem, eta)
            )
            complete = (y >= 0).all(axis=1)
            sums = np.where(y >= 0, y, 0).sum(axis=1)
            return pd.DataFrame(
                {
                    "theta": np.where(complete, table_theta[codes, sums], np.nan),
                    "se": np.where(complete, table_se[codes, sums], np.nan),
                },
                index=index,
            )

        if method == "EAP":
            theta, se = _eap(compiled.problem, eta)
        else:
            # With multimodal, the 1-D mode searches start from a grid as well as from EAP
            # (DESIGN.md §15.52); the multidimensional ones take their second start from the
            # nodes (§15.53). Without it, every search starts from EAP only (§15.55).
            scorer = {"MAP": _map, "ML": _ml, "WLE": _wle}[method]
            one_dim = multimodal and not self._model.is_multidimensional
            n_grid = (
                _scoring.start_grid_size(compiled.problem, eta)
                if one_dim
                else _scoring._START_GRID_SIZES[0]
            )
            n_steep = _scoring.steep_item_count(compiled.problem, eta) if one_dim else 0
            theta, se = scorer(
                compiled.problem, eta, n_grid=n_grid, n_steep_items=n_steep, multimodal=multimodal
            )
        if self._model.is_multidimensional:
            theta_obs = np.asarray(theta)[:n][inverse]
            se_obs = np.asarray(se)[:n][inverse]
            fnames = self._model.factor_names
            cols_dict = {
                **{f"theta_{f}": theta_obs[:, i] for i, f in enumerate(fnames)},
                **{f"se_{f}": se_obs[:, i] for i, f in enumerate(fnames)},
            }
            return pd.DataFrame(cols_dict, index=index)
        return pd.DataFrame(
            {"theta": np.asarray(theta)[:n][inverse], "se": np.asarray(se)[:n][inverse]},
            index=index,
        )

    def _score_adaptive(
        self,
        data: Any,
        *,
        method: str,
        group: Any,
        item_names: Sequence[str] | None,
        key: Any,
        n_draws: int,
        line: ProgressLine,
        multimodal: bool = False,
    ) -> pd.DataFrame:
        """Score with per-pattern adaptive nodes (DESIGN.md §41.11).

        EAP and PV use each row's nodes centered at its Laplace approximation; MAP, ML and WLE
        need no quadrature and run the Newton iterations of the fixed-node scorers.
        """
        from flexpyirt import _adaptive

        if method == "EAPsum":
            raise SpecificationError(
                "method='EAPsum' supports unidimensional models with Normal latent "
                "distributions only."
            )
        y = coerce_responses(data, self._model, item_names=item_names)
        codes, _ = coerce_groups(group, self._model, y.shape[0], require_all=False)
        codes = np.asarray(codes, dtype=int)
        index = data.index if isinstance(data, pd.DataFrame) else None
        fnames = self._model.factor_names
        line.update(f"{method} with adaptive nodes ({y.shape[0]} respondents)")
        if method == "PV":
            draws = _adaptive.adaptive_plausible_values(self, y, codes, key, n_draws)
            cols_pv = {
                f"pv{m}_{f}": draws[:, m - 1, i]
                for m in range(1, n_draws + 1)
                for i, f in enumerate(fnames)
            }
            return pd.DataFrame(cols_pv, index=index)
        if method == "EAP":
            theta, se = _adaptive.adaptive_eap(self, y, codes)
        else:
            theta, se = _adaptive.adaptive_point_scores(
                self, y, codes, method, multimodal=multimodal
            )
        cols: dict[str, np.ndarray] = {}
        for i, f in enumerate(fnames):
            cols[f"theta_{f}"] = theta[:, i]
        for i, f in enumerate(fnames):
            cols[f"se_{f}"] = se[:, i]
        return pd.DataFrame(cols, index=index)

    @full_precision
    def item_fit(
        self,
        data: Any,
        *,
        statistics: ItemFitStatistic | Sequence[ItemFitStatistic] = ("s_x2",),
        method: ScoreMethod = "EAP",
        min_cell: float = 1.0,
        group: Any = None,
        item_names: list[str] | None = None,
        covariates: Any = None,
        progress: bool = True,
    ) -> pd.DataFrame:
        r"""Item fit statistics: Orlando–Thissen S-X2 and infit / outfit (DESIGN.md §15.40, §25).

        ``statistics`` selects what is computed; the default is S-X2 only.

        **S-X2** (``"s_x2"``).

        For each item :math:`j`, compares observed and model-implied counts of each category at
        each summed score :math:`s=1,\dots,S-1` (Orlando & Thissen, 2000, 2003):

        .. math::
            E_j[s,k] = N_s\,\frac{\sum_q P_{jk}(\theta_q)\,L_{-j}(s-k\mid\theta_q)\,w_q}
                                  {\sum_q L(s\mid\theta_q)\,w_q},\qquad
            S\text{-}X^2_j=\sum_{s,k}\frac{(O_{jsk}-E_{jsk})^2}{E_{jsk}},

        where :math:`L` and :math:`L_{-j}` (item :math:`j` left out) come from the
        Lord–Wingersky recursion, :math:`w_q` are the fitted latent weights on the fitted
        quadrature grid, and :math:`N_s` is the number of respondents with summed score
        :math:`s`. Sparse cells are collapsed exactly as mirt's ``itemfit()`` does, and
        :math:`df_j = \#\text{cells} - \#\text{rows} - p_j - p_{\text{latent}}`
        (free parameters of item :math:`j` and of the latent distribution, mirt's convention).

        For a confirmatory multidimensional model (:meth:`Model.with_factors`, DESIGN.md
        §16.19) the nodes :math:`\boldsymbol\theta_q` run over the fitted product grid and
        :math:`w_q` are the normalized multivariate-normal weights, so the recursion is carried
        at every node of the grid and the sum over :math:`q` integrates over all factors; the
        summed score is still the total over all items, and :math:`p_{\text{latent}}` counts the
        free factor correlations.

        **Infit / outfit** (``"infit"``, ``"outfit"``). Each respondent :math:`i` is scored by
        ``method`` (as :meth:`score`), and with category scores :math:`0,\dots,K_j-1`,
        :math:`r_{ij}=y_{ij}-E_j(\hat\theta_i)`, :math:`W_{ij}` and :math:`C_{ij}` the
        conditional variance and fourth central moment of the item score at
        :math:`\hat\theta_i`, over the :math:`N_j` respondents who answered item :math:`j`:

        .. math::
            \mathrm{outfit}_j=\frac1{N_j}\sum_i\frac{r_{ij}^2}{W_{ij}},\qquad
            \mathrm{infit}_j=\frac{\sum_i r_{ij}^2}{\sum_i W_{ij}},

        with the Wilson–Hilferty :math:`z` values of Wright & Masters (1982) (DESIGN.md §25).
        They are computed for every item family (as mirt's ``itemfit(fit_stats = "infit")``);
        their reference distribution is derived for Rasch-family models, and for other models
        they are descriptive. Missing responses are skipped.

        Parameters
        ----------
        data : DataFrame or array-like
            Responses on the fitted items (typically the fitting data). S-X2 needs complete
            responses; infit / outfit skip missing ones (NaN).
        statistics : str or sequence of {"s_x2", "infit", "outfit"}, default ("s_x2",)
            Statistics to compute (a single name counts as one).
        method : {"EAP", "MAP", "ML", "WLE"}, default "EAP"
            Ability estimator for infit / outfit (ignored for S-X2). Respondents whose estimate
            is infinite (ML on an all-lowest or all-highest pattern) are left out.
        min_cell : float, default 1.0
            Minimum expected count per cell before collapsing S-X2 tables (mirt ``mincell``).
        group : array-like, optional
            Group labels (required for a multiple-group model). Statistics are computed within
            each group from that group's responses, item parameters and latent distribution;
            for S-X2, :math:`df` is net of that group's free item and latent parameters (shared
            anchors count in every group), as mirt's ``itemfit()`` does for ``multipleGroup``
            fits.
        item_names : list of str, optional
            Column names when ``data`` is an array.
        covariates : DataFrame or array-like, optional
            Latent-regression covariates of each respondent (required for a model from
            :meth:`Model.with_latent_regression`, as in :func:`fit`); every respondent's own
            prior is used.
        progress : bool, default True
            If ``True``, show on ``sys.stderr`` which statistic and item is being computed
            (one line rewritten in place), then a summary line. The table is unchanged.

        Returns
        -------
        DataFrame
            One row per item (per group and item, with a leading ``group`` column, in a
            multiple-group model): ``item``, then ``s_x2``, ``df``, ``rmsea``, ``p`` for S-X2,
            ``infit``, ``z_infit`` for infit and ``outfit``, ``z_outfit`` for outfit. Items
            whose collapsed S-X2 table leaves ``df <= 0`` get ``df = 0`` and NaN statistics.

        Raises
        ------
        SpecificationError
            For an unknown or empty ``statistics``; for S-X2: bifactor, two-tier,
            multiple-group multidimensional, ``EmpiricalHistogram``, ``DavidianCurve`` or
            ``NormalMixture`` models (not yet supported), data with missing responses, or an
            item with an unobserved category (within a group); for infit / outfit:
            multidimensional models or a ``method`` other than EAP, MAP, ML or WLE.
        """
        check_precision()
        check_progress(progress)
        self._require_unweighted("item_fit()")
        stats = _check_statistics(statistics, _ITEM_FIT_STATISTICS, "item_fit()")
        with progress_line("Item fit", enabled=progress) as line:
            table = self._item_fit_table(
                data,
                stats=stats,
                method=method,
                min_cell=min_cell,
                group=group,
                item_names=item_names,
                covariates=covariates,
                line=line,
            )
            line.close("done")
        return table

    def _item_fit_table(
        self,
        data: Any,
        *,
        stats: tuple[str, ...],
        method: ScoreMethod,
        min_cell: float,
        group: Any,
        item_names: list[str] | None,
        covariates: Any,
        line: ProgressLine,
    ) -> pd.DataFrame:
        """Build the table of :meth:`item_fit`; ``line`` reports the statistic and item (§33)."""
        table = None
        if "s_x2" in stats:
            table = self._s_x2(
                data,
                min_cell=min_cell,
                group=group,
                item_names=item_names,
                covariates=covariates,
                line=line,
            )
        if "infit" in stats or "outfit" in stats:
            line.update(f"infit / outfit, scoring respondents ({method})", force=True)
            residual = self._residual_item_fit(
                data, method=method, group=group, item_names=item_names, covariates=covariates
            )
            keys = ["group", "item"] if self._model.is_multigroup else ["item"]
            if "infit" not in stats:
                residual = residual.drop(columns=["infit", "z_infit"])
            if "outfit" not in stats:
                residual = residual.drop(columns=["outfit", "z_outfit"])
            table = residual if table is None else table.merge(residual, on=keys, how="left")
        assert table is not None
        return table

    def _s_x2(
        self,
        data: Any,
        *,
        min_cell: float,
        group: Any,
        item_names: list[str] | None,
        covariates: Any = None,
        line: ProgressLine | None = None,
    ) -> pd.DataFrame:
        """S-X2 table of :meth:`item_fit` (DESIGN.md §15.40; latent regression §34.14)."""
        # The degrees of freedom count free parameters (DESIGN.md §41.7).
        fit = self._unrotated
        model = fit._model
        model.require_unidimensional_copulas("item_fit()")
        if model.is_reduced or (model.is_multidimensional and model.is_multigroup):
            raise SpecificationError(
                "item_fit() does not support bifactor, two-tier or multiple-group "
                "multidimensional models yet (single-group with_factors() models are supported)."
            )
        if model.is_empirical_histogram:
            raise SpecificationError(
                "item_fit() supports Normal, DavidianCurve and NormalMixture latent "
                "distributions (not EmpiricalHistogram)."
            )
        if isinstance(min_cell, bool) or not (isinstance(min_cell, (int, float)) and min_cell > 0):
            raise SpecificationError(f"min_cell must be a positive number, got {min_cell!r}.")
        y = coerce_responses(data, model, item_names=item_names)
        if (y < 0).any():
            raise SpecificationError(
                "item_fit() requires complete data; S-X2 is not defined with missing responses."
            )
        codes, group_names = coerce_groups(group, model, y.shape[0], require_all=False)
        n_categories = [m.kernel.n_categories for _, m in model.items]
        x = coerce_covariates(covariates, model, y.shape[0])
        if line is not None:
            line.update("S-X2, expected tables", force=True)
        compiled = compile_problem(model, y, codes, fit.parameters, fit._quadrature, covariates=x)
        prob = compiled.problem
        eta = jnp.asarray(fit._eta)
        item_log_probs = _core._item_log_probs(prob, eta)
        log_probs = [np.exp(np.asarray(lp)) for lp in item_log_probs]
        testlet_tables = (
            _core._copula_cell_tables(prob, eta, item_log_probs) if model.has_copulas else []
        )
        # Under a latent regression, each group's population is the mixture of its persons'
        # priors, which makes the expected tables exact sums over the persons (§34.14).
        all_weights = np.exp(np.asarray(_core.population_log_weights(prob, eta)))
        params = fit.parameters
        rows = []
        for g, g_name in enumerate(group_names):
            y_g = y[codes == g]
            if y_g.shape[0] == 0:
                continue
            for j, (name, _) in enumerate(model.items):
                if np.unique(y_g[:, j]).size != n_categories[j]:
                    where = f" in group {g_name!r}" if model.is_multigroup else ""
                    raise SpecificationError(
                        f"Item {name!r} does not have every response category observed{where}; "
                        "S-X2 needs all categories (as in mirt)."
                    )
            traces: list[np.ndarray] = [np.empty(0)] * len(model.items)
            for fam, lp_np in zip(prob.families, log_probs, strict=True):
                for pos, col in enumerate(np.asarray(fam.columns)):
                    traces[int(col)] = lp_np[g, pos]  # (Q, K_j)
            observed = _itemfit.observed_tables(y_g, n_categories)
            if model.has_copulas:
                expected = _itemfit.testlet_s_x2_expected_tables(
                    traces,
                    all_weights[g],
                    [
                        (np.asarray(block.member_columns), np.asarray(table[g]))
                        for block, table in zip(prob.copulas, testlet_tables, strict=True)
                    ],
                )
            else:
                expected = _itemfit.s_x2_expected_tables(traces, all_weights[g])
            n_s = observed[0].sum(axis=1)
            in_group = params["group"] == g_name
            is_latent = params["item"] == LATENT_ITEM
            # A testlet's dependence parameter counts for the items of that testlet only.
            is_delta = params["param"].isin(model.copula_parameter_names())
            # Latent-regression coefficients are not counted, as in mirt (DESIGN.md §34.14).
            is_beta = params["param"].isin(model.regression_parameter_names())
            n_free_latent = int(
                params.loc[in_group & is_latent & ~is_delta & ~is_beta, "free"].sum()
            )
            own_delta = {
                item: int(
                    params.loc[in_group & is_latent & (params["param"] == delta), "free"].sum()
                )
                for delta, (_, members, _) in zip(
                    model.copula_parameter_names(), model.copulas, strict=True
                )
                for item in members
            }
            for j, (name, _) in enumerate(model.items):
                if line is not None:
                    where = f", group {g_name!r}" if model.is_multigroup else ""
                    line.update(f"S-X2, item {j + 1}/{len(model.items)}{where}")
                o, e = _itemfit.collapse_cells(observed[j], expected[j] * n_s[:, None], min_cell)
                n_free_item = int(params.loc[in_group & (params["item"] == name), "free"].sum())
                n_free_item += own_delta.get(name, 0)
                stat, df, rmsea, pval = _itemfit.s_x2(
                    o, e, n_free_item, n_free_latent, y_g.shape[0]
                )
                row = {"item": name, "s_x2": stat, "df": df, "rmsea": rmsea, "p": pval}
                rows.append({"group": g_name, **row} if model.is_multigroup else row)
        return pd.DataFrame(rows)

    @full_precision
    def person_fit(
        self,
        data: Any,
        *,
        method: ScoreMethod = "EAP",
        group: Any = None,
        item_names: list[str] | None = None,
        statistics: PersonFitStatistic | Sequence[PersonFitStatistic] = ("lz", "infit", "outfit"),
        covariates: Any = None,
        progress: bool = True,
    ) -> pd.DataFrame:
        r"""Person fit: :math:`l_z`, :math:`l_z^*` and person infit / outfit (DESIGN.md §25).

        Each respondent is scored by ``method`` (as :meth:`score`), and the statistics are
        evaluated at the estimate :math:`\hat\theta` over the answered items :math:`A`
        (missing responses are skipped). With :math:`P_{jk}=P_{jk}(\hat\theta)`:

        - ``"lz"``: the standardized log-likelihood (Drasgow, Levine & Williams, 1985)

          .. math::
              l_z = \frac{l_0 - \mathrm E(l_0)}{\sqrt{\mathrm{Var}(l_0)}},\quad
              l_0=\sum_{j\in A}\log P_{jy_j},\quad
              \mathrm E(l_0)=\sum_{j\in A}\sum_k P_{jk}\log P_{jk},

          with :math:`\mathrm{Var}(l_0)=\sum_j[\sum_k P_{jk}(\log P_{jk})^2-(\sum_k
          P_{jk}\log P_{jk})^2]` (mirt's ``Zh``). Large negative values flag aberrant
          response vectors.
        - ``"lz_star"``: :math:`l_z` corrected for the use of :math:`\hat\theta` in place of
          :math:`\theta` (Snijders, 2001; polytomous items: Sinharay, 2016),

          .. math::
              l_z^* = \frac{l_0-\mathrm E(l_0)+c\,r_0(\hat\theta)}{\tau},\quad
              c=\frac{\sum_j\sum_k P'_{jk}\log P_{jk}}{\sum_j I_j},\quad
              \tau^2=\mathrm{Var}(l_0)-2c\sum_j\sum_k P'_{jk}\log P_{jk}+c^2\sum_j I_j,

          where :math:`r_0` is the estimator's term in its estimating equation
          :math:`\partial\log L/\partial\theta + r_0(\theta) = 0`: 0 for ML,
          :math:`-(\theta-\mu_g)/\sigma_g^2` for MAP and :math:`I'(\theta)/(2I(\theta))` for
          WLE. Asymptotically standard normal under the model; defined for ``method`` ML, MAP
          and WLE only.
        - ``"infit"`` / ``"outfit"``: the information-weighted and unweighted mean squares of
          the residuals :math:`r_j=y_j-E_j(\hat\theta)` of the item scores
          :math:`0,\dots,K_j-1`,

          .. math::
              \mathrm{outfit}=\frac1{n}\sum_{j\in A}\frac{r_j^2}{W_j},\qquad
              \mathrm{infit}=\frac{\sum_{j\in A} r_j^2}{\sum_{j\in A} W_j},

          with :math:`W_j` the conditional variance of the item score, and their
          Wilson–Hilferty :math:`z` values (Wright & Masters, 1982). Values near 1 are
          expected; their reference distribution is derived for Rasch-family models, and for
          other models they are descriptive.

        Parameters
        ----------
        data : DataFrame or array-like
            Responses on the fitted items (NaN is missing).
        method : {"EAP", "MAP", "ML", "WLE"}, default "EAP"
            Ability estimator (as :meth:`score`).
        group : array-like, optional
            Group labels (required for a multiple-group model); each respondent is scored and
            evaluated with that group's item parameters and latent distribution.
        item_names : list of str, optional
            Column names when ``data`` is an array.
        statistics : str or sequence of {"lz", "lz_star", "infit", "outfit"}
            Statistics to compute (default ``("lz", "infit", "outfit")``; a single name counts
            as one).
        covariates : DataFrame or array-like, optional
            Latent-regression covariates of each respondent (required for a model from
            :meth:`Model.with_latent_regression`, as in :func:`fit`); every respondent's own
            prior is used.
        progress : bool, default True
            If ``True``, show on ``sys.stderr`` whether the respondents are being scored or the
            statistics computed (one line rewritten in place), then a summary line. The table is
            unchanged.

        Returns
        -------
        DataFrame
            One row per respondent (index follows ``data`` when it is a DataFrame): ``theta``,
            then ``lz``, ``lz_star``, ``infit``, ``z_infit``, ``outfit``, ``z_outfit`` for the
            requested statistics, and ``n_items`` (answered items). Rows whose estimate is not
            finite (all-missing rows, ML on an all-lowest or all-highest pattern) get NaN
            statistics.

        Raises
        ------
        SpecificationError
            For an unknown or empty ``statistics``, a multidimensional model, a ``method``
            other than EAP, MAP, ML or WLE (or one :meth:`score` rejects for this model), or
            ``"lz_star"`` with ``method="EAP"``.
        """
        check_precision()
        check_progress(progress)
        stats = _check_statistics(statistics, _PERSON_FIT_STATISTICS, "person_fit()")
        if "lz_star" in stats and method not in _LZ_STAR_CORRECTION:
            raise SpecificationError(
                f"'lz_star' corrects for an ML, MAP or WLE ability estimate; method={method!r} "
                "has no estimating equation (use method='ML', 'MAP' or 'WLE')."
            )
        with progress_line("Person fit", enabled=progress) as line:
            theta, per_row, _, _ = self._residual_rows(
                data,
                method=method,
                group=group,
                item_names=item_names,
                covariates=covariates,
                line=line,
            )
            line.close("done")
        out: dict[str, np.ndarray] = {"theta": theta}
        if "lz" in stats:
            out["lz"] = per_row["lz"]
        if "lz_star" in stats:
            out["lz_star"] = per_row["lz_star"]
        if "infit" in stats or "outfit" in stats:
            infit, z_infit, outfit, z_outfit = _personfit.mean_square(
                per_row["resid2"], per_row["w"], per_row["c"], axis=1
            )
            if "infit" in stats:
                out["infit"], out["z_infit"] = infit, z_infit
            if "outfit" in stats:
                out["outfit"], out["z_outfit"] = outfit, z_outfit
        out["n_items"] = per_row["n_items"].astype(np.int64)
        index = data.index if isinstance(data, pd.DataFrame) else None
        return pd.DataFrame(out, index=index)

    def _residual_rows(
        self,
        data: Any,
        *,
        method: ScoreMethod,
        group: Any,
        item_names: list[str] | None,
        theta: np.ndarray | None = None,
        covariates: Any = None,
        line: ProgressLine | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, list[Any]]:
        """Ability estimates and per-row person-fit quantities (DESIGN.md §25).

        Returns ``(theta, per_row, codes, group_names)``; ``per_row`` holds the arrays of
        :func:`_personfit.pattern_statistics` expanded to one entry per row of ``data``.
        ``theta`` (one value per row; rows with equal responses and group must share it)
        replaces the ``method`` estimates, which then only choose the :math:`l_z^*` term.
        """
        model = self._model
        if model.is_multidimensional:
            raise SpecificationError(
                "person_fit() and infit / outfit support unidimensional models only."
            )
        if method not in _RESIDUAL_FIT_METHODS:
            raise SpecificationError(
                f"Person and residual item fit need a point estimate of theta; method must be "
                f"one of {_RESIDUAL_FIT_METHODS}, got {method!r}."
            )
        y = coerce_responses(data, model, item_names=item_names)
        x = coerce_covariates(covariates, model, y.shape[0])
        if theta is None:
            if line is not None:
                line.update(f"scoring respondents ({method})", force=True)
            theta = self.score(
                data,
                method=method,
                group=group,
                item_names=item_names,
                covariates=x,
                progress=False,
            )["theta"].to_numpy()
        theta = np.asarray(theta, dtype=np.float64)
        if line is not None:
            line.update("person statistics", force=True)
        codes, group_names = coerce_groups(group, model, y.shape[0], require_all=False)
        # With covariates, rows merge only with equal covariates, so that each pattern has one
        # estimate (DESIGN.md §34.14).
        compiled = compile_problem(
            model,
            y,
            codes,
            self.parameters,
            self._quadrature,
            eh_weights=self._eh_weights,
            covariates=x,
        )
        prob = compiled.problem
        theta_pattern = np.zeros(prob.y.shape[0])
        theta_pattern[compiled.inverse] = theta
        correction = _LZ_STAR_CORRECTION.get(method, _personfit.CORRECTION_NONE)
        stats = _person_statistics(
            prob, jnp.asarray(self._eta), jnp.asarray(theta_pattern), correction=correction
        )
        per_row = {
            name: np.asarray(value)[: compiled.n_patterns][compiled.inverse]
            for name, value in stats.items()
        }
        return theta, per_row, codes, list(group_names)

    def _residual_item_fit(
        self,
        data: Any,
        *,
        method: ScoreMethod,
        group: Any,
        item_names: list[str] | None,
        covariates: Any = None,
    ) -> pd.DataFrame:
        """Item infit / outfit table of :meth:`item_fit` (DESIGN.md §25)."""
        _, per_row, codes, group_names = self._residual_rows(
            data, method=method, group=group, item_names=item_names, covariates=covariates
        )
        rows = []
        for g, g_name in enumerate(group_names):
            in_group = codes == g
            if not in_group.any():
                continue
            infit, z_infit, outfit, z_outfit = _personfit.mean_square(
                per_row["resid2"][in_group], per_row["w"][in_group], per_row["c"][in_group], axis=0
            )
            for j, (name, _) in enumerate(self._model.items):
                row = {
                    "item": name,
                    "infit": float(infit[j]),
                    "z_infit": float(z_infit[j]),
                    "outfit": float(outfit[j]),
                    "z_outfit": float(z_outfit[j]),
                }
                rows.append({"group": g_name, **row} if self._model.is_multigroup else row)
        return pd.DataFrame(rows)

    def _require_unidimensional_normal(self, what: str) -> None:
        """Raise unless the model is single-group, unidimensional with a ``Normal`` latent."""
        model = self._model
        if (
            model.is_multidimensional
            or model.is_multigroup
            or model.is_empirical_histogram
            or model.is_davidian
            or model.is_mixture
        ):
            raise SpecificationError(
                f"{what} supports single-group unidimensional models with a Normal latent "
                "distribution only."
            )

    def _group_traces(
        self, prob: _core.CompiledProblem, nodes: np.ndarray | None = None
    ) -> list[np.ndarray]:
        """Per item, ``(G, Q, K_j)`` category probabilities at ``nodes`` (default: the grid).

        ``nodes`` is ``(Q,)`` for one factor or ``(Q, D)``; the kernels only read
        ``CompiledProblem.nodes``, so any set of points can stand in for the grid. Without
        ``nodes``, a bifactor or two-tier model gives each item on its own block grid,
        ``(G, Q_p n, K_j)`` (DESIGN.md §17.1).
        """
        if nodes is not None:
            n_factors = int(prob.nodes.shape[1])
            # Without the reduction the kernels read ``nodes`` for bifactor / two-tier models
            # too (``_family_nodes``; DESIGN.md §17.3).
            prob = replace(
                prob,
                nodes=jnp.asarray(nodes, dtype=float).reshape(-1, n_factors),
                reduction=None,
            )
        log_probs = _core._item_log_probs(prob, jnp.asarray(self._eta))
        traces: list[np.ndarray] = [np.empty(0)] * len(self._model.items)
        for fam, lp in zip(prob.families, log_probs, strict=True):
            lp_np = np.exp(np.asarray(lp))
            for pos, col in enumerate(np.asarray(fam.columns)):
                traces[int(col)] = lp_np[:, pos]
        return traces

    def _traces(
        self, prob: _core.CompiledProblem, nodes: np.ndarray | None = None
    ) -> list[np.ndarray]:
        """Per item, ``(Q, K_j)`` category probabilities of group 0 at ``nodes`` (default: grid)."""
        return [trace[0] for trace in self._group_traces(prob, nodes)]

    def _compiled_for(self, y: np.ndarray, covariates: Any = None) -> _core.CompiledProblem:
        """Compile single-group ``y`` (with the covariates of a latent regression, §34.14)."""
        codes, _ = coerce_groups(None, self._model, y.shape[0], require_all=False)
        x = coerce_covariates(covariates, self._model, y.shape[0])
        return compile_problem(
            self._model, y, codes, self.parameters, self._quadrature, covariates=x
        ).problem

    def _simulate_responses(self, key: Any, missing: np.ndarray) -> np.ndarray:
        r"""Simulate responses from the fitted model, NaN where ``missing`` (``(N, J)`` bool).

        :math:`\theta_i\sim N(\hat\mu,\hat\sigma^2)` (the fitted latent distribution), then each
        response is drawn from :math:`P_{jk}(\theta_i)` by inversion of a uniform draw.
        """
        n, n_items = missing.shape
        if self._model.has_copulas:
            # The testlets' joint responses come from their cell tables (DESIGN.md §40.6).
            from flexpyirt.simulate import simulate_responses

            sim = simulate_responses(self, n_obs=n, key=key)
            drawn = np.array(sim.responses.to_numpy(dtype=np.float64))
            drawn[missing] = np.nan
            return drawn
        latent = self.latent.iloc[0]
        k_theta, k_unif = jax.random.split(key)
        theta = float(latent["mean"]) + np.sqrt(float(latent["var"])) * np.asarray(
            jax.random.normal(k_theta, (n,), dtype=float)
        )
        unif = np.asarray(jax.random.uniform(k_unif, (n, n_items), dtype=float))
        prob = self._compiled_for(np.zeros((1, n_items), dtype=np.int64))
        traces = self._traces(prob, theta)
        out = np.empty((n, n_items), dtype=np.float64)
        for j, trace in enumerate(traces):
            cum = np.cumsum(trace, axis=1)[:, :-1]
            out[:, j] = (unif[:, j : j + 1] > cum).sum(axis=1)
        out[missing] = np.nan
        return out

    @full_precision
    def local_dependence(
        self,
        data: Any,
        *,
        group: Any = None,
        item_names: list[str] | None = None,
        covariates: Any = None,
    ) -> LocalDependenceResult:
        r"""Local-dependence statistics for every item pair (DESIGN.md §16.11).

        * **Q3** (Yen, 1984): the correlation over respondents of the residuals
          :math:`d_{ij}=x_{ij}-E(X_j\mid\hat{\boldsymbol\theta}_i)` with EAP
          :math:`\hat{\boldsymbol\theta}_i` (pairwise-complete), and **Q3\***
          :math:`=Q3-\overline{Q3}` with :math:`\overline{Q3}` the mean off-diagonal Q3
          (Christensen, Makransky & Horton, 2017).
        * **LD** :math:`X^2` and :math:`G^2` (Chen & Thissen, 1997) comparing each pair's
          table with :math:`E_{ab}=n_{ij}\sum_q P_{ia}(\boldsymbol\theta_q)
          P_{jb}(\boldsymbol\theta_q)w_q` on the fitted grid, with :math:`df=(K_i-1)(K_j-1)`,
          :math:`p`-values and the signed Cramér's :math:`V` (sign of
          :math:`\gamma_O-\gamma_E`), as mirt's ``residuals(type = "LD" / "LDG2" / "Q3")``.

        The weights :math:`w_q` and the EAP prior are the fitted latent distribution on the
        fitted grid: Normal, ``EmpiricalHistogram``, ``DavidianCurve`` or ``NormalMixture``,
        and the multivariate Normal on the product grid for a model with 2 or 3 factors. For
        bifactor and two-tier models (:meth:`Model.with_bifactor`, :meth:`Model.with_two_tier`)
        the expected tables are summed on the reduced grids (DESIGN.md §17.3): over the primary
        factors and the shared specific factor for a pair within one specific factor, and over
        the primary factors only, with each item's specific factor integrated out first, for
        any other pair. Q3 uses the EAP of all factors. A pair within a specific factor is
        therefore tested for dependence beyond that factor. In a
        multiple-group model every statistic is computed within a group, from that group's
        respondents, item parameters and latent distribution (as mirt does for
        ``multipleGroup`` fits).

        For ``dentype = "EH"`` and ``"Davidian-k"`` fits mirt uses a standard Normal prior by
        default; the calls that use the fitted density, as here, are
        ``residuals(m, type = "LD", use_dentype_estimate = TRUE)`` and
        ``residuals(m, type = "Q3", Theta = fscores(m, use_dentype_estimate = TRUE))``.

        Parameters
        ----------
        data : DataFrame or array-like
            Responses on the fitted items (typically the fitting data); missing as NaN.
        group : array-like, optional
            Group labels (required for a multiple-group model).
        item_names : list of str, optional
            Column names when ``data`` is an array.
        covariates : DataFrame or array-like, optional
            Latent-regression covariates of each respondent (required for a model from
            :meth:`Model.with_latent_regression`, as in :func:`fit`); every respondent's own
            prior is used.

        Returns
        -------
        LocalDependenceResult
            For a multiple-group model ``pairs`` has a leading ``group`` column, ``q3`` is
            indexed by ``(group, item)`` and ``q3_mean`` is a Series indexed by group.

        Raises
        ------
        SpecificationError
            For invalid data or group labels.
        """
        from flexpyirt.dimensionality import LocalDependenceResult

        check_precision()
        self._require_unweighted("local_dependence()")
        model = self._model
        model.require_unidimensional_copulas("local_dependence()")
        y = coerce_responses(data, model, item_names=item_names)
        codes, group_names = coerce_groups(group, model, y.shape[0], require_all=False)
        names = [name for name, _ in model.items]
        x = coerce_covariates(covariates, model, y.shape[0])
        compiled = compile_problem(
            model,
            y,
            codes,
            self.parameters,
            self._quadrature,
            eh_weights=self._eh_weights,
            covariates=x,
        )
        prob = compiled.problem
        eta = jnp.asarray(self._eta)
        eap = np.asarray(_eap(prob, eta)[0])[: compiled.n_patterns][compiled.inverse]
        at_eap = self._group_traces(prob, eap)  # per item (G, N, K_j)
        on_grid = self._group_traces(prob)  # per item (G, Q, K_j)
        red = prob.reduction
        if red is None:
            # The persons' prior mixture under a latent regression (DESIGN.md §34.14).
            weights = np.exp(np.asarray(_core.population_log_weights(prob, eta)))  # (G, Q)
        else:
            log_primary, log_block = _core._bifactor_log_weights(prob, eta)
            primary_weights = np.exp(np.asarray(log_primary))  # (G, Q_p)
            block_weights = np.exp(np.asarray(log_block))  # (G, S + 1, n)
            item_block = np.empty(len(names), dtype=np.int64)
            for fam, blocks in zip(prob.families, red.family_block, strict=True):
                item_block[np.asarray(fam.columns)] = np.asarray(blocks)
        testlet_tables = (
            _core._copula_cell_tables(prob, eta, _core._item_log_probs(prob, eta))
            if model.has_copulas
            else []
        )
        upper = np.triu_indices(len(names), k=1)
        pair_frames: list[pd.DataFrame] = []
        q3_frames: list[pd.DataFrame] = []
        q3_means: dict[str, float] = {}
        for g, g_name in enumerate(group_names):
            rows = codes == g
            if not rows.any():
                continue
            y_g = y[rows]
            expected = np.column_stack(
                [t[g][rows] @ np.arange(t.shape[2], dtype=np.float64) for t in at_eap]
            )
            residuals = np.where(y_g >= 0, y_g - expected, np.nan)
            q3 = _local_dependence.q3_matrix(residuals)
            # Pairs without two common respondents have no Q3; the mean is over the others.
            defined = q3[upper][np.isfinite(q3[upper])]
            q3_mean = float(defined.mean()) if defined.size else float("nan")
            if model.has_copulas:
                # Pairs inside a testlet take their joint probabilities from its cell table
                # (DESIGN.md §40.6).
                ld = _local_dependence.ld_pairs_from_tables(
                    y_g,
                    _local_dependence.testlet_pair_probabilities(
                        [t[g] for t in on_grid],
                        weights[g],
                        [
                            (np.asarray(block.member_columns), np.asarray(table[g]))
                            for block, table in zip(prob.copulas, testlet_tables, strict=True)
                        ],
                    ),
                )
            elif red is None:
                ld = _local_dependence.ld_pairs(y_g, [t[g] for t in on_grid], weights[g])
            else:
                n_primary_nodes = primary_weights.shape[1]
                block_traces = [
                    t[g].reshape(n_primary_nodes, -1, t.shape[2]) for t in on_grid
                ]  # per item (Q_p, n, K_j), the primary index major
                ld = _local_dependence.ld_pairs_from_tables(
                    y_g,
                    _local_dependence.reduced_pair_probabilities(
                        block_traces, item_block, primary_weights[g], block_weights[g]
                    ),
                )
            pairs = pd.DataFrame(
                {
                    "item_i": [names[int(i)] for i in ld["i"]],
                    "item_j": [names[int(j)] for j in ld["j"]],
                    "n": ld["n"].astype(np.int64),
                    "q3": q3[upper],
                    "q3_star": q3[upper] - q3_mean,
                    "x2": ld["x2"],
                    "g2": ld["g2"],
                    "df": ld["df"].astype(np.int64),
                    "p_x2": ld["p_x2"],
                    "p_g2": ld["p_g2"],
                    "cramer_v": ld["cramer_v"],
                }
            )
            q3_frame = pd.DataFrame(q3, index=names, columns=names)
            if model.is_multigroup:
                pairs.insert(0, "group", g_name)
                q3_frame.index = pd.MultiIndex.from_product(
                    [[g_name], names], names=["group", "item"]
                )
            pair_frames.append(pairs)
            q3_frames.append(q3_frame)
            q3_means[g_name] = q3_mean
        if not model.is_multigroup:
            return LocalDependenceResult(
                pairs=pair_frames[0], q3=q3_frames[0], q3_mean=q3_means[group_names[0]]
            )
        return LocalDependenceResult(
            pairs=pd.concat(pair_frames, ignore_index=True),
            q3=pd.concat(q3_frames),
            q3_mean=pd.Series(q3_means, name="q3_mean").rename_axis("group"),
        )

    def bootstrap(
        self,
        data: Any,
        *,
        n_replicates: int = 200,
        key: Array,
        kind: Literal["parametric", "nonparametric"] = "parametric",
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
        r"""Bootstrap the fit; see :func:`flexpyirt.bootstrap.bootstrap` (DESIGN.md §36).

        Parametric (responses simulated from the fitted model, with the data's group sizes and
        missing responses) or nonparametric (respondents resampled within groups) replicates,
        re-estimated together by the batched estimator. Returns replicate estimates, bootstrap
        standard errors, percentile intervals and, with ``statistic(fit)``, its bootstrap
        distribution and :math:`p`-value (Efron & Tibshirani, 1993; Tollenaar & Mooijaart,
        2003). ``statistic(fit, data)`` gets each replicate's fit and responses. With sampling
        weights or clusters (``weights=``, ``cluster=``, the fit's own), the nonparametric
        bootstrap is the design-based rescaling bootstrap (Rao, Wu & Yue, 1992). With
        ``progress=True`` the stage and replicate count are shown on ``sys.stderr``; ``verbose``
        reports through the ``"flexpyirt"`` logger (DESIGN.md §50).
        """
        self._require_unrotated("bootstrap()")
        from flexpyirt.bootstrap import bootstrap

        return bootstrap(
            self,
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
            progress=progress,
            verbose=verbose,
        )

    @property
    def free_parameter_names(self) -> list[str]:
        """Labels of the free parameters in estimation order (``vcov`` rows; DESIGN.md §37).

        ``item.param`` (``latent.param`` for the latent distribution), with the group first
        (``group.item.param``) in a multiple-group model; a parameter shared by several rows is
        named by its first row. These are the names :meth:`wald` and :meth:`profile_ci` accept.
        """
        from flexpyirt.inference import free_parameter_labels

        return free_parameter_labels(self)[0]

    def wald(self, hypothesis: Any, *, rhs: Any = None) -> pd.DataFrame:
        r"""Wald test of a linear or nonlinear hypothesis about the parameters (DESIGN.md §37).

        .. math::
            H_0:\ g(\boldsymbol\eta)=\mathbf c,\qquad
            W=(g(\hat{\boldsymbol\eta})-\mathbf c)^\top
              (\mathbf G\mathbf V\mathbf G^\top)^{-1}(g(\hat{\boldsymbol\eta})-\mathbf c)
              \sim\chi^2_r

        with :math:`\mathbf V` = ``vcov`` and :math:`\mathbf G=\partial g/\partial
        \boldsymbol\eta^\top` (:math:`\mathbf G=\mathbf L` for a linear hypothesis; by automatic
        differentiation otherwise: the delta method). Wald (1943); mirt ``wald(object, L, C)``.

        Parameters
        ----------
        hypothesis : mapping, list of mappings, array or callable
            - ``{"i1.a": 1, "i2.a": -1}``: one linear combination of the free parameters
              (names from :attr:`free_parameter_names`);
            - a list of such mappings: several rows of :math:`\mathbf L` tested jointly;
            - an ``(r, n_free)`` array :math:`\mathbf L` in :attr:`free_parameter_names` order;
            - a callable ``g(params) -> value or 1-D array`` of a mapping from parameter name to
              JAX scalar, for a nonlinear hypothesis (for example a ratio of slopes).
        rhs : float or array-like, optional
            :math:`\mathbf c` (default 0).

        Returns
        -------
        DataFrame
            One row: ``W``, ``df`` (:math:`r`), ``p``.

        Raises
        ------
        SpecificationError
            Without ``vcov``, for unknown parameter names, a malformed hypothesis, linearly
            dependent rows, or a non-finite hypothesis.
        """
        from flexpyirt.inference import wald

        return wald(self, hypothesis, rhs=rhs)

    def profile_ci(
        self,
        data: Any,
        *,
        params: Iterable[str] | None = None,
        level: float = 0.95,
        group: Any = None,
        item_names: list[str] | None = None,
        weights: Any = None,
        cluster: Any = None,
    ) -> pd.DataFrame:
        r"""Profile-likelihood confidence intervals of free parameters (DESIGN.md §37).

        For a parameter :math:`\eta_k` the interval is
        :math:`\{v:\ 2[\ell(\hat{\boldsymbol\eta})-\ell_p(v)]\le\chi^2_{1,\text{level}}\}`
        with the profile log-likelihood :math:`\ell_p(v)=\max_{\eta_{-k}}\ell(\eta_k=v,
        \eta_{-k})` (Venzon & Moolgavkar, 1988; Chalmers, Pek & Liu, 2017; mirt ``PLCI.mirt``).
        With priors the log posterior is profiled, including the prior of :math:`\eta_k`
        itself. Each end point is found by Brent's method on
        refits with :math:`\eta_k` fixed, starting from the estimates, with EM tolerance
        ``1e-9`` and at least 2000 iterations; the maximum itself is refitted to that tolerance
        first. A refit that does not converge is not used: that end is NaN with a
        :class:`~flexpyirt.errors.ConvergenceWarning` (DESIGN.md §37.9). Unlike the Wald
        interval :math:`\hat\eta_k\pm z\,\mathrm{SE}`, it need not be symmetric and respects
        the parameter's bounds: an end point that reaches a bound (a variance at 0, a guessing
        parameter at 0) is reported as the bound with ``lower_at_bound`` / ``upper_at_bound``.

        Parameters
        ----------
        data : DataFrame or array-like
            The data the model was fitted to.
        params : iterable of str, optional
            Free parameters (:attr:`free_parameter_names`); default all.
        level : float, default 0.95
            Confidence level.
        group, item_names
            As in :func:`fit`.
        weights, cluster : array-like, optional
            The fit's sampling weights (required for a weighted fit) and clusters, as in
            :func:`fit`. The weighted log pseudo-likelihood is profiled and the cut-off of each
            parameter is scaled by its design effect
            :math:`\delta_k=[\mathbf H_w^{-1}\mathbf B_w\mathbf H_w^{-1}]_{kk}/
            [\mathbf H_w^{-1}]_{kk}` (the design-based variance of ``se="sandwich"`` over the
            inverse weighted information): the interval is
            :math:`\{v:\ 2[\ell_w(\hat{\boldsymbol\eta})-\ell_{w,p}(v)]\le
            \delta_k\chi^2_{1,\text{level}}\}` (Rao & Scott, 1984; DESIGN.md §37.8).

        Returns
        -------
        DataFrame
            ``parameter``, ``estimate``, ``lower``, ``upper``, ``lower_at_bound``,
            ``upper_at_bound``; with ``weights`` or ``cluster`` also ``design_effect``
            (:math:`\delta_k`).

        Raises
        ------
        SpecificationError
            For unknown parameters, an invalid ``level``, data, weights or clusters that are not
            the fit's, or an ``EmpiricalHistogram`` latent distribution.
        """
        self._require_unrotated("profile_ci()")
        from flexpyirt.inference import profile_ci

        return profile_ci(
            self,
            data,
            params=params,
            level=level,
            group=group,
            item_names=item_names,
            weights=weights,
            cluster=cluster,
        )

    def lagrange(
        self,
        data: Any,
        free: Iterable[str | Sequence[str]],
        *,
        group: Any = None,
        item_names: list[str] | None = None,
        p_adjust: PAdjust = "none",
        weights: Any = None,
        cluster: Any = None,
    ) -> pd.DataFrame:
        r"""Lagrange multiplier (score) tests of releasing constraints (DESIGN.md §38).

        For each test, the listed parameters are released: a fixed parameter becomes free, and a
        parameter that shares its value with others (an equality across groups or items) gets
        a free value of its own. At the restricted estimates :math:`\tilde{\boldsymbol\eta}`,
        with the score :math:`\mathbf s` and the observed information :math:`\mathbf I`
        (Oakes) of the released model,

        .. math:: LM=\mathbf s^\top\mathbf I^{-1}\mathbf s\ \sim\ \chi^2_{df}

        with :math:`df` the number of released parameters (Rao, 1948; Glas, 1998, 1999). It needs
        no refit, so many candidates (DIF in every item, a free slope for every Rasch item) are
        screened from one fit; it is asymptotically equivalent to the likelihood-ratio and Wald
        tests. With priors the log posterior is used. mirt ``lagrange()``.

        Parameters
        ----------
        data : DataFrame or array-like
            The data the model was fitted to.
        free : iterable of str or of sequences of str
            The tests: a parameter name (``item.param``, ``latent.param``, with the group first,
            ``group.item.param``, in a multiple-group model) or a list of names released
            together (one joint test).
        group, item_names
            As in :func:`fit`.
        p_adjust : {"none", "holm", "BH"}, default "none"
            Multiple-testing adjustment over the tests (Holm, 1979; Benjamini & Hochberg, 1995).
        weights, cluster : array-like, optional
            The fit's sampling weights (required for a weighted fit) and clusters, as in
            :func:`fit`. The statistic is then the generalized score statistic with the
            design-based variance of the weighted score (Boos, 1992; Rao, Scott & Skinner, 1998;
            DESIGN.md §38.8),
            :math:`\mathbf s^\top\mathbf H^{-1}\mathbf C^\top(\mathbf C\mathbf V
            \mathbf C^\top)^{-1}\mathbf C\mathbf H^{-1}\mathbf s` with
            :math:`\mathbf V=\mathbf H^{-1}\mathbf B\mathbf H^{-1}` as in ``se="sandwich"`` and
            :math:`\mathbf C` the released restrictions.

        Returns
        -------
        DataFrame
            One row per test: ``parameters``, ``X2``, ``df``, ``p``, ``p_adjusted``.

        Raises
        ------
        SpecificationError
            Unknown names, a parameter that is already free on its own, data, weights or clusters
            that are not the fit's, or an ``EmpiricalHistogram`` latent distribution.
        """
        self._require_unrotated("lagrange()")
        from flexpyirt.lagrange import lagrange

        return lagrange(
            self,
            data,
            free,
            group=group,
            item_names=item_names,
            p_adjust=p_adjust,
            weights=weights,
            cluster=cluster,
        )

    @full_precision
    def jsi(
        self,
        data: Any,
        *,
        item_names: list[str] | None = None,
        method: JSIMethod = "refit",
        newton_steps: int = 1,
        tol: float = 1e-8,
        max_iter: int = 100,
        covariates: Any = None,
        progress: bool = True,
    ) -> JSIResult:
        r"""Jackknife slope index (Edwards, Houts & Cai, 2018; DESIGN.md §16.17).

        For every item :math:`j` the model is re-estimated without item :math:`j`, and for
        every other item :math:`i`

        .. math::
            \mathrm{JSI}_{ji}=\frac{\hat a_i-\hat a_i^{(-j)}}
            {\mathrm{SE}\bigl(\hat a_i^{(-j)}\bigr)}.

        A large positive value means item :math:`i`'s slope was inflated by item :math:`j`, a
        sign of local dependence between the two. There is no fixed cutoff: look for values that
        stand out from the rest of the matrix.

        JSI is defined only for single-group unidimensional models with a ``Normal`` latent
        distribution. Its extension to multiple groups, multidimensional (including bifactor
        and two-tier) models and non-Normal latent distributions has not been studied, and
        there is no reference implementation to validate one against, so those models raise
        ``SpecificationError``.

        Removing item :math:`j` is done by treating its responses as missing, so the latent
        distribution, constraints across items and priors of the remaining parameters stay as
        fitted. For an item in a testlet with a copula (:meth:`Model.with_copula`) this sums
        the testlet's cell table over the item: the testlet keeps its other items, copula and
        dependence parameter, and a testlet left with one item has no dependence parameter to
        refit (it is held at its estimate). The index then shows dependence that the copula
        leaves unexplained (DESIGN.md §40.6). The three methods differ only in how
        :math:`\hat\eta^{(-j)}` is obtained, all
        starting from the full-model estimates :math:`\hat\eta`:

        * ``"refit"`` (as mirt's ``residuals(type = "JSI")``): Newton–Raphson with step
          halving on :math:`\ell_{(-j)}` until the largest step is below ``tol``; the SE is
          from the observed information at the refit.
        * ``"newton"``: ``newton_steps`` Newton steps (a Taylor approximation of the refit),
          the SE from the information at the last evaluation. One step usually agrees with
          the refit to a few hundredths; two steps to about 0.01.
        * ``"one_step"``: one step with the full model's covariance matrix,
          :math:`\hat\eta^{(-j)}\approx\hat\eta+V\nabla\ell_{(-j)}(\hat\eta)`, and the full
          model's SE in the denominator. It needs only :math:`J` gradients (one ``vmap``), but
          the different denominator makes it differ from the refit by up to about 0.1 in small
          samples.

        Parameters
        ----------
        data : DataFrame or array-like
            The fitting data; missing as NaN.
        item_names : list of str, optional
            Column names when ``data`` is an array.
        method : {"refit", "newton", "one_step"}
            How the estimates without each item are obtained.
        newton_steps : int
            Steps for ``method="newton"`` (at least 1).
        tol : float
            Convergence tolerance on the largest step for ``method="refit"``.
        max_iter : int
            Maximum Newton steps for ``method="refit"``.
        covariates : DataFrame or array-like, optional
            Latent-regression covariates of each respondent (required for a model from
            :meth:`Model.with_latent_regression`, as in :func:`fit`); every respondent's own
            prior is used.
        progress : bool, default True
            If ``True``, show on ``sys.stderr`` which item is being left out (one line rewritten
            in place), then a summary line. The result is unchanged.

        Returns
        -------
        JSIResult

        Raises
        ------
        SpecificationError
            For multiple-group, multidimensional or non-``Normal`` latent models, fewer than
            three items, invalid options, or ``method="one_step"`` on a fit without
            ``se="oakes"`` or ``se="hessian"``.

        Warns
        -----
        ConvergenceWarning
            If a refit does not converge in ``max_iter`` steps.
        """
        from flexpyirt import _jsi
        from flexpyirt.dimensionality import JSIResult
        from flexpyirt.errors import ConvergenceWarning

        check_precision()
        check_progress(progress)
        self._require_unweighted("jsi()")
        model = self._model
        if (
            model.is_multidimensional
            or model.is_multigroup
            or model.is_empirical_histogram
            or model.is_davidian
            or model.is_mixture
        ):
            raise SpecificationError(
                "jsi() is defined only for single-group unidimensional models with a Normal "
                "latent distribution: its multiple-group / multidimensional extension has not "
                "been studied and there is no reference implementation (DESIGN.md §16.17)."
            )
        if method not in ("refit", "newton", "one_step"):
            raise SpecificationError(
                f"Unknown method={method!r}; use 'refit', 'newton' or 'one_step'."
            )
        if method == "newton" and (int(newton_steps) != newton_steps or newton_steps < 1):
            raise SpecificationError("newton_steps must be a positive integer.")
        if method == "refit" and (not tol > 0 or int(max_iter) != max_iter or max_iter < 1):
            raise SpecificationError("tol must be positive and max_iter a positive integer.")
        if method == "one_step" and self.vcov is None:
            raise SpecificationError("method='one_step' needs a fit with standard errors (se).")
        if method == "one_step" and self.se_method not in ("oakes", "hessian"):
            raise SpecificationError(
                "method='one_step' takes a Newton step with the inverse observed information; "
                f"it needs a fit with se='oakes' or se='hessian', not se={self.se_method!r}."
            )
        names = [name for name, _ in self._model.items]
        n_items = len(names)
        if n_items < 3:
            raise SpecificationError("jsi() needs at least three items.")
        if method != "refit" and n_items < _JSI_APPROXIMATION_MIN_ITEMS:
            warnings.warn(
                f"With {n_items} items, removing one changes the estimates too much for "
                f"method={method!r} to approximate the refit; use method='refit'.",
                FlexpyirtWarning,
                stacklevel=2,
            )
        y = coerce_responses(data, self._model, item_names=item_names)
        prob = self._compiled_for(y, covariates=covariates)
        eta = np.asarray(self._eta, dtype=np.float64)

        params = self.parameters
        free = params["free"].to_numpy(dtype=bool)
        fid = params["free_id"].to_numpy(dtype=np.int64)
        item_col = params["item"].to_numpy()
        lookup = dict(self._model.items)
        slope_id = np.full(n_items, -1, dtype=np.int64)
        for k, name in enumerate(names):
            slope = self._model.item_kernel(lookup[name]).slope_params
            if not slope:
                continue
            row = (item_col == name) & (params["param"].to_numpy() == slope[0]) & free
            if row.any():
                slope_id[k] = fid[row][0]
        has_free_slope = slope_id >= 0
        a_full = np.full(n_items, np.nan)
        a_full[has_free_slope] = eta[slope_id[has_free_slope]]

        out = np.full((n_items, n_items), np.nan)
        converged = np.ones(n_items, dtype=bool)
        # Without a free slope (Rasch / PCM, or every slope fixed) no index is defined: all NaN.
        removed = list(enumerate(names)) if has_free_slope.any() else []
        if method == "one_step" and removed:
            assert self.vcov is not None
            grads = np.asarray(_jsi.gradients_without(prob, jnp.asarray(eta), jnp.arange(n_items)))
            vcov_full = np.asarray(self.vcov, dtype=np.float64)
            se_full = np.sqrt(np.clip(np.diag(vcov_full), 0.0, None))
        # Removing a testlet item leaves the testlet's other items; with one left, its dependence
        # parameter drops out of the likelihood and is held at its estimate (DESIGN.md §40.6).
        dissolved: dict[str, np.ndarray] = {}
        param_col = params["param"].to_numpy()
        for testlet, members, _ in model.copulas:
            if len(members) == 2:
                rows = (item_col == LATENT_ITEM) & (param_col == f"delta_{testlet}")
                for member in members:
                    dissolved[member] = rows
        with progress_line("JSI", enabled=progress) as line:
            for j, name in removed:
                line.update(f"item {j + 1}/{n_items} removed")
                dropped = dissolved.get(name, np.zeros(free.shape, dtype=bool))
                keep = np.unique(fid[free & (item_col != name) & ~dropped])
                if method == "one_step":
                    grad = np.zeros_like(eta)
                    grad[keep] = grads[j, keep]
                    eta_j = eta + vcov_full @ grad
                    se_j = se_full
                else:
                    outcome = _jsi.newton_without(
                        prob,
                        eta,
                        j,
                        keep,
                        max_steps=int(max_iter if method == "refit" else newton_steps),
                        tol=tol if method == "refit" else None,
                    )
                    converged[j] = outcome.converged
                    eta_j = outcome.eta
                    se_j = np.full(eta.size, np.nan)
                    se_j[keep] = np.sqrt(np.clip(np.diag(outcome.vcov), 0.0, None))
                for i in range(n_items):
                    sid = slope_id[i]
                    if i == j or sid < 0 or sid not in keep:
                        continue
                    out[j, i] = (a_full[i] - eta_j[sid]) / se_j[sid]
            line.close(f"{len(removed)} items removed")
        if not converged.all():
            bad = [names[k] for k in np.flatnonzero(~converged)]
            warnings.warn(
                f"The refit without items {bad} did not converge in {max_iter} steps.",
                ConvergenceWarning,
                stacklevel=2,
            )
        upper_i, upper_j = np.triu_indices(n_items, k=1)
        pairs = pd.DataFrame(
            {
                "item_i": [names[int(i)] for i in upper_i],
                "item_j": [names[int(j)] for j in upper_j],
                "jsi_ij": out[upper_j, upper_i],
                "jsi_ji": out[upper_i, upper_j],
            }
        )
        pairs["folded"] = pairs["jsi_ij"] + pairs["jsi_ji"]
        return JSIResult(
            matrix=pd.DataFrame(out, index=pd.Index(names, name="removed"), columns=names),
            pairs=pairs,
            method=method,
            converged=pd.Series(converged, index=names, name="converged"),
        )

    @full_precision
    def m2(
        self,
        data: Any,
        *,
        group: Any = None,
        item_names: list[str] | None = None,
        ci: float = 0.90,
        covariates: Any = None,
        progress: bool = True,
    ) -> pd.DataFrame:
        r"""Compute the :math:`M_2` / :math:`M_2^*` limited-information fit statistic (§16.3).

        Computes the Maydeu-Olivares & Joe (2005, 2006) limited-information test statistic on the
        first- and second-order item-score moments — the :math:`J` item means :math:`E[y_j]` and
        :math:`\binom{J}{2}` cross-products :math:`E[y_i y_j]` (:math:`i < j`), matching R mirt's
        default ``M2(type = "M2*")`` (for dichotomous items this is identically :math:`M_2`):

        .. math::
            M_2 = N\,(\hat p_2 - \pi_2)^\top C_2\,(\hat p_2 - \pi_2),\qquad
            C_2 = \Delta_c(\Delta_c^\top \Xi_2 \Delta_c)^{-1}\Delta_c^\top,\qquad
            df = J + \binom{J}{2} - q,

        where :math:`\Delta_c` is an orthonormal basis for the orthogonal complement of
        :math:`\Delta_2 = \partial\pi_2 / \partial\eta^\top` (over all free item and latent
        parameters, shared parameters once), :math:`\Xi_2` is the asymptotic covariance of
        :math:`\sqrt{N}(\hat p_2 - \pi_2)` under local independence, and :math:`q` is
        :attr:`n_params`. Also reports RMSEA with its noncentral-:math:`\chi^2` confidence
        interval (MacCallum, Browne & Sugawara, 1996), SRMSR from item-score residual
        correlations, and for dichotomous models TLI and CFI against the independence (null)
        model (polytomous models return ``NaN`` for ``tli`` and ``cfi`` because the null
        :math:`\Delta_2` is rank-deficient under item-score moments; see DESIGN.md §16.3).

        For a confirmatory multidimensional model (:meth:`Model.with_factors`, DESIGN.md
        §16.19) the margins, :math:`\Xi_2` and :math:`\Delta_2` are integrated over the fitted
        product grid with the normalized multivariate-normal weights, and :math:`\Delta_2` has
        one column per free factor correlation. (mirt's ``M2()`` leaves the latent columns out
        of :math:`\Delta_2` while counting them in ``df``, so its value is slightly larger for
        models with free correlations.)

        **Multiple groups** (DESIGN.md §16.23): the residuals
        :math:`\sqrt{N_g}(\hat p_g-\pi_g)` of the :math:`G` groups are stacked, their covariance
        is block-diagonal, the rows of group :math:`g` in :math:`\Delta_2` are scaled by
        :math:`\sqrt{N_g/N}` (a parameter equal across groups is one column), and
        :math:`df = G(J+\binom J2) - q`, as mirt's ``M2()`` on a ``multipleGroup`` fit. RMSEA
        uses the total :math:`N` and SRMSR is reported per group. mirt leaves the group rows
        unscaled, so its value differs when parameters are equal across groups of unequal size.

        **Missing responses**: each margin is the mean over the respondents who answered the
        item (or both items of the pair), and :math:`\Xi_2` is rescaled to the exact covariance
        of these pairwise-available means, :math:`N N_{ab}\Xi_{ab}/(N_aN_b)`, where
        :math:`N_{ab}` counts the respondents who answered every item of both margins. The
        reference :math:`\chi^2` holds when responses are missing completely at random (MCAR);
        under MAR that is not MCAR the available-case margins are biased and the test is not
        valid. Every item pair must have been answered together by someone.

        **MAP fits** (priors): the statistic is evaluated at the MAP estimates with every free
        parameter counted in :math:`q`, as mirt does. Its :math:`\chi^2` reference only needs
        :math:`\sqrt N`-consistent estimates, which priors preserve; with a strong prior on a
        weakly identified parameter the test is conservative in finite samples, and a parameter
        identified only by its prior makes :math:`\Delta_2` rank-deficient (``NaN`` result).

        Parameters
        ----------
        data : DataFrame or array-like
            Responses on the fitted items (typically the fitting data); missing as NaN.
        group : array-like, optional
            Group labels (required for a multiple-group model).
        item_names : list of str, optional
            Column names when ``data`` is an array.
        ci : float, default 0.90
            Confidence level strictly in ``(0, 1)`` for the RMSEA confidence interval. The
            output columns follow ``ci`` (e.g. ``rmsea_5`` and ``rmsea_95`` for ``ci=0.90``).
        covariates : DataFrame or array-like, optional
            Latent-regression covariates of each respondent (required for a model from
            :meth:`Model.with_latent_regression`, as in :func:`fit`); every respondent's own
            prior is used.
        progress : bool, default True
            If ``True``, show on ``sys.stderr`` which stage is running (Jacobian, covariance of
            the margins per group, quadratic form, null model), then a summary line. The result
            is unchanged.

        Returns
        -------
        DataFrame
            One-row DataFrame with columns ``m2``, ``df``, ``p``, ``rmsea``, ``rmsea_<lo>``,
            ``rmsea_<hi>``, ``srmsr``, ``tli``, ``cfi`` (for a multiple-group model ``srmsr`` is
            replaced by one ``srmsr_<group>`` column per group). When ``df <= 0`` or
            :math:`\Delta_2` is rank-deficient (the model is not locally identified from first-
            and second-order moments), a :class:`FlexpyirtWarning` is emitted and ``m2``,
            ``p``, RMSEA, its CI, ``tli`` and ``cfi`` are ``NaN`` (``df`` and ``srmsr`` remain
            finite).

        Raises
        ------
        SpecificationError
            For bifactor, two-tier, ``EmpiricalHistogram`` or ``NormalMixture`` models, a
            multiple-group ``DavidianCurve`` model, weighted fits, invalid ``ci`` or group
            labels, fewer than 2 items or than 2 respondents in a group, or an item or item pair
            that nobody answered (in some group).
        """
        check_precision()
        check_progress(progress)
        self._require_unweighted("m2()")
        # The Jacobian is over the free parameters that df counts (DESIGN.md §41.7).
        fit = self._unrotated
        model = fit._model
        model.require_unidimensional_copulas("m2()")
        if model.is_reduced:
            raise SpecificationError(
                "m2() does not support bifactor or two-tier models yet (with_factors() models "
                "are supported)."
            )
        if (
            model.is_empirical_histogram
            or model.is_mixture
            or (model.is_multigroup and model.is_davidian)
        ):
            raise SpecificationError(
                "m2() supports Normal latent distributions (and single-group DavidianCurve) only."
            )
        if isinstance(ci, bool) or not isinstance(ci, (int, float)) or not (0.0 < float(ci) < 1.0):
            raise SpecificationError(f"ci must be strictly between 0 and 1, got {ci!r}.")
        ci_f = float(ci)
        y = coerce_responses(data, model, item_names=item_names)
        if y.shape[1] < 2:
            raise SpecificationError("m2() requires at least 2 items.")
        codes, group_names = coerce_groups(group, model, y.shape[0], require_all=True)
        sizes = np.bincount(codes, minlength=len(group_names))
        if (sizes < 2).any():
            where = (
                f" in group {group_names[int(np.argmin(sizes))]!r}" if model.is_multigroup else ""
            )
            raise SpecificationError(f"m2() requires at least 2 respondents{where}.")
        x = coerce_covariates(covariates, model, y.shape[0])
        if x is not None and (y < 0).any():
            raise SpecificationError(
                "m2() for a latent-regression model needs complete data: with missing responses "
                "the expected margin of the respondents to an item or pair depends on who they "
                "are, which the MCAR rescaling of Gamma does not cover (DESIGN.md §34.14)."
            )

        with progress_line("M2", enabled=progress) as line:
            line.update("compiling", force=True)
            compiled = compile_problem(
                model, y, codes, fit.parameters, fit._quadrature, covariates=x
            )
            n_categories = [m.kernel.n_categories for _, m in model.items]
            res = _m2.m2_statistic(
                compiled.problem,
                jnp.asarray(fit._eta),
                y,
                n_params=fit.n_params,
                n_categories=n_categories,
                groups=codes,
                item_names=[name for name, _ in model.items],
                level=ci_f,
                line=line,
            )
            line.close("done")
        lo_col, hi_col = _m2.ci_column_names(ci_f)
        srmsr_cols = (
            {f"srmsr_{g}": v for g, v in zip(group_names, res.srmsr_by_group, strict=True)}
            if model.is_multigroup
            else {"srmsr": res.srmsr}
        )
        return pd.DataFrame(
            [
                {
                    "m2": res.m2,
                    "df": res.df,
                    "p": res.p,
                    "rmsea": res.rmsea,
                    lo_col: res.rmsea_lower,
                    hi_col: res.rmsea_upper,
                    **srmsr_cols,
                    "tli": res.tli,
                    "cfi": res.cfi,
                }
            ]
        )

    def dif(
        self,
        data: Any = None,
        *,
        group: Any = None,
        items: Iterable[str],
        params: Sequence[str] | None = None,
        scheme: DIFScheme = "add",
        test: DIFTest = "likelihood_ratio",
        p_adjust: PAdjust = "holm",
        item_names: list[str] | None = None,
        progress: bool = True,
    ) -> pd.DataFrame:
        r"""Likelihood-ratio or Wald DIF tests across the groups of a multiple-group model.

        With ``test="likelihood_ratio"`` (DESIGN.md §16.2), refits the model for each item with
        its ``params`` made equal across groups (``scheme="add"``, from this fit as the
        baseline) or freed in every group (``scheme="drop"``), with the same estimation settings
        and quadrature, and compares the marginal log-likelihoods (Thissen, Steinberg & Wainer,
        1993). The change is made to whole equality classes, so the two models are nested
        whatever other equalities the model has: ``"add"`` also makes equal the parameters that
        are tied to the tested ones, and ``"drop"`` keeps the equalities inside each group
        (DESIGN.md §16.26):

        .. math::
            X^2 = 2\,(\ell_{\text{free}} - \ell_{\text{constrained}}),\qquad
            df = |k_{\text{base}} - k_{\text{new}}|,\qquad p = P(\chi^2_{df} > X^2).

        With ``test="wald"`` (DESIGN.md §16.22; ``scheme="add"`` only), no refit: the
        contrasts :math:`\mathbf L\boldsymbol\eta` between the item's parameters in the
        groups are tested with the covariance matrix :math:`\mathbf V` of this fit (Wald, 1943;
        Lord, 1980), as mirt's ``DIF(Wald = TRUE)``:

        .. math::
            W=(\mathbf L\boldsymbol\eta)^\top(\mathbf L\mathbf V\mathbf L^\top)^{-1}
              (\mathbf L\boldsymbol\eta),\qquad df=\text{rows of }\mathbf L.

        Parameters
        ----------
        data : DataFrame or array-like, optional
            The responses this result was fitted to (required for the likelihood-ratio test).
        group : array-like, optional
            Group label of each row (as passed to :func:`~flexpyirt.fit`; required for the
            likelihood-ratio test).
        items : iterable of str
            Items to test, one refit each for the likelihood-ratio test.
        params : sequence of str, optional
            Internal parameters to test (default: every parameter of each item).
        scheme : {"add", "drop"}, default "add"
            ``"add"`` constrains the item's parameters to equality; ``"drop"`` frees them.
        test : {"likelihood_ratio", "wald"}, default "likelihood_ratio"
            The Wald test needs ``vcov`` (``fit(..., se=...)``). It is on flexpyirt's natural
            parameters, so 3PL/4PL ``g`` / ``u`` give a different statistic from mirt's (logit
            scale there).
        p_adjust : {"holm", "BH", "none"}, default "holm"
            Multiple-testing adjustment of ``adj_p`` over the tested items (Holm, 1979;
            Benjamini & Hochberg, 1995); ``"holm"`` is mirt's default.
        item_names : list of str, optional
            Column names when ``data`` is an array.
        progress : bool, default True
            If ``True``, show which refit is running on ``sys.stderr`` (likelihood-ratio test).

        Returns
        -------
        DataFrame
            Likelihood ratio: one row per item: ``item``, ``converged``, ``aic``, ``sabic``,
            ``hq``, ``bic`` (information criteria of the model with the item free minus the
            constrained one, as mirt's ``DIF()``; negative values favour DIF), ``x2``, ``df``,
            ``p`` and ``adj_p``. Wald: ``item``, ``x2`` (the statistic :math:`W`), ``df``,
            ``p`` and ``adj_p``.

        Raises
        ------
        SpecificationError
            For single-group models, MAP fits with priors, unknown items or parameters, an item
            with nothing to test under ``scheme``, a Wald test without ``vcov`` or with
            ``scheme="drop"``, or a likelihood-ratio test without ``data`` / ``group``.
        IdentificationError
            If a refitted model is not identified (e.g. freeing the only anchors).

        See Also
        --------
        flexpyirt.dif_screen : screen every item with anchor purification.
        flexpyirt.dif_effect_sizes : signed / unsigned differences, ESSD and RMSD.
        """
        from flexpyirt._dif import dif_tests

        return dif_tests(
            self,
            data,
            group=group,
            items=items,
            params=params,
            scheme=scheme,
            test=test,
            p_adjust=p_adjust,
            item_names=item_names,
            progress=progress,
        )

    def _model_label(self) -> str:
        """Concise description of item models in the specification."""
        counts: dict[str, int] = {}
        for _, m in self._model.items:
            tag = (
                f"{m.name}({m.kernel.n_categories})"
                if m.name in ("GRM", "GPCM", "PCM", "Nominal")
                else m.name
            )
            counts[tag] = counts.get(tag, 0) + 1
        if len(counts) == 1:
            return next(iter(counts))
        return ", ".join(f"{name} ({count})" for name, count in counts.items())

    def _groups_label(self) -> str:
        """Concise description of the model's groups."""
        groups = [g for g, _ in self._model.resolved_groups()]
        if self._model.is_multigroup:
            return f"{len(groups)} ({', '.join(groups)})"
        return "1 (single group)"

    def _convergence_label(self) -> str:
        """Concise description of convergence, iterations, and EM map evaluations."""
        status = "Converged" if self.converged else "NOT converged"
        if isinstance(self._method, MHRM):
            detail = ""
            if "stage" in self.history:
                counts = sorted(self.history["stage"].value_counts().items())
                detail = " (" + ", ".join(f"stage {k}: {v}" for k, v in counts) + ")"
            return f"MH-RM {status.lower()} after {self.n_iter} cycles{detail}"
        if isinstance(self._method, SOMALA):
            return f"SOMALA {status.lower()} after {self.n_iter} epochs"
        evals = f"{self.n_em_evaluations} EM evaluations"
        if self.n_safeguards > 0:
            # n_safeguards counts restarts under Anderson acceleration (DESIGN.md §15.50).
            anderson = isinstance(self._method, BAEM) and self._method.anderson
            what = "Anderson restarts" if anderson else "SQUAREM safeguards"
            evals += f", {self.n_safeguards} {what}"
        if self._n_warmup_iter > 0:
            evals += f", after {self._n_warmup_iter} float32 warmup iterations"
        if isinstance(self._method, BAEM) and self._method.e_step_dtype is not None:
            evals += f", {self._method.e_step_dtype} E-step"
        if self._dtype != "float64":
            evals += f", {self._dtype}"
        return f"{status} ({self.n_iter} iterations, {evals})"

    def _quadrature_label(self) -> str:
        """Concise description of the quadrature grid."""
        quad = self._quadrature
        d = self._model.n_factors
        if self._model.is_reduced:
            kind = "Gauss-Hermite" if quad.kind == "gauss_hermite" else "equispaced"
            dim = self._model.quadrature_dimension
            label = "bifactor" if self._model.bifactor else "two-tier"
            return (
                f"{quad.n_points}^{dim} = {quad.n_points**dim} {kind} nodes per specific factor "
                f"on [{quad.lower:g}, {quad.upper:g}]^{dim} ({label} dimension reduction)"
            )
        if quad.kind == "qmc":
            return f"{quad.n_points} quasi-Monte Carlo (Halton) nodes in {d} dimensions"
        if d == 1:
            return f"{quad.n_points} equispaced nodes on [{quad.lower:g}, {quad.upper:g}]"
        total = quad.n_points**d
        return (
            f"{quad.n_points}^{d} = {total} product equispaced nodes "
            f"on [{quad.lower:g}, {quad.upper:g}]^{d}"
        )

    def _factors_label(self) -> str:
        """Concise description of latent factors for multidimensional models."""
        fnames = self._model.factor_names
        if self._model.bifactor:
            return f"bifactor: general {fnames[0]}; specific {', '.join(fnames[1:])}"
        if self._model.n_primary_factors:
            n_primary = self._model.n_primary_factors
            return (
                f"two-tier: primary {', '.join(fnames[:n_primary])}; "
                f"specific {', '.join(fnames[n_primary:])}"
            )
        return f"{len(fnames)} ({', '.join(fnames)})"

    def summary(self, *, digits: int = 4, rotation: str | None = None) -> str:
        """Return a readable plain-text summary of the fitted model.

        Includes the model specification, sample/item/parameter counts, groups, convergence and
        EM evaluation counts, log-likelihood, log-posterior, AIC and BIC (with a note when priors
        are active), the latent distribution table, and the item parameter table with standard
        errors (including delta-method ``b_se`` / ``bk_se`` for unidimensional models). For an
        exploratory fit it ends with the rotated standardized loadings, communalities and factor
        correlations (DESIGN.md §41.7).

        Parameters
        ----------
        digits : int, default 4
            Number of decimal places for floating-point values.
        rotation : str, optional
            Rotation of the loadings of an exploratory fit (default ``"oblimin"``, as mirt's
            ``summary()``; ``"none"`` for the unrotated loadings). Only for exploratory fits.

        Returns
        -------
        str
        """
        if isinstance(digits, bool) or not isinstance(digits, int) or digits < 0:
            raise SpecificationError(f"digits must be a non-negative integer, got {digits!r}.")
        exploratory = self._model.exploratory and self._rotation is None
        if rotation is not None and not exploratory:
            raise SpecificationError("summary(rotation=) is only for unrotated exploratory fits.")
        est_kind = "MAP, priors active" if self._has_priors else "MMLE"
        se_label = self._se_label()
        quad_label = self._quadrature_label()
        aic_val = self._aic_value()
        bic_val = self._bic_value()

        def _fmt(v: float) -> str:
            return f"{v:.{digits}f}"

        latent_str = self.latent.to_string(index=False, float_format=_fmt, na_rep="NaN")
        items_str = self.items.to_string(index=False, float_format=_fmt, na_rep="NaN")

        lines = [
            "flexpyirt FitResult",
            "===================",
            f"Model:          {self._model_label()} ({est_kind})",
            f"Data:           {self._data_label()}",
            *(
                [f"Factors:        {self._factors_label()}"]
                if self._model.is_multidimensional
                else []
            ),
            f"Groups:         {self._groups_label()}",
            f"Convergence:    {self._convergence_label()}",
            f"SE method:      {se_label}",
            f"Quadrature:     {quad_label}",
            *(
                [
                    f"Rotation:       {self._rotation.rotation.method} "
                    f"({'oblique' if self._rotation.rotation.oblique else 'orthogonal'})"
                ]
                if self._rotation is not None
                else []
            ),
            *(
                [f"Anchor items:   {', '.join(self._model.anchor_items)} (exploratory)"]
                if exploratory
                else []
            ),
            "",
            "Fit statistics",
            "--------------",
            f"Log-likelihood: {_format_fit_value(self.loglik, digits)}",
            f"Log-posterior:  {_format_fit_value(self.log_posterior, digits)}",
            f"AIC:            {aic_val:.{digits}f}",
            f"BIC:            {bic_val:.{digits}f}",
        ]
        if self._has_priors:
            lines.append(_PRIORS_IC_NOTE)
        if self._model.is_empirical_histogram:
            latent_title = "Latent distribution (EmpiricalHistogram)"
        elif self._model.is_davidian:
            latent_title = (
                f"Latent distribution (DavidianCurve, degree={self._model.davidian_degree})"
            )
        elif self._model.is_mixture:
            latent_title = (
                "Latent distribution "
                f"(NormalMixture, n_components={self._model.mixture_components})"
            )
        else:
            latent_title = "Latent distribution"
        lines.extend(
            [
                "",
                latent_title,
                "-" * len(latent_title),
                latent_str,
            ]
        )
        copulas = self.copulas
        if copulas is not None:
            copula_title = "Testlet copulas"
            lines.extend(
                [
                    "",
                    copula_title,
                    "-" * len(copula_title),
                    copulas.to_string(index=False, float_format=_fmt, na_rep="NaN"),
                ]
            )
        if self.latent_weights is not None:
            weights_str = self.latent_weights.to_string(
                index=False, float_format=_fmt, na_rep="NaN"
            )
            lines.extend(
                [
                    "",
                    "Empirical histogram weights",
                    "---------------------------",
                    weights_str,
                ]
            )
        lines.extend(
            [
                "",
                "Item parameters",
                "---------------",
                items_str,
            ]
        )
        if exploratory:
            rot = "oblimin" if rotation is None else rotation
            lo = self.loadings(rotation=rot)
            table = lo.pattern.copy()
            table["h2"] = lo.communality
            title = f"Standardized loadings (rotation: {rot})"
            lines.extend(
                [
                    "",
                    title,
                    "-" * len(title),
                    table.to_string(float_format=_fmt),
                    "",
                    "Factor correlations",
                    "-------------------",
                    lo.phi.to_string(float_format=_fmt),
                ]
            )
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        """Return an HTML rendering of the summary for Jupyter notebooks (no external assets)."""
        digits = 4
        est_kind = "MAP, priors active" if self._has_priors else "MMLE"
        se_label = self._se_label()
        quad_label = self._quadrature_label()

        meta_rows = [
            ("Model", f"{self._model_label()} ({est_kind})"),
            ("Data", self._data_label()),
            *([("Factors", self._factors_label())] if self._model.is_multidimensional else []),
            ("Groups", self._groups_label()),
            ("Convergence", self._convergence_label()),
            ("SE method", se_label),
            ("Quadrature", quad_label),
            ("Log-likelihood", _format_fit_value(self.loglik, digits)),
            ("Log-posterior", _format_fit_value(self.log_posterior, digits)),
            ("AIC", f"{self._aic_value():.{digits}f}"),
            ("BIC", f"{self._bic_value():.{digits}f}"),
        ]
        meta_html = "".join(
            f"<tr><th>{html.escape(k)}</th><td>{html.escape(v)}</td></tr>" for k, v in meta_rows
        )
        note_html = (
            f'<div class="flexpyirt-note">{html.escape(_PRIORS_IC_NOTE)}</div>'
            if self._has_priors
            else ""
        )
        if self._model.is_empirical_histogram:
            latent_heading = "Latent distribution (EmpiricalHistogram)"
        elif self._model.is_davidian:
            latent_heading = (
                f"Latent distribution (DavidianCurve, degree={self._model.davidian_degree})"
            )
        elif self._model.is_mixture:
            latent_heading = (
                "Latent distribution "
                f"(NormalMixture, n_components={self._model.mixture_components})"
            )
        else:
            latent_heading = "Latent distribution"
        latent_html = _frame_to_html_table(self.latent, digits=digits)
        weights_section = (
            "<h4>Empirical histogram weights</h4>"
            f"{_frame_to_html_table(self.latent_weights, digits=digits)}"
            if self.latent_weights is not None
            else ""
        )
        items_html = _frame_to_html_table(self.items, digits=digits)
        copulas = self.copulas
        copulas_section = (
            f"<h4>Testlet copulas</h4>{_frame_to_html_table(copulas, digits=digits)}"
            if copulas is not None
            else ""
        )
        return (
            f"{_HTML_STYLE}"
            '<div class="flexpyirt-result">'
            '<div class="flexpyirt-header">flexpyirt FitResult</div>'
            f'<table class="flexpyirt-meta"><tbody>{meta_html}</tbody></table>'
            f"{note_html}"
            f"<h4>{html.escape(latent_heading)}</h4>"
            f"{latent_html}"
            f"{copulas_section}"
            f"{weights_section}"
            "<h4>Item parameters</h4>"
            f"{items_html}"
            "</div>"
        )

    def __repr__(self) -> str:
        """Short text summary."""
        status = "converged" if self.converged else "NOT converged"
        post = f", log_posterior={self.log_posterior:.4f}" if self._has_priors else ""
        return (
            f"FitResult(loglik={self.loglik:.4f}{post}, n_params={self.n_params}, "
            f"n_obs={self.n_obs}, {status} in {self.n_iter} iterations, se={self.se_method})"
        )

    # ---- JSON I/O ----------------------------------------------------------------------------

    def to_json(
        self,
        path: str | os.PathLike[str] | None = None,
        *,
        indent: int | None = 2,
    ) -> str:
        """Serialize this result to a strict JSON string, optionally writing it to ``path``.

        Writes plain, versioned RFC 8259 JSON (no ``pickle``) with top-level
        ``"format": "flexpyirt.FitResult"``, the current ``"schema_version"``, and the ``flexpyirt``
        version (DESIGN.md §15.26–§15.28). Finite IEEE-754 float64 values are written as
        ``repr``-exact JSON numbers and non-finite values (``NaN``, ``+inf``, ``-inf``) are
        encoded explicitly as ``"NaN"``, ``"Infinity"``, and ``"-Infinity"`` in float-typed
        fields so the output is valid strict JSON and round-trips bit-for-bit.

        Parameters
        ----------
        path : str or os.PathLike, optional
            If provided, also write the UTF-8 JSON text to this path.
        indent : int or None, default 2
            Indentation level passed to :func:`json.dumps` (``None`` for compact output).

        Returns
        -------
        str
            The serialized JSON string.

        Raises
        ------
        SpecificationError
            If ``indent`` is invalid or the result contains an unregistered model/prior type.
        """
        self._require_unrotated("to_json()")
        return dump_fit_result(self, path=path, indent=indent)

    @classmethod
    def from_json(cls, source: str | os.PathLike[str]) -> FitResult:
        """Load a :class:`FitResult` from a JSON file path or JSON string without refitting.

        Reconstructs the model specification, validated parameter table (including estimates, SEs,
        and priors), covariance matrix, convergence history, quadrature grid, and estimation
        settings through explicit name registries (never ``eval`` or ``pickle``; DESIGN.md
        §15.26–§15.28). Computes in the precision JAX runs in when it is loaded (``float64`` with
        ``jax_enable_x64``, else ``float32``; DESIGN.md §44).

        Parameters
        ----------
        source : str or os.PathLike
            Path to a UTF-8 JSON file written by :meth:`to_json`, or the JSON string itself.

        Returns
        -------
        FitResult
            Reconstructed result supporting all attributes, summaries, and :meth:`score`.

        Raises
        ------
        SpecificationError
            If ``source`` is not valid strict JSON, has an unknown format tag, schema version,
            or registered type name, or fails internal consistency validation.
        FileNotFoundError
            If ``source`` refers to a file path that does not exist.
        """
        return load_fit_result(source)
