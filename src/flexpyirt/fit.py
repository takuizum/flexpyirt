"""Estimation entry point."""

from __future__ import annotations

import time
import warnings
from dataclasses import replace
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from flexpyirt import _batch, _core, _progress, _robust_se, _verbose
from flexpyirt._compile import (
    LATENT_ITEM,
    Prepared,
    compile_problem,
    compress_patterns,
    meat_patterns,
    pattern_bucket,
    prepare,
)
from flexpyirt._core import _expand
from flexpyirt._precision import check_precision, full_precision, x64_enabled
from flexpyirt.errors import (
    ConvergenceWarning,
    FixedLatentWarning,
    FlexpyirtWarning,
    HeywoodWarning,
    SpecificationError,
)
from flexpyirt.items import ItemKernel, NominalKernel
from flexpyirt.latent import mixture_components, mixture_param_names
from flexpyirt.method import BAEM, MHRM, SOMALA
from flexpyirt.model import Model
from flexpyirt.quadrature import Quadrature
from flexpyirt.result import FitResult, _is_prng_key

__all__ = ["fit"]

SEMethod = Literal["oakes", "hessian", "sandwich", "crossprod", "louis"]
_SE_METHODS: tuple[str, ...] = ("oakes", "hessian", "sandwich", "crossprod")

HEYWOOD_BOUND_TOL = 1e-4
"""Distance to a finite bound below which a free parameter is reported as a boundary solution."""
HEYWOOD_MAX_SLOPE = 20.0
"""Absolute slope above which a free slope is reported as diverging."""
NOMINAL_MIN_SLOPE = 1e-3
"""Slope norm below which a nominal item with a free slope is reported as degenerate."""
NOMINAL_MAX_PARAM = 50.0
"""Absolute ``ak`` or ``d`` above which a nominal item is reported as degenerate."""
MIXTURE_MIN_WEIGHT = 1e-3
"""Mixing proportion below which a ``NormalMixture`` component is reported as degenerate."""
MIXTURE_COLLAPSE_TOL = 1e-3
"""Mean and variance distance below which two mixture components are reported as collapsed."""
SQUAREM_FALLBACK_WARN_MIN = 5
"""Minimum full fallbacks to ``theta_2`` before warning about frequent SQUAREM fallbacks."""
SQUAREM_FALLBACK_WARN_RATE = 0.5
"""Fallback fraction above which a ``ConvergenceWarning`` is emitted on a converged fit."""

START_TIE_TOL = 1e-6
"""Absolute log-posterior difference below which two multi-start solutions are ties."""
START_TIE_RTOL = 1e-10
"""Relative log-posterior difference below which two multi-start solutions are ties."""

_STATIC_EM_ARGS = ("max_iter", "n_newton", "unconstrained", "mixture", "on_iteration", "track")
_em = jax.jit(_core.em, static_argnames=_STATIC_EM_ARGS)
_squarem = jax.jit(_core.squarem, static_argnames=_STATIC_EM_ARGS)
_anderson = jax.jit(_core.anderson, static_argnames=_STATIC_EM_ARGS)
_information = {
    "oakes": jax.jit(_core.information_oakes),
    "hessian": jax.jit(_core.information_hessian),
    "crossprod": jax.jit(_robust_se.information_cross_product),
}
_oakes_and_cross_product = jax.jit(_core.information_oakes_and_cross_product)
_score_cross_product = jax.jit(_robust_se.score_cross_product)
_score_cluster_cross_product = jax.jit(
    _robust_se.score_cluster_cross_product, static_argnames=("n_clusters",)
)
_prior_curvature = jax.jit(lambda prob, eta: -jax.hessian(lambda e: _core.log_prior(prob, e))(eta))


def _warn_fixed_latent(spec: Model, table: pd.DataFrame, *, stacklevel: int) -> None:
    """Warn when fixed items set the scale but the reference group's moments stay fixed (§52).

    An item counts as fixed when :meth:`Model.fix` fixed one of its intercepts and ``table`` has
    none of its slopes free. Models that cannot free the moments this way are not checked.
    """
    if (
        not spec.fixed
        or spec.is_empirical_histogram  # the constraints are dropped automatically (§15.34)
        or spec.is_reduced
        or spec.exploratory
        or spec.has_latent_regression
        or spec.has_item_design
    ):
        return
    user_fixed = {(item, param) for item, param, _ in spec.fixed}
    rows = table[table["group"] == spec.resolved_groups()[0][0]]
    factors: set[int] = set()
    for name, item_model in spec.items:
        kernel = spec.item_kernel(item_model)
        if not any((name, p) in user_fixed for p in kernel.intercept_params):
            continue
        item = rows[rows["item"] == name]
        slopes = item[item["param"].isin(kernel.slope_params)]
        if slopes["free"].any():
            continue
        factors.update(m for m in spec.item_factors(name) if (slopes["value"] != 0).any())
    if not factors:
        return
    latent = rows[rows["item"] == LATENT_ITEM]
    multi = spec.is_multidimensional
    names = [
        f"{moment}_{m + 1}" if multi else moment
        for m in sorted(factors)
        for moment in ("mean", "var")
    ]
    held = latent[latent["param"].isin(names) & ~latent["free"]]
    if held.empty:
        return
    values = ", ".join(f"{p}={v:g}" for p, v in zip(held["param"], held["value"], strict=True))
    if spec.is_multigroup:
        hint = "give that group Normal.free() in with_groups()"
    elif multi:
        hint = "set free=True on those rows of parameter_table() and pass it as table="
    else:
        hint = "use with_latent(Normal.free())"
    warnings.warn(
        f"Item parameters are fixed, but the latent distribution of the reference group is held "
        f"at {values}. Fixed items already set the scale: to estimate the population, {hint}. "
        "If the fixed moments are intended, filter FixedLatentWarning.",
        FixedLatentWarning,
        stacklevel=stacklevel,
    )


@full_precision
@_verbose.reports
def fit(
    spec: Model,
    data: Any,
    *,
    group: Any = None,
    table: pd.DataFrame | None = None,
    item_names: list[str] | None = None,
    method: BAEM | MHRM | SOMALA | None = None,
    quadrature: Quadrature | None = None,
    se: SEMethod | None = "oakes",
    weights: Any = None,
    cluster: Any = None,
    covariates: Any = None,
    n_starts: int = 1,
    start_scale: float = 0.5,
    key: jax.Array | None = None,
    progress: bool = True,
    verbose: bool | int = False,
    track: Literal["params"] | None = None,
) -> FitResult:
    r"""Estimate an IRT model by MMLE or MAP with Bock–Aitkin EM.

    Bock & Aitkin (1981). When item-parameter priors are attached via :meth:`Model.prior` (or the
    ``prior`` column of ``table``), EM finds the Bayes modal (MAP) estimate on the natural
    parameter scale without a Jacobian term (DESIGN.md §4.7). Standard errors come from Oakes'
    identity (Oakes, 1999) or the direct Hessian of the log-likelihood (or log posterior with
    priors), both by automatic differentiation (DESIGN.md §4.8). ``se="sandwich"`` and
    ``se="crossprod"`` use the cross-product of the per-pattern scores (DESIGN.md §17.5); with
    ``weights`` or ``cluster``, ``se="sandwich"`` is the design-based (cluster-robust) covariance
    (DESIGN.md §17.6).

    Parameters
    ----------
    spec : Model
        Model specification.
    data : DataFrame or array-like
        Responses (persons × items) coded ``0..K-1``; NaN, None and NA are missing (MAR).
        Numeric strings are read as numbers; any other cell raises
        :class:`~flexpyirt.errors.SpecificationError`. Columns must be exactly the model's items.
    group : array-like, optional
        Group label of each row for a multiple-group model (see ``Model.with_groups``). A label
        belongs to the group named ``str(label)``, so integer labels are accepted. Different
        labels with the same name (``1`` and ``"1"``) and missing labels raise
        :class:`~flexpyirt.errors.SpecificationError`.
    table : DataFrame, optional
        Edited parameter table from ``spec.parameter_table(data)``; takes precedence over
        ``spec``.
    item_names : list of str, optional
        Column names when ``data`` is an array.
    method : BAEM, MHRM or SOMALA, optional
        Estimation method: Bock–Aitkin EM settings (default ``BAEM()``), or :class:`MHRM` for
        Metropolis–Hastings Robbins–Monro estimation (Cai, 2010; DESIGN.md §42), which needs
        ``key`` and supports multidimensional normal models (one or more groups) with 2PL, GRM
        and GPCM items, or :class:`SOMALA` for stochastic optimisation by MALA with minibatches
        (Oka, Chen & Moustaki, 2025; DESIGN.md §46) under the same conditions. With MH-RM and
        SOMALA, ``quadrature`` is the quadrature of the result (its ``loglik``,
        scores and other methods; default: the product grid for up to 3 factors,
        :meth:`Quadrature.qmc` for 4–5 and :meth:`Quadrature.adaptive_qmc` beyond) and
        ``se`` is ``"louis"`` (the default ``"oakes"`` is read as ``"louis"``) or ``None``.
    quadrature : Quadrature, optional
        Quadrature grid (default: 61 points on [-6, 6] for 1 factor, 31 per dimension for 2
        factors, and 15 per dimension for 3 factors, matching mirt's defaults). With BA-EM and
        a model with more factors there is no default: pass :meth:`Quadrature.qmc` (up to 6
        factors) or :meth:`Quadrature.adaptive_qmc` (up to 9).
    se : {"oakes", "hessian", "sandwich", "crossprod", "louis"} or None
        Standard-error method, or ``None`` to skip. ``"louis"`` is only for ``method=MHRM()``
        and ``method=SOMALA()``:
        Louis' (1982) identity with Monte Carlo averages from the sampler at the estimate.
        ``"oakes"`` (Oakes, 1999) and ``"hessian"`` invert the observed information :math:`H`.
        ``"crossprod"`` inverts the cross-product of the per-pattern scores :math:`B=\sum_p c_p s_p
        s_p^\top` (mirt ``SE.type = "crossprod"``), and ``"sandwich"`` is the robust covariance
        :math:`H^{-1}BH^{-1}` (Huber, 1967; White, 1982; mirt ``SE.type = "sandwich"``), which stays
        valid when the model is misspecified. With priors, the prior curvature is added to :math:`B`
        as it is to :math:`H`. Both are unavailable for ``DavidianCurve`` and ``NormalMixture``
        latent distributions and for bifactor and two-tier models. With ``weights``, ``"sandwich"``
        uses :math:`B=\sum_i w_i^2 s_i s_i^\top`, the design-based variance of a weighted estimator
        (Binder, 1983), whereas ``"crossprod"`` (like mirt) uses :math:`\sum_i w_i s_i s_i^\top`;
        with ``cluster``, the scores are summed within clusters (see ``cluster``).
    weights : array-like, optional
        Sampling (survey) weights, one finite non-negative number per row (mirt
        ``survey.weights``). The estimates maximize the weighted marginal log-likelihood
        :math:`\sum_i w_i\log L_i` (DESIGN.md §17.4). Weights are used as given (not rescaled):
        ``loglik``, AIC and BIC are on the scale of the weights, and BIC uses
        :math:`\log\sum_i w_i`. Rows with weight 0 are ignored. Integer weights are equivalent
        to repeating rows. With weights, ``se="oakes"``, ``se="hessian"`` and
        ``se="crossprod"`` estimate the inverse information of the weighted log-likelihood, which
        is a valid variance estimate only for frequency weights (repeated rows), not for sampling
        weights; a ``FlexpyirtWarning`` says so. Use ``se="sandwich"`` for sampling weights.
    cluster : array-like, optional
        Cluster label of each row (for example the school), any hashable values of one type
        (``1`` mixed with ``"1"`` or ``1.0`` is an error), for the cluster-robust sandwich
        (requires ``se="sandwich"``). The weighted scores
        :math:`w_i s_i` are summed within each cluster, :math:`u_c=\sum_{i\in c}w_i s_i`, and
        the middle matrix is :math:`\frac{G}{G-1}\sum_c u_c u_c^\top` over the :math:`G`
        clusters (Binder, 1983; Williams, 2000). At least two clusters are required. Clusters
        may span the groups of a multiple-group model.
    covariates : DataFrame or array-like, optional
        Person covariates of a latent regression declared with
        :meth:`Model.with_latent_regression` (required then, and an error otherwise): a
        DataFrame holding the declared columns, or an ``(N, C)`` array in their order, numeric
        and finite (DESIGN.md §34). Each respondent's latent trait has the prior
        :math:`N(\mu+\mathbf x_i^\top\boldsymbol\beta,\sigma^2)` (Mislevy, 1985); the
        coefficients are the ``beta_<covariate>`` columns of :attr:`FitResult.latent`. Rows are
        compressed only when both the responses and the covariates are equal, so with
        continuous covariates the cost grows with the number of respondents. Only
        ``se="oakes"``, ``se="hessian"`` or ``None``.
    n_starts : int, default 1
        Number of starting values for multi-start estimation. With ``n_starts > 1``, start 1 is
        the usual starting value and starts :math:`2,\dots,M` perturb every free parameter by
        :math:`N(0, s^2)` noise (``s = start_scale``) on its unconstrained scale (identity for
        unbounded parameters, :math:`\log` or :math:`\operatorname{logit}` of the distance to
        its bounds). All starts are estimated together in one batched computation and the
        result is the solution with the largest log posterior among the converged starts (among
        all starts if none converged); ``FitResult.starts`` lists every start. Useful for
        models with local maxima, such as ``NormalMixture`` latent distributions, 3PL/4PL and
        nominal items.
    start_scale : float, default 0.5
        Standard deviation :math:`s` of the start perturbations (unconstrained scale).
    key : jax.Array, optional
        JAX PRNG key (e.g. ``jax.random.key(0)``) for the start perturbations; required when
        ``n_starts > 1``, and for the sampler of ``method=MHRM()`` and ``method=SOMALA()``. The
        perturbations and the stochastic fits are deterministic given ``key``.
    progress : bool, default True
        If ``True``, show the EM iteration, log-likelihood and largest parameter change on
        ``sys.stderr`` while fitting (one line, rewritten in place), then a summary line, and a
        line while the standard errors are computed. The estimates are the same either way.
    verbose : bool or int, default False
        Report the estimator's internal state through the ``"flexpyirt"`` :mod:`logging` logger.
        ``1`` (or ``True``): one line per stage (data and model sizes, each EM run's convergence,
        iterations, log-likelihood and last change, warmup, starts, standard errors, timings);
        MH-RM and SOMALA report their stages. ``2``: also one line per EM iteration (log-likelihood,
        its increase, largest change, EM maps), MH-RM cycle or SOMALA epoch (gain or step size,
        acceptance, largest change). Without a handler configured, the lines go to
        ``sys.stderr``. Independent of ``progress``; the estimates are the same either way, and
        ``0`` and ``1`` run the same compiled EM program (DESIGN.md §50).
    track : {"params"} or None, default None
        ``"params"`` keeps the free-parameter vector after every iteration (BA-EM), MH-RM cycle
        or SOMALA epoch in :attr:`FitResult.trace`, one row per row of ``history``, to see which
        parameters are still moving. With ``BAEM`` the device holds a buffer of ``max_iter`` rows
        of the free parameters, so it raises :class:`SpecificationError` above 256 MiB, and for
        ``EmpiricalHistogram``, ``n_starts > 1``, adaptive QMC and item designs. The estimates
        are the same either way (DESIGN.md §51).

    Returns
    -------
    FitResult

    Raises
    ------
    SpecificationError, IdentificationError
        If the specification is invalid, before estimation starts.

    Warns
    -----
    PrecisionWarning
        Once per process: when JAX runs in 32-bit mode (``jax_enable_x64`` off), so the fit
        computes in ``float32``; or when it computes in ``float64`` on a GPU or TPU, where
        ``float32`` is usually much faster (DESIGN.md §44).

    Notes
    -----
    The fit computes in JAX's default float dtype: ``float64`` when ``jax_enable_x64`` is on,
    ``float32`` otherwise (JAX's default). flexpyirt never changes this setting. The R mirt
    comparisons hold for ``float64``; a ``float32`` fit agrees with it to about ``tol`` on typical
    models (:attr:`FitResult.dtype` records which was used).
    """
    check_precision()
    _progress.check_progress(progress)
    if track not in (None, "params"):
        raise SpecificationError(f"track must be None or 'params', got {track!r}.")
    if track is not None and not isinstance(method, (BAEM, MHRM, SOMALA, type(None))):
        raise SpecificationError(
            "track='params' is available for method=BAEM(), MHRM() and SOMALA() only."
        )
    if isinstance(method, (MHRM, SOMALA)):
        return _fit_mhrm(
            spec,
            data,
            method=method,
            group=group,
            table=table,
            item_names=item_names,
            quadrature=quadrature,
            se=se,
            weights=weights,
            cluster=cluster,
            covariates=covariates,
            n_starts=n_starts,
            key=key,
            progress=progress,
            track=track is not None,
        )
    if se == "louis":
        raise SpecificationError(
            "se='louis' is the information of the stochastic methods; use it with method=MHRM() "
            "or method=SOMALA()."
        )
    if se is not None and se not in _SE_METHODS:
        raise SpecificationError(
            f"Unknown se={se!r}; use 'oakes', 'hessian', 'sandwich', 'crossprod' or None "
            "('louis' with method=MHRM())."
        )
    if se in ("sandwich", "crossprod") and (spec.is_davidian or spec.is_mixture):
        latent_name = "DavidianCurve" if spec.is_davidian else "NormalMixture"
        raise SpecificationError(
            f"se={se!r} is not available with a {latent_name} latent distribution; "
            "use se='oakes' or se='hessian'."
        )
    if se in ("sandwich", "crossprod") and spec.is_reduced:
        raise SpecificationError(
            f"se={se!r} is not available for bifactor and two-tier models; "
            "use se='oakes' or se='hessian'."
        )
    if spec.has_latent_regression and quadrature is not None and quadrature.kind == "qmc":
        raise SpecificationError(
            "Latent regression needs a product quadrature grid; Quadrature.qmc() is not "
            "supported with it (DESIGN.md §34.12)."
        )
    _check_starts(n_starts, start_scale, key)
    if spec.has_item_design and (
        spec.is_empirical_histogram
        or (method is not None and (method.anderson or method.warmup_dtype))
    ):
        raise SpecificationError(
            "A model with an item design supports plain EM and SQUAREM (no Anderson acceleration "
            "or float32 warmup) and Normal, Davidian or mixture latent distributions "
            "(DESIGN.md §39)."
        )
    method = BAEM() if method is None else method
    if track is not None:
        _check_em_trace(spec, method, n_starts=n_starts, quadrature=quadrature)
    if n_starts > 1 and method.warmup_dtype is not None:
        raise SpecificationError(
            "fit(n_starts > 1) does not support BAEM(warmup_dtype=...); the starts are estimated "
            "together in float64. Use warmup_dtype=None or n_starts=1."
        )
    _check_reduced_precision(spec, method, n_starts=n_starts, quadrature=quadrature)
    if quadrature is None:
        quadrature = Quadrature.default(spec.quadrature_dimension)

    if cluster is not None and se != "sandwich":
        raise SpecificationError(
            f"cluster= is only used by se='sandwich' (the cluster-robust sandwich), not se={se!r}."
        )
    prep = prepare(
        spec,
        data,
        group=group,
        item_names=item_names,
        table=table,
        weights=weights,
        cluster=cluster,
        covariates=covariates,
    )
    final_table = prep.table
    _warn_fixed_latent(spec, final_table, stacklevel=5)
    if prep.weights is not None and se in ("oakes", "hessian", "crossprod"):
        warnings.warn(
            f"se={se!r} with weights= estimates the inverse information of the weighted "
            "log-likelihood. That is a valid variance estimate only when the weights are "
            "frequencies (repeated rows); under sampling weights use se='sandwich' (the "
            "design-based sandwich, optionally with cluster=).",
            FlexpyirtWarning,
            stacklevel=2,
        )
    if quadrature.kind == "adaptive_qmc":
        from flexpyirt import _adaptive

        _adaptive.check_adaptive(spec, prep, n_starts=n_starts, se=se)
        free_rows = final_table[final_table["free"]].drop_duplicates("free_id")
        eta0 = np.zeros(int(free_rows["free_id"].max()) + 1 if len(free_rows) else 0)
        eta0[free_rows["free_id"].to_numpy(dtype=int)] = free_rows["value"].to_numpy(dtype=float)
        return _adaptive.fit_adaptive(
            spec,
            prep,
            method=method,
            quadrature=quadrature,
            se=se,
            eta0=eta0,
            n_starts=n_starts,
            start_scale=start_scale,
            key=key,
        )
    compiled = compile_problem(
        spec,
        prep.y,
        prep.group,
        final_table,
        quadrature,
        weights=prep.weights,
        covariates=prep.covariates,
    )
    problem = compiled.problem
    if track is not None:
        _check_trace_size(
            method.max_iter, int(compiled.eta0.shape[0]), np.dtype(problem.nodes.dtype)
        )
    if _verbose.enabled(_verbose.INFO):
        _verbose.info(
            f"fit: {prep.y.shape[0]} respondents, {prep.y.shape[1]} items, "
            f"{spec.n_factors} factor(s), {len(spec.resolved_groups())} group(s), "
            f"{int(compiled.eta0.shape[0])} free parameters, {int(problem.counts.shape[0])} "
            f"response patterns, {int(problem.nodes.shape[0])} quadrature points "
            f"({quadrature.kind}), {np.dtype(problem.nodes.dtype).name}, se={se}"
        )
    if spec.has_item_design:
        from flexpyirt.item_design import fit_design

        return fit_design(
            spec,
            prep,
            compiled,
            method=method,
            quadrature=quadrature,
            se=se,
            n_starts=n_starts,
            start_scale=start_scale,
            key=key,
        )

    starts = None
    n_warmup_iter = 0
    if n_starts == 1:
        out, n_warmup_iter = _run_em(
            problem, compiled.eta0, method, progress=progress, track=track is not None
        )
    else:
        assert key is not None
        with _progress.progress_line(f"{n_starts} starts", enabled=progress) as line:
            # The starts run batched (vmap): no per-iteration callback, one line per stage.
            line.update("estimating all starts together", force=True)
            out, starts = _multi_start(problem, compiled.eta0, method, n_starts, start_scale, key)
            assert starts is not None
            line.close(
                f"{int(starts['converged'].sum())}/{n_starts} converged, best start "
                f"{int(starts.loc[starts['best'], 'start'].iloc[0])}, "
                f"log-lik {float(out.loglik):.4f}"
            )
        if _verbose.enabled(_verbose.INFO):
            for row in starts.itertuples():
                _verbose.debug(
                    f"start {row.start}: log-lik {row.loglik:.6f}, "
                    f"{'converged' if row.converged else 'not converged'} after {row.n_iter} "
                    "iterations"
                )
            _verbose.info(
                f"{n_starts} starts (estimated together): {int(starts['converged'].sum())} "
                f"converged, best start {int(starts.loc[starts['best'], 'start'].iloc[0])}, "
                f"log-lik {float(out.loglik):.6f}"
            )
    # An exploratory model fixes the latent distribution at N(0, I), the standard QMC proposal,
    # so the importance ratio is already 1 and one stage is exact for its nodes (§41.5).
    if quadrature.kind == "qmc" and quadrature.proposal_mean is None and not spec.exploratory:
        # Second stage (DESIGN.md §31): move the fixed nodes to the first stage's latent
        # distribution so the reweighting stays close to 1, and refit from its estimates (the
        # best start's, with n_starts > 1). The reported fit is the second stage.
        mean, cov = _qmc_proposal(problem, out.eta)
        quadrature = quadrature.with_proposal(mean, cov)
        _verbose.info("QMC: second stage, nodes moved to the first stage's latent distribution")
        compiled = compile_problem(
            spec,
            prep.y,
            prep.group,
            final_table,
            quadrature,
            weights=prep.weights,
            covariates=prep.covariates,
        )
        problem = compiled.problem
        out, n_warmup_iter = _run_em(
            problem, np.asarray(out.eta), method, progress=progress, track=track is not None
        )
    return _finish(
        spec,
        prep,
        problem,
        out,
        method=method,
        quadrature=quadrature,
        se=se,
        stacklevel=3,
        starts=starts,
        n_warmup_iter=n_warmup_iter,
        progress=progress,
        track=track is not None,
    )


def _fit_mhrm(
    spec: Model,
    data: Any,
    *,
    method: MHRM | SOMALA,
    group: Any,
    table: pd.DataFrame | None,
    item_names: list[str] | None,
    quadrature: Quadrature | None,
    se: str | None,
    weights: Any,
    cluster: Any,
    covariates: Any,
    n_starts: int,
    key: Any,
    progress: bool,
    track: bool = False,
) -> FitResult:
    """Fit by MH-RM (DESIGN.md §42) or SOMALA (§46).

    ``se="oakes"`` (the default of fit) means ``"louis"``.
    """
    from flexpyirt import _mhrm, _somala

    if se == "oakes":
        se = "louis"
    prep = prepare(
        spec,
        data,
        group=group,
        item_names=item_names,
        table=table,
        weights=weights,
        cluster=cluster,
        covariates=covariates,
    )
    _mhrm.check_mhrm(spec, prep, n_starts=n_starts, se=se, key=key, name=type(method).__name__)
    _warn_fixed_latent(spec, prep.table, stacklevel=6)
    free_rows = prep.table[prep.table["free"]].drop_duplicates("free_id")
    eta0 = np.zeros(int(free_rows["free_id"].max()) + 1 if len(free_rows) else 0)
    eta0[free_rows["free_id"].to_numpy(dtype=int)] = free_rows["value"].to_numpy(dtype=float)
    if isinstance(method, SOMALA):
        return _somala.fit_somala(
            spec,
            prep,
            method=method,
            quadrature=quadrature,
            se=se,
            eta0=eta0,
            key=key,
            progress=progress,
            data_start=table is None,
            track=track,
        )
    return _mhrm.fit_mhrm(
        spec,
        prep,
        method=method,
        quadrature=quadrature,
        se=se,
        eta0=eta0,
        key=key,
        progress=progress,
        track=track,
    )


def _check_reduced_precision(
    spec: Model, method: BAEM, *, n_starts: int, quadrature: Quadrature | None
) -> None:
    """Validate ``warmup_dtype`` and ``e_step_dtype`` against the fit (DESIGN.md §29, §44)."""
    if method.warmup_dtype is not None and not x64_enabled():
        raise SpecificationError(
            "BAEM(warmup_dtype='float32') needs jax_enable_x64: JAX is in 32-bit mode, so the "
            "whole fit already runs in float32. Use warmup_dtype=None."
        )
    if method.e_step_dtype is None:
        return
    adaptive = quadrature is not None and quadrature.kind == "adaptive_qmc"
    if n_starts > 1 or spec.has_item_design or spec.is_reduced or adaptive:
        raise SpecificationError(
            f"BAEM(e_step_dtype={method.e_step_dtype!r}) does not support fit(n_starts > 1), "
            "item designs, bifactor or two-tier models, or Quadrature.adaptive_qmc() "
            "(DESIGN.md §44)."
        )


def _check_starts(n_starts: Any, start_scale: Any, key: Any) -> None:
    """Validate the multi-start arguments of :func:`fit`."""
    if isinstance(n_starts, bool) or not isinstance(n_starts, (int, np.integer)) or n_starts < 1:
        raise SpecificationError(f"n_starts must be a positive integer, got {n_starts!r}.")
    if (
        isinstance(start_scale, bool)
        or not isinstance(start_scale, (int, float))
        or not np.isfinite(start_scale)
        or start_scale <= 0
    ):
        raise SpecificationError(f"start_scale must be a positive number, got {start_scale!r}.")
    if n_starts > 1 and not _is_prng_key(key):
        raise SpecificationError(
            "fit(n_starts > 1) needs a JAX PRNG key for the start perturbations "
            "(e.g. key=jax.random.key(0))."
        )


def _run_options(method: BAEM) -> dict[str, Any]:
    """Keyword arguments of :func:`_batch.run_batch` for ``method``."""
    return {
        "tol": method.tol,
        "max_iter": method.max_iter,
        "n_newton": method.m_step_newton_steps,
        "accelerate": method.squarem,
        "anderson": method.anderson,
        "unconstrained": method.m_step_scale == "unconstrained",
        "mixture": method.asymptote_m_step == "mixture",
    }


def _multi_start(
    problem: _core.CompiledProblem,
    eta0: np.ndarray,
    method: BAEM,
    n_starts: int,
    start_scale: float,
    key: jax.Array,
) -> tuple[_core.EMResult, pd.DataFrame]:
    """Estimate from ``n_starts`` starts in one batch; the best run and the table of starts."""
    starts = _batch.perturbed_starts(
        problem, eta0, n_starts=n_starts, scale=float(start_scale), key=key
    )
    stack = _batch.stack_problems([problem] * n_starts, list(starts))
    assert stack is not None  # one problem: every leaf is shared
    runs = _batch.run_batch(stack, problem=problem, **_run_options(method))
    lp = np.array([float(r.log_posterior) for r in runs])
    conv = np.array([bool(r.converged) for r in runs])
    pool = np.flatnonzero(conv & np.isfinite(lp))
    if pool.size == 0:
        pool = np.flatnonzero(np.isfinite(lp))
    if pool.size == 0:
        pool = np.arange(n_starts)
    score = np.where(np.isfinite(lp[pool]), lp[pool], -np.inf)
    top = float(np.max(score))
    # Starts within rounding of the best are ties; the earliest wins, so a start that is no
    # better than the usual starting value (start 1) never replaces it.
    tie = max(START_TIE_TOL, START_TIE_RTOL * abs(top)) if np.isfinite(top) else 0.0
    best = int(pool[np.flatnonzero(score >= top - tie)[0]])
    table = pd.DataFrame(
        {
            "start": np.arange(1, n_starts + 1),
            "loglik": [float(r.loglik) for r in runs],
            "log_posterior": lp,
            "converged": conv,
            "n_iter": [int(r.n_iter) for r in runs],
            "best": np.arange(n_starts) == best,
        }
    )
    return runs[best], table


@full_precision
def _fit_tables(
    spec: Model,
    data: Any,
    *,
    tables: list[pd.DataFrame],
    group: Any,
    item_names: list[str] | None,
    method: BAEM | None,
    quadrature: Quadrature | None,
    se: SEMethod | None,
    batch_size: int | None = None,
    parallel: bool | None = None,
) -> list[FitResult]:
    """Fit ``spec`` to ``data`` once per parameter table, all estimated in one batch (§30).

    Equivalent to ``[fit(spec, data, table=t, ...) for t in tables]`` up to rounding and the
    convergence tolerance: each table is prepared and compiled as by :func:`fit`, the problems
    are stacked (:func:`_batch.stack_problems`) and run together, and each run is turned into a
    :class:`FitResult` (standard errors per model) by the same code as :func:`fit`. Problems
    that cannot be stacked, and fits with a ``float32`` warmup, are fitted one by one.
    """
    check_precision()
    if not tables:
        return []
    if se is not None and se not in ("oakes", "hessian"):
        raise SpecificationError(f"batched fits support se='oakes', 'hessian' or None, not {se!r}.")
    method = BAEM() if method is None else method
    if quadrature is None:
        quadrature = Quadrature.default(spec.quadrature_dimension)
    preps = [prepare(spec, data, group=group, item_names=item_names, table=t) for t in tables]
    compiled = [compile_problem(spec, p.y, p.group, p.table, quadrature) for p in preps]
    problems = [c.problem for c in compiled]
    # The float32 warmup (DESIGN.md §29) is a per-model two-stage run: fit those one by one.
    # So is QMC without a fixed proposal, whose second stage moves the nodes per model (§31).
    two_stage_qmc = (
        quadrature.kind == "qmc" and quadrature.proposal_mean is None and not spec.exploratory
    )
    batchable = (
        len(tables) > 1
        and method.warmup_dtype is None
        and method.e_step_dtype is None
        and not two_stage_qmc
    )
    stack = _batch.stack_problems(problems, [c.eta0 for c in compiled]) if batchable else None
    if stack is None:
        return [
            fit(
                spec,
                data,
                group=group,
                table=t,
                item_names=item_names,
                method=method,
                quadrature=quadrature,
                se=se,
                progress=False,
            )
            for t in tables
        ]
    runs = _batch.run_batch(
        stack,
        problem=problems[0],
        batch_size=batch_size,
        parallel=parallel,
        **_run_options(method),
    )
    return [
        _finish(spec, p, prob, out, method=method, quadrature=quadrature, se=se, stacklevel=3)
        for p, prob, out in zip(preps, problems, runs, strict=True)
    ]


def _finish(
    spec: Model,
    prep: Prepared,
    problem: _core.CompiledProblem,
    out: _core.EMResult,
    *,
    method: BAEM,
    quadrature: Quadrature,
    se: SEMethod | None,
    stacklevel: int,
    starts: pd.DataFrame | None = None,
    n_warmup_iter: int = 0,
    progress: bool = False,
    track: bool = False,
) -> FitResult:
    """Turn one EM run into a :class:`FitResult`: warnings, standard errors and the tables."""
    final_table = prep.table
    eta = np.asarray(out.eta)
    if spec.exploratory:
        eta = _reflect_exploratory(eta, final_table, spec)
        _warn_weak_anchors(eta, final_table, spec, stacklevel=stacklevel + 1)
    converged = bool(out.converged)
    n_iter = int(out.n_iter)
    n_em_evaluations = int(out.n_em_evaluations)
    n_safeguards = int(out.n_safeguards)
    n_fallbacks = 3 * n_iter - n_em_evaluations if method.squarem else 0
    if not converged:
        extra = (
            f"; SQUAREM safeguard fired {n_safeguards}/{n_iter} times "
            f"({n_fallbacks} fallbacks to EM)"
            if method.squarem and n_safeguards > 0
            else (
                f"; Anderson safeguard restarted {n_safeguards}/{n_iter} times"
                if method.anderson and n_safeguards > 0
                else ""
            )
        )
        warnings.warn(
            f"EM did not converge in {method.max_iter} iterations (tol={method.tol}{extra}).",
            ConvergenceWarning,
            stacklevel=stacklevel,
        )
    elif (
        method.squarem
        and n_fallbacks >= SQUAREM_FALLBACK_WARN_MIN
        and n_iter > 0
        and n_fallbacks / n_iter > SQUAREM_FALLBACK_WARN_RATE
    ):
        warnings.warn(
            f"SQUAREM fell back to plain EM frequently ({n_fallbacks}/{n_iter} iterations; "
            f"safeguard intervened {n_safeguards} times); consider plain EM "
            "(BAEM(squarem=False)).",
            ConvergenceWarning,
            stacklevel=stacklevel,
        )

    vcov = None
    se_values = np.full(eta.shape[0], np.nan)
    eh_weights = (
        np.asarray(out.eh_weights, dtype=np.float64) if spec.is_empirical_histogram else None
    )
    problem_fin = (
        _core._with_eh_weights(problem, jnp.asarray(out.eh_weights))
        if spec.is_empirical_histogram
        else problem
    )
    eta_j = jnp.asarray(eta)
    if eh_weights is not None:
        _check_eh_reference_moments(problem, eh_weights[0])
    if se is not None and eta.shape[0] > 0:
        se_begin = time.perf_counter()
        with _progress.progress_line(f"Standard errors ({se})", enabled=progress) as se_line:
            se_line.update("computing", force=True)
            if se == "sandwich" and prep.weights is None and prep.cluster is None:
                # One pattern pass gives the Oakes bread and the cross-product meat (§15.20, §17.5).
                info, cross = _oakes_and_cross_product(problem_fin, eta_j)
                bread = _invert_information(np.asarray(info))
                meat = np.asarray(cross)
                vcov = bread @ (0.5 * (meat + meat.T)) @ bread
                vcov = 0.5 * (vcov + vcov.T)
            elif se == "sandwich":
                bread = _invert_information(np.asarray(_information["oakes"](problem_fin, eta_j)))
                meat = _sandwich_meat(problem_fin, eta_j, prep)
                vcov = bread @ (0.5 * (meat + meat.T)) @ bread
                vcov = 0.5 * (vcov + vcov.T)
            else:
                vcov = _invert_information(np.asarray(_information[se](problem_fin, eta_j)))
            se_values = np.sqrt(np.clip(np.diag(vcov), 0.0, None))
            se_line.close("done")
        if _verbose.enabled(_verbose.INFO):
            finite = se_values[np.isfinite(se_values)]
            span = f"smallest {finite.min():.4g}, largest {finite.max():.4g}" if finite.size else ""
            _verbose.info(
                f"standard errors ({se}): {finite.size}/{se_values.size} finite"
                f"{', ' + span if span else ''}, {time.perf_counter() - se_begin:.2f} s"
            )

    params = final_table.copy()
    free = params["free"].to_numpy()
    fid = params["free_id"].to_numpy()
    estimate = params["value"].to_numpy(dtype=float).copy()
    se_column = np.full(len(params), np.nan)
    estimate[free] = eta[fid[free]]
    se_column[free] = se_values[fid[free]]
    params["estimate"] = estimate
    params["se"] = se_column
    _warn_heywood(params, spec)
    _warn_copula_bounds(params, spec)
    if spec.is_mixture:
        _warn_mixture_degenerate(params, spec, quadrature)

    from flexpyirt._mhrm import _trace_frame

    history = pd.DataFrame(
        {
            "iter": np.arange(1, n_iter + 1),
            "loglik": np.asarray(out.loglik_history)[:n_iter],
            "log_posterior": np.asarray(out.log_posterior_history)[:n_iter],
            "max_change": np.asarray(out.change_history)[:n_iter],
            "em_evaluations": np.asarray(out.em_eval_history)[:n_iter],
            "safeguard": np.asarray(out.safeguard_history)[:n_iter],
        }
    )
    return FitResult(
        parameters=params,
        loglik=float(out.loglik),
        log_posterior=float(out.log_posterior),
        converged=converged,
        n_iter=n_iter,
        n_em_evaluations=n_em_evaluations,
        n_safeguards=n_safeguards,
        history=history,
        vcov=vcov,
        se_method=se,
        n_obs=int(prep.y.shape[0]),
        _model=spec,
        _eta=eta,
        _quadrature=quadrature,
        _method=method,
        _eh_weights=eh_weights,
        _sum_weights=None if prep.weights is None else float(prep.weights.sum()),
        _n_clusters=prep.n_clusters if se == "sandwich" else None,
        _starts=starts,
        _n_warmup_iter=n_warmup_iter,
        _trace=(
            _trace_frame(
                list(np.asarray(out.eta_history)[:n_iter]), params, history["iter"].to_numpy()
            )
            if track and out.eta_history is not None
            else None
        ),
    )


# An anchor whose own slope is below this (in absolute value) identifies the orientation of the
# exploratory solution weakly (DESIGN.md §41.2).
_WEAK_ANCHOR_SLOPE = 0.1


def _slope_matrix(eta: np.ndarray, table: pd.DataFrame, spec: Model) -> np.ndarray:
    """Return the ``(J, D)`` slope matrix of a single-group multidimensional fit at ``eta``."""
    rows = table[table["item"] != LATENT_ITEM]
    value = rows["value"].to_numpy(dtype=float).copy()
    free = rows["free"].to_numpy(dtype=bool)
    value[free] = eta[rows["free_id"].to_numpy()[free]]
    col_of = {name: j for j, name in enumerate(spec.item_names)}
    slopes = np.zeros((len(spec.item_names), spec.n_factors))
    for item, param, val in zip(rows["item"], rows["param"], value, strict=True):
        if param.startswith("a") and param[1:].isdigit():
            slopes[col_of[item], int(param[1:]) - 1] = val
    return slopes


def _reflect_exploratory(eta: np.ndarray, table: pd.DataFrame, spec: Model) -> np.ndarray:
    r"""Reflect the factors of an exploratory fit to positive slope column sums (DESIGN.md §41.2).

    With :math:`\boldsymbol\theta\sim N(\mathbf 0,\mathbf I)` fixed, :math:`\theta_m\mapsto
    -\theta_m` with :math:`a_{jm}\mapsto-a_{jm}` for every item leaves the likelihood unchanged,
    so the reflected estimates are the same maximum.
    """
    slopes = _slope_matrix(eta, table, spec)
    flip = [m for m in range(spec.n_factors) if slopes[:, m].sum() < 0.0]
    if not flip:
        return eta
    out = eta.copy()
    names = {f"a{m + 1}" for m in flip}
    rows = table[table["param"].isin(names) & table["free"].astype(bool)]
    ids = np.unique(rows["free_id"].to_numpy())
    out[ids] = -out[ids]
    return out


def _warn_weak_anchors(
    eta: np.ndarray, table: pd.DataFrame, spec: Model, *, stacklevel: int
) -> None:
    """Warn when an anchor's own slope is near 0 (weak orientation; DESIGN.md §41.2)."""
    slopes = _slope_matrix(eta, table, spec)
    col_of = {name: j for j, name in enumerate(spec.item_names)}
    weak = [
        f"{item} (a{m + 1} = {slopes[col_of[item], m]:.3g})"
        for m, item in enumerate(spec.anchor_items)
        if abs(slopes[col_of[item], m]) < _WEAK_ANCHOR_SLOPE
    ]
    if weak:
        warnings.warn(
            "Anchor items with a slope near 0 on their own factor identify the orientation of "
            f"the exploratory solution weakly: {', '.join(weak)}. Consider other anchors "
            "(with_exploratory_factors(..., anchors=...)).",
            FlexpyirtWarning,
            stacklevel=stacklevel,
        )


_TRACE_MAX_BYTES = 256 * 2**20
"""Largest ``max_iter × n_free`` trace buffer of ``fit(track='params')`` (§51.7)."""


def _check_em_trace(
    spec: Model, method: BAEM, *, n_starts: int, quadrature: Quadrature | None
) -> None:
    """Reject the BA-EM fits that ``track='params'`` does not cover (DESIGN.md §51.7e)."""
    if spec.is_empirical_histogram:
        why = "an EmpiricalHistogram latent distribution"
    elif n_starts > 1:
        why = "n_starts > 1"
    elif quadrature is not None and quadrature.kind == "adaptive_qmc":
        why = "adaptive QMC quadrature"
    elif spec.has_item_design:
        why = "a model with an item design"
    else:
        return
    raise SpecificationError(f"track='params' is not available with {why} (DESIGN.md §51.7).")


def _check_trace_size(max_iter: int, n_free: int, dtype: np.dtype[Any]) -> None:
    """Raise when the ``(max_iter, n_free)`` trace buffer would exceed ``_TRACE_MAX_BYTES``."""
    size = max_iter * n_free * dtype.itemsize
    if size > _TRACE_MAX_BYTES:
        raise SpecificationError(
            f"track='params' needs a buffer of max_iter x n_free = {max_iter} x {n_free} "
            f"values ({size / 2**20:.0f} MiB) on the device, above the {_TRACE_MAX_BYTES // 2**20} "
            "MiB limit; lower max_iter (BAEM(max_iter=...)) or do not track (DESIGN.md §51.7)."
        )


def _run_em(
    problem: _core.CompiledProblem,
    eta0: np.ndarray,
    method: BAEM,
    *,
    progress: bool = False,
    track: bool = False,
) -> tuple[_core.EMResult, int]:
    """Run EM, SQUAREM or Anderson EM after an optional reduced-precision warmup (DESIGN.md §29).

    With ``method.warmup_dtype`` set, EM first runs on a copy of ``problem`` cast to that dtype
    until the largest change is below ``method.warmup_tol``. Its estimates (and EH weights) are
    cast back to ``float64``, clipped to the ``float64`` bounds, and start the ``float64`` run on
    the original problem, which stops at ``method.tol`` as usual. A warmup with a non-finite
    log-likelihood or estimates is discarded with a warning. Returns the ``float64`` run and the
    number of warmup iterations (0 without warmup). With ``progress``, each run shows its
    iterations on one status line (DESIGN.md §33). With ``method.e_step_dtype`` the iterations
    run on a copy of ``problem`` whose E-step contractions use that 16-bit dtype, and the
    log-likelihood and log posterior are recomputed on ``problem`` at the result (DESIGN.md §44).

    Where :func:`_core.with_moments` allows it, the item models linear in the latent traits run
    on their moments instead of the expected-count table (DESIGN.md §4.2); if an item then ends
    too steep for that form, the run is repeated from the same start with the table.
    """
    if method.e_step_dtype is not None:
        return _run_em_reduced_e_step(problem, eta0, method, progress=progress, track=track), 0
    runner = _squarem if method.squarem else (_anderson if method.anderson else _em)
    label = "SQUAREM" if method.squarem else ("Anderson EM" if method.anderson else "EM")
    options: dict[str, Any] = {
        "max_iter": method.max_iter,
        "n_newton": method.m_step_newton_steps,
        "unconstrained": method.m_step_scale == "unconstrained",
        "mixture": method.asymptote_m_step == "mixture",
    }
    start = jnp.asarray(eta0)
    start_problem = problem
    n_warmup_iter = 0
    if method.warmup_dtype is not None:
        dtype = jnp.dtype(method.warmup_dtype)
        warm = _run_reported(
            runner,
            _core.cast_floats(problem, dtype),
            start.astype(dtype),
            label=f"{label} ({method.warmup_dtype} warmup)",
            method=method,
            tol=method.warmup_tol,
            progress=progress,
            options=options,
        )
        n_warmup_iter = int(warm.n_iter)
        _verbose.info(f"{method.warmup_dtype} warmup ends; EM continues in float64")
        eta_w = np.asarray(warm.eta, dtype=np.float64)
        eh_w = np.asarray(warm.eh_weights, dtype=np.float64)
        finite = np.isfinite(float(warm.loglik)) and np.isfinite(float(warm.log_posterior))
        if finite and np.all(np.isfinite(eta_w)) and np.all(np.isfinite(eh_w)):
            lower, upper = (np.asarray(b) for b in _core._eta_bounds(problem, start))
            start = jnp.asarray(np.clip(eta_w, lower, upper))
            if problem.latent.is_eh:
                eh_w = eh_w / eh_w.sum(axis=1, keepdims=True)
                start_problem = _core._with_eh_weights(problem, jnp.asarray(eh_w))
        else:
            warnings.warn(
                f"The {method.warmup_dtype} warmup returned non-finite values after "
                f"{n_warmup_iter} iterations; it was discarded and EM restarted from the "
                "starting values in float64.",
                FlexpyirtWarning,
                stacklevel=3,
            )
    if track:
        options["track"] = True
    by_moments = _core.with_moments(start_problem)
    for candidate in (by_moments, start_problem) if by_moments is not None else (start_problem,):
        out = _run_reported(
            runner,
            candidate,
            start,
            label=label,
            method=method,
            tol=method.tol,
            progress=progress,
            options=options,
        )
        if candidate is not by_moments or _core.moments_reliable(candidate, out.eta):
            break
        _verbose.info("an item is too steep for the moment form; EM restarts with expected counts")
    return out, n_warmup_iter


def _run_em_reduced_e_step(
    problem: _core.CompiledProblem,
    eta0: np.ndarray,
    method: BAEM,
    *,
    progress: bool,
    track: bool = False,
) -> _core.EMResult:
    """EM with 16-bit E-step contractions (``BAEM(e_step_dtype=...)``, DESIGN.md §44).

    The returned ``loglik`` and ``log_posterior`` are those of ``problem`` (full precision) at
    the estimates and EH weights of the reduced run; its history is that of the reduced run.
    """
    from flexpyirt.experimental._warnings import ExperimentalWarning

    assert method.e_step_dtype is not None
    warnings.warn(
        f"BAEM(e_step_dtype={method.e_step_dtype!r}) is experimental: the E-step keeps about 3 "
        "significant digits, so the estimates differ from a full-precision fit by about "
        f"{'1e-3' if method.e_step_dtype == 'float16' else '1e-2'} (DESIGN.md §44).",
        ExperimentalWarning,
        stacklevel=4,
    )
    runner = _squarem if method.squarem else (_anderson if method.anderson else _em)
    label = "SQUAREM" if method.squarem else ("Anderson EM" if method.anderson else "EM")
    reduced = replace(problem, e_step_dtype=method.e_step_dtype)
    out = _run_reported(
        runner,
        reduced,
        jnp.asarray(eta0),
        label=f"{label} ({method.e_step_dtype} E-step)",
        method=method,
        tol=method.tol,
        progress=progress,
        options={
            "max_iter": method.max_iter,
            "n_newton": method.m_step_newton_steps,
            "unconstrained": method.m_step_scale == "unconstrained",
            "mixture": method.asymptote_m_step == "mixture",
            **({"track": True} if track else {}),
        },
    )
    full = _core._with_eh_weights(problem, out.eh_weights) if problem.latent.is_eh else problem
    loglik, log_post = _full_precision_objective(full, out.eta)
    return out._replace(loglik=loglik, log_posterior=log_post)


@jax.jit
def _full_precision_objective(
    problem: _core.CompiledProblem, eta: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Return the marginal log-likelihood and log posterior of ``problem`` at ``eta``."""
    loglik = _core.marginal_loglik(problem, eta)
    return loglik, loglik + _core.log_prior(problem, eta)


def _run_reported(
    runner: Any,
    problem: _core.CompiledProblem,
    start: jax.Array,
    *,
    label: str,
    method: BAEM,
    tol: float,
    progress: bool,
    options: dict[str, Any],
) -> _core.EMResult:
    """Call a jitted EM ``runner``; with ``progress``, show its iterations (DESIGN.md §33).

    The iterations are reported (and the host callback compiled in) only on a live line or at
    verbose level 2; off a terminal only the summary is written (§33.8). Verbose level 1 reports
    the run from its result (DESIGN.md §50).
    """
    log = _verbose.emitter(_verbose.DEBUG, f"{label} ")
    begin = time.perf_counter()
    with _progress.progress_line(label, enabled=progress) as line:
        if not line.live and log is None:
            out: _core.EMResult = runner(problem, start, tol=tol, **options)
        else:
            with _progress.em_reporter(
                line,
                max_iter=method.max_iter,
                tol=tol,
                squarem=method.squarem or method.anderson,
                log=log,
            ):
                line.update("starting (the first call with a new shape compiles)", force=True)
                out = runner(
                    problem, start, tol=tol, on_iteration=_progress.em_iteration, **options
                )
                out.eta.block_until_ready()  # host callbacks run before the reporter is removed
    line.close(
        f"{'converged' if bool(out.converged) else 'did not converge'} after "
        f"{int(out.n_iter)} iterations, log-lik {float(out.loglik):.4f}"
    )
    if _verbose.enabled(_verbose.INFO):
        n_iter = int(out.n_iter)
        last_change = float(out.change_history[n_iter - 1]) if n_iter > 0 else float("nan")
        post = (
            f", log-post {float(out.log_posterior):.6f}"
            if float(out.log_posterior) != float(out.loglik)
            else ""
        )
        accel = (
            f", {int(out.n_em_evaluations)} EM maps, safeguard {int(out.n_safeguards)} times"
            if method.squarem or method.anderson
            else ""
        )
        _verbose.info(
            f"{label}: {'converged' if bool(out.converged) else 'did not converge'} after "
            f"{n_iter} iterations (max {method.max_iter}), log-lik {float(out.loglik):.6f}{post}, "
            f"last max change {last_change:.3e} (tol {tol:.0e}){accel}, "
            f"{time.perf_counter() - begin:.2f} s (with compilation)"
        )
    return out


def _sandwich_meat(problem: _core.CompiledProblem, eta: jax.Array, prep: Prepared) -> np.ndarray:
    r"""Return the middle matrix of ``se="sandwich"`` (DESIGN.md §17.5, §17.6).

    Unweighted and unclustered: :math:`\sum_p c_p s_p s_p^\top` (mirt's). With weights:
    :math:`\sum_i w_i^2 s_i s_i^\top`; with clusters:
    :math:`\frac{G}{G-1}\sum_c u_c u_c^\top`, :math:`u_c=\sum_{i\in c}w_i s_i` (Binder, 1983).
    The prior curvature :math:`-\nabla^2\log\pi` is added in every case.
    """
    if prep.weights is None and prep.cluster is None:
        return np.asarray(_information["crossprod"](problem, eta))
    if problem.copulas or problem.covariates is not None:
        # Patterns tied to sub-patterns (copulas) or to covariates (latent regression, §34.13)
        # are mapped rather than compiled again.
        return _sandwich_meat_by_pattern(problem, eta, prep)
    rows = meat_patterns(prep.y, prep.group, prep.weights, prep.cluster, prep.n_clusters)
    meat_problem = _core.with_responses(
        problem,
        y=jnp.asarray(rows.y, dtype=jnp.int32),
        group=jnp.asarray(rows.group, dtype=jnp.int32),
        counts=jnp.asarray(rows.counts, dtype=float),
        blocks=None,
    )
    if rows.cluster is None or rows.n_clusters is None:
        scores = np.asarray(_score_cross_product(meat_problem, eta))
    else:
        n_clusters = rows.n_clusters
        scores = (n_clusters / (n_clusters - 1)) * np.asarray(
            _score_cluster_cross_product(
                meat_problem, eta, jnp.asarray(rows.cluster), n_clusters=n_clusters
            )
        )
    return scores + np.asarray(_prior_curvature(problem, eta))


def _sandwich_meat_by_pattern(
    problem: _core.CompiledProblem, eta: jax.Array, prep: Prepared
) -> np.ndarray:
    r"""Middle matrix of the weighted / cluster sandwich from the compiled patterns (§17.6, §40.5).

    The same matrix as :func:`_sandwich_meat`, but the rows are mapped to the patterns of
    ``problem`` instead of being compiled again, so that structures tied to the patterns (the
    sub-patterns of testlets with a copula, the covariates of a latent regression) are kept:
    with weights the counts are
    :math:`\sum_iw_i^2` per pattern; with clusters each (pattern, cluster) pair is one row with
    count :math:`\sum_iw_i`.
    """
    _, _, _, pattern = compress_patterns(prep.y, prep.group, prep.weights, prep.covariates)
    n_rows = int(problem.counts.shape[0])
    w = np.ones(prep.y.shape[0]) if prep.weights is None else np.asarray(prep.weights, float)
    if prep.cluster is None or prep.n_clusters is None:
        counts = np.bincount(pattern, weights=w**2, minlength=n_rows).astype(float)
        meat_problem = replace(problem, counts=jnp.asarray(counts, dtype=float))
        scores = np.asarray(_score_cross_product(meat_problem, eta))
    else:
        keyed, inverse = np.unique(
            np.column_stack([pattern, prep.cluster]), axis=0, return_inverse=True
        )
        counts = np.bincount(inverse.reshape(-1), weights=w, minlength=keyed.shape[0])
        pad = pattern_bucket(keyed.shape[0]) - keyed.shape[0]
        index = np.concatenate([keyed[:, 0], np.zeros(pad, dtype=keyed.dtype)])
        cluster = np.concatenate([keyed[:, 1], np.zeros(pad, dtype=keyed.dtype)])
        meat_problem = _core.take_patterns(
            problem,
            jnp.asarray(index, dtype=jnp.int32),
            jnp.asarray(np.concatenate([counts, np.zeros(pad)]), dtype=float),
        )
        n_clusters = prep.n_clusters
        scores = (n_clusters / (n_clusters - 1)) * np.asarray(
            _score_cluster_cross_product(
                meat_problem, eta, jnp.asarray(cluster, dtype=jnp.int32), n_clusters=n_clusters
            )
        )
    return scores + np.asarray(_prior_curvature(problem, eta))


def _warn_copula_bounds(params: pd.DataFrame, spec: Model) -> None:
    """Warn about free dependence parameters of testlet copulas at a bound (DESIGN.md §40.5).

    At its lower bound a copula is independence (the testlet adds nothing; a negative
    dependence cannot be represented), at its upper bound it is close to perfect dependence.
    In both cases the standard errors of ``delta`` and Kendall's tau in ``FitResult.copulas``
    are not those of an interior estimate.
    """
    if not spec.has_copulas:
        return
    rows = params[
        (params["item"] == LATENT_ITEM)
        & params["param"].isin(spec.copula_parameter_names())
        & params["free"]
    ]
    estimate = rows["estimate"].to_numpy(dtype=float)
    lower = rows["lower"].to_numpy(dtype=float)
    upper = rows["upper"].to_numpy(dtype=float)
    at_bound = (estimate - lower < HEYWOOD_BOUND_TOL) | (upper - estimate < HEYWOOD_BOUND_TOL)
    if not at_bound.any():
        return
    labels = [
        f"{param}={value:.4g}" + (f" (group {group!r})" if spec.is_multigroup else "")
        for group, param, value in zip(
            rows["group"][at_bound], rows["param"][at_bound], estimate[at_bound], strict=True
        )
    ]
    warnings.warn(
        f"Dependence parameters at a bound: {', '.join(labels)}. At the lower bound the testlet "
        "is locally independent (or its dependence is negative, which these copulas cannot "
        "represent); the standard errors of delta and Kendall's tau are then not valid. "
        "Consider dropping the testlet from with_copula().",
        HeywoodWarning,
        stacklevel=3,
    )


def _warn_heywood(params: pd.DataFrame, spec: Model) -> None:
    """Warn about boundary solutions among the free item parameters (DESIGN.md §15.6).

    A free parameter within ``HEYWOOD_BOUND_TOL`` of a finite bound (model domain, table bound,
    or attached prior support) or a free slope with ``|a| > HEYWOOD_MAX_SLOPE`` triggers one
    ``HeywoodWarning`` naming every affected item.
    """
    kernels = {name: spec.item_kernel(m) for name, m in spec.items}
    _warn_nominal_degenerate(params, kernels, spec.is_multigroup)
    items = params[(params["item"] != LATENT_ITEM) & params["free"]]
    if items.empty:
        return
    est = items["estimate"].to_numpy(dtype=float)
    lower = items["lower"].to_numpy(dtype=float).copy()
    upper = items["upper"].to_numpy(dtype=float).copy()
    for idx, pri in enumerate(items["prior"].tolist()):
        if pri is not None:
            p_lo, p_hi = pri.support
            lower[idx] = max(lower[idx], p_lo)
            upper[idx] = min(upper[idx], p_hi)
    at_bound = (est - lower < HEYWOOD_BOUND_TOL) | (upper - est < HEYWOOD_BOUND_TOL)
    is_slope = np.array(
        [p in kernels[i].slope_params for i, p in zip(items["item"], items["param"], strict=True)],
        dtype=bool,
    )
    steep = is_slope & (np.abs(est) > HEYWOOD_MAX_SLOPE)
    flagged = items[at_bound | steep]
    if flagged.empty:
        return
    labels = [
        f"{i}.{p}={v:.4g}" + (f" (group {g!r})" if spec.is_multigroup else "")
        for g, i, p, v in zip(
            flagged["group"], flagged["item"], flagged["param"], flagged["estimate"], strict=True
        )
    ]
    warnings.warn(
        f"Boundary (Heywood) solution for items {sorted(set(flagged['item']))}: "
        f"{', '.join(labels)}. A parameter within {HEYWOOD_BOUND_TOL} of a finite bound "
        f"or a slope beyond ±{HEYWOOD_MAX_SLOPE} is weakly identified by the data; consider "
        "fixing it (e.g. g=0 or u=1), relaxing its bounds/prior, or using a simpler item model.",
        HeywoodWarning,
        stacklevel=3,
    )


def _warn_nominal_degenerate(
    params: pd.DataFrame, kernels: dict[str, ItemKernel], multigroup: bool
) -> None:
    r"""Warn about degenerate nominal items (DESIGN.md §16.6).

    A ``Nominal`` item with ``n_categories >= 3`` and a free slope is degenerate when its slope norm
    :math:`\lVert\mathbf a\rVert < 10^{-3}` (the item carries no information about
    :math:`\theta` and :math:`\mathrm{ak}_1..\mathrm{ak}_{K-2}` are not identified: the saddle
    that traps mirt's Newton–Raphson from its default starting values) or when some
    :math:`|\mathrm{ak}_k|` or :math:`|d_k|` exceeds ``NOMINAL_MAX_PARAM`` (diverging
    category parameters). One ``HeywoodWarning`` names every affected item.
    """
    rows = params[params["item"] != LATENT_ITEM]
    labels: list[str] = []
    items: set[str] = set()
    for (group, item), sub in rows.groupby(["group", "item"], sort=False):
        kernel = kernels[str(item)]
        if not isinstance(kernel, NominalKernel) or kernel.n_categories < 3:
            continue
        if not bool(sub.loc[sub["param"].isin(kernel.slope_params), "free"].any()):
            continue
        value = dict(zip(sub["param"], sub["estimate"].astype(float), strict=True))
        slope = float(np.sqrt(sum(value[p] ** 2 for p in kernel.slope_params)))
        others = [abs(value[p]) for p in kernel.param_names if p not in kernel.slope_params]
        largest = max(others)
        if slope < NOMINAL_MIN_SLOPE or largest > NOMINAL_MAX_PARAM:
            where = f" (group {group!r})" if multigroup else ""
            labels.append(f"{item}: |a|={slope:.3g}, max|ak|,|d|={largest:.4g}{where}")
            items.add(str(item))
    if labels:
        warnings.warn(
            f"Degenerate nominal items {sorted(items)}: {'; '.join(labels)}. A slope below "
            f"{NOMINAL_MIN_SLOPE} leaves the scoring coefficients unidentified, and scoring "
            f"coefficients or intercepts beyond ±{NOMINAL_MAX_PARAM} indicate diverging "
            "categories; check for sparse categories, consider other starting values, fix the "
            "scoring coefficients (e.g. ak_k = k, the GPCM), or use a simpler item model.",
            HeywoodWarning,
            stacklevel=4,
        )


def _qmc_proposal(prob: _core.CompiledProblem, eta: Any) -> tuple[np.ndarray, np.ndarray]:
    r"""Return the mean and covariance of the fitted MVN latent, averaged over groups (§31).

    From the natural-scale ``(mean_1..D, var_1..D, cor_ij)`` of each group,
    :math:`\Sigma_{ii}=v_i` and :math:`\Sigma_{ij}=\rho_{ij}\sqrt{v_iv_j}`; with several groups the
    proposal is the average of the group means and covariances, which is positive definite.
    """
    n_factors = int(prob.nodes.shape[1])
    lat = np.asarray(_expand(eta, prob.latent.fixed_values, prob.latent.free_index))  # (G, L)
    means = lat[:, :n_factors]
    sds = np.sqrt(lat[:, n_factors : 2 * n_factors])
    covs = np.empty((lat.shape[0], n_factors, n_factors))
    pairs = [(i, j) for i in range(n_factors) for j in range(i + 1, n_factors)]
    for g in range(lat.shape[0]):
        corr = np.eye(n_factors)
        for k, (i, j) in enumerate(pairs):
            corr[i, j] = corr[j, i] = lat[g, 2 * n_factors + k]
        covs[g] = corr * np.outer(sds[g], sds[g])
    return means.mean(axis=0), covs.mean(axis=0)


def _warn_mixture_degenerate(params: pd.DataFrame, spec: Model, quadrature: Quadrature) -> None:
    r"""Warn about degenerate ``NormalMixture`` solutions (DESIGN.md §16.7).

    With the standardized components :math:`(\pi_c,\mu_c,\sigma_c^2)`, one ``HeywoodWarning``
    lists every component with :math:`\pi_c<` ``MIXTURE_MIN_WEIGHT`` (its location and scale
    are unidentified), :math:`\sigma_c` below half the smallest node spacing (narrower than the grid
    can resolve), or :math:`\mu_c` outside the grid, and every pair of components whose means and
    variances both differ by less than ``MIXTURE_COLLAPSE_TOL`` (a collapsed mixture).
    """
    names = list(mixture_param_names(spec.mixture_components))
    nodes = np.sort(np.asarray(quadrature.nodes(), dtype=float))
    spacing = float(np.min(np.diff(nodes)))
    issues: list[str] = []
    latent_rows = params[params["item"] == LATENT_ITEM]
    for group_name, rows in latent_rows.groupby("group", sort=False):
        # Each group's mixture is checked on its own (DESIGN.md §27).
        where = f"group {group_name!r} " if spec.is_multigroup else ""
        lat = rows.set_index("param")["estimate"]
        pi, means, variances = (
            np.asarray(x, dtype=float)
            for x in mixture_components(jnp.asarray(lat.loc[names].to_numpy(dtype=float)))
        )
        for c in range(len(pi)):
            label = (
                f"{where}component {c + 1} "
                f"(pi={pi[c]:.3g}, mean={means[c]:.4g}, var={variances[c]:.3g})"
            )
            if pi[c] < MIXTURE_MIN_WEIGHT:
                issues.append(f"{label}: weight below {MIXTURE_MIN_WEIGHT}")
            if not variances[c] >= (0.5 * spacing) ** 2:
                issues.append(f"{label}: sd below half the grid spacing {spacing:.3g}")
            if not nodes[0] <= means[c] <= nodes[-1]:
                issues.append(f"{label}: mean outside the grid [{nodes[0]:g}, {nodes[-1]:g}]")
        for c in range(len(pi)):
            for c2 in range(c + 1, len(pi)):
                if (
                    abs(means[c] - means[c2]) < MIXTURE_COLLAPSE_TOL
                    and abs(variances[c] - variances[c2]) < MIXTURE_COLLAPSE_TOL
                ):
                    issues.append(f"{where}components {c + 1} and {c2 + 1} coincide")
    if issues:
        warnings.warn(
            "Degenerate normal-mixture solution: "
            + "; ".join(issues)
            + ". The mixture is not identified there (a component can be dropped or its "
            "parameters are not determined by the data); try other starting values (means=, "
            "variances=, weights=) or fewer components.",
            HeywoodWarning,
            stacklevel=3,
        )


def _invert_information(info: np.ndarray) -> np.ndarray:
    """Invert the information matrix, warning (and returning NaN) if it is not positive definite."""
    sym = 0.5 * (info + info.T)
    try:
        chol = np.linalg.cholesky(sym)
    except np.linalg.LinAlgError:
        warnings.warn(
            "The information matrix is not positive definite; standard errors are NaN.",
            FlexpyirtWarning,
            stacklevel=3,
        )
        return np.full_like(sym, np.nan)
    inv_chol = np.linalg.inv(chol)
    vcov: np.ndarray = inv_chol.T @ inv_chol
    return vcov


EH_MOMENT_TOL = 1e-8
"""Tolerance on the standardized reference EH moments checked after fitting (DESIGN §15.34).

Below float64 it is raised to 1000 machine epsilons of the dtype (DESIGN.md §44)."""


def _check_eh_reference_moments(problem: _core.CompiledProblem, w_ref: np.ndarray) -> None:
    """Warn if the reference EH histogram misses its mean-0 / variance-1 constraints."""
    lat = problem.latent
    if not (lat.standardize_mean or lat.standardize_var):
        return
    tol = max(EH_MOMENT_TOL, 1e3 * float(np.finfo(np.dtype(problem.nodes.dtype)).eps))
    nodes = np.asarray(problem.nodes, dtype=np.float64).reshape(-1)
    mean = float(np.sum(w_ref * nodes))
    second = float(np.sum(w_ref * nodes**2))
    bad = abs(float(np.sum(w_ref)) - 1.0) > tol or abs(mean) > tol
    if lat.standardize_var:
        bad = bad or abs(second - 1.0) > tol
    if bad:
        warnings.warn(
            "The reference group's empirical histogram does not meet its identification "
            f"constraints (sum={np.sum(w_ref):.10g}, mean={mean:.3g}, E[theta^2]={second:.10g}); "
            "the moment-constrained M-step did not converge. Widen the quadrature range.",
            ConvergenceWarning,
            stacklevel=3,
        )
