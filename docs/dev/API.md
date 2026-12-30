# flexpyirt public API sketch

English | [日本語](API.ja.md)

> **For the implemented API, see the [API reference](../reference.md) and the [user guide](../guide.md).**
> This file is the design-stage sketch and still includes a few features that are not implemented yet
> (`TruncNormal`, ...).

> Goal: separate "specification (Spec), estimation (fit), result (FitResult)". A specification is
> an immutable object, and method chaining returns a new specification.
> The signatures here are proposals. Update this file first when the implementation changes them.

## 1. Minimal example (single-group 2PL)

```python
import jax

jax.config.update("jax_enable_x64", True)

import pandas as pd
from flexpyirt import Model, TwoPL, fit

df = pd.read_csv("responses.csv")  # columns = items, 0/1, missing NaN
spec = Model.uniform(TwoPL(), items=df.columns)
res = fit(spec, df)

res  # a table in Jupyter (_repr_html_)
res.items  # DataFrame: item, a, b(=-d/a), a_se, b_se, ...
res.loglik, res.aic, res.bic, res.sabic, res.hq
res.person_loglik(df)  # ndarray (N,): log marginal likelihood of each row; sums to res.loglik
res.score(df, method="EAP")  # DataFrame: theta, se
res.person_fit(df)  # DataFrame: theta, lz, infit, z_infit, outfit, z_outfit, n_items
res.item_fit(df, statistics=("infit", "outfit"))  # item, infit, z_infit, outfit, z_outfit
```

## 2. Mixed formats + priors (MAP)

```python
from flexpyirt import Model, ThreePL, GRM, LogNormalPrior, BetaPrior, fit

spec = (
    Model.from_items(
        {
            **{f"mc{i:02d}": ThreePL() for i in range(1, 31)},
            **{f"cr{i}": GRM(n_categories=4) for i in range(1, 6)},
        }
    )
    .prior(param="a", dist=LogNormalPrior(0.0, 0.5))
    .prior(param="g", dist=BetaPrior(5, 17), items=lambda name: name.startswith("mc"))
)
res = fit(spec, df)
res.log_posterior, res.loglik
```

## 3. Multiple groups (partial anchors)

```python
from flexpyirt import Model, TwoPL, Normal, EmpiricalHistogram, fit

anchors = [f"q{i:02d}" for i in range(1, 11)]

spec = (
    Model.uniform(TwoPL(), items=df.columns.drop("form"))
    .with_groups(
        ref=Normal.standard(),  # reference group fixed at N(0,1)
        focal=Normal.free(),  # mean and variance estimated
    )
    .equal_across_groups(items=anchors)  # anchor items: all parameters equal across groups
)
res = fit(spec, df.drop(columns="form"), group=df["form"])
res.latent  # DataFrame: group, mean, var, mean_se, var_se
res.items  # with a group column (equal items have equal values)
```

For EH use `EmpiricalHistogram()` for every group (EH and `Normal` cannot be mixed across groups);
the reference group's histogram is standardized.

## 4. Fixed item parameter calibration (FIPC)

```python
bank = pd.read_csv("item_bank.csv")  # item, a, d (or a, b)
spec = (
    Model.uniform(TwoPL(), items=df.columns)
    .fix_from(bank, items=anchors, parameterization="irt")  # a, b also accepted
    .with_latent(Normal.free())  # FIPC estimates the latent distribution (DESIGN §4.5)
)
res = fit(spec, df)
```

Fix individually: `.fix(item="q01", a=1.2, d=0.3)`.

## 5. Editing the parameter table directly (advanced, like mirt's pars='values')

```python
table = spec.parameter_table(df)  # long DataFrame (DESIGN §5.1)
table.loc[(table.item == "q05") & (table.param == "a"), ["value", "free"]] = [1.0, False]
res = fit(spec, df, table=table)  # the table overrides spec
```

## 6. Estimation options

```python
from flexpyirt import BAEM, Quadrature

res = fit(
    spec,
    df,
    method=BAEM(tol=1e-4, max_iter=2000, squarem=True, m_step_newton_steps=5),
    quadrature=Quadrature.equispaced(61, bounds=(-6, 6)),  # or Quadrature.gauss_hermite(41)
    se="oakes",  # "oakes" | "hessian" | "crossprod" | "sandwich" | None
    progress=True,  # show EM iterations on stderr (FLEXPYIRT_PROGRESS=0 turns it off)
    verbose=False,  # 1/True: a log line per stage; 2: also per iteration (logger "flexpyirt")
)
# verbose= reports internal state through the standard logging logger "flexpyirt" (INFO for
# level 1, DEBUG for level 2); without a configured handler the lines go to stderr (DESIGN §50).
# Also on bootstrap() / FitResult.bootstrap() and rotate() / FitResult.rotate().
# Sampling weights and clustered samples (students within schools): design-based sandwich SEs.
res_cl = fit(spec, df, weights=w, cluster=school, se="sandwich")
# float32 warmup, then float64 to tol (GPUs; DESIGN §29). res_w.n_warmup_iter counts the warmup.
res_w = fit(spec, df, method=BAEM(warmup_dtype="float32"))
# Precision follows JAX's flag: float32 without jax_enable_x64 (res.dtype; DESIGN §44).
# Experimental: 16-bit E-step products, accumulated in the fit's precision.
res_h = fit(spec, df, method=BAEM(e_step_dtype="bfloat16"))

# Several starting values estimated together (one batched computation); the best is kept.
res_ms = fit(spec, df, n_starts=8, key=jax.random.key(0))  # res_ms.starts lists them
(
    res.converged,
    res.n_iter,
    res.history,
)  # history: DataFrame(iter, loglik, log_posterior, max_change, ...)
```

## 6.1 Implemented as of M1
- Item models: `TwoPL`, `Rasch`. Latent distribution: `Normal` (`Normal.standard()`,
  `Normal.free()`, `Normal(free_var=True)`). A single group with only Rasch items frees the
  variance by default (DESIGN §4.5).
- `fit(spec, data, *, group=None, table=None, item_names=None, method=None, quadrature=None, se="oakes")`.
  `se` is `"oakes" | "hessian" | None`. `group=` raised `NotImplementedError` until M2.
- `BAEM(tol=1e-4, max_iter=2000, m_step_newton_steps=3)` (`squarem` comes in M3).
  `Quadrature.equispaced(n_points=61, bounds=(-6, 6))`; Gauss–Hermite is `Quadrature.gauss_hermite(n)` (DESIGN §15.44). Quasi-Monte Carlo is `Quadrature.qmc(n_points=5000)` for 2–6 factors (DESIGN §31; six need at least 16,384 points; 4 or more factors need it or `Quadrature.adaptive_qmc()`; validated against mirt's EM on a fine product grid in VALIDATION V60).
- `Model.uniform`, `Model.from_items`, `.fix(item=..., a=..., d=...)`, `.with_latent(...)`,
  `.parameter_table(data)`.
- `FitResult`: `items`, `latent`, `parameters` (table + `estimate`, `se`), `vcov`, `loglik`, `aic`,
  `bic`, `converged`, `n_iter`, `history`, `score(data, method="EAP")`.
- Input: 0/1 pandas / polars DataFrames or numpy arrays (`item_names=`). Missing data raised
  `SpecificationError` until M2.

## 6.2 Added in M2
- Item model `GRM(n_categories=K)` (categories $0..K-1$). Missing data (NaN, MAR) accepted.
- Multiple groups: `Model.with_groups(ref=Normal.standard(), focal=Normal.free())` (the first is the
  reference group; since #79 also one positional mapping, `with_groups({"ref": ..., "s01": ...})`,
  for many groups or labels that are not identifiers; since #75 every group may also use one
  `DavidianCurve` degree or one `NormalMixture` size, each with its own shape), `.equal_across_groups(items=..., params=None)`, `fit(..., group=labels)`.
  `FitResult.items` has a `group` column; `score(data, group=labels)`.
- FIPC: `Model.fix_from(bank, items=None, parameterization="slope_intercept" | "irt")` +
  `.with_latent(Normal.free())`.
- Unidentified specifications (focal group free without anchors, a free mean without fixed items,
  ...) raise `IdentificationError` before fitting.

## 6.3 Added in M3
- Item models: `ThreePL`, `FourPL`, `GPCM(n_categories=K)`, `PCM(n_categories=K)` (`HeywoodWarning` on boundary
  solutions).
- SQUAREM acceleration: `BAEM(squarem=True)` (scheme S3 with monotonicity/feasibility safeguard;
  `FitResult.n_em_evaluations`, `FitResult.n_safeguards`).
- Anderson acceleration: `BAEM(anderson=True)` (#155; memory 5 on the unconstrained scale, one EM
  evaluation per iteration, restart safeguard; exclusive with `squarem`; DESIGN.md §15.50).
- Priors and MAP estimation: `NormalPrior(mean, sd)`, `LogNormalPrior(mean_log, sd_log)`, `BetaPrior(a, b)`
  with `log_pdf`, attached via `Model.prior(*, param, dist, items=None)` or the `prior` column of
  `ParameterTable`. `FitResult.log_posterior` (equal to `loglik` without priors),
  `history["log_posterior"]`, `FlexpyirtWarning` on `aic`/`bic` when priors are active, and
  posterior information in both `se="oakes"` and `se="hessian"`. The mean and variance of a group's latent
  distribution take priors through `Model.latent_prior(*, mean=None, covariance=None, groups=None)`
  (`NormalPrior` and `InverseWishartPrior`; DESIGN §53). Priors on other latent-distribution parameters
  raise `SpecificationError`.

## 6.4 Copula IRT (DESIGN §40)

Both models are in the user documentation: guide section 22, theory section 21, and in the API
reference `Model.with_copula()`, the classes of `flexpyirt.copulas`, `FactorCopula`,
`FactorCopulaKernel` and `LinkCopula`. They are imported from their modules (not re-exported at
the top level).

```python
from flexpyirt import Model, TwoPL, fit
from flexpyirt.copulas import Frank, BoundaryMixture
from flexpyirt.factor_copula import FactorCopula

# A. Residual dependence inside testlets: the item response functions stay as they are.
spec = Model.uniform(TwoPL(), items=df.columns).with_copula(
    testlets={"passage1": ["q01", "q02", "q03"], "passage2": ["q07", "q08"]},
    copula={"passage1": Frank(), "passage2": BoundaryMixture()},
)
res = fit(spec, df)
res.copulas  # testlet, copula, items, delta, delta_se, kendall_tau, kendall_tau_se
res.local_dependence(df).pairs  # what the copulas leave unexplained
res.m2(df)

# B. Items linked to the latent variable by a copula instead of a logistic curve.
spec = Model.from_items({name: FactorCopula(4, link="gumbel") for name in df.columns})
res = fit(spec, df)
```

- The copulas of A are `Frank`, `CookJohnson`, `BoundaryMixture` and `GumbelHougaard`
  (`flexpyirt.copulas`). One or several groups, every latent distribution, and the multidimensional
  models (in a bifactor or two-tier model a testlet lies within one specific factor). With
  several groups each group has its own `delta_<testlet>` row; the same `free_id` in the parameter
  table makes them equal across groups. `fit(method=MHRM())`, `fit(method=SOMALA())`, `project()`
  and `dif_effect_sizes(data=)` raise `SpecificationError` for A (DESIGN §40.3, §40.6).
- DESIGN §40.6 lists what works with A and how each feature is defined under testlet dependence.
  `simulate_responses(spec, parameters=bank, dependence={"passage1": 2.0, ...})` simulates from a
  `Model`; `item_information()` of a testlet item is the information of its response alone.
- The links of B are `"normal"`, `"t"` (degrees of freedom `nu`, fixed; default 5), `"frank"`, `"gumbel"` and
  `"survival_gumbel"`. One factor, or two with `Model.with_factors(...)` and orthogonal factors
  (`FactorCopula(n_categories, link=, nu=)`; DESIGN §40.8). The user documentation says that
  multiple groups, fit statistics and information functions are not validated for B.

## 6.5 Added after M3 (names only; the implemented signatures are in the API reference)
- Estimation: `BAEM(squarem=, anderson=, warmup_dtype=, m_step_scale=, asymptote_m_step=)`,
  `MHRM(...)` (`fit(..., method=MHRM(), key=)`, DESIGN §42),
  `SOMALA(...)` (`fit(..., method=SOMALA(batch_size=), key=)`, DESIGN §46), `fit(..., weights=, cluster=,
  covariates=, n_starts=, start_scale=, key=)`, `Quadrature.qmc()` / `Quadrature.adaptive_qmc()`.
- Model structure: `Model.with_factors()`, `.with_bifactor()`, `.with_two_tier()`,
  `.with_exploratory_factors()`, `.with_latent_regression()`, `.with_item_design()`,
  `.with_copula()`.
- Exploratory models: `rotate()`, `Rotation`, `Loadings`, `FitResult.loadings()`, `FitResult.rotate()`.
- Inference: `FitResult.bootstrap()` (`BootstrapResult`), `.wald()`, `.profile_ci()`, `.lagrange()`.
- `pool_plausible_values()` (Rubin's rules; `PooledEstimate`).
- `flexpyirt.experimental` (not re-exported at the top level). The estimators (the six Gibbs
  samplers, `consensus_calibration()`, `link_periods()` and `population.consensus_population()`)
  emit `ExperimentalWarning` on every call; nothing else does (not the convergence diagnostics,
  `waic()`, `psis_loo()` and the other criteria, `GibbsPriors`, the methods of the results or the other functions of
  `population`). Contents: Bayesian estimation by Gibbs sampling (DESIGN §43), `gibbs_probit_2pl`,
  `gibbs_logistic_2pl`, `gibbs_logistic_rasch`, `gibbs_probit_graded`, `gibbs_probit_3pl`,
  `gibbs_logistic_3pl`, with `GibbsPriors`, `GibbsResult` and the convergence diagnostics
  (`rhat`, `rhat_basic`, `ess_basic`, `ess_bulk`, `ess_tail`, `mcse_mean`, `mcse_sd`). `group=`, `factors=` (also exploratory) and
  a marginal person step for the one-factor 3PL are included. Model evaluation from the marginal
  likelihood at the draws: `GibbsResult.person_loglik()`, `waic()`, `psis_loo()` and the
  `log_likelihood` group of `GibbsResult.to_inference_data(data)` (DESIGN §54.5, §54.7); the marginal DIC
  (`dic()`, `GibbsResult.person_loglik_at_mean()`), the comparison of models (`compare_elpd()`,
  `stacking_weights()`, `pseudo_bma_plus_weights()`) and `pareto_k_threshold()` (DESIGN §54.9.10).
  Consensus calibration of separately calibrated periods: `consensus_calibration()`
  (`ConsensusResult`; DESIGN §47.11–§47.25) and `link_periods()` (`PeriodLinks`; DESIGN §49.14).

## 7. Main classes and functions

The tools that need no fitted model (`polychoric` to `logistic_dif` in the table below, except
`model_parallel_analysis` and `dimensionality`) are defined in the flexpyctt distribution and
re-exported by flexpyirt; they take `rng` (a seed or `numpy.random.Generator`) instead of a JAX
`key`. `flexpyirt.polychoric` is the JAX implementation; `flexpyctt.polychoric` the NumPy / SciPy
one (DESIGN.md §16.18).

| Name | Kind | Role |
|---|---|---|
| `Model` | frozen dataclass | The whole specification. Built with `uniform`, `from_items`; `.fix`, `.fix_from`, `.prior`, `.equal_across_groups`, `.equal_across_items`, `.with_groups`, `.with_latent`, `.parameter_table` |
| `Rasch`, `TwoPL`, `ThreePL`, `FourPL`, `GRM`, `GPCM`, `PCM`, `Nominal` | frozen dataclass (satisfies `ItemModel`) | Item models |
| `items.ItemModel`, `items.ItemKernel`, `items.register_item_model` | Protocols, function | User-defined item models and their JSON registration (DESIGN §20) |
| `Normal`, `EmpiricalHistogram`, `DavidianCurve`, `NormalMixture` | frozen dataclass (satisfies `LatentDist`) | Latent distributions. `Normal.standard()`, `Normal.free()`, `DavidianCurve(degree)`, `NormalMixture(n_components)` |
| `LogNormalPrior`, `NormalPrior`, `BetaPrior`, `LogitNormalPrior`, `InverseWishartPrior`, `TruncNormal` (not implemented) | frozen dataclass | Priors (with `log_pdf`). The prior is called `NormalPrior` to avoid clashing with the latent `Normal` |
| `BAEM`, `MHRM`, `SOMALA`, `Quadrature` | frozen dataclass | Estimation settings. `MHRM` (Metropolis–Hastings Robbins–Monro, DESIGN §42) and `SOMALA` (stochastic optimisation by MALA with minibatches, DESIGN §46) need `fit(..., key=)` |
| `fit` | function | Estimation; returns a `FitResult`. `n_starts` / `start_scale` / `key` estimate several starting values in one batch and keep the best (DESIGN §30) |
| `enable_compilation_cache` | function | Opt-in persistent JAX compilation cache (`jax_compilation_cache_dir`), so a later process loads the compiled programs instead of compiling them; returns the cache directory. Never called on import (DESIGN §28) |
| `FitResult` | class | Result (`items`, `latent`, `parameters`, `vcov`, `loglik`, `score`, `summary`, `item_fit`, `person_fit`, `local_dependence`, `jsi`, `dif`, `m2`, `to_json` / `from_json`). Properties: `se_method` (`str` or `None`); `item_design` (DataFrame `feature`, `estimate`, `se` of the item design coefficients of `Model.with_item_design()`, or `None`; DESIGN §39); `latent_weights` (DataFrame `group`, `node`, `weight` of the `EmpiricalHistogram` weights, or `None` for other latent distributions); `free_parameter_names` (`list[str]`: the free parameters in the order of the `vcov` rows, the names that `wald()` and `profile_ci()` accept; DESIGN §37) |
| `dif_screen`, `dif_effect_sizes` | function | DIF workflow for unidimensional multiple-group models: screening every item with anchor purification (`strategy="all_others"` / `"sequential_free"` / `"sequential_constrain"`, likelihood-ratio or Wald tests; returns a `DIFScreenResult` with `table`, `history`, `flagged_items`, `anchor_items` and the final `fit`) and effect sizes (signed / unsigned expected-score differences, ESSD, RMSD, a test row). `FitResult.dif(..., test="wald")` adds Wald tests (DESIGN §16.22) |
| `project` | function | Projective IRT: a unidimensional `FitResult` on one factor of a bifactor, two-tier or confirmatory fit (`method="MML"`, `"logistic_kernel"`, `"normal_ogive"`; DESIGN.md §32) |
| `link` | function | Differentiable IRT scale linking (Haebara / Stocking–Lord, non-symmetric & symmetric; `transformation=` for a diagonal, orthogonal or oblique $\mathbf A$ in multidimensional models; robust Haebara with `loss="power"` / `"pseudo_huber"`; Haebara with common-item `item_weights=`; `method="precision_weighted"` for dichotomous, graded and GPCM common items, with per-location constants in `LinkResult.item_constants`); returns a `LinkResult` |
| `LinkResult` | class | Scale-linking result (`A`, `B`, `A_se`, `B_se`, `vcov`, `criterion`, `transformation`, `loss`, `loss_parameters`, `items`, `item_constants`, `transform_theta`, `inverse`, `summary`) |
| `link_chain` | function | Composes consecutive links into one, with standard errors over every form |
| `link_multiple` | function | Simultaneous linking of several forms (multiple equating coefficients: Haebara, Stocking–Lord, mean–mean, mean–geometric mean, and the likelihood-based `"likelihood"` / `"independent_likelihood"` that weight the estimates by their covariance; `"joint_haebara"` with free item parameters, robust `loss=` and `item_weights=`); returns a `MultipleLinkResult` (`links`, `constants`, `vcov`, `between`, `summary`) |
| `screen_common_items` | function | Common-item screening for linking and item parameter drift (robust z, displacement, expected-score RMSD; iterative purification with `link()`); returns a `CommonItemScreeningResult` |
| `CommonItemScreeningResult` | class | Screening result (`table`, `link`, `initial_link`, `kept_items`, `removed_items`, `history`, `flagged_items`, `summary`) |
| `stack_screening_tables` | function | Stacks the screening tables of several administrations with an `administration` column |
| `irt_equate` | function | IRT true-score / observed-score equating of the summed scores of a new form to an old form on one scale (or through a `LinkResult`); observed-score equating also for multidimensional fits; returns an `IRTEquatingResult` (`table`, `new_distribution`, `old_distribution`, `summary`) |
| `score_distribution` | function | Model-implied summed-score distribution of a form (items, group) in its fitted population |
| `scale_table` | function | Raw-to-scale table: $\theta$ per summed score (true score or EAPsum), its SE, and a clipped, rounded linear scale score; on a link's target scale with `link=`, and the conversion's own SEs with `se=True` |
| `polychoric` | function | Polychoric / tetrachoric correlation matrix (two-step ML, smoothing); returns a `PolychoricResult` |
| `parallel_analysis`, `velicer_map`, `empirical_kaiser` | function | Number-of-dimensions diagnostics; return `ParallelAnalysisResult`, `MAPResult`, `EmpiricalKaiserResult` (frozen dataclasses with `n_factors`) |
| `comparison_data` | function | Comparison-data method (Ruscio & Roche, 2012); returns `ComparisonDataResult` |
| `efa`, `hull` | function | Unrotated ULS / ML EFA of a correlation matrix with EFAtools' fit indices; the Hull method. Return `EFAResult`, `HullResult` |
| `dimtest` | function | DIMTEST with bootstrap bias correction; returns `DimtestResult` |
| `detect`, `exploratory_detect` | function | Confirmatory / exploratory DETECT; return `DetectResult`, `ExploratoryDetectResult` |
| `mantel_haenszel`, `mantel`, `generalized_mantel_haenszel`, `logistic_dif` | function | Observed-score DIF (flexpyctt): Mantel–Haenszel with ETS classes, Mantel's test, generalized MH, logistic regression; purification of the matching score. Return `DIFResult` (`table`, `anchor_items`, `n_iter`, `converged`, `flag_history`) |
| `score_responses`, `item_analysis`, `coefficient_alpha`, `coefficient_omega`, `distractor_analysis` | function | Classical item analysis (flexpyctt): keyed scoring, item statistics, alpha with Feldt's interval (`AlphaResult`), omega total (`OmegaResult`), option statistics |
| `model_parallel_analysis`, `dimensionality` | function | Model-based parallel analysis of a `FitResult`; the ensemble report. Return `ModelParallelAnalysisResult`, `DimensionalityResult` |
| `item_information`, `test_information`, `expected_score` | function | Item / test information (with the conditional SE) and expected scores of a `FitResult` at given `theta`; return DataFrames indexed by `theta` (DESIGN §18.2) |
| `information_matrix` | function | Test (or one item's) Fisher information matrix at given `theta`, a `(T, D, D)` array; for multidimensional models `item_information` / `test_information` take `direction=` (directional information and the composite SE) and `theta` of shape `(T, D)`, indexed by a factor-name `MultiIndex` (DESIGN §18.3) |
| `item_probabilities`, `empirical_item_curve`, `wright_map_table`, `item_parameter_covariance`, `latent_density`, `expected_score_difference` | function | The numbers behind the plots: trace lines (long DataFrame), observed category proportions in equal-count bins of EAP $\theta$ beside the model, the person scores and Thurstonian item thresholds of a Wright map (`WrightMapTable(persons, items)`), and each item's estimates of two parameters with their $2\times2$ block of `vcov`, the estimated latent density per group, and the expected-score differences of the focal groups from the reference group along $\theta$ (DESIGN §21) |
| `flexpyirt.plotting` | module | `plot_item_curves` (with observed proportions; one curve per group = DIF plot), `plot_information`, `plot_expected_score`, `plot_wright_map`, `plot_parameter_ellipses` (1σ / 2σ ellipses of two item parameters), `plot_common_items` (target against transformed source estimates of a `CommonItemScreeningResult`), `plot_latent_density` (steps for an empirical histogram), `plot_dif_effects` (expected-score differences over the latent density), `plot_local_dependence` (heat map of Q3*, Q3, Cramér's V or JSI); matplotlib from the optional extra `flexpyirt[plot]`, imported lazily (`MissingDependencyError` without it) (DESIGN §21) |
| `reliability`, `summed_score_table` | function | Marginal and empirical reliability; the summed-score EAP table (also `FitResult.score(method="EAPsum")`). Return DataFrames |
| `summed_score_distribution` | function | Lord–Wingersky / Poisson-binomial kernel on category probabilities (DESIGN §18.1) |
| `compare_fits` | function | Model-comparison table over fits of the same data: `n_params`, `loglik`, AIC, SABIC, HQ, BIC and likelihood-ratio tests against the previous row (mirt's `anova()`; DESIGN §24.1) |
| `FitResult.person_loglik` / `sabic` / `hq` | method / attributes | `person_loglik(data, *, group=None, covariates=None, item_names=None) -> ndarray`: the log marginal likelihood of each row on the quadrature of the fit (own group's latent distribution, EH weights, own prior under a latent regression; unweighted under `weights=`; 0 for a row that is all missing; `SpecificationError` for `Quadrature.adaptive_qmc()`). `sabic` and `hq` complete `aic` / `bic` with the definitions of `compare_fits` (DESIGN §54) |
| `experimental.GibbsResult.person_loglik`, `experimental.waic`, `experimental.psis_loo` | method / functions | `person_loglik(data, *, group=None, quadrature=None, batch_size=None) -> ndarray` of shape `(n_chains, n_draws, n_persons)`: the log marginal likelihood of each row at each posterior draw of the item parameters and of the latent distribution's parameters, with the person parameter integrated out on `quadrature` (default `Quadrature.default(n_factors)`; equispaced or Gauss–Hermite, up to 3 factors) by the quadrature of BA-EM, `batch_size` draws at a time (default: batches within 256 MiB). Every sampler and option (groups, confirmatory and exploratory factors, hierarchical item priors); stored `theta` draws are not used. `waic(log_likelihood) -> WaicResult` (`elpd`, `elpd_se`, `p_waic`, `lppd`, `waic`, `waic_se`, `elpd_pointwise`, `p_waic_pointwise`) and `psis_loo(log_likelihood, *, relative_efficiency=None) -> PsisLooResult` (`elpd`, `elpd_se`, `p_loo`, `lppd`, `looic`, `looic_se`, `elpd_pointwise`, `pareto_k`, `pareto_k_threshold`) are NumPy only. `GibbsResult.to_inference_data(data, *, group=None, quadrature=None, batch_size=None)` adds the ArviZ group `log_likelihood` (variable `responses`, dims `chain`, `draw`, `person`) for `az.loo`. One observation is a person: the criteria measure the prediction of a new person. Criteria from the conditional likelihood given `theta` are not offered (DESIGN §54.5, §54.7) |
| `experimental.dic`, `experimental.GibbsResult.person_loglik_at_mean`, `experimental.compare_elpd`, `experimental.stacking_weights`, `experimental.pseudo_bma_plus_weights`, `experimental.pareto_k_threshold` | functions / method | From the same `(n_chains, n_draws, n_persons)` array of `person_loglik()` and from the results of `waic()` / `psis_loo()`; NumPy and SciPy only (DESIGN §54.9.10). `dic(log_likelihood, *, log_likelihood_at_mean=None) -> DicResult` is the marginal DIC with both penalties and no headline number: `mean_deviance`, `p_v` ($2\operatorname{Var}_s(\ell_s)$, from the draws alone), and `deviance_at_mean`, `p_d` ($\bar D-D(\bar{\boldsymbol\eta})$), `dic_d` ($D(\bar{\boldsymbol\eta})+2p_D$), `dic_v` ($D(\bar{\boldsymbol\eta})+2p_V$, the form of Gelman et al., 2014, and of bleval; not $\bar D+p_V$ of R2jags, which is `mean_deviance + p_v`), which are `None` without `log_likelihood_at_mean`: without the plug-in point there is no DIC. A negative `p_d` is returned with a `FlexpyirtWarning`. `GibbsResult.person_loglik_at_mean(data, *, group=None, quadrature=None) -> ndarray` of shape `(n_persons,)` supplies the plug-in values: the likelihood at the mean over the draws of the reported arrays (`a`, `d`, `g`, `latent_sd`, `group_mean`, `group_sd`, `factor_correlation`), on the scale on which they are reported; `SpecificationError` for an exploratory model, whose mean of rotated slopes is not a plug-in point, so that an exploratory model gets the mean deviance and $p_V$ and no DIC. DIC is compared with the R package bleval on the same draws (logistic 2PL and Rasch; V111). `compare_elpd(results, *, reference=None, n_bootstrap=1000, seed=0) -> DataFrame` takes a mapping from model names to `WaicResult` or to `PsisLooResult` (not both) for the same persons in the same order (only the number of persons can be checked) and returns one row per model, sorted by `elpd`, with `elpd`, `elpd_se`, `p`, `elpd_difference` and `elpd_difference_se` (the model minus `reference`, by default the model with the largest elpd; $\sqrt{N\operatorname{Var}_i(d_i)}$), `stacking_weight`, `pseudo_bma_plus_weight` and, for PSIS-LOO, `n_high_pareto_k`. `stacking_weights(elpd_pointwise) -> ndarray` and `pseudo_bma_plus_weights(elpd_pointwise, *, n_bootstrap=1000, seed=0) -> ndarray` take an `(n_models, n_persons)` array of pointwise elpd; the Bayesian bootstrap of the second uses `numpy.random.default_rng(seed)`, so the same seed gives the same weights. `pareto_k_threshold(n_draws) -> float` is $\min(1-1/\log_{10}S,\,0.7)$; `PsisLooResult.pareto_k_threshold` holds it for the run and `PsisLooResult.n_high_pareto_k` counts the persons above it. `psis_loo()` raises no warning for them |
| `experimental.consensus_calibration`, `experimental.ConsensusResult` | function, frozen dataclass | `consensus_calibration(results, *, reference=None, link_through=None, anchors=None, n_link_draws=200, target_uncertainty=True, loss="pseudo_huber", ...) -> ConsensusResult`: combines the posterior draws of separately calibrated periods (2PL, graded or Rasch; a mapping of period label to `GibbsResult`) on the reference period's scale, each draw linked by a robust Haebara link and each period's prior counted once. `ConsensusResult` holds the consensus `mean`, `cov` and `precision` of the item parameters, the per-period summaries, `links`, `anchors`, `screening` and `rhat`; `parameter_names`, `summary()` (DESIGN §47.11–§47.25) |
| `experimental.link_periods`, `experimental.PeriodLinks` | function, frozen dataclass | `link_periods(results, *, reference=None, anchors=None, n_link_draws=1000, loss="pseudo_huber", ...) -> PeriodLinks`: the screening and per-draw links of `consensus_calibration` for 2PL fits (with or without `item_covariates=`), without the combination; pass the result to `experimental.population.consensus_population(..., links=)`. `PeriodLinks` holds `constants`, `reference_constants`, `converged`, `draw_index`, `anchors`, `screening`, `rhat`; `summary()` (DESIGN §49.14) |
| `experimental.rhat`, `rhat_basic`, `ess_basic`, `ess_bulk`, `ess_tail`, `mcse_mean`, `mcse_sd` | function | Convergence diagnostics of one quantity's draws, `(draws) -> float` with `draws` of shape `(n_chains, n_draws)` (DESIGN §43.8) |
| `simulate_responses`, `SimulatedData` | function, frozen dataclass | Simulated responses from a `FitResult` or a `Model` + item bank, with a JAX `key`; returns `responses`, `theta`, `group` (DESIGN §24.2) |
| `classification_accuracy` | function | Classification accuracy and consistency of cut scores (Lee, 2010, on the summed score; Rudner, 2001, 2005, on $\theta$; D and P approaches) for a unidimensional `FitResult`; returns a `ClassificationResult` (`summary`, `by_category`, `by_cut`, `conditional`, `accuracy_table`, `consistency_table`; DESIGN §18.4) |
| `LocalDependenceResult` | frozen dataclass | Returned by `FitResult.local_dependence()` (`pairs`, `q3`, `q3_mean`, `max_q3_star`) |
| `JSIResult` | frozen dataclass | Returned by `FitResult.jsi()` (`matrix`, `pairs`, `method`, `converged`) |
| `PolychoricResult` | frozen dataclass | `correlation`, `unsmoothed_correlation`, `thresholds`, `categories`, `n_obs`, per-pair `converged` / `at_boundary` / `zero_cell_corrected`, `smoothed`, `min_eigenvalue` |
| `errors` | module | Exceptions (base `FlexpyirtError`): `SpecificationError`, `IdentificationError`, `MissingDependencyError`, `PrecisionError` (no longer raised). Warnings (base `FlexpyirtWarning`): `ConvergenceWarning`, `HeywoodWarning`, `NotPositiveDefiniteWarning`, `PrecisionWarning`, `FixedLatentWarning`, `ScreeningWarning`. The base classes, `SpecificationError` and the first three warnings are flexpyctt's (DESIGN §10, §16.18) |
| `__version__` | `str` | Installed version of flexpyirt (from the git tag) |

## 8. Design commitments
- Public functions are keyword-only by default (`fit(spec, data, *, group=None, ...)`).
- String options are typed with `Literal` (`se: Literal["oakes", ...]`).
- Inputs accept pandas / polars / numpy. Column names become item names and NaN means missing; for
  numpy, pass `item_names=`. Item names and column labels must be `str` (non-`str` labels raise
  `SpecificationError`, #285). Group labels are matched as strings; different labels with the same
  string (`1` and `"1"`) and missing labels raise `SpecificationError` (#290).
- Specification errors raise `SpecificationError` **before** fitting, with a message naming the
  offending item and parameter.
- Anything random (plausible values, ...) takes an explicit `key: jax.Array` (no global random
  state).
