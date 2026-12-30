# Roadmap

English | [日本語](ROADMAP.ja.md)

A milestone is complete when all of its acceptance criteria are met. Milestones are not skipped.

## M0 Scaffold
- `uv` project, `src/flexpyirt/` layout, ruff / mypy / pytest configuration, GitHub Actions
  (Linux, Python 3.11–3.13).
- `flexpyirt.errors`, the x64 check, and empty `Model` / `fit` / `FitResult` types only.
- **Acceptance**: CI passes. The package imports after an editable install
  (`uv run --isolated --no-project --with-editable .`). Environments are managed with uv only, no
  pip.

## M1 Single-group 2PL / Rasch BA-EM
- Compile layer: pattern compression, ParameterTable, FreeMap (the mechanism for fixing and
  equality constraints).
- Core: E-step, item-wise Newton M-step (vmap), EM loop in `lax.while_loop`, Normal(0,1) fixed.
- SE: Oakes and direct Hessian.
- Scoring: EAP.
- **Acceptance**: V1, V2, V10 (Oakes) within tolerance. The EM monotonicity test passes.

## M2 Multiple groups, FIPC, GRM, missing data
- Per-group latent distributions (Normal, free), equality across groups (shared `free_id`),
  identification checks.
- FIPC (fixed items + latent distribution estimated).
- GRM. Missing data (MAR).
- **Acceptance**: V3, V4, V5, V9 within tolerance. Unidentified specifications raise
  `IdentificationError`.

## M3 EH, MAP, 3PL/4PL, GPCM, SQUAREM
- [x] EmpiricalHistogram (`EmpiricalHistogram`, reference group standardized by a moment-constrained M-step, square-root-scale SQUAREM; validated in V6).
- [x] Priors and MAP (`NormalPrior`, `LogNormalPrior`, `BetaPrior`, `Model.prior()`, `FitResult.log_posterior`, validated in V7).
- [x] 3PL / 4PL (`ThreePL`, `FourPL`, `HeywoodWarning`, validated in V11).
- [x] GPCM / PCM (`GPCM`, `PCM`, validated in V8).
- [x] SQUAREM (`BAEM(squarem=True)`, scheme S3 with monotonicity/feasibility safeguard; all mirt agreement suites pass with and without SQUAREM).
- [x] Benchmarks (wall time against mirt; now notebooks in flexpyirt-tutorials, DESIGN §16.25).
- **Acceptance**: V6, V7, V8, V11 within tolerance. Agreement also holds with SQUAREM.

## M4 Results and first multidimensional models
- [x] `FitResult.summary()`, `FitResult._repr_html_()`, and delta-method SEs for the display IRT
  parameterization (`b_se` / `bk_se`, validated in V12).
- [x] `FitResult` JSON I/O (`FitResult.to_json`, `FitResult.from_json`).
- [x] Scoring (MAP, ML, WLE, plausible values; validated in V13).
- [x] Confirmatory 2–3 dimensional MIRT (`Model.with_factors()`, product grids, MVN correlations,
  Oakes/Hessian SEs, EAP, MAP, ML and WLE scoring; validated in V14; multiple groups validated in V21).
- **Acceptance**: EAP / MAP agree with mirt's `fscores`. A two-dimensional confirmatory model
  agrees with mirt.

## M5 and later (candidates)
- [x] M-step for equality constraints across items (`Model.equal_across_items()`, shared
  `free_id`s across items and item models; joint Newton per connected component; validated
  in V16).
- [x] Davidian-curve latent distributions (`DavidianCurve`, single-group unidimensional, analytically standardized, Oakes/Hessian SEs; validated in V19).
- [x] Normal-mixture latent distributions (`NormalMixture`, single-group unidimensional, mirt's
  mixture parameterization analytically standardized, Oakes/Hessian SEs; validated in V22).
- [x] Differentiable linking (`link()`, `LinkResult`: Haebara / Stocking–Lord, non-symmetric and
  symmetric, Ogasawara delta-method SEs via autodiff; validated in V20 for 2PL, 3PL, GRM, GPCM and
  mixed 2PL + GPCM common items).
- [x] IRT true-score and observed-score equating and raw-to-scale tables (#106; `irt_equate()`,
  `score_distribution()`, `scale_table()`; unidimensional, every item model, single and multiple
  groups; validated in V51 against equateIRT, SNSequate and references built from mirt and the
  equate package). Standard errors of equated scores (`irt_equate(..., se=True)`), chain links
  (`link_chain()`) and exact inverse links (`LinkResult.inverse()`) in #180 (DESIGN §35; V63
  against equateIRT). Simultaneous linking of several forms (`link_multiple()`: Haebara,
  Stocking–Lord, mean–mean and mean–geometric-mean multiple equating coefficients) and
  conversion SEs in `scale_table(..., link=, se=True)` in #180 (DESIGN §35; V70 against
  equateMultiple). Multidimensional links in `link_chain()` and `inverse()` with delta-method
  SEs in #206 (DESIGN §35.15; checked by central differences, no R reference); multidimensional
  `link_multiple()` (diagonal, orthogonal, oblique; Haebara and Stocking–Lord) in #206 (DESIGN
  §35.16; V94). Multidimensional observed-score `irt_equate()` and `score_distribution()` in #206
  (DESIGN §35.17; V103, no R reference).
  Likelihood-based simultaneous linking, which weights the item parameter estimates by their
  covariance matrices (`link_multiple(method="likelihood" | "independent_likelihood")`; Battauz,
  2017; DESIGN §35.18; V100 against equateMultiple).
- [x] Precision-weighted linking (#315; `link(method="precision_weighted")`, dichotomous, graded
  and GPCM common items, unidimensional; DESIGN §48; V99 against the paper's example and base R
  on the V20 mirt calibrations, including GRM, GPCM and mixed 2PL + GPCM).
  Nominal and multidimensional items and `link_multiple()` are not done.
- [x] Item fit: S-X2 (`FitResult.item_fit()`, unidimensional, per group for multiple groups; validated in V15).
- [x] DIF: multiple-group likelihood-ratio tests (`FitResult.dif()`, schemes `add` / `drop`,
  Holm / BH adjustment; validated in V17).
- [x] M2 limited-information goodness of fit (`FitResult.m2()`, single-group unidimensional
  $M_2$ / $M_2^*$, RMSEA + CI, SRMSR, dichotomous TLI / CFI; validated in V18).
- [x] Nominal response model (`Nominal(n_categories)`, Thissen, Cai & Bock (2010) parameterization as in
  mirt's `itemtype = "nominal"`; validated in V23 for one and two factors, three factors
  unit-tested only).
- [x] Dimensionality diagnostics (DESIGN.md §16.8; question A "how many dimensions" kept apart
  from question B "is essential unidimensionality tenable"; they do not feed a fit; exploratory
  MIRT is planned separately, DESIGN §41):
  - [x] D1 polychoric / tetrachoric correlations with smoothing (`polychoric()`, `PolychoricResult`;
    validated in V24 against `lavaan::lavCor` and `psych::polychoric` / `cor.smooth`).
  - [x] D2 eigenvalues, parallel analysis, revised MAP, EKC (`parallel_analysis()`, `velicer_map()`,
    `empirical_kaiser()`; validated in V25 against EFAtools, psych and EFA.dimensions).
  - [x] D3 local dependence Q3 / Q3* / LD-X2 / G2 (`FitResult.local_dependence()`, vs `mirt::residuals`)
    and model-based parallel analysis (`model_parallel_analysis()`, vs `ltm::unidimTest`); the ensemble
    `dimensionality()` (validated in V26; the ensemble by recomputation).
  - [x] JSI (Edwards, Houts & Cai, 2018; `FitResult.jsi()` with the refit and two approximations
    without refitting; the refit validated in V31 against `mirt::residuals(type = "JSI")`).
  - [x] D4 DETECT, confirmatory and exploratory (`detect()`, `exploratory_detect()`; validated in V27
    against `sirt::conf.detect` / `expl.detect` with sum-score conditioning; kernel-smoothed
    conditioning and the genetic partition search not implemented).
  - [x] D5a ULS / ML EFA implemented in flexpyirt (`efa()`; `factor_analyzer` fails with scikit-learn
    1.8+, DESIGN §16.8) and the Hull method (`hull()`); validated in V28 against EFAtools `EFA` / `HULL`
    and `psych::fa`.
  - [x] D5b comparison data (`comparison_data()`; validated in V29 against EFAtools `CD()` and
    its generator).
  - [x] D6 DIMTEST with bootstrap bias correction (`dimtest()`; accepted in V30 on a simulation study:
    type I error 0.5–1.0% at .05, conservative; power 0.99–1.00).
- [x] Observed-score DIF in flexpyctt (#102; DESIGN §16.20): Mantel–Haenszel with ETS classes
  (`mantel_haenszel()`), Mantel's test for ordered items (`mantel()`), generalized MH
  (`generalized_mantel_haenszel()`) and logistic regression (`logistic_dif()`), with
  purification; validated in V47 against difR and `mantelhaen.test()`.
- [ ] Ordinal logistic-regression DIF (#102, second PR; reference `difR::difPolyLogistic`).
  Belongs to flexpyctt, in its own repository since 2026-11-27; not in flexpyctt 0.1.0.

## M6 Lifting the single-group / unidimensional restrictions
Each item is accepted when its mirt (or independent) comparison passes; the issue lists the reference.
- [x] Davidian curve and normal-mixture latent distributions in multiple-group models (#75;
  DESIGN §27): one family per model, a shape per group, anchored or FIPC designs, Oakes / Hessian
  SEs, EAP / PV, `item_fit()` per group (S-X2 now also for one group), JSON unchanged. Validated
  in V56 (mirt `multipleGroup(customGroup = ...)` with an independent R likelihood).
- [x] M2 for multiple groups, missing data and MAP fits (#76; DESIGN §16.23, validated in V42):
  stacked statistic over groups with the group rows of $\Delta$ scaled by $\sqrt{N_g/N}$,
  pairwise-available margins with their exact covariance under MCAR, and MAP fits evaluated at the
  MAP estimates (as mirt). Multiple-group `DavidianCurve`, EH and mixtures still raise.
- [x] M2 and S-X2 for confirmatory multidimensional models (#77): `FitResult.m2()` and
  `FitResult.item_fit()` for single-group `with_factors()` models (2–3 factors, product grid;
  validated in V39). Bifactor / two-tier and multiple-group multidimensional models still raise.
- [x] Linking for 4PL, nominal and multidimensional models (#78; `link(..., transformation=)` with a
  diagonal, orthogonal or oblique $\mathbf A$ for confirmatory two- and three-factor models;
  validated in V40).
- [x] Many groups (#79; DESIGN §12 open question 2, §26): the E-step and Oakes' cross term run
  over fixed-size single-group blocks of patterns (cost linear in respondents, compile time
  independent of the number of groups), the latent M-step is `vmap`ped over the stacked group
  parameters, and `with_groups()` takes a mapping. Validated against mirt `multipleGroup` with 10
  groups (V55); benchmarks for 10, 50 and 200 groups (flexpyirt-tutorials).
- [x] Confirmatory models with 4–5 factors through fixed-node quasi-Monte Carlo quadrature (#164;
  `Quadrature.qmc()`, DESIGN §31). Validated in V60 against mirt EM on a $13^4$ grid (mirt's own
  `QMCEM` fails on that case).
- **Acceptance**: each item validated against mirt (or an independent R implementation) within the
  VALIDATION.md tolerances.

## M7 Bifactor, diagnostics, information and survey designs (in this order)
1. [x] Bifactor and two-tier models with dimension reduction (#80).
   - [x] Bifactor models (`Model.with_bifactor()`, single group, any number of specific factors,
     Oakes/Hessian SEs, EAP scoring; validated in V32 against mirt `bfactor()`).
   - [x] Two-tier models (`Model.with_two_tier()`, one or two correlated primary factors plus
     specific factors, single group, Oakes/Hessian SEs, EAP scoring; validated in V33 against mirt
     `bfactor(model2 = )`).
2. [x] Local dependence (Q3, LD-X², JSI) for multiple groups, non-Normal latent and
   multidimensional / bifactor models (#81).
   - [x] `FitResult.local_dependence()` (Q3, Q3\*, LD-X², G²) for multiple groups, `EmpiricalHistogram` /
     `DavidianCurve` / `NormalMixture` latent distributions and confirmatory 2–3 factor models
     (validated in V26 against mirt `residuals()`; the mixture case given the density only).
   - [x] `FitResult.local_dependence()` for bifactor and two-tier models, with the expected tables on
     the reduced grids (validated in V38 against mirt `residuals()` on `bfactor()` fits).
   - Not implemented (decided, #81): JSI beyond single-group unidimensional `Normal` models. JSI is
     defined only for single-group unidimensional models; its multidimensional / multiple-group
     extension has not been studied and there is no reference implementation (mirt's
     `type = "JSI"` needs one factor). `jsi()` raises `SpecificationError` for these models
     (DESIGN.md §16.17).
3. [x] Item / test information, reliability and summed-score EAP (#82), on a public Lord–Wingersky /
   Poisson-binomial kernel (#83).
   - [x] Kernel (#83): `summed_score_distribution()`, the Lord–Wingersky recursion as a
     Poisson-binomial kernel in linear and log space, the DFT-CF method, and normal / refined normal /
     Poisson approximations for dichotomous items; `jit` / `vmap` / autodiff; validated in V36 against
     `poibin`, `dpois` and mirt's EAPsum tables.
   - [x] Unidimensional models, single and multiple groups (#82): `item_information()`,
     `test_information()`, `expected_score()`, `reliability()` (marginal and empirical; `Normal` latent
     distributions), `summed_score_table()` and `FitResult.score(method="EAPsum")`; validated in V37
     against `iteminfo()`, `testinfo()`, `expected.item()` / `expected.test()`, `marginal_rxx()`,
     `empirical_rxx()` and `fscores(method = "EAPsum")` for 2PL, 3PL, GRM, GPCM, nominal, a
     mixed-format test and a two-group model.
   - [x] Multidimensional models (confirmatory 2–3 factors, bifactor, two-tier; single and multiple
     groups): `information_matrix()`, directional information with `item_information(direction=)` /
     `test_information(direction=)` (with the SE of the composite) and `expected_score()`; validated in
     V43 against `iteminfo(multidim_matrix = TRUE)`, `iteminfo(degrees = )`, `testinfo(degrees = )` and
     `expected.item()` / `expected.test()`.
4. [x] Sampling (survey) weights (#84).
   - [x] `fit(..., weights=...)`: weighted marginal likelihood with weighted pattern compression
     for EM, SQUAREM, multiple groups, missing data and FIPC; BIC with the sum of the weights;
     Oakes / Hessian SEs with a warning (valid for frequency weights only); validated in V34
     against mirt's `survey.weights` (2PL, GRM, two groups, FIPC, bifactor). Design-consistent SEs come with
     #85; item fit, M2, local dependence, JSI and DIF raise an error for weighted fits.
   - [x] Design-based standard errors: `fit(..., weights=, se="sandwich")` with
     $\sum_iw_i^2s_is_i^\top$ (DESIGN §17.6); validated in V57.
5. [x] Robust standard errors: sandwich and cross-product (#85).
   - [x] Without sampling weights: `fit(se="sandwich" | "crossprod")` for single and multiple groups,
     FIPC, EH, 2–3 factors and priors (not with Davidian curves, normal mixtures, bifactor or two-tier models); validated in V35
     against mirt `SE.type = "sandwich"` / `"crossprod"`.
   - [x] With sampling weights and clusters: weighted sandwich, `crossprod` with weights (mirt's
     definition, frequency-weight warning) and the cluster-robust sandwich `fit(..., cluster=)` with
     $G/(G-1)$ (DESIGN §17.6); validated in V57 against R references built from mirt's weighted
     Oakes covariance and numDeriv person scores.
- **Acceptance**: V-numbered comparisons with mirt `bfactor()`, `residuals()`, `iteminfo()` /
  `testinfo()` / `marginal_rxx()` / `fscores(method = "EAPsum")`, `survey.weights` and
  `SE.type = "sandwich"` / `"crossprod"`.

## Field features
- [x] Plots (#103): `item_probabilities()`, `empirical_item_curve()` and `wright_map_table()` return
  the numbers behind the figures; `flexpyirt.plotting` (`plot_item_curves` with observed proportions and
  per-group curves for DIF, `plot_information`, `plot_expected_score`, `plot_wright_map`) draws them with
  matplotlib from the optional extra `flexpyirt[plot]`. Unidimensional models, every item family, single
  and multiple groups; validated in V48 against mirt `itemfit(return.tables = TRUE)`, `probtrace()`,
  `coef(IRTpars = TRUE)` and TAM `tam.threshold()`.
- [x] Figures of the diagnostics (DESIGN §21 items 7–12): `plot_common_items`, `plot_latent_density` with
  `latent_density()`, `plot_dif_effects` with `expected_score_difference()`, `plot_local_dependence` (V108).
  Implemented on 2026-12-25 (#404–#407). `expected_score_difference()` is compared with mirt
  `probtrace()` and `DRF()`, and the Davidian density with mirt's prior weights; the rest is checked
  against closed forms and SciPy, and by the drawn data equalling the tables (V108; the tests pass
  in the nightly CI).
- [x] DIF workflow (#104): `dif_screen()` screens every item with anchor purification
  (`"all_others"`, `"sequential_free"`, `"sequential_constrain"`; likelihood-ratio or Wald tests) and
  returns the final partially invariant fit; `dif_effect_sizes()` gives signed / unsigned expected-score
  differences, ESSD, RMSD and a test (DTF) row; `FitResult.dif(test="wald")`. Unidimensional
  multiple-group models, two or more groups; validated in V49 against mirt `DIF(scheme = "drop" /
  "drop_sequential" / "add_sequential", Wald = TRUE)`, `DRF()` point estimates, `empirical_ES()` and
  `RMSD_DIF()`.
- [x] Common-item screening for linking and item parameter drift (#105; `screen_common_items()`,
  `CommonItemScreeningResult`, `stack_screening_tables()`: robust z, displacement and
  expected-score RMSD with iterative purification, unidimensional; validated in V50).
- [x] Person fit and residual item fit (#108): `FitResult.person_fit()` ($l_z$, $l_z^*$, person
  infit / outfit with $z$ values) and `FitResult.item_fit(statistics=("infit", "outfit"))` for
  unidimensional models (every item model, missing data, multiple groups); validated in V53 against
  mirt `personfit()` / `itemfit(fit_stats = "infit")` and sirt `personfit.stat()`; $l_z^*$ against an
  R recomputation of the formulas and a simulation of its null distribution (no R package
  reference; pending the owner's acceptance).
- [x] Model-comparison table and simulation of responses (#109): `compare_fits()` (AIC, SABIC, HQ,
  BIC, likelihood-ratio tests; mirt's `anova()`) and `simulate_responses()` / `SimulatedData` (from
  a `FitResult` or a `Model` with an item bank; every item model, latent distribution and model
  structure; JAX key). Validated in V54.
- [x] Classification accuracy and consistency for cut scores (#107; `classification_accuracy()`,
  `ClassificationResult`: Lee, 2010, on summed-score cuts and Rudner, 2001, 2005, on $\theta$
  cuts, D and P approaches, kappa, per-cut false positive / negative rates, unidimensional models,
  single and multiple groups; validated in V52 against cacIRT and a recomputation from mirt).
- [x] Latent regression (#179, DESIGN §34): `Model.with_latent_regression()`, `fit(..., covariates=)`,
  conditional EAP / MAP / PV with `FitResult.score(..., covariates=)`. Single group, one factor,
  `Normal` latent distribution, Oakes / Hessian SEs. V62 against mirt `covdata =` / `formula =`
  (estimates, log-likelihood, EAP / MAP; SEs through the log-likelihood).
  Stage 2: multiple groups (per-group intercept and residual variance,
  coefficients shared by default or per group through the table; identification rank check) and
  `pool_plausible_values()` / `PooledEstimate` (Rubin's rules, Barnard–Rubin df). V69: mitools /
  mice for the pooling, and for the groups mirt single-group fits with a group dummy plus an R
  marginal likelihood for a free focal variance (mirt's `multipleGroup()` has no latent
  regression). Stage 3a: 2–3 confirmatory factors
  ($\boldsymbol\theta_i\sim N(\boldsymbol\mu+B^\top\mathbf x_i,\Sigma)$, rows `beta_<name>_<m>`;
  DESIGN §34.12), V85 against mirt `formula = list(F1 = ..., F2 = ...)`.
  Stage 3b: `se="crossprod"` / `"sandwich"` (with weights and clusters) for
  latent regressions (DESIGN §34.13), V86 against an R marginal likelihood with numDeriv person
  scores. Stage 3c: statistics after the fit with the
  persons' priors (`covariates=` in `item_fit`, `person_fit`, `local_dependence`, `m2`, `jsi`,
  per-person EAPsum, `simulate_responses`; item-only information and true-score equating; DESIGN
  §34.14), V87 against mirt (infit / outfit, person fit, test information) and an R
  recomputation (S-X2, EAPsum, LD, M2, JSI). Still
  raising by design: marginal reliability, summed-score tables, observed-score equating,
  `project()`, `dif()`.
- [x] Parametric and nonparametric bootstrap on the batched estimator (#181, DESIGN §36):
  `FitResult.bootstrap()`, `BootstrapResult` (replicate estimates, bootstrap SEs, percentile
  intervals, `statistic(fit, data)` and its bootstrap p-value). V64: mirt `boot.mirt()` within
  Monte Carlo error and a type I error study of the bootstrap M2 test.
- [x] General Wald tests and profile-likelihood intervals (#182, DESIGN §37): `FitResult.wald()`
  (linear and nonlinear), `FitResult.profile_ci()`, `FitResult.free_parameter_names`. V65 against
  mirt `wald()` and `PLCI.mirt()`.
- [x] Lagrange multiplier (score) tests (#183, DESIGN §38): `FitResult.lagrange()` for releasing
  fixed parameters and equalities (full score; Holm / BH). V66 against a recomputation from mirt's
  pieces (mirt's `lagrange()` is wrong).
- [x] Design-based bootstrap under sampling weights and clusters (#217, DESIGN §36.8):
  `bootstrap(..., kind="nonparametric", weights=, cluster=)`, the Rao–Wu–Yue rescaling bootstrap.
  V91: every replicate against mirt refits with survey's `subbootweights()` multipliers, and a
  repeated-sampling study of an informative two-stage design.
- [x] Profile intervals and score tests under sampling weights and clusters (#217, DESIGN §37.8,
  §38.8): `profile_ci()` with the Rao–Scott design effect on each cut-off, `lagrange()` as the
  generalized score test with the design-based variance. V92 against an R recomputation (mirt
  refits with `survey.weights`, numDeriv scores and Hessian).
- [x] Item designs (#184, DESIGN §39): `Model.with_item_design()` (LLTM for Rasch intercepts, 2PL
  intercepts or slopes), `FitResult.item_design`. Single group, one factor; JSON later. V67 against
  TAM (SEs through a numerical Hessian; TAM's differ).
- [x] Item designs, stage 2 (#184, DESIGN §39): designs indexed by `(item, param)`, so the category
  intercepts of PCM / GPCM / GRM items (the LPCM) and several parameters at once can be structured;
  JSON save / load (schema 14). V68 against TAM (PCM, GPCM, slopes and intercepts together; GRM
  through equalities). Still open: multiple groups and
  factors, weights, several starts, accelerated EM.
- [x] Item designs, stage 3 (#184, DESIGN §39.9): multiple groups (the coefficients are common to
  the groups and link them), several factors, bifactor and two-tier models; the identification
  check knows when a design fixes the location. V79 against TAM (two groups, Rasch and 2PL; two
  dimensions). Still open: weights, several starts,
  accelerated EM.
- [x] Item designs, stage 4 (#184, DESIGN §39.10): sampling weights, `se="sandwich"` (also with
  `cluster=`) and `se="crossprod"`. V80 against TAM `pweights`.
  Still open: several starts, accelerated EM.
- [x] Item designs, stage 5 (#184, DESIGN §39.11): `fit(n_starts > 1)` and `BAEM(squarem=True)`
  (checked against plain EM in unit tests). Anderson acceleration and the `float32` warmup stay
  unsupported.
- [x] Residual-dependence copulas (DESIGN §40.1–40.7): `Model.with_copula()`, `flexpyirt.copulas`
  (`Frank`, `CookJohnson`, `BoundaryMixture`), `FitResult.copulas`. Starts with a single group, one
  factor, a `Normal` latent distribution and binary items. Hessian / Oakes SEs, EAP / MAP. Downstream
  features that assume local independence raise. V71 against sirt's `rasch.copula2()` (the
  comparison with the R `copula` package is not done; DESIGN §40.9). Polytomous items, `GumbelHougaard`, multiple groups, JSON and simulation from a
  fit are covered as well (R references exist for binary items in one group only).
  Scores (MAP / ML / WLE / PV / EAPsum), the summed-score table, test
  information and reliability and the bootstrap are covered too (checked against an enumeration of
  all patterns), and so are fit statistics (S-X2, person fit, M2, local dependence), equating and
  classification from score distributions, profile-likelihood intervals, Lagrange multiplier tests
  and robust SEs. Item information, JSI, standard errors of equated scores and simulation from a
  `Model` (`dependence=`) are covered too (V82: item information against mirt's `iteminfo()`, test
  information against an independent R computation; DESIGN §40.9). Combinations (DESIGN §40.3;
  V83, #216): every latent distribution
  (`EmpiricalHistogram`, `DavidianCurve`, `NormalMixture`), parameters shared across items and
  testlets (`equal_across_items()`, a `free_id` shared between testlets, a common `delta`), and
  multidimensional models (`with_factors`; `with_bifactor` / `with_two_tier` with every testlet
  inside one specific factor), with EAP / MAP / ML / WLE / PV scores and the test information
  for `with_factors`. V83 compares pattern log-likelihoods with an independent R implementation;
  estimation is checked against direct computations.
- [ ] Residual-dependence copulas, next stages (DESIGN §40.3): priors on $\delta$, latent
  regression, item designs, and S-X2 / M2 / local dependence for multidimensional models with
  testlets.
- [x] Factor-copula item model (DESIGN §40.8): `flexpyirt.factor_copula.FactorCopula(n_categories,
  link=)`, linked to the latent variable by a bivariate normal, Frank, Gumbel or survival Gumbel
  copula. One factor in stage 1 (two factors and the `"t"` link: stage 3 below). Implemented with the public extension contract only (no change to the core).
  Documented for users (guide, API reference, theory, features, accuracy); not re-exported at the
  top level, which is still open (the owner's decision). V72 against
  FactorCopula's `mle1factor()`. Stage 3 of #216 (two
  factors through `Model.with_factors(..., correlated=False)`, and the `"t"` link with fixed
  $\nu$) is implemented and compared with FactorCopula's `mle1factor()` / `mle2factor()` in V96.
- [x] Projective IRT (`project()`): a unidimensional model on one factor of a bifactor, two-tier or
  confirmatory fit by MML-PIRT (Chalmers, Falk & Reise, 2026; 2PL and GRM items; Oakes, complete and
  Hessian SEs) or the closed forms of Ip (2010) and Stucky et al. (2013) with delta-method SEs.
  Validated in V61 against mirt `pirt()`.
- [x] Projective IRT for more item models (#173, DESIGN §32.1): 3PL / 4PL by every method with
  `g` / `u` kept at the parent's estimates; GPCM, nominal and user-defined items by MML only;
  Rasch and PCM rejected. V61c-e against mirt `pirt()` (3PL with `g` fixed through `pars`, GPCM,
  nominal).
- [x] Projection of weighted fits (#173, DESIGN §32.2): `project(..., weights=)` with the parent's
  weights (checked by their sum); weighted E-table, objective and log-likelihood; MML SEs warn as
  for `fit(..., weights=)`. V61f against mirt `pirt(survey.weights = )`.

## Exploratory MIRT and rotation (DESIGN §41)
Implemented on 2026-12-01; each item is checked when its comparison passes the nightly CI.
- [x] Exploratory model specification: `Model.with_exploratory_factors(n_factors, *, anchors=None)`
  (mirt's echelon identification on the last items, $N(\mathbf 0,\mathbf I)$ latent), starting
  values from polychoric correlations and ULS EFA, 2PL / GRM / GPCM items, reflection to positive
  slope sums and a warning for weak anchors; JSON schema 15.
- [x] Unrotated exploratory fits with $D=2,3$ on product grids. V75 against mirt `mirt(data, D)`
  (estimates, log-likelihood, Oakes SEs, EAP).
- [x] Analytic rotation in JAX: `flexpyirt.rotate()` (GPA with a Newton finish; varimax,
  quartimax, oblimin / quartimin, geomin, promax, target with partial targets; random starts).
  V76a against GPArotation on fixed loading matrices.
- [x] Rotated results: `FitResult.loadings(rotation=)`, `FitResult.rotate()` (the equivalent
  rotated model, for scores and the other methods) and `summary(rotation=)`. V76b against mirt
  `summary(rotate = )`, `coef(rotate = )`, `fscores(rotate = )`.
- [x] $D=4,5$ with one-stage QMC (no first stage, since the latent distribution is fixed). V75's
  four-factor case against mirt EM on an $11^4$ grid.
- [x] Standard errors of rotated loadings, factor correlations and slopes (implicit
  differentiation and the delta method). V77 against an R numerical delta method; unit test
  against finite differences of the whole rotation.
- [x] Adaptive QMC for six to nine factors (`Quadrature.adaptive_qmc()`; Laplace-centered
  per-pattern Sobol points, L-BFGS per stage; study in `studies/adaptive_qmc_study.py`). V78:
  exact factorization with six factors, two factors against Gauss–Hermite, six-factor
  exploratory fit against mirt MH-RM.
- [x] Adaptive QMC beyond one group (#215): multiple groups with free latent means, variances and
  correlations, priors and bounds, parameters shared across items, several starts, weights and
  clusters (`se="sandwich"` / `"crossprod"`), and MAP / ML / WLE / PV scores. V89 against mirt EM
  on a fine grid and BA-EM on a Gauss–Hermite grid.
- [x] Exploratory models with 3PL, 4PL and nominal items (#215; nominal loadings with mirt's
  scoring-function rescaling). V88 against mirt `mirt(data, 2, itemtype = )` (estimates,
  log-likelihood, Oakes SEs, rotated loadings, rotated slopes and EAPs for 3PL; the 4PL on the
  log posterior, since mirt's EM stops short of the maximum).
- [x] `compare_fits()` warns that the likelihood-ratio test between exploratory models with
  different numbers of factors is not chi-square (§41.8).

## MH-RM estimation (DESIGN §42)
Each item is checked when its comparison passes the nightly CI.
- [x] `fit(..., method=MHRM(), key=)`: Metropolis–Hastings Robbins–Monro (Cai, 2010) with mirt's
  three stages and defaults, for single-group multidimensional Normal models (exploratory and
  confirmatory, free latent correlations allowed) with 2PL, GRM and GPCM items; Louis
  standard errors from the sampler at the estimate; the result's log-likelihood, scores and other
  methods on a deterministic quadrature (product grid, QMC, or adaptive QMC for $D\ge6$). V74
  (agreement with BA-EM for $D=2$, exact factorization for $D=6$, mirt MH-RM on the six-factor
  exploratory 2PL of V78c and a three-factor confirmatory GRM).
- [x] `bootstrap()` and `profile_ci()` on MH-RM fits (#217, DESIGN §42.9): replicates refitted by
  MH-RM with threaded keys; profiles by BA-EM on the result's quadrature. V93 (profile equal to
  the BA-EM fit's; MH-RM bootstrap against BA-EM refits of the same replicates).

- [x] MH-RM with multiple groups (#215; group-wise item parameters and latent distributions).
  V90 against mirt `multipleGroup(method = "MHRM")` and EM. Non-normal latent distributions stay
  out: mirt's MH-RM refuses them, so there is no reference.

## Stochastic optimisation with MALA and minibatches (DESIGN §46)
Each item is checked when its comparison passes the nightly CI.
- [x] `MHRM(sampler="mala")`: the Metropolis-adjusted Langevin sampler of the person traits as an
  option of MH-RM (Oka, Chen & Moustaki, 2025). V97a (the kernel against its formulas and the
  posterior on a grid) and V97b (agreement with BA-EM).
- [x] `fit(..., method=SOMALA(batch_size=...), key=)`: MALA draws, stochastic gradient updates
  with a preconditioner on all persons or on minibatches, Polyak–Ruppert averaging,
  Louis standard errors; the models of MH-RM. V97c–f (BA-EM for $D=2$, exact factorization for
  $D=6$, the mirt references of V74c and V78c).
- [x] Speed against MH-RM as the number of factors and $N$ grow (DESIGN §46.9 (g)). The scaling of
  the gain and the sampling of the batches are decided (§46.10, #324). Measured 2026-12-23 up to 8
  factors and $N=16000$ (§46.10).
- [x] `bootstrap()` and `profile_ci()` on SOMALA fits (DESIGN §46.15). V97 (g): replicates against
  BA-EM refits of the same rows, profile equal to the BA-EM fit's.

## Robust linking (DESIGN §47)
Each item is checked when its comparison passes the nightly CI.
- [x] `link(..., method="haebara", loss="power" | "pseudo_huber")`: Haebara linking with a robust
  loss on the category-curve differences (He, Cui & Osterlind, 2015; Robitzsch, 2020; the link of
  Jewsbury et al., 2026), one factor, with delta-method standard errors. V98a–d (reductions to
  the squared loss, a reference built in R, sirt's `linking.haebara` with a weight on the source
  study, standard errors against recomputed links).
- [x] Recovery of the constants when anchors drift, against the squared loss, and the default
  `huber_scale` = 0.03 (V98e; DESIGN §47.7, §47.8), and against `screen_common_items()` followed by the
  squared link (`validation/simulation/robust_linking/`, with a nightly test of its clearest case).
- [x] The robust loss with several factors, every `transformation`, with delta-method standard
  errors (V98f; no reference implementation: an independent recomputation, reductions and
  numerical derivatives; DESIGN §47.8).
- [x] `screen_common_items(loss=)`: the common items screened from a robust link (V98g; DESIGN
  §47.8).
- [x] `link_multiple(method="joint_haebara")`: simultaneous Haebara linking with free common item
  parameters and the robust losses (V107, sirt's `linking.haebara`; DESIGN §47.10).
- [x] Common-item weights, `item_weights=` in `link(method="haebara")` and
  `link_multiple(method="joint_haebara")` (V98h, V107; DESIGN §47.10).
- [x] Warnings about common items whose calibration has diverged (#397, #403; DESIGN §47 item 26):
  `link()` and `link_multiple()` name the items with an unusable covariance matrix or a slope that is a
  step, without changing constants or standard errors, and `screen_common_items()` gives each warning
  once (`tests/test_link_unusable_items.py`, `validation/simulation/link_diverged_slopes.py`; no
  reference implementation).
- [x] Consensus calibration, stage 2 (experimental, `flexpyirt.experimental.consensus_calibration`;
  DESIGN §47.11–§47.19): each period's 2PL posterior draws linked draw by draw onto a reference
  period with the robust Haebara link (anchors screened by R-hat and mean–sigma purification),
  summarised as Gaussians in $(a, d)$ and combined with each period's prior counted once
  (Jewsbury et al., 2026). V102a–b (the combination against NumPy and a conjugate Gaussian model,
  the per-draw links against `link()` on fixed fits), V102d (recovery under anchor drift; slow) and
  V102c (agreement with a pooled multiple-group Gibbs fit; a study, not in CI: means agree, the
  anchors' SDs are 15–25% too small without the error of the links' target, DESIGN §47.20).
- [x] The error of the links' target in `consensus_calibration` (`target_uncertainty=True`; DESIGN §47.21): SDs of the
  anchors and unique items against a joint posterior with free links (V102 e), and the pooled fit of V102c (a study:
  median SD ratios 1.00–1.02).
- [x] Consensus calibration of multiple-group periods (experimental; DESIGN §47.22). V102f:
  two two-group periods against one pooled four-group Gibbs fit (slow).
- [x] Consensus calibration of graded periods (experimental; DESIGN §47.23): V102g, against a joint posterior with
  free links and against one pooled Gibbs fit (slow).
- [x] Consensus calibration of Rasch periods with shift-only links (experimental; DESIGN §47.24): V102h, against the
  exact joint posterior with free shifts and one pooled Gibbs fit (slow).
- [x] Consensus calibration with links through an intermediate period (`link_through=`; experimental; DESIGN §47.25):
  V102i, against the exact joint posterior of a tree of periods and one pooled Gibbs fit of a chain (slow).
- [ ] Open (DESIGN §47.18, §47.22): for consensus calibration 3PL periods.

## Gibbs sampling (experimental; DESIGN §43)
In `flexpyirt.experimental` until item 9 of §43 and V95 pass in CI.
- [x] Stage A: probit 2PL Gibbs sampler (Albert, 1992) with group moves along the location/scale
  ridge (Liu & Sabatti, 2000) and a partially collapsed item step (van Dyk & Park, 2008),
  split-$\hat R$ and bulk/tail ESS, joint-distribution test (Geweke, 2004) for the plain sweep and
  each move. V95a against `MCMCpack::MCMCirt1d`, V95b diagnostics against R `posterior` (both pass in the nightly CI).
- [x] Mixing: interweaving (ASIS) for the item block (`item_step="asis"`, implemented; helps for small
  $N$ only, DESIGN §43.5); HMC for the item block as a comparison (`item_step="hmc"`, implemented;
  with the moves the same ESS per draw as `"collapsed"`, faster per second for the probit only,
  DESIGN §43.5); `studies/gibbs_mixing.py`
  (ESS per second with and without each move).
- [x] Stage B: logistic 2PL / Rasch by Pólya–Gamma augmentation. The 2PL is implemented
  (`gibbs_logistic_2pl`, DESIGN §43.10; PG draws checked against BayesLogit in V95d, joint-distribution
  test, recovery and V95i against NUTS in NumPyro pass in the nightly CI), and so is Rasch (`gibbs_logistic_rasch`, DESIGN §43.11: the
  non-centered common-slope form on the same sweep; joint-distribution test for each move, recovery,
  agreement with the 2PL and V95g against NUTS in NumPyro pass in the nightly CI).
- [x] Stage C: several factors, several groups, 3PL, graded model, in the order several groups →
  graded model → 3PL → several factors (DESIGN §43.12).
  - [x] Several groups (`group=` / `reference_group=` on the 2PL samplers, DESIGN §43.13): the
    population step and the location / scale moves that carry the focal groups' means and SDs;
    joint-distribution test for each move with two broken moves detected, recovery with both
    links, and V95h against NUTS in NumPyro pass in the nightly CI.
  - [x] Several groups for Rasch (`group=` / `reference_group=` on `gibbs_logistic_rasch`, DESIGN
    §43.21: the reference group's SD $\tau$ free as in `fit()`, the groups' means and SDs on the
    $z$ scale with their priors there, reported on the $\theta$ scale): joint-distribution test for
    each move with two broken moves detected, recovery with both item steps, and V95p against NUTS
    in NumPyro pass in the nightly CI.
  - [x] Graded model (`gibbs_probit_graded`, DESIGN §43.14; probit, Albert & Chib, 1993; the
    thresholds jointly with the slope by the collapsed step, Cowles, 1996; mixed binary and
    graded items): joint-distribution test for each move with two broken steps detected,
    recovery, agreement with the 2PL sampler on binary items, and V95j against NUTS in NumPyro
    pass in the nightly CI.
  - [x] 3PL (`gibbs_probit_3pl`, `gibbs_logistic_3pl`, DESIGN §43.15; latent guessing
    indicators, Béguin & Glas, 2001; Sahu, 2002; Beta prior on $g_j$ and a joint step on
    $(a_j, d_j, \mathrm{logit}\,g_j)$): joint-distribution test for each move with two broken
    steps detected, recovery with both links, agreement with the 2PL when $g_j$ is held near 0,
    and V95k against NUTS in NumPyro pass in the nightly CI.
    The one-factor 3PL also draws each $\theta_i$ once more per sweep with the guessing indicators
    integrated out (a marginal person step, DESIGN §43.22, #263; `Moves(marginal_theta=True)`):
    minimum bulk ESS 28 → 165 on the design of #263; the joint-distribution test with the step
    detects a step without its proposal density, and a slow ESS test passes in the nightly CI.
  - [x] Several factors (`factors=` / `correlated=` on the 2PL and graded samplers, DESIGN §43.16:
    confirmatory pattern, LKJ prior on the correlation matrix drawn by an independence Metropolis
    step in partial correlations, one scale move per factor with the correlation held fixed;
    groups with orthogonal factors): joint-distribution test for each move with two broken steps
    detected, recovery, one factor equal to the one-factor sampler draw for draw, and V95l against
    NUTS in NumPyro pass in the nightly CI. Exploratory models
    (next item), factors with guessing and correlated factors with groups are added below.
  - [x] Exploratory models (`factors=K` with `rotation=` / `rotation_options=` on the 2PL and graded
    samplers, DESIGN §43.17: unconstrained slopes with a rotation-invariant prior, each draw rotated
    by `flexpyirt.rotate()` after a Procrustes turn to the principal axes and aligned by column order
    and sign): joint-distribution test on rotation-invariant statistics with a broken step detected,
    alignment of known rotations, sign flips and permutations, recovery up to rotation, agreement
    with BA-EM's `loadings()`, and V95m against NUTS in NumPyro pass in the nightly CI.
    Groups, guessing, the Rasch form and ASIS are not offered.
  - [x] Several factors with guessing (`factors=` / `correlated=` on the 3PL samplers, DESIGN
    §43.18: the indicators $W$ from every factor, the several-factor sweep on $W$, and the joint
    step on $(\mathbf a_j, d_j, \mathrm{logit}\,g_j)$ with masked slopes; at least three items
    per factor): joint-distribution test for each move, both links, correlated and orthogonal
    factors and groups, with two broken steps detected, recovery, one factor equal to the 3PL
    sampler draw for draw, and V95n against NUTS in NumPyro pass in the nightly CI.
    Exploratory factors with guessing are not offered yet.
  - [x] Correlated factors with several groups (`factors=` with `group=`, DESIGN §43.19: each focal
    group with its own factor means, SDs and LKJ correlation matrix, the reference group with means
    0, SDs 1 and its own correlation matrix, as BA-EM; defensive mixture proposals for the focal SD
    and correlation steps): joint-distribution test for each move with two broken steps detected,
    recovery, one group equal to the correlated sampler draw for draw, and V95o against NUTS in
    NumPyro pass in the nightly CI. Guessing with correlated factors
    and groups together is refused for now.
  - [x] Joint person–item HMC for the 3PL (`guessing_step="hmc"`, DESIGN §43.23: one static HMC
    transition on $(\boldsymbol\theta, \log\mathbf a, \mathbf d, \mathrm{logit}\,\mathbf g)$ with the
    guessing indicators integrated out, random trajectory length, then the group moves; one group,
    one factor; opt-in): joint-distribution test for both links with and without the moves, with
    two broken Jacobians detected, recovery with both links, and V95k items and persons against
    NUTS in NumPyro pass in the nightly CI. Against the default
    `"joint"` step with the marginal person step of §43.22, on the 3PL design of §43.20: 2.5–5
    times the ESS per draw; per second 1.7–2.6 times for the probit and 4–7 times for the logit.
  - [x] Defensive proposal for the collapsed binary item steps (2PL with one or several factors,
    Rasch) and the collapsed probit graded steps (one or several factors; DESIGN §43.24): an item started in the tail of its conditional (either link) rejected every
    Laplace-normal proposal and stayed frozen (the pooled fit of the consensus study, PR #321:
    largest R-hat 1.55, 1.009 with the mixture); unit tests of the three steps and a slow
    end-to-end test pass in the nightly CI, and the graded steps, which froze one run of nine from the usual
    starts, have a unit test too. The 3PL joint item
    step and the marginal person step do not freeze (another step moves them every sweep).
- [x] Large-$N$ agreement with BA-EM `fit()` (DESIGN §43.20; Bernstein–von Mises): posterior means
  within 0.2 SE (plus 4 MCSE) of the estimates and posterior SDs within 10% (plus 4 MCSE) of the SEs
  for the logistic 2PL, Rasch, 3PL (MAP with the sampler's priors) and, against a test-only
  normal-ogive item model, the probit 2PL with several groups, correlated factors and the probit
  graded model, $N$ = 5,000–10,000 (`slow`; pass in the nightly CI).
  Findings for the 3PL: its item block mixes slowly at large $N$ (ESS 3–15% of the draws; 3–12% before the marginal person step of §43.22) and its
  posterior means sit up to 0.25 SE from the MAP (skewness), so its check is the weakest.
- [x] ArviZ: `GibbsResult.to_inference_data()` with the optional extra `flexpyirt[arviz]`
  (DESIGN §43.7; `az.InferenceData` under ArviZ 0.x, `xarray.DataTree` under 1.x) for every
  variant above; round trip and agreement of `az.summary` / `az.rhat` / `az.ess` with the
  diagnostics of DESIGN §43.8 pass in the nightly CI (ArviZ 1.x's tail ESS needs `stats.ci_prob` 0.95).

## Hierarchical item priors and consensus (experimental; DESIGN §49)

- [x] Hierarchical item prior $(\log a_j,b_j)\sim N(\mathbf B^\top\mathbf x_j,\boldsymbol\Sigma)$ with item
  covariates in `gibbs_probit_2pl` / `gibbs_logistic_2pl(..., item_covariates=)` (one group, one factor, collapsed item
  step): joint-distribution test, recovery and NUTS comparison (V101 a–c; `slow`, pass in the nightly CI).
- [x] Link, log-Cholesky mean and Gaussian combination of item populations in
  `flexpyirt.experimental.population` (V101 d–f; pass in the nightly CI).
- [x] `consensus_population`: three periods with anchors against one pooled fit; each item once in the population
  (`population="items"`) matches it, the paper's combination is overconfident (V101 g; `slow`, passes in the nightly CI).
- [x] Per-draw links of stage 2 in `consensus_population(..., links=link_periods(...))`, with the uncertainty of the links
  (DESIGN §49.14): against a joint posterior with free links (V101 h).

## Priors on a group's latent distribution (DESIGN §53)

- [x] Stage 1: `Model.latent_prior(mean=, covariance=)` and `InverseWishartPrior`: the mean and variance in one dimension,
  and the means of models with two or more factors (V106).
- [ ] Stage 2: the covariance matrix of models with two or more factors (`CovariancePriorBlock`).

## Model evaluation criteria (DESIGN §54, #400)

- [x] Stage 1 (marginal maximum likelihood): `FitResult.person_loglik()` (log marginal likelihood of each person,
  multiple groups, empirical histogram, latent regression) and `FitResult.sabic` / `hq` next to `aic` / `bic`, from one
  definition of the criteria: the vector against an independent NumPy quadrature, convergence in the number of
  quadrature points, and the criteria of single fits against mirt `anova()` (V109; the comparison with mirt passes in
  the nightly CI).
- [x] Stage 2 (Gibbs, experimental): `GibbsResult.person_loglik()` (the draws-by-persons log marginal likelihood:
  `pattern_loglik` mapped over the draws in batches, for every sampler and option, up to 3 factors), `waic()` and
  `psis_loo()` (NumPy), and the `log_likelihood` group of `GibbsResult.to_inference_data(data)`. The matrix against an
  independent NumPy quadrature, `waic()` against its formulas, `psis_loo()` against ArviZ, and the rough check against
  the MML fit (V110; the slow tier passes in the nightly CI). Not implemented: the issue's optional adaptive grid,
  centered and scaled per person, and its "later" list (Bayes factors by bridge sampling, grids for more than 3 factors,
  mixture IRT).
- [ ] Further criteria (DESIGN §54.9). Stage 3a is approved and implemented; stages 3b and 3c are proposals,
  not decided and not implemented. All of them use the marginal likelihood with the person as the unit.
  - [ ] Stage 3a, from the draws-by-persons matrix (DESIGN §54.9.10). Implemented, awaiting the nightly CI:
    the marginal DIC with both penalties (`dic()`: $p_V$ from the draws, $p_D$ and both DIC,
    $D(\bar{\boldsymbol\eta})+2p$, with the plug-in point of `GibbsResult.person_loglik_at_mean()`; `dic_v`
    follows Gelman et al., 2014, and bleval since 2026-12-31), differences of elpd between models with their standard errors and
    stacking and pseudo-BMA+ weights (`compare_elpd()`, `stacking_weights()`, `pseudo_bma_plus_weights()`), and
    the threshold of the Pareto $\hat k$ that depends on the number of draws (`pareto_k_threshold()`,
    `PsisLooResult.pareto_k_threshold`). The differences, the weights and the threshold against ArviZ; DIC
    against the formulas computed directly and against the number of parameters and the AIC of a regular 2PL
    (V111), and against the R package bleval on the same draws (logistic 2PL and Rasch; V111 (g)).
  - [ ] Stage 3b: the log prior of a draw as a function, and the log marginal likelihood (Bayes factors) by bridge
    sampling of the structural parameters with the latent variables integrated out.
  - [ ] Stage 3c: WBIC. It needs a sampler of the tempered *marginal* posterior ($\beta=1/\log N$), which the
    Gibbs samplers cannot give; HMC on the quadrature likelihood, with thermodynamic integration as a check.

## Ongoing
- [ ] Validate against the latest R mirt on GitHub, with a scheduled reference check (#74).
  The references are on mirt 1.49.4 (#355). Open until the reworked weekly check has passed on
  GitHub (#307).
- [x] Public extension API for user-defined item models, with docs examples (#86): the
  `ItemModel` / `ItemKernel` contract, `register_item_model` for JSON, and a 2PL worked example
  in the guide (DESIGN §20); custom 2PL / GRM reproduce the built-ins to machine precision.
- [x] CI full tier in 6 shards of about equal duration (`tests/durations.json`), with a job timeout
  (240 min) and a per-test timeout (`pytest-timeout`), nightly on `develop` and on release PRs
  (#272; `.github/workflows/ci.yml`). The boxes above that wait for "the nightly CI" are checked
  when the full tier passes. Last review of the boxes: 2026-12-25, against the nightly run of
  2026-12-24 on `ef3d565` (5,006 passed, 1 skipped: a documentation page that is not on `develop`). The
  two boxes of DESIGN §54 and the box of the figures of the diagnostics (V108) were checked on
  2026-12-28 against the nightly run of 2026-12-27 on `fd7579e`; the other boxes were not reviewed
  again then.
- [x] EM without the expected-count table for item models linear in $\boldsymbol\theta$ (one group,
  no missing responses; #283, DESIGN §4.2, V104).
- [x] Six factors with `Quadrature.qmc()` (at least 16,384 points; #283, DESIGN §31 item 10, V105).
- [ ] Warnings point at the user's call (#412, #414; DESIGN §44 item 7): every module warns through
  `warn_user()`, except `method.py`, which counts frames (`tests/test_warning_locations.py`,
  `tests/test_link_unusable_items.py`). Implemented on 2026-12-28, after the last nightly run; checked
  when the tests, slow ones included, pass the nightly CI.
- [ ] Validated examples of models that are not built in (e.g. GGUM against mirt
  `itemtype = "ggum"`, V44). New item models are added this way rather than as built-ins.
- [x] flexpyctt: classical item analysis (keyed scoring, item statistics, alpha / omega, option
  analysis; #101), validated in V46 against psych, ltm and polycor.
