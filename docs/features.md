# Features

English | [日本語](features.ja.md)

What flexpyirt can do, by topic. "✓" in the last column means the feature is checked numerically
against R `mirt` or another independent R implementation
(see [accuracy and validation](accuracy.md)); "—" marks features with nothing to compare.
The [user guide](guide.md) shows how to use each feature and the
[API reference](reference.md) lists the arguments.

## Models

| Feature | Details | Checked |
|---|---|---|
| Item models | 2PL, Rasch (latent variance estimated), 3PL, 4PL, GRM (graded response model), GPCM, PCM (latent variance estimated), Nominal (nominal response model; checked against mirt for one and two factors) | ✓ |
| Multiple groups | Group-specific item parameters, anchor items equal across groups, focal-group mean and variance estimated; dozens or hundreds of groups (schools, school × grade) declared with one mapping | ✓ |
| Equality across items | Common parameters across items and item models (`Model.equal_across_items()`, e.g. one common slope), combined with across-group equalities | ✓ |
| FIPC | Fix some items at item-bank values; estimate the other items and the latent distribution | ✓ |
| Multidimensional models | Confirmatory MIRT (`Model.with_factors()`, also with multiple groups) with cross-loadings, correlated or orthogonal MVN factors, Oakes/Hessian SEs, and EAP / MAP / ML / WLE scoring: product quadrature grids for 2–3 factors, quasi-Monte Carlo quadrature for 4 to 9 factors (`Quadrature.qmc()` up to 6, `Quadrature.adaptive_qmc()` up to 9); bifactor models with up to 31 specific factors by dimension reduction (`Model.with_bifactor()`, single group, EAP scoring); two-tier models with one or two correlated primary factors (`Model.with_two_tier()`) | ✓ |
| Exploratory factor models | Every item loads on every factor, 2 to 9 factors (`Model.with_exploratory_factors()`; 2PL, 3PL, 4PL, GRM, GPCM and nominal items), identified by mirt's echelon pattern; standardized loadings after an analytic rotation (`FitResult.loadings()`, `FitResult.rotate()`, `rotate()`: varimax, quartimax, oblimin, quartimin, geomin, target, promax) with delta-method standard errors, compared with mirt's exploratory fits and GPArotation | ✓ |
| Latent regression | The latent trait regressed on person covariates (`Model.with_latent_regression()`, `fit(..., covariates=...)`): unidimensional and confirmatory 2–3 factor models, also with multiple groups, every `se`, and the statistics after the fit | ✓ |
| Item designs | Item parameters as linear functions of item features: the linear logistic test model for Rasch items and its 2PL and polytomous forms (`Model.with_item_design()`, `FitResult.item_design`), with multiple groups and sampling weights | ✓ |
| Testlet copulas | Residual dependence between the items of a testlet by a copula given $\theta$ (`Model.with_copula()`; Frank, Cook–Johnson, boundary mixture and Gumbel–Hougaard families of `flexpyirt.copulas`), with the item response functions unchanged: binary and ordered items, every latent distribution, multiple groups, confirmatory, bifactor and two-tier models; dependence parameters with SEs and Kendall's $\tau$ (`FitResult.copulas`); scores, fit statistics, information, equating and simulation take the testlets into account. Estimation is checked against sirt's `rasch.copula2()` for binary items in one group, the other parts against R recomputations or an enumeration of all response patterns | ✓ |
| Factor copulas | Items linked to the latent trait by a bivariate normal, $t$, Frank, Gumbel or survival Gumbel copula (`flexpyirt.factor_copula.FactorCopula`), with one or two factors: estimation, standard errors, EAP scores; checked against the R package FactorCopula | ✓ |
| Projective IRT | A unidimensional model on one factor of a bifactor, two-tier or confirmatory fit (`project()`: marginal maximum likelihood, and the logistic-kernel and normal-ogive approximations of Ip, 2010, and Stucky et al., 2013) | ✓ |
| User-defined item models | Item models that are not built in, written against the `ItemKernel` / `ItemModel` protocols of `flexpyirt.items` and used in a `Model` like the built-in ones (estimation, standard errors, scoring, fit statistics, multiple groups); a user-defined 2PL and GRM reproduce the built-in models | — |
| Identification checks | Unidentified specifications raise `IdentificationError` before fitting | — |

## Estimation

| Feature | Details | Checked |
|---|---|---|
| Priors and MAP | `NormalPrior`, `LogNormalPrior`, `BetaPrior` and `LogitNormalPrior` on item parameters (`Model.prior()`), priors on a group's latent mean and variance (`Model.latent_prior()`), natural scale, `FitResult.log_posterior` | ✓ |
| Missing data | Responses missing at random (MAR) | ✓ |
| Sampling weights | Survey weights `fit(..., weights=...)`: weighted marginal likelihood for every model, multiple groups and FIPC (mirt's `survey.weights`). Oakes / Hessian SEs equal mirt's but are valid for frequency weights only; design-based sandwich SEs (`se="sandwich"`, Binder, 1983) and cluster-robust SEs for clustered samples such as schools (`cluster=`), checked against mirt's weighted information and numerical per-person scores in R; item fit, M2, local dependence and DIF are not available for weighted fits | ✓ |
| Standard errors | Oakes' identity (default) or the Hessian of the marginal log-likelihood / log posterior, plus delta-method SEs for display IRT thresholds (`b_se` / `bk_se`); robust sandwich and cross-product SEs (`se="sandwich"` / `"crossprod"`; not with Davidian curves, normal mixtures, bifactor or two-tier models) | ✓ |
| EM acceleration | SQUAREM (scheme S3) with a monotonicity safeguard, `BAEM(squarem=True)`; agreement with mirt holds with and without it | ✓ |
| MH-RM | Metropolis–Hastings Robbins–Monro estimation (Cai, 2010; `fit(..., method=MHRM(), key=...)`) of exploratory and confirmatory multidimensional models with normal latent distributions and 2PL, GRM or GPCM items, also with multiple groups; Louis standard errors; compared with mirt's `method = "MHRM"` within Monte Carlo error and with mirt's EM | ✓ |
| SOMALA | Stochastic optimisation with Metropolis-adjusted Langevin draws and minibatches of respondents (Oka, Chen & Moustaki, 2025; `fit(..., method=SOMALA(batch_size=...), key=...)`) for the models of MH-RM; Louis standard errors, `bootstrap()` and `profile_ci()`; compared with Bock–Aitkin EM and with the mirt references of MH-RM within Monte Carlo error | ✓ |
| Quadrature | Equally spaced grids, Gauss–Hermite nodes (`Quadrature.gauss_hermite()`), fixed quasi-Monte Carlo nodes (`Quadrature.qmc()`) and adaptive per-pattern quasi-Monte Carlo nodes (`Quadrature.adaptive_qmc()`) for models with many factors | ✓ |
| Bootstrap, Wald tests, profile likelihood, score tests | Parametric and nonparametric bootstrap with percentile intervals and bootstrap p-values (`FitResult.bootstrap()`), Wald tests of linear and nonlinear hypotheses (`FitResult.wald()`), profile-likelihood confidence intervals (`FitResult.profile_ci()`) and Lagrange multiplier tests for releasing constraints (`FitResult.lagrange()`); the nonparametric bootstrap, the profile intervals and the score tests also work with sampling weights and clusters | ✓ |
| ParameterTable | A table like mirt's `pars = "values"` for editing fixed values, equality constraints, priors and starting values (`Model.parameter_table()`, `fit(..., table=...)`) | ✓ |
| Fitting conveniences | Several starting values estimated together (`fit(..., n_starts=...)`), progress output (`progress=True`), reports of the estimator's internal state through `logging` (`verbose=1` or `2`), the free parameters of every iteration (`track="params"`, `FitResult.trace`), a persistent compilation cache for repeated runs (`enable_compilation_cache()`) | — |
| Saving results | `FitResult.to_json()` / `FitResult.from_json()` (strict schema, no pickle) | — |

## Latent distributions

| Feature | Details | Checked |
|---|---|---|
| Empirical histogram | `EmpiricalHistogram()` latent distributions (Woods, 2007) for skewed or multimodal traits; reference group standardized to mean 0 / variance 1 by an exact constrained M-step, free under FIPC; weights reported with moments up to the 4th | ✓ |
| Davidian curves | `DavidianCurve(degree)` seminonparametric latent distributions (Zhang & Davidian, 2001; Woods & Lin, 2009) for unidimensional models, one per group in multiple-group models (anchored or FIPC); analytically standardized to exact continuous `mean`/`var` (optional `free_mean`/`free_var` for Rasch, PCM, FIPC) with joint Oakes/Hessian SEs and EAP/PV scoring | ✓ |
| Normal mixtures | `NormalMixture(n_components)` latent densities (Mislevy, 1984) with one common set of items for unidimensional models, one per group in multiple-group models; mirt's `dentype = "mixture-k"` class parameterization analytically standardized to exact continuous `mean`/`var`, standardized components (`pi_c`, `mean_c`, `var_c`) with delta-method SEs, joint Oakes/Hessian SEs, EAP/PV scoring, degenerate-solution warnings | ✓ |

## Scoring, information and plots

| Feature | Details | Checked |
|---|---|---|
| Scoring | EAP, MAP, ML and WLE (1–3 factors, with standard errors) and plausible values (`PV`, 1–3 factors, explicit JAX PRNG `key`), using each group's latent distribution as the prior where applicable; plausible values are pooled with Rubin's rules (`pool_plausible_values()`) | ✓ |
| Summed scores | Distribution of the summed score given the item category probabilities (`summed_score_distribution()`): Lord–Wingersky recursion (Poisson-binomial distribution for dichotomous items), also in log space, an FFT method, and normal / refined normal / Poisson approximations; works with `jit`, `vmap` and autodiff | ✓ |
| Information and reliability | Item and test information for every item model by automatic differentiation (`item_information()`, `test_information()` with the conditional standard error), expected scores and the test characteristic curve (`expected_score()`), marginal and empirical reliability (`reliability()`), the summed-score EAP table (`summed_score_table()`) and `score(method="EAPsum")`, for unidimensional models (single and multiple groups); for confirmatory, bifactor and two-tier models the information matrix (`information_matrix()`), directional information (`item_information()` / `test_information()` with `direction=`) and expected scores | ✓ |
| Plots | Item characteristic curves with observed proportions in bins of EAP $\theta$ (also per group, the DIF plot), item / test information with the standard error, the test characteristic curve, Wright maps and joint 1σ / 2σ ellipses of two item parameters from their covariance, and the common items of a linking with the drifted ones marked, the estimated latent density, the DIF effects along $\theta$ and heat maps of local dependence (`flexpyirt.plotting`, matplotlib from `flexpyirt[plot]`); the numbers come from `item_probabilities()`, `empirical_item_curve()`, `wright_map_table()`, `latent_density()` and `expected_score_difference()`, checked against mirt's `itemfit()` tables, `probtrace()` and TAM's `tam.threshold()`; unidimensional models, except the ellipses, the common items and the heat maps of local dependence | ✓ |
| Classification accuracy | Classification accuracy and consistency of cut scores with Cohen's kappa, per-cut false positive / negative rates and per-category indices (`classification_accuracy()`: Lee, 2010, on summed-score cuts and Rudner, 2001, 2005, on $\theta$ cuts; integrated over the fitted latent distribution or averaged over respondents' estimates); unidimensional models, single and multiple groups | ✓ |

## Fit and DIF

| Feature | Details | Checked |
|---|---|---|
| Item fit | Orlando–Thissen S-X2 (`FitResult.item_fit()`, per group for multiple groups; also confirmatory 2–3 factor models, single group) with mirt's cell collapsing, df, RMSEA and p-values; item infit / outfit mean squares with $z$ values (`item_fit(statistics=("infit", "outfit"))`, unidimensional) | ✓ |
| Person fit | $l_z$ and person infit / outfit with $z$ values at the EAP, MAP, ML or WLE estimate (`FitResult.person_fit()`; unidimensional, every item model, missing data, multiple groups) | ✓ |
| Limited-information fit | Maydeu-Olivares & Joe M2 / M2* (`FitResult.m2()`; unidimensional and confirmatory 2–3 factor models, one or more groups, missing responses (MCAR) and MAP fits) with df, p-value, RMSEA + CI, SRMSR and dichotomous TLI / CFI | ✓ |
| Model comparison and simulation | AIC, SABIC, HQ and BIC tables with likelihood-ratio tests between nested fits (`compare_fits()`, as mirt's `anova()`); the same criteria and the log marginal likelihood of each respondent for one fit (`res.sabic`, `res.hq`, `res.person_loglik()`); simulation of responses from a fitted model or from item parameters (`simulate_responses()`) | ✓ |
| DIF | Multiple-group likelihood-ratio and Wald DIF tests (`FitResult.dif()`, mirt's `DIF()` schemes `add` / `drop`, AIC/SABIC/HQ/BIC differences, Holm or BH adjusted p-values); screening of every item with anchor purification (`dif_screen()`, mirt's `drop` / `drop_sequential` / `add_sequential`) and effect sizes (`dif_effect_sizes()`: signed / unsigned differences, ESSD, RMSD, DTF) | ✓ |
| Observed-score DIF | DIF screening without an IRT model, matching on an observed score: Mantel–Haenszel with the ETS classes (`mantel_haenszel()`), Mantel's test for ordered items (`mantel()`), the generalized Mantel–Haenszel test for several focal groups (`generalized_mantel_haenszel()`) and logistic regression (`logistic_dif()`), with purification; checked against difR and R's `mantelhaen.test()`. Provided by flexpyctt | ✓ |

## Linking and equating

| Feature | Details | Checked |
|---|---|---|
| Scale linking | Differentiable characteristic-curve linking (`link()`, `LinkResult`: Haebara and Stocking–Lord, non-symmetric and symmetric, Ogasawara delta-method SEs, transformed items and $\theta$ scores; precision-weighted linking of dichotomous, graded and generalized partial credit common items (van der Linden & Barrett, 2016; polytomous items by generalized least squares within the item), checked against the paper's example and an independent R implementation; checked against independent R implementations for 2PL, 3PL, 4PL, GRM, GPCM, nominal and mixed-format common items, and for confirmatory two- and three-factor models with a diagonal, orthogonal or oblique transformation $\boldsymbol\theta^* = \mathbf A\boldsymbol\theta + \boldsymbol\beta$); chains of links (`link_chain()`), checked against equateIRT; simultaneous linking of several forms (`link_multiple()`: Haebara, Stocking–Lord, mean–mean and mean–geometric-mean multiple equating coefficients for dichotomous common items, and likelihood-based ones that weight the item parameter estimates by their covariance matrices, with SEs), checked against equateMultiple, and with free item parameters and robust losses (`method="joint_haebara"`), checked against sirt; Haebara links with robust losses, which limit the influence of drifting common items (`link(..., loss="power")` or `"pseudo_huber"`), checked for one factor against an R implementation and sirt; Haebara links with common-item weights (`item_weights=`), checked against an R implementation and sirt | ✓ |
| Common-item screening | Screening of the common items of a unidimensional linking for item parameter drift (`screen_common_items()`: robust z, displacement and the RMSD of the expected item scores, relinking without the flagged items; also from a robust link, `loss=`); `stack_screening_tables()` stacks several administrations; checked against a recomputation in R on mirt calibrations | ✓ |
| IRT equating | True-score and observed-score equating of summed scores between forms on one scale (`irt_equate()`, with the Kolen & Brennan rules for scores beyond the test characteristic curve and synthetic populations; observed-score equating also for multidimensional models), model-implied summed-score distributions (`score_distribution()`) and raw-to-scale tables (`scale_table()`: true score or EAPsum, clipped and rounded); checked against equateIRT and SNSequate for dichotomous items and against references built from mirt and the equate package for polytomous and mixed formats | ✓ |

## Dimensionality and classical analysis

| Feature | Details | Checked |
|---|---|---|
| Polychoric correlations | Polychoric / tetrachoric correlation matrices (`polychoric()`: two-step ML, available-case missing data, lavaan's 2 x 2 zero-cell correction, smoothing of non-positive-definite matrices; checked against lavaan's `lavCor`). Provided by the companion package [flexpyctt](https://pypi.org/project/flexpyctt/) (no JAX), which is installed with flexpyirt | ✓ |
| Number of dimensions | Parallel analysis (`parallel_analysis()`: polychoric or Pearson, PCA or SMC eigenvalues, permutation or normal reference data, quantile or mean rule), Velicer's MAP (`velicer_map()`, original and revised), the empirical Kaiser criterion (`empirical_kaiser()`), unrotated ULS / ML factor analysis (`efa()`), the Hull method (`hull()`) and comparison data (`comparison_data()`); checked against EFAtools, psych and EFA.dimensions. Provided by flexpyctt | ✓ |
| Local dependence and unidimensionality | Q3, Q3\* and Chen & Thissen LD $X^2$ / $G^2$ (`FitResult.local_dependence()`, as mirt's `residuals()`), the jackknife slope index (`FitResult.jsi()`, as mirt, with faster approximations), model-based parallel analysis (`model_parallel_analysis()`, as ltm's `unidimTest`), confirmatory and exploratory DETECT (`detect()`, `exploratory_detect()`, as sirt), DIMTEST with bootstrap bias correction (`dimtest()`, checked by simulation), and a `dimensionality()` report that runs several methods with separate consensus lines. DETECT and DIMTEST are provided by flexpyctt | ✓ |
| Classical item analysis | Scoring with an answer key (`score_responses()`), item difficulty and item–total / item–rest correlations (point-biserial or biserial / polyserial; `item_analysis()`), coefficient alpha with Feldt's interval (`coefficient_alpha()`), omega total (`coefficient_omega()`) and option analysis by score group (`distractor_analysis()`); checked against psych, ltm and polycor. Provided by flexpyctt | ✓ |

## Not yet supported

- $M_2$ for bifactor and two-tier models; S-X2 for bifactor, two-tier and multiple-group multidimensional models
- Item fit, $M_2$, local dependence and DIF for weighted fits
- With testlet copulas: latent regression, item designs, exploratory models and priors on the dependence parameters; `project()` and the data-based DIF effect sizes; S-X2, $M_2$ and local dependence for multidimensional models
- The jackknife slope index beyond single-group unidimensional models with a normal latent
  distribution

MH-RM and SOMALA are not available for unidimensional, bifactor or two-tier models, other latent distributions,
priors, sampling weights, item designs, latent regression or testlet copulas; MCEM estimation and cognitive diagnosis models are out
of scope for now. Requests are welcome on
[GitHub Issues](https://github.com/takuizum/flexpyirt/issues).

## Related packages

- [flexpyctt](https://pypi.org/project/flexpyctt/) — analyses that need no fitted model
  (polychoric correlations, number of dimensions, DETECT, DIMTEST, classical item analysis,
  observed-score DIF). It depends on NumPy, SciPy and pandas only and is installed with flexpyirt;
  flexpyirt re-exports its functions.
- [flexpyequate](https://pypi.org/project/flexpyequate/) — equating of score distributions (linear,
  equipercentile and kernel equating). Independent of flexpyirt and not installed with it.
