# For mirt users

English | [日本語](mirt-users.ja.md)

If you know the R package mirt, this page tells you what the same analysis is called in
flexpyirt. It collects the correspondences that the [user guide](guide.md) mentions section by
section. The models and the parameterization are mirt's, so the numbers are the same (see
[accuracy and validation](accuracy.md)); the names are not. flexpyirt follows Python naming
conventions (`min_cell`, not `mincell`) and builds a model from a few method calls instead of
mirt's string syntax and `invariance =` keywords.

## One analysis in both

A two-group 2PL with four anchor items, the focal group's mean and variance estimated, scores and
fit:

```r
library(mirt)
mod <- multipleGroup(
  data, 1, itemtype = "2PL", group = group,
  invariance = c("q01", "q02", "q03", "q04", "free_means", "free_var"),
  SE = TRUE
)
coef(mod, IRTpars = TRUE, simplify = TRUE)
fscores(mod, method = "EAP")
itemfit(mod)
M2(mod)
```

```python
import jax

jax.config.update("jax_enable_x64", True)

from flexpyirt import Model, Normal, TwoPL, fit

spec = (
    Model.uniform(TwoPL(), items=data.columns)
    .with_groups(ref=Normal.standard(), focal=Normal.free())  # first group = reference
    .equal_across_groups(items=["q01", "q02", "q03", "q04"])  # anchors
)
res = fit(spec, data, group=group)  # standard errors by default (Oakes)
res.items  # a, d and b = -d/a, with SEs, per group
res.latent  # the focal group's mean and variance
res.score(data, group=group)  # EAP
res.item_fit(data, group=group)  # S-X2
res.m2(data, group=group)
```

Three things to know before you start:

- **Enable 64-bit floats to match mirt.** `jax.config.update("jax_enable_x64", True)` before the
  first fit. Without it flexpyirt computes in 32-bit floating point, which agrees with mirt only to
  about the convergence tolerance (and warns once).
- **Categories start at 0.** mirt accepts any integer codes; flexpyirt expects `0, 1, ..., K-1`
  (subtract 1 from data coded from 1). Missing responses are `NaN`.
- **Standard errors are on by default.** mirt computes none unless `SE = TRUE`; flexpyirt uses
  Oakes' identity unless you pass `se=None`.

## Specifying and fitting models

| mirt | flexpyirt |
|---|---|
| `mirt(data, 1, itemtype = "2PL")` | `fit(Model.uniform(TwoPL(), items=data.columns), data)` |
| `itemtype = "Rasch"` / `"3PL"` / `"4PL"` | `Rasch()` / `ThreePL()` / `FourPL()` |
| `itemtype = "graded"` / `"gpcm"` / `"nominal"` | `GRM(n_categories=K)` / `GPCM(n_categories=K)` / `Nominal(n_categories=K)` |
| `itemtype = "Rasch"` on polytomous items | `PCM(n_categories=K)` |
| a vector of `itemtype`s | `Model.from_items({"x1": TwoPL(), "s1": GRM(n_categories=4)})` |
| `mirt.model("F1 = 1-6\nF2 = 6-10\nCOV = F1*F2")` | `.with_factors({"F1": [...], "F2": [...]})` (correlated by default; `correlated=False` for orthogonal) |
| `mirt(data, 2)` (exploratory, `D` factors) | `.with_exploratory_factors(2)` (2 to 9 factors) |
| `bfactor(data, specific)` | `.with_bifactor(specific={"s1": [...], ...})` |
| `bfactor(data, specific, model2 = ...)` (two-tier) | `.with_two_tier(primary={...}, specific={...})` |
| `multipleGroup(..., group = g)` | `.with_groups(ref=Normal.standard(), focal=Normal.free())` and `fit(..., group=g)` |
| `invariance = c(<items>, "free_means", "free_var")` | `.equal_across_groups(items=[...])` with `Normal.free()` for the focal groups |
| `invariance = "slopes"` | `.equal_across_groups(items=None, params=["a"])` |
| `CONSTRAIN` (equal parameters across items) | `.equal_across_items(items=[...], params=["a"])` |
| `pars = "values"`, `mod2values()`, editing `est` / `value` | `spec.parameter_table(data)`, edit `free` / `value` / `free_id`, `fit(..., table=table)` |
| fixing bank items through `pars` (FIPC) | `.fix_from(bank).with_latent(Normal.free())` |
| `parprior` / `PRIOR = (...)` | `.prior(param="a", dist=LogNormalPrior(0.2, 0.3))`; also `NormalPrior`, `BetaPrior`, `LogitNormalPrior` |
| `dentype = "EH"` | `.with_latent(EmpiricalHistogram())` |
| `dentype = "Davidian-k"` | `.with_latent(DavidianCurve(k))` |
| `dentype = "mixture-k"` | `.with_latent(NormalMixture(k))` (one common set of items; see below) |
| `survey.weights = w` | `fit(..., weights=w)` (use `se="sandwich"`, optionally with `cluster=`) |
| `covdata = x, formula = ~ ses` (latent regression) | `.with_latent_regression(["ses"])` and `fit(..., covariates=x)` |
| `itemdesign =`, `item.formula =` (LLTM) | `.with_item_design(design)` |

## Estimation settings

| mirt | flexpyirt |
|---|---|
| `TOL = 1e-4` | `method=BAEM(tol=1e-4)` (the same stopping rule; the default) |
| `technical = list(NCYCLES = 2000)` | `BAEM(max_iter=2000)` |
| `accelerate = "squarem"` (mirt's default is `"Ramsay"`) | `BAEM(squarem=True)` or `BAEM(anderson=True)`; plain EM by default (the same maximum, more iterations) |
| `quadpts = 61`, `technical = list(theta_lim = c(-6, 6))` | `quadrature=Quadrature.equispaced(61, bounds=(-6, 6))` (the default) |
| `SE = TRUE, SE.type = "Oakes"` | `se="oakes"` (the default) |
| `SE.type = "sandwich"` / `"crossprod"` | `se="sandwich"` / `se="crossprod"`; also `se="hessian"` |
| `SE = FALSE` (mirt's default) | `se=None` |
| `verbose = TRUE` | `progress=True` (the default) |
| `method = "MHRM"` (`SE.type = "MHRM"`) | `method=MHRM()` with `key=jax.random.key(0)` (`se="louis"`); multidimensional models only; mirt's stopping rule is `MHRM(stopping="absolute")` |
| `method = "QMCEM"` | `quadrature=Quadrature.qmc()` (fixed nodes, so the results agree up to quasi-Monte Carlo error) or `Quadrature.adaptive_qmc()` |

## Results

| mirt | flexpyirt |
|---|---|
| `coef(mod, simplify = TRUE)$items` | `res.items` (columns `a`, `d`, ... and `a_se`, `d_se`, ...) |
| `coef(mod, IRTpars = TRUE)` | the `b` / `b1`, `b2`, ... columns of `res.items`, with delta-method `b_se` |
| `coef(mod)$GroupPars` | `res.latent` (`mean`, `var` or factor `cor_12`, with SEs) |
| `logLik(mod)`, `extract.mirt(mod, "AIC")` | `res.loglik`, `res.aic`, `res.sabic`, `res.hq`, `res.bic`, `res.n_params` |
| `summary(mod)`, printing `mod` | `res.summary()`, `print(res)` |
| `summary(mod, rotate = "oblimin")` | `res.loadings(rotation="oblimin")` |
| `coef(mod, rotate = "oblimin")`, `fscores(mod, rotate = )` | `res.rotate("oblimin")`, then `.score(data)` |
| `vcov(mod)` | `res.vcov` (rows in `free_id` order of `res.parameters`) |
| saving with `saveRDS(mod)` | `res.to_json(path)` / `FitResult.from_json(path)` |

## Scores

| mirt | flexpyirt |
|---|---|
| `fscores(mod)` (EAP) | `res.score(data)` (columns `theta`, `se`) |
| `fscores(mod, method = "MAP" / "ML" / "WLE")` | `res.score(data, method="MAP" / "ML" / "WLE")` |
| `fscores(mod, method = "EAPsum")` | `res.score(data, method="EAPsum")`; the table: `summed_score_table(res)` |
| `fscores(mod, plausible.draws = 5)` | `res.score(data, method="PV", n_draws=5, key=jax.random.key(0))` |
| `fscores(mod, response.pattern = new)` | `res.score(new)` |
| `personfit(mod)` (`Zh`, `infit`, `outfit`) | `res.person_fit(data)` (`lz`, `infit`, `outfit`, ...) |

## Fit, dependence and DIF

| mirt | flexpyirt |
|---|---|
| `itemfit(mod)` (S-X2) | `res.item_fit(data)` |
| `itemfit(mod, fit_stats = c("infit"))` | `res.item_fit(data, statistics=("infit", "outfit"))` |
| `M2(mod)` | `res.m2(data)` |
| `anova(mod1, mod2)` | `compare_fits(res1, res2)` |
| `boot.mirt(mod, R = 500)` | `res.bootstrap(data, n_replicates=500, key=jax.random.key(0), kind="nonparametric")` |
| `wald(mod)` | `res.wald(...)` |
| `PLCI.mirt(mod)` | `res.profile_ci(data)` |
| `lagrange(mod, parnum)` | `res.lagrange(data, free=[...])` |
| `pirt(bfactor_fit)` (projective IRT) | `project(res, data)` |
| `residuals(mod, type = "LD")` / `"Q3"` | `res.local_dependence(data)` (both, in `.pairs`) |
| `residuals(mod, type = "JSI")` | `res.jsi(data)` |
| `DIF(mod, which.par = c("a1", "d"), scheme = "add")` / `"drop"` | `res.dif(data, group=group, items=[...])` / `scheme="drop"` |
| `DIF(..., scheme = "drop" / "drop_sequential" / "add_sequential")` on every item | `dif_screen(spec, data, group=group, strategy="all_others" / "sequential_free" / "sequential_constrain")` |
| `empirical_ES(mod)`, `DRF(mod, DIF = TRUE)` | `dif_effect_sizes(res, data=data, group=group)` |

## Information, curves and plots

| mirt | flexpyirt |
|---|---|
| `probtrace(extract.item(mod, 1), Theta)` | `item_probabilities(res, theta, items="q01")` |
| `iteminfo(extract.item(mod, 1), Theta)` | `item_information(res, theta)` |
| `testinfo(mod, Theta)` | `test_information(res, theta)` (with the conditional SE) |
| `expected.test(mod, Theta)` | `expected_score(res, theta)` |
| `marginal_rxx(mod)`, `empirical_rxx(fscores(mod, full.scores.SE = TRUE))` | `reliability(res)`, `reliability(res, data)` |
| `plot(mod, type = "trace")`, `itemplot(mod, 1)` | `plot_item_curves(res, items, data=data)` (from `flexpyirt.plotting`) |
| `plot(mod, type = "info")` / `"SE"` | `plot_information(res, standard_error=True)` |
| `plot(mod, type = "score")` | `plot_expected_score(res)` |
| `simdata(a, d, N, itemtype = "2PL")` | `simulate_responses(spec, parameters=bank, n_obs=N, key=jax.random.key(0))` |
| `key2binary(data, key)` | `score_responses(data, key=key)` |

## Where the results differ

Most results agree with mirt to about $10^{-8}$. Where they differ, flexpyirt reports exactly the
quantity it maximizes; [accuracy and validation](accuracy.md#known-differences-from-mirt) explains
each case. The ones you are most likely to meet:

- **3PL / 4PL asymptotes** are estimated and reported on their natural scale, with natural-scale
  standard errors; mirt estimates them on the logit scale. The estimates agree after
  transformation.
- **Latent variances on a finite grid**: when a group's variance is large or its mean far from 0,
  the estimates differ slightly until the grid is widened in both programs.
- **`dentype = "mixture-k"`** in mirt is a mixture IRT model with class-specific items by
  default; `NormalMixture` is the model with one set of items.
- **`M2()`** of older versions of mirt (up to 1.48.5) differs with free latent parameters, for multiple
  groups and with missing responses, where flexpyirt uses exact derivatives and weights; mirt 1.49 agrees.
- **Empirical histograms** are standardized in flexpyirt, so the scale is identified without fixed
  items.

## Not available in flexpyirt

MCEM estimation (for QMCEM, the quasi-Monte Carlo quadrature above takes its place), `mixedmirt()` (explanatory IRT with random effects), cognitive
diagnosis models, and item types beyond those listed above (for example 5PL, nested logit,
ideal-point models). Item models of your own can be written in Python
([user guide](guide.md#20-user-defined-item-models)).
