# API reference

English | [日本語](reference.ja.md)

The public API of flexpyirt (everything importable with `from flexpyirt import ...`) and of its
companion package flexpyctt. For the workflow see the [user guide](guide.md); for the formulas and
algorithms see [Theory](theory.md). The docstrings carry the same information plus the formulas
and sources (`help(flexpyirt.fit)` and so on).

**flexpyctt** holds the tools that need no fitted model: [correlations](#correlations), the
model-free part of [number of dimensions](#number-of-dimensions),
[classical item analysis](#classical-item-analysis) and
[observed-score DIF](#differential-item-functioning-observed-scores) (each entry below says which
package it belongs to). It depends on NumPy, SciPy and pandas only, so it can be installed without
JAX (`pip install flexpyctt`) and needs no 64-bit setting; installing flexpyirt installs it too.
Import its functions with `from flexpyctt import ...`. flexpyirt re-exports them under the same
names, except `polychoric`: `flexpyirt.polychoric` is a JAX implementation of the same estimator.
flexpyctt's functions take `rng` (an integer seed or a `numpy.random.Generator`) where they draw
random numbers; flexpyirt's take a JAX PRNG `key`.

Apart from the first one or two, arguments of public functions are keyword-only (after `*`).

Most entries end with an **Example** that runs as written, after the code in
[Data for the examples](#data-for-the-examples).

- Fitting: [`fit`](#fit), [`FitResult`](#fitresult), [`enable_compilation_cache`](#enable_compilation_cache)
- Plausible values: [`pool_plausible_values`](#pool_plausible_values), [`PooledEstimate`](#pooledestimate)
- DIF: [`dif_screen`](#dif_screen), [`DIFScreenResult`](#difscreenresult), [`dif_effect_sizes`](#dif_effect_sizes) (and [`FitResult.dif`](#fitresultdif))
- Scale linking: [`link`](#link), [`LinkResult`](#linkresult), [`link_chain`](#link_chain), [`link_multiple`](#link_multiple), [`MultipleLinkResult`](#multiplelinkresult), [`screen_common_items`](#screen_common_items), [`CommonItemScreeningResult`](#commonitemscreeningresult), [`stack_screening_tables`](#stack_screening_tables)
- Exploratory factor analysis: [`Model.with_exploratory_factors`](#modelwith_exploratory_factors), [`FitResult.loadings`](#fitresultloadings), [`FitResult.rotate`](#fitresultrotate), [`Loadings`](#loadings), [`rotate`](#rotate), [`Rotation`](#rotation)
- Correlations (flexpyctt): [`polychoric`](#polychoric), [`PolychoricResult`](#polychoricresult)
- Number of dimensions (flexpyctt, except `model_parallel_analysis` and `dimensionality`): [`parallel_analysis`](#parallel_analysis), [`velicer_map`](#velicer_map), [`empirical_kaiser`](#empirical_kaiser), [`efa`](#efa), [`hull`](#hull), [`comparison_data`](#comparison_data), [`model_parallel_analysis`](#model_parallel_analysis), [`detect`](#detect), [`exploratory_detect`](#exploratory_detect), [`dimtest`](#dimtest), [`dimensionality`](#dimensionality) and their results
- Classical item analysis (flexpyctt): [`score_responses`](#score_responses), [`item_analysis`](#item_analysis), [`coefficient_alpha`](#coefficient_alpha), [`coefficient_omega`](#coefficient_omega), [`distractor_analysis`](#distractor_analysis) and their results
- Observed-score DIF (flexpyctt): [`mantel_haenszel`](#mantel_haenszel), [`mantel`](#mantel), [`generalized_mantel_haenszel`](#generalized_mantel_haenszel), [`logistic_dif`](#logistic_dif), [`DIFResult`](#difresult)
- Information and reliability: [`item_information`](#item_information), [`test_information`](#test_information), [`information_matrix`](#information_matrix), [`expected_score`](#expected_score), [`reliability`](#reliability)
- Summed scores: [`summed_score_table`](#summed_score_table), [`summed_score_distribution`](#summed_score_distribution)
- Plots: [`item_probabilities`](#item_probabilities), [`empirical_item_curve`](#empirical_item_curve), [`wright_map_table`](#wright_map_table), [`WrightMapTable`](#wrightmaptable), [`item_parameter_covariance`](#item_parameter_covariance), [`latent_density`](#latent_density), [`expected_score_difference`](#expected_score_difference), [`flexpyirt.plotting`](#flexpyirtplotting)
- IRT equating: [`irt_equate`](#irt_equate), [`IRTEquatingResult`](#irtequatingresult), [`score_distribution`](#score_distribution), [`scale_table`](#scale_table)
- Model comparison and simulation: [`compare_fits`](#compare_fits), [`simulate_responses`](#simulate_responses), [`SimulatedData`](#simulateddata)
- Classification: [`classification_accuracy`](#classification_accuracy), [`ClassificationResult`](#classificationresult)
- Model: [`Model`](#model)
- Item models: [`TwoPL`](#twopl), [`Rasch`](#rasch), [`ThreePL`](#threepl), [`FourPL`](#fourpl), [`GRM`](#grm), [`GPCM`](#gpcm), [`PCM`](#pcm), [`Nominal`](#nominal), [`FactorCopula`](#factorcopula), [user-defined item models](#user-defined-item-models)
- Priors: [`NormalPrior`](#normalprior), [`LogNormalPrior`](#lognormalprior), [`BetaPrior`](#betaprior), [`LogitNormalPrior`](#logitnormalprior), [`InverseWishartPrior`](#inversewishartprior)
- Latent distribution: [`Normal`](#normal), [`EmpiricalHistogram`](#empiricalhistogram), [`DavidianCurve`](#davidiancurve), [`NormalMixture`](#normalmixture)
- Testlet copulas (`flexpyirt.copulas`): [`Model.with_copula`](#modelwith_copula), [`Frank`](#frank), [`CookJohnson`](#cookjohnson), [`BoundaryMixture`](#boundarymixture), [`GumbelHougaard`](#gumbelhougaard), [`Copula`](#copula)
- Settings: [`BAEM`](#baem), [`MHRM`](#mhrm), [`SOMALA`](#somala), [`Quadrature`](#quadrature)
- Exceptions and warnings: [`flexpyirt.errors`](#flexpyirterrors)

---

## Data for the examples

The examples on this page use `import flexpyirt as fp` and the data and fits made here. Run this
block first; every example then runs as written. Output is not shown: the examples print what
they compute.

| Name | Contents |
|---|---|
| `data`, `res` | 1000 respondents on 10 dichotomous items (`q1`…`q10`), and their 2PL fit (`spec`); `bank` holds the generating parameters |
| `ratings`, `res_grm` | 1000 respondents on 6 items with 4 categories (`r1`…`r6`), and their graded response fit |
| `data_mg`, `group`, `res_mg` | Two groups of 600 (`"ref"`, `"focal"`) on the 10 items, where `q3` is harder for the focal group, and the fit with every item equal across groups (`mg_spec` is the specification without equalities) |
| `data_2d`, `res_2d` | 1000 respondents on the 10 items with two factors (`q1`…`q5` and `q6`…`q10`), and the confirmatory fit (`two_factor`) |
| `theta` | Seven points from $-3$ to $3$ |

A few examples also use a name made by an earlier example of the same section (for example the
link `linked` in [IRT equating](#irt-equating)).

```python
import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
import pandas as pd

import flexpyirt as fp

items = [f"q{j}" for j in range(1, 11)]
bank = pd.DataFrame(
    {"item": items, "a": np.linspace(0.8, 1.7, 10), "d": np.linspace(-1.5, 1.5, 10)}
)
spec = fp.Model.uniform(fp.TwoPL(), items=items)
data = fp.simulate_responses(spec, parameters=bank, n_obs=1000, key=jax.random.key(0)).responses
res = fp.fit(spec, data)

rating_items = [f"r{j}" for j in range(1, 7)]
rating_bank = pd.DataFrame(
    {
        "item": rating_items,
        "a": np.linspace(1.0, 1.8, 6),
        "d1": np.linspace(1.0, 2.0, 6),
        "d2": np.linspace(-0.5, 0.5, 6),
        "d3": np.linspace(-2.0, -1.0, 6),
    }
)
rating_spec = fp.Model.uniform(fp.GRM(n_categories=4), items=rating_items)
ratings = fp.simulate_responses(
    rating_spec, parameters=rating_bank, n_obs=1000, key=jax.random.key(1)
).responses
res_grm = fp.fit(rating_spec, ratings)

focal_bank = bank.assign(d=bank["d"] - 0.8 * (bank["item"] == "q3"))
focal_spec = spec.with_latent(fp.Normal(mean=-0.4, var=1.2))
data_mg = pd.concat(
    [
        fp.simulate_responses(spec, parameters=bank, n_obs=600, key=jax.random.key(2)).responses,
        fp.simulate_responses(
            focal_spec, parameters=focal_bank, n_obs=600, key=jax.random.key(3)
        ).responses,
    ],
    ignore_index=True,
)
group = np.repeat(["ref", "focal"], 600)
mg_spec = spec.with_groups(ref=fp.Normal.standard(), focal=fp.Normal.free())
res_mg = fp.fit(mg_spec.equal_across_groups(items=None), data_mg, group=group)

two_factor = spec.with_factors({"verbal": items[:5], "math": items[5:]})
two_factor_bank = pd.DataFrame(
    {
        "item": items,
        "a1": [1.2] * 5 + [0.0] * 5,
        "a2": [0.0] * 5 + [1.2] * 5,
        "d": bank["d"],
    }
)
data_2d = fp.simulate_responses(
    two_factor, parameters=two_factor_bank, n_obs=1000, key=jax.random.key(4)
).responses
res_2d = fp.fit(two_factor, data_2d)

theta = np.linspace(-3, 3, 7)
```

---

## Fitting

### `fit`

```text
fit(spec, data, *, group=None, table=None, item_names=None, method=None,
    quadrature=None, se="oakes", weights=None, cluster=None, covariates=None,
    n_starts=1, start_scale=0.5, key=None, progress=True, verbose=False,
    track=None) -> FitResult
```

Marginal maximum likelihood (or Bayes modal / MAP when priors are attached) estimation with the
Bock–Aitkin EM algorithm (Bock & Aitkin, 1981).

| Argument | Type | Description |
|---|---|---|
| `spec` | `Model` | Model specification |
| `data` | DataFrame / polars DataFrame / 2-D array | One row per respondent, one column per item. Values `0..K-1`, missing as NaN, `None` or `pd.NA`; numeric strings are read as numbers, and any other cell raises `SpecificationError`. Columns must be exactly the model's items |
| `group` | array (one label per row), optional | Group labels for a multiple-group model; the group names declared in `Model.with_groups()`. A label is matched as a string, so the integer `1` is the group `"1"`. Different labels with the same string (`1` and `"1"`) and missing labels raise `SpecificationError`, here and in every other function with `group` |
| `table` | DataFrame, optional | An edited `Model.parameter_table()`. Overrides the fixed values, equalities, priors and starting values of `spec` |
| `item_names` | list[str], optional | Column names when `data` is an array |
| `method` | `BAEM` / `MHRM` / `SOMALA`, optional | EM settings (default `BAEM()`), or [`MHRM`](#mhrm) for Metropolis–Hastings Robbins–Monro estimation or [`SOMALA`](#somala) for stochastic optimisation by MALA with minibatches (both need `key`; then `quadrature` is the quadrature of the result, used for its `loglik`, scores and other methods, and `se` is `"louis"` or `None`, the default `"oakes"` being read as `"louis"`) |
| `quadrature` | `Quadrature`, optional | Quadrature grid (default: 61 points on $[-6, 6]$ for 1 factor, 31 per dimension for 2 factors, 15 per dimension for 3 factors) |
| `se` | `"oakes"` / `"hessian"` / `"sandwich"` / `"crossprod"` / `"louis"` / `None` | Standard-error method (`"louis"` only with `method=MHRM()` or `method=SOMALA()`: Louis' identity with Monte Carlo averages from the sampler at the estimate): the inverse observed information (`"oakes"`, `"hessian"`), the inverse cross-product of the per-pattern scores (`"crossprod"`, mirt `SE.type = "crossprod"`) or the robust sandwich covariance (`"sandwich"`, mirt `SE.type = "sandwich"`). All include the prior Hessian under MAP. With `weights`, `"sandwich"` is the design-based covariance $H^{-1}(\sum_i w_i^2 s_i s_i^\top)H^{-1}$ and `"crossprod"` uses $\sum_i w_i s_i s_i^\top$ (as mirt). `"sandwich"` and `"crossprod"` raise `SpecificationError` with `DavidianCurve` or `NormalMixture` and for bifactor and two-tier models. `None` skips it |
| `weights` | array (one number per row), optional | Sampling (survey) weights, finite and non-negative (mirt's `survey.weights`). The estimates maximize $\sum_i w_i\log L_i$. Weights are used as given (not rescaled); rows with weight 0 are ignored; integer weights are the same as repeating rows. `se="oakes"` / `"hessian"` / `"crossprod"` then estimate the inverse weighted information, which is valid for frequency weights only, not for sampling weights (a `FlexpyirtWarning` says so); use `se="sandwich"` |
| `cluster` | array (one label per row), optional | Cluster label of each row (for example the school), any hashable values of one type (`1` mixed with `"1"` or `1.0`, and missing labels, raise `SpecificationError`), for the cluster-robust sandwich (`se="sandwich"` only, else `SpecificationError`). The weighted scores are summed within clusters and the middle matrix is $\frac{G}{G-1}\sum_c u_c u_c^\top$; at least two clusters are required |
| `covariates` | DataFrame / 2-D array, optional | Person covariates of a latent regression declared with [`Model.with_latent_regression`](#modelwith_latent_regression): a DataFrame holding the declared columns, or an `(N, C)` array in their order; numeric and finite. Required for such a model and an error otherwise. Every `se` works, including `"sandwich"` with `weights` and `cluster` |
| `n_starts` | int, default 1 | Number of starting values. Start 1 is the usual one; starts $2..M$ add $N(0, s^2)$ noise to every free parameter on its unconstrained scale (identity if unbounded, $\log$ of the distance to a single bound, $\operatorname{logit}$ between two bounds). All starts are estimated together; the result is the converged start with the highest log posterior (among all starts if none converged; ties within rounding go to the earliest start), and `FitResult.starts` lists them |
| `start_scale` | float, default 0.5 | Standard deviation $s$ of the start perturbations |
| `key` | JAX PRNG key, optional | Key of the start perturbations (e.g. `jax.random.key(0)`); required when `n_starts > 1`, and for the sampler of `method=MHRM()` and `method=SOMALA()` (the fit is deterministic given the key) |
| `progress` | bool, default `True` | Show the EM iteration, log-likelihood and largest parameter change on standard error while fitting (one line rewritten in place), then a summary line and a line while the standard errors are computed (with `n_starts > 1`, one line for all starts). The estimates are unchanged. `FitResult.dif()`, `dif_screen()`, `model_parallel_analysis()` and `dimensionality()` take the same argument and show the refit, round or replication |
| `verbose` | bool or int, default `False` | Report the estimator's internal state through the standard `logging` logger `"flexpyirt"` (see [Verbose output](guide.md#verbose-output)). `1` (or `True`): one line per stage at `INFO` (data and model sizes; each EM run's convergence, iterations, log-likelihood, last change and time; starts, warmup, standard errors; the stages of `MHRM` and `SOMALA`). `2`: also one line per iteration at `DEBUG` (EM iteration with the log-likelihood increase and largest change, MH-RM cycle, SOMALA epoch). Without a configured handler the lines go to standard error. Independent of `progress`; the estimates are unchanged |
| `track` | `"params"` / `None`, default `None` | `"params"` keeps the free parameters after every EM iteration, MH-RM cycle or SOMALA epoch in `FitResult.trace`, to see which parameters are still moving. With `BAEM` it needs memory for `max_iter` rows of the free parameters (`SpecificationError` above 256 MiB) and is not available with `EmpiricalHistogram`, `n_starts > 1`, adaptive QMC or item designs. The estimates are unchanged |

**Returns**: [`FitResult`](#fitresult)

**Raises**: `SpecificationError` (invalid specification or data), `IdentificationError` (not
identified). All are raised before estimation starts.

**Precision**: the fit computes in `float64` when JAX's `jax_enable_x64` is on and in `float32`
otherwise (JAX's default); flexpyirt never changes the setting. The comparisons with R mirt are in
`float64`; a `float32` fit agrees with it to about `tol` on typical models. A
[`PrecisionWarning`](#precisionwarning) is emitted once per process in 32-bit mode, and once for a
`float64` fit on a GPU or TPU. Every other function computes in the same way.

**Warns**: `ConvergenceWarning` (`max_iter` reached, or SQUAREM fell back to plain EM frequently;
with `MHRM` / `SOMALA`, `max_cycles` / `max_epochs` reached),
`HeywoodWarning` (free asymptote within `1e-4` of its bound or free slope $|a| > 20$, or a
degenerate `NormalMixture` component),
[`FixedLatentWarning`](#fixedlatentwarning) (item parameters are fixed while the reference group's
latent mean or variance stays fixed),
`FlexpyirtWarning` (information matrix not positive definite, an anchor that is a single
parameter, a fixed row of `table` that carries the `free_id` of free rows, or `weights` together
with `se="oakes"` / `"hessian"` / `"crossprod"`).

**Example**

```python
res_sandwich = fp.fit(spec, data, method=fp.BAEM(tol=1e-5), se="sandwich")
print(res_sandwich.converged, res_sandwich.n_iter, round(res_sandwich.loglik, 2))
print(res_sandwich.items[["item", "a", "a_se", "d", "d_se", "b"]].round(3))

res_array = fp.fit(spec, data.to_numpy(), item_names=items, se=None)
```

### `FitResult`

Returned by `fit()`. Immutable.

| Attribute | Type | Description |
|---|---|---|
| `items` | DataFrame | One row per item (per group × item, with a `group` column, for multiple groups): `model`, internal parameters (`a` or `a1`…`aD`, `d` / `d1`…, `g`, `u`), `<param>_se`, and for unidimensional models display `b` / `bk` ($-d/a$, GRM $-d_k/a$, GPCM/PCM $-(d_k-d_{k-1})/a$ with $d_0=0$) and delta-method `b_se` / `bk_se` (from `vcov` via JAX autodiff; NaN when `se=None` or all parameters entering a threshold are fixed) |
| `latent` | DataFrame | One row per group: `group`, `mean`, `var`, `mean_se`, `var_se` for 1 factor, or `group`, `mean_1`…`mean_D`, `var_1`…`var_D`, `cor_12`… and their `_se` columns for 2–3 factors (SEs of fixed values are NaN); for `EmpiricalHistogram`, `group`, `mean`, `var`, `sd`, `skewness`, `kurtosis` (excess) of each histogram; for `NormalMixture`, `mean`, `var`, the raw shape `rmean_c`, `rvar_c`, `logit_c` and their SEs, then the standardized components `pi_c`, `mean_c`, `var_c` ($c = 1..k$) with delta-method `_se` columns |
| `latent_weights` | DataFrame / None | `EmpiricalHistogram` only: `group`, `node`, `weight` (one row per group × quadrature node); None for `Normal` |
| `parameters` | DataFrame | The validated ParameterTable plus `estimate` (the estimate, or the fixed value) and `se` |
| `loglik` | float | Marginal log-likelihood at the estimates (likelihood only, excluding priors) |
| `log_posterior` | float | Log posterior ($\ell(\hat\eta) + \log\pi(\hat\eta)$) at the estimates; equals `loglik` without priors |
| `aic`, `bic` | float | $-2\ell + 2k$ and $-2\ell + k\log N$ ($k$ = `n_params`, $N$ = `n_obs`, or the sum of the weights for a fit with `weights`); emits `FlexpyirtWarning` when priors are active |
| `sabic`, `hq` | float | Sample-size adjusted BIC $-2\ell + k\log\{(N+2)/24\}$ and Hannan–Quinn criterion $-2\ell + 2k\log\log N$, with the $k$ and $N$ of `bic` (the columns of [`compare_fits`](#compare_fits)); emit `FlexpyirtWarning` when priors are active |
| `n_params` | int | Number of free parameters (an equality constraint counts once) |
| `n_obs` | int | Number of respondents (rows with a positive weight for a fit with `weights`) |
| `converged` | bool | Whether the convergence criterion was met |
| `n_iter` | int | Number of accepted EM (or SQUAREM / Anderson) iterations |
| `n_em_evaluations` | int | Total number of EM map evaluations (E-step + M-step); equals `n_iter` for plain EM, 2 or 3 per accepted iterate for SQUAREM, and one per iteration for Anderson acceleration |
| `n_safeguards` | int | Number of SQUAREM iterations on which the monotonicity/feasibility safeguard intervened, or of restarts of Anderson acceleration (0 for plain EM) |
| `dtype` | str | Floating-point precision of the fit: `"float64"` (JAX's `jax_enable_x64` on) or `"float32"` |
| `n_warmup_iter` | int | Iterations of the `float32` warmup of `BAEM(warmup_dtype="float32")` (0 without warmup); not counted in `n_iter`, `n_em_evaluations` or `history` |
| `history` | DataFrame | `iter`, `loglik`, `log_posterior` (at the parameters entering the iteration; non-decreasing across iterations), `max_change`, `em_evaluations` (cumulative EM map evaluations), `safeguard` (whether the SQUAREM safeguard fired or Anderson acceleration restarted) |
| `trace` | DataFrame / None | Free parameters per iteration (`fit(track="params")`, otherwise `None`): `iter` and one column per free parameter, named `item:param` (`group:item:param` when that is ambiguous), one row per row of `history`. For SOMALA the rows are the iterates, not the averaged estimate; for an exploratory MH-RM or SOMALA fit they are the values before reflection and rotation. Not saved by `to_json` |
| `starts` | DataFrame / None | Multi-start fits (`fit(n_starts > 1)`): `start`, `loglik`, `log_posterior`, `converged`, `n_iter`, `best` (the start reported); `None` for one start. Not saved by `to_json` |
| `vcov` | ndarray / None | Covariance matrix of the free parameters (in `free_id` order); None if `se=None` |
| `se_method` | str / None | `"oakes"` / `"hessian"` / `"sandwich"` / `"crossprod"` / `"louis"` / None |
| `copulas` | DataFrame / None | Models with testlet copulas (`Model.with_copula`): one row per testlet (and group, with a `group` column, in a multiple-group model): `testlet`, `copula`, `items`, the dependence parameter `delta` with `delta_se`, and `kendall_tau` with `kendall_tau_se` (delta method; Kendall's $\tau$ of the bivariate copula with continuous margins, not of the discrete responses); `None` otherwise |

A result fitted with `weights` shows the sum of the weights in `summary()`. Its `item_fit()`,
`m2()`, `local_dependence()`, `jsi()` and `dif()` raise `SpecificationError` (these statistics are
defined for unweighted data), as does `model_parallel_analysis()`; `score()` works as usual.
`reliability(res, data)`, `classification_accuracy(res, data=...)`, `empirical_item_curve()` and
`wright_map_table()` summarise the rows of `data` as they are, one respondent each: the sampling
weights of the fit are not applied to them.

**Example**

```python
print(res)
print(res.items.round(3).head())
print(res.latent)
print(res.parameters.head())
print(res.loglik, res.aic, res.bic, res.n_params, res.n_obs)
print(res.history.tail(3))
print(res.vcov.shape, res.se_method)
```

#### `FitResult.log_posterior`

```text
res.log_posterior -> float
```

The log posterior $\ell(\hat\eta) + \sum_i \log\pi_i(\hat\eta_i)$ evaluated on the natural scale
over all free parameters (counted once per `free_id`; fixed parameters ignore their prior). Equal
to `res.loglik` when no priors are active.

**Example**

```python
res_map = fp.fit(spec.prior(param="a", dist=fp.LogNormalPrior(0.0, 0.5)), data, se=None)
print(res_map.loglik, res_map.log_posterior)
print(res.loglik == res.log_posterior)
```

#### `FitResult.person_loglik`

```text
person_loglik(data, *, group=None, covariates=None, item_names=None) -> ndarray
```

The log marginal likelihood of each respondent at the estimates,

$$
\ell_i=\log\sum_q w_{g(i)q}\prod_j P_j(y_{ij}\mid\theta_q),
$$

on the quadrature of the fit. The latent trait is integrated out over the latent distribution of
the respondent's own group: the estimated weights for an `EmpiricalHistogram`, and the
respondent's own normal prior (mean $\mu_g+\mathbf x_i^\top\boldsymbol\beta$) for a latent
regression. Missing responses are left out of the product.

| Argument | Type | Description |
|---|---|---|
| `data` | DataFrame / array | Responses, laid out as for `fit()`. A result does not keep the data it was fitted to, so pass them again; other respondents are allowed |
| `group` | array-like | Group of each row; required for a multiple-group model |
| `covariates` | DataFrame / array | Covariates of each row; required for a latent-regression model |
| `item_names` | list of str | Column names when `data` has none |

**Returns**: `ndarray` of length `n_rows`, in the order of the rows of `data`.

- With the data of the fit, the values add up to `loglik`. For a fit with `weights`, the vector is
  not weighted and `loglik` is $\sum_i w_i\ell_i$.
- A row that is all missing gives 0.
- With other respondents, the values are their log predictive densities under the fitted model.
- Under MAP the values are the likelihood at the MAP estimate, without the prior.
- For an `MHRM` or `SOMALA` fit the values are computed on the quadrature the result carries; they
  add up to `loglik` when the fit used `loglik="quadrature"`.
- **Raises** `SpecificationError` for a fit with `Quadrature.adaptive_qmc()` (not supported yet).

Use these values, not the likelihood given each respondent's $\theta_i$, when a criterion is
meant to assess how well a model predicts new respondents. The likelihood conditional on
$\theta_i$ assesses new responses of the same respondents, and its effective number of
parameters grows with the number of respondents (Merkle, Furr & Rabe-Hesketh, 2019; Luo et al.,
2026). `aic`, `bic`, `sabic`, `hq` and `compare_fits()` are all based on the marginal likelihood.

**Example**

```python
person = res.person_loglik(data)
print(person.shape, np.isclose(person.sum(), res.loglik))
print(res.sabic, res.hq)
```

#### `FitResult.item_design`

Coefficients of an item design (`Model.with_item_design`): a DataFrame `feature`, `estimate`,
`se`; `None` for other models.

#### `FitResult.summary`

```text
summary(*, digits=4, rotation=None) -> str
```

Return a readable plain-text summary containing the item model(s) and estimation mode (`MMLE` or
`MAP`), sample/item/free-parameter counts, group summary, convergence status with iteration and
EM-evaluation counts (plus SQUAREM safeguards or Anderson restarts when nonzero), SE method, quadrature grid,
log-likelihood, log-posterior, AIC and BIC (with an inline note when priors are active, without
emitting runtime warnings), the latent distribution table, and the item parameter table with
standard errors (including delta-method `b_se` / `bk_se`). For an exploratory fit it ends with the
rotated standardized loadings, communalities and factor correlations; `rotation` (default
`"oblimin"`, as mirt's `summary()`; `"none"` for the unrotated loadings) chooses the rotation and
is only for unrotated exploratory fits. Raises `SpecificationError` if `digits` is not a
non-negative integer, or if `rotation` is given for another fit.

In Jupyter notebooks, `FitResult._repr_html_()` renders the same information in plain,
self-contained HTML/CSS (no external assets, HTML-escaped names), while `repr(res)` remains a
concise one-line summary.

**Example**

```python
print(res.summary(digits=3))
```

#### `FitResult.score`

```text
score(data, *, method="EAP", group=None, item_names=None, key=None, n_draws=5,
      covariates=None, multimodal=False,
      progress=True) -> DataFrame
```

Score respondents on the fitted model ([guide section 7](guide.md#7-scoring)). Missing responses
are dropped from the likelihood (and from $I(\theta)$ in WLE) for every method except `"EAPsum"`.

| Argument | Type | Description |
|---|---|---|
| `data` | DataFrame / polars DataFrame / 2-D array | Responses on the fitted items (need not be the fitting data) |
| `method` | `"EAP"` / `"MAP"` / `"ML"` / `"WLE"` / `"PV"` / `"EAPsum"` | Scoring method (default `"EAP"`): EAP (posterior mean & SD on the fitted quadrature grid; Bock & Mislevy, 1982), MAP (posterior mode with continuous normal prior $N(\mu_g,\sigma_g^2)$ & observed curvature SE), ML (maximum likelihood & observed-information SE; $-\infty$/$+\infty$ with SE NaN for patterns with no finite maximum, NaN for all-missing), WLE (Warm, 1989; Firth, 1993: solves $\partial\log L/\partial\theta + I'(\theta)/(2I(\theta))=0$, finite on extreme patterns, NaN for all-missing, SE from observed WLE curvature), or PV (`n_draws` independent posterior draws via piecewise-linear inverse-CDF interpolation on a 501-node grid; Mislevy, 1991), or EAPsum (posterior mean & SD given the summed score, looked up in [`summed_score_table`](#summed_score_table) of the respondent's group; NaN for a row with any missing response; unidimensional models with `Normal` latent distributions only) |
| `group` | array, optional | Required for a multiple-group model: each row's group label |
| `item_names` | list[str], optional | Column names when `data` is an array |
| `key` | `jax.Array`, optional | Explicit JAX PRNG key (from `jax.random.key()` or `jax.random.PRNGKey()`). Required for `method="PV"`; must be `None` for other methods |
| `n_draws` | int | Number of plausible values per respondent when `method="PV"` (default `5`, must be `>= 1`) |
| `covariates` | DataFrame / 2-D array, optional | Covariates of each respondent for a latent-regression model (required then): `"EAP"`, `"MAP"` and `"PV"` use each respondent's prior $N(\mu+\mathbf x_i^\top\boldsymbol\beta,\sigma^2)$, so the plausible values are conditioned on the covariates. `"EAPsum"` is not available |
| `multimodal` | bool | `"MAP"`, `"ML"` and `"WLE"` only (default `False`). By default each respondent's objective is maximized by safeguarded Newton from their EAP estimate, as mirt's `fscores()` does. With 3PL / 4PL items, testlets or custom items (and for `"WLE"` with any items) the objective can have several local maxima, and that search returns the one EAP leads to. `True` also searches from the highest point of a grid on $[-20,20]$ (unidimensional) or from the best quadrature node (multidimensional) and returns the higher maximum; slower. 2PL, graded, partial credit and nominal models give the same `"MAP"` and `"ML"` scores either way |
| `progress` | bool | Show the stage (coding the responses, then the method on the distinct response patterns) on standard error, then a summary line (default `True`); the scores are unchanged |

**Returns**: `DataFrame` with one row per respondent (index follows `data` when it is a
DataFrame): for unidimensional models, columns `theta`, `se` for `"EAP"`, `"MAP"`, `"ML"`, `"WLE"`, `"EAPsum"`
and `pv1`…`pv{n_draws}` for `"PV"`; for multidimensional models, columns `theta_<factor>` and `se_<factor>` in declared factor
order (`"PV"`: `pv<m>_<factor>`).

**Raises**: `SpecificationError` if `method` is unknown, `method="MAP"` with an `EmpiricalHistogram`,
`DavidianCurve` or `NormalMixture` latent distribution, `key` is missing or invalid for `"PV"`, `key` is supplied for
a deterministic method, `multimodal=True` with a method other than `"MAP"`, `"ML"` and `"WLE"`, `n_draws` is not a positive integer, or `method="EAPsum"` with a
multidimensional model or a latent distribution other than `Normal`.

**Example**

```python
print(res.score(data).head())
print(res.score(data, method="WLE").head())
print(res.score(data, method="PV", key=jax.random.key(3), n_draws=3).head())

new_respondents = pd.DataFrame([[1, 1, 1, 0, 1, 0, 0, np.nan, 0, 0]], columns=items)
print(res.score(new_respondents, method="MAP"))
```

#### `FitResult.item_fit`

```text
item_fit(data, *, statistics=("s_x2",), method="EAP", min_cell=1.0, group=None,
         item_names=None, covariates=None, progress=True) -> DataFrame
```

Item fit: Orlando–Thissen S-X2 (the default) and infit / outfit
([guide section 5](guide.md#item-fit-s-x2)).

**S-X2** (`"s_x2"`). For each item,
observed and model-implied counts of each category at summed scores $1,\dots,S-1$ are compared;
the expected counts use the Lord–Wingersky recursion with the item left out and the fitted latent
weights on the fitted quadrature grid. Sparse cells are collapsed exactly as mirt's `itemfit()`
(`min_cell` is mirt's `mincell`), and $df_j$ = kept cells − rows − free parameters of the item −
free latent parameters (mirt's convention). For a confirmatory multidimensional model
(`with_factors()`, single group) the recursion runs at every node of the fitted product grid with
the multivariate-normal weights, and the free factor correlations count as latent parameters.
With `DavidianCurve` and `NormalMixture` latent distributions the weights are each group's fitted
density and its free shape parameters count as latent parameters;
`EmpiricalHistogram` raises `SpecificationError`.

**Infit / outfit** (`"infit"`, `"outfit"`): each respondent is scored by `method`, and over the
$N_j$ respondents who answered item $j$, $\mathrm{outfit}_j=\frac1{N_j}\sum_i r_{ij}^2/W_{ij}$ and
$\mathrm{infit}_j=\sum_i r_{ij}^2/\sum_i W_{ij}$, with $r_{ij}$ the residual of the item score
$0,\dots,K_j-1$ at $\hat\theta_i$ and $W_{ij}$ its conditional variance, plus the Wilson–Hilferty
$z$ values of Wright & Masters (1982) (see [`FitResult.person_fit`](#fitresultperson_fit)).
Unidimensional models; missing responses are skipped; computed for every item model
as in mirt (descriptive outside the Rasch family).

| Argument | Description |
|---|---|
| `data` | Responses on the fitted items (typically the fitting data); S-X2 needs complete data |
| `statistics` | Any of `"s_x2"`, `"infit"`, `"outfit"` (default `("s_x2",)`) |
| `method` | Ability estimator for infit / outfit: `"EAP"` (default), `"MAP"`, `"ML"` or `"WLE"`; respondents with an infinite estimate are left out |
| `min_cell` | Minimum expected count per S-X2 cell before collapsing (default `1.0`) |
| `group` | Group labels (required for a multiple-group model; statistics are computed within each group) |
| `item_names` | Column names when `data` is an array |
| `covariates` | For a latent-regression fit (required then): the covariates of the rows of `data`, as in `fit()`. The model-implied tables are sums over these persons' priors |
| `progress` | Show the statistic and item being computed on standard error, then a summary line (default `True`); the table is unchanged |

**Returns**: `DataFrame` with column `item`, then `s_x2`, `df`, `rmsea`
($\sqrt{\max(0, X^2/df-1)/(N-1)}$) and `p` for S-X2, `infit`, `z_infit` for infit and `outfit`,
`z_outfit` for outfit; items whose collapsed S-X2 table leaves `df <= 0` get `df = 0` and NaN
statistics. A multiple-group model adds a leading `group` column (one row per group and item).

**Raises**: `SpecificationError` for unknown or empty `statistics`; for S-X2: bifactor, two-tier,
multiple-group multidimensional or `EmpiricalHistogram` models, missing responses, an item with an unobserved category (within a group), or a
non-positive `min_cell`; for infit / outfit: multidimensional models or another `method`.

**Example**

```python
print(res.item_fit(data).round(3))
print(res.item_fit(data, statistics=("infit", "outfit"), method="WLE").round(3))
```

#### `FitResult.person_fit`

```text
person_fit(data, *, method="EAP", group=None, item_names=None,
           statistics=("lz", "infit", "outfit"), covariates=None, progress=True) -> DataFrame
```

Person fit at each respondent's ability estimate ([guide section 5](guide.md#person-fit-and-infit--outfit)).
With $A$ the answered items and $P_{jk}=P_{jk}(\hat\theta)$:

- `"lz"`: $l_z=(l_0-\mathrm E\,l_0)/\sqrt{\mathrm{Var}\,l_0}$ with $l_0=\sum_{j\in A}\log P_{jy_j}$,
  $\mathrm E\,l_0=\sum_j\sum_kP_{jk}\log P_{jk}$ (Drasgow, Levine & Williams, 1985; mirt's `Zh`).
- `"lz_star"`: $l_z^*=(l_0-\mathrm E\,l_0+c\,r_0(\hat\theta))/\tau$ (Snijders, 2001; Sinharay, 2016),
  with $c=\sum_j\sum_kP'_{jk}\log P_{jk}/\sum_jI_j$, $\tau^2=\mathrm{Var}\,l_0-2c\sum_j\sum_kP'_{jk}\log
  P_{jk}+c^2\sum_jI_j$ and the estimator's term $r_0=0$ (ML), $-(\theta-\mu_g)/\sigma_g^2$ (MAP) or
  $I'/(2I)$ (WLE). Not defined for EAP.
- `"infit"` / `"outfit"`: $\sum_j r_j^2/\sum_j W_j$ and $\frac1n\sum_j r_j^2/W_j$ over the $n$ answered
  items, with `z_infit` / `z_outfit` $=(\mathrm{MS}^{1/3}-1)(3/q)+q/3$ (Wright & Masters, 1982).

| Argument | Description |
|---|---|
| `data` | Responses on the fitted items (NaN is missing) |
| `method` | Ability estimator as in `score()`: `"EAP"` (default), `"MAP"`, `"ML"` or `"WLE"` |
| `group` | Group labels (required for a multiple-group model) |
| `item_names` | Column names when `data` is an array |
| `statistics` | Any of `"lz"`, `"lz_star"`, `"infit"`, `"outfit"` (default `("lz", "infit", "outfit")`) |
| `covariates` | For a latent-regression fit (required then): the covariates of the rows of `data`; EAP and MAP use each respondent's prior |
| `progress` | Show the stage (scoring, statistics) on standard error, then a summary line (default `True`); the table is unchanged |

**Returns**: `DataFrame`, one row per respondent (index follows `data` when it is a DataFrame):
`theta`, then `lz`, `lz_star`, `infit`, `z_infit`, `outfit`, `z_outfit` for the requested
statistics, and `n_items` (answered items). Rows with a non-finite estimate (all missing; ML on an
all-lowest or all-highest pattern) get NaN statistics.

**Raises**: `SpecificationError` for unknown or empty `statistics`, a multidimensional model, a
`method` other than EAP, MAP, ML or WLE (or one `score()` rejects for the model), or `"lz_star"`
with `method="EAP"`.

**Example**

```python
print(res.person_fit(data).head().round(3))
print(res.person_fit(data, method="WLE", statistics=("lz_star",)).head().round(3))
```

#### `FitResult.m2`

```text
m2(data, *, group=None, item_names=None, ci=0.90, covariates=None, progress=True) -> DataFrame
```

Limited-information goodness-of-fit statistic $M_2$ / $M_2^*$ of Maydeu-Olivares & Joe (2005, 2006)
([guide section 5](guide.md#limited-information-fit-m2)), computed on the $J$ item-score means and
$\binom{J}{2}$ pairwise cross-products (matching mirt's default `M2(type = "M2*")`; identically
$M_2$ for dichotomous items). The Jacobian $\Delta_2 = \partial\pi_2/\partial\eta^\top$ includes
every free item and latent parameter (shared parameters once) via JAX autodiff. Confirmatory
multidimensional models (`with_factors()`) are integrated over the fitted product grid, and
$\Delta_2$ has a column for every free factor correlation (`M2()` in mirt 1.48.5 and
earlier omits the latent columns, so its value is slightly larger). For a multiple-group model the margins of the $G$ groups are
stacked (block-diagonal covariance, the rows of group $g$ in $\Delta_2$ scaled by
$\sqrt{N_g/N}$), so $df = G(J+\binom J2) - k$. With missing responses each margin is the mean over
the respondents who answered its item(s), and the covariance is the exact one of these
pairwise-available means when responses are missing completely at random. MAP fits are evaluated
at the MAP estimates with every free parameter counted in $k$, as in mirt
([guide section 5](guide.md#limited-information-fit-m2)).

| Argument | Description |
|---|---|
| `data` | Responses on the fitted items (typically the fitting data); missing as NaN |
| `group` | Group labels, one per row (required for a multiple-group model) |
| `item_names` | Column names when `data` is an array |
| `ci` | Confidence level strictly in `(0, 1)` for the RMSEA confidence interval (default `0.90`) |
| `progress` | Show the stage that is running on standard error, then a summary line (default `True`); the result is unchanged |
| `covariates` | For a latent-regression fit (required then, with complete data): the covariates of the rows of `data`. The model-implied margins average the persons' priors, $\Delta$ includes the coefficients, and $\Gamma$ is the average of the persons' own covariances |

**Returns**: One-row `DataFrame` with columns `m2`, `df` ($J + \binom{J}{2} - k$), `p`, `rmsea`,
`rmsea_<lo>`, `rmsea_<hi>` (named from `ci`, e.g. `rmsea_5`, `rmsea_95` for `0.90`), `srmsr`
(one `srmsr_<group>` column per group for a multiple-group model), `tli`, `cfi`. When `df <= 0` or $\Delta_2$ is rank-deficient (the model is not locally identified
from first- and second-order moments), a `FlexpyirtWarning` is emitted and `m2`, `p`, RMSEA, its
CI, `tli` and `cfi` are `NaN` (`df` and `srmsr` remain finite). Polytomous models return `NaN` for
`tli` and `cfi` (the independence null model is dichotomous only); if the dichotomous null $M_2$ is not greater than the fitted $M_2$,
a `FlexpyirtWarning` is emitted and `tli`/`cfi` are `NaN`.

**Raises**: `SpecificationError` for bifactor, two-tier,
`EmpiricalHistogram` or `NormalMixture` models, a multiple-group `DavidianCurve` model, weighted
fits, invalid `ci` or group labels, fewer than 2 items or than 2 respondents in a group, or an
item or pair of items that nobody answered (in some group).

**Example**

```python
print(res.m2(data).round(4))
```

#### `FitResult.local_dependence`

```text
local_dependence(data, *, group=None, item_names=None, covariates=None)
    -> LocalDependenceResult
```

Local-dependence statistics for every item pair
([guide section 18](guide.md#18-local-dependence-and-the-dimensionality-report)):
Yen's (1984) Q3 (correlation of residuals $x_{ij} - E(X_j \mid \hat\theta_i)$ with EAP
$\hat\theta$), Q3\* $=$ Q3 $-$ mean Q3 (Christensen, Makransky & Horton, 2017), and Chen &
Thissen's (1997) LD $X^2$ / $G^2$ against the model-implied table on the fitted grid, with
$df = (K_i-1)(K_j-1)$, $p$-values and a signed Cramér's $V$, as mirt's
`residuals(type = "Q3" / "LD" / "LDG2")`. Missing responses are allowed (pairwise); a pair that
nobody answered together (`n = 0`, e.g. in a booklet design) has NaN statistics, and the mean Q3
is over the pairs that have one.

The expected tables and the EAP use the fitted latent distribution on the fitted grid: `Normal`,
`EmpiricalHistogram`, `DavidianCurve` or `NormalMixture`, and the multivariate Normal on the
product grid (with the vector EAP) for models with 2 or 3 factors. In a multiple-group model
`group` is required and every statistic is computed within a group, from that group's
respondents, item parameters and latent distribution. For a latent-regression fit pass
`covariates=` (the covariates of the rows of `data`): the EAPs use each respondent's prior, and
the expected tables are the sums of the respondents' own expected tables.

For bifactor and two-tier models (`with_bifactor()`, `with_two_tier()`) the expected tables are
summed on the reduced grids instead of the full product grid: over the primary factors and the
shared specific factor for a pair inside one specific factor, and over the primary factors only,
with each item's specific factor integrated out first, for any other pair. Q3 uses the EAP of all
factors. The results equal mirt's `residuals()` on a `bfactor()` fit with the same grid (mirt
builds the product grid). A pair inside a specific factor is tested for dependence beyond that
factor.

Two differences from mirt's defaults: for `dentype = "EH"` / `"Davidian-k"` fits mirt takes a
standard Normal prior unless called as `residuals(m, type = "LD", use_dentype_estimate = TRUE)`
and `residuals(m, type = "Q3", Theta = fscores(m, use_dentype_estimate = TRUE))`; and mirt's Q3
scores on `fscores()`'s own grid (121 / 61 / 31 points per dimension for 1 / 2 / 3 factors),
flexpyirt on the fitted grid.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `data` | DataFrame or array-like | | Responses on the fitted items; missing as NaN |
| `group` | array-like | `None` | Group labels (required for a multiple-group model) |
| `item_names` | list of str | `None` | Column names when `data` is an array |
| `covariates` | DataFrame or array-like | `None` | For a latent-regression fit (required then): the covariates of the rows of `data` |

**Returns**: [`LocalDependenceResult`](#localdependenceresult)

**Raises**: `SpecificationError` for invalid data or group labels.

**Example**

```python
dependence = res.local_dependence(data)
print(dependence.pairs.sort_values("q3", ascending=False).head().round(3))
print(dependence.q3.round(2))
print(dependence.max_q3_star)
```

#### `FitResult.bootstrap`

```text
bootstrap(data, *, n_replicates=200, key, kind="parametric", group=None, item_names=None,
          statistic=None, level=0.95, batch_size=None, weights=None, cluster=None,
          progress=True, verbose=False) -> BootstrapResult
```

Re-estimate the model on `n_replicates` data sets drawn like the fitting data, all together with
the batched estimator ([guide section 6](guide.md#bootstrap)). `"parametric"` simulates responses
from the fitted model with `data`'s group sizes and missing responses; `"nonparametric"`
resamples respondents with replacement within each group (Efron & Tibshirani, 1993). Each
replicate uses the fit's parameter table and EM settings and starts from the estimates. The
replicates of a fit by [`MHRM`](#mhrm) or [`SOMALA`](#somala) are refitted one at a time by the
same method, each with its own key split from `key`; their log-likelihood is evaluated only when
there is a `statistic`.

| Argument | Type | Description |
|---|---|---|
| `data` | DataFrame / array | The fitting data (same rows) |
| `n_replicates` | int | Number of replicates $B\ge2$ (default 200) |
| `key` | JAX PRNG key | Required; the same key gives the same replicates |
| `kind` | `"parametric"` / `"nonparametric"` | How replicates are drawn (default `"parametric"`) |
| `group`, `item_names` | | As in `fit()` |
| `statistic` | callable, optional | `statistic(fit, data) -> float or array`, evaluated on the original fit and data and on every replicate (a `FitResult` without standard errors and the replicate's responses as a DataFrame) |
| `level` | float | Level of the percentile intervals in `BootstrapResult.parameters` (default 0.95) |
| `batch_size` | int, optional | Models estimated together per chunk on GPU / TPU |
| `weights` | array, optional | The fit's sampling weights (required for a weighted fit); `"nonparametric"` only. The replicates are the design-based rescaling bootstrap: in each group (one stratum when clusters span groups) $n-1$ of the $n$ clusters, or respondents, are drawn with replacement and the weights multiplied by $\frac{n}{n-1}$ times the number of draws (Rao, Wu & Yue, 1992) |
| `cluster` | array, optional | Cluster of each row, as in `fit()`; clusters are resampled instead of respondents. `"nonparametric"` only |
| `progress` | Show the stage (drawing, estimating, `statistic`) and the replicate count on standard error, then a summary line (default `True`); the result is unchanged |
| `verbose` | Report through the `"flexpyirt"` logger (default `False`): `1` the kind, batching, number converged and time; `2` also each replicate's convergence, iterations and log-likelihood. The replicates' own fits report nothing; the result is unchanged |

**Returns**: [`BootstrapResult`](#bootstrapresult)

**Raises**: `SpecificationError` (invalid arguments, data with a different number of rows, weights
or clusters that are not the fit's, `"parametric"` with weights or clusters, clusters with an
`MHRM` or `SOMALA` fit, or a bifactor / two-tier model). **Warns**: `FlexpyirtWarning` when
replicates did not converge or could not be fitted (a category never observed); they are left
out.

**Example**

```python
boot = res.bootstrap(data, n_replicates=20, key=jax.random.key(4))
print(boot.n_converged, boot.kind)
print(boot.parameters.head().round(3))
print(boot.interval(level=0.90).head().round(3))
```

#### `BootstrapResult`

| Attribute / method | Description |
|---|---|
| `kind` | `"parametric"` / `"nonparametric"` |
| `replicates` | DataFrame, one row per replicate and one column per free parameter (`item.param`, `latent.param`; group first for multiple groups); NaN rows for left-out replicates |
| `converged` | bool array, one per replicate |
| `parameters` | DataFrame: `parameter`, `estimate`, `se` (of the fit), `boot_mean`, `boot_se` (SD of the converged replicates), `bias`, `lower`, `upper` (percentile interval at `level`) |
| `level` | Level of the intervals in `parameters` |
| `statistics`, `observed` | The statistic of every replicate (shape `(B, ...)`) and of the fit; `None` without `statistic` |
| `n_replicates`, `n_converged` | Numbers of replicates drawn and used |
| `interval(level=0.95)` | DataFrame `parameter`, `lower`, `upper`: percentile intervals |
| `p_value(alternative="greater")` | $(1+\#\{T^*_b\ge T\})/(1+B)$ over the replicates with a finite statistic (Davison & Hinkley, 1997); `"less"` counts $T^*_b\le T$, `"two_sided"` is twice the smaller, at most 1 |
| `summary(*, digits=4)` | Plain-text summary (HTML in Jupyter) |

#### `FitResult.free_parameter_names`

Labels of the free parameters in estimation order (the rows of `vcov`): `item.param`
(`latent.param` for the latent distribution), with the group first (`group.item.param`) in a
multiple-group model. A parameter shared by several rows is named by its first row; every row's
label is accepted by `wald()` and `profile_ci()`.

**Example**

```python
print(res.free_parameter_names[:4])
```

#### `FitResult.wald`

```text
wald(hypothesis, *, rhs=None) -> DataFrame
```

Wald test of $H_0: g(\boldsymbol\eta)=\mathbf c$:
$W=(g(\hat{\boldsymbol\eta})-\mathbf c)^\top(\mathbf G\mathbf V\mathbf G^\top)^{-1}(g(\hat{\boldsymbol\eta})-\mathbf c)\sim\chi^2_r$
(Wald, 1943; mirt `wald()`). `hypothesis` is a mapping `{name: coefficient}` (one linear
combination), a list of them (rows tested jointly), an `(r, n_free)` matrix $\mathbf L$ in
`free_parameter_names` order, or a callable `g(params)` of a mapping from name to JAX scalar
(nonlinear; $\mathbf G$ by automatic differentiation, the delta method). `rhs` is $\mathbf c$
(default 0). Returns one row: `W`, `df`, `p`. Raises `SpecificationError` without `vcov`, for
unknown names, a malformed hypothesis, linearly dependent rows or non-finite values.

**Example**

```python
print(res.wald({"q1.a": 1, "q2.a": -1}))
print(res.wald([{"q1.a": 1, "q2.a": -1}, {"q1.a": 1, "q3.a": -1}]))
print(res.wald(lambda p: p["q1.a"] / p["q2.a"], rhs=1.0))
```

#### `FitResult.profile_ci`

```text
profile_ci(data, *, params=None, level=0.95, group=None, item_names=None, weights=None,
           cluster=None) -> DataFrame
```

Profile-likelihood confidence intervals $\{v: 2[\ell(\hat{\boldsymbol\eta})-\ell_p(v)]\le\chi^2_{1,\text{level}}\}$
(log posterior with priors; Venzon & Moolgavkar, 1988; mirt `PLCI.mirt`). Each end point is the
first crossing of the cut-off away from the estimate, found by refitting with the parameter
fixed (EM tolerance 1e-9) and Brent's method. An end that reaches a parameter bound is the bound
(`lower_at_bound` / `upper_at_bound`). If a refit with the parameter fixed is clearly above the
maximum (another local maximum, or numerical trouble at extreme values), that end is NaN with a
`ConvergenceWarning`; a small excess (EM stopped short of a maximum on a bound) moves the
maximum and restarts the search. `data` must be the fitting data; `params` defaults to all free
parameters. Returns `parameter`, `estimate`, `lower`, `upper`, `lower_at_bound`,
`upper_at_bound`. Not available with `EmpiricalHistogram`. For a fit with sampling weights pass
the same `weights=` (and `cluster=`): the weighted log pseudo-likelihood is profiled and each
cut-off is multiplied by the parameter's design effect
$\delta_k=[\mathbf H_w^{-1}\mathbf B_w\mathbf H_w^{-1}]_{kk}/[\mathbf H_w^{-1}]_{kk}$ (the
`se="sandwich"` variance over the inverse weighted information; Rao & Scott, 1984), returned as
the column `design_effect`.

**Example**

```python
print(res.profile_ci(data, params=["q1.a", "q1.d"]).round(3))
```

#### `FitResult.lagrange`

```text
lagrange(data, free, *, group=None, item_names=None, p_adjust="none", weights=None,
         cluster=None) -> DataFrame
```

Lagrange multiplier (score) tests of releasing constraints (Rao, 1948; Glas, 1998; mirt
`lagrange()`). `free` lists the tests: a parameter label (`item.param`, `latent.param`; the group
first, `group.item.param`, in a multiple-group model) or a list of labels released together. A
fixed parameter becomes free; a parameter that shares its value with others (an equality across
groups or items) gets a value of its own. At the restricted estimates, with the score
$\mathbf s$ and the observed (Oakes) information $\mathbf I$ of the released model,
$LM=\mathbf s^\top\mathbf I^{-1}\mathbf s\sim\chi^2_{df}$, $df$ the number released (log posterior
with priors). `data` must be the fitting data. `p_adjust` is `"none"`, `"holm"` or `"BH"` over the
tests. Returns one row per test: `parameters`, `X2`, `df`, `p`, `p_adjusted` (`X2` NaN when the
released model is not identified). Raises `SpecificationError` for unknown labels, a parameter
that is already free on its own, a test listing a parameter twice, data that are not the fitting
data, weights or clusters that are not the fit's, or an `EmpiricalHistogram` latent distribution.
For a fit with sampling weights pass the same `weights=` (and `cluster=`): the statistic is then
the generalized score statistic
$\mathbf s^\top\mathbf I^{-1}\mathbf C^\top(\mathbf C\mathbf V\mathbf C^\top)^{-1}\mathbf C
\mathbf I^{-1}\mathbf s$, with $\mathbf V$ the design-based (`se="sandwich"`) covariance and
$\mathbf C$ the released restrictions (Boos, 1992; Rao, Scott & Skinner, 1998).

**Example**

```python
print(res_mg.lagrange(data_mg, ["focal.q1.d", "focal.q3.d"], group=group, p_adjust="holm"))
print(res_mg.lagrange(data_mg, [["focal.q3.a", "focal.q3.d"]], group=group))
```

#### `FitResult.jsi`

```text
jsi(data, *, item_names=None, method="refit", newton_steps=1, tol=1e-8, max_iter=100,
    covariates=None, progress=True) -> JSIResult
```

Edwards, Houts & Cai's (2018) jackknife slope index for a single-group unidimensional model with
a `Normal` latent distribution and at least three items
([guide section 18](guide.md#18-local-dependence-and-the-dimensionality-report)). For each item
$j$ the model is re-estimated without item $j$ (its responses treated as missing, so the latent
distribution, constraints and priors stay as specified), and for every other item $i$

$$\mathrm{JSI}_{ji} = \frac{\hat a_i - \hat a_i^{(-j)}}{\mathrm{SE}(\hat a_i^{(-j)})}.$$

Items without a free slope give NaN. `data` is the fitting data.

| Argument | Meaning |
|---|---|
| `method` | `"refit"` (default): Newton–Raphson from the full estimates until the largest step is below `tol`, SE from the refit, as mirt's `residuals(type = "JSI")`. `"newton"`: `newton_steps` Newton steps (a Taylor approximation). `"one_step"`: one step with the full model's covariance matrix and the full model's SE in the denominator, about $J$ E-steps in all |
| `newton_steps` | Steps for `"newton"` |
| `tol`, `max_iter` | Convergence of `"refit"` |
| `covariates` | For a latent-regression fit (required then): the covariates of the rows of `data`; the refits keep the regression |
| `progress` | Show which item is being left out on standard error, then a summary line (default `True`); the result is unchanged |

The approximations agree with the refit to about 0.02 from 15 items on; with fewer than 10 items
they warn (`FlexpyirtWarning`), because removing one item changes the estimates too much.

**Returns**: [`JSIResult`](#jsiresult)

JSI is defined only for single-group unidimensional models; its multidimensional /
multiple-group extension has not been studied and there is no reference implementation, so it is
not available for other models.

**Raises**: `SpecificationError` for multiple-group, multidimensional
(including bifactor and two-tier) or non-`Normal` latent models, fewer than three items, invalid options, or `"one_step"` on a fit without `se="oakes"` or `se="hessian"`.

**Warns**: `ConvergenceWarning` if a refit does not converge.

**Example**

```python
jackknife = res.jsi(data)
print(jackknife.matrix.round(2))
print(jackknife.pairs.head().round(2))
```

#### `FitResult.dif`

```text
dif(data=None, *, group=None, items, params=None, scheme="add", test="likelihood_ratio",
    p_adjust="holm", item_names=None, progress=True) -> DataFrame
```

Likelihood-ratio or Wald DIF tests across the groups of a multiple-group model
([guide section 9](guide.md#differential-item-functioning-dif)), as mirt's `DIF()`. With
`test="likelihood_ratio"` the model is refitted for each item (same `BAEM` settings and quadrature,
starting from these estimates) with the item's `params` made equal across groups (`scheme="add"`)
or freed in every group (`scheme="drop"`); $X^2 = 2(\ell_{\text{free}} - \ell_{\text{constrained}})$
with $df = |k_{\text{base}} - k_{\text{new}}|$. With `test="wald"` (`scheme="add"` only) nothing is
refitted: the differences $\mathbf L\boldsymbol\eta$ between the item's parameters in the groups
are tested with this fit's `vcov`, $W=(\mathbf L\boldsymbol\eta)^\top(\mathbf L\mathbf V
\mathbf L^\top)^{-1}\mathbf L\boldsymbol\eta$ on $df$ = rows of $\mathbf L$ (mirt's
`DIF(Wald = TRUE)`).

| Argument | Description |
|---|---|
| `data`, `group` | The responses and group labels this result was fitted to (needed for the likelihood-ratio test) |
| `items` | Items to test (one refit each for the likelihood-ratio test) |
| `params` | Internal parameters to test (default: all of each item's parameters) |
| `scheme` | `"add"` (constrain; the fitted model is the baseline) or `"drop"` (free) |
| `test` | `"likelihood_ratio"` (default) or `"wald"` (needs `fit(..., se=...)`; on flexpyirt's natural parameters, so 3PL/4PL `g` / `u` differ from mirt's logit-scale test) |
| `p_adjust` | `"holm"` (default, mirt's), `"BH"` (Benjamini–Hochberg) or `"none"` for `adj_p` |
| `item_names` | Column names when `data` is an array |
| `progress` | Show which refit is running on standard error (likelihood-ratio test; default `True`) |

**Returns**: `DataFrame`. Likelihood ratio: `item`, `converged`, `aic`, `sabic`, `hq`, `bic` (the
model with the item free minus the constrained one; negative values favour DIF), `x2`, `df`, `p`
and `adj_p`. Wald: `item`, `x2` (the statistic $W$), `df`, `p`, `adj_p`.

**Raises**: `SpecificationError` for single-group models, MAP fits with priors, unknown items or
parameters, an item with nothing to test (already equal for `"add"`, already free for
`"drop"`), a Wald test without `vcov` or with `scheme="drop"`, or a likelihood-ratio test without
`data` / `group`; `IdentificationError` if a refitted model is not identified (e.g. freeing the
only anchors).

To screen every item with anchor purification, use [`dif_screen`](#dif_screen); for effect sizes,
[`dif_effect_sizes`](#dif_effect_sizes).

**Example**

```python
print(res_mg.dif(data_mg, group=group, items=["q1", "q3"], scheme="drop").round(3))

res_partial = fp.fit(mg_spec.equal_across_groups(items=items[3:]), data_mg, group=group)
print(res_partial.dif(items=["q1", "q3"], test="wald").round(3))
```

#### `FitResult.to_json`

```text
to_json(path=None, *, indent=2) -> str
```

Serialize the fitted result to a strict RFC 8259 JSON string, and also write it (UTF-8) to `path`
(`str` or `os.PathLike`) when `path` is given. Uses plain, versioned JSON (no `pickle`) with
top-level `"format": "flexpyirt.FitResult"`, `"schema_version": 22` (files with versions 1–21 are
still read), and `"flexpyirt_version"`. Multidimensional results store their factor structure, and fits
with an item design their design.
Finite float64 values are written as `repr`-exact JSON numbers and non-finite values (`NaN`,
`+inf`, `-inf`) are encoded explicitly as `"NaN"`, `"Infinity"`, and `"-Infinity"` in float-typed
fields so every attribute round-trips bit-for-bit.

| Argument | Type | Description |
|---|---|---|
| `path` | `str` / `os.PathLike`, optional | Output file path to write the UTF-8 JSON to (optional) |
| `indent` | `int` / `None` | Indentation level for `json.dumps` (default `2`; `None` for compact JSON) |

**Returns**: `str` (the JSON text).

**Raises**: `SpecificationError` if `indent` is invalid or the result contains an unregistered
model/prior type (register a user-defined item model with
[`register_item_model`](#flexpyirtitemsregister_item_model) first).

**Example**

```python
import tempfile
from pathlib import Path

path = Path(tempfile.mkdtemp()) / "fit.json"
text = res.to_json(path)
print(text[:80])
print(path.read_text(encoding="utf-8") == text)
```

#### `FitResult.from_json`

```text
FitResult.from_json(source) -> FitResult
```

Load a `FitResult` from a file path (`str` or `os.PathLike`) or a JSON string without refitting.
Item models, latent distributions, priors, quadrature grids, and estimation settings are
reconstructed through explicit name registries (never `eval` or `pickle`). The loaded result
reproduces every attribute, `items`, `latent`, `summary()`, `_repr_html_()`, `aic`/`bic`, and
`score()` identically. It computes in the precision JAX runs in when it is used; `dtype` still
records the precision of the fit.

| Argument | Type | Description |
|---|---|---|
| `source` | `str` / `os.PathLike` | Path to a JSON file written by `to_json()`, or a JSON string |

**Returns**: `FitResult`

**Raises**: `SpecificationError` if the
JSON is malformed or non-strict (e.g. bare `NaN`/`Infinity` literals), the format tag, schema
version, or a registered type name is unknown (including a user-defined item model that has not
been registered in this session), or internal consistency checks fail;
`FileNotFoundError` if `source` points to a nonexistent file.

**Example**

```python
loaded = fp.FitResult.from_json(res.to_json())
print(loaded.loglik == res.loglik)
print(loaded.score(data).equals(res.score(data)))
```

---

### `enable_compilation_cache`

```text
enable_compilation_cache(path=None, *, min_compile_time=0.0) -> pathlib.Path
```

Turn on JAX's persistent compilation cache for this process (opt-in; importing flexpyirt never
changes the JAX configuration). Compiled fitting programs are written to `path`, and a later
process that calls this function with the same `path` and fits a model of the same shapes (item
types, numbers of items, groups and quadrature points, padded number of response patterns) loads
them instead of compiling again. Results are identical. Sets JAX's `jax_compilation_cache_dir`
and `jax_persistent_cache_min_compile_time_secs` for the whole process; call it once before the
first fit. Anyone who can write to the cache directory can make the process run arbitrary code,
so do not share it with untrusted users.

| Argument | Type | Description |
|---|---|---|
| `path` | `str` / `os.PathLike` / `None` | Cache directory, created if needed. Default: the OS user cache directory plus `flexpyirt/jax` (`$XDG_CACHE_HOME` or `~/.cache` on Linux, `~/Library/Caches` on macOS, `%LOCALAPPDATA%` on Windows) |
| `min_compile_time` | `float` | Only programs that took at least this many seconds to compile are written (default `0.0`; JAX's own default of 1 s would skip most of flexpyirt's programs) |

**Returns**: `pathlib.Path`, the cache directory in use.

**Raises**: `SpecificationError` if `min_compile_time` is negative.

---

## Model

### `Model`

An immutable model specification. Every method returns a new `Model`.

#### `Model.uniform`

```text
Model.uniform(item_model, *, items) -> Model
```

Use the same item model for every name in `items`. Example:
`Model.uniform(TwoPL(), items=df.columns)`.

**Example**

```python
print(fp.Model.uniform(fp.TwoPL(), items=data.columns).item_names)
```

#### `Model.from_items`

```text
Model.from_items(items) -> Model
```

Build from a `{item name: item model}` mapping (order is kept). Different item models can be
mixed.

**Example**

```python
mixed = fp.Model.from_items({"x1": fp.TwoPL(), "x2": fp.Rasch(), "s1": fp.GRM(n_categories=4)})
print(mixed.item_names)
```

#### `Model.fix`

```text
model.fix(*, item, **values) -> Model
```

Fix parameters of `item` at values of the internal (slope–intercept) parameters, in every group
with multiple groups. Example: `model.fix(item="q01", a=1.2, d=0.3)`. Unknown items or parameters
raise `SpecificationError`.

**Example**

```python
res_fixed = fp.fit(spec.fix(item="q1", a=1.0, d=-1.5), data, se=None)
print(res_fixed.items[["item", "a", "d"]].head(3))
print(res_fixed.n_params)
```

#### `Model.fix_from`

```text
model.fix_from(bank, *, items=None, parameterization="slope_intercept") -> Model
```

Fix item parameters at item-bank values (FIPC). Combine with `.with_latent(Normal.free())` to
estimate the latent distribution; without it `fit()` emits
[`FixedLatentWarning`](#fixedlatentwarning). The bank has one row per item: several rows for an item to fix
(e.g. the `items` table of a multiple-group fit; keep the rows of one group) raise
`SpecificationError`.

| Argument | Description |
|---|---|
| `bank` | A DataFrame with an `item` column and parameter columns: `a`, `d` (GRM/GPCM/PCM: `d1`, `d2`, …) for `"slope_intercept"`; `a`, `b` (GRM/GPCM/PCM: `b1`, …) for `"irt"`. Rasch and PCM items may omit `a`. Asymptotes `g` (3PL/4PL) and `u` (4PL) are passed unchanged in both parameterizations; `u` may be omitted for 3PL items |
| `items` | Items to fix (a list of names or a `str -> bool` function). Default: every bank item that is also in the model |
| `parameterization` | `"slope_intercept"` or `"irt"` (converted with $d = -ab$, or $d_k = -a\sum_{c=1}^{k} b_c$ for GPCM/PCM) |

**Example**

```python
fipc = spec.fix_from(bank, items=items[:5]).with_latent(fp.Normal.free())
res_fipc = fp.fit(fipc, data)
print(res_fipc.latent.round(3))

bank_irt = pd.DataFrame({"item": items, "a": bank["a"], "b": -bank["d"] / bank["a"]})
print(spec.fix_from(bank_irt, parameterization="irt").parameter_table(data).head())
```

#### `Model.with_factors`

```text
model.with_factors(factors, *, correlated=True) -> Model
```

Declare a confirmatory loading pattern with 2 to 9 factors ([guide section 14](guide.md#14-confirmatory-multidimensional-models)).
Product grids serve 2 or 3 factors, `Quadrature.qmc()` 4 to 6 (six need at least 16,384 points)
and `Quadrature.adaptive_qmc()` up to 9.
`factors` maps factor names (in order, 2 to 9 entries) to the items loading on each factor
(an iterable of item names or a `str -> bool` callable). Cross-loadings are allowed; each factor
must have at least one item, every model item must load on at least one factor, and unloaded
slopes are fixed at `0`. Item parameters become `a1`…`aD`, `d` (or `d1`…). The latent
distribution is multivariate normal with means fixed at `0`, variances fixed at `1` (or free when
all items are `Rasch` or `PCM`), and correlations free when `correlated=True` (matching mirt's
`COV = F1*F2`) or fixed at `0` when `correlated=False`. With `with_groups()` (either order), each
group's `Normal` applies to every factor ([guide section 14](guide.md#14-confirmatory-multidimensional-models)).
`with_latent()` and `EmpiricalHistogram` are not supported for multidimensional models
(`SpecificationError`).

**Example**

```python
two_factor = spec.with_factors({"verbal": items[:5], "math": items[5:]})
res_2d = fp.fit(two_factor, data_2d)
print(res_2d.items[["item", "a1", "a2", "d"]].round(3))
print(res_2d.latent.round(3))
print(res_2d.score(data_2d).head().round(3))
```

#### `Model.with_bifactor`

```text
model.with_bifactor(*, specific, general="general") -> Model
```

Declare a bifactor model ([guide section 14](guide.md#bifactor-models)): a general factor named
`general` on which every item loads, and the specific factors of `specific` (a mapping from factor
name to items, in order). Each item loads on at most one specific factor, items under none load on
the general factor only, and each specific factor needs at least two items. Item parameters are
`a1` (general), `a2`…`aD` (specific; slopes on other specific factors fixed at `0`) and `d` (or
`d1`…), matching mirt's `bfactor()`. The factors are orthogonal: the latent rows are `mean_1`…`mean_D`
(fixed `0`) and `var_1`…`var_D` (fixed `1`). The E-step uses Gibbons–Hedeker dimension reduction
(one two-dimensional grid per specific factor; default 31 points on $[-6, 6]$). Raises
`SpecificationError` for groups, `with_latent()`, combining with `with_factors()`, Rasch / PCM
items, or free latent parameters in an edited table. Scoring supports `"EAP"` only.

**Example**

```python
bifactor_items = [f"b{j}" for j in range(1, 10)]
bifactor = fp.Model.uniform(fp.TwoPL(), items=bifactor_items).with_bifactor(
    specific={"s1": bifactor_items[:3], "s2": bifactor_items[3:6], "s3": bifactor_items[6:]}
)
bifactor_bank = pd.DataFrame(
    {
        "item": bifactor_items,
        "a1": [1.4, 1.2, 1.5, 1.1, 1.3, 1.6, 1.0, 1.2, 1.4],
        "a2": [0.9, 1.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "a3": [0.0, 0.0, 0.0, 1.1, 0.7, 0.9, 0.0, 0.0, 0.0],
        "a4": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8, 1.0, 0.9],
        "d": np.linspace(-1.0, 1.0, 9),
    }
)
data_bf = fp.simulate_responses(
    bifactor, parameters=bifactor_bank, n_obs=1500, key=jax.random.key(6)
).responses
res_bf = fp.fit(
    bifactor,
    data_bf,
    method=fp.BAEM(squarem=True),
    quadrature=fp.Quadrature.equispaced(21),
    se=None,
)
print(res_bf.items[["item", "a1", "a2", "a3", "a4", "d"]].round(3))
print(res_bf.score(data_bf.iloc[:3]).round(3))
```

#### `Model.with_two_tier`

```text
model.with_two_tier(*, primary, specific, correlated=True) -> Model
```

Declare a two-tier model ([guide section 14](guide.md#two-tier-models)): the primary factors of
`primary` and the specific factors of `specific` (both mappings from factor name to items, in
order; one or two primary factors). Every item loads on at least one primary factor and on at most
one specific factor, and each specific factor needs at least two items. Item parameters are
`a1`…`aP` (primary), `a(P+1)`…`aD` (specific; slopes an item does not load on are fixed at `0`)
and `d` (or `d1`…), matching mirt's `bfactor(data, model, model2 = )`. The latent rows are
`mean_1`…`mean_D` (fixed `0`), `var_1`…`var_D` (fixed `1`) and, for two primary factors, `cor_12`
(free when `correlated=True`); specific factors are orthogonal to every other factor. The E-step
integrates over the primary factors' product grid and one specific factor at a time (default 15
points per dimension on $[-6, 6]$ for two primary factors, 31 for one). Raises
`SpecificationError` for more than two primary factors, an item on no primary factor, groups,
`with_latent()`, combining with `with_factors()` or `with_bifactor()`, Rasch / PCM items, or free
latent means or variances in an edited table. Scoring supports `"EAP"` only.

**Example**

```python
two_tier = spec.with_two_tier(
    primary={"verbal": items[:6], "math": items[4:]},
    specific={"passage_1": items[:2], "passage_2": items[8:]},
)
print(two_tier.factor_names, two_tier.n_factors, two_tier.quadrature_dimension)
```

#### `Model.with_latent`

```text
model.with_latent(dist) -> Model
```

Set the latent distribution of a single-group model to a `Normal`, `EmpiricalHistogram`,
`DavidianCurve`, or `NormalMixture` (unidimensional models only). Not available with groups
(set them with `with_groups()`).

**Example**

```python
res_free = fp.fit(spec.fix_from(bank).with_latent(fp.Normal.free()), data)
print(res_free.latent.round(3))
```

#### `Model.with_latent_regression`

```text
model.with_latent_regression(covariates) -> Model
```

Regress the latent trait on person covariates:
$\theta_i\sim N(\mu+\mathbf x_i^\top\boldsymbol\beta,\sigma^2)$ (Mislevy, 1985; mirt
`covdata =` / `formula =`). `covariates` lists the covariate names in order; each adds a free
row `beta_<name>` to the parameter table and a column to `FitResult.latent`. The latent `mean`
(intercept) and `var` (residual variance) keep their defaults. Pass the values with
`fit(..., covariates=)` and `FitResult.score(..., covariates=)`; they are used as given (not
centered, no formula expansion). Unidimensional models and confirmatory models with two or
three factors, with a `Normal` latent distribution in every group and a product grid
([guide section 8](guide.md#latent-regression-background-covariates)). With factors, each
covariate adds one row `beta_<name>_<m>` per factor `m`, and `mean_m`, `var_m` and `cor_ij` are
the intercepts and the residual covariance; fix a row at 0 to leave a covariate out of a
factor. With
`with_groups()`, each group's `mean` and `var` are its intercept and residual variance (set by its
`Normal`), and each `beta_<name>` row has one `free_id` in every group, so the coefficients are
shared; give a group's `beta_<name>` rows another `free_id` (or `-1`) in the parameter table for
group-specific coefficients. Combine analyses of the plausible values with
[`pool_plausible_values`](#pool_plausible_values).

**Raises**: `SpecificationError` (no or duplicated covariates, factors, or a latent distribution
other than `Normal`); `fit()` raises `IdentificationError` for a constant covariate, or when the
free intercepts and coefficients are collinear (for example a covariate that is constant within
every group next to free group means).

**Example**

```python
rng = np.random.default_rng(0)
covariates = pd.DataFrame({"ses": rng.normal(size=1000), "girl": rng.integers(0, 2, 1000)})
regression = spec.with_latent_regression(["ses", "girl"])
data_lr = fp.simulate_responses(
    spec,
    parameters=bank,
    theta=0.5 * covariates["ses"] + 0.2 * covariates["girl"] + rng.normal(size=1000),
    key=jax.random.key(7),
).responses
res_lr = fp.fit(regression, data_lr, covariates=covariates)
print(res_lr.latent.round(3))
print(res_lr.score(data_lr, covariates=covariates).head().round(3))
```

#### `Model.with_item_design`

```text
model.with_item_design(design, *, param=None) -> Model
```

Write each item parameter in `design` as $\mathbf q^\top\boldsymbol\beta$ (LLTM, Fischer, 1973;
2PL form, Embretson, 1999; LPCM, Fischer & Ponocny, 1994). `design` is a DataFrame with one column
per feature (finite; add a column of ones for an intercept), indexed either by item, in which
case every row is the parameter `param` (default `"d"`: Rasch / 2PL / 3PL / 4PL intercepts; or
`"a"`, 2PL slopes), or by a two-level `(item, param)` index naming the parameter of each row (for
example `d1`, `d2` of PCM / GPCM / GRM items, or both `a` and `d`; `param` must then be omitted).
Parameters not in `design` keep their own value. The coefficients are reported in `FitResult.item_design` (`feature`, `estimate`,
`se`); the structured parameters appear in `parameters` as derived values (`free` false) with
delta-method SEs, and `vcov` covers the other free parameters. With multiple groups the
coefficients are common to the groups, so the structured parameters are equal across groups and
link the groups' scales; models with several factors, bifactor and two-tier models are supported.
`fit()` then supports plain EM and SQUAREM, every `se` (with `weights=` and `cluster=`, the design-based
sandwich) and `n_starts`; `to_json()` stores the design and its coefficients. **Raises**: `SpecificationError`
(unknown items, a missing parameter, a row listed twice or a latent regression), `IdentificationError` in `fit()` (a design without full
column rank, or a structured parameter that is fixed, shared, different across groups or has a
prior).

**Example**

```python
design = pd.DataFrame(
    {"intercept": 1.0, "steps": np.arange(10.0), "negation": [0.0, 1.0] * 5}, index=items
)
lltm = fp.Model.uniform(fp.Rasch(), items=items).with_item_design(design)
res_lltm = fp.fit(lltm, data)
print(res_lltm.item_design.round(3))
```

#### `Model.with_copula`

```text
model.with_copula(*, testlets, copula=None) -> Model
```

Add residual dependence inside testlets ([guide section 22](guide.md#testlet-copulas)): given
$\theta$, the joint distribution of a testlet's items is a copula of their cumulative category
probabilities (Braeken, Tuerlinckx & De Boeck, 2007). The item response functions are unchanged.
Each testlet adds a row `delta_<testlet>` to the latent rows (`item` = `__latent__`) of the
parameter table; the estimates are in `FitResult.copulas`. With `with_groups()` every group has its
own row; give rows the same `free_id` to make the dependence equal across groups or testlets.

| Argument | Type | Description |
|---|---|---|
| `testlets` | mapping | Testlet name → items (an iterable of item names or a `str -> bool` callable). At least two items each; an item in at most one testlet. Declare all testlets in one call |
| `copula` | [copula](#testlet-copulas) / mapping, optional | One family for every testlet, or a mapping that names every testlet. Default `Frank()` |

It combines with every latent distribution, multiple groups, `equal_across_items()` and
multidimensional models. In a bifactor or two-tier model the items of a testlet may load on at most
one specific factor between them. For multidimensional models with testlets `item_fit()`, `m2()` and
`local_dependence()` raise `SpecificationError`; so do `project()` and `dif_effect_sizes()` with
`data`. Use Bock–Aitkin EM (`BAEM`): `fit()` with `MHRM` or `SOMALA` raises `SpecificationError`.

**Raises**: `SpecificationError` (a second call, unknown or repeated items, fewer than two items, an
item in two testlets, more than 4096 joint responses in a testlet, a `Nominal` item with more than
two categories, a testlet across two specific factors, or a latent regression, item design or
exploratory model); `IdentificationError` when one testlet holds every item.

**Example**

```python
from flexpyirt.copulas import BoundaryMixture, Frank

testlets = {"passage_1": items[:3], "passage_2": items[6:8]}
testlet_spec = spec.with_copula(testlets=testlets, copula=Frank())
data_testlet = fp.simulate_responses(
    testlet_spec,
    parameters=bank,
    dependence={"passage_1": 4.0, "passage_2": 2.0},
    n_obs=1000,
    key=jax.random.key(20),
).responses
res_testlet = fp.fit(testlet_spec, data_testlet)
print(res_testlet.copulas.round(3))

mixed_families = spec.with_copula(
    testlets=testlets, copula={"passage_1": Frank(), "passage_2": BoundaryMixture()}
)
print(mixed_families.copulas)
```

#### `Model.with_groups`

```text
model.with_groups(groups=None, /, **latents) -> Model
```

Make a multiple-group model. Keyword order defines the groups, and **the first group is the
reference group**. At least two groups. Example:
`model.with_groups(ref=Normal.standard(), focal=Normal.free())`. The groups can instead be one
positional mapping (insertion order; keys are converted to `str`, and two keys that become the same
string, such as `1` and `"1"`, raise `SpecificationError`), for many groups or labels that are not
identifiers: `model.with_groups({"ref": Normal.standard()} | {s: Normal.free() for s in
schools})`. Passing both a mapping and keywords raises `SpecificationError`. Every group uses the
same latent family: `Normal`, `EmpiricalHistogram`, `DavidianCurve` (same `degree`) or
`NormalMixture` (same `n_components`). With two or more groups the E-step runs over
blocks of each group's patterns, so its cost grows with the number of respondents, not with
respondents × groups.

**Example**

```python
two_groups = spec.with_groups(ref=fp.Normal.standard(), focal=fp.Normal.free())
print(two_groups.is_multigroup, two_groups.resolved_groups())
res_groups = fp.fit(two_groups.equal_across_groups(items=None), data_mg, group=group)
print(res_groups.latent.round(3))

schools = ["school_1", "school_2", "school_3"]
many_groups = spec.with_groups(
    {"reference": fp.Normal.standard()} | {s: fp.Normal.free() for s in schools}
)
```

#### `Model.equal_across_groups`

```text
model.equal_across_groups(*, items, params=None) -> Model
```

Make the parameters of `items` equal across groups (anchor items). Without `params`, all
parameters; with e.g. `params=["a"]`, only those. `items` is a list of names, a `str -> bool`
function, or `None` for every item. Can be called repeatedly.

**Example**

```python
anchored = mg_spec.equal_across_groups(items=items[5:])
slopes_equal = mg_spec.equal_across_groups(items=None, params=["a"])
res_anchored = fp.fit(anchored, data_mg, group=group, se=None)
print(res_anchored.latent.round(3))
```

#### `Model.equal_across_items`

```text
model.equal_across_items(*, items, params) -> Model
```

Make each parameter in `params` (e.g. `["a"]`, `["a1"]`, `["d"]`, `["d1", "d2"]`) one common
parameter for the selected `items` (at least two), within each group (as mirt's `CONSTRAIN`).
Combine with `equal_across_groups` to share across groups as well; overlapping equalities are
merged. Fixed parameters are not affected. The parameter's default starting value is the mean of
the items' starting values. Equivalent to giving the rows one `free_id` in an edited table.

**Example**

```python
common_slope = spec.equal_across_items(items=items, params=["a"])
res_common = fp.fit(common_slope, data, se=None)
print(res_common.items[["item", "a", "d"]].round(3).head(3))
print(res_common.n_params)
```

#### `Model.prior`

```text
model.prior(*, param, dist, items=None) -> Model
```

Attach a prior distribution `dist` (`NormalPrior`, `LogNormalPrior`, `BetaPrior`, or `LogitNormalPrior`) to internal parameter
`param` of the selected items across all groups (MAP estimation; [guide section 11](guide.md#11-priors-and-map-estimation)).
Priors are evaluated on the natural parameter scale without a Jacobian term. Fixed parameters
ignore their prior, and a parameter shared across groups (`free_id`) is counted once. Priors on
latent-distribution parameters (`"mean"`, `"var"`, `"phi_*"`, `"rmean_*"`, `"rvar_*"`,
`"logit_*"`, ...) raise `SpecificationError`; for a group's mean and variance use
[`Model.latent_prior`](#modellatent_prior).

| Argument | Description |
|---|---|
| `param` | Internal item parameter name (`"a"`, `"d"`, `"g"`, `"u"`, `"d1"`, …) |
| `dist` | `NormalPrior`, `LogNormalPrior`, `BetaPrior`, or `LogitNormalPrior` |
| `items` | List of item names, a `str -> bool` function, or `None` for every item |

**Example**

```python
with_priors = spec.prior(param="a", dist=fp.LogNormalPrior(0.0, 0.5)).prior(
    param="d", dist=fp.NormalPrior(0.0, 2.0), items=["q1", "q10"]
)
print(with_priors.parameter_table(data)[["item", "param", "prior"]].head(4))
```

#### `Model.latent_prior`

```text
model.latent_prior(*, mean=None, covariance=None, groups=None) -> Model
```

Attach independent priors to the mean and variance of the groups' latent distributions (MAP estimation;
[guide section 11](guide.md#11-priors-and-map-estimation)): $\mu_g \sim N(m, s^2)$ and
$\sigma_g^2 \sim \mathcal{IW}(\nu_0, \Lambda_0)$. At least one of `mean` and `covariance` is required. A
parameter that is not estimated ignores its prior. A parameter that groups share (same `free_id` in the
parameter table) needs the same prior in all of them, and it is counted once. In repeated calls a later one replaces only what it
gives. Models that do not support it raise `SpecificationError`.

| Argument | Description |
|---|---|
| `mean` | A `NormalPrior` (for every factor), or a dictionary from factor names to `NormalPrior` |
| `covariance` | An `InverseWishartPrior`; unidimensional models only |
| `groups` | List of group names (default: every group) |

**Example**

```python
with_latent_priors = mg_spec.equal_across_groups(items=None).latent_prior(
    mean=fp.NormalPrior(0.0, 1.0),
    covariance=fp.InverseWishartPrior.from_mode(1.0, weight=5.0),
    groups=["focal"],
)
print(fp.fit(with_latent_priors, data_mg, group=group).latent)
```

#### `Model.parameter_table`

```text
model.parameter_table(data, *, group=None, item_names=None) -> DataFrame
```

The default ParameterTable for `data`, with columns `group`, `item`, `model`, `param`, `value`,
`free`, `lower`, `upper`, `prior`, `free_id`. Edit it and pass it to `fit(..., table=...)`
([guide section 12](guide.md#12-editing-the-parametertable)).

**Example**

```python
table = spec.parameter_table(data)
print(table.head())

rows = (table["item"] == "q1") & (table["param"] == "a")
table.loc[rows, ["value", "free"]] = [1.0, False]
res_table = fp.fit(spec, data, table=table, se=None)
print(res_table.items[["item", "a"]].head(2))
```

#### Other attributes

| Attribute / method | Description |
|---|---|
| `item_names` | Tuple of item names |
| `is_multigroup` | Whether groups were declared with `with_groups()` |
| `is_multidimensional` | Whether factors were declared with `with_factors()`, `with_bifactor()` or `with_two_tier()` |
| `n_factors` | Number of latent factors (`1` to `9`; `1 + S` for a bifactor model, `P + S` for a two-tier model) |
| `bifactor` | Whether the model was declared with `with_bifactor()` |
| `n_primary_factors` | Number of leading primary factors of a model declared with `with_two_tier()` (`0` otherwise) |
| `quadrature_dimension` | Dimension of the grid the E-step integrates over (`2` for bifactor models, `P + 1` for two-tier models) |
| `latent_parameter_names()` | Names of the Normal latent parameters of each group |
| `factor_names` | Tuple of factor names (empty for a unidimensional model) |
| `resolved_latent()` | The single-group latent distribution, with the default rule applied |
| `resolved_groups()` | Tuple of `(group name, latent distribution)`; `(("all", ...),)` for a single group |
| `n_primary` | Number of primary factors of a bifactor (1) or two-tier model, `0` otherwise |
| `is_reduced` | Whether the E-step uses dimension reduction (bifactor or two-tier model) |
| `is_empirical_histogram`, `is_davidian`, `is_mixture` | Whether the latent distribution is an `EmpiricalHistogram`, a `DavidianCurve` or a `NormalMixture`; `davidian_degree` and `mixture_components` give the degree / number of components (`0` otherwise) |
| `has_latent_regression`, `has_item_design`, `has_copulas` | Whether the model has a latent regression, an item design or testlet copulas |
| `regression_parameter_names()` | Names of the latent-regression coefficients (`beta_<name>`, or `beta_<name>_<m>` per factor) |
| `design_params` | Item parameters given by the item design, in order of first appearance |
| `anchor_items` | Anchor items of an exploratory model (empty otherwise) |
| `items`, `fixed`, `latent`, `groups`, `equal`, `equal_items`, `priors`, `factors`, `correlated_factors`, `bifactor`, `n_primary_factors`, `latent_regression`, `item_design`, `design_features`, `copulas`, `exploratory`, `latent_priors` | The raw specification, the dataclass fields (rarely used directly) |

---

## Item models

### `TwoPL`

```text
TwoPL()
```

Two-parameter logistic model $P(y=1\mid\theta)=\sigma(a\theta+d)$ (Birnbaum, 1968). Internal
parameters `a`, `d`; display $b=-d/a$. Same as mirt's `itemtype = "2PL"`.

**Example**

```python
print(fp.fit(fp.Model.uniform(fp.TwoPL(), items=items), data).items.round(3).head(3))
```

### `Rasch`

```text
Rasch()
```

Rasch model $P(y=1\mid\theta)=\sigma(\theta+d)$ (Rasch, 1960). `a` is fixed at 1 and `d` is
estimated. In a single-group model where every item is Rasch, the latent variance is estimated by
default (same as mirt's `itemtype = "Rasch"`).

**Example**

```python
res_rasch = fp.fit(fp.Model.uniform(fp.Rasch(), items=items), data)
print(res_rasch.items[["item", "a", "d", "d_se", "b"]].round(3).head(3))
print(res_rasch.latent.round(3))
```

### `ThreePL`

```text
ThreePL()
```

Three-parameter logistic model $P(y=1\mid\theta)=g+(1-g)\sigma(a\theta+d)$ (Birnbaum, 1968).
Internal parameters `a`, `d`, `g` (free, $0 < g < 1$ on the natural scale) and `u` (fixed at 1);
display $b=-d/a$. Same model and parameter names as mirt's `itemtype = "3PL"` (mirt estimates
`g` on the logit scale; flexpyirt works on the natural scale). Shares `FourPLKernel` with
`FourPL`. Fixing `g = 0` reproduces `TwoPL` exactly.

**Example**

```python
three_pl = fp.Model.uniform(fp.ThreePL(), items=items).prior(param="g", dist=fp.BetaPrior(5, 17))
res_3pl = fp.fit(three_pl, data, se=None)
print(res_3pl.items[["item", "a", "d", "g", "b"]].round(3).head(3))
```

### `FourPL`

```text
FourPL()
```

Four-parameter logistic model $P(y=1\mid\theta)=g+(u-g)\sigma(a\theta+d)$ (Barton & Lord, 1981).
Internal parameters `a`, `d`, `g`, `u` (all free, $0 < g < u < 1$ on the natural scale); display
$b=-d/a$. Same model and parameter names as mirt's `itemtype = "4PL"`. Shares `FourPLKernel`
with `ThreePL`.

**Example**

```python
four_pl = fp.Model.uniform(fp.FourPL(), items=items)
print(four_pl.parameter_table(data).head(4))
```

### `GRM`

```text
GRM(n_categories)
```

Graded response model (Samejima, 1969) with categories `0..n_categories-1`:
$P(y\ge k\mid\theta)=\sigma(a\theta+d_k)$, $d_1>\dots>d_{K-1}$. Internal parameters `a`,
`d1`…`d{K-1}`; display $b_k=-d_k/a$. Same as mirt's `itemtype = "graded"`. GRM items with the same
`n_categories` are estimated together.

**Example**

```python
print(res_grm.items[["item", "a", "d1", "d2", "d3", "b1", "b2", "b3"]].round(3))
```

### `GPCM`

```text
GPCM(n_categories)
```

Generalized partial credit model (Muraki, 1992) with categories `0..n_categories-1` (`n_categories >= 2`):
$P(y=k\mid\theta)=\exp(k\,a\theta+d_k)/\sum_{c=0}^{K-1}\exp(c\,a\theta+d_c)$ with $d_0=0$ fixed.
Internal parameters `a`, `d1`…`d{K-1}` (no ordering constraint); display step difficulties
$b_k=-(d_k-d_{k-1})/a$ with $d_0=0$. Same as mirt's `itemtype = "gpcm"`. With `n_categories = 2` this
equals `TwoPL`. Shares `GPCMKernel` with `PCM` of the same `n_categories`.

**Example**

```python
res_gpcm = fp.fit(fp.Model.uniform(fp.GPCM(n_categories=4), items=rating_items), ratings)
print(res_gpcm.items[["item", "a", "d1", "d2", "d3", "b1", "b2", "b3"]].round(3))
```

### `PCM`

```text
PCM(n_categories)
```

Partial credit model (Masters, 1982) with categories `0..n_categories-1` (`n_categories >= 2`): GPCM with `a = 1`
fixed, $P(y=k\mid\theta)=\exp(k\theta+d_k)/\sum_{c=0}^{K-1}\exp(c\theta+d_c)$ with $d_0=0$ fixed.
Display step difficulties $b_k=-(d_k-d_{k-1})$. In a single-group model whose items are all `Rasch`
or `PCM`, the latent variance is estimated by default (same as mirt's `itemtype = "Rasch"` on
polytomous data). With `n_categories = 2` this equals `Rasch`. Shares `GPCMKernel` with `GPCM` of the same
`n_categories`.

**Example**

```python
res_pcm = fp.fit(fp.Model.uniform(fp.PCM(n_categories=4), items=rating_items), ratings)
print(res_pcm.items[["item", "d1", "d2", "d3", "b1", "b2", "b3"]].round(3))
print(res_pcm.latent.round(3))
```

### `Nominal`

```text
Nominal(n_categories)
```

Nominal response model (Bock, 1972) in Thissen, Cai & Bock's (2010) overall-slope ×
scoring-function parameterization with categories `0..n_categories-1` (`n_categories >= 2`):
$P(y=k\mid\theta)=\exp(a\,\mathrm{ak}_k\,\theta+d_k)/\sum_{c=0}^{K-1}\exp(a\,\mathrm{ak}_c\,\theta+d_c)$
with $\mathrm{ak}_0=0$, $\mathrm{ak}_{K-1}=K-1$, and $d_0=0$ fixed. Internal parameters `a` (or
`a1`…`aD` for multidimensional models), `ak1`…`ak{K-2}`, and `d1`…`d{K-1}` (all free, no ordering
constraint; no display `b` / `bk` columns). Same as mirt's `itemtype = "nominal"`. Fixing
$\mathrm{ak}_k=k$ reproduces `GPCM(n_categories)` identically (and with `n_categories = 2` there are no free `ak`
parameters, so `Nominal(2)` equals `GPCM(2)` / `TwoPL`). Uses `NominalKernel(n_categories)`.

**Example**

```python
res_nominal = fp.fit(fp.Model.uniform(fp.Nominal(n_categories=4), items=rating_items), ratings)
print(res_nominal.items[["item", "a", "ak1", "ak2", "d1", "d2", "d3"]].round(3))
```

### `FactorCopula`

```text
FactorCopula(n_categories, link="normal", nu=5.0)
```

Factor copula item model with ordered categories `0..n_categories-1` (Nikoloulopoulos & Joe, 2015;
[guide section 22](guide.md#factor-copulas)). Import it from `flexpyirt.factor_copula`. With
$\theta\sim N(0,1)$, $P(y\le k\mid\theta)=C_{1|2}(\Phi(\tau_{k+1})\mid\Phi(\theta);\delta)$, where
$C_{1|2}$ is the conditional distribution of the bivariate copula `link`. Parameters `delta` and
`tau1` < … < `tau{K-1}`, the normal quantiles of the marginal cumulative proportions; no display `b`
/ `bk` columns.

| Argument | Type | Description |
|---|---|---|
| `n_categories` | int | Number of categories (at least 2) |
| `link` | `LinkCopula` | `"normal"` (the normal-ogive graded model; default), `"t"`, `"frank"`, `"gumbel"` or `"survival_gumbel"`. `delta` is a correlation within $\pm0.999$ for `"normal"` and `"t"`, in $[0.0001, 50]$ for `"frank"` and in $[1, 50]$ for the Gumbel links, where 1 is independence |
| `nu` | float | Degrees of freedom of the `"t"` link (positive, not estimated) |

`flexpyirt.factor_copula.LinkCopula` is the type of `link` (a `Literal` of the five names). For two
factors, use `Model.with_factors()` with `correlated=False` and every item on both factors; the
dependence parameters are then `a1` and `a2` (Krupskii & Joe, 2013). The likelihood can have several
maxima, so try several starting values. `link()` does not accept this item model. Multiple groups,
fit statistics and information functions have not been validated for it.

**Raises**: `SpecificationError` for fewer than two categories, an unknown `link` or a `nu` that is
not positive and finite, and, when the model is built, for more than two factors.

**Example**

```python
from flexpyirt.factor_copula import FactorCopula

gumbel_spec = fp.Model.uniform(FactorCopula(4, link="gumbel"), items=rating_items)
res_gumbel = fp.fit(gumbel_spec, ratings)
print(res_gumbel.items[["item", "delta", "delta_se", "tau1", "tau2", "tau3"]].round(3))

two_factor_copula = gumbel_spec.with_factors(
    {"first": rating_items, "second": rating_items}, correlated=False
)
print(two_factor_copula.parameter_table(ratings).head(5))
```

#### `flexpyirt.factor_copula.FactorCopulaKernel`

```text
FactorCopulaKernel(n_categories, link="normal", n_factors=1, nu=5.0)
```

The response function of `FactorCopula` (`FactorCopula(...).kernel`), an
[`ItemKernel`](#user-defined-item-models) for one or two factors. `log_prob(theta, params)` returns
the `(Q, n_categories)` log-probabilities, NaN for thresholds that are not in increasing order.
Rarely used directly.

### User-defined item models

An item model that is not built in can be written against two protocols in `flexpyirt.items`
and used in a `Model` like the classes above (see the [user guide](guide.md#20-user-defined-item-models)
for a worked example). Items whose kernels compare equal are estimated together.

**`flexpyirt.items.ItemKernel`** (the response function; must be hashable and compare by value:
use a frozen dataclass)

| Member | Required | Description |
|---|---|---|
| `n_factors` | yes | Number of latent factors $D$ |
| `with_factors(n_factors)` | yes | A copy of the kernel for `n_factors` factors |
| `param_names` | yes | Parameter names in order; the first $D$ are the slopes |
| `n_categories` | yes | Number of categories $K \ge 2$ (responses coded `0..K-1`) |
| `slope_params` | yes | The slopes, `param_names[:n_factors]` |
| `intercept_params` | yes | Parameters that carry the location (used by the identification checks; may be empty) |
| `log_prob(theta, params)` | yes | `(Q, K)` log-probabilities at nodes `theta` of shape `(Q, D)` for the parameter vector `params`; written with `jax.numpy`, differentiable twice; NaN outside the parameter domain |
| `irt_names`, `irt_dependency_indices`, `irt_thresholds(params)` | no | Display thresholds added to `FitResult.items` with delta-method SEs: their names, the indices of the parameters each depends on, and their values |
| `rotational_indeterminacy` | no | Default `True`. Set it to `False` when the slopes are not the entries of a linear loading matrix; `fit()` then skips the rotational identification checks for a multidimensional model whose items all do |

**`flexpyirt.items.ItemModel`** (the specification; use a frozen dataclass)

| Member | Description |
|---|---|
| `name` | Class attribute: the name in the `model` column and in JSON (not a built-in name) |
| `kernel` | The kernel with `n_factors == 1` |
| `default_free()` | Whether each parameter is estimated by default |
| `start_values(item, rest)` | Starting values from one item's observed responses and their rest scores |
| `bounds()` | `(lower, upper)` tuples of parameter bounds |
| `factor_slope_start(item, rest, n_loaded)` | Optional: the starting value of a free slope in a model with several factors, for an item that loads on `n_loaded` of them. Without it the starting value is a logistic slope between 0.25 and 3; define it when the slope is on another scale |

`default_free()`, `start_values()` and `bounds()` follow the unidimensional `param_names`; in a
model with $D$ factors their slope entry applies to every slope. `Model` checks these rules when
it is built (`SpecificationError`). Everything that evaluates `log_prob` works with a user-defined
model: estimation, standard errors, scoring, item fit, M2, local dependence, DIF, information,
summed scores, multiple groups, priors and multidimensional models. ML and WLE scoring assume
that a higher category means a higher $\theta$ for a positive slope. Not available:
`link()`, `link_multiple()` and `Model.fix_from(..., parameterization="irt")` (`SpecificationError`), and the free
latent variance that a model of only `Rasch` / `PCM` items gets by default (use
`Model.with_latent(Normal(free_var=True))`).

**Example: logistic positive exponent model.** Samejima's (2000) model raises the 2PL curve to a
power, $P(y=1\mid\theta)=\sigma(a\theta+d)^{\xi}$ with $\xi>0$, which makes the curve asymmetric
($\xi=1$ is the 2PL). The mixin `ThreeParameterKernel` holds what the three kernels of this
section share. $\xi$ is weakly identified item by item, so the example estimates one $\xi$ for
all items with `equal_across_items()`.

```python
from dataclasses import dataclass, replace
from typing import ClassVar

import jax.numpy as jnp


class ThreeParameterKernel:
    """Shared by the kernels below: the slopes, the intercept ``d`` and one more parameter."""

    extra: ClassVar[str]

    def with_factors(self, n_factors):
        return replace(self, n_factors=n_factors)

    @property
    def param_names(self):
        if self.n_factors == 1:
            return ("a", "d", self.extra)
        return (*(f"a{m}" for m in range(1, self.n_factors + 1)), "d", self.extra)

    @property
    def slope_params(self):
        return self.param_names[: self.n_factors]

    @property
    def intercept_params(self):
        return ("d",)

    def linear_predictor(self, theta, params):
        return theta @ params[: self.n_factors] + params[self.n_factors]


@dataclass(frozen=True)
class PositiveExponentKernel(ThreeParameterKernel):
    n_factors: int = 1
    n_categories: ClassVar[int] = 2
    extra: ClassVar[str] = "xi"

    def log_prob(self, theta, params):
        log_p = params[-1] * jax.nn.log_sigmoid(self.linear_predictor(theta, params))
        return jnp.stack([jnp.log(-jnp.expm1(log_p)), log_p], axis=-1)


@dataclass(frozen=True)
class PositiveExponent:
    name: ClassVar[str] = "LPE"

    @property
    def kernel(self):
        return PositiveExponentKernel()

    def default_free(self):
        return (True, True, True)

    def start_values(self, item, rest):
        p = np.clip(item.mean(), 0.01, 0.99)
        return np.array([1.0, np.log(p / (1.0 - p)), 1.0])

    def bounds(self):
        return (-np.inf, -np.inf, 0.05), (np.inf, np.inf, 20.0)


lpe_spec = fp.Model.uniform(PositiveExponent(), items=items)
lpe_bank = bank.assign(xi=0.4)
data_lpe = fp.simulate_responses(
    lpe_spec, parameters=lpe_bank, n_obs=3000, key=jax.random.key(18)
).responses

res_lpe = fp.fit(lpe_spec.equal_across_items(items=items, params=["xi"]), data_lpe)
print(res_lpe.items[["item", "a", "d", "xi", "xi_se"]].round(3))
res_2pl = fp.fit(fp.Model.uniform(fp.TwoPL(), items=items), data_lpe)
print(fp.compare_fits(res_2pl, res_lpe, names=["2PL", "LPE"]))
print(res_lpe.score(data_lpe).head().round(3))
```

**Example: continuous response models.** A kernel returns the probabilities of $K$ categories, so
a continuous score $x\in(0,1)$ (a proportion, or a slider position) is fitted after recording it
in $K$ intervals: category $k$ is $k/K\le x<(k+1)/K$. The two models below then need three
parameters per item whatever $K$ is.

Samejima's (1973) continuous response model, in the parameterization of Wang & Zeng (1998), has
$P(X\ge x\mid\theta)=\Phi\bigl(a(\theta-b)-\tfrac a\alpha\operatorname{logit}x\bigr)$. The
probability of an interval is the difference of this function at its two ends, so the likelihood
of the recorded intervals is exact. The kernel's parameters are $a$, $d=-ab$ and $s=a/\alpha$.

```python
from jax.scipy.stats import norm


@dataclass(frozen=True)
class ContinuousResponseKernel(ThreeParameterKernel):
    n_categories: int
    n_factors: int = 1
    extra: ClassVar[str] = "s"

    def log_prob(self, theta, params):
        z = self.linear_predictor(theta, params)[:, None]
        cuts = jnp.arange(1, self.n_categories) / self.n_categories
        at_least = norm.cdf(z - params[-1] * jnp.log(cuts / (1 - cuts)))
        upper = jnp.concatenate([jnp.ones_like(z), at_least], axis=1)
        lower = jnp.concatenate([at_least, jnp.zeros_like(z)], axis=1)
        return jnp.log(jnp.clip(upper - lower, 1e-300))


@dataclass(frozen=True)
class ContinuousResponse:
    n_categories: int
    name: ClassVar[str] = "CRM"

    @property
    def kernel(self):
        return ContinuousResponseKernel(self.n_categories)

    def default_free(self):
        return (True, True, True)

    def start_values(self, item, rest):
        z = np.log((item + 0.5) / (self.n_categories - item - 0.5))
        s = np.sqrt(2.0) / max(np.std(z), 0.1)
        return np.array([1.0, s * np.mean(z), s])

    def bounds(self):
        return (-np.inf, -np.inf, 1e-3), (np.inf, np.inf, np.inf)


rng = np.random.default_rng(2)
n_intervals = 20
sliders = [f"v{j}" for j in range(1, 7)]
ability = rng.normal(size=1000)
a_true, b_true, alpha_true = np.linspace(1.0, 2.0, 6), np.linspace(-1.0, 1.0, 6), 1.2
z = alpha_true * (ability[:, None] - b_true + rng.normal(size=(1000, 6)) / a_true)
proportions = pd.DataFrame(1 / (1 + np.exp(-z)), columns=sliders)
intervals = np.floor(proportions * n_intervals).clip(upper=n_intervals - 1)

res_crm = fp.fit(fp.Model.uniform(ContinuousResponse(n_intervals), items=sliders), intervals)
crm = res_crm.items
crm_irt = pd.DataFrame({"a": crm["a"], "b": -crm["d"] / crm["a"], "alpha": crm["a"] / crm["s"]})
print(crm_irt.round(3))
print(np.corrcoef(res_crm.score(intervals)["theta"], ability)[0, 1])
```

The beta response model (Noel & Dauvier, 2007) takes $X\mid\theta\sim\mathrm{Beta}(m,n)$ with
$m=\exp\{(a\theta+d+\tau)/2\}$ and $n=\exp\{(-(a\theta+d)+\tau)/2\}$ ($a=1$ in the original
model; $\delta=-d/a$ is the location and $\tau$ the dispersion). The kernel below takes the
probability of an interval proportional to the beta density at its midpoint, an approximation
that improves as $K$ grows.

```python
@dataclass(frozen=True)
class BetaResponseKernel(ThreeParameterKernel):
    n_categories: int
    n_factors: int = 1
    extra: ClassVar[str] = "tau"

    def log_prob(self, theta, params):
        z = self.linear_predictor(theta, params)[:, None]
        m, n = jnp.exp((z + params[-1]) / 2), jnp.exp((-z + params[-1]) / 2)
        x = (jnp.arange(self.n_categories) + 0.5) / self.n_categories
        return jax.nn.log_softmax((m - 1) * jnp.log(x) + (n - 1) * jnp.log1p(-x), axis=1)


@dataclass(frozen=True)
class BetaResponse:
    n_categories: int
    name: ClassVar[str] = "BRM"

    @property
    def kernel(self):
        return BetaResponseKernel(self.n_categories)

    def default_free(self):
        return (True, True, True)

    def start_values(self, item, rest):
        x = (item + 0.5) / self.n_categories
        return np.array([1.0, np.mean(np.log(x / (1 - x))), 1.0])

    def bounds(self):
        return (-np.inf, -np.inf, -np.inf), (np.inf, np.inf, np.inf)


delta_true, tau_true = np.linspace(-1.0, 1.0, 6), np.linspace(0.5, 2.0, 6)
eta = ability[:, None] - delta_true
beta_scores = pd.DataFrame(
    rng.beta(np.exp((eta + tau_true) / 2), np.exp((-eta + tau_true) / 2)), columns=sliders
)
beta_intervals = np.floor(beta_scores * n_intervals).clip(upper=n_intervals - 1)

res_brm = fp.fit(fp.Model.uniform(BetaResponse(n_intervals), items=sliders), beta_intervals)
brm = res_brm.items
print(pd.DataFrame({"a": brm["a"], "delta": -brm["d"] / brm["a"], "tau": brm["tau"]}).round(3))
print(fp.test_information(res_brm, theta).round(3))
```

#### `flexpyirt.items.register_item_model`

```text
register_item_model(cls, *, to_dict=None, from_dict=None) -> cls
```

Register a user-defined item-model class so that `FitResult.to_json()` can save fits that use it
and `FitResult.from_json()` can load them. The model is stored as
`{"type": cls.name, **to_dict(model)}` and rebuilt with `from_dict(fields)`. By default the class
must be a dataclass whose fields are `bool`, `int`, finite `float` or `str`. Registration lasts
for the Python session: register the class again before loading in a new one. Can be used as a
class decorator.

| Argument | Type | Description |
|---|---|---|
| `cls` | type | The item-model class; `cls.name` is the JSON type name |
| `to_dict` | callable, optional | `model -> dict` of JSON values (without `"type"`) |
| `from_dict` | callable, optional | `dict -> model`, the inverse of `to_dict` (pass both or neither) |

**Returns**: `cls`.

**Raises**: `SpecificationError` if `cls.name` is missing or built in, another class is registered
under the same name, only one of `to_dict` / `from_dict` is given, or the default encoding is used
for a class that is not a dataclass. Without registration, `to_json()` raises
`SpecificationError`.

**Example**

```python
from flexpyirt.items import register_item_model

register_item_model(BetaResponse)
restored = fp.FitResult.from_json(res_brm.to_json())
print(restored.items.equals(res_brm.items))
```

---

## Priors

Frozen dataclasses representing priors on the natural parameter scale without a Jacobian term
(as in mirt): the first four for item parameters, `InverseWishartPrior` for the variance of a
latent distribution. Each validates its hyperparameters (`SpecificationError`), exposes
`support`, and provides `log_pdf(x) -> Array`.

### `NormalPrior`

```text
NormalPrior(mean, sd)
```

Normal prior on $(-\infty, \infty)$:
$\log\pi(x) = -\tfrac{1}{2}\log(2\pi) - \log\sigma - \frac{(x-\mu)^2}{2\sigma^2}$
(Mislevy, 1986; mirt `norm`). Requires finite `mean` and positive finite `sd`. Named `NormalPrior`
to avoid clashing with the latent distribution `Normal`.

**Example**

```python
normal_prior = spec.prior(param="d", dist=fp.NormalPrior(0.0, 2.0))
```

### `LogNormalPrior`

```text
LogNormalPrior(mean_log, sd_log)
```

Log-normal prior on $(0, \infty)$ ($\log X \sim N(\mu, s^2)$):
$\log\pi(x) = -\log x - \log s - \tfrac{1}{2}\log(2\pi) - \frac{(\log x - \mu)^2}{2s^2}$
($-\infty$ for $x \le 0$; Mislevy, 1986; mirt `lnorm`). Requires finite `mean_log` and positive
finite `sd_log`. Commonly used for item slopes `a`.

**Example**

```python
res_lognormal = fp.fit(spec.prior(param="a", dist=fp.LogNormalPrior(0.0, 0.5)), data, se=None)
print(res_lognormal.items[["item", "a"]].round(3).head(3))
```

### `BetaPrior`

```text
BetaPrior(a, b)
```

Beta prior on $(0, 1)$:
$\log\pi(x) = (a - 1)\log x + (b - 1)\log(1 - x) - \log B(a, b)$
($-\infty$ outside $(0, 1)$; Swaminathan & Gifford, 1986; mirt `expbeta` log-prior objective on
the natural scale without a logit Jacobian). Requires positive finite `a` and `b`. Commonly used
for 3PL/4PL asymptotes `g` and `u`.

**Example**

```python
beta_prior = fp.Model.uniform(fp.ThreePL(), items=items).prior(param="g", dist=fp.BetaPrior(5, 17))
```

### `LogitNormalPrior`

```text
LogitNormalPrior(mean_logit, sd_logit, *, mode_scale="natural")
```

Logit-normal prior on $(0, 1)$ ($\operatorname{logit} X \sim N(\mu, s^2)$; Aitchison & Shen, 1980):
$\log\pi(x) = -\log x - \log(1 - x) - \log s - \tfrac{1}{2}\log(2\pi) - \frac{(\operatorname{logit} x - \mu)^2}{2s^2}$
($-\infty$ outside $(0, 1)$). The $-\log x - \log(1 - x)$ term belongs to the density of $X$
itself. Requires finite `mean_logit` and positive finite `sd_logit`. Commonly used for 3PL/4PL
asymptotes: `LogitNormalPrior(-1.0986, 0.5)` centers `g` on $1/4$. flexMIRT's
`Guessing : Normal(mean, sd)` and mirt's `PRIOR = (..., g, norm, mean, sd)` are the same
distribution but maximize the posterior over $\operatorname{logit} g$ (without that term), so
their estimates differ slightly ([guide section 11](guide.md#11-priors-and-map-estimation)).

| Argument | Description |
|---|---|
| `mean_logit`, `sd_logit` | Mean and standard deviation of $\operatorname{logit} X$ |
| `mode_scale` | `"natural"` (default): the density above, natural-scale posterior mode. `"logit"`: the term $\log\phi(\operatorname{logit} x; \mu, s)$ without the Jacobian, giving flexMIRT's and mirt's logit-metric posterior mode, log posterior and (delta-method) SEs |

**Example**

```python
logit_prior = fp.Model.uniform(fp.ThreePL(), items=items).prior(
    param="g", dist=fp.LogitNormalPrior(-1.4, 0.5)
)
```

### `InverseWishartPrior`

```text
InverseWishartPrior(df, scale)
InverseWishartPrior.from_mode(covariance, *, weight)
```

Prior on the variance $x = \sigma^2$ of a group's latent distribution, passed as `covariance` to
[`Model.latent_prior`](#modellatent_prior). The inverse-Wishart distribution in one dimension is the inverse
gamma $\mathcal{IG}(\nu_0/2, \Lambda_0/2)$:
$\log\pi(x) = -\tfrac{\nu_0 + 2}{2}\log x - \tfrac{\Lambda_0}{2x} + c$ ($-\infty$ for $x \le 0$), with mode
$\Lambda_0/(\nu_0 + 2)$. `from_mode` takes the mode $V$ and a weight $w$, the number of persons the prior counts
for, and sets $\nu_0 = w - 2$ and $\Lambda_0 = wV$.

| Argument | Description |
|---|---|
| `df`, `scale` | $\nu_0 > 0$ and $\Lambda_0 > 0$ |
| `covariance`, `weight` | For `from_mode`: the mode $V > 0$ of the variance and the weight $w > 2$ |

**Example**

```python
print(fp.InverseWishartPrior.from_mode(1.0, weight=5.0))  # df=3.0, scale=5.0
```

---

## Latent distribution

### `Normal`

```text
Normal(mean=0.0, var=1.0, free_mean=False, free_var=False)
Normal.standard()
Normal.free(*, mean=0.0, var=1.0)
```

Normal distribution $N(\mu,\sigma^2)$, with weights from the density normalized on the quadrature
grid. `mean` and `var` are fixed values, or starting values when estimated.

| Construction | Meaning |
|---|---|
| `Normal.standard()` | $N(0,1)$, nothing estimated |
| `Normal(free_var=True)` | Mean fixed at 0, variance estimated |
| `Normal.free()` | Mean and variance estimated |

`var` must be positive and `mean` finite (`SpecificationError` otherwise). An estimated `var` is
the parameter of the normal distribution before the grid cuts it off
([guide section 13](guide.md#13-choosing-the-quadrature-grid)).

**Example**

```python
print(fp.Normal.standard())
print(fp.Normal.free())
print(fp.Normal(mean=0.0, var=1.0, free_var=True))
```

### `EmpiricalHistogram`

```text
EmpiricalHistogram(*, min_weight=1e-10)
```

Empirical histogram (Woods, 2007): free weights $w_q \ge$ `min_weight` on the quadrature nodes,
summing to 1, estimated at every EM iteration ([guide section 8](guide.md#8-latent-distributions-and-identification)).
Unless fixed items set the scale (FIPC), the reference group's histogram is constrained to mean 0
and variance 1 (mean only for Rasch/PCM). With multiple groups every group must use EH. The
weights count as parameters in `n_params` ($Q-3$ for a standardized reference group, $Q-2$ for
Rasch/PCM, $Q-1$ under FIPC and for each focal group). Standard errors are conditional on the
fitted histogram. Unidimensional models only.

| Argument | Description |
|---|---|
| `min_weight` | Floor on every node's weight; must be in $(0, 1)$ and below $1/Q$ for the grid used |

**Raises**: `SpecificationError` for an invalid `min_weight`, for mixing `EmpiricalHistogram` and
`Normal` across groups, or for a multidimensional model; `IdentificationError` when intercepts are
fixed but no nonzero slope is (a variance-only constraint is not supported).

**Example**

```python
res_eh = fp.fit(spec.with_latent(fp.EmpiricalHistogram()), data, se=None)
print(res_eh.latent.round(3))
print(res_eh.latent_weights.head())
```

### `DavidianCurve`

```text
DavidianCurve(degree, *, mean=0.0, var=1.0, free_mean=False, free_var=False)
DavidianCurve.free(degree, *, mean=0.0, var=1.0)
```

Seminonparametric Davidian-curve latent density of polynomial degree `degree` in `1..10`
(Zhang & Davidian, 2001; Woods & Lin, 2009; [guide section 8](guide.md#davidian-curves)).
Evaluates $h_k(z;\boldsymbol\phi) = P_k(z;\boldsymbol\phi)^2\varphi(z)$ in normalized probabilists'
Hermite polynomials with unit-sphere coefficients parameterized by $k$ angles
`phi_1`…`phi_k` ($\boldsymbol\phi = \mathbf 0$ reproduces $N(\mu,\sigma^2)$ non-singularly),
analytically standardized by the exact continuous moments of $h_k$ so the continuous mean and
variance equal `mean` and `var` for every $\boldsymbol\phi$. Quadrature weights are normalized on
the grid, keeping EM monotone (non-decreasing) and Oakes / Hessian standard errors exact for all
free item and latent parameters. Unidimensional models, with one group or several (every group
`DavidianCurve` of the same `degree`, each with its own shape). The Fisher information
is singular at $\boldsymbol\phi = \mathbf 0$ in `phi_1`, `phi_2` (in `phi_1` for `degree=1`), so
near-normal traits give unreliable angle standard errors, a non-standard likelihood-ratio test
against `Normal` (use AIC / BIC), and possibly several local maxima
([guide section 8](guide.md#davidian-curves)).

| Argument | Description |
|---|---|
| `degree` | Integer polynomial degree $k \in \{1,\dots,10\}$ (number of angle parameters `phi_1`…`phi_k`) |
| `mean`, `var` | Value (or starting value when free) of the continuous mean and positive variance |
| `free_mean`, `free_var` | Whether `mean` / `var` is estimated (same identification rules as `Normal`) |

**Raises**: `SpecificationError` for an invalid `degree`, `mean`, `var`, or flags, when used with
`Model.with_factors()`, or when `Model.with_groups()` mixes it with another family or degree;
`IdentificationError` when `free_mean` or `free_var` lacks fixed intercepts or slopes.

**Example**

```python
res_dc = fp.fit(spec.with_latent(fp.DavidianCurve(2)), data, se=None)
print(res_dc.latent.round(3))
```

### `NormalMixture`

```text
NormalMixture(n_components, *, mean=0.0, var=1.0, free_mean=False, free_var=False,
              means=None, variances=None, weights=None)
NormalMixture.free(n_components, *, mean=0.0, var=1.0, means=None, variances=None, weights=None)
```

Finite normal-mixture latent density with $k$ = `n_components` in `2..10` components and one
common set of item parameters (Mislevy, 1984; [guide section 8](guide.md#normal-mixtures)). The
shape uses mirt's `dentype = "mixture-k"` class parameterization: raw component 1 is $N(0,1)$ and
components $c \ge 2$ have raw means `rmean_c`, raw variances `rvar_c` and logits
`logit_c` $=\log(\pi_c/\pi_1)$. The mixture is analytically standardized by its exact moments so
its continuous mean and variance equal `mean` and `var` for every shape; each component is
normalized on the grid and then mixed. `FitResult.latent` reports the standardized components
`pi_c`, `mean_c`, `var_c` with delta-method SEs. Oakes / Hessian standard errors cover item and
latent parameters. Unidimensional models, with one group or several (every group `NormalMixture`
with the same `n_components`, each with its own shape); equispaced or Gauss–Hermite
grids. Components are exchangeable (label switching) and the likelihood can have several local
maxima: refit from a few starting shapes and keep the highest `loglik`. `score(method="MAP")` and
`m2()` raise `SpecificationError`; `item_fit()` integrates over each group's fitted mixture.

| Argument | Description |
|---|---|
| `n_components` | Integer number of components $k \in \{2,\dots,10\}$ |
| `mean`, `var` | Value (or starting value when free) of the continuous mixture mean and positive variance |
| `free_mean`, `free_var` | Whether `mean` / `var` is estimated (same identification rules as `Normal`) |
| `means`, `variances`, `weights` | Optional length-$k$ starting shape (component means, positive variances, positive weights summing to 1) in any affine scale; defaults `(0, 1.5, -1.5, 3, -3, ...)`, all `1`, and `1/k` |

**Raises**: `SpecificationError` for an invalid `n_components`, `mean`, `var`, flags or starting
shape, when used with `Model.with_factors()`, or when `Model.with_groups()` mixes it with another
family or number of components; `IdentificationError` when `free_mean` or `free_var` lacks fixed
intercepts or slopes.

**Example**

```python
mixture = fp.NormalMixture(2, means=[-1.0, 1.0], variances=[0.5, 0.5], weights=[0.4, 0.6])
data_mix = fp.simulate_responses(
    spec.with_latent(mixture), parameters=bank, n_obs=2000, key=jax.random.key(8)
).responses
res_mix = fp.fit(spec.with_latent(fp.NormalMixture(2)), data_mix, se=None)
print(res_mix.latent.filter(regex="^(pi|mean|var)_").round(3))
```

---

## Testlet copulas

The copula families for [`Model.with_copula`](#modelwith_copula), in the module `flexpyirt.copulas`
(`from flexpyirt.copulas import Frank`). Each is a frozen dataclass without arguments and has one
dependence parameter $\delta$ per testlet. The arguments $u_j$ are the cumulative category
probabilities of the $m$ items. The formulas and their use are in [Theory, section
21](theory.md#21-copula-models).

### `Frank`

```text
Frank()
```

$C(u;\delta)=-\frac1\delta\log\Big(1+\frac{\prod_j(e^{-\delta u_j}-1)}{(e^{-\delta}-1)^{m-1}}\Big)$ (Frank, 1979). Symmetric; independence as $\delta\to0$. sirt's `"frank"`.
`name` `frank`, bounds $[0.0001, 50]$, starting value 1.0, Kendall's $\tau$
$1-\frac4\delta\{1-D_1(\delta)\}$ with $D_1$ the Debye function.

### `CookJohnson`

```text
CookJohnson()
```

$C(u;\delta)=\big(\sum_ju_j^{-\delta}-m+1\big)^{-1/\delta}$ (Cook & Johnson, 1981). The Clayton copula: stronger dependence where the cumulative probabilities are small; independence as $\delta\to0$. sirt's `"cook.johnson"`.
`name` `cook_johnson`, bounds $[0.0001, 25]$, starting value 0.5, Kendall's $\tau$
$\delta/(\delta+2)$.

### `BoundaryMixture`

```text
BoundaryMixture()
```

$C(u;\delta)=(1-\delta)\prod_ju_j+\delta\min_ju_j$ (Braeken, 2011). Mixture of independence ($\delta=0$) and perfect positive dependence ($\delta=1$). sirt's `"bound.mixt"`.
`name` `boundary_mixture`, bounds $[0, 1]$, starting value 0.3, Kendall's $\tau$
$\delta(\delta+2)/3$.

### `GumbelHougaard`

```text
GumbelHougaard()
```

$C(u;\delta)=\exp\{-(\sum_j(-\log u_j)^\delta)^{1/\delta}\}$ (Nelsen, 2006). Stronger dependence where the cumulative probabilities are near 1; independence at $\delta=1$. Not in sirt.
`name` `gumbel_hougaard`, bounds $[1, 50]$, starting value 1.5, Kendall's $\tau$ $1-1/\delta$.

### `Copula`

The protocol that the families satisfy.

| Member | Description |
|---|---|
| `name` | Name in the `copula` column, the parameter table and JSON |
| `lower`, `upper`, `start` | Default bounds and starting value of `delta` |
| `cdf(u, delta)` | The copula $C(u_1,\dots,u_m;\delta)$ for `u` of shape `(..., m)` |
| `kendall_tau(delta)` | Kendall's $\tau$ of the bivariate copula with continuous margins |

`COPULA_FAMILIES` is the dictionary of the four families by `name`. `MIN_ARGUMENT` (`1e-10`) is the
smallest argument that `cdf` uses: smaller ones are replaced by it.

**Example**

```python
from flexpyirt.copulas import COPULA_FAMILIES

u = jax.numpy.array([0.3, 0.6])
for name, family in COPULA_FAMILIES.items():
    print(name, float(family.cdf(u, family.start)), float(family.kendall_tau(family.start)))
```

---

## Plausible values

### `pool_plausible_values`

```text
pool_plausible_values(estimates, variances, *, df_complete=None, names=None) -> PooledEstimate
```

Combine an analysis repeated on $M$ sets of plausible values (or multiple imputations) by
Rubin's rules (Rubin, 1987): $\bar Q=\frac1M\sum_m\hat Q_m$, $\bar U=\frac1M\sum_mU_m$,
$B=\frac1{M-1}\sum_m(\hat Q_m-\bar Q)(\hat Q_m-\bar Q)^\top$ and the total variance
$T=\bar U+(1+1/M)B$. The reference distribution is $t_\nu$ with $\nu=(M-1)/\lambda^2$,
$\lambda=(1+1/M)B_{kk}/T_{kk}$, or with `df_complete` the small-sample degrees of freedom of
Barnard and Rubin (1999). Same results as R `mitools::MIcombine()` and `mice::pool.scalar()`.

| Parameter | Type | Description |
|---|---|---|
| `estimates` | array-like `(M,)` / `(M, K)`, DataFrame, or list of Series | One row per data set, one column per quantity (DataFrame columns or Series labels name them) |
| `variances` | array-like `(M,)` / `(M, K)` / `(M, K, K)` | Sampling variances (squared SEs) of the estimates, or their covariance matrices |
| `df_complete` | float, optional | Degrees of freedom of the analysis on complete data (e.g. $n-k$ of a regression); `None` means infinite (Rubin's large-sample rule) |
| `names` | sequence of str, optional | Names of the quantities (default: DataFrame columns, else `q1`…`qK`) |

**Returns**: [`PooledEstimate`](#pooledestimate)

**Raises**: `SpecificationError` (fewer than two data sets, mismatched shapes, non-finite values,
negative variances, non-symmetric covariance matrices, `df_complete <= 0`).

**Example**

```python
draws = res_lr.score(data_lr, method="PV", key=jax.random.key(9), n_draws=5, covariates=covariates)
girls = (covariates["girl"] == 1).to_numpy()
means = [draws.loc[girls, column].mean() for column in draws]
sampling_variances = [draws.loc[girls, column].var() / girls.sum() for column in draws]
pooled = fp.pool_plausible_values(means, sampling_variances, names=["mean_girls"])
print(pooled.summary())
print(pooled.estimate, pooled.se)
```

### `PooledEstimate`

| Attribute | Type | Description |
|---|---|---|
| `names` | tuple of str | Names of the $K$ quantities |
| `n_imputations` | int | $M$ |
| `estimate` | ndarray `(K,)` | $\bar Q$ |
| `within`, `between`, `total` | ndarray `(K, K)` | $\bar U$, $B$ and $T$ |
| `se` | ndarray `(K,)` | $\sqrt{T_{kk}}$ |
| `df` | ndarray `(K,)` | Degrees of freedom $\nu$ (`inf` when $B_{kk}=0$ without `df_complete`) |
| `relative_increase` | ndarray `(K,)` | Relative increase in variance $r=(1+1/M)B_{kk}/\bar U_{kk}$ |
| `fraction_missing` | ndarray `(K,)` | Fraction of missing information $(r+2/(\nu+3))/(r+1)$ |

`summary(*, level=0.95)` returns a DataFrame indexed by quantity with `estimate`, `se`, `df`, `t`,
`p_value` (two-sided), `ci_lower`, `ci_upper`, `within`, `between`, `relative_increase` and
`fraction_missing`.

## Differential item functioning (DIF)

Unidimensional multiple-group models ([guide section 9](guide.md#differential-item-functioning-dif)).
Signs are focal minus reference; every test is an omnibus test across all groups.

### `dif_screen`

```text
dif_screen(spec, data, *, group, items=None, anchor_items=None, strategy="all_others",
           test="likelihood_ratio", params=None, p_adjust="BH", alpha=0.05, max_iter=10,
           method=None, quadrature=None, se=None, item_names=None,
           progress=True) -> DIFScreenResult
```

Screens every item for DIF and purifies the anchor set. The models are built from `spec` (its
`equal_across_groups()` calls are replaced): untested items and parameters outside `params` are
equal across groups; the `params` of a tested item are equal or free according to the procedure.
With $F$ the set of free tested items, item $i$ is tested by comparing $F\cup\{i\}$ with
$F\setminus\{i\}$ (likelihood ratio, or the Wald statistic of the fit of $F\cup\{i\}$). Each
round adjusts the latest $p$ of every tested item and flags adjusted $p<$ `alpha`.

| `strategy` | Procedure | mirt `DIF(scheme = )` |
|---|---|---|
| `"all_others"` | One round with every tested item constrained: each item is tested with all others as anchors | `"drop"` from the fully invariant model |
| `"sequential_free"` | Round 1 as `"all_others"`; then the flagged items are freed and the unflagged ones retested, until the flags repeat | `"drop_sequential"` |
| `"sequential_constrain"` | Starts from the anchors (needs `anchor_items`) with every tested item free; then the unflagged items are constrained and the flagged ones retested, until the flags repeat | `"add_sequential"` |

| Argument | Description |
|---|---|
| `spec` | Unidimensional multiple-group `Model` (focal latent distributions usually `Normal.free()`); no priors, no `equal_across_items()` |
| `data`, `group` | Responses and group labels |
| `items` | Items to test (default: every item not in `anchor_items`) |
| `anchor_items` | Items always equal across groups and not tested (items in neither argument are anchors too) |
| `strategy` | See the table above |
| `test` | `"likelihood_ratio"` (two fits per test, cached) or `"wald"` (one fit with standard errors per test; with `"sequential_constrain"` one fit per round) |
| `params` | Internal parameters tested (default: all); names an item does not have are ignored for it |
| `p_adjust` | `"BH"` (default), `"holm"` or `"none"`, over the tested items |
| `alpha` | Flag when adjusted $p<$ `alpha` (mirt's numeric `seq_stat`) |
| `max_iter` | Maximum rounds of the sequential strategies (mirt's `max_run` minus 1) |
| `method`, `quadrature` | Settings of every fit |
| `se` | Standard errors of the final fit (and of the Wald fits; `"oakes"` when `None`) |
| `item_names` | Column names when `data` is an array |
| `progress` | Show the round and the fit that is running on standard error (default `True`) |

**Returns**: [`DIFScreenResult`](#difscreenresult).

**Raises**: `SpecificationError` for a single-group or multidimensional
model, priors, equality constraints across items, unknown or overlapping items, an item without
any of `params`, no anchor item with `"sequential_constrain"`, or invalid options;
`IdentificationError` if a model of the procedure is not identified (e.g. every item flagged).

**Warns**: `ConvergenceWarning` if a sequential strategy has not repeated its flags after
`max_iter` rounds.

**Example**

```python
screen = fp.dif_screen(mg_spec, data_mg, group=group, strategy="sequential_free")
print(screen.table.round(3))
print(screen.flagged_items, screen.anchor_items)
```

### `DIFScreenResult`

Frozen dataclass returned by `dif_screen()`.

| Attribute | Type | Description |
|---|---|---|
| `table` | DataFrame | One row per tested item: `item`, `x2`, `df`, `p`, `adj_p`, `flagged`, `converged`. `"all_others"`: the tests of the only round. Sequential strategies: each item tested against the final anchors (free versus constrained, every other item as in the final model; for flagged items this is mirt's final output). `adj_p` is adjusted over the table; `flagged` is the decision of the procedure |
| `flagged_items`, `anchor_items` | list[str] | Flagged items; every other item (equal across groups in the final model) |
| `history` | DataFrame | One row per round and tested item: `round`, `item`, `retested`, `x2`, `df`, `p`, `adj_p`, `flagged` (items not retested carry their latest statistic) |
| `fit` | `FitResult` | The final model, with the flagged items' tested parameters free across groups |
| `strategy`, `test` | str | The options used |
| `n_rounds`, `converged` | int, bool | Rounds of tests; whether the flags repeated |

### `dif_effect_sizes`

```text
dif_effect_sizes(result, *, data=None, group=None, focal=None, items=None, density="focal",
                 item_names=None) -> DataFrame
```

Effect sizes of a fitted unidimensional multiple-group model (a `FitResult` or a
`DIFScreenResult`, whose `fit` is used), each focal group against the reference group (the
first). With $D_j(\theta)=E_{fj}(\theta)-E_{rj}(\theta)$ the difference of expected item scores and
$w_q$ the fitted latent weights of the focal (or reference) group on the fitted grid:

| Column | Definition | mirt |
|---|---|---|
| `signed_difference` | $\sum_qw_qD_j(\theta_q)$ (Chalmers, 2018) | `DRF(DIF = TRUE, best_fitting = TRUE)` `sDIF` |
| `unsigned_difference` | $\sum_qw_q\lvert D_j(\theta_q)\rvert$ | `uDIF` |
| `expected_score_standardized_difference` (with `data`) | Cohen's $d$ of $E_{fj}(\hat\theta_i)$ and $E_{rj}(\hat\theta_i)$ at the EAP scores of the focal respondents (Meade, 2010) | `empirical_ES()` `ESSD` |
| `rmsd_reference`, `rmsd_focal` (with `data`) | $\big(\sum_qw_{gq}(\hat E_{gj}(\theta_q)-E_{gj}(\theta_q))^2\big)^{1/2}$ with the posterior expected item score $\hat E_{gj}$ of the group's data (expected-score RMSD; Köhler, Robitzsch & Hartig, 2020) | `RMSD_DIF(probfun = FALSE)` |

The RMSD measures how well each group's parameters fit that group, so use it on items whose
parameters are equal across groups (an invariant fit). After the item rows, one row per focal
group with `level="test"` and `item="test"` uses the expected score summed over `items`: signed /
unsigned DTF (`DRF(DIF = FALSE)`) and the expected test score standardized difference (`ETSSD`;
RMSD is NaN).

| Argument | Description |
|---|---|
| `result` | `FitResult` or `DIFScreenResult` |
| `data`, `group` | Responses and group labels of the fit (adds the data-based columns) |
| `focal` | Focal group(s) (default: every group but the first) |
| `items` | Items (default: all); the test row sums over them |
| `density` | `"focal"` (default) or `"reference"`: the latent density weighting the differences |
| `item_names` | Column names when `data` is an array |

**Returns**: `DataFrame` with `group` (focal group), `level` (`"item"` / `"test"`), `item`,
`signed_difference`, `unsigned_difference` and, with `data`,
`expected_score_standardized_difference`, `rmsd_reference`, `rmsd_focal`.

**Raises**: `SpecificationError` for a single-group, multidimensional or (with
`data`) weighted fit, `data` with a fit that has testlet copulas, unknown groups or items, the reference group as focal, or `data` without
`group`.

**Example**

```python
print(fp.dif_effect_sizes(screen, data=data_mg, group=group).round(3))
```

## Projective IRT

### `project`

```text
project(result, data, *, method="MML", factor=None, item_names=None, weights=None,
        se="oakes") -> FitResult
```

Project a multidimensional model onto one of its factors ([guide](guide.md#projective-irt)):
integrate the other factors out of every item's response function,
$\bar P_j(y\mid\theta_f)=\int P_j(y\mid\theta_f,\boldsymbol\theta_{-f})\,g(\boldsymbol\theta_{-f}\mid\theta_f)\,d\boldsymbol\theta_{-f}$
(Ip, 2010), and approximate it by a unidimensional item of the same family. Validated against
mirt's `pirt()` for bifactor 2PL and GRM models (every method, estimates and standard errors).
The asymptotes `g` and `u` of 3PL / 4PL items are carried over from the parent (fixed).

| Argument | Type | Description |
|---|---|---|
| `result` | `FitResult` | Single-group multidimensional fit with a `Normal` latent distribution and items with a free slope (not Rasch or PCM): bifactor, two-tier or confirmatory (`with_factors()`). The closed forms take 2PL, 3PL, 4PL and GRM items only; `"MML"` also GPCM, nominal and user-defined items |
| `data` | DataFrame / array-like | The responses `result` was fitted to |
| `method` | `"MML"` / `"logistic_kernel"` / `"normal_ogive"` | `"MML"` (default; Chalmers, Falk & Reise, 2026; mirt `estimator = "MML"`): fit each item once to the parent's expected table summed over the other factors. `"logistic_kernel"` (Ip, 2010; mirt `"LKA"`) and `"normal_ogive"` (Stucky, Thissen & Edelen, 2013; mirt `"FA"`): closed forms $a^*=s\,\mathbf a^\top\boldsymbol\Phi_{\cdot f}$, $d^*_k=s\,d_k$, $s=(1+c^2v)^{-1/2}$ with $c=16\sqrt3/(15\pi)$ or $1/1.702$ and $v$ the variance of the other factors' part given $\theta_f$ |
| `factor` | str, optional | Factor to project onto (mirt `project`); default the first (the general factor of a bifactor model). A primary factor of a bifactor or two-tier model, any factor of a confirmatory model; its mean must be 0 and its variance 1 |
| `item_names` | list[str], optional | Column names when `data` is an array |
| `weights` | array-like, optional | The sampling weights the parent was fitted with (required for a weighted parent, rejected otherwise; they must match the parent's). The weighted E-step supplies the marginal table, so `"MML"` maximizes the weighted objective (standard errors valid for frequency weights; a `FlexpyirtWarning` says so, as in `fit()`), and `loglik` is weighted |
| `se` | `"oakes"` / `"complete"` / `"hessian"` / `None` | `"MML"`: inverse of Oakes' identity with the cross term from the projected model (default, mirt's `pirt()` default), of the information with the expected table held fixed (`"complete"`), or of the projected model's observed information (`"hessian"`, mirt `"Richardson"`). Closed forms: any value but `None` is the delta method on the parent's covariance (none if the parent has none). `None` skips it |

**Returns**: a unidimensional [`FitResult`](#fitresult) with $N(0,1)$ on the parent's
one-dimensional grid, usable for scoring, information, plots and JSON. Every parameter is free or
fixed as in a default unidimensional model, also when the parent fixed it. `loglik` is the projected model's marginal
log-likelihood of `data` (not maximized). `se_method` is `"projection_oakes"`,
`"projection_complete"`, `"projection_hessian"` or `"projection_delta"`, or `None` when no standard errors
are computed (`se=None`, or a closed form whose parent has no covariance matrix); `n_iter` is 0 and `history` is empty. Priors are dropped.

**Raises**: `SpecificationError` (unidimensional,
multiple-group or non-`Normal` parent; a parent with testlet copulas; a rotated exploratory fit; weights that do not match the parent's; a specific factor
or unknown factor; a target factor without mean 0 and variance 1; an item with a fixed slope;
item models other than 2PL, 3PL, 4PL and GRM for the closed forms; unknown `method` or `se`).

**Warns**: `ConvergenceWarning` if the `"MML"` Newton iterations do not converge.

**Example**

```python
projected = fp.project(res_bf, data_bf)
print(projected.items[["item", "a", "d"]].round(3))
print(projected.score(data_bf).head().round(3))
```

## Scale linking

### `link`

```text
link(source, target, *, items=None, method="stocking_lord", symmetric=False,
     transformation="diagonal", nodes=None, weights=None, source_group=None,
     target_group=None, tol=1e-10, max_iter=200, loss="squared", power=1.0,
     smoothing=1e-3, huber_scale=0.03, item_weights=None) -> LinkResult
```

Link a separately calibrated `source` (new) scale onto `target` (base) via common
items by finding linear constants $(A, B)$ ($A > 0$) for $\theta^* = A\theta + B$
([guide section 15](guide.md#15-scale-linking), [Theory](theory.md)). Validated against R for
2PL, 3PL, 4PL, GRM, GPCM, nominal, mixed 2PL + GPCM and mixed 2PL + nominal common items; Rasch
and PCM share these kernels and are covered by unit tests only. Two confirmatory models with the
same number of factors $D > 1$ (`Model.with_factors`; factors matched by position) are linked by
$\boldsymbol\theta^* = \mathbf A\boldsymbol\theta + \boldsymbol\beta$ with the same criteria on
the product grid (validated against R for two- and three-factor 2PL and two-factor GRM models).
Derivatives for Newton optimization and delta-method standard
errors (Ogasawara, 2001) come from JAX automatic differentiation. SEs assume independent
calibrations (the joint covariance is used when one multiple-group fit is both `source` and
`target`), hold the quadrature weights fixed, and are not reported without convergence. They are
also not reported (NaN) for a rotated exploratory fit ([`FitResult.rotate`](#fitresultrotate)),
whose `vcov` leaves out the slopes; link the unrotated fits to get them.

| Argument | Type | Description |
|---|---|---|
| `source` | `FitResult` | Fitted model on the source (new) scale |
| `target` | `FitResult` | Fitted model on the target (base) scale, with the same number of factors |
| `items` | iterable[str] / Mapping[str, str], optional | Common items (default `None`: all items sharing the same name). Pass `{source_item: target_item}` when names differ. Common pairs must share the same kernel and category count |
| `method` | `"stocking_lord"` / `"haebara"` / `"precision_weighted"` | Criterion: Stocking & Lord (1983) squared TCC difference (default) or Haebara (1980) squared category-curve differences (polytomous forms: Kim & Lee, 2006). `"precision_weighted"` (van der Linden & Barrett, 2016; Barrett & van der Linden, 2019) compares no curves. Each common item gives $u_j=a_j^{\text{src}}/a_j^{\text{tgt}}$ and $v_j=b_j^{\text{tgt}}-u_jb_j^{\text{src}}$, and $(A, B)$ are their means weighted by $1/\mathrm{SE}^2$ (delta method on the fits' `vcov`). A graded or generalized partial credit item gives one $v_{jk}$ per category boundary or step, combined within the item by generalized least squares ($\hat\Sigma_j^{-1}\mathbf 1$). It needs dichotomous, graded (GRM) or generalized partial credit (GPCM, PCM) common items, one factor and fits with standard errors; `symmetric`, `nodes`, `weights`, `tol` and `max_iter` do not apply. Its SEs use the full covariance of the common-item estimates with the weights held fixed |
| `symmetric` | bool | If `True`, add the reverse-direction squared difference (Kim & Lee, 2006); default `False` |
| `transformation` | `"diagonal"` / `"orthogonal"` / `"oblique"` | Family of $\mathbf A$ for $D > 1$ factors (no effect for one factor): `"diagonal"` (default) $\operatorname{diag}(A_m)$, $A_m > 0$, the transformation between two calibrations of the same confirmatory structure; `"orthogonal"` a dilation times a rotation, $k\,\mathbf R$ (Li & Lissitz, 2000); `"oblique"` any matrix with $\det\mathbf A > 0$ (Oshima, Davey & Lee, 2000). Reflections are excluded |
| `nodes` | array-like, optional | Quadrature nodes $\theta_q$, 1-D, or of shape `(Q, D)` for $D > 1$ factors (default: target group's fitted grid, and source group's grid for the reverse direction when `symmetric=True`) |
| `weights` | 1-D array-like, optional | Non-negative weights normalized to sum to 1 (default: fitted latent distribution weights, or uniform when `nodes` is given without `weights`) |
| `source_group`, `target_group` | str, optional | Group name when `source` or `target` is a multiple-group `FitResult` |
| `tol` | float | Convergence tolerance on $\|\nabla F(A, B)\|_\infty$ (default `1e-10`) |
| `max_iter` | int | Maximum Newton iterations (default `200`; per stage for a robust loss) |
| `loss` | `"squared"` / `"power"` / `"pseudo_huber"` | Loss applied to each category-curve difference $d$ of the Haebara criterion ([robust Haebara linking](guide.md#robust-haebara-linking)). `"squared"` (default) is $d^2$; `"power"` is $(d^2+\varepsilon)^{p/2}$; `"pseudo_huber"` is $2\delta^2(\sqrt{1+(d/\delta)^2}-1)$. A robust loss needs `method="haebara"` |
| `power` | float | $p\in(0,2]$ of `loss="power"` (default `1.0`) |
| `smoothing` | float | $\varepsilon>0$ of `loss="power"` (default `1e-3`) |
| `huber_scale` | float | $\delta>0$ of `loss="pseudo_huber"` (default `0.03`) |
| `item_weights` | Mapping[str, float], optional | Weights $\omega_j\ge0$ of the common items (source names) in the Haebara criterion, with any `loss` and any number of factors; an item that is not named has weight 1 and weight 0 leaves an item out. Needs `method="haebara"`. A common factor of the weights changes `criterion`, not the link; `tol` and `grad_norm` refer to the criterion divided by its largest weight. The standard errors take the weights as known |

**Returns**: [`LinkResult`](#linkresult)

**Raises**: `SpecificationError` (non-`FitResult` input,
different numbers of factors, bifactor or two-tier input, a user-defined item model, multiple-group input without selecting a group, no common items,
mismatched item kernels/categories on common items, invalid options/nodes/weights, `item_weights` with another method than `"haebara"`, naming an item that is not common, negative or all zero; for
`"precision_weighted"` also a nominal or other unsupported common item, a fit without `vcov`, a mix of
common items whose slopes are fixed in both fits with ones that are estimated, or $A\le0$).

**Warns**: `ConvergenceWarning` if `max_iter` is reached before `grad_norm <= tol`;
`FlexpyirtWarning` if the standard errors are left out because a fit is rotated, or if the
covariance matrix of a common item is unusable because its calibration has diverged. The warning
names the items; the constants and standard errors are returned as computed, but the standard errors
cannot be trusted (see [Diverged common items](guide.md#diverged-common-items)). Also
`FlexpyirtWarning` if a fit's whole covariance matrix is not finite, if the solver converged but
the standard errors cannot be computed, or if the standard error of $A$ exceeds $A$ (one factor).
Without convergence, a `FlexpyirtWarning` names the common items whose slope the calibration does
not determine (one factor).

**Example**

```python
form_x = fp.fit(spec, data_mg[group == "ref"])
form_y = fp.fit(spec, data_mg[group == "focal"])

linked = fp.link(form_y, form_x)
print(linked.summary())
print(linked.A, linked.B, linked.A_se, linked.B_se)
print(linked.items.round(3).head())
print(linked.transform_theta(np.array([-1.0, 0.0, 1.0])))
```

### `LinkResult`

Returned by `link()`, `link_chain()`, `LinkResult.inverse()` and (in `MultipleLinkResult.links`) `link_multiple()`. Immutable.

| Attribute / method | Type | Description |
|---|---|---|
| `A`, `B` | float / ndarray | Linear linking constants ($\theta^* = A\theta + B$, $A > 0$). For $D > 1$ factors, the `(D, D)` matrix $\mathbf A$ and the `(D,)` vector $\boldsymbol\beta$ |
| `A_se`, `B_se` | float / ndarray | Delta-method standard errors from the implicit function theorem (Ogasawara, 2001), or NaN when unavailable; same shapes as `A`, `B` (0 for the structural zeros of a diagonal $\mathbf A$) |
| `vcov` | ndarray / None | Asymptotic covariance matrix of `(A, B)`, `(2, 2)`; for $D > 1$ factors the `(D*D + D, D*D + D)` covariance of `(A.ravel(), B)`, of rank at most the number of free transformation parameters. `None` when `se=None` on a side with free common-item parameters, all common parameters are fixed, a fit is a rotated exploratory one, the link did not converge, or $H_{cc}$ is not positive definite |
| `criterion` | float | Minimized criterion value at `(A, B)` (NaN for `"precision_weighted"` and the moment methods of `link_multiple()`) |
| `method` | `"stocking_lord"` / `"haebara"` / `"precision_weighted"` / `"mean_mean"` / `"mean_geometric_mean"` / `"likelihood"` / `"independent_likelihood"` / `"joint_haebara"` | Method used (the last five only from `link_multiple()`) |
| `symmetric` | bool | Whether the symmetric criterion was minimized |
| `transformation` | `"diagonal"` / `"orthogonal"` / `"oblique"` | Family of $\mathbf A$ (always `"diagonal"` for one factor) |
| `converged` | bool | Whether `grad_norm <= tol` was met |
| `n_iter` | int | Number of Newton iterations taken |
| `grad_norm` | float | $\|\nabla F(A, B)\|_\infty$ at `(A, B)` |
| `loss` | `"squared"` / `"power"` / `"pseudo_huber"` | Loss of the Haebara criterion (`"haebara"`, or `"joint_haebara"` of `link_multiple()`; `"squared"` for every other method) |
| `loss_parameters` | dict | `{"power": p, "smoothing": eps}` or `{"huber_scale": delta}`; empty for `"squared"` |
| `item_weights` | dict | Weight of every common item (empty when none were given: 1 each) |
| `common_items` | tuple[str, ...] | Source item names used as common items (empty after `inverse()`) |
| `item_constants` | DataFrame / None | For `method="precision_weighted"` only: one row per location estimate (one per dichotomous item, one per category boundary or step of a graded or GPCM item), with `item`, `location` ($k$), the item's constant `u` and the location's `v`, their standard errors `u_se` and `v_se`, and the shares `u_weight` and `v_weight` of the precision weights. `v_weight` sums to 1 over the rows and `u_weight` over the items (the `u` columns repeat on an item's rows); a `v_weight` can be negative within a strongly correlated item. `None` for the other methods and after `inverse()` |
| `items` | DataFrame | All source items transformed onto the target scale (`item`, `model`, `common`, internal slope–intercept parameters and display IRT thresholds `b` / `bk`); directly usable with `Model.fix_from()` |
| `transform_theta(theta)` | scalar / ndarray / Series / DataFrame | Transform source-scale ability scores via $\theta^* = A\theta + B$ (`theta` and all `pv1..` columns of a scoring DataFrame; `se` $\mapsto A\,\mathrm{se}$, excluding linking error). For $D > 1$ factors: the `theta_<factor>` / `pv<m>_<factor>` columns or an array whose last axis has length $D$; `se_<factor>` is rescaled under a diagonal $\mathbf A$ and NaN otherwise |
| `inverse()` | `LinkResult` | The exact inverse link, target scale to source scale: $(1/A,\,-B/A)$ with delta-method SEs from the same derivatives; `items` are the target's items on the source scale. For $D > 1$ factors, $(\mathbf A^{-1},\,-\mathbf A^{-1}\boldsymbol\beta)$. Unlike `link(target, source)`, no new criterion is minimized |
| `summary(*, digits=4)` | str | Readable plain-text summary (Jupyter displays HTML via `_repr_html_()`) |

### `link_chain`

```text
link_chain(links) -> LinkResult
```

Compose consecutive links $\theta_{k+1}=A_k\theta_k+B_k$ (each from `link(fit_k,
fit_{k+1})`, the target fit and group of one being the source of the next) into one link from
the first form to the last: $A=\prod_kA_k$, $B=A_K(\cdots(A_2B_1+B_2)\cdots)+B_K$ (Kolen &
Brennan, 2014, §6.4). Standard errors are by the delta method over every form's item parameters:
a middle form enters two links, and its covariance matrix makes the links correlated (Battauz,
2013; as `equateIRT::chainec()`). The result is a `LinkResult` usable with `irt_equate()` and
`transform_theta()`; its `criterion` is NaN, `converged` is true only if every link converged,
`n_iter` is the sum and `grad_norm` the largest over the links, `method`, `symmetric`, `loss`,
`item_weights` and `common_items` are the first link's,
and `items` are the first form's items on the last form's scale. Validated against equateIRT
`chainec()`. Links of confirmatory multidimensional models (all with the same number of factors)
compose as $\mathbf A=\mathbf A_K\cdots\mathbf A_1$, $\boldsymbol\beta=\mathbf A_K(\cdots(\mathbf
A_2\boldsymbol\beta_1+\boldsymbol\beta_2)\cdots)+\boldsymbol\beta_K$; the chain keeps the links'
`transformation` when they share it and is `"oblique"` otherwise. Their standard errors are
checked against numerical derivatives of the whole computation (no R implementation to compare
with).

**Raises**: `SpecificationError` (fewer than two links, a link that is not a result of `link()`,
links with different numbers of factors, or links that do not connect).

**Example**

```python
chain = fp.link_chain([fp.link(form_y, form_x), fp.link(form_x, res)])
print(chain.A, chain.B)
```

### `link_multiple`

```text
link_multiple(results, *, base=0, method="haebara", transformation="diagonal", items=None,
              groups=None, nodes=None, weights=None, tol=1e-10, max_iter=200,
              loss="squared", power=1.0, smoothing=1e-3, huber_scale=0.03,
              item_weights=None) -> MultipleLinkResult
```

Link several separately calibrated forms onto the scale of a base form at once: the constants
$(A_t,B_t)$, $\theta_{\text{base}}=A_t\theta_t+B_t$, of every form are estimated together from all
common items (multiple equating coefficients; Haberman, 2009; Battauz, 2017). Items are matched by
name, and an item in at least two forms is a common item; any connected linkage plan works,
cycles included.

| `method` | Constants |
|---|---|
| `"haebara"` (default), `"stocking_lord"` | Every form's common-item parameters are put on the base scale and averaged into synthetic parameters $a_j^*=\operatorname{mean}_t(a_{jt}/A_t)$, $b_j^*=\operatorname{mean}_t(A_tb_{jt}+B_t)$; each form's item response curves (Haebara) or common-item test characteristic curve (Stocking–Lord) are compared with the synthetic ones on its scale, and the sum over forms is minimized |
| `"mean_geometric_mean"` | Least squares of $\log a_{jt}=\log\alpha_j+\log A_t$ (Haberman, 2009), then of $A_tb_{jt}=b_j-B_t$ |
| `"mean_mean"` | $a_{jt}=\alpha_jA_t$ fitted so that the sums over every item and every form agree (Battauz, 2017), then $B_t$ as above |
| `"likelihood"`, `"independent_likelihood"` | The estimates are weighted by their precision (Battauz, 2017). The common-item estimates $\hat\gamma=(\hat a_{jt},\hat b_{jt})$, $b_{jt}=-d_{jt}/a_{jt}$, are taken as normal around $a_{jt}=A_t\alpha_j$, $b_{jt}=(\beta_j-B_t)/A_t$ with their covariance matrix $\mathbf V$ (from each fit's `vcov`); the item parameters $(\alpha_j,\beta_j)$ on the base scale are removed by generalized least squares, and the constants minimize $\mathbf r^\top\mathbf W\mathbf r$ of the residuals. `"likelihood"`: $\mathbf W=\mathbf V^{-1}$, the profile likelihood, which accounts for the correlations between the estimates of one form. `"independent_likelihood"`: the variances only, $\mathbf W=\operatorname{diag}(\mathbf V)^{-1}$ |
| `"joint_haebara"` | The item parameters $(a_j,d_j)$ of the common items on the base scale are estimated together with the constants (Robitzsch, 2020) instead of being averages: each form's item response curves are compared with those of $(a_jA_t,\,d_j+a_jB_t)$ on its scale. The only method that takes a robust `loss` |

| Argument | Type | Description |
|---|---|---|
| `results` | list or dict of `FitResult` | The forms' fits, all with the same number of factors; a list names them `form1`, `form2`, …, a dict by its keys |
| `base` | int / str | Base form ($A=1$, $B=0$): its position or name (default 0) |
| `transformation` | `"diagonal"` / `"orthogonal"` / `"oblique"` | Family of $\mathbf A_t$ for $D>1$ factors, as in `link()`; no effect for one factor |
| `items` | list of str | Common items to use (each in at least two forms); default every item in at least two forms |
| `groups` | list of str / None | Group of each form in a multiple-group fit |
| `nodes`, `weights` | array-like | Quadrature on each form's own scale for the criterion methods (the same for every form, shape `(Q, D)` for $D>1$ factors; uniform weights by default). Default: each form's fitted latent distribution |
| `tol`, `max_iter` | float, int | Newton tolerance on $\|\nabla F\|_\infty$ and iteration limit (for the likelihood-based methods the tolerance applies to the criterion divided by its largest weight; per stage for a robust loss) |
| `loss`, `power`, `smoothing`, `huber_scale` | | Loss of the curve differences of `"joint_haebara"`, as in [`link()`](#link); the other methods take only `"squared"` |
| `item_weights` | Mapping, optional | Weights of the common items in `"joint_haebara"`: `{item: weight}` for every form, or `{form: {item: weight}}`; what is not named has weight 1. Every common item needs a positive weight in at least two forms. sirt scales the weights of an item to sum to 1 over its forms; here they are used as given |

Common items must be dichotomous (2PL, Rasch, 3PL or 4PL; asymptotes are kept per form); the other
items may be of any built-in model. Standard errors are by the delta method over the item
parameters of every form (Ogasawara, 2001), combined with each fit's `vcov`. Validated against
`equateMultiple::multiec()`.

**Likelihood-based methods.** The first four methods give every common item the same weight and
use the covariance matrices only for the standard errors. `"likelihood"` and
`"independent_likelihood"` also use them to estimate the constants, so an item whose parameters
are poorly estimated moves the constants less. They need a `vcov` for every form (fit with
standard errors) and a free slope and intercept for every common item, so Rasch items with a fixed
slope are refused; `"likelihood"` also needs the covariance matrix of the common-item parameters to
be positive definite (it is not with equality constraints between common items; use
`"independent_likelihood"` then). Asymptotes of 3PL and 4PL items are integrated out, and
`nodes` / `weights` are refused. `criterion` is the minimized weighted residual sum of squares.
The standard errors hold the weight matrix fixed, which is exact to first order when the common
items have the same parameters in every form (the `obsinf = FALSE` option of
`equateMultiple::multiec()`, against which both methods are validated); in small samples they can
differ by several percent from equateMultiple's default, the inverse observed information.

**Free item parameters.** `"haebara"` compares every form with an average over forms, and an average
is itself moved by an item that drifted in one form. With `"joint_haebara"` and a robust loss
(`"power"` or `"pseudo_huber"`) such an item may disagree with the common parameters in that form and
moves the constants little. With `loss="squared"` the two methods give similar but not equal
constants. Every item of every form counts once. Validated against `sirt::linking.haebara()`. The
standard errors include the estimation of the common item parameters. For `power` below 1 the
criterion is not convex, and the result is the minimum reached from the squared solution.

**Multidimensional forms.** Confirmatory models with $D>1$ factors (matched by position) are linked
by $\boldsymbol\theta_{\text{base}}=\mathbf A_t\boldsymbol\theta_t+\boldsymbol\beta_t$ with
`"haebara"` or `"stocking_lord"`. The synthetic slopes average $\mathbf A_t^{-\top}\mathbf a_{jt}$,
and the synthetic location averages, on the base scale, the point of each item's hyperplane
$\mathbf a_{jt}^\top\boldsymbol\theta+d_{jt}=0$ closest to the origin; for one factor this is the
method above. There is no reference implementation to compare with: the method is checked by its
reduction to one factor (equateMultiple's results), exact recovery of known transformations,
invariance to the choice of base form and numerical derivatives of its standard errors.

**Raises**: `SpecificationError` (fewer than two forms, forms with different
numbers of factors, a bifactor or two-tier model, a user-defined item model, another method than
`"haebara"` or `"stocking_lord"` for $D>1$ factors, `weights` without `nodes`, an unknown
base, method, transformation or group, a common item that is not dichotomous or has different
item models in two forms, forms not connected through common items; for the likelihood-based
methods a form without `vcov`, a common item with a fixed slope or intercept, or a covariance
matrix that is not positive definite; a robust loss or `item_weights` with another method than
`"joint_haebara"`; `item_weights` that name an unknown form or item, are negative, leave an item
with a positive weight in fewer than two forms or leave the forms unconnected).

**Warns**: `ConvergenceWarning` if a criterion or likelihood-based method does not converge;
`FlexpyirtWarning` if a form is a rotated exploratory fit (as in [`link`](#link)) or if
`"joint_haebara"` stops at a point that is not a strict minimum; the standard errors are NaN then.
Also `FlexpyirtWarning`, as in [`link`](#link), if the covariance matrix of a common item is
unusable, the standard errors cannot be computed, or that of $A$ exceeds $A$ (not for the likelihood-based methods, which
weight the items by their precision). For `"mean_mean"` and `"mean_geometric_mean"` also if the slope of a
common item has diverged so far that the constants themselves are wrong.

**Example**

```python
multiple = fp.link_multiple({"x": form_x, "y": form_y, "pooled": res}, base="x")
print(multiple.constants.round(3))
print(multiple.between("y", "pooled").A)
```

### `MultipleLinkResult`

Returned by `link_multiple()`. Immutable.

| Attribute / method | Type | Description |
|---|---|---|
| `forms`, `base` | tuple[str, ...], str | Form names and the base form |
| `method` | str | Method used |
| `links` | dict[str, `LinkResult`] | For every other form, its link onto the base form's scale, usable with `irt_equate()`, `inverse()` and `link_chain()`; its standard errors cover every form's parameters |
| `constants` | DataFrame | `form`, `A`, `A_se`, `B`, `B_se` (the base form: 1, 0 and SEs 0); for $D>1$ factors `form`, `constant` (`A[i,j]`, `B[i]`), `estimate`, `se` |
| `vcov` | ndarray / None | Covariance of the non-base forms' $A$ followed by their $B$ (for $D>1$ factors, of each non-base form's `(A.ravel(), B)` in turn); `None` without standard errors |
| `transformation` | str | Family of $\mathbf A_t$ (`"diagonal"` for one factor) |
| `criterion`, `converged`, `n_iter`, `grad_norm` | | As in `LinkResult` (NaN, `True`, 0, NaN for the moment methods) |
| `common_items` | tuple[str, ...] | Items used for linking |
| `loss`, `loss_parameters` | str, dict | Loss of `"joint_haebara"` and its parameters, as in `LinkResult` |
| `item_weights` | dict | Weights of the common items of every form, `{form: {item: weight}}` (empty when none were given) |
| `between(source, target)` | `LinkResult` | The link from one form onto another's scale, composed from `links` with the correlation between them kept |
| `summary(*, digits=4)` | str | Readable plain-text summary |

### `screen_common_items`

```text
screen_common_items(source, target, *, items=None, method="stocking_lord", symmetric=False,
                    loss="squared", power=1.0, smoothing=1e-3, huber_scale=0.03,
                    statistic="robust_z", threshold=None, purify=True, removal="largest",
                    min_items=2, max_iter=10, source_group=None,
                    target_group=None, progress=True) -> CommonItemScreeningResult
```

Screen the common items of a unidimensional linking for item parameter drift and link again
without the items that moved ([guide section 15](guide.md#screening-the-common-items)). Each
step links with [`link`](#link) on the current anchor set, transforms the source items
($a^* = a/A$, location $b^* = A\,b + B$) and computes per common item the robust z of the log
slope ratio and of the location difference, $(x - \mathrm{median}) / (0.74\,\mathrm{IQR})$ over
all common items (Huynh & Meyer, 2010), the displacement $|b^* - b^{\mathrm{tgt}}|$ and the RMSD of
the expected item score curves on the target's fitted grid. The location is the difficulty of a
dichotomous item, the mean display threshold of a GRM / GPCM / PCM item and
$-d_{K-1}/((K-1)a)$ of a nominal item. Items whose statistic exceeds `threshold` are flagged and,
with `purify=True`, removed and the linking repeated (Candell & Drasgow, 1988). Validated against
a base-R recomputation on mirt calibrations (2PL; mixed 2PL + GRM + GPCM).

| Argument | Type | Description |
|---|---|---|
| `source`, `target` | `FitResult` | Unidimensional fits on the source (new) and target (base) scales |
| `items` | iterable[str] / Mapping[str, str], optional | Common items, as in `link()` |
| `method`, `symmetric` | | Linking method, passed to `link()`: `"stocking_lord"` (default), `"haebara"` or `"precision_weighted"` (needs fits with standard errors; `symmetric` does not apply) |
| `loss`, `power`, `smoothing`, `huber_scale` | | Loss of the link at every step, passed to [`link()`](#link). A robust loss needs `method="haebara"` |
| `statistic` | `"robust_z"` / `"displacement"` / `"rmsd"` | Screening statistic: $\max(\lvert z_a\rvert, \lvert z_b\rvert)$ (default), $\lvert b^* - b^{\mathrm{tgt}}\rvert$, or the expected-score RMSD |
| `threshold` | float, optional | Flag when the statistic exceeds it (default 1.645, 0.3 or 0.1) |
| `purify` | bool | Remove flagged items and relink (default `True`); `False` only reports |
| `removal` | `"largest"` / `"all"` | Per step, remove the flagged item with the largest statistic (default; ties: first in item order) or every flagged item |
| `min_items` | int | Smallest anchor set a removal may leave (default 2) |
| `max_iter` | int | Maximum number of removal steps (default 10) |
| `source_group`, `target_group` | str, optional | Group names for multiple-group fits |
| `progress` | bool | Show the removal step and the number of items kept on standard error, then a summary line (default `True`); the result is unchanged |

**Returns**: [`CommonItemScreeningResult`](#commonitemscreeningresult)

**Raises**: `SpecificationError` (non-`FitResult` or multidimensional input,
invalid options, or anything `link()` rejects).

**Warns**: `ScreeningWarning` when the loop stops with kept items still flagged (`max_iter` used
up, or a removal would leave fewer than `min_items`); the `FlexpyirtWarning` and `ConvergenceWarning` of `link()`, each once
with the steps that it concerns (step 0 links on all common items).

**Example**

```python
screened = fp.screen_common_items(form_y, form_x)
print(screened.table.round(3))
print(screened.kept_items, screened.removed_items)
print(screened.link.A, screened.link.B)
```

### `CommonItemScreeningResult`

Returned by `screen_common_items()`. Immutable.

| Attribute / method | Type | Description |
|---|---|---|
| `table` | DataFrame | One row per common item under the final linking: `item`, `target_item`, `model`, `a_source`, `b_source` (transformed), `a_target`, `b_target`, `log_ratio_a`, `difference_b` ($b^* - b^{\mathrm{tgt}}$), `displacement`, `robust_z_a`, `robust_z_b`, `rmsd`, `statistic`, `flagged`, `kept`, `iteration_removed` (nullable integer) |
| `link` | `LinkResult` | Linking on the kept items |
| `initial_link` | `LinkResult` | Linking on all common items |
| `kept_items`, `removed_items` | tuple[str, ...] | Source names of the kept items and of the removed items in removal order |
| `flagged_items` | tuple[str, ...] | Items flagged under the final linking |
| `history` | DataFrame | One row per step: `iteration`, `n_items`, `A`, `B`, `criterion`, `converged`, `removed` |
| `statistic`, `threshold`, `removal`, `purify` | | The options used |
| `summary(*, digits=4)` | str | Readable plain-text summary (Jupyter displays HTML via `_repr_html_()`) |

### `stack_screening_tables`

```text
stack_screening_tables(results) -> DataFrame
```

Stack the `table`s of several administrations screened against one base form, from a mapping
`{administration: CommonItemScreeningResult}`, with `administration` first and the final
constants `A`, `B` after `model`. Raises `SpecificationError` for an empty mapping or a value that
is not a screening result.

**Example**

```python
reverse = fp.screen_common_items(form_x, form_y)
print(fp.stack_screening_tables({"y_to_x": screened, "x_to_y": reverse}))
```

## Exploratory factor analysis and rotation

Exploratory multidimensional models are fitted with [`Model.with_exploratory_factors`](#modelwith_exploratory_factors)
and [`fit`](#fit); their loadings are rotated afterwards.

#### `Model.with_exploratory_factors`

```text
model.with_exploratory_factors(n_factors, *, anchors=None) -> Model
```

Every item loads on every factor (`F1`…`FD`, 2 to 9 factors) and the latent distribution is
$N(\mathbf 0,\mathbf I)$. The rotation is identified by fixing $D(D-1)/2$ slopes at 0 in
echelon form: anchor $i$ has $a_{im}=0$ for $m>i$. The default anchors are the last item, then
the one before it, and so on (mirt's `mirt(data, D)`); `anchors` names other items. Items are
`TwoPL`, `ThreePL`, `FourPL`, `GRM`, `GPCM` or `Nominal`. Starting values come from polychoric correlations and an unrotated EFA.
After the fit, each factor is reflected so that its slopes sum to a positive number. Two or three
factors use product grids, four to six `Quadrature.qmc()` (six with at least 16,384 points), up to nine
`Quadrature.adaptive_qmc()` (per-pattern quasi-Monte Carlo points).

**Example**

```python
exploratory = spec.with_exploratory_factors(2)
res_efa = fp.fit(exploratory, data_2d, se=None)
print(res_efa.items[["item", "a1", "a2"]].round(3))
```

#### `FitResult.loadings`

```text
result.loadings(*, rotation="oblimin", se=False, **options) -> Loadings
```

Standardized loadings $\boldsymbol\lambda_j=(\mathbf a_j/1.702)/\sqrt{1+\lVert\mathbf a_j/1.702\rVert^2}$
of an exploratory fit, rotated by [`rotate`](#rotate) (`rotation="none"` for the unrotated
ones; mirt `summary(fit, rotate = )`). As in mirt, the slopes of GPCM and nominal items with
$K>2$ categories are first multiplied by $\sqrt{(K-1)\,1.702}$, and for nominal items also by
$\max_k\mathrm{ak}_k/(K-1)$ (the largest scoring coefficient). `se=True` adds delta-method standard errors of the pattern
loadings and factor correlations. `options` are passed to `rotate`.

**Example**

```python
oblimin = res_efa.loadings()
print(oblimin.pattern.round(2))
print(oblimin.phi.round(2))
print(res_efa.loadings(rotation="varimax").pattern.round(2))
```

#### `FitResult.rotate`

```text
result.rotate(rotation="oblimin", *, se=True, **options) -> FitResult
```

The same model with rotated slopes $\mathbf A^*$ and factor correlations $\boldsymbol\Phi$
(fixed in its table, with delta-method SEs); scores and the other methods then refer to the rotated
factors (mirt `coef(fit, rotate = )`, `fscores(fit, rotate = )`). `item_fit()` and `m2()` do not
depend on the rotation and give the results of the unrotated fit. `bootstrap()`, `profile_ci()`,
`lagrange()`, `project()` and `to_json()` raise on it. Its `vcov` keeps only
the intercepts, so `link()` and `link_multiple()` report no standard errors for it.

**Example**

```python
res_rotated = res_efa.rotate("oblimin", se=False)
print(res_rotated.items[["item", "a1", "a2"]].round(3))
print(res_rotated.latent.round(3))
```

### `Loadings`

Fields `pattern`, `structure`, `phi`, `communality`, `ss_loadings`, `rotation` (a `Rotation`, or
`None`), `pattern_se` and `phi_se` (with `se=True`).

### `rotate`

```text
rotate(loadings, *, method="oblimin", oblique=None, gamma=0.0, delta=0.01, kappa=4.0,
       target=None, normalize=False, n_starts=1, key=None, tol=1e-8, max_iter=10_000,
       verbose=False) -> Rotation
```

Rotates any loading matrix (items × factors) by gradient projection with the criteria of
GPArotation: `"varimax"`, `"quartimax"` (orthogonal), `"oblimin"` (`gamma`), `"quartimin"`,
`"geomin"` (`delta`; oblique by default, `oblique=False` for orthogonal), `"target"` (NaN entries
of `target` are unspecified) and `"promax"` (`kappa`). `normalize=True` applies Kaiser row
normalization. With `n_starts > 1`, random orthogonal starts from `key` are tried and the lowest
criterion is kept. Each column is reflected so that its largest absolute loading is positive.
`verbose=1` reports the criterion, convergence and number of distinct local minima through the
`"flexpyirt"` logger, `verbose=2` also each start (`FitResult.rotate(..., verbose=...)` passes it on).

**Example**

```python
unrotated = res_efa.loadings(rotation="none").pattern
rotation = fp.rotate(unrotated, method="geomin", n_starts=10, key=jax.random.key(11))
print(rotation.loadings.round(2))
print(rotation.phi.round(2), rotation.converged)
```

### `Rotation`

Fields `loadings`, `phi`, `rotation_matrix` ($\boldsymbol\Lambda^*=\boldsymbol\Lambda\mathbf T$
orthogonal, $\boldsymbol\Lambda\mathbf T^{-\top}$ oblique), `method`, `oblique`, `criterion`,
`converged`, `n_iter`, `n_local_minima`, and the property `structure`.

## Correlations

Package: flexpyctt (`from flexpyctt import polychoric`).

### `polychoric`

```text
polychoric(data, *, smooth=True, zero_cell_correction=0.5, tol=1e-10,
           max_iter=100) -> PolychoricResult
```

Polychoric correlation matrix (tetrachoric for binary items) of ordinal responses, by two-step
maximum likelihood ([guide section 16](guide.md#16-polychoric-correlations)): each item's
thresholds come from its marginal proportions, then each pair's correlation maximizes the
likelihood of the pair's table under a discretized bivariate normal (Olsson, 1979). The
bivariate normal probabilities use Owen's (1956) $T$ function. Agrees with lavaan's `lavCor` on
ordered variables.

`flexpyirt.polychoric` has the same arguments and result and computes the same estimator with JAX
(bivariate normal probabilities by Genz's, 2004, algorithm), in `float32` when JAX's 64-bit mode
is disabled. In `float64` the two agree to about $10^{-9}$.

| Argument | Type | Description |
|---|---|---|
| `data` | DataFrame / 2-D array | One row per respondent, one column per item. Ordered category codes (any numbers; ascending order is the category order); missing as NaN. Each item needs at least two observed categories; unobserved codes are not categories |
| `smooth` | bool | Smooth a matrix that is not positive definite (psych's `cor.smooth` rule) with a `NotPositiveDefiniteWarning` (default `True`) |
| `zero_cell_correction` | float | For a 2 x 2 table with exactly one empty cell, add this to the diagonal containing the empty cell and subtract it from the other diagonal, keeping the margins (lavaan's default rule). Without it the estimate is $\pm 1$. `0` disables it (default `0.5`) |
| `tol` | float | Convergence criterion on the gradient per observation (default `1e-10`) |
| `max_iter` | int | Maximum Newton iterations per pair (default `100`) |

Missing responses use available cases: thresholds use every observed response to the item, and a
pair's table uses respondents who answered both items.

**Returns**: [`PolychoricResult`](#polychoricresult)

**Raises**: `SpecificationError` (non-numeric data, fewer
than two items, an item with one observed category, a pair with no respondent answering both, or
one item constant among those who did).

**Warns**: `HeywoodWarning` (a pair's likelihood is largest at $|\rho| \to 1$),
`ConvergenceWarning` (a pair did not converge), `NotPositiveDefiniteWarning` (the matrix was
smoothed).

**Example**

```python
correlations = fp.polychoric(ratings)
print(correlations.correlation.round(2))
print(correlations.thresholds)
```

### `PolychoricResult`

Returned by `polychoric()`. Immutable.

| Attribute | Type | Description |
|---|---|---|
| `correlation` | DataFrame | Item x item correlation matrix (smoothed when `smooth=True` and needed) |
| `unsmoothed_correlation` | DataFrame | The pairwise estimates before smoothing |
| `thresholds` | dict[str, ndarray] | Per item, the $K - 1$ thresholds $\tau_k = \Phi^{-1}(P(Y \le k))$ of its $K$ observed categories |
| `categories` | dict[str, ndarray] | Per item, the observed response values in ascending order |
| `n_obs` | DataFrame | Respondents with both responses observed (diagonal: responses to the item) |
| `converged`, `at_boundary`, `zero_cell_corrected` | DataFrame (bool) | Per pair: convergence, maximum at $\lvert\rho\rvert \to 1$ (the estimate is then $\pm\tanh 8$), whether `zero_cell_correction` was applied |
| `smoothed` | bool | Whether smoothing changed the matrix |
| `min_eigenvalue` | float | Smallest eigenvalue of `unsmoothed_correlation` |

## Number of dimensions

These answer "how many dimensions?" as diagnostics; combine several rather than trusting one
([guide section 17](guide.md#17-number-of-dimensions)).

Package: flexpyctt, except [`model_parallel_analysis`](#model_parallel_analysis),
[`dimensionality`](#dimensionality), `LocalDependenceResult` and `JSIResult`, which use a fitted
model and belong to flexpyirt.

### `parallel_analysis`

```text
parallel_analysis(data, *, rng, correlation="polychoric", eigen_type="pca",
                  reference="permutation", n_replications=100, quantile=0.95,
                  zero_cell_correction=0.5) -> ParallelAnalysisResult
```

Horn's (1965) parallel analysis: the leading eigenvalues of the observed correlation matrix that
exceed the `quantile` (Glorfeld, 1995) of eigenvalues from reference data without common factors
are counted.

| Argument | Type | Description |
|---|---|---|
| `data` | DataFrame / 2-D array | Respondents x items (ordered codes, or continuous scores for `correlation="pearson"`); NaN is missing |
| `rng` | int / `numpy.random.Generator` | Seed or generator for the reference data, e.g. `rng=0` |
| `correlation` | `"polychoric"` / `"pearson"` | Correlation of the data and of permutation replications (both smoothed when not positive definite) |
| `eigen_type` | `"pca"` / `"smc"` | Eigenvalues of the correlation matrix, or of the reduced matrix with squared multiple correlations on the diagonal |
| `reference` | `"permutation"` / `"normal"` | Permute each item independently (keeps the marginals; Garrido, Abad & Ponsoda, 2013), or i.i.d. normal data of the same size (Pearson) |
| `n_replications` | int | Number of reference data sets (default `100`) |
| `quantile` | float / None | Quantile in (0, 1) of the reference eigenvalues (default `0.95`); `None` uses the mean |
| `zero_cell_correction` | float | Passed to `polychoric()` |

**Returns**: [`ParallelAnalysisResult`](#parallelanalysisresult)

**Raises**: `SpecificationError` (invalid options or data, fewer than 3 items).

**Warns**: `FlexpyirtWarning` when permutation replications had to be skipped (missing data
leaving a permuted pair without usable responses).

**Example**

```python
parallel = fp.parallel_analysis(data_2d, rng=0, n_replications=20)
print(parallel.n_factors)
print(parallel.observed[:3].round(2), parallel.reference[:3].round(2))
```

### `ParallelAnalysisResult`

| Attribute | Type | Description |
|---|---|---|
| `n_factors` | int | Number of leading observed eigenvalues above `reference` |
| `observed` | ndarray | Observed eigenvalues, descending |
| `reference`, `reference_mean` | ndarray | Reference quantile (or mean) and mean per position |
| `replications` | ndarray | `(n_replications - n_skipped, p)` reference eigenvalues |
| `correlation` | DataFrame | The observed correlation matrix |
| `eigen_type`, `reference_kind`, `correlation_kind`, `quantile`, `n_skipped` | | Settings used and skipped replications |

### `velicer_map`

```text
velicer_map(correlation, *, power=4) -> MAPResult
```

Velicer's minimum average partial test: after partialling out the first $m$ principal
components, the average of the off-diagonal partial correlations raised to `power` is minimized
over $m = 0, \dots, p - 1$. `power=2` is the original test (Velicer, 1976), `power=4` the revised
one (Velicer, Eaton & Fava, 2000). `correlation` is a matrix (DataFrame / array) or a
`PolychoricResult`.

**Example**

```python
print(fp.velicer_map(fp.polychoric(data_2d).correlation).n_factors)
```

### `MAPResult`

| Attribute | Type | Description |
|---|---|---|
| `n_factors` | int | The minimizing $m$ |
| `statistic` | ndarray | Average partial correlation statistic for $m = 0, \dots, p - 1$ (NaN once a partial variance is 0) |
| `power` | int | 2 or 4 |

### `empirical_kaiser`

```text
empirical_kaiser(correlation, *, n_obs=None) -> EmpiricalKaiserResult
```

Empirical Kaiser criterion (Braeken & van Assen, 2017): the $j$-th eigenvalue is compared with
$\max\{(1+\sqrt{p/n})^2 (p-\sum_{i<j}\lambda_i)/(p-j+1),\ 1\}$. `n_obs` is required unless
`correlation` is a `PolychoricResult` (whose smallest pairwise $n$ is used).

**Example**

```python
print(fp.empirical_kaiser(fp.polychoric(data_2d).correlation, n_obs=1000).n_factors)
```

### `EmpiricalKaiserResult`

| Attribute | Type | Description |
|---|---|---|
| `n_factors` | int | Number of leading eigenvalues above the reference |
| `eigenvalues`, `reference` | ndarray | Eigenvalues and reference values |
| `n_obs` | int | Sample size used |

### `efa`

```text
efa(correlation, *, n_factors, method="uls", n_obs=None) -> EFAResult
```

Unrotated exploratory factor analysis of a correlation matrix (DataFrame, array or
`PolychoricResult`) by ULS (minres; Harman & Jones, 1966) or ML (Jöreskog, 1967), minimizing over
the uniquenesses from $1 - \mathrm{SMC}$ within $[0.005, \max(1, \mathrm{SMC})]$, as psych's
`fa(rotate = "none")` and EFAtools' `EFA(rotation = "none")`. With `n_obs` (default for a
`PolychoricResult`: its smallest pairwise $n$) the fit includes the Bartlett-corrected $\chi^2$, its
$p$-value, CFI and RMSEA; CAF and $df$ are always reported. Warns `HeywoodWarning` when a
uniqueness reaches its bound and `ConvergenceWarning` when the optimizer stops early.

**Example**

```python
factors = fp.efa(fp.polychoric(data_2d).correlation, n_factors=2)
print(factors.loadings.round(2))
print(factors.uniquenesses.round(2))
```

### `EFAResult`

| Attribute | Type | Description |
|---|---|---|
| `loadings` | DataFrame | Unrotated loadings, columns signed to non-negative sums |
| `uniquenesses`, `communalities` | Series | $\psi_i$ and $h_i^2$ |
| `fit` | dict | `caf`, `df` and, with `n_obs`, `chi2`, `p`, `cfi`, `rmsea` |
| `method`, `converged`, `heywood`, `objective` | | Estimator and diagnostics |

### `hull`

```text
hull(correlation, *, n_obs=None, max_factors=None, rng=None, method="uls",
     fit_index="caf", n_replications=1000) -> HullResult
```

Hull method (Lorenzo-Seva, Timmerman & Kiers, 2011), as EFAtools' `HULL()`: solutions with
$k = 0, \dots, J$ factors are placed by fit (CAF, CFI or $1-$RMSEA) and degrees of freedom; on the
upper convex boundary the selected $k$ maximizes the scree ratio
$st_k = \frac{(f_k - f_{k-1})/(df_k - df_{k-1})}{(f_{k+1} - f_k)/(df_{k+1} - df_k)}$. By default
$J$ is one more than parallel analysis (needs `rng` and `n_obs`), capped for positive degrees of
freedom. At least 6 variables.

**Example**

```python
hull_result = fp.hull(fp.polychoric(data_2d).correlation, n_obs=1000, rng=0, fit_index="cfi")
print(hull_result.n_factors)
print(hull_result.table.round(3))
```

### `HullResult`

| Attribute | Type | Description |
|---|---|---|
| `n_factors` | int | Selected number of factors |
| `table` | DataFrame | `n_factors`, `fit`, `df`, `st`, `on_hull`, `heywood`, `converged` per $k$ |
| `fit_index`, `method`, `max_factors` | | Settings used |

### `comparison_data`

```text
comparison_data(data, *, rng, max_factors=None, n_population=10000, n_samples=500,
                alpha=0.30, max_iter=50) -> ComparisonDataResult
```

Comparison-data method (Ruscio & Roche, 2012), as EFAtools' `CD()`. For $k = 1, 2, \dots$ a
population with $k$ common factors that reproduces the observed Pearson correlations and every
variable's distribution is generated (Ruscio & Kaczetow, 2008); samples of the data's size are
drawn and the RMSE between their eigenvalues and the observed ones is recorded. A factor is added
while a one-sided Mann–Whitney test at `alpha` says it lowers the RMSE. Complete numeric data.

**Example**

```python
comparison = fp.comparison_data(data_2d, rng=0, max_factors=3, n_population=2000, n_samples=50)
print(comparison.n_factors, comparison.p_values)
```

### `ComparisonDataResult`

| Attribute | Type | Description |
|---|---|---|
| `n_factors` | int | Suggested number of factors |
| `rmse` | DataFrame | Eigenvalue RMSE per sample (rows) and tested $k$ (columns) |
| `p_values` | Series | Rank-sum $p$ for $k$ vs $k - 1$ ($k \ge 2$) |
| `population_rmse` | Series | How well each population reproduces the observed correlations |
| `max_factors` | int | Largest $k$ that could be tested |

### `model_parallel_analysis`

```text
model_parallel_analysis(fit, data, *, key, n_replications=100, eigen_type="max",
                        zero_cell_correction=0.5, item_names=None,
                        progress=True) -> ModelParallelAnalysisResult
```

Drasgow & Lissak's (1983) modified parallel analysis: the second eigenvalue of the observed
polychoric (tetrachoric) matrix is compared with its distribution in data simulated from `fit`
(same size and missingness, $\theta \sim N(\hat\mu, \hat\sigma^2)$);
$p = (1 + \#\{T_b \ge T\})/(B + 1)$. `eigen_type="max"` puts the largest off-diagonal correlation
on the diagonal, as ltm's `unidimTest`; `"smc"` and `"pca"` are also available. `fit` must be a
single-group unidimensional model with a `Normal` latent distribution.

**Example**

```python
model_parallel = fp.model_parallel_analysis(res, data, key=jax.random.key(12), n_replications=20)
print(model_parallel.statistic, model_parallel.p_value)
```

### `ModelParallelAnalysisResult`

| Attribute | Type | Description |
|---|---|---|
| `statistic` | float | Observed second eigenvalue |
| `p_value` | float | Monte Carlo $p$-value |
| `observed` | ndarray | Observed eigenvalues |
| `replications` | ndarray | `(B, p)` eigenvalues of the simulated data |
| `eigen_type`, `n_skipped` | | Setting used and skipped simulations |

### `LocalDependenceResult`

Returned by `FitResult.local_dependence()`.

| Attribute | Type | Description |
|---|---|---|
| `pairs` | DataFrame | One row per pair: `item_i`, `item_j`, `n`, `q3`, `q3_star`, `x2`, `g2`, `df`, `p_x2`, `p_g2`, `cramer_v`; with a leading `group` column and one row per group and pair in a multiple-group model |
| `q3` | DataFrame | Item x item Q3 matrix; one matrix per group on a `(group, item)` row index in a multiple-group model |
| `q3_mean` | float or Series | Mean off-diagonal Q3; a Series indexed by group in a multiple-group model (each group's Q3\* uses its own mean) |
| `max_q3_star` | float | Largest Q3\* (over all groups) |

### `JSIResult`

Returned by `FitResult.jsi()`.

| Attribute | Type | Description |
|---|---|---|
| `matrix` | DataFrame | Removed item (rows) x item (columns): $\mathrm{JSI}_{ji}$, NaN on the diagonal |
| `pairs` | DataFrame | One row per pair $i<j$: `item_i`, `item_j`, `jsi_ij` (item $i$'s slope with $j$ removed), `jsi_ji`, `folded` (their sum, mirt's `fold = TRUE`) |
| `method` | str | Method used |
| `converged` | Series | Per removed item, whether the refit converged |

### `detect`

```text
detect(data, clusters) -> DetectResult
```

Confirmatory DETECT (Zhang & Stout, 1999) for a given partition of the items. The conditional
covariance of each pair is the average of its covariances given the total score and given the
rest score; DETECT $= 100 \times$ the mean of $\delta_{ij}\,\mathrm{ccov}_{ij}$ ($\delta = 1$
within a cluster, $-1$ across), with ASSI and RATIO (Zhang, 2007). `data` must be complete
numeric item scores; `clusters` is a mapping item → label or labels in column order. A common
reading (Jang & Roussos, 2007; Zhang, 2007): DETECT $< 0.2$ essentially unidimensional,
$0.2$–$0.4$ weak, $0.4$–$1$ moderate, $> 1$ strong; ASSI $> 0.25$ or RATIO $> 0.36$ an essential
deviation for the partition.

**Example**

```python
clusters = {item: "verbal" if item in items[:5] else "math" for item in items}
confirmatory = fp.detect(data_2d, clusters)
print(confirmatory.indices.round(3))
```

### `DetectResult`

| Attribute | Type | Description |
|---|---|---|
| `indices` | DataFrame | Rows `DETECT`, `ASSI`, `RATIO`, `MADCOV100`, `MCOV100`; columns `unweighted`, `weighted` |
| `detect`, `assi`, `ratio` | float | Unweighted indices |
| `conditional_covariance` | DataFrame | Item x item conditional covariances |
| `clusters` | Series | Partition used |
| `n_obs` | int | Respondents |

### `exploratory_detect`

```text
exploratory_detect(data, *, max_clusters=4, rng=None,
                   estimation_rows=None) -> ExploratoryDetectResult
```

Splits the rows into an estimation half and a validation half (`rng` for a random split, or
`estimation_rows`), clusters the items on the estimation half by Ward's method on
$\max(\mathrm{ccov}) - \mathrm{ccov}$, and reports DETECT, ASSI and RATIO of every partition
into $2, \dots,$ `max_clusters` clusters on both halves.

**Example**

```python
explored = fp.exploratory_detect(data_2d, max_clusters=3, rng=0)
print(explored.n_clusters, explored.clusters)
print(explored.table.round(3))
```

### `ExploratoryDetectResult`

| Attribute | Type | Description |
|---|---|---|
| `table` | DataFrame | Per number of clusters: `cluster_sizes` and `DETECT` / `ASSI` / `RATIO` on the estimation and validation halves |
| `clusters` | dict[int, Series] | Partition for each number of clusters |
| `n_clusters` | int | Number of clusters with the largest estimation-half DETECT |
| `estimation_rows`, `validation_rows` | ndarray | Row positions of the halves |

### `dimtest`

```text
dimtest(data, *, rng, assessment_items=None, training_fraction=1/3, n_bootstrap=100,
        min_group=20, max_assessment_size=None) -> DimtestResult
```

DIMTEST (Stout, 1987; Nandakumar & Stout, 1993; Stout, Froelich & Gao, 2001) for complete binary
data. The items are split into an assessment subtest (AT) and a partitioning subtest (PT); given
the PT score, the AT items' covariances are near zero under essential unidimensionality. Their
standardized sum $T_L$ is corrected by its mean in unidimensional data generated from
kernel-smoothed item response functions, $T = (T_L - \bar T_G)/\sqrt{1 + 1/B}$, and
$p = 1 - \Phi(T)$. Without `assessment_items` the AT is chosen by conditional covariances
(DETECT) on a random `training_fraction` of the respondents and the test uses the rest. The test
is conservative (type I error below the nominal level in simulations): a small $p$ is strong
evidence of a second dimension, a large $p$ only weak evidence for unidimensionality.

**Example**

```python
unidimensionality = fp.dimtest(data_2d, rng=0)
print(unidimensionality.statistic, unidimensionality.p_value)
print(unidimensionality.assessment_items)
```

### `DimtestResult`

| Attribute | Type | Description |
|---|---|---|
| `statistic`, `p_value` | float | $T$ and $1 - \Phi(T)$ |
| `t_l`, `t_g` | float, ndarray | $T_L$ and the bootstrap $T_L$ values |
| `assessment_items`, `partitioning_items` | list[str] | AT and PT |
| `n_groups` | int | PT-score groups used |
| `training_rows`, `test_rows` | ndarray | Rows used to choose the AT and to test |

### `dimensionality`

```text
dimensionality(data, *, key, fit=None, n_replications=100, zero_cell_correction=0.5,
               alpha=0.05, q3_star_threshold=0.2, rmsea_threshold=0.05,
               detect_threshold=0.2, max_clusters=4, item_names=None,
               progress=True) -> DimensionalityResult
```

Runs several diagnostics and reports them side by side, with two separate consensus lines
(no method is reliable alone; Auerswald & Moshagen, 2019).

- **How many dimensions?** `parallel_analysis()` (polychoric, PCA, permutation, 95%),
  `velicer_map()` (revised), `empirical_kaiser()`, with at least 6 items `hull()` (CAF, ULS), and with complete data
  `comparison_data()`; consensus = mode (all values on a tie) and
  median, with the number of methods agreeing.
- **Is essential unidimensionality tenable?** `exploratory_detect()` on complete data (the
  validation-half DETECT of the selected partition $<$ `detect_threshold`), `dimtest()` on
  complete binary data ($p \ge$ `alpha`), and with `fit`:
  `model_parallel_analysis()`
  ($p \ge$ `alpha`), the largest Q3\* $<$ `q3_star_threshold` (0.2 is a common rule; critical
  values depend on the test and sample) and the RMSEA of `FitResult.m2()` $\le$ `rmsea_threshold`
  (close fit; unavailable for a multiple-group `fit`, then reported as such). Consensus = number of
  available methods supporting it. Methods are not weighted.

**Example**

```python
report = fp.dimensionality(data, key=jax.random.key(13), fit=res, n_replications=20)
print(report.summary())
print(report.number_of_dimensions)
```

### `DimensionalityResult`

| Attribute | Type | Description |
|---|---|---|
| `number_of_dimensions` | DataFrame | `method`, `n_factors`, `detail`, `source` |
| `unidimensionality` | DataFrame | `method`, `statistic`, `threshold`, `supports_unidimensionality` (`None` when unavailable), `detail`, `source` |
| `n_factors_mode`, `n_factors_median`, `n_agreeing` | tuple[int, ...], float, int | Consensus on the number of dimensions |
| `n_supporting`, `n_unidimensionality_methods` | int | Consensus on essential unidimensionality |
| `results` | dict | The individual results |
| `summary()` | str | Plain-text report (also `str(result)`) |

---

## Classical item analysis

Package: flexpyctt (`from flexpyctt import item_analysis, ...`). Model-free item statistics,
reliability coefficients and option analysis ([guide section 21](guide.md#21-classical-item-analysis)).
Missing responses are NaN.

### `score_responses`

```text
score_responses(data, *, key, missing="incorrect") -> DataFrame
```

Score raw responses with an answer key: 1 if the respondent chose the item's keyed option, else 0
(psych's `score.multiple.choice(score = FALSE)`).

| Argument | Type | Description |
|---|---|---|
| `data` | DataFrame / 2-D array | One row per respondent, one column per item; chosen options in any codes (numbers or strings); NaN / None is missing |
| `key` | mapping / Series / sequence | Correct option per item (by item name, or in column order). Compared with `==`, so the key must use the data's codes and types |
| `missing` | `"incorrect"` / `"keep"` | Score a missing response 0 (integer result) or keep it NaN (float result) (default `"incorrect"`) |

**Raises**: `SpecificationError` (the key does not name exactly the data's items, or a key entry
is missing). **Warns**: `FlexpycttWarning` (nobody chose some item's keyed option, often a key in
the wrong codes).

**Example**

```python
rng = np.random.default_rng(1)
answer_key = {"m1": "A", "m2": "C", "m3": "B", "m4": "D"}
ability = rng.normal(size=300)
chosen = {
    item: np.where(
        rng.random(300) < 1 / (1 + np.exp(-ability)), correct, rng.choice(list("ABCD"), 300)
    )
    for item, correct in answer_key.items()
}
raw = pd.DataFrame(chosen)
scored = fp.score_responses(raw, key=answer_key)
print(scored.head())
```

### `item_analysis`

```text
item_analysis(data, *, correlation="pearson", missing="pairwise") -> DataFrame
```

One row per item: `item`, `n` (observed scores), `n_categories` (distinct observed scores),
`mean`, `sd` ($n-1$ denominator), `difficulty` (mean divided by the largest observed score, so
an item whose top category nobody reached is divided by a smaller maximum; the proportion correct
for 0 / 1 items), `item_total`, `item_rest` (correlation with the total score
and with the total of the other items) and `alpha_if_deleted` (NaN with two items).

| Argument | Type | Description |
|---|---|---|
| `data` | DataFrame / 2-D array | Item scores (0 / 1 or ordered category scores, at least 0); at least two items |
| `correlation` | `"pearson"` / `"polyserial"` | Pearson (point-biserial for 0 / 1 items) or polyserial (biserial for 0 / 1 items) correlations; the polyserial is the two-step estimator $r\,\sigma_j/\sum_k\phi(\tau_{jk})$ (Olsson, Drasgow & Dorans, 1982), polycor's `polyserial(ML = FALSE)` (default `"pearson"`) |
| `missing` | `"pairwise"` / `"listwise"` | Pairwise-complete covariances and each item's observed scores, or complete rows only (default `"pairwise"`) |

The correlations are computed from the item covariance matrix $C$:
$c_j/\sqrt{C_{jj}\,\mathbf 1^\top C\mathbf 1}$ and its counterpart without item $j$, which equal the
Pearson correlations with the total and rest scores on complete data. With missing data psych's
`alpha()` reports the same `r.drop`, but its `raw.r` correlates with each respondent's sum of
observed scores.

**Raises**: `SpecificationError` (non-numeric or negative scores, a constant item, a pair of items
with fewer than two joint observations). **Warns**: `HeywoodWarning` (a polyserial estimate
outside $[-1, 1]$, set to $\pm1$).

**Example**

```python
print(fp.item_analysis(data).round(3))
```

### `coefficient_alpha`

```text
coefficient_alpha(data, *, missing="pairwise", confidence_level=0.95) -> AlphaResult
```

Coefficient alpha (Cronbach, 1951; KR-20 for 0 / 1 items),
$\alpha=\frac{k}{k-1}\bigl(1-\operatorname{tr}C/\mathbf 1^\top C\mathbf 1\bigr)$, standardized alpha
from the correlation matrix, and Feldt's interval
$\bigl[1-(1-\alpha)F_{1-\gamma/2},\,1-(1-\alpha)F_{\gamma/2}\bigr]$ with $F$ quantiles on
$(n-1,(n-1)(k-1))$ degrees of freedom (Feldt, Woodruff & Salih, 1987). Agrees with psych's
`alpha()`. `missing` as in `item_analysis()`; under `"pairwise"` the Feldt $n$ is the number of
respondents with at least one response.

**Example**

```python
alpha = fp.coefficient_alpha(data)
print(alpha.alpha, alpha.confidence_interval)
print(alpha.if_deleted.round(3))
```

### `AlphaResult`

| Attribute | Type | Description |
|---|---|---|
| `alpha`, `standardized_alpha` | float | Alpha and standardized alpha |
| `confidence_interval`, `confidence_level` | tuple, float | Feldt's (lower, upper) interval and its level |
| `n_items`, `n_obs` | int | Items and respondents used (rows without any response are dropped; psych counts every row) |
| `if_deleted` | DataFrame | Per item, `alpha` and `standardized_alpha` without it (NaN with two items) |

### `coefficient_omega`

```text
coefficient_omega(data, *, correlation="pearson") -> OmegaResult
```

Omega total of a one-factor model: ULS (minres) loadings $\lambda_j$ fitted to the item
correlation matrix $R$, and $\omega_t=1-\sum_j(1-\lambda_j^2)/\mathbf s^\top R\mathbf s$ with
$s_j=\operatorname{sign}(\lambda_j)$ (McDonald, 1999; Revelle & Zinbarg, 2009), psych's
`omega(nfactors = 1)$omega.tot` with its default `flip = TRUE`. Items that load negatively are
thus reversed (with a `FlexpycttWarning` and listed in `reversed_items`); reverse-score or drop
them first to get the omega of the total as scored. `correlation` is
`"pearson"` (pairwise-complete) or `"polychoric"` ([`polychoric`](#polychoric) with its defaults);
a matrix that is not positive definite is smoothed with a `NotPositiveDefiniteWarning`. At least
three items. Hierarchical omega is not provided.

**Example**

```python
omega = fp.coefficient_omega(ratings, correlation="polychoric")
print(omega.omega)
print(omega.loadings.round(3))
```

### `OmegaResult`

| Attribute | Type | Description |
|---|---|---|
| `omega` | float | $\omega_t$ |
| `loadings`, `uniquenesses` | Series | One-factor loadings (signed to a non-negative sum) and $1-\lambda_j^2$ |
| `correlation` | DataFrame | The correlation matrix the factor was fitted to (items as scored) |
| `reversed_items` | tuple of str | Items with a negative loading, reversed before computing `omega` |

### `distractor_analysis`

```text
distractor_analysis(data, *, key, n_groups=3) -> DataFrame
```

Option analysis of multiple-choice responses. Responses are scored with `key` (missing scores 0)
to give the total score $T$. One row per item and option (observed options and the key):
`item`, `option`, `is_key`, `n`, `proportion` (of the item's respondents), `point_biserial`
(choosing the option against the rest score $T - x_j$), `mean_score` (mean $T$ of those who chose
it) and `proportion_group_1` ... `proportion_group_<n_groups>`: the proportion choosing it in
total-score groups from low to high, cut at the quantiles of $T$ as R's
`cut(T, quantile(T, 0:G / G), include.lowest = TRUE)` (ties stay in one group). Raises
`SpecificationError` when the quantiles are not distinct (use fewer groups).

**Example**

```python
print(fp.distractor_analysis(raw, key=answer_key).round(3))
```
## Differential item functioning (observed scores)

Package: flexpyctt (`from flexpyctt import mantel_haenszel, ...`). DIF screening without an IRT
model: respondents are matched on an observed score and the groups are compared within each
matching-score level. For DIF tests based on a fitted multiple-group model, see
[`FitResult.dif`](#fitresult).

Arguments shared by the four functions:

| Argument | Default | Description |
|---|---|---|
| `data` | | Respondents x items (DataFrame or array). No missing values on the studied and matching items (drop those rows first) |
| `group` | | Group label of each respondent |
| `focal` | | Label of the focal group (`generalized_mantel_haenszel`: a list of labels). Every other respondent is in the reference group |
| `items` | `None` | Items to test (default: all) |
| `anchor_items` | `None` | Items whose total is the matching score (default: all). The studied item is always part of its own matching score |
| `matching` | `None` | An external matching variable (one value per respondent) instead of the total score; not with `anchor_items` or `purify` |
| `purify` | `False` | Purification: items flagged at one step leave the matching score of the next, until the flagged set repeats or `max_iter` is reached |
| `max_iter` | `10` | Maximum number of purification iterations |
| `p_adjust` | `"none"` | `"holm"` or `"BH"`: adjustment of the final p-values over the tested items. Purification uses unadjusted p-values |
| `alpha` | `0.05` | Significance level for `flagged`, purification and the ETS classes |

Each distinct matching-score value is a stratum (no thick matching).

### `mantel_haenszel`

```text
mantel_haenszel(data, *, group, focal, items=None, anchor_items=None, matching=None,
                purify=False, max_iter=10, p_adjust="none", alpha=0.05,
                continuity_correction=True, classification="ets") -> DIFResult
```

Mantel–Haenszel test for 0 / 1 items and two groups (Holland & Thayer, 1988). With $A_k, B_k$
the reference respondents answering correctly / incorrectly at matching score $k$, $C_k, D_k$
the focal ones and $T_k$ the number of respondents at $k$:

$$\chi^2_{MH}=\frac{\big(\lvert\sum_kA_k-\sum_kE(A_k)\rvert-\tfrac12\big)^2}{\sum_k\operatorname{Var}(A_k)},\qquad
\hat\alpha_{MH}=\frac{\sum_kA_kD_k/T_k}{\sum_kB_kC_k/T_k},\qquad \Delta_{MH}=-2.35\ln\hat\alpha_{MH}.$$

$\hat\alpha_{MH}>1$ ($\Delta_{MH}<0$) means the item favours the reference group. The SE of
$\ln\hat\alpha_{MH}$ is Phillips & Holland's (1987). `continuity_correction=False` drops the
$\tfrac12$. ETS classes (`classification="ets"`): **A** if $\lvert\Delta_{MH}\rvert<1$ or
$\chi^2_{MH}$ is not significant (on `adj_p`, so B and C items are always `flagged`), **C** if
$\lvert\Delta_{MH}\rvert\ge1.5$ and significantly greater than 1 by a one-sided test
($(\lvert\Delta_{MH}\rvert-1)/SE>z_{1-\alpha}$, 1.645 at `alpha=0.05`), **B** otherwise;
`classification="effect_size"` uses the thresholds 1 and 1.5 only (the codes difR prints).

`table` columns: `item`, `chi2`, `odds_ratio`, `log_odds_ratio`, `log_odds_ratio_se`, `delta`,
`delta_se`, `ets_class`, `p`, `adj_p`, `flagged`.

**Example**

```python
mh = fp.mantel_haenszel(data_mg, group=group, focal="focal", purify=True)
print(mh.table.round(3))
print(mh.flagged_items)
```

### `mantel`

```text
mantel(data, *, group, focal, items=None, anchor_items=None, matching=None, purify=False,
       max_iter=10, p_adjust="none", alpha=0.05) -> DIFResult
```

Mantel's (1963) test for ordered polytomous items and two groups: the sum of the focal group's
item scores against its expectation given the matching score ($df=1$; for 0 / 1 items it is
$\chi^2_{MH}$ without continuity correction). The effect size is the Liu & Agresti (1996)
cumulative common odds ratio, oriented like $\hat\alpha_{MH}$ (above 1 favours the reference
group; equal to $\hat\alpha_{MH}$ for 0 / 1 items), with Liu & Agresti's (1996, eq. 3) SE of
its log, which is valid both with a few large strata and with many small ones (as total-score
matching usually gives).

`table` columns: `item`, `chi2`, `df`, `cumulative_odds_ratio`, `log_cumulative_odds_ratio`,
`log_cumulative_odds_ratio_se`, `p`, `adj_p`, `flagged`.

**Example**

```python
ratings_group = np.repeat(["ref", "focal"], 500)
print(fp.mantel(ratings, group=ratings_group, focal="focal").table.round(3))
```

### `generalized_mantel_haenszel`

```text
generalized_mantel_haenszel(data, *, group, focal, items=None, anchor_items=None,
                            matching=None, purify=False, max_iter=10, p_adjust="none",
                            alpha=0.05) -> DIFResult
```

Generalized Mantel–Haenszel test (Somes, 1986; Penfield, 2001) for several focal groups
(`focal` is a list) and / or unordered categories: in each stratum the groups x categories table
is compared with its expectation given the margins, $df=(G-1)(C-1)$ for $G$ groups and $C$
observed categories. With one focal group and 0 / 1 items it is $\chi^2_{MH}$ without continuity
correction.

`table` columns: `item`, `chi2`, `df`, `p`, `adj_p`, `flagged`.

**Example**

```python
three_groups = np.repeat(["ref", "focal_1", "focal_2"], [400, 300, 300])
generalized = fp.generalized_mantel_haenszel(
    ratings, group=three_groups, focal=["focal_1", "focal_2"]
)
print(generalized.table.round(3))
```

### `logistic_dif`

```text
logistic_dif(data, *, group, focal, items=None, anchor_items=None, matching=None,
             purify=False, max_iter=10, p_adjust="none", alpha=0.05, kind="both",
             test="likelihood_ratio") -> DIFResult
```

Logistic-regression DIF for 0 / 1 items and two groups (Swaminathan & Rogers, 1990). With $S$
the matching score and $G$ the focal indicator, the models
$\operatorname{logit}P(x=1)=\beta_0+\beta_1S$ $(M_0)$, $+\beta_2G$ $(M_1)$ and $+\beta_3SG$
$(M_2)$ are fitted by maximum likelihood. `kind="both"` compares $M_0$ with $M_2$ ($df=2$),
`"uniform"` $M_0$ with $M_1$, `"non_uniform"` $M_1$ with $M_2$ ($df=1$); `test` is
`"likelihood_ratio"` or `"wald"` (on the added coefficients of the larger model). The effect
size is the difference of Nagelkerke's $R^2$ (Zumbo, 1999), with classes A / B / C by Zumbo &
Thomas (cut points 0.13, 0.26) and Jodoin & Gierl (0.035, 0.07) on $\Delta R^2$ alone. An
external `matching` may be continuous.

`table` columns: `item`, `chi2`, `df`, `delta_r2`, `zumbo_thomas_class`, `jodoin_gierl_class`,
`group_coefficient`, `group_coefficient_se`, `interaction_coefficient`,
`interaction_coefficient_se` (of $G$ and $SG$ in the larger model; NaN without such a term), `p`,
`adj_p`, `flagged`. A `ConvergenceWarning` is issued when a regression does not converge (for
example under separation).

**Example**

```python
logistic = fp.logistic_dif(data_mg, group=group, focal="focal", kind="uniform")
print(logistic.table.round(3))
```

### `DIFResult`

| Attribute | Type | Description |
|---|---|---|
| `table` | DataFrame | One row per tested item (columns above); `flagged` is `adj_p < alpha` |
| `flagged_items` | list[str] | Items flagged in `table` |
| `anchor_items` | list[str] | Items forming the matching score of the final step (empty with `matching`) |
| `n_iter`, `converged` | int, bool | Purification iterations and whether the flagged set repeated (`ConvergenceWarning` otherwise) |
| `flag_history` | DataFrame | Items flagged (unadjusted $p<$ `alpha`) at each step; row 0 is the first test |
| `method` | str | `"mantel_haenszel"`, `"mantel"`, `"generalized_mantel_haenszel"` or `"logistic"` |

---

## Information and reliability

Functions of a fitted model ([guide section 5](guide.md#information-expected-score-and-reliability)).
The information functions and `expected_score` work for unidimensional, confirmatory
multidimensional, bifactor and two-tier models
([guide section 14](guide.md#information-of-multidimensional-models)); `reliability` and the
summed-score functions raise `SpecificationError` for a multidimensional model, a latent
regression and a latent distribution other than `Normal`. For a model with testlet copulas
(`Model.with_copula`) the test information replaces the items of each testlet by the information of
its joint response, so an item's information is that of its response taken alone and the item
columns need not add up to the test information.

For a model with $D$ factors, `theta` is an array of shape `(T, D)`, a DataFrame whose columns are
exactly the factor names (in any order), or one point as a 1-D array of length $D$; results are
indexed by a `MultiIndex` whose level names are the factor names. For a unidimensional model
`theta` is a number or 1-D array and the index is named `theta`.

### `item_information`

```text
item_information(res, theta, *, direction=None, group=None) -> DataFrame
```

Fisher information of every item at the latent trait values `theta`,
$I_j(\theta)=\sum_kP_{jk}(\theta)\,(\partial\log P_{jk}(\theta)/\partial\theta)^2$ (Birnbaum, 1968;
Samejima, 1969), computed for every item model by automatic differentiation. It is what mirt's
`iteminfo()` returns. For a multidimensional model it is the directional information
$\mathbf u^\top\mathbf I_j(\boldsymbol\theta)\mathbf u$ along the unit vector
$\mathbf u$ = `direction` / ‖`direction`‖, with the item information matrix of
[`information_matrix`](#information_matrix) (Reckase & McKinley, 1991); mirt's
`iteminfo(..., degrees = )` is `direction=np.cos(np.radians(degrees))` when
$\sum_m\cos^2\alpha_m=1$ (mirt does not normalize the direction).

| Argument | Type | Description |
|---|---|---|
| `res` | `FitResult` | A fitted model |
| `theta` | float / array / DataFrame | Latent trait values (finite; see above) |
| `direction` | 1-D array of length $D$, optional | Direction in the latent space, normalized to length 1; required for a multidimensional model, not allowed for a unidimensional one |
| `group` | str, optional | Group name; required for a multiple-group model |

**Returns**: `DataFrame` with one row per point of `theta` and one column per item.

**Example**

```python
print(fp.item_information(res, theta).round(3))
```

### `test_information`

```text
test_information(res, theta, *, direction=None, group=None) -> DataFrame
```

Test information $I(\theta)=\sum_jI_j(\theta)$ and the conditional standard error
$1/\sqrt{I(\theta)}$ (mirt's `testinfo()`). For a multidimensional model, the directional test
information $\mathbf u^\top\mathbf I(\boldsymbol\theta)\mathbf u$ (mirt's `testinfo(..., degrees = )`)
and the standard error of the estimate of the composite $\mathbf u^\top\boldsymbol\theta$,
$\sqrt{\mathbf u^\top\mathbf I(\boldsymbol\theta)^{-1}\mathbf u}$, which equals $1/\sqrt{I(\theta)}$
in one dimension. This is not mirt's `plot(type = "SE")`, which draws $1/\sqrt{\mathbf u^\top\mathbf I\mathbf u}$
(`1 / np.sqrt(information)`). Arguments as for [`item_information`](#item_information).

**Returns**: `DataFrame` indexed like [`item_information`](#item_information) with the columns
`information` and `se` (infinite where the information is 0 or the information matrix is
singular).

**Example**

```python
print(fp.test_information(res, theta).round(3))
print(fp.test_information(res_mg, theta, group="focal").round(3))
```

### `information_matrix`

```text
information_matrix(res, theta, *, item=None, group=None) -> ndarray
```

Fisher information matrix
$\mathbf I_j(\boldsymbol\theta)=\sum_kP_{jk}\,\nabla_{\boldsymbol\theta}\log P_{jk}\,\nabla_{\boldsymbol\theta}\log P_{jk}^\top$
of one item, or the test information matrix $\sum_j\mathbf I_j$, at each point of `theta`
(Reckase, 2009), by automatic differentiation. It is mirt's `iteminfo(..., multidim_matrix = TRUE)`
(summed over items for the test).

| Argument | Type | Description |
|---|---|---|
| `res` | `FitResult` | A fitted model |
| `theta` | float / array / DataFrame | Latent trait values (finite; see above) |
| `item` | str, optional | Item name; by default the test information matrix |
| `group` | str, optional | Group name; required for a multiple-group model |

**Returns**: array of shape `(T, D, D)`, one symmetric positive semi-definite matrix per point,
rows and columns in the order of the model's factors (`(T, 1, 1)` for a unidimensional model).

**Example**

```python
grid = np.array([[-1.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
print(fp.information_matrix(res_2d, grid).shape)
print(fp.information_matrix(res_2d, grid, item="q1")[0].round(3))
```

### `expected_score`

```text
expected_score(res, theta, *, group=None) -> DataFrame
```

Expected item scores $E_j(\theta)=\sum_kk\,P_{jk}(\theta)$ and the test characteristic curve
$T(\theta)=\sum_jE_j(\theta)$, with categories scored $0,\dots,K_j-1$ as in the data (mirt's
`expected.item()` and `expected.test()`); $\theta$ is a vector for a multidimensional model.
Arguments `res`, `theta` and `group` as for [`item_information`](#item_information).

**Returns**: `DataFrame` indexed like [`item_information`](#item_information) with one column per
item and the column `total`. An item named `total` raises `SpecificationError`.

**Example**

```python
print(fp.expected_score(res, theta).round(3))
```

### `reliability`

```text
reliability(res, data=None, *, group=None, item_names=None) -> DataFrame
```

Marginal reliability and, with `data`, the empirical reliability of EAP scores.

- **Marginal**: $\bar\rho=\int\frac{\sigma^2I(\theta)}{\sigma^2I(\theta)+1}\,\phi(\theta;\mu,\sigma^2)\,d\theta$
  for a latent distribution $N(\mu,\sigma^2)$ and test information $I(\theta)$ (Green et al., 1984;
  Thissen & Wainer, 2001). It equals mirt's `marginal_rxx()` for $N(0,1)$ and does not change
  under a linear transformation of the latent scale. The integral is evaluated on 801 equally
  spaced points on $\mu\pm8\sigma$, whatever quadrature the model was fitted with.
- **Empirical**: $\hat\rho=s^2_{\hat\theta}/(s^2_{\hat\theta}+\overline{\mathrm{SE}^2})$ from the
  EAP scores and standard errors of the respondents in `data` (`score(data, method="EAP")`), with
  the sample variance $s^2_{\hat\theta}$ (denominator $N-1$). It is mirt's `empirical_rxx()`.
  Rows with missing responses are scored and included.

| Argument | Type | Description |
|---|---|---|
| `res` | `FitResult` | A fitted unidimensional model with `Normal` latent distributions |
| `data` | DataFrame / 2-D array, optional | Responses on the fitted items; adds the empirical reliability |
| `group` | array, optional | Group label of each row of `data` (required with `data` for a multiple-group model) |
| `item_names` | list[str], optional | Column names when `data` is an array |

**Returns**: `DataFrame` with one row per group (and a leading `group` column for a
multiple-group model): `marginal` and, with `data`, `empirical` (NaN for a group with fewer than
two respondents in `data`).

**Raises**: `SpecificationError` for a multidimensional model, a latent regression, an
`EmpiricalHistogram`, `DavidianCurve` or `NormalMixture` latent distribution, or `group` /
`item_names` without `data`.

**Example**

```python
print(fp.reliability(res).round(3))
print(fp.reliability(res, data).round(3))
```

---

## Summed scores

### `summed_score_table`

```text
summed_score_table(res) -> DataFrame
```

Summed-score EAP table of a fitted model (Thissen, Pommerich, Billeaud & Williams, 1995;
[guide section 7](guide.md#summed-score-eap)). For each summed score $s$, with the fitted
quadrature nodes $\theta_q$ and latent weights $w_q$ and the probability $L(s\mid\theta_q)$ of the
score from [`summed_score_distribution`](#summed_score_distribution):
$P(s)=\sum_qL(s\mid\theta_q)w_q$, the posterior mean
$\sum_q\theta_qL(s\mid\theta_q)w_q/P(s)$ and the posterior standard deviation. It is the table of
mirt's `fscores(method = "EAPsum", full.scores = FALSE)`, whose `expected` column is $N\,P(s)$.

**Returns**: `DataFrame` with one row per summed score $0,\dots,\sum_j(K_j-1)$ (per group and
score, with a leading `group` column, for a multiple-group model): `score`, `theta`, `se`,
`probability`.

**Raises**: `SpecificationError` for a multidimensional model, a latent regression or an
`EmpiricalHistogram`, `DavidianCurve` or `NormalMixture` latent distribution.

**Example**

```python
print(fp.summed_score_table(res).round(3))
```

### `summed_score_distribution`

```text
summed_score_distribution(probs, *, method="recursion", log=False) -> Array
```

Distribution of the summed score of independent item scores
([guide section 5](guide.md#summed-score-distribution)). `probs` has shape `(..., J, K)`: the
category probabilities of `J` items (each row sums to 1; items with fewer than `K` categories are
padded with zeros), for example an IRT model's category probabilities at one $\theta$; leading axes
are batch axes. The result has shape `(..., J * (K - 1) + 1)` with the probabilities of the summed
scores $0, \dots, J(K-1)$. For dichotomous items this is the Poisson-binomial distribution. The
function works inside `jax.jit` and `jax.vmap` and can be differentiated; values are not checked.

| `method` | What it is | Accuracy |
|---|---|---|
| `"recursion"` (default) | Lord–Wingersky recursion | Exact; small relative error in every probability, tails included |
| `"fft"` | Discrete Fourier transform of the characteristic function | Exact up to an absolute error of about `1e-16`; probabilities below about `1e-15` are not reliable |
| `"normal"` | Normal approximation with continuity correction | Dichotomous items only; need not sum to exactly 1 |
| `"refined_normal"` | Normal approximation with a skewness correction | Dichotomous items only; need not sum to exactly 1 |
| `"poisson"` | Poisson approximation | Dichotomous items only; useful when every probability is small |

`log=True` returns log probabilities. With `"recursion"` the recursion runs in log space and keeps
tail probabilities that would underflow to 0 (it is slower); for the other methods the logarithm
of the result is taken. Raises `SpecificationError` for a wrong shape, an unknown `method`, or an
approximation with `K != 2`.

**Example**

```python
p_correct = 1 / (1 + np.exp(-(np.outer(theta, bank["a"]) + bank["d"].to_numpy())))
probs = np.stack([1 - p_correct, p_correct], axis=-1)
distribution = fp.summed_score_distribution(probs)
print(probs.shape, distribution.shape)
print(np.asarray(distribution).round(3))
```

## IRT equating

### `irt_equate`

```text
irt_equate(new, old, *, method="true_score", new_items=None, old_items=None, link=None,
           new_group=None, old_group=None, population="new", synthetic_weight=None,
           se=False) -> IRTEquatingResult
```

Equate every summed score $x=0,\dots,X$ of a new form to the summed-score scale of an old form
once both are on one $\theta$ scale ([guide section 15](guide.md#equating-and-raw-to-scale-tables)).
The common scale is the old form's; with `link=` the new form's items are evaluated at
$(\theta-B)/A$. Every item model, single and multiple groups; multidimensional models with
`method="observed_score"` only.

- `"true_score"` (Lord, 1980; Kolen & Brennan, 2014, §6.5): $e_Y(x)=\tau_Y(\theta_x)$ with
  $\tau_X(\theta_x)=x$ on the test characteristic curves $\tau(\theta)=\sum_j\sum_kk\,P_{jk}(\theta)$,
  solved by safeguarded Newton. Scores at or below the sum of the lower asymptotes are equated
  linearly between $(0,0)$ and $(\tau_X^{\mathrm{lo}},\tau_Y^{\mathrm{lo}})$, and scores at or above
  the sum of the upper asymptotes linearly between $(\tau_X^{\mathrm{hi}},\tau_Y^{\mathrm{hi}})$ and
  the two maximum scores; their `theta` is $-\infty$ / $+\infty$.
- `"observed_score"` (Lord & Wingersky, 1984; Kolen & Brennan, 2014, §6.6): the model-implied
  summed-score distributions of both forms in the synthetic population
  $w_1\cdot\text{new}+(1-w_1)\cdot\text{old}$ (Lord–Wingersky recursion over each fitted latent
  distribution), equated by the equipercentile method of Kolen & Brennan (2014, ch. 2).

Validated against equateIRT and SNSequate (dichotomous 3PL / 2PL) and against references built
from mirt and the equate package (GRM, GPCM, 3PL, 2PL).

With $D>1$ factors, `"observed_score"` sums over each population's $D$-dimensional quadrature grid,
and a multidimensional `link` $\boldsymbol\theta_Y=\mathbf A\boldsymbol\theta_X+\boldsymbol\beta$ moves
the new population to $\mathbf A\boldsymbol\theta_q+\boldsymbol\beta$. Both fits need the same number
of factors and, without a `link`, the same factor names in the same order. `"true_score"` is not
available, because $\tau_X(\boldsymbol\theta)=x$ then holds on a whole curve or surface of
$\boldsymbol\theta$ and does not give one equated score. Bifactor and two-tier models are not
supported. No other implementation is known to compare with; the results are checked against
enumeration of all response patterns, the unidimensional computation and numerical derivatives.

With `se=True` the table gains `equated_se`, the delta-method standard error (Ogasawara, 2001,
2003) over the item parameters of both forms and, with `link=`, the linking constants and the
common-item parameters they depend on (from `link()`, `link_chain()` or `link_multiple()`). Each fit's `vcov` is
used; the same `FitResult` on both sides (or in the link) keeps its correlations, distinct fits
are independent calibrations, and the populations' quadrature weights are held fixed. Validated
against equateIRT `score(se = TRUE)` (true-score and observed-score, direct and chain links).

| Argument | Type | Description |
|---|---|---|
| `new` | `FitResult` | Fit containing the new form $X$ (unidimensional for `"true_score"`) |
| `old` | `FitResult` | Fit containing the old form $Y$ (may be `new`), with as many factors as `new` |
| `method` | `"true_score"` / `"observed_score"` | Equating method (default `"true_score"`) |
| `new_items`, `old_items` | list[str], optional | Items of each form (default: all items of the fit) |
| `link` | `LinkResult`, optional | `link(new, old)`: maps the scale of `new` onto that of `old` (as many factors as the fits; its groups must be `new_group` / `old_group`) |
| `new_group`, `old_group` | str, optional | Group of each form's parameters and population; required for a multiple-group fit |
| `population` | `"new"` / `"old"` / `"synthetic"` | Population of observed-score equating: $w_1=1$, $w_1=0$ or $w_1=$ `synthetic_weight` (default `"new"`; observed-score method only) |
| `synthetic_weight` | float, optional | Weight $w_1\in[0,1]$ of the new form's population; required with `population="synthetic"` and not allowed otherwise |
| `se` | bool | Add the column `equated_se` (default `False`). Needs the fits' `vcov` and, with `link=`, a link from `link()`, `link_chain()` or `link_multiple()` (also after `inverse()`) computed from fits with standard errors; otherwise `SpecificationError`. Not available for a rotated exploratory fit: use the unrotated one, which gives the same distributions |

**Returns**: [`IRTEquatingResult`](#irtequatingresult)

**Raises**: `SpecificationError` (unknown or duplicated items, missing or unknown group, fits with
different numbers of factors, a bifactor or two-tier model, a `link` that is not a `LinkResult` of
the same factors between these groups or lacks the new form's items, invalid `population` /
`synthetic_weight`, for the observed-score method a latent-regression fit, or, for the true-score
method, a multidimensional fit or a test characteristic curve that decreases),
`ConvergenceWarning` (the true-score solver did not converge).

**Example**

```python
equated = fp.irt_equate(form_y, form_x, link=linked)
print(equated.table.round(3))
observed = fp.irt_equate(form_y, form_x, link=linked, method="observed_score")
print(observed.table.round(3).head())
```

### `IRTEquatingResult`

| Attribute | Description |
|---|---|
| `table` | `DataFrame`: `score` (new form, $0..X$), `equated` (on the old form's summed-score scale), for the true-score method `theta` (on the old form's scale; $\pm\infty$ beyond the asymptotes), and with `se=True` `equated_se` |
| `method` | `"true_score"` / `"observed_score"` |
| `new_items`, `old_items` | Items of the two forms |
| `new_range`, `old_range` | Lower and upper asymptotes $(\tau^{\mathrm{lo}},\tau^{\mathrm{hi}})$ of the two test characteristic curves (NaN for multidimensional models) |
| `population`, `synthetic_weight` | Population and $w_1$ of observed-score equating (`None` for the true-score method) |
| `new_distribution`, `old_distribution` | `DataFrame`s `score`, `probability`: the model-implied distributions in the synthetic population (observed-score method; `None` otherwise) |

Methods: `summary(*, digits=4)`, `str()`, and an HTML view in Jupyter.

### `score_distribution`

```text
score_distribution(res, *, items=None, group=None) -> DataFrame
```

The model-implied summed-score distribution $f(x)=\sum_qL(x\mid\theta_q)w_q$ of a form (the
Lord–Wingersky likelihood of its items over the group's fitted latent distribution, any latent
family). For all items of a `Normal` fit it is the `probability` column of
[`summed_score_table`](#summed_score_table). Columns `score`, `probability`. `group` is required
for a multiple-group fit. Multidimensional fits are integrated over the $D$-dimensional quadrature
grid; bifactor, two-tier and latent-regression fits are not supported (`SpecificationError`).

**Example**

```python
print(fp.score_distribution(res).round(4))
```

### `scale_table`

```text
scale_table(res, *, slope, intercept, method="true_score", items=None, group=None,
            lowest=None, highest=None, n_digits=0, link=None, se=False) -> DataFrame
```

A raw-to-scale table: each summed score $x$ of a form gets $\theta(x)$, its standard error, and
the scale score $\min\{\max\{\text{slope}\cdot\theta+\text{intercept},\text{lowest}\},\text{highest}\}$.

| `method` | $\theta(x)$ | Standard error |
|---|---|---|
| `"true_score"` (default) | solves $\tau(\theta)=x$ on the form's test characteristic curve; $-\infty$ / $+\infty$ at or beyond its lower / upper asymptote | $I(\theta)^{-1/2}$ from the test information of the form's items (NaN where $\theta$ is infinite) |
| `"EAPsum"` | summed-score EAP under the group's fitted latent distribution | posterior SD |

`slope` must be positive; a missing bound is not applied (so an infinite $\theta$ gives an
infinite scale score). Columns `score`, `theta`, `theta_se`, `scale_score`, `scale_score_se`
($\text{slope}\cdot$`theta_se`, not clipped) and `scale_score_rounded` (NumPy `round` to
`n_digits`, half to even). Raises `SpecificationError` for a multidimensional or latent-regression model, unknown
items or group, a non-positive `slope`, `lowest >= highest`, a negative `n_digits`, or (true
score) a decreasing test characteristic curve.

With `link=` (a `LinkResult` whose source is `res`), $\theta$ is on the link's target scale, so a
new form's scores can be reported on a base form's scale. `se=True` adds `theta_conversion_se` and
`scale_score_conversion_se` ($\text{slope}\cdot$`theta_conversion_se`): the delta-method standard
errors of the conversion itself, from the estimation of the item parameters of `res` and, with a
link, of every fit the link was computed from. They are a different error from `theta_se` /
`scale_score_se` (a person's measurement error), so the two are reported separately. NaN where
$\theta$ is infinite. Needs `res.vcov` and, with a link, a link computed from fits with standard
errors.

**Example**

```python
print(fp.scale_table(res, slope=10.0, intercept=50.0, lowest=20.0, highest=80.0))
```

---

## Model comparison and simulation

### `compare_fits`

```text
compare_fits(*results, names=None) -> DataFrame
```

Information criteria and likelihood-ratio tests for two or more fits of the same data, ordered
from the most restricted model to the least restricted ([guide section 5](guide.md#comparing-models-aic-bic-likelihood-ratio-tests)).
With $\ell$ the marginal log-likelihood, $k$ the number of free parameters and $N$ the number of
respondents (the sum of the weights for a weighted fit):
$\mathrm{AIC}=-2\ell+2k$ (Akaike, 1974), $\mathrm{SABIC}=-2\ell+k\log\frac{N+2}{24}$ (Sclove,
1987), $\mathrm{HQ}=-2\ell+2k\log\log N$ (Hannan & Quinn, 1979), $\mathrm{BIC}=-2\ell+k\log N$
(Schwarz, 1978). Each row after the first is tested against the previous one by
$X^2=2(\ell_m-\ell_{m-1})$ on $\mathit{df}=k_m-k_{m-1}$ degrees of freedom (Wilks, 1938). This is
mirt's `anova(mod1, mod2, ...)`.

| Argument | Type | Description |
|---|---|---|
| `*results` | `FitResult` | Two or more fits of the same responses, most restricted first |
| `names` | list[str], optional | Labels for the `model` column (default `model1`, `model2`, ...) |

**Returns**: `DataFrame` with one row per fit: `model`, `n_params`, `loglik`, `aic`, `sabic`,
`hq`, `bic`, `x2`, `df`, `p`. `x2`, `df` and `p` are NaN in the first row; `p` is NaN when
`df <= 0`.

**Raises**: `SpecificationError` for fewer than two fits, an argument that is not a `FitResult`,
`names` that are not one distinct label per fit, or fits with different numbers of respondents.

**Warns**: `FlexpyirtWarning` when the number of parameters does not increase, when the
log-likelihood decreases while parameters are added, or when a fit has priors.

Nesting cannot be checked and is the caller's responsibility; no boundary correction is made
(a variance fixed at 0, fewer mixture components, `DavidianCurve` against `Normal`).

**Example**

```python
rasch_fit = fp.fit(fp.Model.uniform(fp.Rasch(), items=items), data)
print(fp.compare_fits(rasch_fit, res, names=["Rasch", "2PL"]))
```

### `simulate_responses`

```text
simulate_responses(source, *, n_obs=None, key, parameters=None, theta=None, group=None,
                   dependence=None, covariates=None) -> SimulatedData
```

Simulated item responses from a fitted model or from a `Model` with given item parameters
([guide section 5](guide.md#simulating-responses)). Each respondent's $\boldsymbol\theta_i$ is
drawn from their group's latent distribution (or taken from `theta`), and each response by
inversion of a uniform number, $X_{ij}=\min\{k: u_{ij}\le\sum_{c\le k}P_{jc}(\boldsymbol\theta_i)\}$
(Devroye, 1986). Latent draws: `Normal` with the fitted means, variances and correlations;
`NormalMixture` by component; `DavidianCurve` from its continuous density (inverse CDF on a fine
grid); `EmpiricalHistogram` at the quadrature nodes with the fitted weights (a discrete
distribution, as fitted). Every item model and every model structure (unidimensional,
`with_factors`, bifactor, two-tier, multiple groups) is supported.

| Argument | Type | Description |
|---|---|---|
| `source` | `FitResult` / `Model` | A fit (its estimates are used) or a specification |
| `n_obs` | int / dict[str, int], optional | Number of respondents; per group for a multiple-group model, or a mapping group → number. Required unless `theta` is given |
| `key` | `jax.Array` | JAX PRNG key (`jax.random.key(0)`); the same key gives the same data |
| `parameters` | DataFrame, optional | With a `Model` (required): an item bank as for `Model.fix_from()` in the slope–intercept parameterization, with every item parameter |
| `theta` | array, optional | Latent traits to use instead of draws: `(N,)` (or `(N, 1)`) for one factor, `(N, D)` otherwise; omit `n_obs` |
| `group` | array, optional | With `theta` (or `covariates`) for a multiple-group model: the group label of each row |
| `dependence` | dict[str, float], optional | With a `Model` that has testlet copulas (`Model.with_copula`), and then required: the dependence parameter of each testlet by name, within the copula family's bounds, the same in every group. Not allowed with a `FitResult` |
| `covariates` | DataFrame / array, optional | For a latent-regression fit (required then, unless `theta` is given): one respondent per row, $\boldsymbol\theta_i\sim N(\boldsymbol\mu_g+B_g^\top\mathbf x_i,\Sigma_g)$; omit `n_obs` |

From a `Model`, the latent distribution is the specification's: a `Normal`'s `mean` and `var`
(factor correlations 0) or a `NormalMixture`'s `means`, `variances` and `weights`.
`EmpiricalHistogram` and `DavidianCurve` have no shape before fitting, so they need `theta`.

**Returns**: [`SimulatedData`](#simulateddata).

**Raises**: `SpecificationError` for an invalid `key`,
`n_obs`, `theta`, `group`, `dependence` or `parameters` (for example an item parameter missing from
the bank), or `parameters` / `dependence` given with a `FitResult`.

Missing responses are not simulated: set entries of `responses` to NaN for a test design or a
missing-data mechanism.

**Example**

```python
simulated_fit = fp.simulate_responses(res, n_obs=500, key=jax.random.key(14))
print(simulated_fit.responses.head())
print(simulated_fit.theta[:5])

simulated_bank = fp.simulate_responses(
    spec, parameters=bank, theta=np.linspace(-2, 2, 5), key=jax.random.key(15)
)
print(simulated_bank.responses)

simulated_groups = fp.simulate_responses(
    res_mg, n_obs={"ref": 300, "focal": 200}, key=jax.random.key(16)
)
print(pd.Series(simulated_groups.group).value_counts())
```

### `SimulatedData`

Frozen dataclass returned by [`simulate_responses`](#simulate_responses).

| Attribute | Type | Description |
|---|---|---|
| `responses` | DataFrame | One `int64` column per item (the model's item names), codes `0..K-1`; accepted by `fit()` |
| `theta` | ndarray | Latent traits, `(N,)` for one factor or `(N, D)` |
| `group` | ndarray or None | Group label of each row (multiple-group model), else `None` |

---

## Plots

The numbers behind the figures ([guide section 5](guide.md#plots)) come from the functions
below, which return DataFrames (`wright_map_table` a named tuple of two);
`flexpyirt.plotting` draws them with matplotlib. All but `item_parameter_covariance` are for
unidimensional models and raise `SpecificationError` for a multidimensional one.

### `item_probabilities`

```text
item_probabilities(res, theta, *, items=None, group=None) -> DataFrame
```

Category probabilities (trace lines) $P_{jk}(\theta)=\Pr(Y_j=k\mid\theta)$, $k=0,\dots,K_j-1$,
of every item model (mirt's `probtrace()`).

| Argument | Type | Description |
|---|---|---|
| `res` | `FitResult` | A fitted unidimensional model |
| `theta` | float / 1-D array | Latent trait values (finite) |
| `items` | str / list[str], optional | Items to include (default: all) |
| `group` | str, optional | Group name; required for a multiple-group model |

**Returns**: `DataFrame` in long format, one row per item, category and `theta`: `item`,
`category`, `theta`, `probability`.

**Example**

```python
print(fp.item_probabilities(res, theta, items=["q1"]))
print(fp.item_probabilities(res_grm, theta, items=["r1"]).head(8))
```

### `empirical_item_curve`

```text
empirical_item_curve(res, data, *, items=None, n_bins=5, leave_item_out=True, group=None, item_names=None) -> DataFrame
```

Observed category proportions in bins of EAP $\theta$, beside the model (Bock, 1972; Yen, 1981).
For each item, the respondents who answered it are sorted by EAP score (ties in row order) and
cut into `n_bins` consecutive bins of $\lfloor n/B\rfloor$ respondents; of the remainder
$c=n\bmod B$, $\lfloor c/2\rfloor$ go to the first bin and the rest to the last, as in mirt's
`itemfit()`. By default each item is sorted by the EAP score from the other items (the item
treated as missing): with the item's own answer in the score, the points are steeper than the
curve even when the model holds. Per bin $b$ and category $k$: the mean EAP $\bar\theta_b$, the proportion
$O_{bk}$ of the bin's respondents in category $k$ and the model probability
$E_{bk}=P_{jk}(\bar\theta_b)$. With `leave_item_out=False`, $n_bO_{bk}$ and $n_bE_{bk}$ are the
tables of mirt's `itemfit(fit_stats = "X2", return.tables = TRUE)` without cell collapsing.

| Argument | Type | Description |
|---|---|---|
| `res` | `FitResult` | A fitted unidimensional model |
| `data` | DataFrame / 2-D array | Responses on the fitted items (NaN is missing; a respondent enters the bins of the items they answered) |
| `items` | str / list[str], optional | Items to include (default: all) |
| `n_bins` | int | Number of bins (mirt's `group.bins`, whose default is 10), default 5 |
| `leave_item_out` | bool | Sort each item by the EAP score from the other items (default `True`); `False` uses all items, as mirt does |
| `group` | array, optional | Group label of each row of `data` (required for a multiple-group model; bins are formed within each group) |
| `item_names` | list[str], optional | Column names when `data` is an array |

**Returns**: `DataFrame` with one row per item, bin and category: `item`, `bin` (1, ..., B),
`theta`, `n`, `category`, `observed`, `expected` (and a leading `group` column for a
multiple-group model).

**Raises**: `SpecificationError` also for `n_bins` that is not a positive integer or an item (in a
group) answered by fewer than `n_bins` respondents.

**Example**

```python
print(fp.empirical_item_curve(res, data, items=["q1"], n_bins=5))
```

### `wright_map_table`

```text
wright_map_table(res, data, *, group=None, item_names=None, method="EAP") -> WrightMapTable
```

Person scores and item locations of an item–person (Wright) map. Item locations are the
Thurstonian thresholds: for $k=1,\dots,K_j-1$ the $\theta$ where
$P(Y_j\ge k\mid\theta)=\sum_{c\ge k}P_{jc}(\theta)=1/2$ (Wright & Masters, 1982; TAM's
`tam.threshold()`). They are $b$ for 2PL / Rasch items and $b_k$ for GRM items; for 3PL / 4PL
items they are where the probability of a correct response is one half, and for GPCM / PCM items
they differ from the step difficulties. Found on $[-20, 20]$ (first crossing, bisection); NaN
without a crossing (e.g. a 3PL item with $g\ge1/2$). For nominal items the categories are taken
in the data's order.

| Argument | Type | Description |
|---|---|---|
| `res` | `FitResult` | A fitted unidimensional model |
| `data` | DataFrame / 2-D array | Responses on the fitted items |
| `group` | array, optional | Group label of each row of `data` (required for a multiple-group model) |
| `item_names` | list[str], optional | Column names when `data` is an array |
| `method` | `"EAP"` / `"MAP"` / `"WLE"` | Scoring method of the persons, default `"EAP"` |

**Returns**: [`WrightMapTable`](#wrightmaptable).

**Example**

```python
wright = fp.wright_map_table(res, data)
print(wright.persons.head())
print(wright.items)
```

### `WrightMapTable`

A named tuple of two DataFrames (`persons, items = wright_map_table(...)` unpacks it).

| Field | Description |
|---|---|
| `persons` | `theta` per respondent, with the index of `data` (and a leading `group` column for a multiple-group model) |
| `items` | One row per item threshold: `item`, `category` ($1,\dots,K_j-1$), `location` (with a leading `group` column and every group's thresholds for a multiple-group model) |

### `item_parameter_covariance`

```text
item_parameter_covariance(res, x="d", y="a", *, items=None, group=None) -> DataFrame
```

Each item's estimates of two parameters and their $2\times2$ sampling covariance, the block of
`res.vcov` at the two parameters' `free_id` (so it follows the fit's `se` method). Unlike the
other functions of this section it works for any model, multidimensional ones included. A fixed
parameter has variance and covariance 0.

| Argument | Type | Description |
|---|---|---|
| `res` | `FitResult` | A fitted model with `vcov` (`se` not `None`) |
| `x`, `y` | str | Parameter names as in `res.parameters["param"]`, default `"d"` and `"a"` |
| `items` | str / list[str], optional | Items to include (default: every item that has both parameters) |
| `group` | str, optional | Group name (default: every group of a multiple-group model) |

**Returns**: `DataFrame` with one row per item: `item`, `x`, `y` (estimates), `x_var`, `y_var`,
`covariance`, `correlation` (NaN when a variance is 0), and a leading `group` column for a
multiple-group model.

**Raises**: `SpecificationError` without `vcov`, for `x == y`, an unknown item or group, an
item without parameter `x` or `y`, or a slope of a rotated exploratory fit (its `vcov` leaves out
the slopes).

**Example**

```python
print(fp.item_parameter_covariance(res, x="d", y="a", items=["q1", "q2"]))
```

### `latent_density`

```text
latent_density(res, theta=None, *, group=None) -> DataFrame
```

The estimated density $f_g(\theta)$ of the latent trait of a unidimensional model.

- `Normal`, `DavidianCurve`, `NormalMixture`: the continuous density at the estimates, whose mean
  and variance are `mean` and `var` of `res.latent` (not the weights normalized on the quadrature
  grid).
- `EmpiricalHistogram`: steps $w_{gq}/h$ on the bin of width $h$ (the spacing of the grid) centred at
  each node, and 0 outside the grid. They integrate to 1 with the mean of `res.latent`; the variance
  is larger by $h^2/12$. No smoothing.

| Argument | Type | Description |
|---|---|---|
| `res` | `FitResult` | A fitted unidimensional model |
| `theta` | float / array, optional | Latent trait values (default: the nodes of the fitted grid) |
| `group` | str, optional | Group name (default: every group of a multiple-group model) |

**Returns**: `DataFrame` with one row per group and `theta`: `group`, `theta`, `density`.

**Raises**: `SpecificationError` for a multidimensional model, a latent regression (its density
depends on the covariates), an unknown group or a non-finite `theta`.

**Example**

```python
print(fp.latent_density(res, [-1.0, 0.0, 1.0]))
```

### `expected_score_difference`

```text
expected_score_difference(result, theta, *, items=None, focal=None) -> DataFrame
```

The difference $D_{fj}(\theta)=E_{fj}(\theta)-E_{rj}(\theta)$ of the expected item scores of each focal
group $f$ and the reference (first) group $r$ of a unidimensional multiple-group fit, and its sum
over the items (the test). Its signed and absolute means over the latent density are the effect sizes
of [`dif_effect_sizes`](#dif_effect_sizes).

| Argument | Type | Description |
|---|---|---|
| `result` | `FitResult` / `DIFScreenResult` | A multiple-group fit (for a `DIFScreenResult`, its `fit`) |
| `theta` | float / array | Latent trait values |
| `items` | str / list[str], optional | Items (default: every item); the test rows sum over them |
| `focal` | str / list[str], optional | Focal groups (default: every group but the first) |

**Returns**: `DataFrame` with one row per focal group, item and `theta`, the test rows last within
each group: `group`, `level` (`"item"` / `"test"`), `item` (`"test"` on the test rows), `theta`,
`reference`, `focal` (the expected scores) and `difference`.

**Raises**: `SpecificationError` for a single-group or multidimensional model, unknown groups or
items, the reference group as focal, or a non-finite `theta`.

**Example**

```python
print(fp.expected_score_difference(screen, [-1.0, 0.0, 1.0]))
```

### `flexpyirt.plotting`

```text
plot_item_curves(res, items=None, *, data=None, group=None, n_bins=5, leave_item_out=True, theta=None, item_names=None, ax=None) -> Figure
plot_information(res, items=None, *, standard_error=False, group=None, theta=None, ax=None) -> Axes
plot_expected_score(res, *, group=None, theta=None, ax=None) -> Axes
plot_wright_map(res, data, *, group=None, item_names=None, method="EAP", n_bins=30) -> Figure
plot_parameter_ellipses(res, x="d", y="a", *, items=None, group=None, radii=(1.0, 2.0), labels=True, ax=None) -> Axes
plot_common_items(screening, *, parameter=None, labels="flagged", ax=None) -> Figure
plot_latent_density(res, *, group=None, theta=None, normal_reference=False, ax=None) -> Axes
plot_dif_effects(result, items=None, *, level="item", focal=None, density="focal", theta=None, ax=None) -> Figure
plot_local_dependence(result, *, statistic=None, group=None, annotate=False, ax=None) -> Figure
```

Import with `from flexpyirt.plotting import ...`. Needs matplotlib (`pip install
"flexpyirt[plot]"`), imported when a function is called; without it the functions raise
[`MissingDependencyError`](#missingdependencyerror). They return matplotlib objects and never call
`plt.show()`. The default `theta` grid is 161 points on $[-4, 4]$.

| Function | Draws | Numbers from |
|---|---|---|
| `plot_item_curves` | One panel per item: $P(Y=1\mid\theta)$ for dichotomous items, every category for polytomous items; the observed proportions as points when `data` is given; one curve per group for a multiple-group model (the DIF plot). `ax=` for a single item. `group=` are row labels used with `data` | [`item_probabilities`](#item_probabilities), [`empirical_item_curve`](#empirical_item_curve) |
| `plot_information` | Test information, or the information of `items`; `standard_error=True` adds the SE on a second y axis (`ax.twinx()`; test information only, so not with `items`). `group=` is a group name (default: every group) | [`test_information`](#test_information), [`item_information`](#item_information) |
| `plot_expected_score` | Test characteristic curve, one line per group by default | [`expected_score`](#expected_score) (`total`) |
| `plot_wright_map` | Horizontal histogram of the person scores (`n_bins` bins) beside the item thresholds, sharing the $\theta$ axis | [`wright_map_table`](#wright_map_table) |
| `plot_parameter_ellipses` | Each item's estimates of `x` and `y` with nested ellipses $\{\xi:(\xi-\hat\xi)^\top\hat\Sigma^{-1}(\xi-\hat\xi)\le r^2\}$ for $r$ in `radii` (Mahalanobis radii; coverage $1-e^{-r^2/2}$, 39% and 86% for 1 and 2, shown in the legend), the inner one filled darker; one colour per group; `labels=` writes the item names. Any model with `vcov` | [`item_parameter_covariance`](#item_parameter_covariance) |
| `plot_common_items` | The common items of a `screen_common_items()` result: transformed source estimates ($b^*=Ab+B$, $a^*=a/A$) against target estimates, with the identity line; one panel for locations and one for slopes (locations only when every item is Rasch or PCM; `parameter="a"` / `"b"` for one). Different marks for items kept, flagged but kept, and removed; `labels=` chooses the items named (`"flagged"`, `"all"`, `"none"`). `ax=` for a single panel | [`screen_common_items`](#screen_common_items) (`table`) |
| `plot_latent_density` | The estimated latent density, one line per group by default; an `EmpiricalHistogram` as steps over its whole grid (`theta` cuts the range). `normal_reference=True` adds the normal density with the same mean and variance, dashed | [`latent_density`](#latent_density) |
| `plot_dif_effects` | One panel per item with the difference of the expected scores, focal minus reference, one line per focal group; `level="test"` for the sum over the items. The latent density that weights the effect sizes (`density="focal"` / `"reference"`) is shaded on its own scale, and the legend gives the signed and unsigned effect sizes. Default items: the flagged ones of a `DIFScreenResult`, or those whose estimates differ between the groups. `ax=` for a single panel | [`expected_score_difference`](#expected_score_difference), [`latent_density`](#latent_density), [`dif_effect_sizes`](#dif_effect_sizes) |
| `plot_local_dependence` | Item × item heat map of a `LocalDependenceResult` (`statistic="q3_star"` by default, `"q3"`, `"cramer_v"`; one panel per group, or `group=`) or a `JSIResult` (`"jsi"` by default, the removed item in rows; `"folded"`). White is 0 and all panels share one scale; the diagonal and pairs without a value are grey. `annotate=True` writes the values. `ax=` for a single panel | [`LocalDependenceResult`](#localdependenceresult), [`JSIResult`](#jsiresult) |

**Example**

```python
from flexpyirt import plotting

figure = plotting.plot_item_curves(res, ["q1", "q5"], data=data)
axes = plotting.plot_information(res, standard_error=True)
axes = plotting.plot_expected_score(res)
figure = plotting.plot_wright_map(res, data)
axes = plotting.plot_parameter_ellipses(res, items=items[:5])
```

---

## Classification

### `classification_accuracy`

```text
classification_accuracy(res, *, cut_scores, method="lee", scale=None, data=None, group=None,
                        item_names=None, score_method="EAP") -> ClassificationResult
```

Classification accuracy and consistency of cut scores
([guide section 7](guide.md#classification-accuracy-and-consistency)). The cuts
$c_1<\dots<c_C$ define the categories $h(v)=\#\{k: v\ge c_k\}=0,\dots,C$. At a true value
$\theta$ each method gives the probabilities $P_h(\theta)$ of the observed categories and a true
category $t(\theta)$:

- `"lee"` (Lee, 2010): $P_h(\theta)=\sum_{s:\,h(s)=h}L(s\mid\theta)$ with the Lord–Wingersky
  distribution of the summed score, $t(\theta)=h(\tau(\theta))$ with the expected summed score
  $\tau$. A non-integer cut $c$ puts the scores $s\ge\lceil c\rceil$ above it.
- `"rudner"` (Rudner, 2001, 2005): $P_h(\theta)=\Phi((c_{h+1}-\theta)/\mathrm{SE})-\Phi((c_h-\theta)/\mathrm{SE})$,
  $\mathrm{SE}=I(\theta)^{-1/2}$, $t(\theta)=h(\theta)$.

Over points $\theta_n$ with weights $w_n$ (the fitted quadrature and latent weights without `data`,
the "D" approach; the respondents' estimates with weights $1/N$ with `data`, the "P" approach;
Lathrop & Cheng, 2013), $A_{tk}=\sum_nw_n[t(\theta_n)=t]P_k(\theta_n)$ and
$B_{hk}=\sum_nw_nP_h(\theta_n)P_k(\theta_n)$ give accuracy $\sum_hA_{hh}$, consistency
$\sum_hB_{hh}$ and Cohen's kappa of consistency. These are cacIRT's `class.Lee()` / `class.Rud()`.

| Argument | Type | Description |
|---|---|---|
| `res` | `FitResult` | A fitted unidimensional model |
| `cut_scores` | float / array | Strictly increasing cuts. On the summed score in $(0, S_{\max}]$, selecting different scores |
| `method` | `"lee"` / `"rudner"` | Method (default `"lee"`) |
| `scale` | `"summed_score"` / `"theta"`, optional | Scale of the cuts; default the method's own. Otherwise converted through the test characteristic curve ($\tau(c)$ for Lee, $\tau^{-1}(c)$ for Rudner) |
| `data` | DataFrame / 2-D array, optional | Responses; averages over the respondents' estimates (P approach) |
| `group` | array, optional | Group label of each row of `data` (required with `data` for a multiple-group model) |
| `item_names` | list[str], optional | Column names when `data` is an array |
| `score_method` | `"EAP"` / `"MAP"` / `"ML"` / `"WLE"` | Estimates of the P approach (default `"EAP"`); Rudner's SE is always $I(\hat\theta)^{-1/2}$ |

**Returns**: [`ClassificationResult`](#classificationresult).

**Raises**: `SpecificationError` for a multidimensional model, an unknown `method` / `scale` /
`score_method`, invalid cuts, a summed-score cut outside the range of the test characteristic
curve (Rudner), `group` / `item_names` / `score_method` without `data`, or a non-finite estimate
in the P approach (ML on an extreme pattern).

**Example**

```python
classification = fp.classification_accuracy(res, cut_scores=[4, 7])
print(classification.summary)
print(classification.by_category.round(3))

rudner = fp.classification_accuracy(res, cut_scores=[0.0], method="rudner", data=data)
print(rudner.accuracy, rudner.consistency)
```

### `ClassificationResult`

Frozen dataclass returned by [`classification_accuracy`](#classification_accuracy). In a
multiple-group result every DataFrame has a leading `group` column (the two tables a
`(group, category)` row index).

| Attribute | Content |
|---|---|
| `method`, `scale`, `cut_scores`, `approach` | The settings (`approach` is `"D"` or `"P"`) |
| `summary` | One row per group: `accuracy`, `consistency`, `kappa` (and `n` for the P approach) |
| `by_category` | `category`, `true_proportion`, `proportion` (observed), `accuracy` (observed $=h$ given true $=h$), `consistency` (second $=h$ given first $=h$) |
| `by_cut` | `cut` (and `summed_score_cut` / `theta_cut` when converted), `accuracy`, `consistency`, `kappa`, `false_positive` (true below, observed at or above), `false_negative` |
| `conditional` | Per node (D) or respondent (P): `theta`, `weight`, `true_category`, `accuracy`, `consistency`, and `true_score` (Lee) or `se` (Rudner) |
| `accuracy_table` | $A$: joint probabilities of the true (rows) and observed (columns) categories |
| `consistency_table` | $B$: joint probabilities of the categories of two independent administrations |
| `accuracy`, `consistency`, `kappa` | Floats of a single-group result (`SpecificationError` for a multiple-group result) |

---

## Settings

### `BAEM`

```text
BAEM(tol=1e-4, max_iter=2000, m_step_newton_steps=3, squarem=False, m_step_scale="natural",
     asymptote_m_step="joint", anderson=False,
     warmup_dtype=None, e_step_dtype=None)
```

| Argument | Description |
|---|---|
| `tol` | Converged when the largest absolute change of the free parameters between successive accepted iterates is below this (same definition as mirt's `TOL`) |
| `max_iter` | Maximum number of accepted iterations; reaching it gives a `ConvergenceWarning` |
| `m_step_newton_steps` | Newton steps per M-step; no step decreases the expected log-likelihood |
| `squarem` | Enable SQUAREM scheme S3 acceleration (Varadhan & Roland, 2008) with a monotonicity/feasibility safeguard (default `False`) |
| `m_step_scale` | `"natural"` (default): M-step Newton on the natural scale with bounds, reaching boundary solutions exactly. `"unconstrained"`: Newton on $\operatorname{logit}$ / $\log$ scales of the parameters with a bound ($g$, $u$, latent variances, factor correlations, slopes bounded by a prior or an edited bound); unbounded parameters are not transformed. Same objective and interior solution; estimates, table, priors and SEs stay on the natural scale; a boundary solution is only approached ([guide section 4](guide.md#4-fitting)) |
| `asymptote_m_step` | M-step of 3PL / 4PL items. `"joint"` (default): Newton on $(a, d, g, u)$ jointly. `"mixture"`: the mixture reformulation (EMM; Zheng, Meng, Guo & Liu, 2018), with closed-form asymptotes and a weighted 2PL fit of $(a, d)$. Same maximum, priors and SEs, but many more iterations ([guide section 4](guide.md#4-fitting)) |
| `anderson` | Enable Anderson acceleration of EM (Anderson, 1965; Henderson & Varadhan, 2019): the last five EM steps, on the $\log$ scale for parameters with one bound and the natural scale for the others, one EM evaluation per iteration, restarting from the EM step whenever a proposal leaves the bounds or lowers the log posterior. Cannot be combined with `squarem` (default `False`; [guide section 4](guide.md#4-fitting)) |
| `warmup_dtype` | `None` (default) or `"float32"`: run EM in `float32` until the largest change is below `warmup_tol` $=\max(10\,\mathtt{tol},10^{-3})$, then in `float64` on the original problem until it is below `tol`. Estimates, log-likelihood and SEs come from the `float64` stage and agree with a fit without warmup to about `tol`; `FitResult.n_warmup_iter` counts the `float32` iterations. Pays off on hardware with slow `float64` (GPUs), not on a CPU. Needs `jax_enable_x64` ([guide section 4](guide.md#4-fitting)) |
| `e_step_dtype` | **Experimental.** `None` (default), `"float16"` or `"bfloat16"`: compute the E-step products over response patterns, items and quadrature points with operands rounded to this 16-bit type, summed in the precision of the fit. The M-step, the latent distribution, the reported log-likelihood (recomputed at the estimates) and the SEs stay in that precision. Estimates differ from a full-precision fit by about $10^{-3}$ (`float16`) or $10^{-2}$ (`bfloat16`) whatever `tol` is. Emits `ExperimentalWarning`; not with `warmup_dtype`, `n_starts > 1`, item designs, bifactor / two-tier models or `Quadrature.adaptive_qmc()` ([guide section 4](guide.md#4-fitting)) |

**Example**

```python
res_squarem = fp.fit(spec, data, method=fp.BAEM(tol=1e-6, squarem=True), se=None)
print(res_squarem.n_iter, res_squarem.n_em_evaluations, res.n_iter)
```

### `MHRM`

```text
MHRM(n_burn_in=150, n_sem_cycles=100, max_cycles=2000, stopping=None, tol=None, gain=(0.1, 0.75),
     initial_gain=0.2, n_mh_steps=5, target_acceptance=None, n_se_cycles=1000,
     sampler="random_walk", loglik="quadrature", n_loglik_points=1000)
```

Metropolis–Hastings Robbins–Monro estimation (Cai, 2010), passed as
`fit(spec, data, method=MHRM(), key=jax.random.key(0))`. Each cycle imputes the latent traits by
random-walk Metropolis (one chain per respondent) and takes a stochastic Newton step on the
complete-data log-likelihood. Stages I and II take $\boldsymbol\eta+\gamma_0\operatorname{clip}(
\mathbf H^{-1}\mathbf s,\pm1)$; stage III starts from the mean of the stage-II iterates and uses
the Robbins–Monro update $\boldsymbol\Gamma_k=\boldsymbol\Gamma_{k-1}+\gamma_k(\mathbf H_k-
\boldsymbol\Gamma_{k-1})$, $\boldsymbol\eta_k=\boldsymbol\eta_{k-1}+\gamma_k\boldsymbol\Gamma_k^{-1}
\mathbf s_k$ with $\gamma_k=(g_1/k)^{g_2}$. The defaults are mirt's, except for the stopping rule. For
multidimensional models (one or more groups) with normal latent distributions (exploratory or confirmatory, latent
correlations free or fixed) and 2PL, GRM and GPCM items; other models raise `SpecificationError`,
as do priors, `weights` / `cluster`, `covariates`, `n_starts > 1`, item designs, latent
regressions, testlet copulas and unidimensional, bifactor and two-tier models.
The result's `loglik` is the marginal log-likelihood at the estimates on its quadrature (by default
the product grid for up to 3 factors, `Quadrature.qmc()` for 4–5 and `Quadrature.adaptive_qmc()`
beyond), on which scores and the other methods run. `bootstrap()` refits every replicate by
MH-RM, one at a time, with a key split from its `key` (so the bootstrap SEs include MH-RM's Monte
Carlo error, like the estimates); `profile_ci()` profiles the likelihood on the result's
quadrature by BA-EM, which gives the BA-EM fit's interval there (not with
`Quadrature.adaptive_qmc()`). `history` adds the columns `stage`, `gain`, `acceptance`, `proposal_scale` and
`complete_loglik`. The estimates carry Monte Carlo error (with the defaults, about 0.1–0.3 standard
errors for well-determined parameters and more for weakly determined ones); a smaller `tol` reduces
it at the cost of more cycles.

| Argument | Description |
|---|---|
| `n_burn_in` | Stage-I cycles (mirt `BURNIN`); the proposal scale is tuned during them |
| `n_sem_cycles` | Stage-II cycles (mirt `SEMCYCLES`), averaged to start stage III |
| `max_cycles` | Maximum stage-III cycles (mirt `NCYCLES`); reaching it gives a `ConvergenceWarning` |
| `stopping` | The stopping rule of stage III. `"relative"` (default) takes the mean Newton step over the second half of the $K$ stage-III cycles so far, $u_k=(\eta_{K,k}-\eta_{h,k})/(s_k\sum_{j=h+1}^K\gamma_j)$ with $h=\lfloor K/2\rfloor$ and the complete-data standard error $s_k=\sqrt{[\boldsymbol\Gamma_K^{-1}]_{kk}}$: converged when the root mean square of $u_k$ over the parameters is below `tol` and the largest $\lvert u_k\rvert$ below three times `tol`. It is checked every 50 cycles from the 100th on and means the same whatever the number of respondents. `"absolute"` is mirt's rule: the largest absolute parameter change is below `tol` on three consecutive cycles. The changes shrink with the gain and with the number of respondents, so with a large sample it can report convergence far from the maximum, for example when factors are highly correlated |
| `tol` | Tolerance of the rule: standard errors for `"relative"` (default 0.25), units of the parameters for `"absolute"` (default 0.001, mirt's MH-RM `TOL`). Up to version 0.5 `tol` always belonged to `"absolute"`, so `tol` without `stopping` gives a `FlexpyirtWarning`; name the rule to silence it |
| `gain` | $(g_1, g_2)$ of the stage-III gain $(g_1/k)^{g_2}$, $0.5<g_2\le1$ (mirt `gain`) |
| `initial_gain` | Gain $\gamma_0$ of stages I and II |
| `n_mh_steps` | Metropolis steps per respondent and cycle (mirt `MHDRAWS`) |
| `target_acceptance` | Acceptance rate the proposal scale is tuned towards in stage I; by default 0.3 for the random walk and 0.574 for MALA (Roberts & Rosenthal, 1998) |
| `n_se_cycles` | Cycles at the estimate for the Louis information of `se="louis"`: $\hat{\mathbf I}=\overline{\mathbf H}-\sum_i\widehat{\operatorname{Cov}}(\mathbf s_i)$, the mean complete-data information minus the sum of the per-respondent score covariances (Louis, 1982) |
| `sampler` | `"random_walk"` (default) or `"mala"`. `"mala"` draws the latent traits by the Metropolis-adjusted Langevin algorithm (Roberts & Tweedie, 1996; Oka, Chen & Moustaki, 2025): the proposal $\boldsymbol\theta^*=\boldsymbol\theta+h\nabla\ell_i(\boldsymbol\theta)+\sqrt{2h}\,\mathbf z$ follows the gradient of the respondent's complete-data log-likelihood $\ell_i$ and is accepted with the Metropolis–Hastings ratio of this non-symmetric proposal. The tuned scale is then the step size $h$ (reported as `proposal_scale`); the parameter updates are the same |
| `loglik` | How the result's `loglik` is obtained: `"quadrature"` evaluates it on the result's quadrature; `"importance"` estimates it by importance sampling with `n_loglik_points` draws per respondent from a normal proposal centred at the mean of the respondent's chain, with the curvature of the complete-data log-likelihood there as its precision, and corrects the first-order bias of the logarithm (a `FlexpyirtWarning` reports a Monte Carlo standard error above 1); `None` skips it, and then `loglik`, `aic` and `bic` are NaN and `compare_fits()` raises. The quadrature evaluation is slow or infeasible with many factors and respondents. Default: `"quadrature"` |
| `n_loglik_points` | Draws per respondent for `loglik="importance"`; the Monte Carlo standard error falls as its inverse square root |

### `SOMALA`

```text
SOMALA(batch_size=None, batch_sampling="permutation", n_burn_in=50, max_epochs=2000, stopping=None, tol=None,
       window=50, n_consecutive=None, n_average=None, gain=(1.0, 0.51), n_steps=1, step_size=None, target_acceptance=None,
       n_se_cycles=1000, loglik=None, n_loglik_points=1000)
```

Stochastic optimisation by MALA with minibatches, after Oka, Chen & Moustaki (2025), passed as
`fit(spec, data, method=SOMALA(batch_size=500), key=jax.random.key(0))`. The latent traits are
drawn by the Metropolis-adjusted Langevin algorithm (see `sampler="mala"` of [`MHRM`](#mhrm)),
and the parameters move along a stochastic gradient of the complete-data log-likelihood. An
epoch is a pass over a random permutation of the respondents cut into $B$ batches of
`batch_size`; for each batch $S$ only its respondents are redrawn and

$$\boldsymbol\eta\leftarrow\boldsymbol\eta+\frac{\gamma_t}{B}\operatorname{clip}\Big(
\mathbf C^{-1}\frac1n\sum_{i\in S}\nabla_{\boldsymbol\eta}\ell_i(\boldsymbol\theta_i;
\boldsymbol\eta),\pm1\Big),\qquad\gamma_t=g_1t^{-g_2},$$

where $t$ is the epoch and $\mathbf C$ the running complete-data information per respondent: its
diagonal for the item parameters, and the whole block for the means, variances and correlations
of the latent distribution, which are strongly tied to each other (it is updated once per
epoch). The estimate is the Polyak–Ruppert average (Polyak & Juditsky, 1992; Ruppert, 1988)
of the parameters over every update of the last `n_average` epochs. The scaling of the step (the
preconditioner $\mathbf C$ and the division by $B$) differs from the paper's, whose updates have no
preconditioner. A fully free correlation matrix is updated through the rows of its Cholesky
factor, renormalised to unit length, so that it stays a correlation matrix.

A confirmatory model for which no `table` is passed starts from a linear factor model with the
same loading pattern, fitted to the correlations of the responses: each respondent's traits are
drawn given their responses under that model, and the parameters start at the values that fit
those traits best. This shortens the first epochs considerably when the factors are many. With a
`table`, its `value` column is the start, and an exploratory model starts from the usual starting
values. The models, the result's `loglik` and
quadrature, and `se="louis"` are those of [`MHRM`](#mhrm), and so are `bootstrap()` (every
replicate is refitted by SOMALA with the fit's settings, starting from the estimates) and
`profile_ci()` (BA-EM on the result's quadrature; not with `Quadrature.adaptive_qmc()`, the
default from six factors on). `history` has one row per epoch, with the columns `stage`
(1 burn-in, 2 afterwards), `gain`, `acceptance`, `step_size` and `complete_loglik` (per
respondent). The estimates carry Monte Carlo error, which a longer average (`n_average`)
reduces.

| Argument | Description |
|---|---|
| `batch_size` | Respondents per parameter update; `None` uses all of them (one update per epoch) |
| `batch_sampling` | How the batches of an epoch are drawn. `"permutation"` (default) cuts one random permutation of the respondents, so nobody is in two batches of an epoch. `"independent"` draws each batch afresh from all respondents without replacement, as the paper's code does; a respondent may then be in several batches of an epoch or in none |
| `n_burn_in` | Epochs at the start during which the MALA step size is tuned; they are not averaged |
| `max_epochs` | Maximum epochs after the burn-in; reaching it gives a `ConvergenceWarning` |
| `stopping` | The stopping rule. `"relative"` (default) compares the means $\bar\eta_{1k}$ and $\bar\eta_{2k}$ of the first and the second half of the last `n_average` epochs, the ones the estimate averages: converged when the root mean square over the parameters of $(\bar\eta_{2k}-\bar\eta_{1k})/s_k$ is below `tol` and the largest absolute value below three times `tol`, where $s_k=\sqrt{[\mathbf C^{-1}]_{kk}/N}$ is the complete-data standard error. It means the same whatever the number of respondents. `"absolute"` is the rule of the paper: the largest absolute difference between the parameter means of adjacent windows of `window` epochs is below `tol`; it is hard to reach when the sample is small, and stops early when the sample is large |
| `tol` | Tolerance of the rule: standard errors for `"relative"` (default 0.5), units of the parameters for `"absolute"` (default 0.05). Up to version 0.5 `tol` always belonged to `"absolute"`, so `tol` without `stopping` gives a `FlexpyirtWarning`; name the rule to silence it. At the limit of `max_epochs` the `ConvergenceWarning` gives the value reached |
| `window` | Epochs between two checks of the rule (and per window of `"absolute"`) |
| `n_consecutive` | Checks in a row that must pass; by default 1 for `"relative"` and 10 for `"absolute"` |
| `n_average` | Epochs averaged into the estimate; by default 500 for `"relative"` and `window * n_consecutive` for `"absolute"`. The relative rule is first checked after this many epochs |
| `gain` | $(g_1, g_2)$ of the gain $\gamma_t=g_1t^{-g_2}$ of an epoch, $0.5<g_2\le1$ |
| `n_steps` | MALA steps per respondent in a batch |
| `step_size` | MALA step size $h$. By default it starts at 0.1, is tuned towards `target_acceptance` during the warm-up and the burn-in, and afterwards with the decaying gain; a given value is kept fixed |
| `target_acceptance` | Acceptance rate the step size is tuned towards; 0.574 by default (Roberts & Rosenthal, 1998) |
| `n_se_cycles` | Cycles at the estimate for the Louis information of `se="louis"` |
| `loglik` | How the result's `loglik` is obtained: `"quadrature"` evaluates it on the result's quadrature; `"importance"` estimates it by importance sampling with `n_loglik_points` draws per respondent from a normal proposal centred at the mean of the respondent's chain, with the curvature of the complete-data log-likelihood there as its precision, and corrects the first-order bias of the logarithm (a `FlexpyirtWarning` reports a Monte Carlo standard error above 1); `None` skips it, and then `loglik`, `aic` and `bic` are NaN and `compare_fits()` raises. The quadrature evaluation is slow or infeasible with many factors and respondents. Default: `None` |
| `n_loglik_points` | Draws per respondent for `loglik="importance"`; the Monte Carlo standard error falls as its inverse square root |

**Example**

```python
res_mhrm = fp.fit(two_factor, data_2d, method=fp.MHRM(), key=jax.random.key(17), se=None)
print(res_mhrm.items[["item", "a1", "a2", "d"]].round(2))
print(res_2d.items[["item", "a1", "a2", "d"]].round(2))
```

### `Quadrature`

```text
Quadrature.equispaced(n_points=61, *, bounds=(-6.0, 6.0))
Quadrature.default(n_factors=1, *, bounds=(-6.0, 6.0))
Quadrature.gauss_hermite(n_points=21)
Quadrature.qmc(n_points=5000, *, mean=None, cov=None)
Quadrature.adaptive_qmc(n_points=2048, *, sequence="sobol", max_stages=100, stage_tol=0.01,
                        stage_iterations=10, proposal_scale=None)
quadrature.with_proposal(mean, cov)
```

An equally spaced quadrature grid (endpoints included), extended to a Cartesian product grid in
2–3 dimensions. `Quadrature.default(n_factors)` matches mirt's defaults: 61 points for 1 factor,
31 per dimension ($31^2 = 961$) for 2 factors, and 15 per dimension ($15^3 = 3{,}375$) for 3
factors on $[-6, 6]$. `nodes()` returns the 1-D axis of shape `(n_points,)`; `grid(n_factors)`
returns the product grid of shape `(n_points**n_factors, n_factors)`. At least 3 points per
dimension; limits must be finite with `lower < upper`.

`Quadrature.gauss_hermite(n_points)` uses the Gauss–Hermite nodes $\sqrt2\,x_q$ (3–200 per
dimension, product rule in 2–3 dimensions) for `Normal` latent distributions, reweighted for the
estimated mean and covariance; `base_log_weights(n_factors)` returns the fixed
per-node log weights (0 for equispaced grids). Also used by `NormalMixture` (each component gets
the weights of a `Normal` with its mean and variance). Not available with `EmpiricalHistogram` or
`DavidianCurve`.

`Quadrature.qmc(n_points)` uses `n_points` fixed quasi-Monte Carlo nodes (Halton points mapped
through $\Phi^{-1}$) in place of a product grid, for multidimensional `Normal` models with up to 6
factors (the default of `MHRM` for 4 or 5; not for unidimensional, bifactor or two-tier models).
Six factors need at least 16,384 points, and tests of 60 or more items about 65,536;
`grid(n_factors)` returns the nodes. With `mean` and `cov` (both or neither) the nodes are moved to
$N(\mathbf m, \mathbf C)$ and reweighted by the ratio of the latent density to that proposal;
`with_proposal(mean, cov)` returns the same grid with such a proposal. Without them `fit()` fits
once on $N(\mathbf 0, \mathbf I)$ nodes and refits on nodes moved to the fitted latent mean and
covariance.

`Quadrature.adaptive_qmc(n_points)` gives every response pattern its own `n_points` nodes
(scrambled `"sobol"` or `"halton"` `sequence`), centred at the pattern's posterior mean with the
Cholesky factor of its posterior covariance (Schilling & Bock, 2005), for 2 to 9 factors, one or
more groups and `Normal` latent distributions. The nodes are fixed within a stage of at most
`stage_iterations` iterations and recentred at the current estimate between stages (at most
`max_stages`) until a stage gains less than `stage_tol`. `proposal_scale` widens the proposal
(default 1.2, or 1.5 when a latent variance or correlation is free; the default of `MHRM` beyond 5 factors). It has no shared nodes, so
`nodes()`, `grid()` and `base_log_weights()` raise `SpecificationError`.

**Example**

```python
res_gh = fp.fit(spec, data, quadrature=fp.Quadrature.gauss_hermite(21), se=None)
res_wide = fp.fit(spec, data, quadrature=fp.Quadrature.equispaced(101, bounds=(-8.0, 8.0)), se=None)
print(res.loglik, res_gh.loglik, res_wide.loglik)
```

---

## Exceptions and warnings

### `flexpyirt.errors`

Import with `from flexpyirt.errors import ...`.

**Example**

```python
try:
    fp.fit(spec, data.drop(columns="q1"))
except fp.errors.SpecificationError as error:
    print(error)
```

#### `FlexpyirtError`

Base class of every exception flexpyirt raises on purpose.

`SpecificationError` and the warning classes are shared with flexpyctt (defined in
`flexpyctt.errors` and re-exported here), and `FlexpyirtError` / `FlexpyirtWarning` are the same
classes as flexpyctt's bases `FlexpycttError` / `FlexpycttWarning`. Catching flexpyirt's classes
therefore also catches what a flexpyctt function raises.

#### `SpecificationError`

The specification and data disagree: missing or extra columns, out-of-range values, categories
that never occur, fixing unknown items or parameters, invalid ParameterTable edits, unknown group
labels and so on. Raised before estimation. Subclass of `ValueError`.

#### `IdentificationError`

The scale is not identified, e.g. a focal group's mean or variance is estimated without anchors,
or a single group's mean is estimated without fixed items. Raised before estimation. Subclass of
`ValueError`.

#### `MissingDependencyError`

An optional dependency is not installed, e.g. matplotlib for `flexpyirt.plotting` (install
`flexpyirt[plot]`). `import flexpyirt` never needs it. Subclass of `ImportError`.

#### `PrecisionError`

No longer raised: flexpyirt computes in `float32` when JAX's 64-bit floating point is disabled (see
[`PrecisionWarning`](#precisionwarning)). Kept so that `except PrecisionError` still imports.
Subclass of `RuntimeError`.

#### `PrecisionWarning`

Emitted once per Python process: when JAX runs in 32-bit mode (`jax_enable_x64` off), so flexpyirt
computes in `float32`; and when it computes in `float64` on a GPU or TPU, where `float32` is usually
much faster. To compute in `float64`, call `jax.config.update("jax_enable_x64", True)` before any
JAX array is created; to compute in `float32`, leave it off. Subclass of `FlexpyirtWarning`.

#### `FixedLatentWarning`

Emitted by `fit()` when items are fixed with `Model.fix()` / `fix_from()` while the reference group's
latent mean or variance is still fixed (by default $N(0, 1)$). Fixed items already set the scale, so
free them with `with_latent(Normal.free())` (with groups, in `with_groups()`; multidimensional
models, through the `free` column of `parameter_table()`). Filter the warning if the restriction is
intended. Subclass of `FlexpyirtWarning`.

#### `FlexpyirtWarning`

Base class of every warning flexpyirt emits (subclass of `UserWarning`). Emitted directly when the
information matrix is not positive definite, when a focal group's mean is linked by a single
parameter, or when `FitResult.aic` / `FitResult.bic` is accessed on a model with active priors.

#### `ConvergenceWarning`

EM did not converge within `max_iter`, or SQUAREM fell back to plain EM frequently (at least 5
full fallbacks to $\theta_2$ and more than 50% of iterations). Also emitted when `MHRM` reaches
`max_cycles` or `SOMALA` reaches `max_epochs`, and when a link or the true-score solver of
`irt_equate()` does not converge.

#### `HeywoodWarning`

Emitted after fitting when a free item parameter ends within `1e-4` of a finite bound (e.g. `g`
near 0 or `u` near 1 in 3PL/4PL) or a free slope has $|a| > 20$, naming every affected item; also
for a degenerate `NormalMixture` solution (a component with weight below `1e-3`, standard
deviation below half the grid spacing, or mean outside the grid, or two coinciding components).

#### `NotPositiveDefiniteWarning`

Emitted by `polychoric()` when the pairwise matrix is not positive definite and `smooth=True` smoothed it.

#### `ScreeningWarning`

Emitted by `screen_common_items()` when purification stops while kept anchor items are still
flagged: `max_iter` removal steps were used, or a removal would leave fewer than `min_items` items.
