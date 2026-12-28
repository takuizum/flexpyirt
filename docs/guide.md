# User guide

English | [日本語](guide.ja.md)

How to specify, fit and interpret IRT models with flexpyirt. The code on this page runs top to
bottom as one script. For the arguments of each function, see the [API reference](reference.md);
for the models and algorithms behind them, see [Theory](theory.md).

1. [Setup](#1-setup)
2. [Data format](#2-data-format)
3. [Specifying a model](#3-specifying-a-model)
4. [Fitting](#4-fitting)
5. [Reading the results](#5-reading-the-results)
6. [Standard errors](#6-standard-errors)
7. [Scoring](#7-scoring)
8. [Latent distributions and identification](#8-latent-distributions-and-identification)
9. [Multiple groups](#9-multiple-groups)
10. [Fixed item parameter calibration (FIPC)](#10-fixed-item-parameter-calibration-fipc)
11. [Priors and MAP estimation](#11-priors-and-map-estimation)
12. [Editing the ParameterTable](#12-editing-the-parametertable)
13. [Choosing the quadrature grid](#13-choosing-the-quadrature-grid)
14. [Confirmatory multidimensional models](#14-confirmatory-multidimensional-models)
15. [Scale linking](#15-scale-linking)
16. [Polychoric correlations](#16-polychoric-correlations)
17. [Number of dimensions](#17-number-of-dimensions)
18. [Local dependence and the dimensionality report](#18-local-dependence-and-the-dimensionality-report)
19. [DETECT](#19-detect)
20. [User-defined item models](#20-user-defined-item-models)
21. [Classical item analysis](#21-classical-item-analysis)
22. [Copula models](#22-copula-models)
23. [Errors and warnings](#23-errors-and-warnings)

## 1. Setup

flexpyirt computes in the floating-point precision JAX runs in: 64-bit (`float64`) when
`jax_enable_x64` is on, 32-bit (`float32`) otherwise, which is JAX's default. The JAX setting
belongs to you, so the library never changes it. The examples here enable it, as the line below
does, before any JAX array is created:

- **`float64`** is what the comparisons with R mirt are made in. Use it to reproduce mirt to many
  digits, and for likelihood-ratio tests between models whose log-likelihoods differ by less than
  about 0.1.
- **`float32`** agrees with `float64` to about the EM tolerance `tol` on typical models (estimates
  within about $10^{-3}$, standard errors within 1%), and runs much faster on most GPUs and on TPUs.
  The first fit in 32-bit mode emits a `PrecisionWarning` that says so. `res.dtype` records which
  precision a fit used.
  flexpyirt computes its matrix products in full `float32` precision. Some GPUs (NVIDIA Ampere and
  later) and TPUs would otherwise use TF32 or bfloat16 by default, which is too coarse for EM.
  Your own `jax_default_matmul_precision` setting is not changed.

On a GPU or TPU in `float64`, the first fit emits a `PrecisionWarning` that recommends `float32`.
Each warning is shown once per Python process.

```python
import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
import pandas as pd

from flexpyirt import (
    BAEM,
    GPCM,
    GRM,
    PCM,
    BetaPrior,
    FitResult,
    FourPL,
    LogNormalPrior,
    Model,
    Nominal,
    Normal,
    NormalPrior,
    Quadrature,
    Rasch,
    ThreePL,
    TwoPL,
    fit,
)
```

Simulate the data used in the examples below.

```python
rng = np.random.default_rng(2026)


def simulate_2pl(a, d, theta, rng):
    """Generate 0/1 responses from a 2PL model."""
    p = 1.0 / (1.0 + np.exp(-(np.outer(theta, a) + d)))
    return (rng.random(p.shape) < p).astype(float)


n_items = 12
items = [f"q{j:02d}" for j in range(1, n_items + 1)]
a_true = rng.lognormal(0.0, 0.3, n_items)
d_true = rng.normal(0.0, 1.0, n_items)
df = pd.DataFrame(simulate_2pl(a_true, d_true, rng.normal(0, 1, 1500), rng), columns=items)
```

## 2. Data format

- **One row per respondent, one column per item.** Column names are the item names and must be
  strings: integer column labels (e.g. from `pd.DataFrame(array)`) are an error, so convert them
  first with `df.rename(columns=str)`. The same holds for item names given to `Model`.
- A pandas DataFrame, a polars DataFrame or a 2-D numpy array. For an array, pass the column names
  with `item_names=` (without it, columns are taken in the model's item order).
- Values are category numbers `0, 1, ..., K-1`; dichotomous items are 0/1. **Missing is NaN**
  (missing at random; it is left out of the likelihood). `None`, `pd.NA`, polars nulls and masked
  array entries are missing too.
- Cells of mixed types are fine if they read as numbers: `1`, `"1"` and `True` are all category 1.
  Any other cell, including the strings `"NA"`, `"nan"` and `""`, is an error that names the item,
  the row and the type.
- **Labels** (groups, clusters, covariate names, testlet names, item lists) are matched as strings,
  so an integer label works. Two different labels with the same string (`1` and `"1"`) and missing
  labels are errors. Weights and covariate values are read like responses, but must not be missing.
- Columns that are not in the model, or model items missing from the data, are errors. Drop extra
  columns first.
- Every category of an item with estimated parameters must appear at least once in the data
  (otherwise its threshold diverges; collapse categories or fix the item).

```python
arr = df.to_numpy()
spec = Model.uniform(TwoPL(), items=items)
res_np = fit(spec, arr, item_names=items, se=None)
```

## 3. Specifying a model

A model is an immutable `Model` object. Methods such as `.fix()` and `.with_groups()` return a new
`Model` and leave the original unchanged.

```python
spec = Model.uniform(TwoPL(), items=items)  # same item model for every item
# per item
mixed = Model.from_items({"x1": TwoPL(), "x2": Rasch(), "s1": GRM(n_categories=4)})
print(spec.item_names[:3], mixed.item_names)
```

### Item models

| Class | Response probability | Internal parameters | Display (added to `items`) |
|---|---|---|---|
| `TwoPL()` | $P(y=1)=\sigma(a\theta+d)$ | `a`, `d` | `b = -d/a` |
| `Rasch()` | $P(y=1)=\sigma(\theta+d)$ ($a=1$ fixed) | `a` (fixed), `d` | `b = -d` |
| `ThreePL()` | $P(y=1)=g+(1-g)\sigma(a\theta+d)$ ($u=1$ fixed) | `a`, `d`, `g`, `u` (fixed) | `b = -d/a` |
| `FourPL()` | $P(y=1)=g+(u-g)\sigma(a\theta+d)$ | `a`, `d`, `g`, `u` | `b = -d/a` |
| `GRM(n_categories=K)` | $P(y\ge k)=\sigma(a\theta+d_k)$, $d_1>\dots>d_{K-1}$ | `a`, `d1`…`d{K-1}` | `bk = -dk/a` |
| `GPCM(n_categories=K)` | $P(y=k)\propto\exp(k\,a\theta+d_k)$, $d_0=0$ | `a`, `d1`…`d{K-1}` | `bk = -(dk - d{k-1})/a` |
| `PCM(n_categories=K)` | $P(y=k)\propto\exp(k\theta+d_k)$ ($a=1$ fixed, $d_0=0$) | `a` (fixed), `d1`…`d{K-1}` | `bk = -(dk - d{k-1})` |
| `Nominal(n_categories=K)` | $P(y=k)\propto\exp(a\,\mathrm{ak}_k\,\theta+d_k)$, $\mathrm{ak}_0=0, \mathrm{ak}_{K-1}=K-1, d_0=0$ | `a`, `ak1`…`ak{K-2}`, `d1`…`d{K-1}` | — |

The parameterization is mirt's slope–intercept form (`itemtype = "2PL"`, `"Rasch"`, `"3PL"`,
`"4PL"`, `"graded"`, `"gpcm"`, `"nominal"` — mirt's `"Rasch"` on polytomous data is `PCM`). For 3PL and 4PL,
`g` and `u` are estimated on the natural scale with $0 < g < u \le 1$ (mirt optimizes them on the
logit scale; the interior ML estimates agree). Polytomous categories start at 0 (subtract 1 from
data coded from 1, such as mirt's `Science`). `Nominal` has no display `b` columns: its
categories are not ordered, so adjacent-category thresholds on the $\theta$ scale are not defined
in general (they are singular when $\mathrm{ak}_k=\mathrm{ak}_{k-1}$), and mirt's
`coef(m, IRTpars = TRUE)` reports Bock's zero-sum slopes and intercepts instead. A model that is
not in the table can be written by the user ([section 20](#20-user-defined-item-models)).

```python
theta3 = rng.normal(0, 1, 2000)
a3 = np.array([1.6, 1.8, 1.7, 1.6, 1.9, 1.7, 1.8, 1.6, 1.9, 1.7])
d3 = np.array([-1.0, -0.7, -1.2, -0.8, -0.9, -0.6, -1.1, -0.8, -1.0, -0.7])
g3 = np.full(len(a3), 0.2)
p3 = g3 + (1.0 - g3) / (1.0 + np.exp(-(np.outer(theta3, a3) + d3)))
df_3pl = pd.DataFrame(
    (rng.random(p3.shape) < p3).astype(float), columns=[f"c{j}" for j in range(1, len(a3) + 1)]
)
res_3pl = fit(Model.uniform(ThreePL(), items=df_3pl.columns), df_3pl)
print(res_3pl.items[["item", "a", "d", "g", "b"]].round(3))
```

```python
n_categories = 4
cuts = np.array([-1.0, 0.2, 1.3])
theta = rng.normal(0, 1, 800)
latent_cont = np.outer(theta, np.ones(5)) + rng.logistic(0, 1, (800, 5))
grm_df = pd.DataFrame(
    np.searchsorted(cuts, latent_cont).astype(float), columns=[f"s{j}" for j in range(1, 6)]
)
grm = fit(Model.uniform(GRM(n_categories=n_categories), items=grm_df.columns), grm_df)
print(grm.items[["item", "a", "d1", "d2", "d3", "b1", "b2", "b3"]].round(3))
```

```python
gpcm = fit(Model.uniform(GPCM(n_categories=n_categories), items=grm_df.columns), grm_df)
print(gpcm.items[["item", "a", "d1", "d2", "d3", "b1", "b2", "b3"]].round(3))
```

```python
nominal = fit(Model.uniform(Nominal(n_categories=n_categories), items=grm_df.columns), grm_df)
print(nominal.items[["item", "a", "ak1", "ak2", "d1", "d2", "d3"]].round(3))
```

### Fixing parameters

`.fix(item=..., <param>=value)` fixes internal (slope–intercept) parameters. Fixed parameters are
not estimated and their standard errors are NaN.

```python
spec_fixed = Model.uniform(TwoPL(), items=items).fix(item="q01", a=1.0, d=0.0)
```

## 4. Fitting

```python
res = fit(
    spec,
    df,
    method=BAEM(tol=1e-4, max_iter=2000, m_step_newton_steps=3, squarem=False),  # defaults
    quadrature=Quadrature.equispaced(61, bounds=(-6, 6)),  # default
    se="oakes",  # default
)
```

- **`method`**: EM settings. EM stops when the largest absolute change of the free parameters
  between successive accepted iterates is below `tol` (the same definition as mirt's `TOL`).
  Reaching `max_iter` gives a `ConvergenceWarning`. Each M-step takes `m_step_newton_steps`
  Newton steps; none of them decreases the expected log-likelihood, so EM stays monotone.
- **`squarem=True`**: enables SQUAREM acceleration (scheme S3; Varadhan & Roland, 2008). Each
  SQUAREM iteration performs two EM map evaluations, extrapolates along the step, and applies one
  stabilizing EM step (3 EM evaluations per accepted iterate, or 2 if the monotonicity/feasibility
  safeguard falls back to $\theta_2$). Turn it on for slow-converging models (Rasch/PCM with free
  variance, multiple groups, 3PL/4PL, or tight `tol`). It converges to the same fixed point with
  monotone `history["loglik"]` and far fewer EM evaluations. Plain EM (`squarem=False`) is the
  default.
- **`anderson=True`**: enables Anderson acceleration of EM (Anderson, 1965; Henderson & Varadhan,
  2019), an alternative to `squarem=True` (set at most one). It combines the last five EM steps
  into the next iterate, on the $\log$ scale for a parameter with one bound (such as a latent
  variance) and on the natural scale for the others (parameters with two bounds, such as the
  asymptotes, included), and costs one EM evaluation per iteration. A proposed iterate that
  leaves the bounds or lowers the log-likelihood (log posterior with priors) is discarded and EM
  restarts from the last plain EM step, so `history["loglik"]` never decreases (`n_safeguards`
  counts the restarts). It stops when the change of the iterate and of the EM step from it are
  both below `tol` on two accelerated iterations, or on 20 accepted iterations in a row when
  proposals keep being discarded. On slowly converging models (many groups, 3PL, tight `tol`) it needs
  fewer EM evaluations than SQUAREM. Like every `tol`-based rule, it bounds the change per
  iteration, not the distance to the maximum; lower `tol` if you need the estimates closer.
- **`m_step_scale="unconstrained"`** (default `"natural"`): runs the M-step's Newton steps on
  $\operatorname{logit}$ / $\log$ scales of the parameters that have a bound — $g$ and $u$ on
  $\operatorname{logit}$, latent variances on $\log$, factor correlations on
  $2\operatorname{atanh}\rho$, and a slope only when a `LogNormalPrior` or an edited bound
  restricts it to $(0, \infty)$. Unbounded parameters such as slopes are not transformed, so
  negative slopes stay possible. The objective is the same, so an interior solution is the same as
  with the default; the estimates, parameter table, priors and standard errors stay on the natural
  scale. The difference is at a bound: the default stops exactly on it (e.g. $g=0$), while the
  unconstrained scale only approaches it, sometimes after many more iterations. Both raise
  `HeywoodWarning` once a parameter is within `1e-4` of its bound.
- **`asymptote_m_step="mixture"`** (default `"joint"`): changes the M-step of 3PL and 4PL items to
  the mixture reformulation of Zheng, Meng, Guo & Liu (2018), often called EMM. Each response is
  treated as a guess, a slip or an ability-based response. The asymptotes then have a
  closed-form update, and the slope and intercept are fitted as a weighted 2PL. The maximum,
  priors and standard errors are the same as with the default. It needs many more iterations
  (about 4–60× in our benchmarks), so with the same `tol` it stops farther from the maximum. It
  does not make small-sample fits converge more often. Keep the default unless you want to
  compare the two algorithms; if you use it, turn on `squarem=True` and tighten `tol`.

- **`warmup_dtype="float32"`** (default `None`): first runs EM in single precision until the
  largest change is below $\max(10\,\mathtt{tol}, 10^{-3})$, then continues in double precision
  from there until it is below `tol`. Only the starting values come from the `float32` stage: the
  estimates, log-likelihood and standard errors come from the `float64` stage and meet the same
  stopping rule, so they agree with a fit without warmup to about `tol` (not bit for bit: the two
  runs stop at different points of the same EM path). `res.n_warmup_iter` counts the `float32`
  iterations; `n_iter` and `history` describe the `float64` stage. It pays off on hardware with
  slow double precision (most GPUs). On a CPU it saves little and compiles a
  second program, so leave it off there. If the `float32` stage returns non-finite values, it is
  discarded with a `FlexpyirtWarning`. With a likelihood that has several maxima (`NormalMixture`,
  3PL) the warm start may end at a different maximum. It needs `jax_enable_x64`: in 32-bit mode
  the whole fit already runs in `float32`.
- **`e_step_dtype="float16"` or `"bfloat16"`** (experimental, default `None`): computes the
  largest products of the E-step, over response patterns, items and quadrature points, in 16-bit
  floating point and adds them up in the precision of the fit. Everything else, including the
  reported log-likelihood and the standard errors, stays in that precision. 16-bit numbers keep
  about 3 significant digits, so the estimates differ from a full-precision fit by about
  $10^{-3}$ (`float16`) or $10^{-2}$ (`bfloat16`), whatever `tol` is, and EM may need more
  iterations. It is meant for accelerators with fast 16-bit arithmetic and is slower on a CPU.
  It emits an `ExperimentalWarning`, and is not available with `warmup_dtype`, `n_starts > 1`,
  item designs, bifactor or two-tier models, or `Quadrature.adaptive_qmc()`.
- **`method=MHRM(...)`**: Metropolis–Hastings Robbins–Monro estimation (Cai, 2010) in place of EM,
  for confirmatory and exploratory multidimensional models (not unidimensional, bifactor or
  two-tier models). It needs `key=`, takes `se="louis"` (the default `"oakes"` is read as
  `"louis"`) or `None`, and `quadrature` then only serves the result's `loglik`, scores and other
  methods. `method=SOMALA(...)` (stochastic optimisation with minibatches of respondents; Oka,
  Chen & Moustaki, 2025) is used in the same way and for the same models. Both stop by the rule
  named in `stopping` (`"relative"` by default, in units of the standard errors). See the
  [API reference](reference.md#mhrm) for the settings.
- **`quadrature`**: the latent-variable grid. The default is 61 equally spaced points on
  $[-6, 6]$ (mirt's default). See [section 13](#13-choosing-the-quadrature-grid) for when to
  widen it.
- **`se`**: `"oakes"` (default), `"hessian"`, `"sandwich"`, `"crossprod"` (`"louis"` is for
  `MHRM` and `SOMALA` only), or `None` (skip); see
  [section 6](#6-standard-errors).
- **`n_starts`**, **`start_scale`**, **`key`**: estimate from several starting values at once and
  keep the best solution; see [Several starting values](#several-starting-values).

```python
res_sq = fit(spec, df, method=BAEM(tol=1e-6, squarem=True), se=None)
print(res_sq.n_iter, res_sq.n_em_evaluations, res_sq.n_safeguards)
print(res_sq.history.tail(3))  # iter, loglik, max_change, em_evaluations, safeguard
```

The first fit includes JAX compilation time. Later fits of data with the same shape are faster.
That speed-up ends with the Python process. For scripts that run once per process (command-line
tools, batch jobs), keep the compiled programs on disk with one call before the first fit:

```python
import flexpyirt as fp

fp.enable_compilation_cache()  # or fp.enable_compilation_cache("path/to/cache")
```

A later process that fits a model of the same shapes then loads the programs instead of compiling
them, with identical results. This changes JAX's global configuration for the process, so
flexpyirt never does it on import.

### Progress output

Long computations show what they are doing on standard error by default (`progress=True`). During
a fit, the current EM iteration, log-likelihood (and log posterior with priors) and largest
parameter change are written on one line that is rewritten in place (at most ten times a second),
followed by a summary line and a line while the standard errors are computed. The estimates are
the same with `progress=False`, which prints nothing.

```python
res_progress = fit(spec, df, se=None)
```

```text
EM: converged after 21 iterations, log-lik -5321.0412 (2.4 s)
```

`FitResult.dif()`, `dif_screen()`, `model_parallel_analysis()` and `dimensionality()` take
`progress` too; they show which refit, round or replication is running (their inner fits
stay silent). So do `FitResult.m2()` (the stage: Jacobian, covariance of the margins, null model),
`FitResult.item_fit()` (the statistic and the item), `FitResult.person_fit()` (scoring or statistics), `FitResult.bootstrap()` (the stage and replicate),
`FitResult.jsi()` (the item left out), `screen_common_items()` (the removal step),
`FitResult.score()` (the stage: coding the responses, then the method on the distinct response
patterns) and the experimental Gibbs samplers (the warm-up sweep and the draw, for all chains).

The line is rewritten in place only in a terminal or a Jupyter notebook. When standard error is a
file or a CI log, only the summary lines are written, one per task. To turn all progress output
off, pass `progress=False`, or set the environment variable `FLEXPYIRT_PROGRESS=0` (also `false`,
`no` or `off`), which wins over `progress=True`:

```bash
FLEXPYIRT_PROGRESS=0 python analysis.py
```

### Verbose output

`progress=True` shows that a fit is moving; `verbose=` says what is going on inside it, as log
records of the standard `logging` logger `"flexpyirt"`. `verbose=1` (or `True`) gives one line
per stage: the data and model sizes, each EM run's convergence, iterations, log-likelihood, last
parameter change and time (with SQUAREM, the EM maps and safeguards), the starts and warmup, and
the standard errors. `verbose=2` adds one line per EM iteration with the increase of the
log-likelihood. With `method=MHRM()` or `method=SOMALA()` the lines are the stages and each cycle
or epoch (gain or step size, acceptance, largest change).

```python
res_verbose = fit(spec, df, se=None, verbose=2)
```

Abridged output (the numbers depend on the data):

```text
flexpyirt: fit: 1000 respondents, 10 items, 1 factor(s), 1 group(s), 20 free parameters, ...
flexpyirt: EM iter 1: log-lik -5482.163402, max change 4.112e-01 (tol 1e-04)
flexpyirt: EM iter 2: log-lik -5341.508930 (+1.407e+02), max change 1.093e-01 (tol 1e-04)
...
flexpyirt: EM: converged after 21 iterations (max 2000), log-lik -5321.041215, ...
```

When no logging handler is configured, the lines go to standard error as above. Once you configure
logging yourself, they follow your handlers (a file, a notebook handler, a timestamped format):

```python
import logging

handler = logging.StreamHandler()  # or logging.FileHandler("fit.log")
handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
logging.getLogger("flexpyirt").addHandler(handler)
res_logged = fit(spec, df, se=None, verbose=1)  # timestamped lines through your handler
logging.getLogger("flexpyirt").removeHandler(handler)
```

`verbose` decides which lines are made, whatever the logger's level; a handler's own level still
filters them. `progress` and `verbose` can be used together: the log lines are printed above the
status line without breaking it. `verbose=0` and `verbose=1` run the same compiled EM and cost
nothing measurable; `verbose=2` adds a host callback per iteration, as the progress line does in a terminal.
`FitResult.bootstrap()` (the stages, then each replicate) and `rotate()` / `FitResult.rotate()`
(the criterion and local minima, then each start) take `verbose` too. The wording of the lines
may change between versions; for numbers to analyse, use `FitResult.history`, and
`fit(..., track="params")` to keep the free parameters of every iteration in `FitResult.trace`
(which parameters are still moving).

### Sampling weights

For data from a complex sample (a survey with unequal selection probabilities, large-scale
assessments), pass one weight per row with `weights=`. The estimates then maximize the weighted
log-likelihood $\sum_i w_i \log L_i$ (mirt's `survey.weights`).

```python
sampling_weights = np.random.default_rng(7).uniform(0.5, 2.0, len(df))
# Optional: rescale so that the weights sum to the number of rows.
sampling_weights *= len(df) / sampling_weights.sum()
res_w = fit(spec, df, weights=sampling_weights, se=None)
print(res_w.loglik, res_w.bic)
```

- `weights` is an array with one finite, non-negative number per row (it works with `group=`,
  missing data, fixed parameters, priors and every latent distribution). Rows with weight 0 are
  ignored. Integer weights give the same result as repeating the rows.
- The weights are used as given. `loglik`, `aic` and `bic` are on the scale of the weights, and
  `bic` uses the logarithm of the sum of the weights in place of $\log N$. Rescale the weights to
  sum to the number of rows if you want values comparable with an unweighted fit.
- **Standard errors**: use `se="sandwich"` with sampling weights. It is the design-based
  (linearization) covariance $H^{-1}\big(\sum_i w_i^2 s_i s_i^\top\big)H^{-1}$ (Binder, 1983),
  and it does not change when all weights are multiplied by the same number. `se="oakes"`
  (the default), `"hessian"` and `"crossprod"` estimate the inverse information of the weighted
  log-likelihood: correct for frequency weights (repeated rows) but **not a valid variance
  estimate under sampling weights**, so `fit()` warns (`FlexpyirtWarning`) when `weights` is
  used with them.
- **Clustered samples** (students sampled within schools): add `cluster=` with one label per row
  (the school). The scores are summed within each cluster before the cross-product, with the
  small-sample factor $G/(G-1)$ for $G$ clusters, so the standard errors account for the
  correlation of respondents in the same school. It needs `se="sandwich"` and at least two
  clusters, works with or without `weights`, and clusters may span the groups of a
  multiple-group model. Cluster labels must have one type: `1` mixed with `"1"` or `1.0` is an
  error. Strata and finite-population corrections are not supported.

```python
schools = np.repeat(np.arange(40), len(df) // 40 + 1)[: len(df)]  # one label per row
res_cl = fit(spec, df, weights=sampling_weights, cluster=schools, se="sandwich")
print(res_cl.summary())  # "SE method: sandwich (cluster-robust, 40 clusters)"
```

- Scoring (`res_w.score(...)`) works as usual. `item_fit()`, `m2()`, `local_dependence()`,
  `jsi()`, `dif()` and `model_parallel_analysis()` are not available for a weighted fit and raise
  `SpecificationError`. Summaries of a data set (`reliability(res, data)`,
  `classification_accuracy(res, data=...)`, `empirical_item_curve()`, `wright_map_table()`) count
  each row once: the weights are not applied to them.

## 5. Reading the results

`fit()` returns a `FitResult`. Call `res.summary()` for a readable plain-text report (in Jupyter
notebooks, evaluating `res` renders an equivalent HTML summary via `_repr_html_()`).

```python
print(res)  # FitResult(loglik=..., n_params=..., n_obs=..., converged in ... iterations, se=oakes)
print(res.summary())  # readable summary: model, fit statistics, latent and item tables
print(res.items.head(3))  # estimates and SEs per item (including b and delta-method b_se)
print(res.latent)  # latent distribution per group (mean, var and their SEs)
print(res.loglik, res.aic, res.bic, res.n_params, res.n_obs)
print(res.converged, res.n_iter, res.n_em_evaluations, res.n_safeguards)
print(res.history.tail(3))  # iter, loglik, max_change, em_evaluations, safeguard
```

| Attribute / method | Contents |
|---|---|
| `summary(digits=4)` | Readable text summary of the model, sample/group/convergence info, log-likelihood, log-posterior, AIC/BIC (with an inline note under MAP), latent table and item table; Jupyter displays an HTML rendering via `_repr_html_()` |
| `items` | One row per item (per group × item with groups): `model`, internal parameters, `<param>_se`, display `b` / `bk` and delta-method `b_se` / `bk_se` |
| `latent` | One row per group: `group`, `mean`, `var`, `mean_se`, `var_se` (SEs of fixed values are NaN) |
| `parameters` | The ParameterTable ([section 12](#12-editing-the-parametertable)) plus `estimate` and `se` |
| `loglik`, `log_posterior`, `aic`, `bic` | Marginal log-likelihood, log posterior (equals `loglik` without priors), and information criteria ($-2\ell+2k$, $-2\ell+k\log N$; warn with `FlexpyirtWarning` under MAP) |
| `sabic`, `hq`, `person_loglik(data)` | Sample-size adjusted BIC and Hannan–Quinn criterion, and the log marginal likelihood of each respondent ([Comparing models](#comparing-models-aic-bic-likelihood-ratio-tests)) |
| `n_params`, `n_obs` | Number of free parameters and respondents |
| `converged`, `n_iter`, `n_em_evaluations`, `n_safeguards` | Whether EM converged, accepted iterations, total EM map evaluations (equal to `n_iter` for plain EM), and SQUAREM safeguard interventions or Anderson restarts |
| `history` | Per accepted iterate: `iter`, `loglik`, `log_posterior`, `max_change`, `em_evaluations` (cumulative), and `safeguard` (whether the SQUAREM safeguard fired or Anderson acceleration restarted) |
| `vcov`, `se_method` | Covariance matrix of the free parameters (in `free_id` order) and how it was computed |
| `to_json(path=None, *, indent=2)` / `FitResult.from_json(source)` | Save a fitted result to plain, strict JSON (optionally writing `path`) and reload it without refitting |

`history.loglik` never decreases between iterations (EM is monotone). If it does, that is a bug;
please report it.

```python
assert (res.history["loglik"].diff().dropna() >= -1e-8).all()
```

### Saving and loading (JSON)

Save a `FitResult` to plain, versioned JSON with `to_json()` and reload it later with
`FitResult.from_json()` without refitting. No `pickle` or `eval` is used: finite float64 values are
stored as `repr`-exact JSON numbers and non-finite values (`NaN`, `±inf`) are encoded explicitly so
the output is valid strict JSON and round-trips bit-for-bit. A loaded result reproduces every
attribute, `summary()`, `_repr_html_()`, and `score()` identically. A loaded result computes in the
precision JAX runs in when you use it; `res.dtype` still says which precision the fit used.

```python
import tempfile
from pathlib import Path

json_str = res.to_json()  # returns a strict JSON string (pass indent=None for compact output)
loaded_str = FitResult.from_json(json_str)

with tempfile.TemporaryDirectory() as tmp:
    out_path = Path(tmp) / "fit_result.json"
    res.to_json(out_path)  # writes UTF-8 JSON to disk and also returns the string
    loaded = FitResult.from_json(out_path)

assert loaded.summary() == res.summary()
np.testing.assert_array_equal(loaded.score(df).to_numpy(), res.score(df).to_numpy())
```

### Item fit (S-X2)

`item_fit(data)` computes Orlando and Thissen's S-X2 for every item: observed versus model-implied
counts of each response category at each summed score, with sparse cells collapsed exactly as
mirt's `itemfit()` does (`min_cell=1` by default). It needs complete data, every response category
observed, and a `Normal`, `DavidianCurve` or `NormalMixture` latent distribution (the expected
counts integrate over the fitted density; not `EmpiricalHistogram`). A confirmatory model with two or three factors
(`with_factors()`, single group) works too: the summed score is still the total over all items, and
the expected counts integrate over the product grid of the fit. For a multiple-group
model pass `group=`: S-X2 is computed within each group (as mirt does), with a leading `group`
column.

```python
fit_table = res.item_fit(df)  # item, s_x2, df, rmsea, p (one row per item)
print(fit_table.round(3))
```

### Person fit and infit / outfit

`person_fit(data)` checks each respondent's response vector against the fitted model at the
respondent's ability estimate (`method=` as in `score()`: `"EAP"`, `"MAP"`, `"ML"` or `"WLE"`;
missing responses are skipped). It returns one row per respondent with `theta`, the requested
statistics and `n_items` (answered items):

- `lz`: the standardized log-likelihood $l_z$ (Drasgow, Levine & Williams, 1985; mirt's `Zh`).
  Large negative values mean the responses are less likely than the model expects (guessing,
  careless responding, items answered against their difficulty).
- `lz_star`: $l_z^*$, corrected for using $\hat\theta$ instead of $\theta$ (Snijders, 2001;
  Sinharay, 2016 for polytomous items), so that it is close to $N(0, 1)$ under the model; $l_z$
  itself has a variance below 1 and is conservative. Needs `method="ML"`, `"MAP"` or `"WLE"`.
  It is checked against an R recomputation of the formulas and a simulation of its null
  distribution, as no R package at hand implements it.
- `infit` / `outfit` with `z_infit` / `z_outfit`: information-weighted and unweighted mean
  squares of the standardized residuals and their Wilson–Hilferty $z$ values (Wright & Masters,
  1982). Values near 1 fit; well above 1 means unexpected responses (outfit is sensitive to
  outliers on items far from $\hat\theta$), well below 1 means responses more predictable than
  the model says. They are computed for every item model, as in mirt, but their reference
  distribution is derived for Rasch-family models; for other models read them descriptively.

`item_fit(data, statistics=...)` adds `"infit"` and `"outfit"` for items, computed over the
respondents who answered each item (S-X2 stays the default; `"infit"` / `"outfit"` allow missing
responses). In a multiple-group model pass `group=`: each respondent is evaluated with their own
group's parameters, and item statistics are computed within each group.

```python
# A respondent who answers every item the opposite way is flagged.
aberrant = df.copy()
aberrant.iloc[0] = 1.0 - aberrant.iloc[0]
pf = res.person_fit(aberrant, method="WLE", statistics=("lz", "lz_star", "infit", "outfit"))
flagged = pf[pf["lz_star"] < -1.645]  # one-sided 5% test
print(f"{len(flagged)} of {len(pf)} respondents flagged")
print(pf.sort_values("lz_star").head().round(3))
assert 0 in flagged.index

item_table = res.item_fit(df, statistics=("s_x2", "infit", "outfit"), method="WLE")
print(item_table.round(3))
```

### Summed-score distribution

`summed_score_distribution(probs)` gives the distribution of the summed score when the item scores
are independent with the category probabilities `probs` (shape `(..., J, K)`), which is the
situation of an IRT model at a fixed $\theta$. For dichotomous items this is the Poisson-binomial
distribution; the default method is the Lord–Wingersky recursion, which S-X2 above uses as well.
Leading axes are batch axes, so one call covers all quadrature nodes.

```python
import jax.numpy as jnp

from flexpyirt import summed_score_distribution

theta_grid = jnp.linspace(-3.0, 3.0, 7)
a_ss = jnp.array([1.2, 0.8, 1.5, 1.0, 1.7])
b_ss = jnp.array([-1.0, -0.3, 0.0, 0.6, 1.2])
p_correct = 1.0 / (1.0 + jnp.exp(-a_ss * (theta_grid[:, None] - b_ss)))  # (7 nodes, 5 items)
probs_ss = jnp.stack([1.0 - p_correct, p_correct], axis=-1)  # (7, 5, 2)

score_dist = summed_score_distribution(probs_ss)  # (7, 6): P(S = 0..5 | theta)
print(np.round(np.asarray(score_dist), 3))
print(np.asarray(score_dist).sum(axis=1))  # each row sums to 1
```

`method="fft"` is an alternative exact method whose error is absolute (about `1e-16`), so it is
not suited to very small tail probabilities; `"normal"`, `"refined_normal"` and `"poisson"` are
approximations for dichotomous items. `log=True` returns log probabilities and keeps tails that
would underflow. The results are checked against R's `poibin` and mirt's summed-score tables. See
the [reference](reference.md#summed_score_distribution) for details.

### Information, expected score and reliability

`item_information(res, theta)` and `test_information(res, theta)` give the Fisher information of
each item and of the whole test at the values `theta`, and `expected_score(res, theta)` gives the
expected item scores and their sum, the test characteristic curve. They work for every item
model. Each returns a DataFrame indexed by `theta`, so `.plot()` draws the curves (multidimensional
models: [section 14](#information-of-multidimensional-models)). `test_information` also has the conditional standard error `se` $=1/\sqrt{I(\theta)}$ (unidimensional models).

`reliability(res)` returns the marginal reliability: the reliability
$\sigma^2/(\sigma^2+1/I(\theta))$ of a score with error variance $1/I(\theta)$, averaged over the
fitted latent distribution. With response data, `reliability(res, data)` adds the empirical
reliability of the EAP scores of those respondents: the variance of the scores divided by that
variance plus the mean squared standard error.

```python
from flexpyirt import expected_score, item_information, reliability, test_information

theta_values = np.linspace(-3.0, 3.0, 13)
item_info = item_information(res, theta_values)  # index theta, one column per item
test_info = test_information(res, theta_values)  # columns information, se
tcc = expected_score(res, theta_values)  # one column per item, and total
print(item_info.iloc[:3, :3].round(3))
print(test_info.head(3).round(3))
print(tcc["total"].head(3).round(2))

print(reliability(res))  # column marginal
print(reliability(res, df))  # with data: columns marginal, empirical
```

- For a multiple-group model the three functions of `theta` need `group="<group name>"`, and
  `reliability()` returns one row per group (pass `group=labels` together with `data`).
- The marginal reliability equals mirt's `marginal_rxx()` when the latent distribution is
  $N(0, 1)$. For another mean or variance mirt's function does not use the fitted distribution;
  flexpyirt's value does, and it does not change when the latent scale is transformed linearly.
- `reliability()` needs `Normal` latent distributions.

### Plots

`flexpyirt.plotting` draws the figures looked at in every analysis: item characteristic curves
with observed proportions, information curves, the test characteristic curve and the
item–person (Wright) map. It needs matplotlib, installed with `pip install "flexpyirt[plot]"`;
without it `import flexpyirt` still works and the plot functions raise
`MissingDependencyError`. The functions return matplotlib objects (save them with
`fig.savefig(...)`) and never call `plt.show()`.

Every number in a figure comes from a function that returns a DataFrame, so the figures can be
redrawn with any other library:

- `item_probabilities(res, theta)`: the category probabilities $P_{jk}(\theta)$ (mirt's
  `probtrace()`), one row per item, category and `theta`.
- `empirical_item_curve(res, data)`: respondents sorted by EAP $\theta$ and cut into `n_bins`
  bins of equal size (5 by default); per bin and category the mean `theta`, the number of
  respondents `n`, the `observed` proportion and the model's `expected` probability at that mean.
  Each item is binned by the EAP score from the other items: with the item's own answer in the
  score, those who got it right move up the bins and the points look steeper than the curve even
  when the model fits. `leave_item_out=False` bins by the EAP score from all items, as mirt's
  `itemfit()` does.
- `wright_map_table(res, data)`: `persons` (EAP scores) and `items` (for each item and category
  $k\ge1$ the `location` where $P(Y\ge k\mid\theta)=1/2$, the Thurstonian threshold; $b$ for
  2PL items).

```python
from flexpyirt import empirical_item_curve, item_probabilities, wright_map_table

trace = item_probabilities(res, np.linspace(-3.0, 3.0, 7), items="q01")
print(trace.head(3).round(3))  # item, category, theta, probability
observed = empirical_item_curve(res, df, items=["q01"])
print(observed.head(4).round(3))  # item, bin, theta, n, category, observed, expected
wright = wright_map_table(res, df)
print(wright.items.head(3).round(3))  # item, category, location
```

```python
from flexpyirt.plotting import (
    plot_expected_score,
    plot_information,
    plot_item_curves,
    plot_wright_map,
)

fig_curves = plot_item_curves(res, items[:3], data=df)  # one panel per item, observed points
ax_information = plot_information(res, standard_error=True)  # test information and its SE
ax_expected = plot_expected_score(res)  # test characteristic curve
fig_wright = plot_wright_map(res, df)  # persons beside item locations
```

![Item characteristic curves with observed proportions](images/plots/item_curves.png)

![Test information and standard error](images/plots/information.png)
![Test characteristic curve](images/plots/expected_score.png)

![Wright map](images/plots/wright_map.png)

- `plot_item_curves` draws $P(Y=1\mid\theta)$ for dichotomous items and every category for
  polytomous items; `ax=` draws a single item into existing axes.
- `plot_information(res, items=[...])` draws item information instead of test information.
- For a multiple-group model the curves of every group are drawn (see
  [DIF](#differential-item-functioning-dif)); with `data`, pass `group=labels` as for
  `score()`.
- A figure that a plot function creates uses matplotlib's constrained layout, which keeps the
  titles and axis labels of one row of panels clear of the next, so `tight_layout()` is not needed.
  A title wider than its panel (an item name of about 40 characters or more) can still run into
  the panel beside it. `subplots_adjust()` has no effect on such a figure (matplotlib warns); to set
  the margins by hand, call `fig.tight_layout()` first, which switches the layout with a warning, or
  draw into your own axes. A figure whose axes you pass with `ax=` keeps your layout.

### Limited-information fit (M2)

`m2(data)` computes the Maydeu-Olivares & Joe (2005, 2006) limited-information goodness-of-fit
statistic on the item-score means and pairwise cross-products (mirt's default `M2(type = "M2*")`;
identically $M_2$ for dichotomous items), together with RMSEA and its confidence interval
(`ci=0.90` by default), SRMSR, and — for dichotomous models — TLI and CFI against the independence
null model (polytomous models report `NaN` for `tli` and `cfi`, because the independence null
model is defined for dichotomous items only).
It needs a `Normal` latent distribution (or a `DavidianCurve` in a single-group model) and works for unidimensional models and confirmatory
models with two or three factors (`with_factors()`), with one group or several. With free factor
correlations (or a free latent mean or variance) the value is slightly smaller than that of `M2()` in
mirt 1.48.5 and earlier, which left these parameters out of the derivative matrix while counting them
in the degrees of freedom. Bifactor and two-tier models are not supported yet by `m2()` or `item_fit()`.

```python
m2_table = res.m2(df)  # m2, df, p, rmsea, rmsea_5, rmsea_95, srmsr, tli, cfi
print(m2_table.round(3))
```

- **Multiple groups**: pass `group=` as for `fit()`. The statistic stacks the margins of all
  groups, so `df` is the number of groups times $J+\binom J2$ minus the number of free
  parameters; RMSEA uses the total sample size, and SRMSR is reported per group
  (`srmsr_<group>` columns). When parameters are equal across groups of different sizes,
  flexpyirt weights each group's rows of the derivative matrix by its share of the sample, as the
  asymptotic theory requires; mirt does not, so the two values differ slightly.
- **Missing responses**: each mean and cross-product is computed from the respondents who answered
  the item (or both items), and the covariance of these statistics accounts for how many
  respondents answered each combination of items. The $p$-value is valid when responses are missing
  completely at random (MCAR, for example randomly assigned booklets or skipped items unrelated to
  ability); when missingness depends on the observed responses it is not. Every pair of items must
  have been answered together by at least one respondent; designs where some items are never given
  together raise `SpecificationError`. Up to mirt 1.48.5, `M2()` used an approximate weighting
  here, so its value can differ noticeably from flexpyirt's.
- **MAP fits** (`prior()`): the statistic is evaluated at the MAP estimates, and every free
  parameter counts against the degrees of freedom, as in mirt. The reference distribution still
  holds because priors do not change the large-sample behaviour of the estimates; a strong prior
  on a weakly determined parameter (such as a 3PL lower asymptote) makes the test conservative in
  small samples.
### Comparing models (AIC, BIC, likelihood-ratio tests)

`compare_fits()` puts several fits of the same data in one table, ordered from the most
restricted model to the least restricted: `n_params`, `loglik`, AIC, sample-size adjusted BIC
(`sabic`), Hannan–Quinn (`hq`) and BIC, and for each row after the first the likelihood-ratio test
against the row before (`x2`, `df`, `p`). It is mirt's `anova(mod1, mod2, ...)`.

```python
from flexpyirt import compare_fits

res_rasch = fit(Model.uniform(Rasch(), items=items), df, se=None)
table = compare_fits(res_rasch, res, names=["Rasch", "2PL"])
print(table.round(3))  # model, n_params, loglik, aic, sabic, hq, bic, x2, df, p
```

- The likelihood-ratio test is valid only when each model is nested in the next one and the
  restriction is not on the boundary of the parameter space. flexpyirt cannot check either: a
  variance fixed at 0, a mixture with fewer components or a `DavidianCurve` against a `Normal`
  latent distribution is not tested correctly by $\chi^2_{df}$. Use the information criteria
  there.
- Fits with different numbers of respondents raise `SpecificationError`. A row whose number of
  parameters does not increase (`p` is NaN), a log-likelihood that decreases while parameters
  are added, and fits with priors give a `FlexpyirtWarning`.

A single fit has the same four criteria as attributes (`res.aic`, `res.sabic`, `res.hq`,
`res.bic`), and `person_loglik()` returns the log marginal likelihood of each respondent, whose
sum is `res.loglik`:

```python
print(res.aic, res.sabic, res.hq, res.bic)
person = res.person_loglik(df)  # one value per row of df
print(person.shape, person.sum(), res.loglik)
```

All of these use the marginal likelihood, in which the latent trait is integrated out over the
latent distribution of the respondent's group. That is the likelihood to use when models are
compared by how well they predict new respondents. A criterion computed from the likelihood given
each respondent's estimated or sampled $\theta_i$ answers another question (new responses of the
same respondents), and its effective number of parameters grows with the sample (Merkle, Furr &
Rabe-Hesketh, 2019; Luo et al., 2026).

### Simulating responses

`simulate_responses()` draws response data from a fitted model, or from a model whose item
parameters you give, for power studies, recovery checks and teaching. Random numbers come from an
explicit JAX key, so the same key gives the same data.

```python
from flexpyirt import simulate_responses

sim = simulate_responses(res, n_obs=2000, key=jax.random.key(1))
print(sim.responses.head())  # one int column per item, ready for fit()
print(sim.theta[:5])  # the respondents' latent traits
refit = fit(spec, sim.responses, se=None)

bank = pd.DataFrame({"item": items, "a": a_true, "d": d_true})
sim_true = simulate_responses(spec, parameters=bank, n_obs=1000, key=jax.random.key(2))
```

- Abilities are drawn from the fitted latent distribution of each group (`Normal` with one or
  more factors, `NormalMixture`, `DavidianCurve`, or the `EmpiricalHistogram`'s grid points), or
  taken from `theta=`. For a multiple-group model `n_obs` is per group (or a mapping
  `{"ref": 500, "focal": 800}`), and `sim.group` holds the labels to pass as `fit(..., group=)`.
- From a `Model`, `parameters` is an item bank as for
  [`Model.fix_from()`](#10-fixed-item-parameter-calibration-fipc) (slope–intercept columns) with
  every item parameter; the latent distribution is the specification's (`Normal(mean=, var=)`,
  or a `NormalMixture`'s `means`, `variances`, `weights`).
- Every response is observed. To mimic a test design or missing data, set entries of
  `sim.responses` to NaN.

## 6. Standard errors

- **`se="oakes"`** (default): the observed information from Oakes' (1999) identity. The second
  derivatives through the E-step expected counts come from JAX autodiff.
- **`se="hessian"`**: the second derivative of the marginal log-likelihood, taken directly.

- **`se="crossprod"`**: the inverse of the cross-product of the per-respondent scores (the
  gradients of each respondent's log-likelihood).
- **`se="sandwich"`**: the robust (Huber–White) covariance, the inverse information multiplied on
  both sides of the cross-product.

`"oakes"` and `"hessian"` are the same quantity mathematically and agree numerically up to
rounding. Rows and columns of `vcov` follow the free-parameter numbers (`free_id` in the
ParameterTable).

```python
res_h = fit(spec, df, se="hessian")
print(np.max(np.abs(res.vcov - res_h.vcov)))  # practically 0

params = res.parameters
labels = params[params["free"]].drop_duplicates("free_id").sort_values("free_id")
vcov = pd.DataFrame(
    res.vcov,
    index=labels["item"] + "." + labels["param"],
    columns=labels["item"] + "." + labels["param"],
)
print(vcov.iloc[:2, :2])
```

**Robust standard errors.** `"oakes"` and `"hessian"` assume that the model is correct. When it
is not (local dependence, a wrong item model, a latent distribution far from the one assumed),
the estimates still converge to the best-fitting parameters, but those standard errors are no
longer valid; `se="sandwich"` remains valid. `se="crossprod"` is a third estimate that equals the
other two in large samples when the model is correct. A sandwich SE that is clearly different from
the Oakes SE is itself a sign of misfit.

```python
res_sw = fit(spec, df, se="sandwich")
print((res_sw.parameters["se"] / res.parameters["se"]).describe())  # near 1 if the model fits
```

- Everything computed from `vcov` uses the covariance you chose: the `se` column, `b_se` /
  `bk_se`, the latent `sd` / `cor` SEs, and `link()`.
- With priors, the prior's curvature is added to the cross-product as it is to the information.
- With `EmpiricalHistogram`, the histogram is held at its estimate, as for the other methods.
- Not available with `DavidianCurve` or `NormalMixture`, or for bifactor and two-tier models
  (`SpecificationError`).
- Respondents are treated as independent unless you pass `cluster=`. With `weights=`,
  `"sandwich"` is the design-based covariance and `"crossprod"` is valid for frequency weights
  only (see [sampling weights](#sampling-weights)).
- `"sandwich"` and `"crossprod"` need more distinct response patterns than free parameters, and
  are noisier than `"oakes"` in small samples.

If the information matrix is not positive definite (estimates on a boundary, weak
identification), flexpyirt warns and the SEs are NaN. `FitResult.items` also includes delta-method
standard errors (`b_se` / `bk_se`) for the display IRT thresholds (`b = -d/a`, GRM `bk = -dk/a`,
and GPCM/PCM step difficulties `bk = -(dk - d{k-1})/a`), computed from `vcov` with JAX autodiff
Jacobians; fixed parameters contribute no variance (so Rasch/PCM with `a = 1` fixed has
`b_se = d_se` / `b1_se = d1_se`), and the columns are NaN when `se=None` or every parameter
entering a threshold is fixed.

**Joint ellipses of two parameters.** The estimates of an item's parameters are correlated, and
`vcov` holds those covariances too. `item_parameter_covariance(res, x, y)` returns, per item, the
estimates of two parameters and their $2\times2$ block of `vcov` (`x_var`, `y_var`, `covariance`,
`correlation`); `plot_parameter_ellipses()` draws each block as nested ellipses around the
estimate (by default $d$ on the x axis and $a$ on the y axis).

```python
from flexpyirt import item_parameter_covariance
from flexpyirt.plotting import plot_parameter_ellipses

ellipses = item_parameter_covariance(res)  # x = d, y = a
print(ellipses.head(3).round(3))  # item, x, y, x_var, y_var, covariance, correlation
ax_ellipses = plot_parameter_ellipses(res)  # 1σ and 2σ ellipses per item
```

![Joint ellipses of d and a](images/plots/parameter_ellipses.png)

- `radii=(1.0, 2.0)` are Mahalanobis radii, "1σ" and "2σ". For two parameters these regions
  contain the true value with probability $1-e^{-r^2/2}$, about 39% and 86%, not the 68% and
  95% of a single parameter; `radii=(2.4477,)` draws a 95% region. The legend shows the
  probability. The inner ellipse is filled darker than the outer one.
- The tilt shows the correlation: items with $d<0$ usually tilt one way and items with $d>0$ the
  other, because a slope and an intercept are hard to tell apart when most answers fall in one
  category.
- Any two parameters of `res.parameters["param"]` can be paired (`"g"` of a 3PL item, `"d1"` and
  `"d2"` of a GRM item, `"a1"` and `"a2"` of a two-factor model). A fixed parameter flattens the
  ellipse to a segment. A multiple-group model draws each group in its own colour.
- The ellipses use the covariance of the `se` method of the fit (`se="sandwich"` gives the robust
  ones). They are per item: the covariance between items is not shown.

### Bootstrap

`FitResult.bootstrap(data, key=...)` draws `n_replicates` data sets like the fitting data and
re-estimates the model on all of them together (Efron & Tibshirani, 1993):

- `kind="parametric"` (default): responses simulated from the fitted model, with the same group
  sizes and the same missing responses as `data`;
- `kind="nonparametric"`: respondents resampled with replacement within each group.

The result holds the replicate estimates, bootstrap standard errors and percentile intervals.
With `statistic(fit, data)` it also holds the bootstrap distribution of any quantity of a fit
and its data, and `p_value()` turns it into a parametric bootstrap test, useful for fit
statistics without a known reference distribution (Tollenaar & Mooijaart, 2003):

```python
boot = res.bootstrap(df, n_replicates=50, key=jax.random.key(1))
print(boot.parameters[["parameter", "estimate", "se", "boot_se", "lower", "upper"]].head())

m2_boot = res.bootstrap(
    df, n_replicates=50, key=jax.random.key(2), statistic=lambda fit, x: fit.m2(x)["m2"].iloc[0]
)
print(m2_boot.p_value())  # (1 + #{M2* >= M2}) / (1 + B)
```

Use a few hundred replicates for standard errors and more (999 or so) for $p$-values and
intervals. Each replicate starts from the estimates with the fit's parameter table and EM
settings; replicates that do not converge (or, in the parametric bootstrap, in which a category
is never observed) are left out with a warning. Not available for bifactor and two-tier models.
Validated against mirt's `boot.mirt()` and by a simulation of the type I error of the bootstrap
M2 test.

**Sampling weights and clusters.** For a fit with `weights=` (and `cluster=`), pass the same
`weights=` and `cluster=` with `kind="nonparametric"`. The replicates then follow the sampling
design (the rescaling bootstrap of Rao, Wu & Yue, 1992, as in R's survey package): in each group
(one stratum when clusters span groups), $n-1$ of the $n$ clusters, or of the respondents without
`cluster=`, are drawn with replacement, and the model is refitted with the weights multiplied by
$\frac{n}{n-1}$ times the number of draws. The bootstrap SEs estimate the same design-based
variance as `se="sandwich"`:

```python
boot_w = res_cl.bootstrap(
    df,
    n_replicates=20,
    key=jax.random.key(3),
    kind="nonparametric",
    weights=sampling_weights,
    cluster=schools,
)
```

The parametric bootstrap is not available under weights or clusters (it ignores the design).
Validated against an R recomputation (the survey package's replicate weights and mirt refits)
and by a repeated-sampling simulation of an informative two-stage design.

### Wald tests and profile-likelihood intervals

`FitResult.wald()` tests linear or nonlinear hypotheses about the parameters with the covariance
matrix of the fit (Wald, 1943): $W=(g-\mathbf c)^\top(\mathbf G\mathbf V\mathbf G^\top)^{-1}(g-\mathbf c)$.
Parameters are named as in `free_parameter_names` (`item.param`, `latent.param`; the group first
for multiple groups):

```python
print(res.free_parameter_names[:4])
print(res.wald({"q01.a": 1, "q02.a": -1}))  # a1 = a2
print(res.wald([{"q01.a": 1, "q02.a": -1}, {"q01.a": 1, "q03.a": -1}]))  # a1 = a2 = a3, df = 2
print(res.wald(lambda p: p["q01.a"] / p["q02.a"], rhs=1.0))  # nonlinear: the delta method
```

`FitResult.profile_ci(data)` gives profile-likelihood intervals: the parameter values at which
the likelihood-ratio statistic against the fit reaches the $\chi^2_1$ cut-off, each found by
refitting with the parameter fixed (Venzon & Moolgavkar, 1988; Chalmers, Pek & Liu, 2017).
Unlike the Wald interval $\hat\eta\pm1.96\,\mathrm{SE}$ they need not be symmetric and they
respect bounds: an interval that reaches a variance of 0 or a guessing parameter of 0 ends there
(`lower_at_bound`).

```python
print(res.profile_ci(df, params=["q01.a", "q01.d"]))
```

Each parameter costs a few dozen refits, so choose `params` for large models. If a refit with
the parameter fixed reaches a clearly higher likelihood than the fit (another local maximum),
that end is NaN with a warning. Validated against mirt's `wald()` and `PLCI.mirt()`.

For a fit with priors the log posterior is profiled, including the prior of the profiled
parameter itself. The refits run to a tighter tolerance than the fit (`1e-9`) with at least 2000
iterations, whatever `max_iter` the fit used. A refit that still does not converge is not used:
that end is NaN with a `ConvergenceWarning` that names the parameter and the end.

With sampling weights, pass the fit's `weights=` (and `cluster=`). The weighted pseudo-likelihood
is profiled, and each cut-off is scaled by the parameter's design effect (the `se="sandwich"`
variance over the inverse weighted information, column `design_effect`; Rao & Scott, 1984), so
the interval has the design-based coverage of the sandwich SE while keeping the shape of the
likelihood. Validated against an R recomputation (mirt refits with `survey.weights`).

## 7. Scoring

`FitResult.score()` estimates each respondent's latent ability $\theta$ with six methods:

| `method` | Definition | Extreme patterns (all lowest / highest) | All-missing row | When to use |
|---|---|---|---|---|
| `"EAP"` (default) | Posterior mean & SD on the fitted quadrature grid (Bock & Mislevy, 1982) | Finite | Prior mean & SD | Fast, low MSE for individual scores; good general default |
| `"MAP"` | Posterior mode with continuous normal prior $N(\mu_g,\sigma_g^2)$ & observed curvature SE | Finite | Prior mode $\mu_g$ & SD $\sigma_g$ | Modal Bayesian estimate without grid discretization |
| `"ML"` | Maximum likelihood & observed-information SE | $-\infty$ / $+\infty$, SE NaN | NaN, SE NaN | Prior-free score when reporting individual performance without shrinkage |
| `"WLE"` | Weighted likelihood $\partial\log L/\partial\theta + I'(\theta)/(2I(\theta))=0$ & observed curvature SE (Warm, 1989; Firth, 1993) | Finite | NaN, SE NaN | Prior-free score with reduced finite-test bias and finite extreme scores |
| `"PV"` | `n_draws` independent draws per respondent from the posterior (Mislevy, 1991), columns `pv1..pvM` | Finite | Drawn from the prior | Downstream population / regression analyses that must propagate measurement error |
| `"EAPsum"` | Posterior mean & SD given the summed score instead of the response pattern (Thissen et al., 1995) | Finite | NaN, SE NaN | Scores that depend on the summed score only (score conversion tables) |

- Bayesian methods (`"EAP"`, `"MAP"`, `"PV"`, `"EAPsum"`) use the respondent's group's estimated latent
  distribution as the prior; `"ML"` and `"WLE"` use the item likelihood only.
- Missing responses are dropped from the likelihood (and from $I(\theta)$ in `"WLE"`) for every
  method except `"EAPsum"`, which returns NaN for a row with any missing response (see below). In 3PL/4PL models, low-score patterns whose likelihood increases monotonically toward
  $-\infty$ due to guessing also return $-\infty$ with SE NaN under `"ML"`. For `Nominal` items,
  "lowest" / "highest" means the category with the smallest / largest category slope
  $a\,\mathrm{ak}_c$, which need not be category 0 / $K-1$ (e.g. with $\mathrm{ak}_1<0$ the all-0
  pattern has a finite ML estimate; mirt returns $-\infty$ there, see
  [Accuracy and validation](accuracy.md)).
- **Several local maxima.** `"MAP"`, `"ML"` and `"WLE"` maximize from each respondent's EAP
  estimate, as mirt's `fscores()` does. With 3PL / 4PL items, testlets or custom items (and for
  `"WLE"` with any items) the objective can have more than one local maximum, and the score is the
  one EAP leads to. `score(..., multimodal=True)` also searches from a grid (or, for several
  factors, from the quadrature nodes) and returns the highest maximum found; it is slower.
- **`method="PV"` requires an explicit JAX PRNG `key`** (e.g. `jax.random.key(0)`): flexpyirt
  never uses global random state, so results are fully deterministic given `key` while giving
  independent draws to respondents even when they share the same response pattern.

```python
scores_eap = res.score(df)  # default: method="EAP" -> columns theta, se
scores_map = res.score(df, method="MAP")
scores_ml = res.score(df, method="ML")
scores_wle = res.score(df, method="WLE")
print(scores_eap.head(3))  # theta, se (index follows df)
print(scores_wle.head(3))

# Plausible values require an explicit JAX PRNG key (deterministic given key).
key = jax.random.key(0)
pvs = res.score(df.iloc[:5], method="PV", key=key, n_draws=5)
print(pvs)  # columns pv1..pv5

new = df.iloc[:2].copy()
new.iloc[0, :3] = np.nan  # partly missing rows are scored too
print(res.score(new, method="MAP"))
```

The scored data need not be the data used for fitting (the columns must be the same items).

### Summed-score EAP

`summed_score_table(res)` lists, for every possible summed score, the posterior mean (`theta`) and
standard deviation (`se`) of $\theta$ among respondents with that score, and the probability of
the score under the fitted model (`probability`). It is a conversion table from summed scores to
the $\theta$ scale. `score(data, method="EAPsum")` looks each respondent up in it.

```python
from flexpyirt import summed_score_table

score_table = summed_score_table(res)  # score, theta, se, probability
print(score_table.head(4).round(3))
scores_sum = res.score(df, method="EAPsum")  # theta, se of each row's summed score
print(scores_sum.head(3))
```

- A respondent with a missing response gets NaN: a summed score over fewer items is not
  comparable with the table (mirt returns `NA` as well). Use `"EAP"` for incomplete data.
- The table uses the quadrature grid and latent distribution of the fit, like `"EAP"`. For a
  multiple-group model it has a `group` column, and each respondent is scored with the table of
  their group.
- Unidimensional models with `Normal` latent distributions only.

### Classification accuracy and consistency

When a test has cut scores (pass / fail, proficiency levels), `classification_accuracy(res,
cut_scores=...)` estimates from the fitted model how often the observed category agrees with the
true one (**accuracy**) and how often two parallel administrations would agree (**consistency**),
with Cohen's kappa for consistency. A score at or above a cut is in the higher category.

```python
from flexpyirt import classification_accuracy

cls = classification_accuracy(res, cut_scores=[5, 9])  # Lee (2010): cuts on the summed score
print(round(cls.accuracy, 3), round(cls.consistency, 3), round(cls.kappa, 3))
print(cls.by_cut.round(3))  # per cut: accuracy, consistency, kappa, false_positive, false_negative
print(cls.by_category.round(3))  # per category: true_proportion, proportion, accuracy, consistency

cls_theta = classification_accuracy(res, cut_scores=[-0.5, 0.8], method="rudner")  # cuts on theta
cls_data = classification_accuracy(res, cut_scores=[5, 9], data=df)  # over the respondents' EAPs
print(cls_theta.summary.round(3))
print(cls_data.summary.round(3))
```

- `method="lee"` (default; Lee, 2010) uses the exact distribution of the summed score given
  $\theta$, for every item model; the true category is that of the expected summed score.
  `method="rudner"` (Rudner, 2001, 2005) takes the estimate of $\theta$ as normal around $\theta$
  with standard error $1/\sqrt{I(\theta)}$. The results are checked against the R package cacIRT.
- Without `data` the indices are integrated over the fitted latent distribution on the quadrature
  grid; with `data` they are averaged over the respondents' estimates (`score_method`, default
  `"EAP"`).
- `scale="theta"` with Lee, or `scale="summed_score"` with Rudner, converts the cuts through the
  test characteristic curve (`by_cut` shows the converted cuts).
- `conditional` gives the accuracy and consistency at each quadrature node or respondent;
  `accuracy_table` (true x observed) and `consistency_table` are the joint distributions.
- For a multiple-group model the indices are computed per group, and every table has a `group`
  column (use `summary` instead of `accuracy` / `consistency` / `kappa`).
- The conditional accuracy jumps where the true category changes, so on the fitted grid the
  accuracy can differ from its value for a continuous latent distribution by up to about the node
  spacing (below 0.01 with the default 61 nodes); consistency and kappa are not affected.

## 8. Latent distributions and identification

The latent distribution is a normal `Normal`, with weights from the density normalized on the
grid.

```python
Normal.standard()  # N(0, 1), nothing estimated
Normal(free_var=True)  # N(0, σ²), variance estimated (mean fixed at 0)
Normal.free()  # mean and variance estimated
Normal(mean=0.5, var=1.2)  # fixed values
```

**Default**: in a single-group model without an explicit latent distribution, it is
$N(0,\sigma^2)$ with the variance estimated when every item is Rasch or PCM, and $N(0,1)$
otherwise. Rasch and PCM slopes are fixed at 1, so the variance carries the scale (as in mirt).

```python
rasch = fit(Model.uniform(Rasch(), items=items), df)
print(rasch.latent[["mean", "var", "var_se"]])
```

Estimating the latent mean or variance needs something that fixes the scale. flexpyirt checks
this before fitting and raises `IdentificationError` if it is missing.

- A free variance needs at least one **fixed slope** with a nonzero value (Rasch items,
  `.fix(a=...)`, or, with multiple groups, anchor items whose slopes are equal across groups).
- A free mean needs at least one **fixed intercept** (FIPC, or anchor items with multiple groups).

```python
from flexpyirt.errors import IdentificationError

try:
    fit(Model.uniform(TwoPL(), items=items).with_latent(Normal(free_var=True)), df)
except IdentificationError as e:
    print("IdentificationError:", e)
```

### Empirical histogram (EH)

`EmpiricalHistogram()` replaces the normal distribution with free weights on the quadrature nodes
(Woods, 2007), for skewed or multimodal latent distributions. The weights are re-estimated at every
EM iteration and count as parameters (`n_params`, AIC, BIC).

```python
from flexpyirt import EmpiricalHistogram

eh = fit(Model.uniform(TwoPL(), items=items).with_latent(EmpiricalHistogram()), df)
print(eh.latent)  # group, mean, var, sd, skewness, kurtosis (excess)
print(eh.latent_weights.head())  # group, node, weight
```

- **Identification**: unless fixed items set the scale (FIPC), the reference group's histogram is
  constrained to mean 0 and variance 1 at every iteration (mean only for Rasch/PCM). Under FIPC
  the histogram is free. With multiple groups every group uses EH, and focal groups are linked by
  anchor items.
- `min_weight` (default `1e-10`) is a floor on every node, so empty nodes keep finite log-weights.
- Standard errors are for the item parameters with the histogram held at its estimate (as in
  mirt).
- Scoring: EAP, ML, WLE and PV use the histogram; MAP needs a continuous prior and raises
  `SpecificationError`.
- Many histogram weights are only weakly determined, so EM converges slowly at tight tolerances;
  `BAEM(squarem=True)` helps.

### Davidian curves

`DavidianCurve(degree)` models a smooth non-normal unidimensional latent density
$h_k(z;\boldsymbol\phi) = P_k(z;\boldsymbol\phi)^2\varphi(z)$ using $k \in \{1,\dots,10\}$ angle
parameters `phi_1`…`phi_k` (Zhang & Davidian, 2001; Woods & Lin, 2009), analytically standardized
so the continuous mean and variance equal `mean` (default `0`) and `var` (default `1`) for every
$\boldsymbol\phi$. Unlike `EmpiricalHistogram`, it adds only $k$ latent parameters and provides
joint Oakes and Hessian standard errors for both item and latent parameters.

```python
from flexpyirt import DavidianCurve

theta_skew = (rng.chisquare(4.0, 1200) - 4.0) / np.sqrt(8.0)
skew_df = pd.DataFrame(simulate_2pl(a_true, d_true, theta_skew, rng), columns=items)

dc = fit(
    Model.uniform(TwoPL(), items=items).with_latent(DavidianCurve(3)),
    skew_df,
    method=BAEM(squarem=True),
)
print(dc.latent.round(3))  # mean, var, phi_1..phi_3 and SEs
print(dc.score(skew_df.iloc[:3], method="EAP").round(3))  # uses the fitted Davidian prior
```

`plot_latent_density()` draws the estimated density, here beside the normal density with the same
mean and variance (dashed). It takes every unidimensional latent distribution: a normal mixture is
drawn as its continuous density and an empirical histogram as steps. `latent_density()` returns the
numbers (`group`, `theta`, `density`):

```python
from flexpyirt import latent_density
from flexpyirt.plotting import plot_latent_density

print(latent_density(dc, [-1.0, 0.0, 1.0]).round(3))
ax_density = plot_latent_density(dc, normal_reference=True)
```

![Estimated Davidian density beside a normal density](images/plots/latent_density.png)

- **Identification**: `mean` and `var` follow the same rules as `Normal` (fixed at `0` and `1` by
  default; pass `free_var=True` for Rasch/PCM, or `DavidianCurve.free(degree)` under FIPC).
- **Scope**: unidimensional models (`with_factors()` raises `SpecificationError`), with one group
  or several: in `with_groups()` every group uses `DavidianCurve` with the same `degree`, each with
  its own shape, and focal groups free their mean and variance as for `Normal`
  (`with_groups(ref=DavidianCurve(2), focal=DavidianCurve(2, free_mean=True, free_var=True))`
  with anchors, or every group free under FIPC). To keep a group normal, fix its
  `phi_*` rows at 0 in the parameter table (a Davidian curve with all angles 0 is the normal
  density); mixing `Normal` and `DavidianCurve` groups raises `SpecificationError`.
- **Scoring**: `"EAP"` and `"PV"` use the fitted Davidian density; `"ML"` and `"WLE"` are
  likelihood-only; `"MAP"` raises `SpecificationError` because a Davidian density can be multimodal
  and vanish at real roots of $P_k$.
- **Near-normal traits and local maxima**: at $\boldsymbol\phi=\mathbf 0$ (the normal density) the
  first-order effects of `phi_1` and `phi_2` are pure location / scale changes, which the
  standardization removes, so the Fisher information is singular there (in `phi_1` for
  `degree=1`). When the trait is close to normal, the angles are poorly determined, their
  standard errors are unreliable, and a likelihood-ratio test of `DavidianCurve` against `Normal`
  does not follow its usual $\chi^2$ distribution; compare degrees (and `Normal`) by AIC / BIC
  instead (Woods & Lin, 2009). The likelihood can also have several local maxima (in a `degree=1`
  example the default start reached `phi_1 = 0.50` while a start at `-1.0` reached a fit 2.2
  log-likelihood points better), so for important analyses refit from a few starting angles
  (edit `value` of the `phi_*` rows of `Model.parameter_table()` and pass `table=`) and keep the
  fit with the highest `loglik`.

### Normal mixtures

`NormalMixture(n_components)` models the latent density as a finite mixture of $k \in
\{2,\dots,10\}$ normal components with one common set of item parameters (Mislevy, 1984), for
example a population made of two subpopulations. The shape follows mirt's `dentype = "mixture-k"`
(raw component 1 is $N(0,1)$; components $c\ge 2$ have `rmean_c`, `rvar_c` and
`logit_c` $=\log(\pi_c/\pi_1)$), and the whole mixture is analytically standardized so its
continuous mean and variance equal `mean` (default `0`) and `var` (default `1`), like
`DavidianCurve`. `latent` adds the standardized components: mixing proportions `pi_c`, means
`mean_c` and variances `var_c`, with delta-method SEs.

```python
from flexpyirt import NormalMixture

group_b = rng.random(1500) < 0.35
theta_bi = np.where(group_b, rng.normal(2.2, 0.6, 1500), rng.normal(0.0, 1.0, 1500))
bi_df = pd.DataFrame(simulate_2pl(a_true, d_true, theta_bi, rng), columns=items)

mix = fit(
    Model.uniform(TwoPL(), items=items).with_latent(NormalMixture(2)),
    bi_df,
    method=BAEM(squarem=True),
)
print(mix.latent[["pi_1", "pi_2", "mean_1", "mean_2", "var_1", "var_2"]].round(3))
print(mix.score(bi_df.iloc[:3], method="EAP").round(3))  # uses the fitted mixture prior
```

- **Identification and scope**: as for `DavidianCurve` (`free_var=True` for Rasch/PCM,
  `NormalMixture.free(k)` under FIPC; unidimensional models). Several groups work as for
  `DavidianCurve`: every group uses `NormalMixture` with the same `n_components` and its own shape.
  Equispaced and Gauss–Hermite grids are supported.
- **Scoring and fit**: `"EAP"` and `"PV"` use the fitted mixture, `"ML"` and `"WLE"` are
  likelihood-only, and `"MAP"` raises `SpecificationError` (a mixture prior can be multimodal).
  `item_fit()` (S-X2) integrates over each group's fitted mixture, as it does for `DavidianCurve`;
  `m2()` is not available yet.
- **Starting values, label switching, degenerate fits**: the components are exchangeable, so their
  numbering is arbitrary, and the likelihood can have several local maxima. Refit from a few
  starting shapes (`NormalMixture(2, means=[0, 2], variances=[1, 0.3], weights=[0.7, 0.3])`) and
  keep the highest `loglik`, or let `fit(..., n_starts=8, key=jax.random.key(0))` do this for you
  (see [Several starting values](#several-starting-values)). A `HeywoodWarning` flags a component
  with almost no weight, one narrower than the grid, one centred outside the grid, or two
  coinciding components: the data then support fewer components.
- **Grid resolution**: narrow components with many informative items make the posteriors about as
  narrow as the grid spacing; then refine the grid (e.g. `Quadrature.equispaced(121)`, spacing
  0.1) and check that `loglik` no longer changes.
- **mirt**: mirt's `dentype = "mixture-k"` estimates class-specific item parameters by default (a
  mixture IRT model). The flexpyirt model equals mirt's with every item constrained equal across
  classes (`invariance = c(<items>, "free_means", "free_var")`), up to the scale of $\theta$
  (see [Accuracy and validation](accuracy.md)).

### Latent regression (background covariates)

In large-scale assessments the latent trait is often regressed on person covariates (gender,
grade, home background):
$\theta_i\sim N(\mu+\mathbf x_i^\top\boldsymbol\beta,\ \sigma^2)$ (Mislevy, 1985). Declare the
covariates with `with_latent_regression()` and pass their values with `covariates=`, a
DataFrame holding those columns (or an array with the columns in the declared order):

```python
rng = np.random.default_rng(3)
n = 1000
background = pd.DataFrame({"ses": rng.normal(size=n), "girl": rng.binomial(1, 0.5, n)})
theta = 0.5 * background["ses"] - 0.3 * background["girl"] + rng.normal(size=n)
a, d = rng.lognormal(0, 0.3, 10), rng.normal(size=10)
p = 1 / (1 + np.exp(-(np.outer(theta, a) + d)))
lr_items = [f"q{j}" for j in range(1, 11)]
responses = pd.DataFrame((rng.random(p.shape) < p).astype(float), columns=lr_items)

lr_spec = Model.uniform(TwoPL(), items=lr_items).with_latent_regression(["ses", "girl"])
lr = fit(lr_spec, responses, covariates=background)
print(lr.latent[["beta_ses", "beta_ses_se", "beta_girl", "beta_girl_se"]])
```

The latent `mean` is the intercept $\mu$ and `var` the residual variance $\sigma^2$; they keep
their usual defaults (fixed at 0 and 1, or a free variance for Rasch / PCM), as in mirt.
Covariates are used as given (not centered). Code a categorical covariate as dummy columns
yourself. Every respondent then has their own prior, and scoring uses it: pass the covariates
again.

```python
pv = lr.score(responses, covariates=background, method="PV", key=jax.random.key(0), n_draws=5)
```

These plausible values are conditioned on the covariates. That matters for secondary analyses:
group means and regression coefficients computed from them are not attenuated, as they are
with plausible values drawn without the covariates (Mislevy, 1991). Analyze each plausible
value separately and combine the results with Rubin's rules (Rubin, 1987):
`pool_plausible_values()` takes each analysis's estimates and their sampling variances (or
covariance matrices) and returns the pooled estimates, their total variance (within plus
between plausible values) and $t$-based intervals. For example, a regression of the plausible
values on the covariates:

```python
from flexpyirt import pool_plausible_values

X = np.column_stack([np.ones(n), background[["ses", "girl"]].to_numpy()])
estimates, covariances = [], []
for m in range(pv.shape[1]):
    y_m = np.asarray(pv)[:, m]
    coef, *_ = np.linalg.lstsq(X, y_m, rcond=None)
    resid = y_m - X @ coef
    estimates.append(coef)
    covariances.append(resid @ resid / (n - 3) * np.linalg.inv(X.T @ X))
pooled = pool_plausible_values(
    np.array(estimates),
    np.array(covariances),
    names=["intercept", "ses", "girl"],
    df_complete=n - 3,
)
print(pooled.summary().round(3))
```

`df_complete` is the degrees of freedom of the analysis on complete data (here $n-3$); with it the
intervals use the small-sample degrees of freedom of Barnard and Rubin (1999). Leave it out for
the large-sample rule, which is accurate when the analysis has hundreds of degrees of freedom or
more. `pooled.fraction_missing` is the fraction of information lost to the measurement error of
the latent trait.

With several groups (`with_groups()`), each group has its own intercept and residual variance,
set by the group's `Normal` as without covariates (the reference group's are fixed at 0 and 1),
and the coefficients are shared by the groups:

```python
track = np.where(rng.random(n) < 0.5, "general", "vocational")
lr_groups = (
    Model.uniform(TwoPL(), items=lr_items)
    .with_groups(general=Normal.standard(), vocational=Normal.free())
    .equal_across_groups(items=None)
    .with_latent_regression(["ses", "girl"])
)
lr_mg = fit(lr_groups, responses, group=track, covariates=background)
print(lr_mg.latent[["group", "mean", "var", "beta_ses", "beta_girl"]])
```

To give a group its own coefficients, give its `beta_*` rows their own `free_id` in the parameter
table (`-1` asks for a fresh one) and pass the table:

```python
table = lr_groups.parameter_table(responses, group=track)
own = (table["group"] == "vocational") & table["param"].str.startswith("beta_")
table.loc[own, "free_id"] = -1
lr_own = fit(lr_groups, responses, group=track, covariates=background, table=table)
```

A covariate that is constant within every group (a group indicator, say) duplicates the free
group means and raises `IdentificationError`.

With two or three confirmatory factors (`with_factors()`), each covariate has one coefficient per
factor, `beta_<name>_<m>` for factor `m`, and the factor means, variances and correlations become
the intercepts and the residual covariance:
$\boldsymbol\theta_i\sim N(\boldsymbol\mu+B^\top\mathbf x_i,\Sigma)$. To leave a covariate out
of one factor's regression, fix its `beta_<name>_<m>` row at 0 in the parameter table.

```python
lr2 = (
    Model.uniform(TwoPL(), items=lr_items)
    .with_factors({"reading": lr_items[:5], "math": lr_items[5:]}, correlated=True)
    .with_latent_regression(["ses", "girl"])
)
res2 = fit(lr2, responses, covariates=background)
res2.latent[["beta_ses_1", "beta_ses_2", "cor_12"]]
```

Latent regression is available for unidimensional models and confirmatory models with two or
three factors (not bifactor, two-tier or exploratory models, and on product grids, not
`Quadrature.qmc()`), with a `Normal` latent distribution in every group, with every `se` (including the sandwich with sampling weights and clusters for survey data), and with EAP, MAP, ML, WLE and PV scoring.
After the fit, pass the covariates again wherever the statistic needs the respondents' priors:
`item_fit()`, `person_fit()`, `local_dependence()`, `m2()` (complete data), `jsi()` and
`score(method="EAPsum")` take `covariates=`, and `simulate_responses(res, covariates=, key=)`
simulates one respondent per row. The expected tables of S-X2, LD and M2 are sums over the
respondents' own priors, and the EAPsum of each respondent uses their own prior. Information
curves and true-score equating use the item parameters only and work as usual. Marginal
reliability, `summed_score_table()`, observed-score equating, `score_distribution()`,
`scale_table()`, `project()` and `dif()` raise `SpecificationError`: they need one population
distribution of the latent trait, which a latent regression does not have. A row
of covariates per respondent also means that rows are only merged when the covariates are
equal too, so with continuous covariates estimation takes longer than without them.

### Several starting values

Models whose likelihood can have several local maxima (normal-mixture latent densities, 3PL and
4PL guessing parameters, nominal items) can be fitted from several starting values at once:

```python
import jax

mix8 = fit(
    Model.uniform(TwoPL(), items=items).with_latent(NormalMixture(2)),
    bi_df,
    n_starts=8,
    key=jax.random.key(0),
)
print(mix8.starts)  # start, loglik, log_posterior, converged, n_iter, best
```

Start 1 is the usual starting value. Starts 2 to `n_starts` add normal noise with standard
deviation `start_scale` (default 0.5) to every free parameter on a scale where its bounds
disappear (unchanged for unbounded parameters such as slopes and intercepts, $\log$ of the
distance to the bound for variances, $\operatorname{logit}$ for parameters between two bounds
such as $g$), so every start is inside the bounds. The result is the start with the highest log
posterior among the converged starts; when several starts reach the same maximum (up to
rounding), the earliest one is kept, so start 1 is reported unless another start is really better.
Standard errors are computed for that solution only. `key` (a JAX PRNG key) is required and makes
the starts reproducible. `starts` is `None` for a single start and is not saved by `to_json`.

All starts are estimated in one compiled computation, so the model is compiled once. On a GPU the
starts run in parallel (a start that has converged stops changing while the others continue); on
a CPU they run one after another, so the time is that of fitting them one by one.

## 9. Multiple groups

Calibrate responses from several populations (grades, test years, language versions) together.
Anchor items with parameters equal across groups link the scales, and the focal groups' latent
means and variances are estimated.

```python
n_per_group = 1200
theta_ref = rng.normal(0.0, 1.0, n_per_group)
theta_foc = rng.normal(0.5, 1.1, n_per_group)
d_foc = d_true.copy()
d_foc[6:] += rng.normal(0, 0.4, n_items - 6)  # non-anchor items may differ between groups
mg_df = pd.DataFrame(
    np.vstack(
        [simulate_2pl(a_true, d_true, theta_ref, rng), simulate_2pl(a_true, d_foc, theta_foc, rng)]
    ),
    columns=items,
)
group = np.repeat(["ref", "focal"], n_per_group)

anchors = items[:6]
# Groups are defined in keyword order; the first is the reference group.
mg_spec = (
    Model.uniform(TwoPL(), items=items)
    .with_groups(ref=Normal.standard(), focal=Normal.free())
    .equal_across_groups(items=anchors)  # all parameters equal across groups
)
mg = fit(mg_spec, mg_df, group=group, quadrature=Quadrature.equispaced(81, bounds=(-8, 8)))
print(mg.latent)
print(mg.items[mg.items["item"] == "q01"])  # anchors have the same values in both groups
```

- `group=` gives each row's group label. Labels must match the groups declared in
  `with_groups()`. Integer labels match as strings (`1` is the group `"1"`); mixing `1` and `"1"`,
  or a missing label, is an error.
- By default, parameters of items that are not made equal are **estimated separately per group**
  (mirt `multipleGroup`'s default).
- `equal_across_groups(items=..., params=["a"])` makes only some parameters equal. `items=`
  accepts a list of names or a function such as `lambda name: name.startswith("q0")`.
- Estimating a focal group's variance with no anchors, or with only intercepts equal, raises
  `IdentificationError`. If a focal group's mean is linked by a single parameter, flexpyirt warns
  because the estimate tends to be unstable.
- With multiple groups, `items` has a `group` column. Pass groups to `score(data, group=labels)`.

```python
mg_scores = mg.score(mg_df.iloc[[0, -1]], group=["ref", "focal"])
print(mg_scores)
```

### Many groups

For dozens or hundreds of groups (schools, school × grade), pass the groups to `with_groups()` as
one mapping; its insertion order defines the groups and the first is the reference group. Group
labels then need not be Python identifiers, and the anchors are declared once for every group:

```python
schools = [f"school_{k:03d}" for k in range(1, 101)]
many_spec = (
    Model.uniform(TwoPL(), items=items)
    .with_groups({"school_000": Normal.standard()} | {s: Normal.free() for s in schools})
    .equal_across_groups(items=None)  # every item invariant: one scale, a mean/variance per school
)
print(len(many_spec.resolved_groups()))
```

With two or more groups the E-step runs over blocks of each group's response patterns, so its cost
grows with the number of respondents rather than with respondents × groups, and the compile time
does not grow with the number of groups (times for 10, 50 and 200 groups are on the
[performance page](performance.md)). `mg.latent` has one row per group. Items whose parameters differ across many
groups (no `equal_across_groups()`) and `se="crossprod"` / `"sandwich"` still scale with the number
of groups.

### Differential item functioning (DIF)

`dif(data, group=..., items=...)` runs multiple-group likelihood-ratio tests, one refit per item.
With `scheme="add"` (default) the fitted model is the baseline and the item's parameters are made
equal across groups; with `scheme="drop"` (start from a model with the items equal) they are freed.
`params=["d"]` tests only some parameters. `x2 = 2(loglik_free - loglik_constrained)`, `df` is the
number of parameters the constraint removes, and `aic`, `sabic`, `hq`, `bic` are the model with
the item free minus the constrained one (negative values favour DIF), as in mirt's `DIF()`.
`adj_p` is Holm-adjusted over the tested items by default (`p_adjust="BH"` or `"none"`).
The refits of all tested items are estimated together in one compiled computation, so testing many
items does not compile the model once per item.

If the model has other equality constraints on the tested parameters (for example
`equal_across_items()`), the two models stay nested: `"add"` also makes equal every parameter that
is tied to the tested ones (equality is transitive, and `df` counts it), and `"drop"` keeps the
equalities inside each group while removing the ones across groups. Parameters that `"add"` makes
equal must have the same bounds.

```python
# Likelihood-ratio DIF tests: constrain each non-anchor item's parameters to be equal across
# groups and refit (mirt's DIF(scheme = "add")).
dif_table = mg.dif(mg_df, group=group, items=items[6:9])
print(dif_table.round(4))  # item, converged, aic, sabic, hq, bic, x2, df, p, adj_p
```

`plot_item_curves` on a multiple-group fit draws each group's curve, with the observed
proportions of each group when `data` and `group` are given: the DIF plot of an item.

```python
from flexpyirt.plotting import plot_item_curves

fig_dif = plot_item_curves(mg, items[6:9], data=mg_df, group=group)
```

![Item characteristic curves per group (DIF plot)](images/plots/dif.png)

To screen every item, use `dif_screen(spec, data, group=..., strategy=...)`. It builds the models
from `spec` itself (anchors and constraints come from `anchor_items`, `items` and `params`) and
purifies the anchor set:

- `"all_others"`: each item is tested with all other items as anchors (one round).
- `"sequential_free"`: then the flagged items are freed and the others retested, until the flags
  repeat.
- `"sequential_constrain"`: start from known anchors (`anchor_items=`) with every other item free;
  the items without DIF are then constrained and the flagged ones retested.

`p_adjust="BH"` is the default for screening, and `alpha=0.05` the flagging level. `test="wald"`
replaces each pair of fits by one fit with standard errors (`dif(..., test="wald")` does the same
for a fit you built). The result has `table` (the tests against the final anchors), `history`
(each round), `flagged_items`, `anchor_items` and `fit`, the final model with the flagged items
free, ready for scoring.

`dif_effect_sizes(result)` quantifies the differences of a multiple-group fit, each focal group
against the first group: the signed and unsigned differences of the expected item scores
integrated over the focal latent density (Chalmers, 2018), with `data` also the expected-score
standardized difference (Meade, 2010) and the RMSD of each group (best computed on an invariant
fit), and one test row (`level == "test"`) for the expected test score.

```python
from flexpyirt import dif_effect_sizes, dif_screen

# Screen q07-q09 (the other items are anchors): start from the anchors q01-q06, test each item with a
# Wald test (one fit with standard errors per round), constrain the items that show no DIF and
# retest the flagged ones until the flags repeat (mirt's DIF(scheme = "add_sequential")).
screen = dif_screen(
    Model.uniform(TwoPL(), items=items).with_groups(ref=Normal.standard(), focal=Normal.free()),
    mg_df,
    group=group,
    items=items[6:9],
    anchor_items=anchors,
    strategy="sequential_constrain",
    test="wald",
)
print(screen.table.round(4))  # item, x2, df, p, adj_p, flagged, converged
print("flagged:", screen.flagged_items)

# Effect sizes on the final, partially invariant fit (focal minus reference).
effects = dif_effect_sizes(screen, data=mg_df, group=group)
print(effects.round(3))
```

`plot_dif_effects()` shows where on $\theta$ the groups differ: the difference of the expected item
scores, focal minus reference, for the flagged items, with the signed and unsigned effect sizes in
the legend. The shading is the focal latent density that weights them, so a large difference where
there is nobody stands out as such. For a `FitResult` the items whose estimates differ between the
groups are drawn, `items=` chooses others, and `level="test"` draws the sum over the items. The
numbers come from `expected_score_difference(result, theta)`:

```python
from flexpyirt import expected_score_difference
from flexpyirt.plotting import plot_dif_effects

differences = expected_score_difference(screen, [-1.0, 0.0, 1.0], items=["q07"])
print(differences.round(3))  # group, level, item, theta, reference, focal, difference
fig_dif_effects = plot_dif_effects(screen)
```

![Differences of the expected scores of the flagged items](images/plots/dif_effects.png)

### Score tests of constraints (Lagrange multiplier)

`FitResult.lagrange()` asks whether releasing constraints would improve the fit, using the
restricted fit only (Rao, 1948; Glas, 1998). Each test names parameters as `item.param` (the group
first for multiple groups): a fixed parameter is freed, and a parameter that shares its value with
others (an equality across groups or items) gets a value of its own. It needs no refit, so it is
a quick way to check every anchor of a multiple-group fit for DIF:

```python
anchor_check = mg.lagrange(
    mg_df, [f"focal.{item}.d" for item in anchors], group=group, p_adjust="holm"
)
print(anchor_check)  # parameters, X2, df, p, p_adjusted
joint = mg.lagrange(mg_df, [["focal.q01.a", "focal.q01.d"]], group=group)  # df = 2
```

The statistic is $\mathbf s^\top\mathbf I^{-1}\mathbf s$ with the score and the observed
information of the released model at the restricted estimates; it is asymptotically equivalent
to the likelihood-ratio test. Validated against a recomputation from mirt (mirt's own
`lagrange()` gives a different, incorrect value when an equality is split; see [Accuracy and validation](accuracy.md)).
With sampling weights, pass the fit's `weights=` (and `cluster=`): the statistic then uses the
design-based variance of the weighted score (the generalized score test of Boos, 1992, and Rao,
Scott & Skinner, 1998), validated against an R recomputation.

### Observed-score DIF (Mantel–Haenszel, logistic regression)

flexpyctt screens items for DIF without fitting an IRT model: respondents are matched on their
total score (or on `anchor_items`, or an external `matching` variable) and the groups are compared
at each score. `mantel_haenszel()` gives the Mantel–Haenszel $\chi^2$, the common odds ratio
$\hat\alpha_{MH}$, the ETS delta $\Delta_{MH}=-2.35\ln\hat\alpha_{MH}$ and the ETS classes A / B / C;
`logistic_dif()` tests uniform and non-uniform DIF with nested logistic regressions and reports
Nagelkerke's $\Delta R^2$. `mantel()` (ordered polytomous items) and
`generalized_mantel_haenszel()` (several focal groups, or unordered categories) take the same
arguments. With `purify=True`, flagged items are removed from the matching score and the tests
are repeated until the flagged set repeats.

```python
from flexpyctt import logistic_dif, mantel_haenszel

# 20 binary items; the focal group has a lower mean, and items q03 and q07 are harder for it
# (uniform DIF).
dif_rng = np.random.default_rng(7)
dif_theta = np.concatenate([dif_rng.normal(0.0, 1.0, 1200), dif_rng.normal(-0.5, 1.0, 800)])
dif_group = np.repeat(["ref", "focal"], [1200, 800])
dif_shift = np.where(dif_group[:, None] == "focal", np.isin(np.arange(20), [2, 6]) * 0.8, 0.0)
dif_prob = 1 / (1 + np.exp(-1.2 * (dif_theta[:, None] - np.linspace(-1.5, 1.5, 20) - dif_shift)))
dif_df = pd.DataFrame(
    (dif_rng.random((2000, 20)) < dif_prob).astype(int),
    columns=[f"q{j:02d}" for j in range(1, 21)],
)

mh = mantel_haenszel(dif_df, group=dif_group, focal="focal", purify=True, p_adjust="holm")
print(mh.table[["item", "chi2", "delta", "ets_class", "adj_p", "flagged"]].round(3).head(8))
print(mh.flagged_items, mh.n_iter, mh.converged)
lr = logistic_dif(dif_df, group=dif_group, focal="focal", purify=True, p_adjust="holm")
print(lr.table.loc[lr.table["flagged"], ["item", "chi2", "delta_r2", "jodoin_gierl_class"]])
```

- $\Delta_{MH}<0$ means the item is harder for the focal group at the same total score. Class C
  (here q03 and q07) needs $|\Delta_{MH}|\ge1.5$ and significantly above 1; class A means
  $|\Delta_{MH}|<1$ or not significant. `classification="effect_size"` uses the thresholds only.
- Matching is on the observed total, so with large group differences in ability and few items
  some items without DIF can be flagged (q17 here, with a negligible effect size): read the
  effect sizes, not only the p-values.
- The matching items must be complete: drop rows with missing responses first.

## 10. Fixed item parameter calibration (FIPC)

Fix some items at the values of an already scaled item bank and estimate the new items and the
latent distribution. The fixed items set the scale, so the latent mean and variance are estimated
(equivalent to Kim's (2006) MWU-MEM).
The latter is not automatic for `Normal`: without `Normal.free()` the population stays at
$N(0, 1)$, and `fit()` emits `FixedLatentWarning`.

```python
theta_new = rng.normal(0.4, 1.15, 2000)
fipc_df = pd.DataFrame(simulate_2pl(a_true, d_true, theta_new, rng), columns=items)

bank = pd.DataFrame({"item": items[:6], "a": a_true[:6], "d": d_true[:6]})
fipc_spec = (
    Model.uniform(TwoPL(), items=items)
    .fix_from(bank)  # fix the bank items in every group
    .with_latent(Normal.free())  # estimate the mean and variance
)
fipc = fit(fipc_spec, fipc_df, quadrature=Quadrature.equispaced(81, bounds=(-8, 8)))
print(fipc.latent[["mean", "var"]])  # generating values: mean 0.4, variance 1.3225
```

For a bank in IRT form ($a, b$), pass `parameterization="irt"` (converted with $d=-ab$; GRM uses
columns `b1`, `b2`, … with $d_k=-ab_k$, and GPCM/PCM use step difficulties `b1`, `b2`, … with
$d_k=-a\sum_{c=1}^{k}b_c$). A bank of Rasch or PCM items may omit the `a` column.

```python
bank_irt = pd.DataFrame({"item": items[:6], "a": a_true[:6], "b": -d_true[:6] / a_true[:6]})
fipc_spec_irt = (
    Model.uniform(TwoPL(), items=items)
    .fix_from(bank_irt, parameterization="irt")
    .with_latent(Normal.free())
)
```

## 11. Priors and MAP estimation

Attach prior distributions to item parameters with `Model.prior(*, param, dist, items=None)` to
perform Bayes modal (MAP) estimation (Mislevy, 1986; Swaminathan & Gifford, 1986). Four
natural-scale priors are provided:

| Class | Support | Typical use |
|---|---|---|
| `NormalPrior(mean, sd)` | $(-\infty, \infty)$ | Intercepts `d` / `dk`, or slopes `a` |
| `LogNormalPrior(mean_log, sd_log)` | $(0, \infty)$ | Slopes `a` ($\log a \sim N(\mu, s^2)$) |
| `BetaPrior(a, b)` | $(0, 1)$ | 3PL / 4PL asymptotes `g` and `u` |
| `LogitNormalPrior(mean_logit, sd_logit)` | $(0, 1)$ | 3PL / 4PL asymptotes ($\operatorname{logit} g \sim N(\mu, s^2)$) |

Priors are evaluated directly on the **natural parameter scale** without a Jacobian term
(matching R mirt's log-prior objective `LL.Priors`). `LogitNormalPrior` is the density of $g$
when $\operatorname{logit} g$ is normal (Aitchison & Shen, 1980), so its formula contains
$-\log g - \log(1 - g)$: that term is part of the density of $g$, not a change of scale. For
example, `LogitNormalPrior(-1.0986, 0.5)` centers $g$ on $1/4$, the chance rate of four-option
items. flexMIRT's `Guessing : Normal(mean, sd)` (and R mirt's `PRIOR = (..., g, norm, mean, sd)`)
describes the same distribution of $g$ but maximizes the posterior over $\operatorname{logit} g$,
which leaves that term out, so its estimates of $g$ typically lie somewhat closer to $1/2$. To
reproduce those estimates, pass `mode_scale="logit"`:
`LogitNormalPrior(-1.0986, 0.5, mode_scale="logit")` evaluates
$\log\phi(\operatorname{logit} g; \mu, s)$ without the Jacobian, so the MAP estimate, the
log posterior and the standard errors are those of the logit-metric objective (the SE of $g$
is the delta-method SE $g(1-g)\,\mathrm{SE}(\operatorname{logit} g)$). In a multiple-group model, `.prior()`
applies to every group, and a parameter shared across groups (same `free_id`) is counted **once**.
Fixed parameters ignore their prior. For the mean and variance of a group's latent distribution, use
`Model.latent_prior()` (below).

```python
map_spec = (
    Model.uniform(ThreePL(), items=df_3pl.columns)
    .prior(param="a", dist=LogNormalPrior(0.2, 0.3))
    .prior(param="d", dist=NormalPrior(0.0, 2.0))
    .prior(param="g", dist=BetaPrior(5, 17))
)
map_res = fit(map_spec, df_3pl)
print(map_res.loglik, map_res.log_posterior)
print(map_res.items[["item", "a", "d", "g", "g_se"]].head(3).round(3))
assert (map_res.history["log_posterior"].diff().dropna() >= -1e-8).all()
```

- `res.loglik` stays the marginal log-likelihood only; `res.log_posterior` reports
  $\ell(\hat\eta) + \log\pi(\hat\eta)$ (equal to `loglik` when no priors are active).
- Both plain EM and SQUAREM are monotone in `history["log_posterior"]`.
- Standard errors (`se="oakes"` and `se="hessian"`) add the prior's negative Hessian
  $-\nabla^2_\eta\log\pi(\hat\eta)$ to the observed information matrix and remain identical to
  each other; `se="crossprod"` and `se="sandwich"` add it to the cross-product in the same way.
- `res.aic` and `res.bic` emit a `FlexpyirtWarning` when priors are active because they evaluate
  the likelihood at the MAP estimate rather than the MLE.

### Priors on a group's mean and variance

In small groups the maximum-likelihood estimates of the latent mean and variance are unstable. With
priors from `Model.latent_prior()` they are estimated by their posterior mode as well.

```python
from flexpyirt import InverseWishartPrior

small = np.r_[0:n_per_group, n_per_group : n_per_group + 40]  # only 40 focal respondents
small_spec = mg_spec.latent_prior(
    mean=NormalPrior(0.0, 1.0),
    covariance=InverseWishartPrior.from_mode(1.0, weight=5.0),
)
small_ml = fit(mg_spec, mg_df.iloc[small], group=group[small])
small_map = fit(small_spec, mg_df.iloc[small], group=group[small])
print(small_ml.latent)
print(small_map.latent)
```

- The mean takes a `NormalPrior` and the variance an `InverseWishartPrior` (an inverse gamma
  distribution in one dimension). The two are independent, and either may be given alone.
- `InverseWishartPrior.from_mode(1.0, weight=5.0)` has its mode at a variance of 1.0 and counts as the
  information of 5 persons. `weight` must be greater than 2. The density is that of the variance, not
  of the standard deviation.
- A prior on the mean shrinks group differences towards its center. When you study the group
  differences themselves, leave `mean` out or compare results over several strengths. In large groups
  the priors have almost no effect.
- A parameter that is not estimated ignores its prior, so a reference group fixed at $N(0, 1)$ does not
  change. `groups=["focal"]` selects groups; call it repeatedly for different priors per group.
- Groups whose means or variances are constrained to be equal in the parameter table (same `free_id`)
  must have the same prior on them. It is counted once, so `weight` is the information of that many
  persons for these groups together.
- When prior and data disagree extremely, the posterior can have two modes. If in doubt, refit from
  other starting values.
- It needs `Normal` latent distributions. With two or more factors only `mean` is available (a
  dictionary of factor names sets it per factor). It is not available with bifactor, two-tier or
  exploratory models, latent regression, item designs, testlet copulas, adaptive QMC, MH-RM or SOMALA. `dif()` and
  `dif_screen()` reject it, as they do other priors.

## 12. Editing the ParameterTable

Every constraint is a column of the ParameterTable (like mirt's `pars = "values"`). Take the
table out, edit it with pandas and pass it to `fit(..., table=...)`; the table overrides the
`Model`'s settings.

```python
table = spec.parameter_table(df)
print(table.head(4))
```

| Column | Meaning |
|---|---|
| `group`, `item`, `param` | Row identifiers (the single group is `"all"`; latent rows have `item == "__latent__"` and `param` `mean` / `var`) |
| `model` | Item model name (edits are ignored) |
| `value` | Starting value (the fixed value if not free) |
| `free` | Whether the parameter is estimated |
| `lower`, `upper` | Bounds; starting values must lie strictly inside |
| `prior` | Prior object (`NormalPrior`, `LogNormalPrior`, `BetaPrior`, `LogitNormalPrior`, or `None`; ignored if fixed). A latent `mean` row takes a `NormalPrior`, a `var` row an `InverseWishartPrior` |
| `free_id` | Free-parameter number. **Rows with the same number are constrained to be equal.** Newly freed rows may keep `-1` (they get a number) |

```python
edited = table.copy()
row = (edited["item"] == "q05") & (edited["param"] == "a")
edited.loc[row, "value"] = 1.0
edited.loc[row, "free"] = False  # fix q05's slope at 1
row_d = (edited["item"] == "q05") & (edited["param"] == "d")
edited.loc[row_d, "value"] = 0.3  # change only the intercept's starting value
res_edit = fit(spec, df, table=edited, se=None)
print(res_edit.items.set_index("item").loc["q05", ["a", "d"]])
```

- Rows cannot be added, removed or renamed (`SpecificationError`).
- Rows sharing a `free_id` may belong to different groups and to **different items** (also of
  different item models, e.g. a slope shared by 2PL and GRM items); within one item a `free_id`
  maps to one parameter, and the shared rows must agree on bounds and prior.
- `free_id` can only say that parameters are **equal**. A fixed difference between two groups' means or
  an order such as "the mean of `g1` is below that of `g2`" cannot be written in the table.
- A fixed row is not held equal to free rows, even with their `free_id` (`FlexpyirtWarning`). To give
  a group the mean of a reference group that is fixed at 0, fix its mean at 0 too.
- Settings the table cannot express raise an error that names the rows (`group`, `item`, `param`)
  and says what to change.

### Equality constraints across items

`Model.equal_across_items(items=..., params=[...])` makes each listed parameter one common
parameter for the selected items (within each group, like mirt's `CONSTRAIN`). It combines with
`equal_across_groups`, and is the same as giving those rows one `free_id` in the table.

```python
# One common slope for every item (a "1PL" with N(0, 1)); intercepts stay item-specific.
common_spec = Model.uniform(TwoPL(), items=items).equal_across_items(items=None, params=["a"])
res_common = fit(common_spec, df, se="oakes")
print(res_common.items[["item", "a", "a_se", "d"]].head(3))
print(res_common.n_params)  # 1 slope + one intercept per item
```

- Items connected by such constraints are solved jointly in the M-step; SEs, SQUAREM, priors
  (counted once per shared parameter), JSON and the other features work as usual.
- A common free slope does not identify a free latent variance (`IdentificationError`), just as
  separate free slopes do not.

### Item designs (LLTM)

`Model.with_item_design(design)` writes an item parameter as a linear function of item features,
$d_j=\mathbf q_j^\top\boldsymbol\beta$: the linear logistic test model (Fischer, 1973) for Rasch
items, and its 2PL form (Embretson, 1999). `design` is a DataFrame with one row per item and one
column per feature (add a column of ones for an intercept). The coefficients
$\boldsymbol\beta$ are estimated, with standard errors, and reported in `FitResult.item_design`:

```python
features = pd.DataFrame({"intercept": 1.0, "second_half": [0.0] * 6 + [1.0] * 6}, index=items)
lltm = fit(Model.uniform(Rasch(), items=items).with_item_design(features), df)
print(lltm.item_design)  # feature, estimate, se
print(lltm.parameters.query("param == 'd'")[["item", "estimate", "se"]].head(3))
```

- `param="a"` structures the slopes of 2PL items instead of the intercepts. Items not in
  `design` keep their own parameter.
- The design must have full column rank. The structured item parameters appear in `parameters` as
  derived values (`free` false) with delta-method standard errors; scoring, fit statistics and
  the other methods use them as given.
- With several groups the coefficients are common to the groups: the structured parameters are
  equal across groups and link the groups' scales like anchor items. Models with several factors,
  bifactor and two-tier models work the same way.
- Plain EM or SQUAREM (`BAEM(squarem=True)`), several starts (`n_starts=`); every `se`, sampling weights (`weights=`, with `se="sandwich"` and `cluster=`). The result
  saves to JSON and loads back like any other.
- Validated against TAM (`tam.mml(A = )`, `tam.mml.2pl(A = )`, including PCM / GPCM designs and a
  design on slopes and intercepts together, two groups and two factors). TAM's standard errors of the coefficients differ
  ([Accuracy and validation](accuracy.md)).

**Polytomous items (LPCM).** Index `design` by `(item, param)` to give each category
intercept $d_{jk}$ of PCM, GPCM or GRM items its own row: the linear partial credit model
(Fischer & Ponocny, 1994). Here each item's location depends on a feature, and the steps are
common to all items ($d_{jk}=k\,(\beta_0+\beta_1 f_j)+\sum_{h=2}^{k}\tau_h$):

```python
rows = [(item, f"d{k}") for item in grm_df.columns for k in (1, 2, 3)]
lpcm_design = pd.DataFrame(
    {
        "location": [float(k[1:]) for _, k in rows],  # k * location
        "late_item": [float(k[1:]) * (item in ("s4", "s5")) for item, k in rows],
        "step2": [float(k in ("d2", "d3")) for _, k in rows],
        "step3": [float(k == "d3") for _, k in rows],
    },
    index=pd.MultiIndex.from_tuples(rows),
)
lpcm_spec = Model.uniform(PCM(n_categories=4), items=grm_df.columns)
lpcm = fit(lpcm_spec.with_item_design(lpcm_design), grm_df)
print(lpcm.item_design)
```

The same index structures several parameters at once, such as the rows `("q01", "a")`
and `("q01", "d")` of a 2PL item.

## 13. Choosing the quadrature grid

The latent weights are normalized on the grid $[\text{lower}, \text{upper}]$, so a distribution cut
off at the grid's ends affects the estimates. The default 61 points on $[-6, 6]$ are enough near
$N(0,1)$. When **an estimated group's variance is large (above 2) or its mean is far from 0**,
widen the grid while keeping the spacing.

```python
wide = Quadrature.equispaced(81, bounds=(-8, 8))  # same 0.2 spacing, wider range
```

The reported `var` is the parameter of the normal distribution before the grid cuts it off; the
variance of the distribution on the grid is slightly smaller. mirt updates the variance with
closed-form moments, so where the grid ends matter its values differ from flexpyirt's. Widening
the grid makes them agree (see [Theory](theory.md) and [Accuracy and validation](accuracy.md)).

**Gauss–Hermite.** For `Normal` latent distributions, `Quadrature.gauss_hermite(n)` places `n`
Gauss–Hermite nodes per dimension and reweights them for the estimated mean and variance; it is
usually more accurate than an equispaced grid with the same number of points near $N(0,1)$, but
loses accuracy for variances well above 1. `NormalMixture` can use it too (each component is
reweighted like a `Normal`). `EmpiricalHistogram` and `DavidianCurve` need an equispaced grid.

```python
gh = Quadrature.gauss_hermite(41)
res_gh = fit(spec, df, quadrature=gh)
print(round(res_gh.loglik - res.loglik, 6))  # differs from the 61-point equispaced fit by < 1e-4
```

## 14. Confirmatory multidimensional models

Fit confirmatory models with two to nine factors with `.with_factors({...})`. Each entry maps a factor
name to the items loading on it; an item may load on several factors (cross-loading), and slopes on
unloaded factors are fixed at `0`. Item parameters become `a1`…`aD` and `d` (`d1`… for GRM / GPCM /
PCM), matching mirt's slope–intercept form $z = \mathbf a^\top\boldsymbol\theta + d$.

The latent distribution is multivariate normal with means fixed at `0`, variances fixed at `1` (or
variances free when all items are `Rasch` or `PCM`), and correlations free by default (matching
mirt's `COV = F1*F2`; pass `correlated=False` for orthogonal factors). Product quadrature defaults
to mirt's `select_quadpts` (31 points per dimension for 2 factors, 15 per dimension for 3 factors
on $[-6, 6]$). Four or more factors have no product grid: pass `quadrature=Quadrature.qmc()` (four
or five factors; six with at least 16,384 points, `Quadrature.qmc(16_384)`) or
`Quadrature.adaptive_qmc()` (up to nine). The examples below use two factors;
scoring, standard errors and the other methods of this section are described for two and three
factors.

```python
a_mirt = np.array(
    [
        [1.3, 0.0],
        [1.1, 0.0],
        [1.4, 0.0],
        [1.0, 0.0],
        [1.2, 0.0],
        [0.7, 0.8],  # cross-loading on both factors
        [0.0, 1.2],
        [0.0, 1.5],
        [0.0, 1.0],
        [0.0, 1.3],
    ]
)
d_mirt = np.linspace(-0.8, 0.8, a_mirt.shape[0])
theta_mirt = rng.multivariate_normal([0.0, 0.0], [[1.0, 0.5], [0.5, 1.0]], size=1200)
p_mirt = 1.0 / (1.0 + np.exp(-(theta_mirt @ a_mirt.T + d_mirt)))
mirt_items = [f"m{j:02d}" for j in range(1, a_mirt.shape[0] + 1)]
mirt_df = pd.DataFrame((rng.random(p_mirt.shape) < p_mirt).astype(float), columns=mirt_items)

mirt_spec = Model.uniform(TwoPL(), items=mirt_items).with_factors(
    {"F1": mirt_items[:6], "F2": mirt_items[5:]}
)
res_mirt = fit(
    mirt_spec,
    mirt_df,
    method=BAEM(squarem=True),
    quadrature=Quadrature.equispaced(21, bounds=(-6, 6)),
)
print(res_mirt.latent[["mean_1", "mean_2", "var_1", "var_2", "cor_12", "cor_12_se"]].round(3))
print(res_mirt.items[["item", "a1", "a2", "d", "a1_se", "a2_se"]].round(3))
print(res_mirt.score(mirt_df.iloc[:3], method="EAP").round(3))  # theta_F1, theta_F2, se_F1, se_F2
```

- **Identification and sign orientation**: confirmatory models need zero (or fixed) loadings to
  prevent rotational indeterminacy (`IdentificationError` if all items load freely on every
  factor). Factor orientation is anchored to the positive direction by strictly positive starting
  slopes derived from factor-specific item–rest correlations.
- **Scoring**: `"EAP"`, `"MAP"` (with the estimated multivariate normal as the prior), `"ML"`
  and `"WLE"` return `theta_<factor>` and `se_<factor>` per declared factor; ML gives $\pm\infty$
  on a dimension whose estimate diverges, including, with 3PL / 4PL items, a pattern whose
  likelihood is higher on a guessing plateau towards the bound than at every finite maximum.
  `"PV"` returns `pv<m>_<factor>` columns.
- **Multiple groups**: combine `with_factors()` with `with_groups()` (in either order) and anchor
  items. Each group's `Normal` applies to every factor (`Normal.free()` frees all of that group's
  factor means and variances), and correlations follow `with_factors(correlated=...)` in every
  group. Each free focal mean / variance needs anchors on that factor (`IdentificationError`
  otherwise). `EmpiricalHistogram` is unidimensional only.

```python
mg_spec = (
    Model.uniform(TwoPL(), items=mirt_items)
    .with_factors({"F1": mirt_items[:6], "F2": mirt_items[5:]})
    .with_groups(ref=Normal.standard(), focal=Normal.free())
    .equal_across_groups(items=[mirt_items[0], mirt_items[1], mirt_items[7], mirt_items[8]])
)
mg_group = np.repeat(["ref", "focal"], len(mirt_df) // 2)
res_mg = fit(
    mg_spec,
    mirt_df,
    group=mg_group,
    method=BAEM(squarem=True),
    quadrature=Quadrature.equispaced(21, bounds=(-6, 6)),
)
print(res_mg.latent.round(3))  # focal mean_1, mean_2, var_1, var_2 and both groups' cor_12
```

### Information of multidimensional models

The information functions of section 5 also work for confirmatory, bifactor and two-tier models.
With several factors the information about $\boldsymbol\theta$ is a matrix,
$\mathbf I(\boldsymbol\theta)=\sum_j\sum_kP_{jk}\,\nabla\log P_{jk}\,\nabla\log P_{jk}^\top$, which
`information_matrix(res, theta)` returns as an array of shape `(T, D, D)` (one item's with
`item=`). `item_information` and `test_information` give the information in one direction
$\mathbf u$ of the latent space, $\mathbf u^\top\mathbf I(\boldsymbol\theta)\mathbf u$ (Reckase &
McKinley, 1991), so they need `direction=`, a vector with one entry per factor (it is scaled to
length 1). `theta` is a `(T, D)` array or a DataFrame with the factor names as columns, and the
results are indexed by the factor values. `expected_score` needs no direction.

```python
from flexpyirt import expected_score, information_matrix, item_information, test_information

grid = pd.DataFrame({"F1": [-1.0, 0.0, 1.0], "F2": [0.0, 0.0, 0.5]})
angle = np.radians(30.0)
direction = [np.cos(angle), np.sin(angle)]  # 30 degrees from F1 (mirt: degrees = c(30, 60))
print(item_information(res_mirt, grid, direction=direction).iloc[:, :3].round(3))
print(test_information(res_mirt, grid, direction=direction).round(3))  # information, se
print(information_matrix(res_mirt, grid)[0].round(3))  # 2 x 2 test information at (-1, 0)
print(expected_score(res_mirt, grid)["total"].round(2))
```

- mirt's `degrees=` (the angle to each axis) corresponds to `direction=np.cos(np.radians(degrees))`
  when the angles are consistent ($\sum_m\cos^2\alpha_m=1$); flexpyirt scales the direction to length
  1, mirt does not.
- `test_information`'s `se` is the standard error of the estimate of the combination
  $\mathbf u^\top\boldsymbol\theta$, $\sqrt{\mathbf u^\top\mathbf I^{-1}\mathbf u}$, which is at least
  $1/\sqrt{\mathbf u^\top\mathbf I\mathbf u}$ because the other directions are estimated too. It is
  infinite where the information matrix is singular. mirt's `plot(type = "SE")` draws
  $1/\sqrt{\mathbf u^\top\mathbf I\mathbf u}$ instead, `1 / np.sqrt` of the `information` column.
- In bifactor and two-tier models `theta` has a column for every factor, general and specific.
- Reliability and the summed-score functions are for unidimensional models only.

### Bifactor models

`.with_bifactor(specific={...}, general="general")` declares one general factor on which every item
loads and specific factors on which each item loads at most once (items listed under no specific
factor load on the general factor only; each specific factor needs at least two items). Item
parameters are `a1` (general), `a2`… (specific, in declared order) and `d`, matching the columns of
mirt's `bfactor()`. The factors are orthogonal standard normals.

Because each item depends only on the general factor and its own specific factor, the likelihood
is integrated by Gibbons and Hedeker's (1992) dimension reduction: one two-dimensional grid per
specific factor instead of a $(1+S)$-dimensional product grid, so any number of specific factors
stays cheap. One `Quadrature` gives the grid of every factor; the default is 31 points on
$[-6, 6]$ (mirt's `bfactor()` default). Validated against mirt's `bfactor()`
([Accuracy and validation](accuracy.md)).

```python
a_bif = np.zeros((9, 4))
a_bif[:, 0] = [1.4, 1.2, 1.5, 1.1, 1.3, 1.6, 1.0, 1.2, 1.4]  # general
a_bif[0:3, 1] = [0.9, 1.0, 0.8]  # specific s1
a_bif[3:6, 2] = [1.1, 0.7, 0.9]  # specific s2
a_bif[6:9, 3] = [0.8, 1.0, 0.9]  # specific s3
theta_bif = rng.standard_normal((1500, 4))
p_bif = 1.0 / (1.0 + np.exp(-(theta_bif @ a_bif.T + np.linspace(-1.0, 1.0, 9))))
bif_items = [f"b{j}" for j in range(1, 10)]
bif_df = pd.DataFrame((rng.random(p_bif.shape) < p_bif).astype(float), columns=bif_items)

bif_spec = Model.uniform(TwoPL(), items=bif_items).with_bifactor(
    specific={"s1": bif_items[0:3], "s2": bif_items[3:6], "s3": bif_items[6:9]},
    general="G",
)
res_bif = fit(
    bif_spec,
    bif_df,
    method=BAEM(squarem=True),
    quadrature=Quadrature.equispaced(21, bounds=(-6, 6)),  # 21^2 nodes per specific factor
)
print(res_bif.items[["item", "a1", "a2", "a3", "a4", "d", "a1_se"]].round(3))
print(res_bif.score(bif_df.iloc[:3]).round(3))  # theta_G, theta_s1, ..., se_G, se_s1, ...
```

- **Supported**: every item model with free slopes (2PL, 3PL, 4PL, GRM, GPCM, nominal), Oakes and
  Hessian SEs, `"EAP"` scoring (columns per factor), local dependence, equality constraints,
  priors, and JSON.
- **Not yet supported** (`SpecificationError`): multiple groups, Rasch / PCM items (their factor
  variances would have to be free), free latent means or variances, MAP / ML / WLE / PV scoring,
  item fit, and $M_2$.

### Two-tier models

`.with_two_tier(primary={...}, specific={...}, correlated=True)` generalizes the bifactor model
(Cai, 2010): one or two **primary** factors, which may correlate with each other, plus specific
factors that are orthogonal to everything. Every item loads on at least one primary factor
(cross-loadings among primary factors are allowed) and on at most one specific factor. Item
parameters are `a1`… (primary, in declared order), then the specific slopes, and `d`, matching the
columns of mirt's `bfactor(data, model, model2 = ...)`. With `correlated=True` the correlation of
two primary factors (`cor_12`) is estimated; `correlated=False` fixes it at 0.

The likelihood is integrated over the product grid of the primary factors and one more dimension
per specific factor, so a model with two primary factors needs one three-dimensional grid per
specific factor, however many specific factors there are. The default is 15 points per dimension
on $[-6, 6]$ for two primary factors (31 for one), as in mirt. The results are validated against
mirt's `bfactor()`.

```python
a_tt = np.zeros((10, 4))
a_tt[0:5, 0] = [1.4, 1.2, 1.5, 1.1, 1.3]  # primary math
a_tt[5:10, 1] = [1.6, 1.0, 1.2, 1.4, 1.3]  # primary reading
a_tt[0:3, 2] = [0.9, 1.0, 0.8]  # specific t1 (a testlet within math)
a_tt[5:8, 3] = [1.1, 0.7, 0.9]  # specific t2 (a testlet within reading)
cov_tt = np.eye(4)
cov_tt[0, 1] = cov_tt[1, 0] = 0.5
theta_tt = rng.multivariate_normal(np.zeros(4), cov_tt, size=1500)
p_tt = 1.0 / (1.0 + np.exp(-(theta_tt @ a_tt.T + np.linspace(-1.0, 1.0, 10))))
tt_items = [f"t{j}" for j in range(1, 11)]
tt_df = pd.DataFrame((rng.random(p_tt.shape) < p_tt).astype(float), columns=tt_items)

tt_spec = Model.uniform(TwoPL(), items=tt_items).with_two_tier(
    primary={"math": tt_items[0:5], "reading": tt_items[5:10]},
    specific={"t1": tt_items[0:3], "t2": tt_items[5:8]},
)
res_tt = fit(
    tt_spec,
    tt_df,
    method=BAEM(squarem=True),
    quadrature=Quadrature.equispaced(11, bounds=(-6, 6)),  # 11^3 nodes per specific factor
)
print(res_tt.items[["item", "a1", "a2", "a3", "a4", "d"]].round(3))
print(res_tt.latent[["cor_12", "cor_12_se"]].round(3))  # correlation of math and reading
print(res_tt.score(tt_df.iloc[:3]).round(3))  # theta_math, theta_reading, theta_t1, ...
```

The same features are supported, and the same ones are not, as for bifactor models; a model with
three or more primary factors raises `SpecificationError`.

### Projective IRT

A bifactor model describes the items with two slopes, but a test is usually scored on the general
factor alone. Projective IRT (Ip, 2010) integrates the specific factors out of every item's
response function and approximates the result by a unidimensional item of the same family. The
projected parameters stay on the general factor's metric and absorb the local dependence within
the testlets, so the unidimensional model scores the general factor without the bifactor model:
for short forms, item banks, linking or adaptive testing. `project(result, data)` returns that
model as an ordinary unidimensional `FitResult`.

```python
from flexpyirt import project

proj = project(res_bif, bif_df)  # MML-PIRT, onto the general factor G
print(proj.items[["item", "a", "d", "a_se", "d_se"]].round(3))
print(proj.score(bif_df.iloc[:3]).round(3))  # theta of the general factor alone

proj_lka = project(res_bif, bif_df, method="logistic_kernel")  # Ip (2010)
print(proj_lka.items[["item", "a", "d"]].round(3))
```

- `method="MML"` (default; Chalmers, Falk & Reise, 2026) sums the bifactor model's expected
  counts over the specific factors and fits each item to the resulting table on the general
  factor's grid, once. `se="oakes"` (default) matches mirt's
  `pirt()`; `"complete"` treats the table as known and `"hessian"` uses the projected model's
  observed information.
- `method="logistic_kernel"` (Ip, 2010) and `"normal_ogive"` (Stucky, Thissen & Edelen, 2013) are
  closed forms: the slope and the intercepts are multiplied by
  $(1+c^2v)^{-1/2}$, with $v$ the variance of the specific part of the item given the general
  factor, and the standard errors come from the delta method on the bifactor model's covariance.
  The three methods give nearly the same values; the closed forms are slightly biased upward in
  large samples (Chalmers et al., 2026).
- `factor=` chooses another factor: a primary factor of a two-tier model or any factor of a
  confirmatory model (`with_factors()`). Its mean must be 0 and its variance 1.
- Item models. Every method takes 2PL, GRM, 3PL and 4PL items. For a 3PL / 4PL item, only the
  logistic part is projected: the lower and upper asymptotes of the marginal curve are exactly
  the bifactor model's `g` and `u`, so they are kept at those values (also by `"MML"`, which then
  estimates the slope and intercept only; mirt's `pirt()` re-estimates `g` unless it is fixed
  through `pars=`). GPCM, nominal and user-defined items are projected by `"MML"` only, because
  the closed forms hold only for logistic curves of the kind above. Items with a fixed slope
  (Rasch, PCM) raise `SpecificationError`: the projected slope is smaller than the bifactor
  one, so fit them as 2PL or GPCM items to project them.
- The projected model's `loglik` is not maximized, so do not compare it with the bifactor model in
  a likelihood-ratio test. Not supported: multiple groups and non-`Normal` latent distributions.
- A model fitted with `weights=` is projected with the same weights, `project(result, data,
  weights=w)` (the projection checks that they sum to the same total). The projection is then
  weighted like the fit, and, as for `fit(..., weights=)`, the `"MML"` standard errors treat the
  weights as frequencies and come with a warning.

## 15. Scale linking

When two forms are calibrated separately on different samples and share common items,
`flexpyirt.link(source, target)` estimates the linear transformation $\theta^* = A\theta + B$
($A > 0$; for multidimensional models see [below](#multidimensional-models)) that places the `source` (new) scale onto the `target` (base) scale using
characteristic-curve methods (Stocking & Lord, 1983, default; or Haebara, 1980, via
`method="haebara"`, plus symmetric versions via `symmetric=True`, Kim & Lee, 2006). Derivatives
for Newton optimization and Ogasawara (2001) delta-method standard errors come from JAX automatic
differentiation. `method="precision_weighted"` (van der Linden & Barrett, 2016; Barrett & van
der Linden, 2019) estimates $(A, B)$ without comparing curves: see the bullet below.

```python
from flexpyirt import link

new_items = [*items[:6], "n01", "n02", "n03", "n04"]
a_new = np.concatenate([a_true[:6], rng.lognormal(0.0, 0.3, 4)])
d_new = np.concatenate([d_true[:6], rng.normal(0.0, 1.0, 4)])
src_df = pd.DataFrame(simulate_2pl(a_new, d_new, rng.normal(0.5, 1.2, 800), rng), columns=new_items)
src_res = fit(Model.uniform(TwoPL(), items=new_items), src_df, method=BAEM(squarem=True))

linked_sl = link(src_res, res, method="stocking_lord")
linked_hb = link(src_res, res, method="haebara", symmetric=True)
print(linked_sl)
print(
    f"SL: A={linked_sl.A:.3f} (SE={linked_sl.A_se:.3f}), B={linked_sl.B:.3f} (SE={linked_sl.B_se:.3f})"
)
print(f"HB sym: A={linked_hb.A:.3f}, B={linked_hb.B:.3f}")
linked_pw = link(src_res, res, method="precision_weighted")
print(
    f"PW: A={linked_pw.A:.3f} (SE={linked_pw.A_se:.3f}), B={linked_pw.B:.3f} (SE={linked_pw.B_se:.3f})"
)
print(linked_pw.item_constants.round(3))
print(linked_sl.items.head(4))
print(linked_sl.transform_theta(src_res.score(src_df.iloc[:3])).round(3))
```

- Common items must share the same kernel and category count on both sides. Linking is validated
  against independent R implementations for 2PL, 3PL, 4PL, GRM, GPCM, nominal, mixed 2PL + GPCM
  and mixed 2PL + nominal common items; Rasch and PCM items use the same kernels and are covered
  by unit tests only. Haebara sums over all categories (Kim & Lee, 2006), so a dichotomous item
  counts twice Haebara's original term.
- Under the transformation a 4PL item keeps both asymptotes and a nominal item keeps its scoring
  coefficients `ak`; only slopes and intercepts change. Stocking–Lord scores a nominal item by
  its category index (0, 1, ...), so the result depends on how unordered categories are coded;
  Haebara does not use scores and is the natural choice for nominal items.
- Standard errors assume independent calibrations. Passing the same multiple-group fit as
  `source` and `target` (with `source_group=` / `target_group=`) uses its joint covariance; no SEs
  are reported when the optimizer did not converge.
- `method="precision_weighted"` gets constants from each common item on its own:
  $u_j=a_j^{\text{src}}/a_j^{\text{tgt}}$ and $v_j=b_j^{\text{tgt}}-u_jb_j^{\text{src}}$. It
  averages them with weights equal to their precisions $1/\mathrm{SE}^2$, taken from the fits'
  covariance matrices.
  - Precise items count more, and an imprecise item cannot pull the constants far.
  - The items' precisions add up, so adding a common item never makes the standard errors larger.
  - Graded (GRM) and generalized partial credit (GPCM, PCM) items give one $u_j$ from the slope
    and one $v_{jk}$ per category boundary (GRM) or step (GPCM). Within an item the $v_{jk}$ are
    correlated, so they are combined by generalized least squares: the item counts with the
    precision of its own best estimate of $B$, however many categories it has. Weights within an
    item can therefore be negative, although the item's total weight is positive.
  - `linked.item_constants` lists each item's $u_j$ and $v_{jk}$ (one row per boundary or step,
    `location` $k$) with their standard errors and shares of the weights, which shows what each
    anchor contributes. The `u` columns repeat on the rows of one item.
  - It needs dichotomous (2PL, 3PL, 4PL, Rasch), graded or generalized partial credit common
    items in a unidimensional model, and fits with standard errors. Nominal items are not
    supported.
  - `symmetric=`, `nodes=` and `weights=` do not apply.
  - The reported standard errors use the full covariance of the common-item estimates. They can be
    larger than the paper's formula $(\sum_j 1/\mathrm{SE}(u_j)^2)^{-1/2}$, which treats the items
    as independent.
- Pass `items={source_name: target_name}` if common items have different names in the two forms,
  `nodes=` / `weights=` to override the default quadrature grid (the fitted latent distribution),
  and `source_group=` / `target_group=` when linking a group from a multiple-group fit.
- `linked.items` transforms every source item onto the target scale (and works directly with
  `Model.fix_from()`; Rasch/PCM items get slope $1/A$); `linked.transform_theta()` transforms
  scalars, arrays, Series, or scoring DataFrames (`theta`, `se`, and plausible values `pv1..`),
  treating $(A, B)$ as known (the transformed `se` excludes linking error).

### Diverged common items

When the calibration of a common item has diverged (`fit()` gave a `HeywoodWarning`, for example for a
slope of 170), its covariance matrix is practically without bound. The linking constants can still look
normal, but their standard errors run into the hundreds or become NaN. `link()` and `link_multiple()`
then give a `FlexpyirtWarning` that names the items. Leave them out with `items=`, or calibrate them
again with a [prior](#11-priors-and-map-estimation) or fixed parameters. If the warning says that the whole
covariance matrix of a fit is not finite, only calibrating again helps. A robust loss does not help:
it limits the influence of a curve that differs, not of a covariance matrix that is too large.

`"mean_mean"` and `"mean_geometric_mean"` of `link_multiple()` average the slopes themselves, so a diverged
slope makes $A$ wrong, sometimes with a small standard error. The warning then says that the constants are
unusable. `"haebara"` and `"stocking_lord"` compare curves and are less affected, but a diverged item can
keep them from converging; a warning then names it.

### Robust Haebara linking

A few common items whose parameters drifted pull a squared criterion towards them. With
`method="haebara"`, `loss=` replaces each squared category-curve difference $d^2$ by a loss that
grows more slowly for large differences, so that those items move the link less:

- `loss="power"`: $(d^2+\varepsilon)^{p/2}$ with `power=` $p\in(0,2]$ (default 1) and
  `smoothing=` $\varepsilon$ (default $10^{-3}$), a smooth form of $\lvert d\rvert^p$ (He, Cui &
  Osterlind, 2015; Robitzsch, 2020; sirt's `linking.haebara(dist="Lp")`).
- `loss="pseudo_huber"`: $2\delta^2(\sqrt{1+(d/\delta)^2}-1)$ with `huber_scale=` $\delta$
  (default 0.03), quadratic for differences well below $\delta$ and linear above it (the loss of
  Jewsbury et al., 2026). It gives the same link as `loss="power"` with $p=1$ and
  $\varepsilon=\delta^2$.

```python
robust = link(src_res, res, method="haebara", loss="power")
print(robust)
print(f"A={robust.A:.3f} (SE={robust.A_se:.3f}), B={robust.B:.3f} (SE={robust.B_se:.3f})")
```

- The robust criterion is minimized from the squared solution, with the smoothing relaxed and
  then tightened in stages. For $p<1$ it is not convex, and the result is the minimum reached in
  this way.
- Standard errors, `inverse()`, `link_chain()` and the standard errors of `irt_equate()` work as
  for the squared criterion; they are those of the smoothed estimator. With very small smoothing
  the estimator is close to one that is not differentiable and the delta method overstates the spread
  of the constants. How small is too small depends on the number of persons
  ([below](#choosing-huber_scale)); a bootstrap of both calibrations is then safer.
- Stocking–Lord sums the items into one curve before the loss, so a robust loss would not
  downweight items; `loss=` needs `method="haebara"`. It also works with several factors
  (`transformation=`); there the standard errors have not been checked by simulation.
- A robust loss and screening the common items (below) answer the same problem in two ways:
  screening removes items by a threshold, a robust loss downweights them continuously. In a
  simulation with 20 common 2PL items, 0–40% of them drifting, neither was always better:
  - with large drift (0.5–1 logit) and well-estimated items, screening with
    `statistic="displacement"` recovered the constants best;
  - with noisy item estimates and small or two-directional drift, the robust loss was as good or
    better, and without drift it lost no more than 2% of precision, while the default robust z
    removed about a quarter of the sound items;
  - when 30% or more of the items moved in the same direction, robust z missed at least half of
    them; use `"displacement"`, `"rmsd"` or a robust loss if that can happen;
  - under drift with well-estimated items, a `huber_scale` below the default recovered the constants
    better; with noisy ones it gained nothing and made the standard errors worse (see
    [below](#choosing-huber_scale)).

#### Choosing `huber_scale`

Which `huber_scale` works best depends on how precisely the items are estimated, so mostly on the
number of persons. The default is 0.03 whatever the number; it suits about 1,000 persons per form. The
table is a rough guide from a simulation with one factor, forms of equal size and 20% of the 10–40
common items drifting (2PL, 3PL and graded items):

| Persons per form | `huber_scale` | Error of the constants above the best scale tried | Standard errors too large by |
|---|---|---|---|
| 300 | 0.05 | up to 5% | up to 15% (3PL), 8% (2PL), 1% (graded) |
| 1,000 | 0.03 (default) | up to 10% | up to 9% |
| 5,000 | 0.015 | up to 7% | up to 8% |

(Replications in which an item's calibration had diverged are left out of the standard errors.)

- At 300 persons the standard errors tend to be too large even with 0.05, most for 3PL items: treat
  them as cautious.
- With few persons a small scale gains nothing and makes the standard errors too large (by up to
  22% for 0.03 and 42% for 0.01 at 300 persons). With many persons a large scale lets drifting
  items through: at 5,000 persons the error with 0.03 was up to 35% above that with 0.01.
- The table does not carry over as it is to graded items or to forms of different size. Graded items
  are estimated more precisely, so a somewhat smaller scale suits them (at 300 persons, 0.03 recovered
  the constants at least as well as 0.05). Forms of different size were not simulated.
- Choose the scale from the number of persons, before looking at the links; the standard errors
  do not know of a choice made afterwards. `loss="power"` with $p=1$ takes the square of the
  scale as `smoothing=`.

#### Weights for the common items

`item_weights=` gives the common items weights of your own in the Haebara criterion, with the
squared or a robust loss: for example a smaller weight for items answered by few examinees or
suspected in advance. Items that are not named have weight 1, and only the ratios of the weights
matter for the link:

```text
link(src_res, res, method="haebara", item_weights={"item03": 0.5, "item07": 0.2})
```

### Screening the common items

Before a linking is trusted, the common items are checked for item parameter drift: an item whose
parameters moved between the two calibrations (exposure, a changed context) is removed from the
anchor set and the linking is repeated. `screen_common_items(source, target)` links with `link()`,
transforms the source items and computes for every common item

| `statistic` | Per item | Default `threshold` |
|---|---|---|
| `"robust_z"` (default) | $\max(\lvert z_a\rvert, \lvert z_b\rvert)$: robust z of the log slope ratios and of the location differences, $(x - \mathrm{median}) / (0.74\,\mathrm{IQR})$ over the common items (Huynh & Meyer, 2010) | 1.645 |
| `"displacement"` | $\lvert b^* - b^{\mathrm{tgt}}\rvert$, the location difference after the transformation (logits) | 0.3 |
| `"rmsd"` | root mean squared difference of the two expected item score curves, weighted by the target's latent distribution | 0.1 |

The location $b$ is the difficulty of a dichotomous item and the mean of the thresholds of a GRM
or GPCM item. With `purify=True` (default) the flagged item with the largest statistic is removed
and the linking repeated until no kept item is flagged (`removal="all"` removes every flagged item
per step; `min_items` and `max_iter` bound the loop and a `ScreeningWarning` says when they stop
it):

```python
from flexpyirt import screen_common_items

# A later administration in which the first common item became one logit harder.
d_drift = d_new.copy()
d_drift[0] -= a_new[0]
drift_df = pd.DataFrame(
    simulate_2pl(a_new, d_drift, rng.normal(0.5, 1.2, 800), rng), columns=new_items
)
drift_res = fit(Model.uniform(TwoPL(), items=new_items), drift_df, method=BAEM(squarem=True))

screened = screen_common_items(drift_res, res, statistic="displacement")
print(screened.removed_items)
print(screened.history[["iteration", "n_items", "A", "B", "removed"]].round(3))
print(screened.table[["item", "difference_b", "rmsd", "flagged", "kept"]].round(3))
linked_screened = screened.link  # the LinkResult on the kept items
```

`plot_common_items()` draws this table: the transformed source estimates against the target
estimates, one panel for the locations and one for the slopes. Items without drift lie on the
diagonal up to sampling error; removed items, and items flagged but kept, have their own marks and
are named:

```python
from flexpyirt.plotting import plot_common_items

fig_common = plot_common_items(screened)
```

![Common items of a screened linking, target against source](images/plots/common_items.png)

- `screened.table` has one row per common item under the final linking: transformed source and
  target slopes and locations, `log_ratio_a`, `difference_b`, `displacement`, `robust_z_a`,
  `robust_z_b`, `rmsd`, `flagged`, `kept` and `iteration_removed`. `history` gives $(A, B)$ and the
  removed items at every step, and `initial_link` the linking on all common items.
- `screen_common_items(..., method="haebara", loss="pseudo_huber")` links with a
  [robust loss](#robust-haebara-linking) at every step, so the drift of an item is measured from
  constants which the drifting items moved less. In the simulation above this made little
  difference to `"displacement"` screening when up to 30% of the items had moved, but with 40%
  moving in the same direction the error of $B$ was 35–80% smaller for well-estimated items.
- The thresholds are conventions, not derived values; set them for your programme. Robust z with
  few common items (fewer than about 8) has an unstable IQR.
- For drift across several administrations, screen each against the base form and stack the
  tables: `stack_screening_tables({"2025": screened_2025, "2026": screened_2026})`.
- Unidimensional fits only. DIF tests inside one multiple-group fit are `FitResult.dif()`.
  Validated against a base-R recomputation of the same rules on mirt calibrations (2PL and mixed
  2PL + GRM + GPCM).

### Equating and raw-to-scale tables

Once two forms are on one scale (here with `linked_sl`; FIPC or a concurrent calibration need no
link), `irt_equate(new, old)` converts every summed score of the new form to the summed-score
scale of the old form (Kolen & Brennan, 2014, §6.5–6.6):

- `method="true_score"` (default): solve $\tau_X(\theta)=x$ on the new form's test characteristic
  curve and report $\tau_Y(\theta)$. Scores at or below the sum of the lower asymptotes (3PL /
  4PL guessing) and at or above the sum of the upper asymptotes are equated by the linear
  interpolation of Kolen & Brennan; their `theta` is $-\infty$ / $+\infty$.
- `method="observed_score"`: the model-implied summed-score distributions of both forms
  (Lord–Wingersky recursion over the fitted latent distribution) in the population `"new"`,
  `"old"` or `"synthetic"` (with `synthetic_weight=` for the new form's population), equated
  by the equipercentile method.

`score_distribution()` returns the model-implied distribution of a form, and `scale_table()`
maps each summed score to a reporting scale $\text{slope}\cdot\theta+\text{intercept}$, clipped
to `[lowest, highest]` and rounded, with $\theta$ from the test characteristic curve
(`"true_score"`) or the summed-score EAP (`"EAPsum"`).

```python
from flexpyirt import irt_equate, scale_table, score_distribution

true_eq = irt_equate(src_res, res, link=linked_sl)
print(true_eq.table.head().round(3))  # score, theta (base scale), equated
observed_eq = irt_equate(
    src_res,
    res,
    method="observed_score",
    link=linked_sl,
    population="synthetic",
    synthetic_weight=0.5,
)
print(observed_eq.table.head().round(3))
print(score_distribution(res).head().round(4))

raw_to_scale = scale_table(res, slope=10.0, intercept=50.0, lowest=20.0, highest=80.0)
print(raw_to_scale.round(2).head())
```

- With one fit holding both forms, pass it twice with `new_items=` / `old_items=` (and
  `new_group=` / `old_group=` for a multiple-group fit).
- True-score methods need test characteristic curves that do not decrease (no negative slopes,
  no nominal items whose expected score falls); observed-score equating has no such condition.
- Validated against equateIRT and SNSequate (dichotomous items) and against references built
  from mirt and the equate package (polytomous and mixed formats).

**Standard errors and chains of links.** `se=True` adds the delta-method standard error of every
equated score (Ogasawara, 2001, 2003). It accounts for the item parameters of both forms and, with
a link, for the linking constants, which depend on the common items of the two fits. The fits
need standard errors (`se="oakes"` or another method, not `None`). Fits are treated as
independent calibrations unless they are the same `FitResult` (a concurrent calibration), whose
covariance matrix then carries the correlations. When forms are linked through intermediate forms,
`link_chain()` composes the links $\theta_{k+1}=A_k\theta_k+B_k$ into one, with standard errors
that count the shared middle forms once. `LinkResult.inverse()` returns the exact inverse of a link
(to equate in the other direction without relinking).

```python
true_eq_se = irt_equate(src_res, res, link=linked_sl, se=True)
print(true_eq_se.table.head().round(3))  # score, theta, equated, equated_se
back = irt_equate(res, src_res, link=linked_sl.inverse(), se=True)
```

```text
chain = link_chain([link(form1, form2), link(form2, form3)])  # form1 -> form3
irt_equate(form1, form3, link=chain, se=True)
```

The populations' quadrature weights are held fixed in the standard errors, as in equateIRT and in
the standard errors of `link()`. Validated against equateIRT (`direc()`, `chainec()`,
`score(se = TRUE)`).

**Several forms at once.** `link_multiple()` links every form onto a base form's scale in one
estimation from all common items (multiple equating coefficients; Haberman, 2009; Battauz, 2017),
instead of one pair at a time. Any connected plan of common items works, including a cycle in which
the last form shares items with the first. The methods are `"haebara"` (default),
`"stocking_lord"`, `"mean_mean"` and `"mean_geometric_mean"`; common items must be dichotomous.
These four give every common item the same weight. `"likelihood"` and `"independent_likelihood"`
(Battauz, 2017) weight each item's estimates by their precision instead, using the covariance
matrices of the fits (`"likelihood"` the whole matrix of each form, `"independent_likelihood"` the
variances only), so that poorly estimated items move the constants less; they need standard
errors in every fit and common items with a free slope and intercept.
`"joint_haebara"` (Robitzsch, 2020) estimates the common items' parameters on the base scale together
with the constants and accepts the robust losses of `link()`: use it with `loss="pseudo_huber"` or
`"power"` when some items may have drifted in some forms. It also takes `item_weights=`, one weight
per item or per form and item.
Each form's link onto the base is a `LinkResult` with standard errors over every form's
parameters, and `between()` links any two forms keeping the correlation between their links.
`scale_table(..., link=, se=True)` reports a form's scores on the base scale with the standard
errors of the conversion itself (`theta_conversion_se`, `scale_score_conversion_se`), separate from
the measurement errors `theta_se` / `scale_score_se`.

```text
multi = link_multiple({"y2024": f24, "y2025": f25, "y2026": f26}, base="y2024")
print(multi.constants)                       # form, A, A_se, B, B_se
irt_equate(f26, f24, link=multi.links["y2026"], se=True)
lk = multi.between("y2025", "y2026")         # y2025 -> y2026
robust = link_multiple([f24, f25, f26], method="joint_haebara", loss="pseudo_huber")
scale_table(f26, slope=10.0, intercept=50.0, link=multi.links["y2026"], se=True)
```

Validated against equateMultiple (`multiec()`, `score(se = TRUE)`) and, for `"joint_haebara"`, sirt
(`linking.haebara()`).

### Multidimensional models

Two fits of confirmatory models with the same number of factors are linked by
$\boldsymbol\theta^* = \mathbf A\boldsymbol\theta + \boldsymbol\beta$ (Oshima, Davey & Lee, 2000):
slopes become $\mathbf a^* = \mathbf A^{-\top}\mathbf a$ and intercepts
$d^* = d - \mathbf a^{*\top}\boldsymbol\beta$. The same criteria are summed over the product
quadrature grid. Factors are matched by position, and `transformation=` chooses the family of
$\mathbf A$:

| `transformation` | $\mathbf A$ | Use |
|---|---|---|
| `"diagonal"` (default) | $\operatorname{diag}(A_1, \dots, A_D)$, $A_m > 0$ | Two calibrations of the same confirmatory structure: each factor has its own unit and origin. Zero slopes stay zero |
| `"orthogonal"` | $k\,\mathbf R$: one dilation $k > 0$ and a rotation $\mathbf R$ (Li & Lissitz, 2000) | Forms whose factor axes differ by a rotation |
| `"oblique"` | any matrix with $\det\mathbf A > 0$ (Oshima, Davey & Lee, 2000) | The general linear transformation |

Here the new sample comes from a population with factor means $(0.4, -0.3)$ and standard
deviations $(1.2, 0.8)$, and both forms are calibrated with means 0 and variances 1:

```python
theta_new = rng.multivariate_normal([0.4, -0.3], [[1.44, 0.48], [0.48, 0.64]], size=1200)
p_new = 1.0 / (1.0 + np.exp(-(theta_new @ a_mirt.T + d_mirt)))
new_mirt_df = pd.DataFrame((rng.random(p_new.shape) < p_new).astype(float), columns=mirt_items)
res_mirt_new = fit(
    mirt_spec,
    new_mirt_df,
    method=BAEM(squarem=True),
    quadrature=Quadrature.equispaced(21, bounds=(-6, 6)),
)

linked_md = link(res_mirt_new, res_mirt, method="haebara")  # transformation="diagonal"
print(linked_md.A.round(3))  # about diag(1.2, 0.8)
print(linked_md.B.round(3), linked_md.B_se.round(3))  # about (0.4, -0.3)
print(linked_md.items[["item", "a1", "a2", "d"]].head(3).round(3))
print(linked_md.transform_theta(res_mirt_new.score(new_mirt_df.iloc[:3])).round(3))
```

- `linked.A` is a $D \times D$ array and `linked.B` a length-$D$ array; `A_se` and `B_se` have the
  same shapes, and `vcov` is the covariance of `(A.ravel(), B)`. Entries of a diagonal
  $\mathbf A$ that are zero by construction have standard error 0.
- A rotation or an oblique transformation turns the zero slopes of the source items into non-zero
  slopes, so `linked.items` no longer has the source model's structure; under `"diagonal"` it does.
- `transform_theta()` maps the `theta_<factor>` columns (and plausible values `pv<m>_<factor>`)
  or an array whose last axis has length $D$. `se_<factor>` columns are rescaled under a diagonal
  $\mathbf A$ and set to NaN otherwise, because the standard error of a rotated score needs the
  posterior covariance.
- For a rotated exploratory fit (`res.rotate()`) the constants are estimated as usual, but `A_se`
  and `B_se` are NaN and a warning says so: its `vcov` leaves out the slopes.
- Reflections are not searched: `"orthogonal"` and `"oblique"` keep $\det\mathbf A > 0$. Bifactor
  and two-tier fits are not supported. Validated against an independent R implementation for
  two- and three-factor 2PL and two-factor GRM models.

The link can be passed to `irt_equate()` to equate the summed scores of two multidimensional forms.
Only observed-score equating is available: with several factors, many different
$\boldsymbol\theta$ have the same true score on the new form and different ones on the old form, so
there is no single true-score equivalent.

```python
observed_md = irt_equate(res_mirt_new, res_mirt, method="observed_score", link=linked_md, se=True)
print(observed_md.table.round(3))  # score, equated, equated_se
```

`score_distribution()` also accepts multidimensional fits; `scale_table()` does not, because a
summed score has no single $\theta$ to report.

## 16. Polychoric correlations

Sections 16, 17, 19 and 21 use **flexpyctt**, the companion package for analyses that need no fitted
model. It is installed together with flexpyirt, and can be installed on its own
(`pip install flexpyctt`) where JAX is not wanted: it depends on NumPy, SciPy and pandas only and
needs no 64-bit setting. Its functions take `rng` (an integer seed or a
`numpy.random.Generator`) where they draw random numbers.

`flexpyctt.polychoric(data)` estimates the polychoric correlation matrix of ordinal responses
(tetrachoric for binary items), the usual input to eigenvalue-based checks of dimensionality. It
uses two-step maximum likelihood (Olsson, 1979): thresholds from each item's marginal proportions,
then one correlation per pair of items.

```python
from flexpyctt import polychoric

pc = polychoric(df)
print(pc.correlation.iloc[:4, :4].round(3))
print(pc.thresholds[items[0]].round(3))
print(pc.n_obs.iloc[:2, :2])
```

- Responses are ordered codes in any numbering (`1..5`, `0, 10, 20`, ...); only their order
  matters. Missing responses (NaN) use available cases: thresholds from every response to the
  item, each pair from respondents who answered both.
- A 2 x 2 table with exactly one empty cell has its maximum at $|\rho| = 1$. By default 0.5 is
  moved into the empty cell's diagonal, keeping the margins, as lavaan does
  (`zero_cell_correction=0` turns it off). Remaining maxima at $\lvert\rho\rvert \to 1$ give a
  `HeywoodWarning` and are listed in `pc.at_boundary`.
- A matrix assembled from pairwise estimates need not be positive definite. It is then smoothed
  (psych's `cor.smooth` rule) with a `NotPositiveDefiniteWarning`; `pc.unsmoothed_correlation`
  keeps the pairwise estimates.
- `flexpyirt.polychoric()` is a JAX implementation of the same estimator with the same
  arguments and result; the two agree to about $10^{-9}$.

## 17. Number of dimensions

Before fitting a unidimensional model it is worth asking how many dimensions the responses
support. Each method below is a diagnostic with known biases, so look at several of them together.

```python
from flexpyctt import efa, empirical_kaiser, hull, parallel_analysis, velicer_map

pa = parallel_analysis(df, rng=0, n_replications=20)
print(pa.n_factors, pa.observed[:3].round(3), pa.reference[:3].round(3))
print(velicer_map(pc).n_factors, empirical_kaiser(pc).n_factors)
print(hull(pc, rng=4).n_factors)
print(efa(pc, n_factors=1).loadings.head(3).round(3))
```

- `parallel_analysis()` (Horn, 1965) counts the leading eigenvalues of the polychoric matrix
  above the 95th percentile of eigenvalues from reference data without common factors. By
  default the reference permutes each item's responses independently, which keeps the item
  marginals; `reference="normal"` uses normal data instead, and `eigen_type="smc"` uses the
  reduced matrix. Results depend on `rng`; use more replications (the default is 100) for a
  final analysis.
- `velicer_map()` minimizes the average partial correlation after removing $m$ principal
  components; the revised fourth-power version is the default (`power=2` for the original).
- `hull()` fits factor models with $0, 1, \dots, J$ factors (`efa()`, ULS or ML) and picks the
  number after which more factors add little fit relative to the degrees of freedom they use
  (Lorenzo-Seva, Timmerman & Kiers, 2011); it needs at least 6 items.
- `comparison_data()` (Ruscio & Roche, 2012) generates populations with $1, 2, \dots$ factors that
  reproduce the observed correlations and item distributions, and adds a factor while it makes
  the eigenvalues of samples from that population closer to the observed ones.
- `empirical_kaiser()` compares each eigenvalue with a sample-size-dependent reference
  (Braeken & van Assen, 2017).
- These count dimensions; they do not test whether a unidimensional IRT model fits. For that,
  see section 18, `FitResult.m2()` and `FitResult.item_fit()`.

## 18. Local dependence and the dimensionality report

The counts of section 17 use the data only. With a fitted unidimensional model you can also ask
whether the model leaves dependence between items unexplained. These tools are part of flexpyirt
and take a JAX PRNG `key`.

```python
import jax

from flexpyirt import dimensionality, model_parallel_analysis

ld = res.local_dependence(df)
cols = ["item_i", "item_j", "q3_star", "x2", "p_x2"]
print(ld.pairs.sort_values("q3_star", ascending=False)[cols].head(3).round(3))
jsi = res.jsi(df)
print(jsi.pairs.sort_values("folded", ascending=False).head(3).round(2))
mpa = model_parallel_analysis(res, df, key=jax.random.key(1), n_replications=20)
print(round(mpa.statistic, 3), round(mpa.p_value, 3))
report = dimensionality(df, key=jax.random.key(2), fit=res, n_replications=20)
print(report)
```

`plot_local_dependence()` draws a statistic of every pair as a heat map: Q3\* by default, or
`statistic="q3"` / `"cramer_v"`, and the index of a `jsi()` result. A block of dark red cells is a
group of items that share something beyond $\theta$; here the model holds and there is none. The
colours are scaled to the largest absolute value, so read the colour bar before the pattern:

```python
from flexpyirt.plotting import plot_local_dependence

fig_dependence = plot_local_dependence(ld)
```

![Heat map of Q3* over the item pairs](images/plots/local_dependence.png)

- `FitResult.local_dependence()` gives, for every pair, Yen's Q3 (the correlation of residuals
  from EAP scores), Q3\* (Q3 minus its mean over pairs) and Chen & Thissen's LD $X^2$ / $G^2$,
  as mirt's `residuals()`. Large Q3\* or $X^2$ point to pairs that share something beyond
  $\theta$ (a common stem, a testlet, a second dimension). It also works for multiple-group
  models (pass `group=`; the statistics are computed within each group and `pairs` gets a
  `group` column), for `EmpiricalHistogram`, `DavidianCurve` and `NormalMixture` latent
  distributions (the fitted distribution is used) and for models with 2 or 3 factors (pairs
  that still depend on each other given all the factors). For bifactor and two-tier models
  (section 14) a pair inside a specific factor is tested for dependence beyond that factor, so
  a testlet you did not declare shows up as large positive values among its items; the
  expected tables are summed on the reduced grids, so the cost does not grow with the number of
  specific factors. `jsi()`, `model_parallel_analysis()`
  and `dimensionality(fit=...)` need a single-group unidimensional model with a `Normal`
  latent distribution.
- `FitResult.jsi()` is Edwards, Houts & Cai's (2018) jackknife slope index: each item is removed
  in turn, the model is re-estimated, and every other item's slope change is divided by its
  standard error. If two items depend on each other, removing one lowers the other's slope, so
  the pair has large values in both directions (`folded` adds them). There is no fixed cutoff;
  look for pairs that stand out. The default re-estimates the model for every item, as mirt's
  `residuals(type = "JSI")`. `method="one_step"` skips the re-estimation (one Taylor step from
  the full model) and is far faster on long tests; it agrees closely with the default from about
  15 items on, but not on short tests, where it warns. JSI is defined only for single-group
  unidimensional models: its multidimensional / multiple-group extension has not been studied and
  there is no reference implementation, so `jsi()` raises `SpecificationError` for
  multiple-group, multidimensional (including bifactor and two-tier) and non-`Normal` latent
  models. Use `local_dependence()` for those.
- `model_parallel_analysis()` simulates data from the fitted model and asks whether the observed
  second eigenvalue is larger than the model produces (Drasgow & Lissak, 1983). Because the
  model was fitted to the same data the $p$-value is conservative: a small value is evidence of a
  second dimension, a large one (here even 1) is not proof of unidimensionality.
- `dimensionality()` runs the methods of section 17, DETECT (section 19) and, with `fit=`,
  these checks and $M_2$,
  and prints every result with two separate consensus lines: how many dimensions, and how many
  checks support essential unidimensionality. It does not merge them into one verdict.

## 19. DETECT

DETECT (Zhang & Stout, 1999) looks at the covariance of item pairs among respondents with the
same total (or rest) score. Under essential unidimensionality these conditional covariances are
near zero; with several dimensions they are positive within clusters of items and negative
across them.

```python
from flexpyctt import detect, dimtest, exploratory_detect

halves = {item: ("A" if i < len(items) // 2 else "B") for i, item in enumerate(items)}
print(detect(df, halves).indices.round(3))
explore = exploratory_detect(df, max_clusters=3, rng=3)
print(explore.table.round(3))
test = dimtest(df, rng=5)
print(test.assessment_items, round(test.statistic, 3), round(test.p_value, 3))
```

- `detect()` scores a partition you supply (confirmatory DETECT); `exploratory_detect()`
  searches partitions on half of the respondents and reports them on both halves, so a
  partition that only fits the noise of the first half shows up as a low validation DETECT.
- A common reading: DETECT below 0.2 is essentially unidimensional, 0.2–0.4 weak, 0.4–1
  moderate and above 1 strong multidimensionality; ASSI above 0.25 or RATIO above 0.36 points to
  an approximately simple structure. For unidimensional data DETECT is close to zero or
  negative for every partition, as here.
- DETECT needs complete data. `dimensionality()` includes the exploratory DETECT (validation half)
  among its unidimensionality checks.
- `dimtest()` (Stout, 1987; Stout, Froelich & Gao, 2001) turns the same idea into a test for
  binary items: it picks an assessment subtest on a third of the respondents and tests it on
  the rest. It is conservative, so a small $p$ is strong evidence of a second dimension and a
  large $p$ is only weak evidence for unidimensionality.

## 20. User-defined item models

An item model that flexpyirt does not provide can be written in Python and used like a built-in
one. You write two small classes against the protocols `ItemKernel` and `ItemModel` in
`flexpyirt.items` (full contract in the [API reference](reference.md#user-defined-item-models)):

- the **kernel** holds the response function: `log_prob(theta, params)` returns the
  `(Q, n_categories)` log-probabilities at the nodes `theta` of shape `(Q, D)`, written with
  `jax.numpy`. Gradients and Hessians come from automatic differentiation, so nothing else has to
  be derived. It also names the parameters (`param_names`, with the `D` slopes first;
  `slope_params`; `intercept_params`) and returns a copy for `D` factors (`with_factors`). It must
  be hashable: a frozen dataclass.
- the **item model** gives the `name` shown in the tables, the `kernel`, which parameters are free
  by default, starting values from an item's responses and rest scores, and bounds.

The example re-implements the 2PL, so the result can be checked against `TwoPL`.

```python
from dataclasses import dataclass
from typing import ClassVar

import jax.numpy as jnp

from flexpyirt.items import register_item_model


@dataclass(frozen=True)
class LogisticKernel:
    """The pure log-probability function of P(y = 1 | theta) = sigmoid(a'theta + d)."""

    n_factors: int = 1
    n_categories: ClassVar[int] = 2

    def with_factors(self, n_factors):
        return LogisticKernel(n_factors)

    @property
    def param_names(self):
        if self.n_factors == 1:
            return ("a", "d")
        return (*(f"a{m}" for m in range(1, self.n_factors + 1)), "d")

    @property
    def slope_params(self):
        return self.param_names[: self.n_factors]

    @property
    def intercept_params(self):
        return ("d",)

    def log_prob(self, theta, params):
        z = theta @ params[: self.n_factors] + params[self.n_factors]  # theta: (Q, D)
        return jnp.stack([jax.nn.log_sigmoid(-z), jax.nn.log_sigmoid(z)], axis=-1)


@dataclass(frozen=True)
class MyTwoPL:
    """The item model: name, kernel, free pattern, starting values and bounds."""

    name: ClassVar[str] = "My2PL"

    @property
    def kernel(self):
        return LogisticKernel()

    def default_free(self):
        return (True, True)

    def start_values(self, item, rest):
        p = np.clip(item.mean(), 0.01, 0.99)
        return np.array([1.0, np.log(p / (1.0 - p))])

    def bounds(self):
        return (-np.inf, -np.inf), (np.inf, np.inf)


custom = fit(Model.uniform(MyTwoPL(), items=items), df, method=BAEM(tol=1e-6, squarem=True))
print(custom.items.head(3))
gap = (custom.parameters["estimate"] - res_sq.parameters["estimate"]).abs().max()
print(f"largest difference from the built-in TwoPL: {gap:.1e}")
```

Both fits reach the same maximum; the small difference comes from the convergence tolerance and
the different starting values. (The test suite checks that re-implementations of the 2PL and the
GRM give the built-in estimates, standard errors and scores to machine precision.)

Everything that evaluates the response function works with a user-defined model: standard errors,
scoring, item fit, M2, information, multiple groups, priors and multidimensional models. `link()`
and `fix_from(..., parameterization="irt")` need model-specific transformations and raise
`SpecificationError`; ML and WLE scoring assume that the response categories increase with
$\theta$. Display thresholds (`b` columns) appear only if the kernel defines the optional members
`irt_names`, `irt_dependency_indices` and `irt_thresholds`.

To save the fit as JSON, register the class first; register it again in a new session before
loading the file.

```python
register_item_model(MyTwoPL)  # or use @register_item_model on the class
restored = FitResult.from_json(custom.to_json())
print(restored.items.equals(custom.items))
```

flexpyirt checks the machinery, not your model: a user-defined model is as correct as its
`log_prob`. Check a new model against an independent implementation before relying on it.

## 21. Classical item analysis

Before (or instead of) fitting an IRT model, classical item statistics show which items behave
badly. They need no model, so they are in flexpyctt.

```python
from flexpyctt import (
    coefficient_alpha,
    coefficient_omega,
    distractor_analysis,
    item_analysis,
    score_responses,
)

# Raw multiple-choice answers: "B" is correct; wrong answers are spread over A, C and D.
choice_rng = np.random.default_rng(20)
wrong = choice_rng.choice(np.array(["A", "C", "D"]), size=df.shape)
raw = pd.DataFrame(np.where(df.to_numpy() == 1, "B", wrong), columns=items)
key = {item: "B" for item in items}

scores = score_responses(raw, key=key)
print(item_analysis(scores).round(3).head())
alpha = coefficient_alpha(scores)
print(round(alpha.alpha, 3), np.round(alpha.confidence_interval, 3))
print(round(coefficient_omega(scores, correlation="polychoric").omega, 3))
options = distractor_analysis(raw, key=key)
print(options[options["item"] == items[0]].round(3))
```

- `score_responses()` turns chosen options into 0 / 1 scores. Options are compared with `==`, so
  the key must use the data's codes and types (`1` does not match `"1"`; a key option that nobody
  chose gives a warning). A missing response scores 0, or stays NaN with `missing="keep"`.
- `item_analysis()` gives one row per item: `difficulty` (the mean divided by the largest
  score: the proportion correct for 0 / 1 items), `item_total` and `item_rest` (the correlation
  with the total score and with the total of the other items; point-biserial for 0 / 1 items) and
  `alpha_if_deleted`. Read `item_rest`: `item_total` includes the item itself and is inflated
  for short tests. `correlation="polyserial"` reports polyserial (biserial for 0 / 1 items)
  correlations instead, by the two-step estimator.
- `coefficient_alpha()` is KR-20 for 0 / 1 items. It also gives standardized alpha, Feldt's
  confidence interval and alpha with each item left out (`alpha.if_deleted`).
- `coefficient_omega()` fits one factor (ULS) to the item correlations and reports omega total.
  Like psych's `omega()`, it reverses items that load negatively, with a warning and the items in
  `reversed_items`; reverse-score such items yourself if the total you report keeps them as scored.
  With `correlation="polychoric"` it describes the latent responses behind the categories rather
  than the observed sum score.
- Missing responses (NaN) are used pairwise by default: every covariance or correlation from the
  respondents who answered both items. `missing="listwise"` uses complete rows only.
- `distractor_analysis()` has one row per item and option. A working distractor is chosen less
  often in higher score groups (`proportion_group_1` is the lowest third) and has a negative
  `point_biserial` with the rest score; the key should show the opposite. Here the wrong answers
  were drawn at random, so the distractors of an item look alike.

## 22. Copula models

Two models in flexpyirt use copulas, for different purposes:

- **Testlet copulas** (`Model.with_copula()`) add dependence between the items of a testlet to an
  ordinary IRT model. Use them when items share a passage or a stem.
- **Factor copulas** (`FactorCopula`) replace the logistic curve that links an item to the latent
  trait. Use them when the association between items is stronger at one end of the scale.

The formulas are in [Theory, section 21](theory.md#21-copula-models).

### Testlet copulas

Items on one passage are often more alike than $\theta$ explains. A model that assumes local
independence then overstates their slopes and the precision of the scores. `.with_copula()` keeps
the response function of every item, so `a`, `d` and `b` keep their meaning, and joins the items of
each testlet by a copula conditional on $\theta$ (Braeken, Tuerlinckx & De Boeck, 2007). Each
testlet has one dependence parameter $\delta$. The copula families are in `flexpyirt.copulas`.

The example simulates two passages with dependent items and fits the model without and with the
copulas:

```python
from flexpyirt import reliability
from flexpyirt.copulas import Frank

cop_items = [f"c{j:02d}" for j in range(1, 11)]
cop_bank = pd.DataFrame(
    {
        "item": cop_items,
        "a": [1.2, 1.5, 1.0, 1.4, 1.1, 1.3, 0.9, 1.6, 1.2, 1.0],
        "d": np.linspace(-1.2, 1.2, 10),
    }
)
independent_spec = Model.uniform(TwoPL(), items=cop_items)
cop_spec = independent_spec.with_copula(
    testlets={"passage1": cop_items[:3], "passage2": cop_items[5:7]}, copula=Frank()
)
cop_df = simulate_responses(
    cop_spec,
    parameters=cop_bank,
    dependence={"passage1": 4.0, "passage2": 2.0},  # the delta of each testlet
    n_obs=2000,
    key=jax.random.key(40),
).responses

res_ind = fit(independent_spec, cop_df)
res_cop = fit(cop_spec, cop_df)
print(res_cop.copulas.round(3))
print(
    pd.DataFrame(
        {
            "item": cop_items,
            "true": cop_bank["a"],
            "independent": res_ind.items["a"],
            "copula": res_cop.items["a"],
        }
    ).round(2)
)
print(res_ind.bic, res_cop.bic)
print(reliability(res_ind).round(3), reliability(res_cop).round(3))
ld_cop = res_cop.local_dependence(cop_df).pairs
print(ld_cop.sort_values("x2", ascending=False)[["item_i", "item_j", "x2", "p_x2"]].head(3))
```

- **Reading the result.** `FitResult.copulas` has one row per testlet: `delta` with its SE, and
  `kendall_tau`, a reading of `delta` on a scale from 0 (independence) to 1 that can be compared
  between families. It is the $\tau$ of the copula with continuous margins, not of the responses.
  Here the independence model gives the items of `passage1` slopes of 2.0 to 2.4 (true values 1.0 to
  1.5), and a reliability of 0.75; with the copulas the slopes return to 1.1 to 1.3 and the
  reliability is 0.69.
- **Choosing the family.** `Frank()` (the default) is symmetric. `CookJohnson()` and
  `GumbelHougaard()` put more of the dependence at one end of the cumulative probabilities:
  `CookJohnson()` where they are small, `GumbelHougaard()` where they are near 1.
  `BoundaryMixture()` mixes independence with perfect dependence. All have one parameter per
  testlet, so compare their `loglik` directly. `copula=` also takes a mapping from testlet name to
  family.
- **Comparing with the independence model.** Independence is on the boundary of the parameter space,
  so the likelihood-ratio $p$-value of `compare_fits()` is conservative (it warns; for one testlet,
  halve it). Use AIC or BIC, or the LD $X^2$ of the independence fit.
- **What is left unexplained.** For pairs inside a testlet, the LD $X^2$ / $G^2$ of
  `local_dependence()` use the model with the copulas, so a large value is dependence that the
  copula misses. Q3 is a correlation of residuals and does not take the copulas into account: it
  stays large within a testlet.
- **Dependence at a bound.** A `delta` at its lower bound means that the testlet adds nothing (or
  that its items are negatively dependent, which these families do not represent). `fit()` warns,
  and the SE is then not reliable.
- **Specific factor or copula.** A bifactor model ([section 14](#bifactor-models)) describes the
  same dependence by a further trait. Its slopes are conditional on that trait, while a copula
  leaves the item parameters on the scale of $\theta$ alone. Avoid both on the same items: they
  compete for the same dependence, and `delta` is then poorly determined.

**What works with testlet copulas.** Unidimensional models with every latent distribution, one or
several groups (each group has its own `delta`; give the rows the same `free_id` in the
ParameterTable to share it), equality constraints, missing responses, and items with ordered
categories, also of different item models in one testlet. All scoring methods, standard errors
(`"oakes"`, `"hessian"`, `"sandwich"`, `"crossprod"`), item and person fit, $M_2$, information,
reliability, summed scores, equating, classification, `jsi()`, simulation and JSON take the testlets
into account, with the same limits as without testlets. The exception is the $z$ values of person
infit and outfit, which ignore the dependence. The information of a testlet replaces the sum of the
informations of its items, so `test_information()` is not the sum of the columns of
`item_information()`.

Multidimensional models can have testlets too. With `.with_factors()` a testlet may hold items of
any factors. In a bifactor or two-tier model, all its items must lie within one specific factor
(items without a specific factor may join). Estimation, EAP scores and information are available,
and for `.with_factors()` also MAP, ML, WLE and PV scores.

**Limits.** An item belongs to at most one testlet, a testlet has at least two items, and one
testlet cannot hold every item. A testlet can have up to 4096 joint responses: 12 binary items, or 6
items with four categories. Not supported: `Nominal` items with three or more categories, latent
regression, item designs, exploratory models, priors on `delta`, estimation with `MHRM()` or
`SOMALA()`, `project()`, `dif_effect_sizes()` with `data=`, and, for multidimensional models with
testlets, S-X2, $M_2$ and `local_dependence()`.
All of these raise `SpecificationError`. Estimate models with testlets with the default `BAEM()`.

### Factor copulas

In a factor copula model (Nikoloulopoulos & Joe, 2015) the items are independent given $\theta$, as
in ordinary IRT, but each item is linked to $\theta$ by a bivariate copula. The choice of the copula
says where on the scale the item and the trait go together most closely:

| `link` | Dependence | Range of `delta` |
|---|---|---|
| `"normal"` | Symmetric: the normal-ogive graded response model | $-0.999$ to $0.999$ (a correlation) |
| `"t"` | Symmetric, stronger in both tails; `nu` degrees of freedom, fixed (default 5) | $-0.999$ to $0.999$ |
| `"frank"` | Symmetric, weak in the tails | $0.0001$ to $50$ |
| `"gumbel"` | Stronger at the upper end (high categories, high $\theta$) | $1$ (independence) to $50$ |
| `"survival_gumbel"` | Stronger at the lower end | $1$ (independence) to $50$ |

`FactorCopula(n_categories, link=...)` is an item model like `GRM`. Import it from
`flexpyirt.factor_copula`:

```python
from flexpyirt.factor_copula import FactorCopula

fc_items = [f"r{j}" for j in range(1, 7)]
fc_bank = pd.DataFrame(
    {
        "item": fc_items,
        "delta": [1.5, 1.8, 1.4, 2.0, 1.6, 1.7],
        "tau1": -1.0,
        "tau2": 0.0,
        "tau3": 1.0,
    }
)
fc_spec = Model.uniform(FactorCopula(4, link="gumbel"), items=fc_items)
fc_df = simulate_responses(
    fc_spec, parameters=fc_bank, n_obs=1500, key=jax.random.key(41)
).responses

fc_fits = {
    link: fit(Model.uniform(FactorCopula(4, link=link), items=fc_items), fc_df)
    for link in ("normal", "gumbel", "survival_gumbel")
}
print({link: round(r.loglik, 1) for link, r in fc_fits.items()})
res_fc = fc_fits["gumbel"]
print(res_fc.items[["item", "delta", "delta_se", "tau1", "tau2", "tau3"]].round(3))
print(res_fc.score(fc_df.iloc[:3], method="EAP").round(3))
```

- **Parameters.** `delta` is the strength of the link and takes the place of the slope. The
  thresholds `tau1` < `tau2` < … are on the normal scale: $\Phi(\tau_k)$ is the proportion of the
  population in the categories below $k$. There are no `b` columns.
- **Choosing the link.** Links have the same number of parameters, so compare `loglik`. Here the
  data come from the Gumbel link, which fits best. Items may have different links: build the model
  with `Model.from_items()`.
- **Reverse-keyed items.** All links but `"normal"` and `"t"` describe positive dependence only.
  Recode reverse-keyed items first; otherwise their `delta` ends at the lower bound with a warning.
  A Frank `delta` above 20 also gives the `HeywoodWarning` for large slopes, although it is a valid
  strong dependence.
- **Two factors.** `Model.with_factors({"f1": items, "f2": items}, correlated=False)` fits the
  two-factor model (Krupskii & Joe, 2013). Every item must load on both factors, with the same link
  for both; the dependence parameters are `a1` and `a2`. The likelihood can have several maxima.
  Refit from different starting values (the `value` column of the ParameterTable) and keep the
  highest `loglik`.
- **What has been checked.** Estimates and log-likelihoods agree with the R package FactorCopula for
  one factor, and for two factors when both programs start from the same values ([Accuracy and
  validation](accuracy.md)). For one factor, the Oakes and Hessian standard errors agree with each
  other. EAP scoring and JSON work for both. Multiple groups, fit statistics, information functions
  and the other methods have not been validated for this item model, and `link()` does not accept
  it.
- FactorCopula fixes the thresholds at the sample proportions, while flexpyirt estimates them
  jointly with `delta`. To reproduce its estimates, fix the `tau` rows in the ParameterTable.

## 23. Errors and warnings

| Type | When |
|---|---|
| `PrecisionWarning` | Once per process: the computation runs in `float32` (JAX's 64-bit floating point is disabled), or in `float64` on a GPU or TPU, where `float32` is usually much faster ([section 1](#1-setup)) |
| `flexpyirt.experimental.ExperimentalWarning` | An experimental feature was used (`BAEM(e_step_dtype=...)`, the Gibbs samplers of `flexpyirt.experimental`) |
| `SpecificationError` | The specification and data disagree (missing or extra columns, out-of-range values, unobserved categories, fixing an unknown item, invalid table or prior edits, unknown group labels) |
| `IdentificationError` | The scale is not identified ([section 8](#8-latent-distributions-and-identification)) |
| `ConvergenceWarning` | EM did not converge within `max_iter` (MH-RM within `max_cycles`, SOMALA within `max_epochs`), or SQUAREM fell back to plain EM on > 50% of iterations (at least 5 times); a link or the true-score solver of `irt_equate()` did not converge |
| `FixedLatentWarning` | Item parameters are fixed while the reference group's latent mean or variance stays fixed ([section 10](#10-fixed-item-parameter-calibration-fipc)) |
| `HeywoodWarning` | A free item parameter ended within `1e-4` of a finite bound (e.g. `g` near 0 or `u` near 1 in 3PL/4PL) or a free slope has $\lvert a\rvert > 20$; or a `NormalMixture` component is degenerate; or a polychoric pair is at $\lvert\rho\rvert \to 1$ |
| `NotPositiveDefiniteWarning` | A polychoric matrix was not positive definite and was smoothed |
| `ScreeningWarning` | `screen_common_items()` stopped at `min_items` or `max_iter` with items still flagged |
| `MissingDependencyError` | An optional dependency is missing (matplotlib for `flexpyirt.plotting`) |
| `FlexpyirtWarning` | The information matrix is not positive definite (SEs are NaN), an anchor is a single parameter, a common item of a link has diverged ([section 15](#diverged-common-items)), `aic` / `bic` is accessed under MAP, or parallel-analysis replications (or model-based simulations) were skipped |

Every exception derives from `flexpyirt.errors.FlexpyirtError` and every warning from
`flexpyirt.errors.FlexpyirtWarning`. `SpecificationError` and `IdentificationError` are also
`ValueError`s.

```python
from flexpyirt.errors import SpecificationError

try:
    fit(spec, df.assign(extra=0))
except SpecificationError as e:
    print("SpecificationError:", e)
```

## References

- Aitchison, J., & Shen, S. M. (1980). Logistic-normal distributions: Some properties and uses. *Biometrika*, 67(2), 261–272.
- Anderson, D. G. (1965). Iterative procedures for nonlinear integral equations. *Journal of the ACM*, 12(4), 547–560.
- Barnard, J., & Rubin, D. B. (1999). Small-sample degrees of freedom with multiple imputation. *Biometrika*, 86(4), 948–955.
- Binder, D. A. (1983). On the variances of asymptotically normal estimators from complex surveys. *International Statistical Review*, 51(3), 279–292.
- Barrett, M. D., & van der Linden, W. J. (2019). Estimating linking functions for response model parameters. *Journal of Educational and Behavioral Statistics*, 44(2), 180–209.
- Bock, R. D. (1972). Estimating item parameters and latent ability when responses are scored in two or more nominal categories. *Psychometrika*, 37(1), 29–51.
- Bock, R. D., & Aitkin, M. (1981). Marginal maximum likelihood estimation of item parameters: Application of an EM algorithm. *Psychometrika*, 46, 443–459.
- Bock, R. D., & Mislevy, R. J. (1982). Adaptive EAP estimation of ability in a microcomputer environment. *Applied Psychological Measurement*, 6(4), 431–444.
- Braeken, J., & van Assen, M. A. L. M. (2017). An empirical Kaiser criterion. *Psychological Methods*, 22(3), 450–466.
- Braeken, J., Tuerlinckx, F., & De Boeck, P. (2007). Copula functions for residual dependency. *Psychometrika*, 72(3), 393–411.
- Cai, L. (2010). A two-tier full-information item factor analysis model with applications. *Psychometrika*, 75(4), 581–612.
- Chalmers, R. P. (2012). mirt: A multidimensional item response theory package for the R environment. *Journal of Statistical Software*, 48(6).
- Chalmers, R. P. (2018). Model-based measures for detecting and quantifying response bias. *Psychometrika*, 83(3), 696–732.
- Chalmers, R. P., Falk, C. F., & Reise, S. P. (2026). A general approach for estimating projective IRT models. *Applied Psychological Measurement*. https://doi.org/10.1177/01466216261474955
- Chalmers, R. P., Pek, J., & Liu, Y. (2017). Profile-likelihood confidence intervals in item response theory models. *Multivariate Behavioral Research*, 52(5), 533–550.
- Davison, A. C., & Hinkley, D. V. (1997). *Bootstrap Methods and Their Application*. Cambridge University Press.
- De Boeck, P., & Wilson, M. (Eds.). (2004). *Explanatory Item Response Models: A Generalized Linear and Nonlinear Approach*. Springer.
- Drasgow, F., & Lissak, R. I. (1983). Modified parallel analysis: A procedure for examining the latent dimensionality of dichotomously scored item responses. *Journal of Applied Psychology*, 68(3), 363–373.
- Drasgow, F., Levine, M. V., & Williams, E. A. (1985). Appropriateness measurement with polychotomous item response models and standardized indices. *British Journal of Mathematical and Statistical Psychology*, 38(1), 67–86.
- Edwards, M. C., Houts, C. R., & Cai, L. (2018). A diagnostic procedure to detect departures from local independence in item response theory models. *Psychological Methods*, 23(1), 138–149.
- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Embretson, S. E. (1999). Generating items during testing: Psychometric issues and models. *Psychometrika*, 64(4), 407–433.
- Firth, D. (1993). Bias reduction of maximum likelihood estimates. *Biometrika*, 80(1), 27–38.
- Fischer, G. H. (1973). The linear logistic test model as an instrument in educational research. *Acta Psychologica*, 37(6), 359–374.
- Gibbons, R. D., & Hedeker, D. R. (1992). Full-information item bi-factor analysis. *Psychometrika*, 57(3), 423–436.
- Glas, C. A. W. (1998). Detection of differential item functioning using Lagrange multiplier tests. *Statistica Sinica*, 8(3), 647–667.
- Glas, C. A. W. (1999). Modification indices for the 2-PL and the nominal response model. *Psychometrika*, 64(3), 273–294.
- Haebara, T. (1980). Equating logistic ability scales by a weighted least squares method. *Japanese Psychological Research*, 22(3), 144–149.
- Henderson, N. C., & Varadhan, R. (2019). Damped Anderson acceleration with restarts and monotonicity control for accelerating EM and EM-like algorithms. *Journal of Computational and Graphical Statistics*, 28(4), 834–846.
- Horn, J. L. (1965). A rationale and test for the number of factors in factor analysis. *Psychometrika*, 30(2), 179–185.
- Huber, P. J. (1967). The behavior of maximum likelihood estimates under nonstandard conditions. In *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability* (Vol. 1, pp. 221–233). University of California Press.
- Huynh, H., & Meyer, P. (2010). Use of robust z in detecting unstable items in item response theory models. *Practical Assessment, Research & Evaluation*, 15(2).
- Ip, E. H. (2010). Empirically indistinguishable multidimensional IRT and locally dependent unidimensional item response models. *British Journal of Mathematical and Statistical Psychology*, 63(2), 395–416.
- Kim, S. (2006). A comparative study of IRT fixed parameter calibration methods. *Journal of Educational Measurement*, 43, 355–381.
- Kim, S., & Lee, W.-C. (2006). An extension of four IRT linking methods for mixed-format tests. *Journal of Educational Measurement*, 43(3), 193–213.
- Kolen, M. J., & Brennan, R. L. (2014). *Test Equating, Scaling, and Linking: Methods and Practices* (3rd ed.). Springer.
- Krupskii, P., & Joe, H. (2013). Factor copula models for multivariate data. *Journal of Multivariate Analysis*, 120, 85–101.
- Lee, W.-C. (2010). Classification consistency and accuracy for complex assessments using item response theory. *Journal of Educational Measurement*, 47(1), 1–17.
- Li, Y. H., & Lissitz, R. W. (2000). An evaluation of the accuracy of multidimensional IRT linking. *Applied Psychological Measurement*, 24, 115–138.
- Lorenzo-Seva, U., Timmerman, M. E., & Kiers, H. A. L. (2011). The Hull method for selecting the number of common factors. *Multivariate Behavioral Research*, 46(2), 340–364.
- Masters, G. N. (1982). A Rasch model for partial credit scoring. *Psychometrika*, 47, 149–174.
- Maydeu-Olivares, A., & Joe, H. (2005). Limited- and full-information estimation and goodness-of-fit testing in $2^n$ contingency tables. *Journal of the American Statistical Association*, 100, 1009–1020.
- Maydeu-Olivares, A., & Joe, H. (2006). Limited information goodness-of-fit testing in multidimensional contingency tables. *Psychometrika*, 71, 713–732.
- Meade, A. W. (2010). A taxonomy of effect size measures for the differential functioning of items and scales. *Journal of Applied Psychology*, 95(4), 728–743.
- Mislevy, R. J. (1984). Estimating latent distributions. *Psychometrika*, 49(3), 359–381.
- Mislevy, R. J. (1985). Estimation of latent group effects. *Journal of the American Statistical Association*, 80(392), 993–997.
- Mislevy, R. J. (1986). Bayes modal estimation in item response models. *Psychometrika*, 51, 177–195.
- Mislevy, R. J. (1991). Randomization-based inference about latent variables from complex samples. *Psychometrika*, 56(2), 177–196.
- Muraki, E. (1992). A generalized partial credit model: Application of an EM algorithm. *Applied Psychological Measurement*, 16, 159–176.
- Nikoloulopoulos, A. K., & Joe, H. (2015). Factor copula models for item response data. *Psychometrika*, 80(1), 126–150.
- Oakes, D. (1999). Direct calculation of the information matrix via the EM algorithm. *JRSS B*, 61, 479–482.
- Ogasawara, H. (2001). Standard errors of item response theory equating/linking by response function methods. *Applied Psychological Measurement*, 25(1), 53–67.
- Ogasawara, H. (2003). Asymptotic standard errors of IRT observed-score equating methods. *Psychometrika*, 68(2), 193–211.
- Olsson, U. (1979). Maximum likelihood estimation of the polychoric correlation coefficient. *Psychometrika*, 44(4), 443–460.
- Oshima, T. C., Davey, T. C., & Lee, K. (2000). Multidimensional linking: Four practical approaches. *Journal of Educational Measurement*, 37, 357–373.
- Rao, C. R. (1948). Large sample tests of statistical hypotheses concerning several parameters with applications to problems of estimation. *Mathematical Proceedings of the Cambridge Philosophical Society*, 44(1), 50–57.
- Reckase, M. D. (2009). *Multidimensional Item Response Theory*. Springer.
- Reckase, M. D., & McKinley, R. L. (1991). The discriminating power of items that measure more than one dimension. *Applied Psychological Measurement*, 15(4), 361–373.
- Rubin, D. B. (1987). *Multiple imputation for nonresponse in surveys*. Wiley.
- Rudner, L. M. (2001). Computing the expected proportions of misclassified examinees. *Practical Assessment, Research, and Evaluation*, 7, Article 14.
- Rudner, L. M. (2005). Expected classification accuracy. *Practical Assessment, Research, and Evaluation*, 10, Article 13.
- Ruscio, J., & Roche, B. (2012). Determining the number of factors to retain in an exploratory factor analysis using comparison data of known factorial structure. *Psychological Assessment*, 24(2), 282–292.
- Samejima, F. (1969). Estimation of latent ability using a response pattern of graded scores. *Psychometrika Monograph*, 17.
- Sinharay, S. (2016). Asymptotically correct standardization of person-fit statistics beyond dichotomous items. *Psychometrika*, 81(4), 992–1013.
- Snijders, T. A. B. (2001). Asymptotic null distribution of person fit statistics with estimated person parameter. *Psychometrika*, 66(3), 331–342.
- Stocking, M. L., & Lord, F. M. (1983). Developing a common metric in item response theory. *Applied Psychological Measurement*, 7(2), 201–210.
- Stout, W. (1987). A nonparametric approach for assessing latent trait unidimensionality. *Psychometrika*, 52(4), 589–617.
- Stout, W., Froelich, A. G., & Gao, F. (2001). Using resampling methods to produce an improved DIMTEST procedure. In A. Boomsma, M. A. J. van Duijn, & T. A. B. Snijders (Eds.), *Essays on Item Response Theory* (pp. 357–375). Springer.
- Stucky, B. D., Thissen, D., & Edelen, M. O. (2013). Using logistic approximations of marginal trace lines to develop short assessments. *Applied Psychological Measurement*, 37(1), 41–57.
- Swaminathan, H., & Gifford, J. A. (1986). Bayesian estimation in the three-parameter logistic model. *Psychometrika*, 51, 589–601.
- Thissen, D., Cai, L., & Bock, R. D. (2010). The nominal categories item response model. In M. L. Nering & R. Ostini (Eds.), *Handbook of Polytomous Item Response Theory Models* (pp. 43–75). Routledge.
- Thissen, D., Pommerich, M., Billeaud, K., & Williams, V. S. L. (1995). Item response theory for scores on tests including polytomous items with ordered responses. *Applied Psychological Measurement*, 19(1), 39–49.
- Tollenaar, N., & Mooijaart, A. (2003). Type I errors and power of the parametric bootstrap goodness-of-fit test: Full and limited information. *British Journal of Mathematical and Statistical Psychology*, 56(2), 271–288.
- van der Linden, W. J., & Barrett, M. D. (2016). Linking item response model parameters. *Psychometrika*, 81(3), 650–673.
- Varadhan, R., & Roland, C. (2008). Simple and globally convergent methods for accelerating the convergence of any EM algorithm. *Scand. J. Statist.*, 35, 335–353.
- Venzon, D. J., & Moolgavkar, S. H. (1988). A method for computing profile-likelihood-based confidence intervals. *Applied Statistics*, 37(1), 87–94.
- Wald, A. (1943). Tests of statistical hypotheses concerning several parameters when the number of observations is large. *Transactions of the American Mathematical Society*, 54(3), 426–482.
- Warm, T. A. (1989). Weighted likelihood estimation of ability in item response theory. *Psychometrika*, 54(3), 427–450.
- White, H. (1982). Maximum likelihood estimation of misspecified models. *Econometrica*, 50(1), 1–25.
- Woods, C. M. (2007). Empirical histograms in item response theory with ordinal data. *Educational and Psychological Measurement*, 67, 73–87.
- Woods, C. M., & Lin, N. (2009). Item response theory with estimation of the latent density using Davidian curves. *Applied Psychological Measurement*, 33, 102–117.
- Wright, B. D., & Masters, G. N. (1982). *Rating Scale Analysis*. MESA Press.
- Zhang, D., & Davidian, M. (2001). Linear mixed models with flexible distributions of random effects for longitudinal data. *Biometrics*, 57, 795–802.
- Zhang, J., & Stout, W. (1999). The theoretical DETECT index of dimensionality and its application to approximate simple structure. *Psychometrika*, 64(2), 213–249.
- Zheng, C., Meng, X., Guo, S., & Liu, Z. (2018). Expectation-maximization-maximization: A feasible MLE algorithm for the three-parameter logistic model based on a mixture modeling reformulation. *Frontiers in Psychology*, 8, 2302. https://doi.org/10.3389/fpsyg.2017.02302
