# flexpyirt

[![PyPI](https://img.shields.io/pypi/v/flexpyirt)](https://pypi.org/project/flexpyirt/)
[![Python](https://img.shields.io/pypi/pyversions/flexpyirt)](https://pypi.org/project/flexpyirt/)
[![CI](https://github.com/takuizum/flexpyirt/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/takuizum/flexpyirt/actions/workflows/ci.yml)
[![Docs](https://github.com/takuizum/flexpyirt/actions/workflows/docs.yml/badge.svg?branch=main)](https://takuizum.github.io/flexpyirt/)
[![License](https://img.shields.io/pypi/l/flexpyirt)](https://github.com/takuizum/flexpyirt/blob/main/LICENSE)

English | [日本語](https://github.com/takuizum/flexpyirt/blob/main/README.ja.md)

flexpyirt is a Python library for item response theory (IRT): it calibrates items, scores respondents
and keeps a test's scale in place from one administration to the next. Models are estimated by
marginal maximum likelihood (the Bock–Aitkin EM algorithm).

- **Fast**: models are compiled with JAX. Once compiled, unidimensional fits with the default
  settings ran about 4 to 11 times as fast as R `mirt` in our [benchmarks](https://takuizum.github.io/flexpyirt/comparison/#performance). Automatic
  differentiation gives exact derivatives for the estimates and their standard errors, also for
  [item models you write yourself](https://takuizum.github.io/flexpyirt/guide/#20-user-defined-item-models).
- **Built for testing programs**: scoring, fit, DIF, fixed item parameter calibration, linking,
  equating and raw-to-scale tables work from the same fitted model, so there is no need to move
  parameters between packages.
- **Fits into your Python workflow**: responses go in as a pandas (or polars) DataFrame, and item
  parameters and scores come back as DataFrames. The same code runs on a GPU, which pays off for
  large samples, several factors or many groups ([timings](https://takuizum.github.io/flexpyirt/performance/#gpu)).

The results are checked: every supported feature is compared numerically with R `mirt` or another
independent R implementation ([accuracy and validation](https://takuizum.github.io/flexpyirt/accuracy/)).

> Under development (0.x). The public API may change before 1.0.0.

**Documentation: <https://takuizum.github.io/flexpyirt/>**

## Installation

Python 3.12 or later.

```bash
pip install "flexpyirt[plot]"  # or: uv add "flexpyirt[plot]"
```

The `plot` extra adds matplotlib for the plots below; `pip install flexpyirt` installs the library
without it. For polars input, install `flexpyirt[polars]`. For GPUs, install a CUDA build of `jax`
first (see the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html)).

## Basic usage

The data is a DataFrame with one row per respondent and one column per item (values 0/1 for
dichotomous items, `0..K-1` for polytomous items, missing responses as NaN). The example simulates
such data, so it runs as it is; with your own data, start from `spec = ...`.

```python
import jax
import numpy as np
import pandas as pd

from flexpyirt import Model, TwoPL, fit

jax.config.update("jax_enable_x64", True)  # 64-bit floating point (32-bit without this line)

# Simulated 2PL responses: 1000 respondents, 10 items
rng = np.random.default_rng(1)
n_persons, n_items = 1000, 10
a = rng.lognormal(0.0, 0.3, n_items)  # slopes
d = rng.normal(0.0, 1.0, n_items)  # intercepts
theta = rng.normal(0.0, 1.0, n_persons)
p = 1.0 / (1.0 + np.exp(-(np.outer(theta, a) + d)))
df = pd.DataFrame(
    (rng.random(p.shape) < p).astype(int),
    columns=[f"q{j:02d}" for j in range(1, n_items + 1)],
)

spec = Model.uniform(TwoPL(), items=df.columns)  # the same item model for every item
res = fit(spec, df)
print(res)
```

```text
FitResult(loglik=-6268.2427, n_params=20, n_obs=1000, converged in 16 iterations, se=oakes)
```

flexpyirt computes in the precision JAX runs in: 64-bit floating point when `jax_enable_x64` is on,
as in the first lines above, and 32-bit otherwise (JAX's default). The JAX setting belongs to you, so
the library does not change it. The comparisons with R mirt are made in 64-bit; 32-bit agrees with
it to about the convergence tolerance on typical models and is much faster on most GPUs and TPUs.

**Item parameters** are in `res.items`, with standard errors:

```python
print(res.items.head().round(3))  # one row per item
```

```text
  item model      a      d   a_se   d_se      b   b_se
0  q01   2PL  1.035  0.016  0.112  0.077 -0.016  0.075
1  q02   2PL  1.527  0.441  0.153  0.093 -0.289  0.061
2  q03   2PL  1.179 -0.905  0.125  0.091  0.767  0.089
3  q04   2PL  0.695 -0.276  0.093  0.071  0.397  0.111
4  q05   2PL  1.518 -0.560  0.151  0.094  0.369  0.063
```

Parameters use the slope–intercept form $P(y=1\mid\theta)=\sigma(a\theta+d)$; the table also
shows the difficulty $b=-d/a$. `res.loglik`, `res.aic` and `res.bic` hold the fit of the model, and
`print(res.summary())` shows the whole report.

**Ability estimates** come from `res.score()`:

```python
scores = res.score(df)  # EAP estimate and its standard error per respondent
print(scores.head().round(3))
```

```text
   theta     se
0 -0.128  0.508
1 -0.076  0.506
2  1.825  0.634
3  0.838  0.527
4 -1.597  0.655
```

Other item models are used the same way: replace `TwoPL()` by `Rasch()`, `ThreePL()`, `GRM(n_categories)`
and so on. The [user guide](https://takuizum.github.io/flexpyirt/guide/) continues from here with mixed item formats,
multiple groups, fixed item parameter calibration and multidimensional models.

## Visualizing the results

`flexpyirt.plotting` draws the usual figures from a fit. The functions return matplotlib objects; save one
with `fig_curves.savefig("item_curves.png")`, or show it in a notebook.

```python
from flexpyirt.plotting import plot_information, plot_item_curves, plot_parameter_ellipses

# Item characteristic curves with the observed proportions
fig_curves = plot_item_curves(res, ["q01", "q02", "q03"], data=df)

# Test information and the standard error of theta
ax_information = plot_information(res, standard_error=True)

# Estimates of d and a with their 1σ / 2σ joint ellipses from the covariance matrix
ax_ellipses = plot_parameter_ellipses(res)
```

![Item characteristic curves of three items with observed proportions](https://raw.githubusercontent.com/takuizum/flexpyirt/main/docs/images/readme/item_curves.png)

![Test information and standard error](https://raw.githubusercontent.com/takuizum/flexpyirt/main/docs/images/readme/information.png)

![Estimates of d and a with their joint sampling ellipses](https://raw.githubusercontent.com/takuizum/flexpyirt/main/docs/images/readme/parameter_ellipses.png)

The points are the observed proportions of correct responses in five groups of respondents sorted by
their ability estimate (each item's group is formed from the estimate without that item). Test characteristic curves, Wright maps and per-group curves for DIF are
drawn in the same way (see [plots](https://takuizum.github.io/flexpyirt/guide/#plots) in the user guide). The ellipses show how
precisely each item's intercept and slope are estimated together, and how strongly their estimates
correlate (see [standard errors](https://takuizum.github.io/flexpyirt/guide/#6-standard-errors)).

## What you can do

| | What is available | Guide |
|---|---|---|
| **Available models** | Rasch, 2PL, 3PL, 4PL, graded response, (generalized) partial credit, nominal and user-defined item models, mixed in one test; multiple groups, latent regression; confirmatory and exploratory models with up to 9 factors, bifactor and two-tier models | [item models](https://takuizum.github.io/flexpyirt/guide/#item-models), [multiple groups](https://takuizum.github.io/flexpyirt/guide/#9-multiple-groups), [multidimensional models](https://takuizum.github.io/flexpyirt/guide/#14-confirmatory-multidimensional-models) |
| **Copula models** | Testlet copulas for the dependence left between the items of a testlet (Frank, Cook–Johnson, boundary mixture and Gumbel–Hougaard families); factor copulas that link items to one or two factors (normal, $t$, Frank, Gumbel and survival Gumbel links) | [testlet copulas](https://takuizum.github.io/flexpyirt/guide/#testlet-copulas), [factor copulas](https://takuizum.github.io/flexpyirt/guide/#factor-copulas) |
| **Scoring methods** | EAP, MAP, ML, WLE, plausible values, summed-score EAP; test information, reliability and classification accuracy | [scoring](https://takuizum.github.io/flexpyirt/guide/#7-scoring), [information](https://takuizum.github.io/flexpyirt/guide/#information-expected-score-and-reliability), [cut scores](https://takuizum.github.io/flexpyirt/guide/#classification-accuracy-and-consistency) |
| **Linking methods** | Haebara, Stocking–Lord and precision-weighted linking with standard errors, robust linking, fixed item parameter calibration (FIPC), screening of the common items for drift; true-score and observed-score equating, raw-to-scale tables | [linking](https://takuizum.github.io/flexpyirt/guide/#15-scale-linking), [FIPC](https://takuizum.github.io/flexpyirt/guide/#10-fixed-item-parameter-calibration-fipc), [equating](https://takuizum.github.io/flexpyirt/guide/#equating-and-raw-to-scale-tables) |
| **Model fit** | Item fit (S-X2, infit / outfit), person fit, limited-information fit ($M_2$), local dependence; model comparison by AIC, BIC and likelihood-ratio tests | [item fit](https://takuizum.github.io/flexpyirt/guide/#item-fit-s-x2), [person fit](https://takuizum.github.io/flexpyirt/guide/#person-fit-and-infit--outfit), [$M_2$](https://takuizum.github.io/flexpyirt/guide/#limited-information-fit-m2), [model comparison](https://takuizum.github.io/flexpyirt/guide/#comparing-models-aic-bic-likelihood-ratio-tests) |
| **DIF** | Likelihood-ratio and Wald tests with anchor purification and effect sizes; Mantel–Haenszel and logistic regression | [model-based DIF](https://takuizum.github.io/flexpyirt/guide/#differential-item-functioning-dif), [observed-score DIF](https://takuizum.github.io/flexpyirt/guide/#observed-score-dif-mantelhaenszel-logistic-regression) |
| **Additional workflows** | Number of dimensions; classical item analysis; sampling weights; simulation of responses; plots | [dimensions](https://takuizum.github.io/flexpyirt/guide/#17-number-of-dimensions), [classical analysis](https://takuizum.github.io/flexpyirt/guide/#21-classical-item-analysis), [plots](https://takuizum.github.io/flexpyirt/guide/#plots) |

The [features](https://takuizum.github.io/flexpyirt/features/) page lists everything in detail, including the estimation methods
(EM, and MH-RM and SOMALA for multidimensional models) and what is not supported yet. The [comparison](https://takuizum.github.io/flexpyirt/comparison/) page sets flexpyirt against R `mirt` and
other Python libraries.

Two companion packages work without JAX: [flexpyctt](https://pypi.org/project/flexpyctt/), for
analyses that need no fitted model (installed with flexpyirt), and
[flexpyequate](https://pypi.org/project/flexpyequate/), for equating score distributions
(installed separately).

## Documentation

- [User guide](https://takuizum.github.io/flexpyirt/guide/) — specifying models, multiple groups, FIPC, scoring, fit, DIF,
  linking and estimation options
- [Tutorials and case studies](https://github.com/takuizum/flexpyirt-tutorials) — notebooks by kind of analysis, from
  test development and model choice to scoring, DIF, linking and test assembly, ready to run on
  Google Colab
- [Features](https://takuizum.github.io/flexpyirt/features/) — everything flexpyirt can do, by topic
- [Comparison with other libraries](https://takuizum.github.io/flexpyirt/comparison/) — features and speed
- [Theory](https://takuizum.github.io/flexpyirt/theory/) — the models, the estimation algorithm, standard errors, scoring, fit
  statistics and linking, in brief
- [API reference](https://takuizum.github.io/flexpyirt/reference/) — public classes and functions and their arguments
- [Accuracy and validation](https://takuizum.github.io/flexpyirt/accuracy/) — how results are checked against R mirt, tolerances,
  known differences from mirt
- [For mirt users](https://takuizum.github.io/flexpyirt/mirt-users/) — mirt functions and arguments
  and their flexpyirt counterparts

Every document is also available in Japanese ([日本語サイト](https://takuizum.github.io/flexpyirt/ja/)).

## Citation

If you use flexpyirt in research, please cite it with the version you used; see
[citing flexpyirt](https://takuizum.github.io/flexpyirt/citation/) for APA and BibTeX entries.

## Feedback

Bug reports and questions are welcome on [GitHub Issues](https://github.com/takuizum/flexpyirt/issues).

## License

MIT
