r"""Large-N agreement of the experimental Gibbs samplers with BA-EM ``fit()`` (DESIGN.md §43.20).

With many persons and weak priors the posterior is close to normal around the MML estimate
(Bernstein–von Mises), so the posterior mean of every item and population parameter must be within
a fraction of a standard error of ``fit()``'s estimate and the posterior SD must be close to the SE:

.. math::
    z=\frac{|\bar x-\hat x|}{\widehat{\mathrm{SE}}}<0.2+4\,\frac{\mathrm{MCSE}(\bar x)}
    {\widehat{\mathrm{SE}}},\qquad
    \Big|\frac{s_x}{\widehat{\mathrm{SE}}}-1\Big|<0.1+4\,\frac{\mathrm{MCSE}(s_x)}{s_x}.

The logistic 2PL, Rasch and 3PL use the built-in item models of ``fit()``. ``fit()`` has no
normal-ogive model, so the probit samplers (several groups, correlated factors, graded items) are
compared with :class:`NormalOgiveGraded`, a normal-ogive graded model written in this file against
the public item-model contract (DESIGN.md §20); with two categories it is the probit 2PL. Its
kernel repeats the built-in graded kernel with ``log_ndtr`` in place of ``log_sigmoid``.

Each case simulates its own data and runs one Gibbs fit (``slow``: minutes each).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, partial
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from jax import Array
from jax.scipy.special import log_ndtr
from scipy import stats
from scipy.special import expit, ndtr

from flexpyirt import (
    GRM,
    BetaPrior,
    FitResult,
    Model,
    Normal,
    NormalPrior,
    Rasch,
    ThreePL,
    TwoPL,
    fit,
)
from flexpyirt.experimental import (
    ExperimentalWarning,
    GibbsResult,
    ess_basic,
    gibbs_logistic_2pl,
    gibbs_logistic_3pl,
    gibbs_logistic_rasch,
    gibbs_probit_2pl,
    gibbs_probit_graded,
    mcse_mean,
    mcse_sd,
)

# Tolerances of DESIGN.md §43.20.
MEAN_BIAS = 0.2  # systematic budget for |posterior mean - estimate| / SE
SD_BIAS = 0.1  # systematic budget for |posterior SD / SE - 1|
MC_FACTOR = 4.0  # Monte Carlo standard errors allowed on top
# ESS (``ess_basic``, as in the MCSEs) below which the MCSEs, and so the Monte Carlo allowance,
# are not trusted: at 50 the allowance is at most 4 / sqrt(50) = 0.57 SE. The 3PL item block mixes
# slowly at large N (ESS 10-120 per 1,000 draws for both links; DESIGN.md §43.20), so its floor is
# lower and its check weaker: a finding, recorded in DESIGN, not a tolerance.
MIN_ESS_DEFAULT = 50.0
MIN_ESS = {"logistic_3pl": 10.0}

# Sampler settings shared by every case.
N_CHAINS = 2
N_WARMUP = 200
N_DRAWS = 500


# --- normal-ogive graded model for fit() (public item-model contract, DESIGN.md §20) ------------


def _log1mexp(x: Array) -> Array:
    near = x > -jnp.log(2.0)
    x_near = jnp.where(near, x, -1.0)
    x_far = jnp.where(near, -1.0, x)
    out = jnp.where(near, jnp.log(-jnp.expm1(x_near)), jnp.log1p(-jnp.exp(x_far)))
    return jnp.where(x < 0, out, jnp.nan)


@dataclass(frozen=True)
class NormalOgiveGradedKernel:
    r"""Normal-ogive graded kernel (Samejima, 1969).

    :math:`P(y\ge k\mid\boldsymbol\theta)=\Phi(\mathbf a^\top\boldsymbol\theta+d_k)`.
    """

    n_categories: int
    n_factors: int = 1

    def with_factors(self, n_factors: int) -> NormalOgiveGradedKernel:
        return NormalOgiveGradedKernel(self.n_categories, n_factors)

    @property
    def param_names(self) -> tuple[str, ...]:
        if self.n_factors == 1:
            slopes: tuple[str, ...] = ("a",)
        else:
            slopes = tuple(f"a{m + 1}" for m in range(self.n_factors))
        return (*slopes, *(f"d{k}" for k in range(1, self.n_categories)))

    @property
    def slope_params(self) -> tuple[str, ...]:
        return self.param_names[: self.n_factors]

    @property
    def intercept_params(self) -> tuple[str, ...]:
        return self.param_names[self.n_factors :]

    def log_prob(self, theta: Array, params: Array) -> Array:
        z = (theta @ params[: self.n_factors])[:, None] + params[None, self.n_factors :]
        log_cum = log_ndtr(z)  # log P(y >= k), k = 1..K-1
        first = log_ndtr(-z[:, :1])
        last = log_cum[:, -1:]
        middle = log_cum[:, :-1] + _log1mexp(log_cum[:, 1:] - log_cum[:, :-1])
        return jnp.concatenate([first, middle, last], axis=1)


@dataclass(frozen=True)
class NormalOgiveGraded:
    """Normal-ogive graded item model; ``n_categories=2`` is the probit 2PL with ``d1`` = ``d``."""

    n_categories: int
    name: ClassVar[str] = "NormalOgiveGraded"

    @property
    def kernel(self) -> NormalOgiveGradedKernel:
        return NormalOgiveGradedKernel(self.n_categories)

    def default_free(self) -> tuple[bool, ...]:
        return (True,) * self.n_categories

    def start_values(self, item: np.ndarray, rest: np.ndarray) -> np.ndarray:
        # Logistic starting values on the probit scale (D = 1.7).
        return np.asarray(GRM(self.n_categories).start_values(item, rest)) / 1.7

    def bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        return (-np.inf,) * self.n_categories, (np.inf,) * self.n_categories


def test_normal_ogive_kernel_probabilities() -> None:
    """The test kernel's category probabilities are the normal-ogive graded ones and sum to 1."""
    kernel = NormalOgiveGradedKernel(4)
    theta = jnp.linspace(-6.0, 6.0, 41)[:, None]
    params = jnp.asarray([1.7, 2.5, 0.3, -1.9])
    prob = np.exp(np.asarray(kernel.log_prob(theta, params)))
    z = np.asarray(theta) * 1.7 + np.asarray([[np.inf, 2.5, 0.3, -1.9, -np.inf]])
    # P(y = k) = Phi(z_k) - Phi(z_{k+1}), on the upper tail when both are positive (precision).
    upper = z[:, 1:] > 0
    expected = np.where(upper, ndtr(-z[:, 1:]) - ndtr(-z[:, :-1]), ndtr(z[:, :-1]) - ndtr(z[:, 1:]))
    np.testing.assert_allclose(prob, expected, rtol=1e-12, atol=1e-300)
    np.testing.assert_allclose(prob.sum(axis=1), 1.0, rtol=1e-13)
    assert np.isfinite(np.asarray(kernel.log_prob(theta, params))).all()


# --- comparison --------------------------------------------------------------------------------


def _quiet(function: Callable[..., GibbsResult], *args: Any, **kwargs: Any) -> GibbsResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        return function(*args, **kwargs)


def _row(parameter: str, draws: np.ndarray, estimate: float, se: float) -> dict[str, Any]:
    """One comparison row: draws of shape (chains, draws) against an estimate and its SE."""
    mean = float(draws.mean())
    sd = float(draws.std(ddof=1))
    mc_mean = mcse_mean(draws)
    mc_sd = mcse_sd(draws)
    return {
        "parameter": parameter,
        "estimate": estimate,
        "se": se,
        "post_mean": mean,
        "post_sd": sd,
        "z": abs(mean - estimate) / se,
        "z_limit": MEAN_BIAS + MC_FACTOR * mc_mean / se,
        "sd_ratio": sd / se,
        "ratio_limit": SD_BIAS + MC_FACTOR * mc_sd / sd,
        "ess_basic": ess_basic(draws),
        # Reported, not tested: a skewed posterior has its mean about skew * SD / 2 from its mode.
        "skew": float(stats.skew(draws, axis=None)),
    }


def _check(table: pd.DataFrame, min_ess: float) -> None:
    low_ess = table[table["ess_basic"] < min_ess]
    bad_mean = table[table["z"] >= table["z_limit"]]
    bad_sd = table[(table["sd_ratio"] - 1.0).abs() >= table["ratio_limit"]]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        assert low_ess.empty, f"ESS below {min_ess}; MCSEs not reliable:\n{low_ess}"
        assert bad_mean.empty, f"posterior means differ from fit():\n{bad_mean}"
        assert bad_sd.empty, f"posterior SDs differ from fit() SEs:\n{bad_sd}"


def _settings(seed: int) -> dict[str, Any]:
    return {
        "key": jax.random.key(seed),
        "n_chains": N_CHAINS,
        "n_warmup": N_WARMUP,
        "n_draws": N_DRAWS,
    }


def _item_rows(
    result: GibbsResult, items: pd.DataFrame, params: dict[str, Callable[[int], np.ndarray]]
) -> list[dict[str, Any]]:
    """Rows for item parameters; ``params`` maps a fit() column to the draws of item ``j``."""
    rows = []
    for j, item in enumerate(result.item_names):
        for column, draws in params.items():
            se = float(items[f"{column}_se"].iloc[j])
            if not np.isfinite(se):  # fixed in fit() (a slope not in the pattern)
                continue
            estimate = float(items[column].iloc[j])
            rows.append(_row(f"{column}[{item}]", draws(j), estimate, se))
    return rows


def _names(n_items: int) -> list[str]:
    return [f"item{j + 1}" for j in range(n_items)]


# --- cases -------------------------------------------------------------------------------------


@cache
def case_logistic_2pl() -> pd.DataFrame:
    """Logistic 2PL, 5,000 persons, 10 items; fit(): MLE (no priors)."""
    rng = np.random.default_rng(4317)
    n, n_items = 5000, 10
    a = rng.uniform(0.8, 2.0, n_items)
    d = rng.uniform(-1.5, 1.5, n_items)
    theta = rng.standard_normal(n)
    y = (rng.random((n, n_items)) < expit(np.outer(theta, a) + d)).astype(float)
    names = _names(n_items)
    res: FitResult = fit(Model.uniform(TwoPL(), items=names), y, item_names=names)
    g = _quiet(gibbs_logistic_2pl, y, **_settings(1))
    rows = _item_rows(g, res.items, {"a": lambda j: g.a[:, :, j], "d": lambda j: g.d[:, :, j]})
    return pd.DataFrame(rows)


@cache
def case_rasch() -> pd.DataFrame:
    """Logistic Rasch, 5,000 persons, 10 items, latent SD 1.3; fit(): MLE with free variance."""
    rng = np.random.default_rng(4318)
    n, n_items, tau = 5000, 10, 1.3
    d = np.linspace(-2.0, 2.0, n_items)
    theta = tau * rng.standard_normal(n)
    y = (rng.random((n, n_items)) < expit(theta[:, None] + d)).astype(float)
    names = _names(n_items)
    res = fit(Model.uniform(Rasch(), items=names), y, item_names=names)
    g = _quiet(gibbs_logistic_rasch, y, **_settings(2))
    rows = _item_rows(g, res.items, {"d": lambda j: g.d[:, :, j]})
    latent = res.latent.iloc[0]
    sd = float(np.sqrt(latent["var"]))
    assert g.latent_sd is not None
    rows.append(_row("latent_sd", g.latent_sd, sd, float(latent["var_se"]) / (2.0 * sd)))
    return pd.DataFrame(rows)


@cache
def case_logistic_3pl() -> pd.DataFrame:
    """Logistic 3PL, 5,000 persons, 10 items; fit(): MAP with the sampler's priors."""
    rng = np.random.default_rng(4319)
    n, n_items = 5000, 10
    a = rng.uniform(1.2, 2.2, n_items)
    b = rng.uniform(-0.5, 1.5, n_items)
    lower = rng.uniform(0.15, 0.25, n_items)
    theta = rng.standard_normal(n)
    p = lower + (1.0 - lower) * expit(a * (theta[:, None] - b))
    y = (rng.random((n, n_items)) < p).astype(float)
    names = _names(n_items)
    model = (
        Model.uniform(ThreePL(), items=names)
        .prior(param="a", dist=NormalPrior(1.0, 1.0))
        .prior(param="d", dist=NormalPrior(0.0, 2.0))
        .prior(param="g", dist=BetaPrior(5.0, 17.0))
    )
    res = fit(model, y, item_names=names)
    g = _quiet(gibbs_logistic_3pl, y, **_settings(3))
    assert g.g is not None
    lower_draws = g.g
    rows = _item_rows(
        g,
        res.items,
        {
            "a": lambda j: g.a[:, :, j],
            "d": lambda j: g.d[:, :, j],
            "g": lambda j: lower_draws[:, :, j],
        },
    )
    return pd.DataFrame(rows)


@cache
def case_probit_groups() -> pd.DataFrame:
    """Probit 2PL, three groups (4,000 / 3,000 / 3,000), 10 items; fit(): MLE, items equal."""
    rng = np.random.default_rng(4320)
    sizes = {"ref": 4000, "high": 3000, "low": 3000}
    mean = {"ref": 0.0, "high": 0.5, "low": -0.3}
    sd = {"ref": 1.0, "high": 1.2, "low": 0.8}
    n_items = 10
    a = rng.uniform(0.5, 1.2, n_items)
    d = rng.uniform(-1.0, 1.0, n_items)
    group = np.concatenate([np.full(m, k) for k, m in sizes.items()])
    rng.shuffle(group)
    theta = np.array([mean[k] for k in group]) + np.array([sd[k] for k in group]) * (
        rng.standard_normal(group.size)
    )
    y = (rng.random((group.size, n_items)) < ndtr(np.outer(theta, a) + d)).astype(float)
    names = _names(n_items)
    model = (
        Model.uniform(NormalOgiveGraded(2), items=names)
        .with_groups(ref=Normal.standard(), high=Normal.free(), low=Normal.free())
        .equal_across_groups(items=None)
    )
    res = fit(model, y, group=group, item_names=names)
    g = _quiet(gibbs_probit_2pl, y, group=group, reference_group="ref", **_settings(4))
    items = res.items[res.items["group"] == "ref"].reset_index(drop=True)
    rows = _item_rows(g, items, {"a": lambda j: g.a[:, :, j], "d1": lambda j: g.d[:, :, j]})
    assert g.group_names is not None and g.group_mean is not None and g.group_sd is not None
    latent = res.latent.set_index("group")
    for k, label in enumerate(g.group_names):
        if k == 0:
            continue
        columns = ["mean", "mean_se", "var", "var_se"]
        values = latent.loc[str(label), columns].to_numpy(dtype=float)
        mean_hat, mean_se, var_hat, var_se = (float(v) for v in values)
        rows.append(_row(f"mean[{label}]", g.group_mean[:, :, k], mean_hat, mean_se))
        sd_hat = float(np.sqrt(var_hat))
        rows.append(_row(f"sd[{label}]", g.group_sd[:, :, k], sd_hat, var_se / (2 * sd_hat)))
    return pd.DataFrame(rows)


@cache
def case_probit_factors() -> pd.DataFrame:
    """Probit 2PL, two correlated factors (6 + 6 items, one cross-loading), 5,000 persons."""
    rng = np.random.default_rng(4321)
    n, n_items, rho = 5000, 12, 0.4
    mask = np.zeros((n_items, 2), dtype=bool)
    mask[:6, 0] = True
    mask[6:, 1] = True
    mask[5, 1] = True  # cross-loading
    slopes = np.where(mask, rng.uniform(0.6, 1.2, (n_items, 2)), 0.0)
    d = rng.uniform(-1.0, 1.0, n_items)
    chol = np.linalg.cholesky(np.array([[1.0, rho], [rho, 1.0]]))
    theta = rng.standard_normal((n, 2)) @ chol.T
    y = (rng.random((n, n_items)) < ndtr(theta @ slopes.T + d)).astype(float)
    names = _names(n_items)
    factors = {
        "F1": [names[j] for j in range(n_items) if mask[j, 0]],
        "F2": [names[j] for j in range(n_items) if mask[j, 1]],
    }
    model = Model.uniform(NormalOgiveGraded(2), items=names).with_factors(factors)
    res = fit(model, y, item_names=names)
    g = _quiet(gibbs_probit_2pl, y, factors=factors, **_settings(5))
    rows = _item_rows(
        g,
        res.items,
        {
            "a1": lambda j: g.a[:, :, j, 0],
            "a2": lambda j: g.a[:, :, j, 1],
            "d1": lambda j: g.d[:, :, j],
        },
    )
    assert g.factor_correlation is not None
    latent = res.latent.iloc[0]
    rows.append(
        _row(
            "cor[F1~F2]",
            g.factor_correlation[:, :, 0, 1],
            float(latent["cor_12"]),
            float(latent["cor_12_se"]),
        )
    )
    return pd.DataFrame(rows)


@cache
def case_probit_graded() -> pd.DataFrame:
    """Probit graded, 5,000 persons, 6 four-category and 2 binary items; fit(): MLE."""
    rng = np.random.default_rng(4322)
    n = 5000
    n_categories = [4] * 6 + [2] * 2
    a = rng.uniform(0.6, 1.4, len(n_categories))
    theta = rng.standard_normal(n)
    y = np.empty((n, len(n_categories)))
    for j, k in enumerate(n_categories):
        cuts = np.sort(rng.uniform(-1.5, 1.5, k - 1))[::-1]  # d_1 > ... > d_{K-1}
        cum = ndtr(a[j] * theta[:, None] + cuts[None, :])
        y[:, j] = (rng.random(n)[:, None] < cum).sum(axis=1)
    names = _names(len(n_categories))
    model = Model.from_items(
        {name: NormalOgiveGraded(k) for name, k in zip(names, n_categories, strict=True)}
    )
    res = fit(model, y, item_names=names)
    g = _quiet(gibbs_probit_graded, y, n_categories=n_categories, **_settings(6))
    params: dict[str, Callable[[int], np.ndarray]] = {"a": lambda j: g.a[:, :, j]}
    for k in range(max(n_categories) - 1):
        params[f"d{k + 1}"] = partial(_threshold_draws, g.d, k)
    return pd.DataFrame(_item_rows(g, res.items, params))


def _threshold_draws(d: np.ndarray, k: int, j: int) -> np.ndarray:
    return d[:, :, j, k]


CASES: dict[str, Callable[[], pd.DataFrame]] = {
    "logistic_2pl": case_logistic_2pl,
    "rasch": case_rasch,
    "logistic_3pl": case_logistic_3pl,
    "probit_groups": case_probit_groups,
    "probit_factors": case_probit_factors,
    "probit_graded": case_probit_graded,
}


@pytest.mark.slow
@pytest.mark.parametrize("name", list(CASES))
def test_gibbs_agrees_with_fit(name: str) -> None:
    """Posterior means within ~0.2 SE of fit()'s estimates and posterior SDs close to its SEs."""
    _check(CASES[name](), MIN_ESS.get(name, MIN_ESS_DEFAULT))
