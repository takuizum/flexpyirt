r"""WAIC and PSIS-LOO from the marginal likelihood of a Gibbs run (DESIGN.md §54.7, V110).

``waic`` and ``psis_loo`` against the formulas written out directly and against ArviZ (an
independent implementation) on the ``log_likelihood`` group of ``to_inference_data``; and the
rough check of #400 on a simulated 2PL: the two criteria agree, their effective number of
parameters is that of the structural parameters, and they are of the size the MML fit implies.
"""

from __future__ import annotations

import sys
import warnings
from types import ModuleType
from typing import Any

import jax
import numpy as np
import pandas as pd
import pytest
from scipy import special

import flexpyirt as fp
from flexpyirt.errors import MissingDependencyError, SpecificationError
from flexpyirt.experimental import (
    ExperimentalWarning,
    GibbsPriors,
    GibbsResult,
    PsisLooResult,
    WaicResult,
    criteria,
    gibbs_logistic_2pl,
    psis_loo,
    waic,
)

N_CHAINS, N_DRAWS, N_OBS = 4, 300, 40
MATCHED_EFFICIENCY = 9.0 * N_CHAINS * N_DRAWS / 120.0**2
r"""A relative efficiency at which :math:`3\sqrt{S/r_\text{eff}}=120` is an integer, so that the
tail length does not depend on rounding it up (here; Vehtari et al., 2024; R ``loo``) or down
(ArviZ 1.x)."""


@pytest.fixture
def az() -> ModuleType:
    module: ModuleType = pytest.importorskip("arviz")
    return module


def _matrix(seed: int = 0, *, heavy: float = 0.3) -> np.ndarray:
    """A log-likelihood array with autocorrelation-free draws and tails of varying weight."""
    rng = np.random.default_rng(seed)
    center = rng.normal(-5.0, 1.0, size=N_OBS)
    shared = rng.normal(size=(N_CHAINS, N_DRAWS, 1)) * rng.uniform(0.05, 0.6, size=N_OBS)
    own = heavy * rng.standard_t(3, size=(N_CHAINS, N_DRAWS, N_OBS)) * rng.uniform(0, 1, N_OBS)
    out: np.ndarray = center + shared + own
    return out


def _tree(az: ModuleType, log_likelihood: np.ndarray) -> Any:
    """The array as ArviZ data with the dims of ``to_inference_data``."""
    import xarray as xr

    n_chains, n_draws, _ = log_likelihood.shape
    groups = {
        "posterior": xr.Dataset(
            {"x": (("chain", "draw"), np.random.default_rng(1).normal(size=(n_chains, n_draws)))}
        ),
        "log_likelihood": xr.Dataset({"responses": (("chain", "draw", "person"), log_likelihood)}),
    }
    if int(str(az.__version__).split(".")[0]) >= 1:
        return xr.DataTree.from_dict(groups)
    return az.InferenceData(**groups)


def _az_loo(az: ModuleType, data: Any, reff: float) -> tuple[float, float, float, np.ndarray]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = az.loo(data, pointwise=True, reff=reff)
    if hasattr(out, "elpd"):  # ArviZ 1.x
        return float(out.elpd), float(out.se), float(out.p), np.asarray(out.pareto_k)
    return float(out.elpd_loo), float(out.se), float(out.p_loo), np.asarray(out.pareto_k)


# ---- WAIC ---------------------------------------------------------------------------------------


def test_waic_equals_the_formulas() -> None:
    values = _matrix()
    out = waic(values)
    assert isinstance(out, WaicResult)
    draws = values.reshape(-1, N_OBS)
    lppd = np.array([np.log(np.mean(np.exp(draws[:, i]))) for i in range(N_OBS)])
    p = np.array([np.var(draws[:, i], ddof=1) for i in range(N_OBS)])
    np.testing.assert_allclose(out.elpd_pointwise, lppd - p, rtol=0, atol=1e-12)
    np.testing.assert_allclose(out.p_waic_pointwise, p, rtol=0, atol=1e-12)
    assert out.lppd == pytest.approx(lppd.sum(), abs=1e-10)
    assert out.p_waic == pytest.approx(p.sum(), abs=1e-10)
    assert out.elpd == pytest.approx((lppd - p).sum(), abs=1e-10)
    assert out.elpd_se == pytest.approx(np.sqrt(N_OBS * np.var(lppd - p, ddof=1)), abs=1e-10)
    assert out.waic == -2.0 * out.elpd and out.waic_se == 2.0 * out.elpd_se


def test_waic_equals_arviz(az: ModuleType) -> None:
    """ArviZ 0.x has ``az.waic``; ArviZ 1.x dropped it."""
    if not hasattr(az, "waic"):
        pytest.skip("this ArviZ has no waic()")
    values = _matrix()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference = az.waic(_tree(az, values), pointwise=True)
    out = waic(values)
    assert out.elpd == pytest.approx(float(reference.elpd_waic), abs=1e-8)
    assert out.p_waic == pytest.approx(float(reference.p_waic), abs=1e-8)
    assert out.elpd_se == pytest.approx(float(reference.se), abs=1e-8)


# ---- PSIS-LOO -----------------------------------------------------------------------------------


@pytest.mark.parametrize("heavy", [0.3, 3.0], ids=["light", "heavy"])
def test_psis_loo_equals_arviz(az: ModuleType, heavy: float) -> None:
    """Same estimator, independent code: elpd, p, SE and every Pareto k, also above 0.7."""
    values = _matrix(heavy=heavy)
    out = psis_loo(values, relative_efficiency=MATCHED_EFFICIENCY)
    elpd, se, p, pareto_k = _az_loo(az, _tree(az, values), MATCHED_EFFICIENCY)
    assert isinstance(out, PsisLooResult)
    assert out.elpd == pytest.approx(elpd, abs=1e-8)
    assert out.elpd_se == pytest.approx(se, abs=1e-8)
    assert out.p_loo == pytest.approx(p, abs=1e-8)
    np.testing.assert_allclose(out.pareto_k, pareto_k, rtol=0, atol=1e-6)
    if heavy > 1.0:
        assert np.mean(out.pareto_k > 0.7) > 0.5
    assert out.looic == -2.0 * out.elpd and out.looic_se == 2.0 * out.elpd_se
    assert out.p_loo == pytest.approx(out.lppd - out.elpd, abs=1e-12)
    assert out.lppd == pytest.approx(waic(values).lppd, abs=1e-12)


def test_generalized_pareto_fit_recovers_the_shape() -> None:
    """Exceedances drawn from a generalized Pareto distribution give back k and sigma."""
    rng = np.random.default_rng(0)
    for k, sigma in ((0.3, 2.0), (0.8, 0.5), (-0.2, 1.0)):
        uniform = rng.uniform(size=20000)
        sample = np.sort(sigma * np.expm1(-k * np.log1p(-uniform)) / k)
        k_hat, sigma_hat = criteria._generalized_pareto_fit(sample)
        assert k_hat == pytest.approx(k, abs=0.03)
        assert sigma_hat == pytest.approx(sigma, rel=0.05)
    quantiles = criteria._generalized_pareto_quantile(np.array([0.0, 0.5]), 0.0, 2.0)
    np.testing.assert_allclose(quantiles, [0.0, 2.0 * np.log(2.0)])


def test_relative_efficiency_per_person() -> None:
    values = _matrix()
    efficiency = criteria._relative_efficiency(values)
    assert efficiency.shape == (N_OBS,)
    assert np.all((efficiency > 0.0) & (efficiency <= 1.0))
    np.testing.assert_array_equal(criteria._relative_efficiency(values[:1]), 1.0)
    # Autocorrelated draws are less efficient than independent ones.
    rng = np.random.default_rng(2)
    noise = rng.normal(size=(N_CHAINS, N_DRAWS, 1))
    chain = np.empty_like(noise)
    chain[:, 0] = noise[:, 0]
    for t in range(1, N_DRAWS):
        chain[:, t] = 0.9 * chain[:, t - 1] + np.sqrt(1 - 0.81) * noise[:, t]
    assert criteria._relative_efficiency(0.3 * chain)[0] < 0.3
    # The default uses them; a number replaces them for every person.
    default = psis_loo(values)
    fixed = psis_loo(values, relative_efficiency=1.0)
    assert default.elpd == pytest.approx(fixed.elpd, abs=0.05)
    assert np.all(np.isfinite(default.pareto_k))


def test_constant_and_degenerate_columns() -> None:
    """A person without responses (log-likelihood 0 at every draw) contributes 0 with k = 0."""
    values = _matrix()
    values[:, :, 0] = 0.0
    out = psis_loo(values)
    assert out.elpd_pointwise[0] == pytest.approx(0.0, abs=1e-12) and out.pareto_k[0] == 0.0
    assert waic(values).elpd_pointwise[0] == pytest.approx(0.0, abs=1e-12)
    # Two distinct values: too few distinct tail draws to fit, so no smoothing and k = inf.
    few = np.zeros((1, 40, 1))
    few[0, :3, 0] = -1.0
    out = psis_loo(few)
    assert out.pareto_k[0] == np.inf
    harmonic = -special.logsumexp(-few[0, :, 0]) + np.log(40)
    assert out.elpd == pytest.approx(harmonic, abs=1e-12)


def test_criteria_errors() -> None:
    values = _matrix()
    for function in (waic, psis_loo):
        with pytest.raises(SpecificationError, match="shape"):
            function(values[0])
        with pytest.raises(SpecificationError, match="two draws"):
            function(values[:1, :1])
        with pytest.raises(SpecificationError, match="finite"):
            function(np.where(values < -9.0, -np.inf, np.where(values > -3.0, np.nan, values)))
    for bad in (0.0, 1.5, -0.2, True):
        with pytest.raises(SpecificationError, match="relative_efficiency"):
            psis_loo(values, relative_efficiency=bad)


# ---- the log_likelihood group of to_inference_data ----------------------------------------------


def _small_result(rng: np.random.Generator, n_persons: int = 30) -> tuple[GibbsResult, np.ndarray]:
    result = GibbsResult(
        item_names=tuple(f"item{j + 1}" for j in range(4)),
        a=rng.uniform(0.6, 1.6, size=(2, 5, 4)),
        d=rng.normal(0.0, 0.7, size=(2, 5, 4)),
        theta_mean=np.zeros(n_persons),
        theta_sd=np.ones(n_persons),
        theta=None,
        scale_acceptance=np.zeros(2),
        item_acceptance=np.zeros(2),
        priors=GibbsPriors(),
        settings={"model": "2pl", "link": "logit"},
    )
    y = rng.integers(0, 2, size=(n_persons, 4)).astype(float)
    y[rng.uniform(size=y.shape) < 0.1] = np.nan
    return result, y


def test_inference_data_has_the_log_likelihood_group(az: ModuleType) -> None:
    result, y = _small_result(np.random.default_rng(0))
    plain = result.to_inference_data()
    assert "log_likelihood" not in (
        plain.children if hasattr(plain, "children") else plain.groups()
    )
    data = result.to_inference_data(y)
    group = data["log_likelihood"]
    variable = group["responses"]
    assert variable.dims == ("chain", "draw", "person")
    np.testing.assert_array_equal(variable.values, result.person_loglik(y))
    np.testing.assert_array_equal(variable["person"].values, np.arange(30))
    # Other persons than those of the run, and the arguments of person_loglik.
    fewer = result.to_inference_data(y[:7], quadrature=fp.Quadrature.equispaced(41), batch_size=3)
    np.testing.assert_array_equal(
        fewer["log_likelihood"]["responses"].values,
        result.person_loglik(y[:7], quadrature=fp.Quadrature.equispaced(41)),
    )
    for kwargs in (
        {"group": np.zeros(30)},
        {"quadrature": fp.Quadrature.default()},
        {"batch_size": 2},
    ):
        with pytest.raises(SpecificationError, match="with data only"):
            result.to_inference_data(**kwargs)


def test_log_likelihood_group_needs_arviz(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without ArviZ the error comes before the matrix is computed."""
    result, y = _small_result(np.random.default_rng(0))
    monkeypatch.setitem(sys.modules, "arviz", None)
    called = []
    monkeypatch.setattr(GibbsResult, "person_loglik", lambda *a, **k: called.append(1))
    with pytest.raises(MissingDependencyError, match="arviz"):
        result.to_inference_data(y)
    assert not called


# ---- the rough check of #400 on a simulated 2PL (slow) ------------------------------------------

N_PERSONS, N_ITEMS = 500, 10


@pytest.fixture(scope="module")
def simulated() -> tuple[np.ndarray, GibbsResult, fp.FitResult]:
    rng = np.random.default_rng(3)
    theta = rng.normal(size=(N_PERSONS, 1))
    prob = special.expit(theta * rng.uniform(0.8, 1.8, N_ITEMS) + rng.normal(0, 0.8, N_ITEMS))
    y = (rng.uniform(size=prob.shape) < prob).astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        result = gibbs_logistic_2pl(
            y, key=jax.random.key(0), n_chains=4, n_warmup=300, n_draws=300, progress=False
        )
    names = list(result.item_names)
    fit = fp.fit(fp.Model.uniform(fp.TwoPL(), items=names), pd.DataFrame(y, columns=names))
    return y, result, fit


@pytest.mark.slow
def test_posterior_mean_reproduces_the_mml_loglik(
    simulated: tuple[np.ndarray, GibbsResult, fp.FitResult],
) -> None:
    r"""At the posterior mean the sum over persons is close to the maximized log-likelihood.

    With weak priors the posterior mean is near the MML estimate, where the log-likelihood is flat
    to first order: the two differ by much less than 1. Over the draws the sum is lower by about
    half the number of parameters on average (:math:`k/2=10`), with SD about :math:`\sqrt{k/2}`.
    """
    y, result, fit = simulated
    at_mean = GibbsResult(
        **{
            **{f: getattr(result, f) for f in result.__dataclass_fields__},
            "a": result.a.mean(axis=(0, 1))[None, None],
            "d": result.d.mean(axis=(0, 1))[None, None],
        }
    )
    per_person = at_mean.person_loglik(y)[0, 0]
    assert per_person.sum() == pytest.approx(fit.loglik, abs=1.0)
    assert per_person.sum() <= fit.loglik + 1e-6  # the MML estimate is the maximum
    expected = fit.person_loglik(pd.DataFrame(y, columns=list(result.item_names)))
    np.testing.assert_allclose(per_person, expected, rtol=0, atol=0.05)
    sums = result.person_loglik(y).sum(axis=2)
    assert np.all(sums <= fit.loglik + 1e-6)
    assert sums.mean() == pytest.approx(fit.loglik - fit.n_params / 2.0, abs=3.0)
    assert 1.5 < sums.std() < 6.0


@pytest.mark.slow
def test_waic_and_loo_have_the_size_the_mml_fit_implies(
    simulated: tuple[np.ndarray, GibbsResult, fp.FitResult], az: ModuleType
) -> None:
    y, result, fit = simulated
    log_likelihood = result.person_loglik(y)
    by_waic, by_loo = waic(log_likelihood), psis_loo(log_likelihood)
    # The two estimate the same quantity.
    assert by_waic.elpd == pytest.approx(by_loo.elpd, abs=1.0)
    assert by_loo.elpd <= by_waic.elpd + 1e-8
    assert by_waic.elpd_se == pytest.approx(by_loo.elpd_se, rel=0.01)
    # The effective number of parameters is that of the item parameters (20), not of the persons.
    n_params = fit.n_params
    assert n_params == 2 * N_ITEMS
    for p in (by_waic.p_waic, by_loo.p_loo):
        assert 0.6 * n_params < p < 1.4 * n_params
    # lppd is near the maximized log-likelihood and elpd near loglik - k, as -AIC / 2.
    assert by_waic.lppd == pytest.approx(fit.loglik, abs=3.0)
    assert by_loo.elpd == pytest.approx(-fit.aic / 2.0, abs=0.4 * n_params)
    assert by_waic.waic == pytest.approx(fit.aic, abs=0.8 * n_params)
    assert by_loo.elpd_se < 0.05 * abs(by_loo.elpd)
    # Marginal likelihood: every person is predicted reliably.
    assert np.mean(by_loo.pareto_k < 0.7) >= 0.95
    assert by_loo.pareto_k.max() < 1.0

    # ArviZ on the InferenceData: it runs, agrees, and gives the same diagnosis.
    data = result.to_inference_data(y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from_arviz = az.loo(data, pointwise=True)
    elpd = float(from_arviz.elpd if hasattr(from_arviz, "elpd") else from_arviz.elpd_loo)
    assert elpd == pytest.approx(by_loo.elpd, abs=0.05)
    assert np.mean(np.asarray(from_arviz.pareto_k) < 0.7) >= 0.95
    n_draws = result.n_chains * result.n_draws
    matched = 9.0 * n_draws / 120.0**2
    elpd, se, p, pareto_k = _az_loo(az, data, matched)
    same = psis_loo(log_likelihood, relative_efficiency=matched)
    assert same.elpd == pytest.approx(elpd, abs=1e-8)
    assert same.elpd_se == pytest.approx(se, abs=1e-8)
    assert same.p_loo == pytest.approx(p, abs=1e-8)
    np.testing.assert_allclose(same.pareto_k, pareto_k, rtol=0, atol=1e-6)


@pytest.mark.slow
def test_the_criteria_prefer_the_true_model(
    simulated: tuple[np.ndarray, GibbsResult, fp.FitResult],
) -> None:
    """A misspecified structure (every slope fixed at 1, as a draw) predicts worse."""
    y, result, _ = simulated
    log_likelihood = result.person_loglik(y)
    restricted = GibbsResult(
        **{
            **{f: getattr(result, f) for f in result.__dataclass_fields__},
            "a": np.ones_like(result.a),
        }
    )
    worse = restricted.person_loglik(y)
    assert psis_loo(worse).elpd < psis_loo(log_likelihood).elpd - 5.0
    assert waic(worse).elpd < waic(log_likelihood).elpd - 5.0
