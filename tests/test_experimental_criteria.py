r"""Criteria from the marginal likelihood of a Gibbs run (DESIGN.md §54.7, §54.9; V110, V111).

``waic`` and ``psis_loo`` against the formulas written out directly and against ArviZ (an
independent implementation) on the ``log_likelihood`` group of ``to_inference_data``; and the
rough check of #400 on a simulated 2PL: the two criteria agree, their effective number of
parameters is that of the structural parameters, and they are of the size the MML fit implies.

Stage 3a (V111): the marginal DIC against the formulas computed directly and against the R
package bleval on the same draws (``tests/reference/bleval/v111_dic.json``), the differences of
elpd and the model weights against ArviZ's ``compare``, and the threshold of the Pareto k against
ArviZ's.
"""

from __future__ import annotations

import json
import re
import sys
import warnings
from functools import cache
from types import ModuleType
from typing import Any

import jax
import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

import flexpyirt as fp
from flexpyirt.errors import FlexpyirtWarning, MissingDependencyError, SpecificationError
from flexpyirt.experimental import (
    DicResult,
    ExperimentalWarning,
    GibbsPriors,
    GibbsResult,
    PsisLooResult,
    WaicResult,
    compare_elpd,
    criteria,
    dic,
    gibbs_logistic_2pl,
    pareto_k_threshold,
    pseudo_bma_plus_weights,
    psis_loo,
    stacking_weights,
    waic,
)
from tests._reference import BLEVAL_REFERENCE_DIR

N_CHAINS, N_DRAWS, N_OBS = 4, 300, 40
MATCHED_EFFICIENCY = 9.0 * N_CHAINS * N_DRAWS / 120.0**2
r"""A relative efficiency at which :math:`3\sqrt{S/r_\text{eff}}=120` is an integer, so that the
tail length does not depend on rounding it up (here, as R ``loo``) or down (ArviZ 1.x)."""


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


# ---- stage 3a: the threshold of the Pareto k (V111) ----------------------------------------------


def test_pareto_k_threshold_is_the_formula_and_arviz(az: ModuleType) -> None:
    """min(1 - 1 / log10(S), 0.7) of Vehtari et al. (2024); ArviZ 1.x reports it as ``good_k``."""
    for n_draws, expected in ((100, 0.5), (1000, 2.0 / 3.0), (10000, 0.7), (4000, 0.7)):
        assert pareto_k_threshold(n_draws) == pytest.approx(expected, abs=1e-15)
    assert pareto_k_threshold(2200) == pytest.approx(0.7, abs=1e-3)
    assert pareto_k_threshold(2100) < 0.7 == pareto_k_threshold(2200)
    for bad in (1, 0, 2.5, True):
        with pytest.raises(SpecificationError, match="n_draws"):
            pareto_k_threshold(bad)  # type: ignore[arg-type]
    for n_chains, n_draws in ((4, 300), (2, 60)):
        values = _matrix(heavy=3.0)[:n_chains, :n_draws]
        out = psis_loo(values, relative_efficiency=1.0)
        direct = min(1.0 - 1.0 / np.log10(n_chains * n_draws), 0.7)
        assert out.pareto_k_threshold == pytest.approx(direct, abs=1e-15)
        assert out.n_high_pareto_k == int(np.sum(out.pareto_k > direct)) > 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reference = az.loo(_tree(az, values), pointwise=True, reff=1.0)
        if hasattr(reference, "good_k"):  # ArviZ 1.x
            assert out.pareto_k_threshold == pytest.approx(float(reference.good_k), abs=1e-12)


def test_psis_loo_does_not_warn_for_high_pareto_k() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = psis_loo(_matrix(heavy=3.0), relative_efficiency=1.0)
    assert out.n_high_pareto_k > 0


# ---- stage 3a: the marginal DIC (V111) ----------------------------------------------------------


def test_dic_equals_the_formulas() -> None:
    """Dbar, p_V = 2 Var(l_s), p_D = Dbar - D(mean) and DIC = D(mean) + 2p, draw by draw."""
    values = _matrix()
    at_mean = values.mean(axis=(0, 1)) + 0.02
    deviances = [
        -2.0 * sum(values[chain, draw, person] for person in range(N_OBS))
        for chain in range(N_CHAINS)
        for draw in range(N_DRAWS)
    ]
    n_draws = len(deviances)
    mean_deviance = sum(deviances) / n_draws
    p_v = 0.5 * sum((deviance - mean_deviance) ** 2 for deviance in deviances) / (n_draws - 1)
    deviance_at_mean = -2.0 * sum(at_mean)

    without = dic(values)
    assert isinstance(without, DicResult)
    assert without.mean_deviance == pytest.approx(mean_deviance, abs=1e-9)
    assert without.p_v == pytest.approx(p_v, abs=1e-9)
    # Both DIC are D(mean) + 2p: without the plug-in point there is none.
    assert without.deviance_at_mean is None and without.p_d is None
    assert without.dic_d is None and without.dic_v is None

    out = dic(values, log_likelihood_at_mean=at_mean)
    assert (out.mean_deviance, out.p_v) == (without.mean_deviance, without.p_v)
    assert out.p_d is not None and out.dic_d is not None and out.dic_v is not None
    assert out.deviance_at_mean == pytest.approx(deviance_at_mean, abs=1e-9)
    assert out.p_d == pytest.approx(mean_deviance - deviance_at_mean, abs=1e-9)
    assert out.dic_d == pytest.approx(2.0 * mean_deviance - deviance_at_mean, abs=1e-9)
    assert out.dic_d == pytest.approx(deviance_at_mean + 2.0 * out.p_d, abs=1e-9)
    assert out.dic_v == pytest.approx(deviance_at_mean + 2.0 * p_v, abs=1e-9)
    # Not the R2jags form Dbar + p_V, which is smaller by p_V - p_D.
    assert (mean_deviance + p_v) - out.dic_v == pytest.approx(out.p_d - p_v, abs=1e-9)
    assert abs(out.p_d - p_v) > 0.5
    assert out.p_d > 0.0


def test_dic_reports_a_negative_p_d_and_warns() -> None:
    values = _matrix()
    at_mean = values.mean(axis=(0, 1)) - 0.5  # a plug-in point worse than the average draw
    with pytest.warns(FlexpyirtWarning, match="p_D is negative") as caught:
        out = dic(values, log_likelihood_at_mean=at_mean)
    assert [w.filename for w in caught] == [__file__]
    assert out.p_d is not None
    assert out.p_d == pytest.approx(-2.0 * 0.5 * N_OBS, abs=1e-9)
    assert out.dic_d == pytest.approx(out.mean_deviance + out.p_d, abs=1e-12)
    assert out.p_v > 0.0
    assert out.deviance_at_mean is not None and out.dic_v is not None
    assert out.dic_v == pytest.approx(out.deviance_at_mean + 2.0 * out.p_v, abs=1e-12)


def test_dic_errors() -> None:
    values = _matrix()
    with pytest.raises(SpecificationError, match="shape"):
        dic(values[0])
    with pytest.raises(SpecificationError, match="finite"):
        dic(np.where(values < -9.0, -np.inf, values))
    for bad in (np.zeros(N_OBS - 1), np.zeros((1, N_OBS)), np.full(N_OBS, np.nan), 0.0):
        with pytest.raises(SpecificationError, match="log_likelihood_at_mean"):
            dic(values, log_likelihood_at_mean=bad)


def _logistic_2pl_quadrature(
    y: np.ndarray, a: np.ndarray, d: np.ndarray, latent_sd: float = 1.0
) -> np.ndarray:
    """Log marginal likelihood of each row on 61 equispaced points of [-6, 6], in NumPy."""
    grid = np.linspace(-6.0, 6.0, 61)
    weights = stats.norm.pdf(grid, scale=latent_sd)
    weights = weights / weights.sum()
    prob = special.expit(grid[:, None] * a[None, :] + d[None, :])  # (Q, J)
    out = np.empty(y.shape[0])
    for person, row in enumerate(y):
        seen = ~np.isnan(row)
        likelihood = np.prod(np.where(row[seen] == 1.0, prob[:, seen], 1.0 - prob[:, seen]), axis=1)
        out[person] = np.log(np.sum(weights * likelihood))
    return out


def test_person_loglik_at_mean_is_the_likelihood_at_the_mean_of_the_draws() -> None:
    result, y = _small_result(np.random.default_rng(0))
    a_mean = np.array([result.a[:, :, j].mean() for j in range(4)])
    d_mean = np.array([result.d[:, :, j].mean() for j in range(4)])
    expected = _logistic_2pl_quadrature(y, a_mean, d_mean)
    at_mean = result.person_loglik_at_mean(y)
    assert at_mean.shape == (30,)
    np.testing.assert_allclose(at_mean, expected, rtol=0, atol=1e-10)
    # It is not the mean of the log-likelihoods of the draws.
    assert np.max(np.abs(at_mean - result.person_loglik(y).mean(axis=(0, 1)))) > 1e-3
    # Another grid, as person_loglik.
    fine = result.person_loglik_at_mean(y, quadrature=fp.Quadrature.equispaced(201))
    assert 0.0 < np.max(np.abs(fine - at_mean)) < 1e-6

    # Rasch: the latent SD is averaged on the SD scale, the slopes are the constant 1.
    rng = np.random.default_rng(1)
    fields = {f: getattr(result, f) for f in result.__dataclass_fields__}
    rasch = GibbsResult(
        **{
            **fields,
            "a": np.ones_like(result.a),
            "latent_sd": rng.uniform(0.7, 1.3, size=(2, 5)),
            "settings": {"model": "rasch", "link": "logit"},
        }
    )
    assert rasch.latent_sd is not None
    expected = _logistic_2pl_quadrature(y, np.ones(4), d_mean, float(rasch.latent_sd.mean()))
    np.testing.assert_allclose(rasch.person_loglik_at_mean(y), expected, rtol=0, atol=1e-10)
    by_variance = _logistic_2pl_quadrature(
        y, np.ones(4), d_mean, float(np.sqrt((rasch.latent_sd**2).mean()))
    )
    assert np.max(np.abs(by_variance - expected)) > 1e-4  # the scale of the mean matters


def test_person_loglik_at_mean_refuses_an_exploratory_model() -> None:
    result, y = _small_result(np.random.default_rng(0))
    exploratory = GibbsResult(
        **{
            **{f: getattr(result, f) for f in result.__dataclass_fields__},
            "loadings": np.zeros((2, 5, 4, 1)),
        }
    )
    with pytest.raises(SpecificationError, match="exploratory"):
        exploratory.person_loglik_at_mean(y)


# ---- stage 3a: the marginal DIC against bleval on the same draws (V111) -------------------------

BLEVAL_CASES = ("logistic_2pl", "rasch")
CONVERGED_GRID = fp.Quadrature.equispaced(401, bounds=(-10.0, 10.0))
"""A grid on which the equispaced rule has converged (201 points on [-8, 8] give the same)."""

TOL_BLEVAL_CONVERGED = 1e-10
r"""Per person and draw, both rules converged: bleval's adaptive Gauss–Hermite rule with 81 nodes
and :data:`CONVERGED_GRID`. Only rounding is left (measured :math:`8\times10^{-12}`). bleval's 41
nodes are not enough for this: they differ from its 81 by :math:`2.6\times10^{-8}` (2PL)."""

TOL_BLEVAL_DEFAULT_GRID = {"logistic_2pl": 1e-7, "rasch": 5e-4}
r"""Per person and draw on the default grid (61 points on [-6, 6]). 2PL: the error of the default
grid of V110 (d) (measured :math:`5.5\times10^{-8}`). Rasch: the grid is not scaled by the latent
SD, whose draws reach 1.39 here, so it ends at 4.3 SDs and the error is one of truncation
(measured :math:`1.6\times10^{-4}`; the test shows that more points on [-6, 6] do not reduce it)."""


@cache
def _bleval_reference() -> dict[str, Any]:
    raw: dict[str, Any] = json.loads((BLEVAL_REFERENCE_DIR / "v111_dic.json").read_text())
    meta = raw["meta"]
    assert re.fullmatch(r"[0-9a-f]{40}", meta["bleval_sha"]), meta["bleval_sha"]
    for key in ("r_version", "bleval_version", "rstan_version", "stan_version"):
        assert meta[key], key
    return raw


def _bleval_case(name: str) -> tuple[dict[str, Any], GibbsResult, np.ndarray]:
    """Return the reference of one case, Stan's draws as a :class:`GibbsResult`, and the data."""
    case: dict[str, Any] = _bleval_reference()["cases"][name]
    n_chains, n_draws = case["n_chains"], case["n_draws"]
    y = np.asarray(case["y"], dtype=float)
    n_persons, n_items = y.shape
    samples = np.asarray(case["samples"], dtype=float)  # (chains * draws, columns), chain 1 first
    columns = {
        column: samples[:, index].reshape(n_chains, n_draws)
        for index, column in enumerate(case["parameters"])
    }

    def items(prefix: str) -> np.ndarray:
        return np.stack([columns[f"{prefix}[{j + 1}]"] for j in range(n_items)], axis=-1)

    d = items("d")
    rasch = name == "rasch"
    result = GibbsResult(
        item_names=tuple(f"item{j + 1}" for j in range(n_items)),
        a=np.ones_like(d) if rasch else items("a"),
        d=d,
        theta_mean=np.zeros(n_persons),
        theta_sd=np.ones(n_persons),
        theta=None,
        scale_acceptance=np.zeros(n_chains),
        item_acceptance=np.zeros(n_chains),
        priors=GibbsPriors(),
        settings={"model": "rasch" if rasch else "2pl", "link": "logit"},
        latent_sd=columns["sigma"] if rasch else None,
    )
    return case, result, y


def _bleval_matrix(case: dict[str, Any]) -> np.ndarray:
    point = np.asarray(case["fine"]["log_marglik_point"], dtype=float)
    return point.reshape(case["n_chains"], case["n_draws"], -1)


def _bleval_deviance_at_mean(run: dict[str, Any]) -> float:
    """bleval does not return it: ``elpd_dic`` is the plug-in log-likelihood minus ``p_dic``."""
    version_1 = run["p_dic_version_1"]
    return float(-2.0 * (version_1["elpd_dic"] + version_1["p_dic"]))


@pytest.mark.parametrize("name", BLEVAL_CASES)
def test_dic_equals_bleval_calc_ic_on_its_own_matrix(name: str) -> None:
    r"""`dic()` on bleval's matrix and plug-in vector gives `calc_IC`'s numbers (formulas only).

    bleval: :math:`p=2(\hat\ell-\bar\ell)` (``p_dic_version = 1``) or
    :math:`2\operatorname{Var}_s(\ell_s)` (2), and
    :math:`\mathrm{DIC}=-2(\hat\ell-p)=D(\bar{\boldsymbol\eta})+2p` for both. With :math:`p_D`
    that is :math:`\bar D+p_D`, this package's ``dic_d``; with :math:`p_V` it is ``dic_v``
    (since 2026-12-31). It is **not** :math:`\bar D+p_V`, the form of R2jags, which is smaller
    by :math:`p_V-p_D` (6.2 and 0.75 here).
    """
    case, _, _ = _bleval_case(name)
    fine = case["fine"]
    out = dic(_bleval_matrix(case), log_likelihood_at_mean=fine["log_marglik_postmean"])
    assert out.p_d is not None and out.dic_d is not None and out.deviance_at_mean is not None
    assert out.dic_v is not None
    version_1, version_2 = fine["p_dic_version_1"], fine["p_dic_version_2"]
    assert out.p_d == pytest.approx(version_1["p_dic"], abs=1e-9)
    assert out.dic_d == pytest.approx(version_1["dic"], abs=1e-9)
    assert out.deviance_at_mean == pytest.approx(_bleval_deviance_at_mean(fine), abs=1e-9)
    assert out.p_v == pytest.approx(version_2["p_dic"], abs=1e-9)
    assert out.dic_v == pytest.approx(version_2["dic"], abs=1e-9)
    # The two definitions are told apart: Dbar + p_V is off by p_V - p_D.
    assert version_2["dic"] - (out.mean_deviance + out.p_v) == pytest.approx(
        out.p_v - out.p_d, abs=1e-9
    )
    assert abs(out.p_v - out.p_d) > 0.5


@pytest.mark.parametrize("name", BLEVAL_CASES)
def test_person_loglik_of_external_draws_equals_bleval(name: str) -> None:
    """The matrix and the plug-in vector of this package on Stan's draws against bleval's."""
    case, result, y = _bleval_case(name)
    expected = _bleval_matrix(case)
    expected_at_mean = np.asarray(case["fine"]["log_marglik_postmean"])

    def errors(quadrature: fp.Quadrature | None) -> tuple[float, float]:
        matrix = result.person_loglik(y, quadrature=quadrature)
        at_mean = result.person_loglik_at_mean(y, quadrature=quadrature)
        assert matrix.shape == expected.shape and at_mean.shape == expected_at_mean.shape
        return (
            float(np.max(np.abs(matrix - expected))),
            float(np.max(np.abs(at_mean - expected_at_mean))),
        )

    assert max(errors(CONVERGED_GRID)) < TOL_BLEVAL_CONVERGED
    default = max(errors(None))
    assert default < TOL_BLEVAL_DEFAULT_GRID[name]
    if name == "rasch":
        # Truncation, not resolution: twice the points on [-6, 6] leave the error as it is.
        assert default > 1e-5
        assert max(errors(fp.Quadrature.equispaced(121))) > 0.5 * default

    # The plug-in point is the mean of the columns that bleval averages (the SD, not the
    # variance, for the Rasch model).
    means = case["samples_mean"]
    for j in range(y.shape[1]):
        assert result.d[:, :, j].mean() == pytest.approx(means[f"d[{j + 1}]"], abs=1e-12)
        if name != "rasch":
            assert result.a[:, :, j].mean() == pytest.approx(means[f"a[{j + 1}]"], abs=1e-12)
    if result.latent_sd is not None:
        assert result.latent_sd.mean() == pytest.approx(means["sigma"], abs=1e-12)


@pytest.mark.parametrize("name", BLEVAL_CASES)
@pytest.mark.parametrize("grid", ["converged", "default"])
def test_dic_of_external_draws_equals_bleval(name: str, grid: str) -> None:
    r"""End to end: this package's quadrature and `dic()` against `log_marglik` and `calc_IC`.

    The tolerances follow from the quadrature error alone. With :math:`e_s` the largest
    difference of the two packages in :math:`\ell_s` and :math:`\hat e` that in
    :math:`\hat\ell=\ell(\bar{\boldsymbol\eta})`: :math:`|\Delta D(\bar{\boldsymbol\eta})|\le
    2\hat e`, :math:`|\Delta p_D|\le2(e_s+\hat e)`, :math:`|\Delta\mathrm{DIC}|\le4e_s+2\hat e`
    for ``dic_d``, and, since :math:`\operatorname{Var}(\ell+\delta)-\operatorname{Var}(\ell)=
    2\operatorname{Cov}(\ell,\delta)+\operatorname{Var}(\delta)`,
    :math:`|\Delta p_V|\le2(2\,\mathrm{sd}(\ell_s)\,e+e^2)` with :math:`e=e_s\sqrt{S/(S-1)}`;
    for ``dic_v`` :math:`=D(\bar{\boldsymbol\eta})+2p_V` the bound is :math:`2\hat e` plus twice
    that of :math:`p_V`.
    :math:`e_s` and :math:`\hat e` are at most the number of persons times the tolerance of a
    person.
    """
    case, result, y = _bleval_case(name)
    n_persons = y.shape[0]
    quadrature = CONVERGED_GRID if grid == "converged" else None
    per_person = TOL_BLEVAL_CONVERGED if grid == "converged" else TOL_BLEVAL_DEFAULT_GRID[name]
    fine = case["fine"]
    version_1, version_2 = fine["p_dic_version_1"], fine["p_dic_version_2"]

    matrix = result.person_loglik(y, quadrature=quadrature)
    at_mean = result.person_loglik_at_mean(y, quadrature=quadrature)
    totals = matrix.sum(axis=2).ravel()
    expected_totals = _bleval_matrix(case).sum(axis=2).ravel()
    error_draw = float(np.max(np.abs(totals - expected_totals)))
    error_mean = float(abs(at_mean.sum() - np.sum(fine["log_marglik_postmean"])))
    assert error_draw < n_persons * per_person and error_mean < n_persons * per_person
    floor = 1e-9  # rounding of sums of the size of 1,000

    out = dic(matrix, log_likelihood_at_mean=at_mean)
    assert out.p_d is not None and out.dic_d is not None and out.deviance_at_mean is not None
    assert out.dic_v is not None
    assert abs(out.deviance_at_mean - _bleval_deviance_at_mean(fine)) <= 2.0 * error_mean + floor
    assert abs(out.p_d - version_1["p_dic"]) <= 2.0 * (error_draw + error_mean) + floor
    assert abs(out.dic_d - version_1["dic"]) <= 4.0 * error_draw + 2.0 * error_mean + floor
    n_draws = totals.size
    spread = error_draw * np.sqrt(n_draws / (n_draws - 1))
    bound_p_v = 2.0 * (2.0 * np.std(expected_totals, ddof=1) * spread + spread**2)
    assert abs(out.p_v - version_2["p_dic"]) <= bound_p_v + floor
    assert abs(out.dic_v - version_2["dic"]) <= 2.0 * error_mean + 2.0 * bound_p_v + floor

    if grid == "converged":
        # bleval with the 9 nodes of its vignette is within its own distance from 81 nodes.
        coarse = case["coarse"]
        coarse_totals = np.asarray(coarse["log_marglik_per_draw"])
        coarse_at_mean = float(np.sum(coarse["log_marglik_postmean"]))
        assert coarse["p_dic_version_1"]["p_dic"] == pytest.approx(
            2.0 * (coarse_at_mean - coarse_totals.mean()), abs=1e-9
        )
        slack = 2.0 * (
            coarse["max_abs_difference_per_draw"]
            + n_persons * coarse["max_abs_difference_postmean"]
        )
        assert abs(out.p_d - coarse["p_dic_version_1"]["p_dic"]) <= slack + floor
        assert slack < 0.05  # measured 0.030 (2PL) and 0.027 (Rasch)


# ---- stage 3a: differences of elpd and model weights (V111) -------------------------------------

N_COMPARED = 150


def _three_models() -> dict[str, np.ndarray]:
    """Log-likelihood arrays of three models on the same persons, close in elpd."""
    rng = np.random.default_rng(5)
    base = np.linspace(-7.0, -3.0, N_COMPARED)
    return {
        name: base
        + shift * rng.normal(size=N_COMPARED)
        + 0.2 * rng.normal(size=(N_CHAINS, N_DRAWS, N_COMPARED))
        for name, shift in (("first", 0.0), ("second", 0.3), ("third", 0.6))
    }


def _az_compare(az: ModuleType, matrices: dict[str, np.ndarray], method: str) -> pd.DataFrame:
    if int(str(az.__version__).split(".")[0]) < 1:
        pytest.skip("the comparison is checked against compare() of ArviZ 1.x")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loos = {
            name: az.loo(_tree(az, values), pointwise=True, reff=MATCHED_EFFICIENCY)
            for name, values in matrices.items()
        }
        table: pd.DataFrame = az.compare(loos, method=method, round_to="none")
    return table


def _cell(table: pd.DataFrame, model: str, column: str) -> float:
    return float(table[column].to_numpy()[list(table.index).index(model)])


def _stacking_log_score(pointwise: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(np.log(np.exp(pointwise).T @ weights)))


def test_compare_elpd_equals_arviz(az: ModuleType) -> None:
    """Differences, their SE and the stacking weights against ``compare`` of ArviZ."""
    matrices = _three_models()
    results = {
        name: psis_loo(values, relative_efficiency=MATCHED_EFFICIENCY)
        for name, values in matrices.items()
    }
    table = compare_elpd(results)
    reference = _az_compare(az, matrices, "stacking")
    assert list(table.index) == list(reference.index) and table.index.name == "model"
    assert list(table.columns) == [
        "elpd",
        "elpd_se",
        "p",
        "elpd_difference",
        "elpd_difference_se",
        "stacking_weight",
        "pseudo_bma_plus_weight",
        "n_high_pareto_k",
    ]
    for column, arviz_column in (("elpd", "elpd"), ("elpd_se", "se"), ("p", "p")):
        np.testing.assert_allclose(table[column], reference[arviz_column], rtol=0, atol=1e-8)
    np.testing.assert_allclose(table["elpd_difference"], reference["elpd_diff"], rtol=0, atol=1e-8)
    assert table["elpd_difference"].iloc[0] == 0.0 and np.all(table["elpd_difference"] <= 0.0)
    # ArviZ 1.x divides the variance of the differences by N; here, as for elpd_se and as R loo,
    # by N - 1.
    np.testing.assert_allclose(
        table["elpd_difference_se"],
        reference["dse"] * np.sqrt(N_COMPARED / (N_COMPARED - 1.0)),
        rtol=0,
        atol=1e-8,
    )
    assert table["elpd_difference_se"].iloc[0] == 0.0
    # Much smaller than the SE of either elpd.
    assert np.all(table["elpd_difference_se"].iloc[1:] < 0.7 * table["elpd_se"].iloc[1:])

    # Stacking. Both are numerical maximizations (ArviZ at SciPy's default tolerance), so the
    # weights agree to the optimizer's accuracy (3e-6 here); the weights of this package reach at
    # least ArviZ's log score.
    pointwise = np.stack([results[name].elpd_pointwise for name in table.index])
    ours = table["stacking_weight"].to_numpy()
    theirs = reference["weight"].to_numpy()
    np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-4)
    assert _stacking_log_score(pointwise, ours) >= _stacking_log_score(pointwise, theirs) - 1e-10
    np.testing.assert_array_equal(table["n_high_pareto_k"], 0)


def test_stacking_weights_satisfy_the_optimality_conditions() -> None:
    r"""Karush–Kuhn–Tucker: :math:`\frac1N\sum_ip_{ik}/\sum_lw_lp_{il}` is 1 where
    :math:`w_k>0` and at most 1 where :math:`w_k=0`."""
    rng = np.random.default_rng(7)
    pointwise = np.stack(
        [
            np.linspace(-7.0, -3.0, 400) + shift * rng.normal(size=400)
            for shift in (0.0, 0.3, 0.6, 0.05)
        ]
    )
    pointwise[3] -= 0.2  # a model that the first one dominates: weight 0
    weights = stacking_weights(pointwise)
    assert weights.shape == (4,) and np.all(weights >= 0.0)
    assert weights.sum() == pytest.approx(1.0, abs=1e-12)
    density = np.exp(pointwise)
    slope = np.array([np.mean(density[k] / (weights @ density)) for k in range(4)])
    positive = weights > 1e-6
    assert positive.sum() >= 2 and not positive[3]
    np.testing.assert_allclose(slope[positive], 1.0, rtol=0, atol=1e-5)
    assert np.all(slope[~positive] <= 1.0 + 1e-5)
    # No point of a grid on the simplex does better.
    best = _stacking_log_score(pointwise, weights)
    for trial in rng.dirichlet(np.ones(4), size=500):
        assert _stacking_log_score(pointwise, trial) <= best + 1e-9
    # One model has weight 1; two equal models share the weight in any way that sums to 1.
    np.testing.assert_array_equal(stacking_weights(pointwise[:1]), [1.0])
    assert stacking_weights(pointwise[[0, 0]]).sum() == pytest.approx(1.0, abs=1e-12)


def test_pseudo_bma_plus_weights_equal_arviz(az: ModuleType) -> None:
    """Exact with ArviZ's Dirichlet draws; within the Monte Carlo error with the package's."""
    matrices = _three_models()
    results = {
        name: psis_loo(values, relative_efficiency=MATCHED_EFFICIENCY)
        for name, values in matrices.items()
    }
    table = compare_elpd(results, seed=3)
    reference = _az_compare(az, matrices, "bb-pseudo-bma")
    assert list(table.index) == list(reference.index)
    pointwise = np.stack([results[name].elpd_pointwise for name in table.index])

    # ArviZ draws 1000 Dirichlet vectors with SciPy and the fixed seed 124.
    n_bootstrap = 1000
    arviz_draws = stats.dirichlet.rvs(alpha=[1] * N_COMPARED, size=n_bootstrap, random_state=124)
    replicated = np.empty((n_bootstrap, 3))
    for b in range(n_bootstrap):
        totals = np.array([N_COMPARED * np.sum(arviz_draws[b] * pointwise[k]) for k in range(3)])
        replicated[b] = np.exp(totals - totals.max()) / np.sum(np.exp(totals - totals.max()))
    np.testing.assert_allclose(
        replicated.mean(axis=0), reference["weight"].to_numpy(), rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(
        criteria._bootstrap_model_weights(pointwise, arviz_draws).mean(axis=0),
        reference["weight"].to_numpy(),
        rtol=0,
        atol=1e-10,
    )

    # With the package's own draws: two independent means of 1000 replications each.
    monte_carlo_se = replicated.std(axis=0, ddof=1) * np.sqrt(2.0 / n_bootstrap)
    assert np.all(monte_carlo_se < 0.03)
    ours = table["pseudo_bma_plus_weight"].to_numpy()
    assert np.all(np.abs(ours - reference["weight"].to_numpy()) < 4.0 * monte_carlo_se)
    assert ours.sum() == pytest.approx(1.0, abs=1e-12)

    # Reproducible, and the seed matters.
    np.testing.assert_array_equal(ours, pseudo_bma_plus_weights(pointwise, seed=3))
    assert not np.array_equal(ours, pseudo_bma_plus_weights(pointwise, seed=4))
    more = pseudo_bma_plus_weights(pointwise, n_bootstrap=20000, seed=1)
    assert np.all(np.abs(more - ours) < 4.0 * monte_carlo_se)
    # Without the bootstrap the weights would be exp(elpd), normalized: more extreme.
    plain = special.softmax(pointwise.sum(axis=1))
    assert plain.max() > ours.max()


def test_compare_elpd_of_waic_results_and_reference() -> None:
    matrices = _three_models()
    results = {name: waic(values) for name, values in matrices.items()}
    table = compare_elpd(results, reference="third")
    assert "n_high_pareto_k" not in table.columns
    order = sorted(results, key=lambda name: -results[name].elpd)
    assert list(table.index) == order
    n = N_COMPARED
    for name in order:
        difference = results[name].elpd_pointwise - results["third"].elpd_pointwise
        mean = sum(difference) / n
        variance = sum((value - mean) ** 2 for value in difference) / (n - 1)
        assert _cell(table, name, "elpd_difference") == pytest.approx(sum(difference), abs=1e-10)
        assert _cell(table, name, "elpd_difference_se") == pytest.approx(
            np.sqrt(n * variance), abs=1e-10
        )
        assert _cell(table, name, "p") == results[name].p_waic
        assert _cell(table, name, "elpd") == results[name].elpd
    assert _cell(table, "third", "elpd_difference") == 0.0
    # The order of the mapping does not matter.
    again = compare_elpd(dict(reversed(list(results.items()))), reference="third")
    pd.testing.assert_frame_equal(table, again, check_exact=False, atol=1e-9)


def test_compare_elpd_errors() -> None:
    matrices = _three_models()
    by_loo = {name: psis_loo(values, relative_efficiency=1.0) for name, values in matrices.items()}
    by_waic = {name: waic(values) for name, values in matrices.items()}
    with pytest.raises(SpecificationError, match="at least two"):
        compare_elpd({"first": by_loo["first"]})
    with pytest.raises(SpecificationError, match="at least two"):
        compare_elpd(list(by_loo.values()))  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="all WaicResult or all PsisLooResult"):
        compare_elpd({"first": by_loo["first"], "second": by_waic["second"]})
    with pytest.raises(SpecificationError, match="all WaicResult or all PsisLooResult"):
        compare_elpd({"first": 1.0, "second": 2.0})  # type: ignore[dict-item]
    fewer = waic(matrices["second"][:, :, :-1])
    with pytest.raises(SpecificationError, match="different numbers of persons"):
        compare_elpd({"first": by_waic["first"], "second": fewer})
    with pytest.raises(SpecificationError, match="reference"):
        compare_elpd(by_loo, reference="fourth")
    for kwargs in ({"n_bootstrap": 0}, {"n_bootstrap": 2.5}, {"seed": -1}, {"seed": True}):
        with pytest.raises(SpecificationError, match=r"n_bootstrap|seed"):
            compare_elpd(by_loo, **kwargs)
    for function in (stacking_weights, pseudo_bma_plus_weights):
        with pytest.raises(SpecificationError, match="shape"):
            function(np.zeros(5))
        with pytest.raises(SpecificationError, match="shape"):
            function(np.zeros((2, 1)))
        with pytest.raises(SpecificationError, match="finite"):
            function(np.array([[0.0, -np.inf], [0.0, 0.0]]))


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


@pytest.mark.slow
def test_dic_of_a_regular_2pl(simulated: tuple[np.ndarray, GibbsResult, fp.FitResult]) -> None:
    r"""Both penalties are near the number of item parameters; DIC is near the AIC.

    For a regular model with weak priors the posterior of the log-likelihood is
    :math:`\ell(\hat{\boldsymbol\eta})-\frac12\chi^2_k`: :math:`p_D\approx k` and
    :math:`p_V=2\operatorname{Var}(\ell_s)\approx k`, and both DIC,
    :math:`D(\bar{\boldsymbol\eta})+2p`, are near :math:`-2\ell(\hat{\boldsymbol\eta})+2k`.
    The priors shrink the 20 parameters a little, and :math:`p_V` is a variance estimated from
    autocorrelated draws; both are required within
    20% of :math:`k=20` (measured: :math:`p_D=19.37`, :math:`p_V=18.88`) and both DIC within
    :math:`0.25k=5` of the AIC (measured: 6057.45 and 6056.47 against 6058.57).
    """
    y, result, fit = simulated
    log_likelihood = result.person_loglik(y)
    at_mean = result.person_loglik_at_mean(y)
    # The plug-in point, independently: the means of the draws and a quadrature in NumPy.
    a_mean = np.array([result.a[:, :, j].mean() for j in range(N_ITEMS)])
    d_mean = np.array([result.d[:, :, j].mean() for j in range(N_ITEMS)])
    direct = _logistic_2pl_quadrature(y, a_mean, d_mean)
    np.testing.assert_allclose(at_mean, direct, rtol=0, atol=1e-9)

    out = dic(log_likelihood, log_likelihood_at_mean=at_mean)
    totals = log_likelihood.sum(axis=2).ravel()
    assert out.mean_deviance == pytest.approx(-2.0 * totals.mean(), abs=1e-8)
    assert out.p_v == pytest.approx(2.0 * totals.var(ddof=1), abs=1e-8)
    assert out.p_d == pytest.approx(-2.0 * totals.mean() + 2.0 * direct.sum(), abs=1e-6)
    n_params = fit.n_params
    assert out.p_d is not None and out.dic_d is not None and out.dic_v is not None
    assert out.p_d == pytest.approx(n_params, rel=0.2)
    assert out.p_v == pytest.approx(n_params, rel=0.2)
    assert out.dic_d == pytest.approx(fit.aic, abs=0.25 * n_params)
    assert out.dic_v == pytest.approx(fit.aic, abs=0.25 * n_params)
    # The same size as the other criteria of the same matrix.
    assert out.dic_d == pytest.approx(waic(log_likelihood).waic, abs=0.25 * n_params)


@pytest.mark.slow
def test_dic_and_the_comparison_prefer_the_true_model(
    simulated: tuple[np.ndarray, GibbsResult, fp.FitResult],
) -> None:
    """Every slope fixed at 1 (as a draw): a larger DIC by both penalties, a lower elpd."""
    y, result, _ = simulated
    restricted = GibbsResult(
        **{
            **{f: getattr(result, f) for f in result.__dataclass_fields__},
            "a": np.ones_like(result.a),
        }
    )
    matrices = {"restricted": restricted.person_loglik(y), "two_pl": result.person_loglik(y)}
    better = dic(matrices["two_pl"], log_likelihood_at_mean=result.person_loglik_at_mean(y))
    worse = dic(matrices["restricted"], log_likelihood_at_mean=restricted.person_loglik_at_mean(y))
    assert better.dic_d is not None and worse.dic_d is not None
    assert better.dic_v is not None and worse.dic_v is not None
    assert worse.dic_d > better.dic_d + 10.0
    assert worse.dic_v > better.dic_v + 10.0

    for criterion in (psis_loo, waic):
        table = compare_elpd({name: criterion(values) for name, values in matrices.items()})
        assert list(table.index) == ["two_pl", "restricted"]
        difference = _cell(table, "restricted", "elpd_difference")
        difference_se = _cell(table, "restricted", "elpd_difference_se")
        assert difference < -5.0
        assert difference_se < _cell(table, "restricted", "elpd_se") / 2.0
        assert difference < -2.0 * difference_se
        assert _cell(table, "two_pl", "stacking_weight") > 0.5
        assert _cell(table, "two_pl", "pseudo_bma_plus_weight") > 0.5
