"""Experimental Gibbs sampler against external references (DESIGN.md §43.8–43.10; V95a–d).

References: ``validation/r/v95a_mcmcirt1d_reference.R`` (MCMCpack::MCMCirt1d, 4 chains of 200,000
iterations), ``validation/r/v95b_posterior_diagnostics_reference.R`` (R posterior on fixed
arrays), ``validation/r/v95d_polya_gamma_reference.R`` (BayesLogit::rpg, 10^6 draws per
tilting parameter) and ``validation/numpyro/v95_nuts_references.py`` (V95c: NUTS in NumPyro for
the logistic 2PL, 4 chains of 25,000 draws), committed under ``tests/reference/gibbs/``.
"""

from __future__ import annotations

import json
import warnings
from functools import cache
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flexpyirt.experimental import (
    ExperimentalWarning,
    GibbsPriors,
    GibbsResult,
    diagnostics,
    gibbs_logistic_2pl,
    gibbs_probit_2pl,
    mcse_mean,
    mcse_sd,
)
from flexpyirt.experimental._polya_gamma import polya_gamma

REFERENCE = Path(__file__).parent / "reference" / "gibbs"
DIAGNOSTICS = ("rhat", "rhat_basic", "ess_bulk", "ess_tail", "ess_basic", "mcse_mean", "mcse_sd")


def _load(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((REFERENCE / name).read_text())
    return data


# --- V95b: diagnostics against R posterior -----------------------------------------------------


@pytest.mark.parametrize("case", ["iid", "ar1_odd", "shifted", "scaled", "ties", "single_chain"])
def test_diagnostics_match_posterior(case: str) -> None:
    ref = _load("v95b_posterior_diagnostics.json")
    values = ref["cases"][case]
    draws = np.asarray(values["draws"], dtype=np.float64).reshape(len(values["draws"]), -1)
    for name in DIAGNOSTICS:
        # rhat folds the draws at the median; with an even count the two middle values fold to
        # |x - m| that differ by one ulp between R and NumPy, which can swap two ranks.
        rel = 1e-5 if name == "rhat" else 1e-9
        assert getattr(diagnostics, name)(draws) == pytest.approx(values[name], rel=rel), name


# --- V95d: Pólya–Gamma draws against BayesLogit::rpg -------------------------------------------


@pytest.mark.parametrize("index", range(6))
def test_polya_gamma_matches_bayeslogit(index: int) -> None:
    case = _load("v95d_polya_gamma.json")["cases"][index]
    n_ref = _load("v95d_polya_gamma.json")["meta"]["n_draws"]
    n = 200_000
    x = np.asarray(polya_gamma(jax.random.key(100 + index), jnp.full(n, float(case["c"]))))
    grid = np.asarray(case["grid"])
    ecdf = np.asarray(case["ecdf"])
    # Empirical CDFs at 11 quantiles of the reference draws; both sides are binomial.
    se = np.sqrt(ecdf * (1.0 - ecdf) * (1.0 / n + 1.0 / n_ref))
    z = ((x[:, None] <= grid).mean(axis=0) - ecdf) / se
    assert np.max(np.abs(z)) < 4.0, z


# --- V95a: posterior against MCMCpack::MCMCirt1d -----------------------------------------------


@cache
def _gibbs_fit() -> tuple[dict[str, Any], GibbsResult]:
    ref = _load("v95a_mcmcirt1d.json")
    y = np.array(
        [[np.nan if v is None else v for v in row] for row in ref["responses"]], dtype=np.float64
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        res = gibbs_probit_2pl(
            y,
            key=jax.random.key(95),
            n_chains=4,
            n_warmup=1000,
            n_draws=5000,
            priors=GibbsPriors(slope_mean=1.0, slope_sd=1.0, intercept_mean=0.0, intercept_sd=2.0),
            store_theta=True,
        )
    return ref, res


def _z_scores(draws: np.ndarray, ref: dict[str, list[float]]) -> tuple[np.ndarray, np.ndarray]:
    """Differences of posterior means and SDs in units of the MCSE of the difference."""
    k = draws.shape[2]
    z_mean = np.empty(k)
    z_sd = np.empty(k)
    for j in range(k):
        x = draws[:, :, j]
        z_mean[j] = (x.mean() - ref["mean"][j]) / np.hypot(mcse_mean(x), ref["mcse_mean"][j])
        z_sd[j] = (x.std(ddof=1) - ref["sd"][j]) / np.hypot(mcse_sd(x), ref["mcse_sd"][j])
    return z_mean, z_sd


@pytest.mark.slow
def test_reference_is_identified_away_from_the_truncation() -> None:
    ref, _ = _gibbs_fit()
    # MCMCirt1d's slope prior is not truncated; flexpyirt's is (a > 0). They agree only if the
    # posterior has no mass near 0.
    assert ref["meta"]["min_beta"] > 0.2
    assert max(ref["a"]["rhat"] + ref["d"]["rhat"]) < 1.01


@pytest.mark.slow
@pytest.mark.parametrize("parameter", ["a", "d"])
def test_item_posterior_matches_mcmcirt1d(parameter: str) -> None:
    ref, res = _gibbs_fit()
    z_mean, z_sd = _z_scores(getattr(res, parameter), ref[parameter])
    assert np.max(np.abs(z_mean)) < 4.0, z_mean
    assert np.max(np.abs(z_sd)) < 4.0, z_sd


@pytest.mark.slow
def test_person_posterior_matches_mcmcirt1d() -> None:
    ref, res = _gibbs_fit()
    assert res.theta is not None
    z_mean, z_sd = _z_scores(res.theta, ref["theta"])
    # 500 persons: a per-person bound of 4.5 MCSE, and the z-scores should look standard normal.
    assert np.max(np.abs(z_mean)) < 4.5
    assert np.max(np.abs(z_sd)) < 4.5
    assert 0.75 < np.mean(z_mean**2) < 1.3
    assert 0.75 < np.mean(z_sd**2) < 1.3


# --- V95c: logistic 2PL posterior against NUTS (NumPyro) ---------------------------------------


@cache
def _logistic_fit() -> tuple[dict[str, Any], GibbsResult]:
    ref = _load("v95c_logistic_2pl_numpyro.json")
    y = np.array(
        [[np.nan if v is None else v for v in row] for row in ref["responses"]], dtype=np.float64
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        res = gibbs_logistic_2pl(
            y, key=jax.random.key(96), n_chains=4, n_warmup=1000, n_draws=5000, store_theta=True
        )
    return ref, res


@pytest.mark.slow
def test_logistic_reference_run_converged() -> None:
    ref, _ = _logistic_fit()
    assert ref["meta"]["divergences"] == 0
    assert max(ref["a"]["rhat"] + ref["d"]["rhat"] + ref["theta"]["rhat"]) < 1.01
    # Unlike V95a, both sides truncate the slope prior at 0, so draws near 0 (the smallest is
    # recorded in meta["min_a"]) are part of the comparison rather than a mismatch.


@pytest.mark.slow
@pytest.mark.parametrize("parameter", ["a", "d"])
def test_logistic_item_posterior_matches_nuts(parameter: str) -> None:
    ref, res = _logistic_fit()
    z_mean, z_sd = _z_scores(getattr(res, parameter), ref[parameter])
    assert np.max(np.abs(z_mean)) < 4.0, z_mean
    assert np.max(np.abs(z_sd)) < 4.0, z_sd


@pytest.mark.slow
def test_logistic_person_posterior_matches_nuts() -> None:
    ref, res = _logistic_fit()
    assert res.theta is not None
    z_mean, z_sd = _z_scores(res.theta, ref["theta"])
    assert np.max(np.abs(z_mean)) < 4.5
    assert np.max(np.abs(z_sd)) < 4.5
    assert 0.75 < np.mean(z_mean**2) < 1.3
    assert 0.75 < np.mean(z_sd**2) < 1.3
