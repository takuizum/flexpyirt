"""Consensus of hierarchical calibrations against one pooled fit (DESIGN.md §48.11 g; V100g).

One bank of 40 items with two covariates; three periods of 800 persons each take the 10 anchor
items and 10 items of their own. Each period is fitted with the hierarchical probit sampler, and
the three are combined by ``consensus_population``; one hierarchical fit of all responses (2,400
persons, the items a period did not take missing) is the target. Every period fixes its scale by
its own persons, the pooled fit by all of them, so the scales differ by sampling error; each
period is linked to the pooled scale from its persons' posterior means (the same persons are in
both fits), which keeps linking error out of the comparison.
"""

from __future__ import annotations

import warnings
from functools import cache
from typing import Any, Literal

import jax
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from flexpyirt.errors import SpecificationError
from flexpyirt.experimental import ExperimentalWarning, gibbs_probit_2pl
from flexpyirt.experimental.population import (
    consensus_population,
    item_coordinates,
    log_cholesky_mean,
)

N_ITEMS, N_ANCHORS, N_UNIQUE, N_PERSONS = 40, 10, 10, 800
N_WARMUP, N_DRAWS = 500, 1500


@cache
def _fits() -> tuple[list[Any], Any, list[str]]:
    rng = np.random.default_rng(11)
    x = rng.normal(size=(N_ITEMS, 2))
    coef = np.array([[0.0, -0.2], [0.2, 0.6], [-0.15, -0.4]])
    cov = np.array([[0.06, 0.02], [0.02, 0.3]])
    xi = np.column_stack([np.ones(N_ITEMS), x]) @ coef + rng.multivariate_normal(
        [0.0, 0.0], cov, N_ITEMS
    )
    a, b = np.exp(xi[:, 0]), xi[:, 1]
    names = [f"i{j}" for j in range(N_ITEMS)]
    covariates = pd.DataFrame(x, index=names, columns=["x1", "x2"])
    pooled_y = np.full((3 * N_PERSONS, N_ITEMS), np.nan)
    periods = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        for m in range(3):
            items = list(range(N_ANCHORS)) + list(
                range(N_ANCHORS + N_UNIQUE * m, N_ANCHORS + N_UNIQUE * (m + 1))
            )
            theta = rng.normal(size=N_PERSONS)
            prob = stats.norm.cdf(a[items] * (theta[:, None] - b[items]))
            y = (rng.uniform(size=prob.shape) < prob).astype(float)
            pooled_y[m * N_PERSONS : (m + 1) * N_PERSONS, items] = y
            frame = pd.DataFrame(y, columns=[names[j] for j in items])
            periods.append(
                gibbs_probit_2pl(
                    frame,
                    key=jax.random.key(10 + m),
                    item_covariates=covariates.loc[frame.columns],
                    n_warmup=N_WARMUP,
                    n_draws=N_DRAWS,
                )
            )
        pooled = gibbs_probit_2pl(
            pd.DataFrame(pooled_y, columns=names),
            key=jax.random.key(99),
            item_covariates=covariates,
            n_warmup=N_WARMUP,
            n_draws=N_DRAWS,
        )
    return periods, pooled, names


def _person_links(periods: list[Any], pooled: Any) -> tuple[list[float], list[float]]:
    scales, shifts = [], []
    for m, result in enumerate(periods):
        own = result.theta_mean
        joint = pooled.theta_mean[m * N_PERSONS : (m + 1) * N_PERSONS]
        scale = float(joint.std() / own.std())
        scales.append(scale)
        shifts.append(float(joint.mean() - scale * own.mean()))
    return scales, shifts


def _compare(population: Literal["items", "periods"]) -> dict[str, np.ndarray]:
    periods, pooled, names = _fits()
    scales, shifts = _person_links(periods, pooled)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        result = consensus_population(periods, scales=scales, shifts=shifts, population=population)
    pooled_coef = pooled.coefficients.reshape(-1, 3, 2)
    consensus_sd = np.sqrt(np.diag(np.linalg.inv(result.coefficient_precision))).reshape(2, 3).T
    pooled_sigma = log_cholesky_mean(pooled.item_covariance.reshape(-1, 2, 2))
    xi = item_coordinates(pooled.a, pooled.d).reshape(-1, N_ITEMS, 2)
    order = [result.item_names.index(name) for name in names]
    out = {
        "coef_z": (result.coefficients - pooled_coef.mean(axis=0)) / pooled_coef.std(axis=0),
        "coef_sd_ratio": consensus_sd / pooled_coef.std(axis=0),
        "sigma_sd_ratio": np.sqrt(np.diag(result.item_covariance) / np.diag(pooled_sigma)),
        "item_z": (result.item_mean[order] - xi.mean(axis=0)) / xi.std(axis=0),
        "item_sd_ratio": result.item_sd[order] / xi.std(axis=0),
    }
    print(
        population,
        {k: (np.abs(v).max().round(3), np.abs(v).min().round(3)) for k, v in out.items()},
    )
    return out


@pytest.mark.slow
def test_consensus_approximates_the_pooled_fit() -> None:
    _, pooled, _ = _fits()
    assert pooled.summary()["rhat"].max() < 1.02
    out = _compare("items")
    assert np.abs(out["coef_z"]).max() < 0.25, out["coef_z"]
    assert np.all((out["coef_sd_ratio"] > 0.85) & (out["coef_sd_ratio"] < 1.15))
    assert np.all(np.abs(out["sigma_sd_ratio"] - 1.0) < 0.1), out["sigma_sd_ratio"]
    assert np.abs(out["item_z"]).max() < 0.4, out["item_z"]
    assert np.all((out["item_sd_ratio"] > 0.85) & (out["item_sd_ratio"] < 1.3))


@pytest.mark.slow
def test_paper_combination_counts_shared_anchors_more_than_once() -> None:
    """The periods' population posteriors each contain the anchors (DESIGN.md §48.13)."""
    out = _compare("periods")
    assert np.all(out["coef_sd_ratio"] < 1.0), out["coef_sd_ratio"]
    assert np.abs(out["item_z"]).max() < 0.4, out["item_z"]


@pytest.mark.slow
def test_consensus_validation() -> None:
    periods, _, _ = _fits()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        with pytest.raises(SpecificationError, match="at least two"):
            consensus_population(periods[:1])
        with pytest.raises(SpecificationError, match="one entry per period"):
            consensus_population(periods, scales=[1.0, 1.0])
        with pytest.raises(SpecificationError, match="population"):
            consensus_population(periods, population="pooled")  # type: ignore[arg-type]
        # A per-draw identity link equals the scalar identity link.
        ones = [np.ones(p.coefficients.shape[:2]) for p in periods]
        zeros = [np.zeros(p.coefficients.shape[:2]) for p in periods]
        a = consensus_population(periods, scales=ones, shifts=zeros, population="periods")
        b = consensus_population(periods, population="periods")
    np.testing.assert_allclose(a.item_mean, b.item_mean, rtol=1e-12)
    np.testing.assert_allclose(a.coefficients, b.coefficients, rtol=1e-12)
