r"""Consensus calibration of Rasch periods (experimental; DESIGN.md §47.24, VALIDATION.md V102h).

No reference implementation exists. The shift-only links are checked by exact recovery and against
SciPy, the covariances against the exact joint posterior with free shifts, and the whole against
one pooled Gibbs fit (slow).
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import Any

import jax
import numpy as np
import pandas as pd
import pytest
from scipy import optimize, stats
from scipy.special import expit

from flexpyirt.errors import SpecificationError
from flexpyirt.experimental import (
    ConsensusResult,
    ExperimentalWarning,
    GibbsPriors,
    GibbsResult,
    consensus_calibration,
    gibbs_logistic_rasch,
    link_periods,
)

_LATENT_SD = 1.3


def _quiet(**kwargs: Any) -> ConsensusResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        return consensus_calibration(**kwargs)


def _fake_rasch(names: list[str], d: np.ndarray, priors: GibbsPriors | None = None) -> GibbsResult:
    """A Rasch ``GibbsResult`` with intercept draws (C, T, J)."""
    n_chains = d.shape[0]
    return GibbsResult(
        item_names=tuple(names),
        a=np.ones_like(d),
        d=d,
        theta_mean=np.zeros(3),
        theta_sd=np.ones(3),
        theta=None,
        scale_acceptance=np.zeros(n_chains),
        item_acceptance=np.zeros(n_chains),
        priors=GibbsPriors() if priors is None else priors,
        settings={"model": "rasch", "link": "logit"},
        latent_sd=np.full(d.shape[:2], _LATENT_SD),
    )


@pytest.mark.parametrize("loss", ["squared", "pseudo_huber"])
def test_shift_links_match_scipy(loss: Any) -> None:
    """Exact shift without noise in the anchors, and SciPy's minimum with it."""
    rng = np.random.default_rng(0)
    names = [f"i{j}" for j in range(8)]
    bank = rng.normal(size=8)
    exact = np.tile(bank + 0.4, (2, 4, 1))
    noisy = exact + 0.2 * rng.normal(size=exact.shape)
    reference = _fake_rasch(names, np.tile(bank, (2, 4, 1)) + 1e-7 * rng.normal(size=(2, 4, 8)))
    options: dict[str, Any] = {
        "n_link_draws": 8,
        "loss": loss,
        "purification_fraction": 0.0,
        "rhat_threshold": 100.0,
        "target_uncertainty": False,
    }
    exact = exact + 1e-7 * rng.normal(size=exact.shape)
    out = _quiet(results={"p1": reference, "p2": _fake_rasch(names, exact)}, **options)
    np.testing.assert_allclose(out.links["p2"], np.tile([1.0, 0.4], (8, 1)), atol=1e-6)

    out = _quiet(results={"p1": reference, "p2": _fake_rasch(names, noisy)}, **options)
    target = reference.d.mean(axis=(0, 1))
    grid = np.linspace(-6.0, 6.0, 61)
    weight = stats.norm.pdf(grid) / stats.norm.pdf(grid).sum()
    theta = _LATENT_SD * grid
    np.testing.assert_allclose(np.asarray(out.settings["nodes"]), theta)

    def criterion(shift: float, draw: np.ndarray) -> float:
        diff = expit(theta[:, None] + target) - expit(theta[:, None] + draw - shift)
        if loss == "squared":
            value = diff**2
        else:
            value = 2.0 * 0.03**2 * (np.sqrt(1.0 + (diff / 0.03) ** 2) - 1.0)
        return float(2.0 * weight @ value.sum(axis=1))

    for draw, shift in zip(noisy.reshape(-1, 8), out.links["p2"][:, 1], strict=True):
        best = optimize.minimize_scalar(
            criterion, args=(draw,), bracket=(0.2, 0.6), options={"xtol": 1e-12}
        )
        np.testing.assert_allclose(shift, best.x, atol=1e-6)


def test_multiple_group_periods_use_the_items_of_the_reference_group() -> None:
    """The groups of a period change nothing (DESIGN.md §47.22)."""
    rng = np.random.default_rng(3)
    names = [f"i{j}" for j in range(6)]
    bank = rng.normal(size=6)
    one = {
        label: _fake_rasch(names, bank + shift + 0.05 * rng.normal(size=(4, 30, 6)))
        for label, shift in (("p1", 0.0), ("p2", 0.4))
    }
    several = {
        label: dataclasses.replace(
            result,
            group_names=("a", "b"),
            group_mean=np.full((4, 30, 2), 0.5),
            group_sd=np.full((4, 30, 2), 1.3),
        )
        for label, result in one.items()
    }
    expected, out = (
        _quiet(results=r, n_link_draws=30, rhat_threshold=10.0) for r in (one, several)
    )
    np.testing.assert_array_equal(out.mean, expected.mean)
    np.testing.assert_array_equal(out.cov, expected.cov)
    np.testing.assert_array_equal(out.links["p2"], expected.links["p2"])


def test_result_holds_intercepts_only() -> None:
    rng = np.random.default_rng(1)
    names = [f"i{j}" for j in range(6)]
    bank = rng.normal(size=6)
    priors = GibbsPriors(intercept_mean=0.5, intercept_sd=1.5)
    results = {
        "p1": _fake_rasch(names[:5], bank[:5] + 0.1 * rng.normal(size=(4, 100, 5)), priors),
        "p2": _fake_rasch(names[1:], bank[1:] + 0.4 + 0.1 * rng.normal(size=(4, 100, 5)), priors),
    }
    out = _quiet(results=results, rhat_threshold=1.2, purification_fraction=0.0)
    assert out.parameter_names == ("d",) and out.mean.shape == (6, 1)
    assert list(out.summary().index) == [("d", name) for name in names]
    assert out.screening["rhat_a"].isna().all() and out.screening["rhat_d"].notna().all()
    shift = out.links["p2"].mean(axis=0)
    np.testing.assert_allclose(out.prior_mean[:, 0], [0.5, 0.5 - shift[1]])
    np.testing.assert_allclose(out.prior_precision[:, 0, 0], 1.5**-2)
    # An item only the reference has keeps its own posterior.
    own = results["p1"].d[..., 0]
    np.testing.assert_allclose(out.mean[0, 0], own.mean(), rtol=1e-10)
    np.testing.assert_allclose(out.cov[0, 0, 0], own.var(ddof=1), rtol=1e-10)
    with (
        pytest.warns(ExperimentalWarning),
        pytest.raises(SpecificationError, match="one-factor 2PL"),
    ):
        link_periods(results)


def test_variances_match_the_exact_joint_posterior() -> None:
    """Three periods with free shifts: the joint posterior of the intercepts is Gaussian."""
    rng = np.random.default_rng(4)
    n_anchors, n_unique = 10, 4
    n_items = n_anchors + 3 * n_unique
    bank = rng.normal(size=n_items)
    shifts = [0.0, 0.4, -0.3]
    prior_precision = GibbsPriors().intercept_sd ** -2
    info = np.zeros((n_items + 2, n_items + 2))
    score = np.zeros(n_items + 2)
    results = {}
    for m, shift in enumerate(shifts):
        start = n_anchors + m * n_unique
        items = [*range(n_anchors), *range(start, start + n_unique)]
        n = len(items)
        noise = 0.1**2 * np.eye(n) + 0.05**2
        observed = bank[items] + shift + np.linalg.cholesky(noise) @ rng.normal(size=n)
        weight = np.linalg.inv(noise)
        cov = np.linalg.inv(weight + prior_precision * np.eye(n))
        z = rng.normal(size=(4000, n))
        z -= z.mean(axis=0)
        z = z @ np.linalg.inv(np.linalg.cholesky(np.cov(z.T))).T
        draws = cov @ weight @ observed + z @ np.linalg.cholesky(cov).T
        results[f"p{m}"] = _fake_rasch([f"i{j}" for j in items], draws.reshape(4, 1000, n))
        design = np.zeros((n, n_items + 2))
        design[np.arange(n), items] = 1.0
        if m > 0:
            design[:, n_items + m - 1] = 1.0
        info += design.T @ weight @ design
        score += design.T @ weight @ observed
    info[:n_items, :n_items] += prior_precision * np.eye(n_items)
    cov = np.linalg.inv(info)
    mean = cov @ score
    sd = np.sqrt(np.diag(cov))[:n_items]
    ratios = {}
    for flag in (True, False):
        out = _quiet(
            results=results,
            n_link_draws=None,
            loss="squared",
            purification_fraction=0.0,
            target_uncertainty=flag,
        )
        order = [out.item_names.index(f"i{j}") for j in range(n_items)]
        ratios[flag] = np.sqrt(out.cov[order, 0, 0]) / sd
        # The Haebara link weighs the anchors differently from the likelihood.
        assert np.abs((out.mean[order, 0] - mean[:n_items]) / sd).max() < 0.5
    assert np.all(np.abs(ratios[True] - 1.0) < 0.05), ratios[True]
    assert np.all(ratios[False][:n_anchors] < 0.85), ratios[False]


@pytest.mark.slow
def test_rasch_periods_against_the_pooled_fit() -> None:
    """V102h: three Rasch periods against one three-group Gibbs fit."""
    rng = np.random.default_rng(31)
    n_anchors, n_unique, n_persons = 10, 5, 800
    n_items = n_anchors + 3 * n_unique
    bank = rng.normal(0.0, 1.0, n_items)
    names = [f"i{j}" for j in range(n_items)]
    settings: dict[str, Any] = {"n_chains": 4, "n_warmup": 500, "n_draws": 500, "progress": False}
    fits, frames = {}, []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        for m, (mu, sigma) in enumerate([(0.0, 1.2), (0.4, 1.5), (-0.3, 1.0)]):
            start = n_anchors + m * n_unique
            items = [*range(n_anchors), *range(start, start + n_unique)]
            theta = rng.normal(mu, sigma, n_persons)
            prob = expit(theta[:, None] + bank[items])
            frame = pd.DataFrame(
                (rng.random(prob.shape) < prob).astype(float), columns=[names[j] for j in items]
            )
            fits[f"p{m + 1}"] = gibbs_logistic_rasch(frame, key=jax.random.key(m), **settings)
            frames.append(frame)
        pooled = gibbs_logistic_rasch(
            pd.concat(frames, ignore_index=True)[names],
            key=jax.random.key(5),
            group=np.repeat(["p1", "p2", "p3"], n_persons),
            reference_group="p1",
            **settings,
        )
    for fit in (*fits.values(), pooled):
        assert fit.summary()["rhat"].max() < 1.05
    draws = pooled.d.reshape(-1, n_items)
    mean, sd = draws.mean(axis=0), draws.std(axis=0)
    for flag in (False, True):
        out = _quiet(results=fits, target_uncertainty=flag)
        order = [out.item_names.index(name) for name in names]
        z = (out.mean[order, 0] - mean) / sd
        ratio = np.sqrt(out.cov[order, 0, 0]) / sd
        parts = [ratio[:n_anchors], ratio[n_anchors : n_anchors + 5], ratio[n_anchors + 5 :]]
        print(flag, "|z| max", np.abs(z).max(), "median sd ratio", [np.median(p) for p in parts])
        print("  range", ratio.min(), ratio.max())
    print("links", [out.links[p][:, 1].mean() for p in ("p2", "p3")])
    print(
        "rmse",
        np.sqrt(np.mean((out.mean[order, 0] - bank) ** 2)),
        np.sqrt(np.mean((mean - bank) ** 2)),
    )
    assert np.abs(z).max() < 0.8, z
    assert all(abs(np.median(p) - 1.0) < 0.12 for p in parts), ratio
