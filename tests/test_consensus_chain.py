r"""Links through an intermediate period (experimental; DESIGN.md §47.25, VALIDATION.md V102i).

No reference implementation exists. The covariances are checked against the exact joint posterior
of a tree of Rasch periods with free shifts, and a chain of 2PL periods against one pooled Gibbs
fit (slow).
"""

from __future__ import annotations

import warnings
from typing import Any

import jax
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from flexpyirt.errors import IdentificationError, SpecificationError
from flexpyirt.experimental import (
    ConsensusResult,
    ExperimentalWarning,
    GibbsPriors,
    GibbsResult,
    consensus_calibration,
    gibbs_logistic_2pl,
)


def _quiet(**kwargs: Any) -> ConsensusResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        return consensus_calibration(**kwargs)


def _fake_rasch(items: list[int], d: np.ndarray) -> GibbsResult:
    """A Rasch ``GibbsResult`` with intercept draws (C, T, J) of the items ``i{j}``."""
    n_chains = d.shape[0]
    return GibbsResult(
        item_names=tuple(f"i{j}" for j in items),
        a=np.ones_like(d),
        d=d,
        theta_mean=np.zeros(3),
        theta_sd=np.ones(3),
        theta=None,
        scale_acceptance=np.zeros(n_chains),
        item_acceptance=np.zeros(n_chains),
        priors=GibbsPriors(),
        settings={"model": "rasch", "link": "logit"},
        latent_sd=np.ones(d.shape[:2]),
    )


# A tree: p1 onto the reference p0, p2 and p3 onto p1 with different anchors, p4 onto p2.
_THROUGH = {"p2": "p1", "p3": "p1", "p4": "p2"}
_ITEMS = [
    [*range(0, 8), *range(40, 43)],
    [*range(0, 8), *range(8, 16), *range(16, 24)],
    [*range(8, 16), *range(24, 32), *range(43, 46)],
    [*range(16, 24), *range(46, 49)],
    [*range(24, 32), *range(49, 52)],
]


def _tree() -> tuple[dict[str, GibbsResult], np.ndarray, np.ndarray, list[int]]:
    """Periods with exact Gaussian draws, and the joint posterior mean and SD of the items."""
    rng = np.random.default_rng(8)
    used = sorted({j for items in _ITEMS for j in items})
    column = {j: c for c, j in enumerate(used)}
    bank = rng.normal(size=len(used))
    shifts = [0.0, 0.4, 0.7, 0.2, 1.0]
    n_items = len(used)
    prior_precision = GibbsPriors().intercept_sd ** -2
    size = n_items + len(shifts) - 1
    info, score = np.zeros((size, size)), np.zeros(size)
    results = {}
    for m, (items, shift) in enumerate(zip(_ITEMS, shifts, strict=True)):
        n = len(items)
        cols = [column[j] for j in items]
        noise = 0.1**2 * np.eye(n) + 0.05**2
        observed = bank[cols] + shift + np.linalg.cholesky(noise) @ rng.normal(size=n)
        weight = np.linalg.inv(noise)
        cov = np.linalg.inv(weight + prior_precision * np.eye(n))
        z = rng.normal(size=(4000, n))
        z -= z.mean(axis=0)
        z = z @ np.linalg.inv(np.linalg.cholesky(np.cov(z.T))).T
        draws = cov @ weight @ observed + z @ np.linalg.cholesky(cov).T
        results[f"p{m}"] = _fake_rasch(items, draws.reshape(4, 1000, n))
        design = np.zeros((n, size))
        design[np.arange(n), cols] = 1.0
        if m > 0:
            design[:, n_items + m - 1] = 1.0
        info += design.T @ weight @ design
        score += design.T @ weight @ observed
    info[:n_items, :n_items] += prior_precision * np.eye(n_items)
    cov = np.linalg.inv(info)
    return results, (cov @ score)[:n_items], np.sqrt(np.diag(cov))[:n_items], used


def test_variances_match_the_exact_joint_posterior_of_a_tree() -> None:
    results, mean, sd, used = _tree()
    ratios = {}
    for flag in (True, False):
        out = _quiet(
            results=results,
            link_through=_THROUGH,
            n_link_draws=None,
            loss="squared",
            purification_fraction=0.0,
            target_uncertainty=flag,
        )
        order = [out.item_names.index(f"i{j}") for j in used]
        ratios[flag] = np.sqrt(out.cov[order, 0, 0]) / sd
        assert np.abs((out.mean[order, 0] - mean) / sd).max() < 0.5
    assert np.all(np.abs(ratios[True] - 1.0) < 0.06), ratios[True]
    # The error of the target grows along the path: the last period is the worst without it.
    last = [used.index(j) for j in _ITEMS[4]]
    assert np.all(ratios[False][last] < 0.85), ratios[False][last]


def test_link_through_validation_and_order() -> None:
    results, *_ = _tree()
    options: dict[str, Any] = {"n_link_draws": 50, "loss": "squared", "rhat_threshold": 2.0}
    with pytest.raises(IdentificationError, match=r"with the reference.*link_through"):
        _quiet(results=results, **options)
    for through, match in (
        ({**_THROUGH, "p9": "p1"}, "unknown period"),
        ({**_THROUGH, "p0": "p1"}, "reference period is not linked"),
        ({"p2": "p4", "p4": "p2", "p3": "p1"}, "circle"),
        ({"p2": "p2"}, "circle"),
    ):
        with pytest.raises(SpecificationError, match=match):
            _quiet(results=results, link_through=through, **options)
    # The order of the periods does not matter, only the tree.
    out = _quiet(results=results, link_through=_THROUGH, **options)
    backwards = dict(reversed(results.items()))
    same = _quiet(results=backwards, reference="p0", link_through=_THROUGH, **options)
    order = [same.item_names.index(name) for name in out.item_names]
    np.testing.assert_allclose(same.mean[order], out.mean, atol=1e-10)
    np.testing.assert_allclose(same.cov[order], out.cov, atol=1e-10)
    assert list(dict.fromkeys(same.screening["period"])) == ["p4", "p3", "p2", "p1"]
    # Naming the reference is the default.
    two = {k: results[k] for k in ("p0", "p1")}
    default, named = (_quiet(results=two, link_through=t, **options) for t in (None, {"p1": "p0"}))
    np.testing.assert_array_equal(default.cov, named.cov)


@pytest.mark.slow
def test_chain_against_the_pooled_fit() -> None:
    """V102i: 2PL periods p1 - p2 - p3, where p1 and p3 share no item, against one pooled fit."""
    rng = np.random.default_rng(41)
    n_persons = 600
    items_of = [[*range(0, 10), *range(20, 25)], [*range(0, 20)], [*range(10, 20), *range(25, 30)]]
    bank = np.column_stack([rng.uniform(0.8, 2.0, 30), rng.normal(0.0, 1.0, 30)])
    names = [f"i{j}" for j in range(30)]
    settings: dict[str, Any] = {"n_chains": 4, "n_warmup": 500, "n_draws": 500, "progress": False}
    fits, frames = {}, []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        for m, (mu, sigma) in enumerate([(0.0, 1.0), (0.3, 1.1), (0.6, 1.2)]):
            items = items_of[m]
            theta = rng.normal(mu, sigma, n_persons)
            prob = expit(theta[:, None] * bank[items, 0] + bank[items, 1])
            frame = pd.DataFrame(
                (rng.random(prob.shape) < prob).astype(float), columns=[names[j] for j in items]
            )
            fits[f"p{m + 1}"] = gibbs_logistic_2pl(frame, key=jax.random.key(m), **settings)
            frames.append(frame)
        pooled = gibbs_logistic_2pl(
            pd.concat(frames, ignore_index=True)[names],
            key=jax.random.key(5),
            group=np.repeat(["p1", "p2", "p3"], n_persons),
            reference_group="p1",
            **settings,
        )
    for fit in (*fits.values(), pooled):
        assert fit.summary()["rhat"].max() < 1.05
    draws = np.stack([pooled.a, pooled.d], axis=-1).reshape(-1, 30, 2)
    mean, sd = draws.mean(axis=0), draws.std(axis=0)
    groups = {
        "p1-p2": slice(0, 10),
        "p2-p3": slice(10, 20),
        "p1": slice(20, 25),
        "p3": slice(25, 30),
    }
    for flag in (False, True):
        out = _quiet(results=fits, link_through={"p3": "p2"}, target_uncertainty=flag)
        order = [out.item_names.index(name) for name in names]
        z = (out.mean[order] - mean) / sd
        ratio = np.sqrt(np.diagonal(out.cov, axis1=1, axis2=2))[order] / sd
        medians = {k: np.median(ratio[rows], axis=0) for k, rows in groups.items()}
        print(flag, "|z| max", np.abs(z).max(), "range", ratio.min(), ratio.max(), medians)
    print("links", {k: v.mean(axis=0) for k, v in out.links.items()})
    print("rmse", np.sqrt(np.mean((out.mean[order] - bank) ** 2, axis=0)))
    print("rmse pooled", np.sqrt(np.mean((mean - bank) ** 2, axis=0)))
    assert np.abs(z).max() < 1.0, z
    for label, value in medians.items():
        assert np.all(np.abs(value - 1.0) < 0.15), (label, value)
