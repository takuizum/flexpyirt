r"""Consensus calibration of graded periods (experimental; DESIGN.md §47.23, VALIDATION.md V102g).

No reference implementation exists. The kernel is checked against NumPy, two-category items against
the probit 2PL, the links by exact recovery, the covariances against a joint posterior with free
links that uses neither links nor draws, and the whole against one pooled Gibbs fit (slow).
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from flexpyirt.errors import SpecificationError
from flexpyirt.experimental import (
    ConsensusResult,
    ExperimentalWarning,
    GibbsPriors,
    GibbsResult,
    _consensus,
    consensus_calibration,
    gibbs_probit_graded,
    link_periods,
)
from flexpyirt.experimental.consensus import mean_sigma_purification


def _quiet(**kwargs: Any) -> ConsensusResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        return consensus_calibration(**kwargs)


def _fake_graded(names: list[str], draws: np.ndarray, sizes: list[int]) -> GibbsResult:
    """A graded ``GibbsResult`` with draws (C, T, J, max K) of ``(a, d1, ...)``."""
    n_chains = draws.shape[0]
    return GibbsResult(
        item_names=tuple(names),
        a=np.ascontiguousarray(draws[..., 0]),
        d=np.ascontiguousarray(draws[..., 1:]),
        theta_mean=np.zeros(3),
        theta_sd=np.ones(3),
        theta=None,
        scale_acceptance=np.zeros(n_chains),
        item_acceptance=np.zeros(n_chains),
        priors=GibbsPriors(),
        settings={"model": "graded", "link": "probit"},
        n_categories=tuple(sizes),
    )


def _bank(sizes: list[int], rng: np.random.Generator) -> np.ndarray:
    """Slopes and ordered thresholds (J, max K), NaN beyond an item's last threshold."""
    bank = np.full((len(sizes), max(sizes)), np.nan)
    for j, k in enumerate(sizes):
        bank[j, 0] = rng.uniform(0.7, 1.6)
        spread = 1.4 * (np.arange(k - 1) - (k - 2) / 2)
        bank[j, 1:k] = rng.normal(0.0, 0.5) - spread
    return bank


def _to_source_scale(params: np.ndarray, a_const: float, b_const: float) -> np.ndarray:
    r"""Reference-scale parameters on a scale with :math:`\theta_{\mathrm{ref}}=A\theta+B`."""
    slope = params[..., :1] * a_const
    return np.concatenate([slope, params[..., 1:] + params[..., :1] * b_const], axis=-1)


def test_graded_probit_kernel_matches_numpy() -> None:
    params = np.array([1.3, 1.1, 0.2, -0.9])
    theta = np.linspace(-4.0, 4.0, 9)
    cumulative = stats.norm.cdf(params[0] * theta[:, None] + params[1:])
    padded = np.concatenate([np.ones((9, 1)), cumulative, np.zeros((9, 1))], axis=1)
    kernel = _consensus.GradedProbitKernel(4)
    out = np.exp(np.asarray(kernel.log_prob(jnp.asarray(theta), jnp.asarray(params))))
    np.testing.assert_allclose(out, padded[:, :-1] - padded[:, 1:], atol=1e-13)
    # Two categories: the probit 2PL.
    two = _consensus.GradedProbitKernel(2).log_prob(jnp.asarray(theta), jnp.asarray(params[:2]))
    one = _consensus.ProbitKernel().log_prob(jnp.asarray(theta), jnp.asarray(params[:2]))
    np.testing.assert_allclose(np.asarray(two), np.asarray(one), rtol=1e-12)


def test_graded_probit_kernel_has_finite_derivatives_far_out() -> None:
    kernel = _consensus.GradedProbitKernel(4)
    theta = jnp.array([-60.0, -10.0, 0.0, 10.0, 60.0])

    def total(params: jax.Array) -> jax.Array:
        return jnp.sum(jnp.exp(kernel.log_prob(theta, params)) ** 2)

    params = jnp.array([1.3, 1.1, 0.2, -0.9])
    assert np.all(np.isfinite(np.asarray(kernel.log_prob(theta, params))))
    assert np.all(np.isfinite(np.asarray(jax.grad(total)(params))))
    assert np.all(np.isfinite(np.asarray(jax.hessian(total)(params))))


def test_two_category_items_equal_the_probit_2pl() -> None:
    rng = np.random.default_rng(0)
    names = [f"i{j}" for j in range(8)]
    bank = _bank([2] * 8, rng)
    draws = {
        "p1": bank + 0.05 * rng.normal(size=(2, 40, 8, 2)),
        "p2": _to_source_scale(bank, 1.2, 0.4) + 0.05 * rng.normal(size=(2, 40, 8, 2)),
    }
    graded = {k: _fake_graded(names, v, [2] * 8) for k, v in draws.items()}
    binary = {
        k: dataclasses.replace(
            v, d=v.d[..., 0], n_categories=None, settings={"model": "2pl", "link": "probit"}
        )
        for k, v in graded.items()
    }
    out, expected = (
        _quiet(results=r, n_link_draws=40, rhat_threshold=10.0) for r in (graded, binary)
    )
    np.testing.assert_allclose(out.links["p2"], expected.links["p2"], atol=1e-8)
    np.testing.assert_allclose(out.mean, expected.mean, atol=1e-8)
    np.testing.assert_allclose(out.cov, expected.cov, atol=1e-9)
    assert out.parameter_names == ("a", "d1") and expected.parameter_names == ("a", "d")


@pytest.mark.parametrize("loss", ["squared", "pseudo_huber"])
def test_mixed_categories_recover_exact_constants(loss: Any) -> None:
    rng = np.random.default_rng(1)
    sizes = [4, 2, 3, 3, 4, 2]
    names = [f"i{j}" for j in range(6)]
    bank = _bank(sizes, rng)
    # A little noise only so that the covariances exist.
    draws = [bank + 1e-6 * rng.normal(size=(2, 10, 6, 4))]
    draws.append(_to_source_scale(bank, 0.8, -0.3) + 1e-6 * rng.normal(size=(2, 10, 6, 4)))
    results = {f"p{m}": _fake_graded(names, d, sizes) for m, d in enumerate(draws)}
    # So few draws give no usable R-hat.
    out = _quiet(
        results=results, n_link_draws=10, loss=loss, purification_fraction=0.0, rhat_threshold=10.0
    )
    np.testing.assert_allclose(out.links["p1"], np.tile([0.8, -0.3], (10, 1)), atol=2e-5)
    np.testing.assert_allclose(out.mean, bank, atol=1e-5)
    assert np.array_equal(np.isnan(out.mean), np.isnan(bank))
    assert np.array_equal(np.isnan(np.diagonal(out.cov, axis1=1, axis2=2)), np.isnan(bank))
    summary = out.summary()
    assert len(summary) == sum(sizes)
    assert ("d3", "i0") in summary.index and ("d3", "i2") not in summary.index


def test_multiple_group_periods_use_the_items_of_the_reference_group() -> None:
    """The groups of a period change nothing (DESIGN.md §47.22)."""
    rng = np.random.default_rng(3)
    sizes = [2, 3, 4, 3, 2, 4]
    names = [f"i{j}" for j in range(6)]
    bank = _bank(sizes, rng)
    one = {
        label: _fake_graded(names, params + 0.05 * rng.normal(size=(4, 30, 6, 4)), sizes)
        for label, params in (("p1", bank), ("p2", _to_source_scale(bank, 1.2, 0.4)))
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


def test_purification_uses_every_threshold() -> None:
    b_target = np.array([[-1.0, 0.0, 1.0], [-0.5, 0.5, np.nan], [0.2, np.nan, np.nan]] * 2)
    b_target[3:] += 0.3
    b_source = (b_target - 0.4) / 1.2
    b_source[4, 0] += 1.0
    kept, residual = mean_sigma_purification(b_source, b_target, fraction=0.2, max_iterations=5)
    assert list(np.flatnonzero(~kept)) == [4]
    np.testing.assert_allclose(residual[kept], 0.0, atol=1e-12)
    np.testing.assert_allclose(residual[4], np.sqrt(1.2**2 / 2))


def test_validation() -> None:
    rng = np.random.default_rng(2)
    names = [f"i{j}" for j in range(4)]
    sizes = [3, 3, 3, 3]
    draws = _bank(sizes, rng) + 0.05 * rng.normal(size=(2, 10, 4, 3))
    one = _fake_graded(names, draws, sizes)
    fewer = draws.copy()
    fewer[:, :, 1, 2] = np.nan
    other = _fake_graded(names, fewer, [3, 2, 3, 3])
    with pytest.raises(SpecificationError, match="categories between periods: i1"):
        _quiet(results={"p1": one, "p2": other})
    binary = dataclasses.replace(
        one, d=one.d[..., 0], n_categories=None, settings={"model": "2pl", "link": "probit"}
    )
    with pytest.raises(SpecificationError, match="same model"):
        _quiet(results={"p1": one, "p2": binary})
    with (
        pytest.warns(ExperimentalWarning),
        pytest.raises(SpecificationError, match="one-factor 2PL"),
    ):
        link_periods({"p1": one, "p2": one})


@pytest.mark.slow
def test_covariances_match_the_joint_posterior_with_free_links() -> None:
    r"""Item SDs against the joint posterior with free links, items of 2 to 4 categories.

    As ``test_target_uncertainty_matches_the_joint_posterior`` of ``test_consensus.py``: three
    periods observe the parameters on their own scales with independent errors and a scale error
    common to all items; the target comes from Gauss–Newton on the joint likelihood.
    """
    rng = np.random.default_rng(4)
    n_anchors, n_unique = 9, 3
    n_items = n_anchors + 3 * n_unique
    sizes = [(2, 3, 4)[j % 3] for j in range(n_items)]
    bank = _bank(sizes, rng)
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    n_par = int(offsets[-1])
    constants = [(1.0, 0.0), (1.2, 0.4), (0.8, -0.3)]
    priors = GibbsPriors()

    def prior_of(items: list[int]) -> tuple[np.ndarray, np.ndarray]:
        mean = [
            m for j in items for m in [priors.slope_mean, *[priors.intercept_mean] * (sizes[j] - 1)]
        ]
        sd = [s for j in items for s in [priors.slope_sd, *[priors.intercept_sd] * (sizes[j] - 1)]]
        return np.array(mean), np.diag(np.array(sd) ** -2.0)

    def flat(params: np.ndarray, items: list[int]) -> np.ndarray:
        return np.concatenate([params[r, : sizes[j]] for r, j in enumerate(items)])

    results, data = {}, []
    for m, (a_const, b_const) in enumerate(constants):
        start = n_anchors + m * n_unique
        items = [*range(n_anchors), *range(start, start + n_unique)]
        own = _to_source_scale(bank[items], a_const, b_const)
        # The scale error theta -> (1 + e1) theta + e2 moves a by a e1 and every d_k by a e2.
        common = np.concatenate(
            [
                own[r, 0] * np.array([[1.0, 0.0], *[[0.0, 1.0]] * (sizes[j] - 1)])
                for r, j in enumerate(items)
            ]
        )
        n = common.shape[0]
        noise = 0.07**2 * np.eye(n) + common @ np.diag([0.02**2, 0.035**2]) @ common.T
        observed = flat(own, items) + np.linalg.cholesky(noise) @ rng.normal(size=n)
        weight = np.linalg.inv(noise)
        prior_mean, prior_precision = prior_of(items)
        cov = np.linalg.inv(weight + prior_precision)
        mean = cov @ (weight @ observed + prior_precision @ prior_mean)
        z = rng.normal(size=(1000, n))
        z -= z.mean(axis=0)
        z = z @ np.linalg.inv(np.linalg.cholesky(np.cov(z.T))).T
        values = mean + z @ np.linalg.cholesky(cov).T
        draws = np.full((1000, len(items), 4), np.nan)
        at = 0
        for r, j in enumerate(items):
            draws[:, r, : sizes[j]] = values[:, at : at + sizes[j]]
            at += sizes[j]
        results[f"p{m}"] = _fake_graded(
            [f"i{j}" for j in items],
            draws.reshape(4, 250, len(items), 4),
            [sizes[j] for j in items],
        )
        data.append((items, observed, weight))

    par = np.concatenate([flat(bank, list(range(n_items))), np.ravel(constants[1:])])
    prior_mean, prior_precision = prior_of(list(range(n_items)))
    for _ in range(20):
        info = np.zeros((par.size, par.size))
        score = np.zeros(par.size)
        for m, (items, observed, weight) in enumerate(data):
            start = n_par + 2 * (m - 1)
            a_const, b_const = (1.0, 0.0) if m == 0 else par[start : start + 2]
            jac = np.zeros((observed.size, par.size))
            fitted = np.zeros(observed.size)
            row = 0
            for j in items:
                slope = par[offsets[j]]
                fitted[row] = slope * a_const
                jac[row, offsets[j]] = a_const
                if m > 0:
                    jac[row, start] = slope
                for k in range(1, sizes[j]):
                    fitted[row + k] = par[offsets[j] + k] + slope * b_const
                    jac[row + k, offsets[j]] = b_const
                    jac[row + k, offsets[j] + k] = 1.0
                    if m > 0:
                        jac[row + k, start + 1] = slope
                row += sizes[j]
            info += jac.T @ weight @ jac
            score += jac.T @ weight @ (observed - fitted)
        info[:n_par, :n_par] += prior_precision
        score[:n_par] += prior_precision @ (prior_mean - par[:n_par])
        par = par + np.linalg.solve(info, score)
    target_sd = np.sqrt(np.diag(np.linalg.inv(info))[:n_par])

    out = _quiet(results=results, n_link_draws=1000, purification_fraction=0.0, loss="squared")
    order = [out.item_names.index(f"i{j}") for j in range(n_items)]
    everything = list(range(n_items))
    sd = flat(np.sqrt(np.diagonal(out.cov, axis1=1, axis2=2))[order], everything)
    ratio = sd / target_sd
    z_mean = (flat(out.mean[order], everything) - par[:n_par]) / target_sd
    assert np.all((ratio > 0.88) & (ratio < 1.14)), ratio
    assert abs(np.median(ratio) - 1.0) < 0.04, ratio
    assert np.abs(z_mean).max() < 0.8, z_mean


# --- V102g: simulated graded periods against one pooled multiple-group fit (slow) --------------


@pytest.mark.slow
def test_graded_periods_against_the_pooled_fit() -> None:
    """V102g: two periods of items with 2 to 4 categories against one two-group fit."""
    rng = np.random.default_rng(21)
    n_anchors, n_unique, n_persons = 9, 6, 1000
    n_items = n_anchors + 2 * n_unique
    sizes = [(2, 3, 4)[j % 3] for j in range(n_items)]
    bank = _bank(sizes, rng)
    names = [f"i{j}" for j in range(n_items)]
    settings: dict[str, Any] = {"n_chains": 4, "n_warmup": 500, "n_draws": 500, "progress": False}
    fits, frames = {}, []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        for m, (mu, sigma) in enumerate([(0.0, 1.0), (0.4, 1.2)]):
            start = n_anchors + m * n_unique
            items = [*range(n_anchors), *range(start, start + n_unique)]
            theta = rng.normal(mu, sigma, n_persons)
            z = theta[:, None] * bank[items, 0] + rng.normal(size=(n_persons, len(items)))
            codes = np.sum(z[:, :, None] + bank[items, 1:] > 0.0, axis=2)  # NaN compares False
            frame = pd.DataFrame(codes.astype(float), columns=[names[j] for j in items])
            fits[f"p{m + 1}"] = gibbs_probit_graded(
                frame, key=jax.random.key(m), n_categories=[sizes[j] for j in items], **settings
            )
            frames.append(frame)
        pooled = gibbs_probit_graded(
            pd.concat(frames, ignore_index=True)[names],
            key=jax.random.key(5),
            n_categories=sizes,
            group=np.repeat(["p1", "p2"], n_persons),
            reference_group="p1",
            **settings,
        )
    for fit in (*fits.values(), pooled):
        assert fit.summary()["rhat"].max() < 1.05
    out = _quiet(results=fits)
    draws = np.concatenate([pooled.a[..., None], pooled.d], axis=-1).reshape(-1, n_items, 4)
    order = [out.item_names.index(name) for name in names]
    mean, sd = draws.mean(axis=0), draws.std(axis=0)
    z = (out.mean[order] - mean) / sd
    ratio = np.sqrt(np.diagonal(out.cov, axis1=1, axis2=2))[order] / sd
    print("|z| max", np.nanmax(np.abs(z)), "link", out.links["p2"].mean(axis=0))
    for label, rows in (("anchors", slice(0, n_anchors)), ("unique", slice(n_anchors, None))):
        print(label, np.nanmedian(ratio[rows, 0]), np.nanmedian(ratio[rows, 1:]))
        print("  range", np.nanmin(ratio[rows]), np.nanmax(ratio[rows]))
        assert abs(np.nanmedian(ratio[rows, 0]) - 1.0) < 0.12, ratio[rows]
        assert abs(np.nanmedian(ratio[rows, 1:]) - 1.0) < 0.12, ratio[rows]
    print("rmse", np.sqrt(np.nanmean((out.mean[order] - bank) ** 2, axis=0)))
    print("rmse pooled", np.sqrt(np.nanmean((mean - bank) ** 2, axis=0)))
    assert np.nanmax(np.abs(z)) < 0.8, z
    np.testing.assert_allclose(out.links["p2"].mean(axis=0), [1.2, 0.4], atol=0.15)
