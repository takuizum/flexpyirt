"""Unit tests for the parametric and nonparametric bootstrap (DESIGN.md §36, #181).

The comparison with mirt's ``boot.mirt()`` is ``tests/test_mirt_v64_bootstrap.py`` (V64).
"""

from __future__ import annotations

import warnings
from functools import cache

import jax
import numpy as np
import pandas as pd
import pytest

from flexpyirt import BAEM, GRM, BootstrapResult, FitResult, Model, Normal, TwoPL, fit
from flexpyirt._compile import prepare
from flexpyirt.bootstrap import _design_draws, _design_strata
from flexpyirt.errors import FlexpyirtWarning, SpecificationError

ITEMS = [f"i{j}" for j in range(6)]


@cache
def _data() -> pd.DataFrame:
    rng = np.random.default_rng(181)
    a = rng.lognormal(0, 0.25, len(ITEMS))
    d = rng.normal(size=len(ITEMS))
    theta = rng.normal(size=500)
    p = 1 / (1 + np.exp(-(np.outer(theta, a) + d)))
    y = (rng.random(p.shape) < p).astype(float)
    y[rng.random(y.shape) < 0.05] = np.nan
    return pd.DataFrame(y, columns=ITEMS)


@cache
def _fit() -> FitResult:
    return fit(Model.uniform(TwoPL(), items=ITEMS), _data())


@cache
def _boot(kind: str) -> BootstrapResult:
    return _fit().bootstrap(
        _data(),
        n_replicates=60,
        key=jax.random.key(0),
        kind=kind,  # type: ignore[arg-type]
        statistic=lambda f, x: f.loglik,
    )


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["parametric", "nonparametric"])
def test_shapes_and_summary(kind: str) -> None:
    boot = _boot(kind)
    assert boot.n_replicates == 60 and boot.n_converged == 60
    assert boot.replicates.shape == (60, 2 * len(ITEMS))
    assert list(boot.replicates.columns[:2]) == ["i0.a", "i0.d"]
    params = boot.parameters
    assert list(params.columns) == [
        "parameter", "estimate", "se", "boot_mean", "boot_se", "bias", "lower", "upper",
    ]  # fmt: skip
    np.testing.assert_allclose(params["estimate"], _fit()._eta)
    assert (params["lower"] < params["estimate"]).all() and (
        params["upper"] > params["estimate"]
    ).all()
    assert boot.statistics is not None and boot.statistics.shape == (60,)
    assert "BootstrapResult" in boot.summary() and "BootstrapResult" in str(boot)
    assert "<table" in boot._repr_html_()


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["parametric", "nonparametric"])
def test_same_key_same_replicates(kind: str) -> None:
    again = _fit().bootstrap(
        _data(), n_replicates=60, key=jax.random.key(0), kind=kind,  # type: ignore[arg-type]
        statistic=lambda f, x: f.loglik,
    )  # fmt: skip
    pd.testing.assert_frame_equal(again.replicates, _boot(kind).replicates)


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["parametric", "nonparametric"])
def test_bootstrap_spread_close_to_oakes(kind: str) -> None:
    # With N = 500 a slope's sampling distribution has a long right tail, so the replicate SD can
    # exceed the Oakes SE; the robust spread IQR / 1.349 matches it. B = 60 leaves a Monte Carlo
    # error of roughly 15% per parameter.
    boot = _boot(kind)
    reps = boot.replicates.to_numpy()
    spread = (np.quantile(reps, 0.75, axis=0) - np.quantile(reps, 0.25, axis=0)) / 1.349
    ratio = spread / boot.parameters["se"].to_numpy()
    assert 0.8 < float(np.median(ratio)) < 1.25
    assert np.all((ratio > 0.5) & (ratio < 1.8))


@pytest.mark.slow
def test_nonparametric_replicate_is_a_fit_to_resampled_rows() -> None:
    """A replicate's estimates are those of fit() on its resampled data set."""
    captured: list[pd.DataFrame] = []

    def keep(f: FitResult, x: pd.DataFrame) -> float:
        captured.append(x)
        return f.loglik

    boot = _fit().bootstrap(
        _data(), n_replicates=2, key=jax.random.key(3), kind="nonparametric", statistic=keep
    )
    refit = fit(Model.uniform(TwoPL(), items=ITEMS), captured[1], table=_fit().parameters)
    np.testing.assert_allclose(boot.replicates.iloc[0], refit._eta, atol=1e-4)
    assert boot.statistics is not None
    assert boot.statistics[0] == pytest.approx(refit.loglik, abs=1e-6)


def test_parametric_keeps_missing_responses() -> None:
    seen: list[pd.DataFrame] = []

    def keep(f: FitResult, x: pd.DataFrame) -> float:
        seen.append(x)
        return 0.0

    _fit().bootstrap(_data(), n_replicates=2, key=jax.random.key(4), statistic=keep)
    for x in seen[1:]:
        np.testing.assert_array_equal(x.isna().to_numpy(), _data().isna().to_numpy())
        assert not x.equals(_data())


@pytest.mark.slow
def test_p_value_and_interval() -> None:
    boot = _boot("parametric")
    assert boot.statistics is not None and boot.observed is not None
    n_ge = int(np.sum(boot.statistics >= boot.observed))
    assert float(boot.p_value()) == pytest.approx((1 + n_ge) / 61)
    assert float(boot.p_value("less")) == pytest.approx((1 + 60 - n_ge) / 61)
    assert 0 < float(boot.p_value("two_sided")) <= 1
    wide = boot.interval(0.99)
    narrow = boot.interval(0.5)
    assert (wide["lower"] <= narrow["lower"]).all() and (wide["upper"] >= narrow["upper"]).all()


@pytest.mark.slow
def test_multiple_groups_and_polytomous() -> None:
    rng = np.random.default_rng(5)
    n = 300
    theta = np.r_[rng.normal(size=n), rng.normal(0.5, 1.0, n)]
    cuts = np.array([-0.8, 0.0, 0.8])
    data = pd.DataFrame(
        {f"g{j}": (theta[:, None] + rng.normal(0, 0.8, 2 * n)[:, None] > cuts).sum(1) * 1.0
         for j in range(4)}
    )  # fmt: skip
    group = np.repeat(["ref", "foc"], n)
    spec = (
        Model.uniform(GRM(n_categories=4), items=data.columns)
        .with_groups(ref=Normal.standard(), foc=Normal.free())
        .equal_across_groups(items=list(data.columns))
    )
    res = fit(spec, data, group=group)
    boot = res.bootstrap(data, group=group, n_replicates=10, key=jax.random.key(6))
    assert boot.n_converged == 10
    assert "foc.latent.mean" in boot.replicates.columns


def test_errors() -> None:
    res, data = _fit(), _data()
    key = jax.random.key(0)
    with pytest.raises(SpecificationError, match="kind"):
        res.bootstrap(data, key=key, kind="jackknife")  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="n_replicates"):
        res.bootstrap(data, key=key, n_replicates=1)
    with pytest.raises(SpecificationError, match="PRNG key"):
        res.bootstrap(data, key=0)  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="rows"):
        res.bootstrap(data.iloc[:10], key=key)
    with pytest.raises(SpecificationError, match="level"):
        res.bootstrap(data, key=key, level=1.5)
    with pytest.raises(SpecificationError, match="statistic"):
        _boot("nonparametric").__class__.p_value(
            BootstrapResult(
                kind="parametric",
                replicates=pd.DataFrame(),
                converged=np.ones(2, bool),
                parameters=pd.DataFrame(),
                level=0.95,
            )
        )
    weighted = fit(Model.uniform(TwoPL(), items=ITEMS), data, weights=np.ones(len(data)), se=None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(SpecificationError, match="sampling weights"):
            weighted.bootstrap(data, key=key)


# ---- sampling weights and clusters: the design-based bootstrap (DESIGN.md §36.8) ------------


@cache
def _survey() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """A 2PL with 30 clusters of 20, a cluster effect and informative weights."""
    rng = np.random.default_rng(217)
    n_clusters, size = 30, 20
    cluster = np.repeat(np.arange(n_clusters), size)
    theta = rng.normal(0, 0.6, n_clusters)[cluster] + rng.normal(0, 0.8, cluster.size)
    a = rng.lognormal(0, 0.25, len(ITEMS))
    d = rng.normal(size=len(ITEMS))
    p = 1 / (1 + np.exp(-(np.outer(theta, a) + d)))
    y = (rng.random(p.shape) < p).astype(float)
    weights = np.exp(0.5 * theta + rng.normal(0, 0.3, theta.size))
    weights[:5] = 0.0  # ignored, as in fit()
    return pd.DataFrame(y, columns=ITEMS), weights, np.asarray([f"s{c}" for c in cluster])


@cache
def _survey_fit() -> FitResult:
    data, weights, cluster = _survey()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FlexpyirtWarning)
        return fit(
            Model.uniform(TwoPL(), items=ITEMS),
            data,
            weights=weights,
            cluster=cluster,
            se="sandwich",
            method=BAEM(tol=1e-8),
        )


def test_design_draws() -> None:
    """n_h - 1 PSUs drawn per stratum; every row of a PSU gets its count (Rao-Wu-Yue)."""
    strata = np.repeat([0, 1], [6, 9])
    psu = np.r_[np.repeat([0, 1, 2], 2), np.arange(3, 12)]
    counts, factor = _design_draws(jax.random.key(1), strata, psu, 400)
    np.testing.assert_allclose(factor, np.r_[np.full(6, 1.5), np.full(9, 9 / 8)])
    first_rows = np.r_[0, 2, 4]  # one row per PSU of stratum 0
    assert (counts[:, first_rows].sum(axis=1) == 2).all()
    assert (counts[:, 6:].sum(axis=1) == 8).all()
    np.testing.assert_array_equal(counts[:, 0], counts[:, 1])  # same PSU, same count
    # E[r] = (n_h - 1) / n_h, so E[w^(b)] = w (SD of the mean at most 0.05 here).
    np.testing.assert_allclose((counts * factor).mean(axis=0), 1.0, atol=0.2)
    again, _ = _design_draws(jax.random.key(1), strata, psu, 400)
    np.testing.assert_array_equal(again, counts)


def test_design_strata() -> None:
    group = np.array([0, 0, 1, 1])
    np.testing.assert_array_equal(_design_strata(group, np.array([0, 0, 1, 1])), group)
    np.testing.assert_array_equal(_design_strata(group, np.array([0, 1, 0, 1])), np.zeros(4))
    with pytest.raises(SpecificationError, match="two primary sampling units"):
        _design_draws(jax.random.key(0), np.array([0, 0, 1]), np.array([0, 1, 2]), 3)


@pytest.mark.slow
def test_weighted_replicate_is_a_weighted_fit() -> None:
    """A replicate equals fit() with the replicate weights w_i n/(n-1) r_c."""
    data, weights, cluster = _survey()
    res = _survey_fit()
    boot = res.bootstrap(
        data, n_replicates=3, key=jax.random.key(7), kind="nonparametric",
        weights=weights, cluster=cluster,
    )  # fmt: skip
    keep = weights > 0
    spec = Model.uniform(TwoPL(), items=ITEMS)
    codes = prepare(
        spec, data, group=None, item_names=None, table=None, weights=weights, cluster=cluster
    ).cluster
    assert codes is not None
    counts, factor = _design_draws(
        jax.random.key(7), np.zeros(int(keep.sum()), dtype=np.int64), codes, 3
    )
    w_b = weights[keep] * factor * counts[1]
    rows = w_b > 0
    refit = fit(
        spec,
        data[keep][rows],
        weights=w_b[rows],
        table=res.parameters,
        se=None,
        method=BAEM(tol=1e-8),
    )
    np.testing.assert_allclose(boot.replicates.iloc[1], refit._eta, atol=1e-6)


@pytest.mark.slow
def test_design_bootstrap_close_to_cluster_sandwich() -> None:
    """boot_se estimates the design-based variance of fit(se="sandwich") (DESIGN.md §36.8)."""
    data, weights, cluster = _survey()
    boot = _survey_fit().bootstrap(
        data, n_replicates=200, key=jax.random.key(8), kind="nonparametric",
        weights=weights, cluster=cluster,
    )  # fmt: skip
    assert boot.n_converged == 200
    ratio = boot.parameters["boot_se"] / boot.parameters["se"]
    # Monte Carlo error of an SD from 200 replicates: about 5%.
    assert 0.85 < float(np.median(ratio)) < 1.15
    assert np.all((ratio > 0.6) & (ratio < 1.5))


def test_design_bootstrap_errors() -> None:
    data, weights, cluster = _survey()
    res, key = _survey_fit(), jax.random.key(0)
    with pytest.raises(SpecificationError, match="kind='nonparametric'"):
        res.bootstrap(data, key=key, weights=weights, cluster=cluster)
    with pytest.raises(SpecificationError, match="fit's weights"):
        res.bootstrap(data, key=key, kind="nonparametric", weights=2 * weights)
    with pytest.raises(SpecificationError, match="clusters"):
        res.bootstrap(
            data, key=key, kind="nonparametric", weights=weights,
            cluster=np.where(cluster == "s1", "s2", cluster),
        )  # fmt: skip
    with pytest.raises(SpecificationError, match="has none"):
        _fit().bootstrap(_data(), key=key, kind="nonparametric", weights=np.ones(len(_data())))
    with pytest.warns(FlexpyirtWarning, match="cluster="):
        res.bootstrap(data, key=key, n_replicates=2, kind="nonparametric", weights=weights)
