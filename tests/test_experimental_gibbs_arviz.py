r"""Conversion of the experimental Gibbs results to ArviZ (DESIGN.md §43.7).

Round trip of every ``GibbsResult`` variant (2PL with groups and stored :math:`\theta`, Rasch,
graded, 3PL, HMC item step, correlated factors, orthogonal factors with groups, correlated factors
with groups, factors with guessing, an exploratory model with an oblique rotation) against the
result's own arrays, and ArviZ's :math:`\hat R`, ESS and summary against the result's own
diagnostics (DESIGN.md §43.8). Skipped without ArviZ, except the error when it is missing.
"""

from __future__ import annotations

import sys
import warnings
from collections.abc import Callable
from functools import cache
from types import ModuleType
from typing import Any

import jax
import numpy as np
import pytest
from scipy import stats

from flexpyirt.errors import MissingDependencyError
from flexpyirt.experimental import (
    ExperimentalWarning,
    GibbsResult,
    gibbs_logistic_rasch,
    gibbs_probit_2pl,
    gibbs_probit_3pl,
    gibbs_probit_graded,
)
from flexpyirt.experimental.diagnostics import ess_bulk, ess_tail, rhat

FAST = {"n_chains": 2, "n_warmup": 60, "n_draws": 80}
N_PERSONS, N_ITEMS = 120, 5
LABELS = np.array(["r", "f1", "f2"])[np.arange(N_PERSONS) % 3]
FACTORS = {"F1": ["item1", "item2", "item3"], "F2": ["item3", "item4", "item5"]}


@pytest.fixture
def az() -> ModuleType:
    module: ModuleType = pytest.importorskip("arviz")
    return module


def _binary(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=(N_PERSONS, 1))
    prob = stats.norm.cdf(theta * rng.uniform(0.7, 1.6, N_ITEMS) + rng.normal(0, 0.7, N_ITEMS))
    y: np.ndarray = (rng.uniform(size=prob.shape) < prob).astype(float)
    return y


def _ordinal(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(N_PERSONS, 1)) + rng.normal(size=(N_PERSONS, N_ITEMS))
    cuts = np.array([-0.8, 0.0, 0.8])
    y = (latent[..., None] > cuts).sum(axis=-1).astype(float)
    y[:, 0] = np.minimum(y[:, 0], 1.0)  # a binary item: thresholds 2 and 3 are padding
    y[:, 1] = np.minimum(y[:, 1], 2.0)
    return y


def _run(sampler: Callable[..., GibbsResult], y: np.ndarray, **kwargs: Any) -> GibbsResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        return sampler(y, key=jax.random.key(1), **FAST, **kwargs)


VARIANTS: dict[str, Callable[[], GibbsResult]] = {
    "2pl_groups_theta": lambda: _run(
        gibbs_probit_2pl, _binary(0), group=LABELS, reference_group="r", store_theta=True
    ),
    "rasch": lambda: _run(gibbs_logistic_rasch, _binary(1)),
    "graded": lambda: _run(gibbs_probit_graded, _ordinal(2)),
    "3pl": lambda: _run(gibbs_probit_3pl, _binary(3)),
    "hmc": lambda: _run(gibbs_probit_2pl, _binary(4), item_step="hmc"),
    "factors_correlated": lambda: _run(
        gibbs_probit_2pl, _binary(5), factors=FACTORS, store_theta=True
    ),
    "factors_orthogonal_groups": lambda: _run(
        gibbs_probit_graded, _ordinal(6), factors=FACTORS, correlated=False, group=LABELS
    ),
    "factors_correlated_groups": lambda: _run(
        gibbs_probit_2pl, _binary(9), factors=FACTORS, group=LABELS, reference_group="r"
    ),
    "factors_guessing": lambda: _run(gibbs_probit_3pl, _binary(10), factors=FACTORS),
    "exploratory_oblique": lambda: _run(
        gibbs_probit_2pl, _binary(11), factors=2, rotation="oblimin", store_theta=True
    ),
}

FAST_VARIANTS = ("2pl_groups_theta", "rasch")
"""Variants run on every push; the others are marked slow (one compilation each, ~10 s)."""


def _pure_gibbs() -> GibbsResult:
    """A run without Metropolis steps on the items, so their draws have no ties (see below)."""
    return _run(
        gibbs_probit_2pl,
        _binary(8),
        item_step="augmented",
        location_move=False,
        scale_move=False,
        group=LABELS,
        reference_group="r",
    )


@cache
def _result(name: str) -> GibbsResult:
    return VARIANTS[name]()


def _groups(data: Any) -> dict[str, Any]:
    """Name -> xarray.Dataset for InferenceData (ArviZ 0.x) and DataTree (1.x)."""
    if hasattr(data, "children"):
        return {name: node.to_dataset() for name, node in data.children.items()}
    return {name: data[name] for name in data.groups()}


@pytest.mark.parametrize(
    "name",
    [
        name if name in FAST_VARIANTS else pytest.param(name, marks=pytest.mark.slow)
        for name in VARIANTS
    ],
)
def test_round_trip(az: ModuleType, name: str) -> None:
    res = _result(name)
    groups = _groups(res.to_inference_data())
    post = groups["posterior"]
    assert post.sizes["chain"] == res.n_chains and post.sizes["draw"] == res.n_draws
    assert list(post["item"].values) == list(res.item_names)

    expected = {
        "a": None if res.latent_sd is not None else res.a,
        "d": res.d,
        "g": res.g,
        "latent_sd": res.latent_sd,
        "group_mean": res.group_mean,
        "group_sd": res.group_sd,
        "factor_correlation": res.factor_correlation,
        "theta": res.theta,
        "loadings": res.loadings,
        "communality": res.communality,
    }
    assert set(post.data_vars) == {k for k, v in expected.items() if v is not None}
    for var, values in expected.items():
        if values is not None:
            np.testing.assert_array_equal(post[var].values, values)
            assert post[var].dims[:2] == ("chain", "draw")

    if res.factor_names is not None:
        assert list(post["factor"].values) == list(res.factor_names)
        assert post["a"].dims == ("chain", "draw", "item", "factor")
        np.testing.assert_array_equal(groups["constant_data"]["slope_mask"].values, res.slope_mask)
    if res.factor_correlation is not None:
        expected_dims: tuple[str, ...] = ("factor", "factor_other")
        if res.factor_correlation.ndim == 5:
            expected_dims = ("group", *expected_dims)
        assert post["factor_correlation"].dims[2:] == expected_dims
    if res.loadings is not None:
        assert post["loadings"].dims == ("chain", "draw", "item", "factor")
        assert post["communality"].dims == ("chain", "draw", "item")
        assert post.attrs["rotation"] == res.settings["rotation"]
    if res.group_names is not None:
        assert list(post["group"].values) == [str(g) for g in res.group_names]
        assert post["group_mean"].dims[2] == "group"
    if res.theta is not None:
        assert post["theta"].dims[2] == "person"
        assert post.sizes["person"] == N_PERSONS
    if res.n_categories is not None:
        assert post["d"].dims == ("chain", "draw", "item", "threshold")
        assert list(post["threshold"].values) == list(range(1, max(res.n_categories)))
        np.testing.assert_array_equal(
            groups["constant_data"]["n_categories"].values, res.n_categories
        )
        assert np.isnan(post["d"].sel(item="item1", threshold=2).values).all()

    stats_ = groups["sample_stats"]
    for var in ("scale_acceptance", "item_acceptance"):
        np.testing.assert_array_equal(stats_[var].values, getattr(res, var))
        assert stats_[var].dims == ("chain",)
    for var in ("group_sd_acceptance", "correlation_acceptance"):
        values = getattr(res, var)
        assert (var in stats_) == (values is not None)
        if values is not None:
            np.testing.assert_array_equal(stats_[var].values, values)
    for var in ("hmc_step_size", "hmc_leapfrog_steps"):
        assert (var in stats_) == (var in res.settings)
        if var in res.settings:
            np.testing.assert_array_equal(stats_[var].values, res.settings[var])
            assert stats_[var].dims == ("chain", "item")

    attrs = post.attrs
    assert attrs["inference_library"] == "flexpyirt"
    assert attrs["model"] == res.settings["model"]
    assert attrs["n_draws"] == res.settings["n_draws"]
    assert attrs["scale_move"] == int(bool(res.settings["scale_move"]))
    assert attrs["prior_slope_sd"] == res.priors.slope_sd
    assert stats_.attrs["model"] == res.settings["model"]


COLUMNS = {
    "mean": "mean",
    "sd": "sd",
    "mcse_mean": "mcse_mean",
    "rhat": "r_hat",
    "ess_bulk": "ess_bulk",
    "ess_tail": "ess_tail",
}
"""Our summary column -> ArviZ's (the same in 0.x and 1.x)."""


def _arviz_1(az: ModuleType) -> bool:
    return int(str(az.__version__).split(".")[0]) >= 1


def test_diagnostics_match_arviz(az: ModuleType) -> None:
    # Ties (repeated values after a rejected Metropolis step) make ArviZ's tail ESS differ from
    # ours and R posterior's: for the upper quantile ArviZ counts x <= q, posterior x >= q.
    res = _pure_gibbs()
    assert len(np.unique(res.a)) == res.a.size and len(np.unique(res.d)) == res.d.size
    data = res.to_inference_data()
    ours = res.summary().to_dict(orient="index")
    if _arviz_1(az):
        # ArviZ 1.x takes the tail-ESS quantiles from stats.ci_prob (default 0.89: the 11% and
        # 89% quantiles); 0.95 gives the 5% and 95% of Vehtari et al. (2021), ArviZ 0.x and ours.
        with az.rc_context({"stats.ci_prob": 0.95}):
            table = az.summary(data, var_names=["a", "d"], round_to="none")
        tail_prob: dict[str, Any] = {"prob": (0.05, 0.95)}
    else:
        table = az.summary(data, var_names=["a", "d"], round_to="none")
        tail_prob = {}
    for item in res.item_names:
        for parameter in ("a", "d"):
            row = table.loc[f"{parameter}[{item}]"]
            for mine, theirs in COLUMNS.items():
                np.testing.assert_allclose(
                    float(row[theirs]),
                    ours[(parameter, item)][mine],
                    rtol=1e-6,
                    err_msg=f"{parameter}[{item}] {mine}",
                )
    # az.rhat and az.ess over a whole variable agree with the diagnostics elementwise.
    rhat_a = np.asarray(az.rhat(data, var_names=["a"])["a"])
    bulk_d = np.asarray(az.ess(data, var_names=["d"], method="bulk")["d"])
    tail_d = np.asarray(az.ess(data, var_names=["d"], method="tail", **tail_prob)["d"])
    for j in range(len(res.item_names)):
        assert rhat_a[j] == pytest.approx(rhat(res.a[:, :, j]), rel=1e-6)
        assert bulk_d[j] == pytest.approx(ess_bulk(res.d[:, :, j]), rel=1e-6)
        assert tail_d[j] == pytest.approx(ess_tail(res.d[:, :, j]), rel=1e-6)
    group_mean = res.group_mean
    assert group_mean is not None
    # The reference group's mean is fixed at 0, whose R-hat is NaN (0/0); take a focal group.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        focal = az.rhat(data, var_names=["group_mean"])["group_mean"].sel(group="f1")
    assert float(focal) == pytest.approx(rhat(group_mean[:, :, 1]), rel=1e-6)


def test_missing_arviz_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    res = _run(gibbs_probit_2pl, _binary(7))
    monkeypatch.setitem(sys.modules, "arviz", None)
    with pytest.raises(MissingDependencyError, match=r"flexpyirt\[arviz\]"):
        res.to_inference_data()
