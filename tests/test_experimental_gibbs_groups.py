r"""Experimental Gibbs sampler with several groups (DESIGN.md §43.13; V95h).

The external reference is a long NUTS run of the same model and priors in NumPyro
(``validation/numpyro/v95h_groups_reference.py``, committed as
``tests/reference/gibbs/v95h_groups_numpyro.json``).

:math:`\theta_i\sim N(\mu_{g(i)},\sigma_{g(i)}^2)` with the reference group at :math:`N(0,1)`;
the focal groups' means and SDs are drawn after the items, and the location and scale moves carry
them along. The joint-distribution test (Geweke, 2004) checks the population step and the extended
moves (their Jacobians in particular); two deliberately broken moves must fail it.
"""

from __future__ import annotations

import json
import warnings
from functools import cache, partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from jax.scipy.special import ndtr
from scipy import stats

from flexpyirt.errors import SpecificationError
from flexpyirt.experimental import (
    ExperimentalWarning,
    GibbsResult,
    _gibbs,
    gibbs_logistic_2pl,
    gibbs_probit_2pl,
    mcse_mean,
    mcse_sd,
)

PRIOR = _gibbs.Prior(
    slope_mean=jnp.asarray(1.0),
    slope_sd=jnp.asarray(1.0),
    intercept_mean=jnp.asarray(0.0),
    intercept_sd=jnp.asarray(2.0),
    group_mean_mean=jnp.asarray(0.0),
    group_mean_sd=jnp.asarray(2.0),
    group_sd_mean=jnp.asarray(1.0),
    group_sd_sd=jnp.asarray(1.0),
)

# Three groups: 6 reference persons and two focal groups of 4 (the scale move needs
# n_1 + 2 (G - 1) = 10 > J = 3).
GROUP = jnp.asarray([0] * 6 + [1] * 4 + [2] * 4, dtype=jnp.int32)
GROUP_SIZE = jnp.asarray([6.0, 4.0, 4.0])
FOCAL_PERSON = 6


# --- joint-distribution test -------------------------------------------------------------------


def _positive_normal(key: jax.Array, mean: jax.Array, sd: jax.Array, shape: tuple[int, ...]) -> Any:
    return mean + sd * _gibbs.std_normal_above(key, jnp.full(shape, -mean / sd))


@partial(jax.jit, static_argnames=("moves", "n_iter", "n_items"))
def _successive_conditional(
    key: jax.Array, *, moves: _gibbs.Moves, n_iter: int, n_items: int
) -> jax.Array:
    """Geweke's successive-conditional simulator: y | parameters, then one sweep given y."""
    assert PRIOR.group_mean_mean is not None and PRIOR.group_mean_sd is not None
    assert PRIOR.group_sd_mean is not None and PRIOR.group_sd_sd is not None
    n_persons, n_groups = GROUP.shape[0], GROUP_SIZE.shape[0]
    key_init, key_run = jax.random.split(key)
    k_a, k_d, k_m, k_s, k_t = jax.random.split(key_init, 5)
    focal = jnp.arange(n_groups) > 0
    group_mean = jnp.where(
        focal,
        PRIOR.group_mean_mean + PRIOR.group_mean_sd * jax.random.normal(k_m, (n_groups,)),
        0.0,
    )
    group_sd = jnp.where(
        focal, _positive_normal(k_s, PRIOR.group_sd_mean, PRIOR.group_sd_sd, (n_groups,)), 1.0
    )
    theta = group_mean[GROUP] + group_sd[GROUP] * jax.random.normal(k_t, (n_persons,))
    init = _gibbs.State(
        theta=theta,
        a=_positive_normal(k_a, PRIOR.slope_mean, PRIOR.slope_sd, (n_items,)),
        d=PRIOR.intercept_mean + PRIOR.intercept_sd * jax.random.normal(k_d, (n_items,)),
        group_mean=group_mean,
        group_sd=group_sd,
    )
    mask = jnp.ones((n_persons, n_items))

    def step(state: _gibbs.State, k: jax.Array) -> tuple[_gibbs.State, jax.Array]:
        assert state.group_mean is not None and state.group_sd is not None
        k_y, k_sweep = jax.random.split(k)
        eta = state.theta[:, None] * state.a[None, :] + state.d[None, :]
        prob = jax.nn.sigmoid(eta) if moves.logistic else ndtr(eta)
        y = (jax.random.uniform(k_y, eta.shape) < prob).astype(eta.dtype)
        data = _gibbs.Data(y=y, mask=mask, group=GROUP, group_size=GROUP_SIZE)
        new, _ = _gibbs.sweep(k_sweep, state, data, PRIOR, moves)
        assert new.group_mean is not None and new.group_sd is not None
        return new, jnp.stack(
            [
                new.a[0],
                new.d[0],
                new.theta[0],
                new.theta[FOCAL_PERSON],
                new.group_mean[1],
                new.group_sd[1],
                new.group_mean[0],
                new.group_sd[0],
            ]
        )

    _, out = jax.lax.scan(step, init, jax.random.split(key_run, n_iter))
    return out


def _prior_z_scores(moves: _gibbs.Moves, seed: int, n_iter: int = 60_000) -> dict[str, float]:
    """Deviation of the simulator's first and second moments from the prior's, in MCSE units."""
    out = np.asarray(
        _successive_conditional(jax.random.key(seed), moves=moves, n_iter=n_iter, n_items=3)
    )
    # The reference group stays at N(0, 1) exactly.
    assert np.all(out[:, 6] == 0.0) and np.all(out[:, 7] == 1.0)
    slope = stats.truncnorm(a=-1.0, b=np.inf, loc=1.0, scale=1.0)
    group_sd = stats.truncnorm(a=-1.0, b=np.inf, loc=1.0, scale=1.0)
    # A focal person: theta = mu + sigma e, so E theta = 0 and var = s_mu^2 + E sigma^2.
    focal_var = 4.0 + float(group_sd.var() + group_sd.mean() ** 2)
    exact = {
        "a": (float(slope.mean()), float(slope.var())),
        "d": (0.0, 4.0),
        "theta_reference": (0.0, 1.0),
        "theta_focal": (0.0, focal_var),
        "group_mean": (0.0, 4.0),
        "group_sd": (float(group_sd.mean()), float(group_sd.var())),
    }
    z: dict[str, float] = {}
    for column, (name, (mean, var)) in enumerate(exact.items()):
        draws = out[:, column]
        z[f"{name}_mean"] = float((draws.mean() - mean) / mcse_mean(draws[None, :]))
        sq = (draws - mean) ** 2
        z[f"{name}_var"] = float((sq.mean() - var) / mcse_mean(sq[None, :]))
    return z


@pytest.mark.parametrize(
    "moves",
    [
        pytest.param(
            _gibbs.Moves(location=False, scale=False, collapsed_items=False), marks=pytest.mark.slow
        ),
        pytest.param(
            _gibbs.Moves(location=True, scale=False, collapsed_items=False), marks=pytest.mark.slow
        ),
        pytest.param(
            _gibbs.Moves(location=False, scale=True, collapsed_items=False), marks=pytest.mark.slow
        ),
        pytest.param(
            _gibbs.Moves(location=False, scale=False, collapsed_items=True), marks=pytest.mark.slow
        ),
        pytest.param(
            _gibbs.Moves(location=False, scale=False, collapsed_items=False, interweave=True),
            marks=pytest.mark.slow,
        ),
        pytest.param(
            _gibbs.Moves(location=True, scale=True, collapsed_items=True), marks=pytest.mark.slow
        ),
        pytest.param(
            _gibbs.Moves(location=True, scale=True, collapsed_items=True, logistic=True),
            marks=pytest.mark.slow,
        ),
    ],
    ids=["plain", "location", "scale", "collapsed", "asis", "all", "logistic_all"],
)
def test_joint_distribution(moves: _gibbs.Moves) -> None:
    z = _prior_z_scores(moves, seed=41)
    assert max(abs(v) for v in z.values()) < 4.0, z


@pytest.mark.slow
def test_joint_distribution_detects_a_location_move_that_leaves_the_group_means() -> None:
    # The one-group location move shifts every person but not the focal groups' means, which
    # breaks the focal persons' priors N(mu_g, sigma_g^2).
    broken = _gibbs.Moves(location=True, scale=False, collapsed_items=False, move_group_means=False)
    z = _prior_z_scores(broken, seed=41)
    assert max(abs(v) for v in z.values()) > 8.0, z


@pytest.mark.slow
def test_joint_distribution_detects_the_one_group_jacobian() -> None:
    # The scale move's shape is (n_1 + 2 (G - 1) - J) / 2; dropping the 2 (G - 1) from the focal
    # groups' means and SDs (offset -(G - 1) = -2) must fail the test.
    broken = _gibbs.Moves(
        location=False, scale=True, collapsed_items=False, scale_shape_offset=-2.0
    )
    z = _prior_z_scores(broken, seed=41)
    assert max(abs(v) for v in z.values()) > 8.0, z


@pytest.mark.slow
def test_one_group_kernel_is_the_plain_kernel() -> None:
    # With G = 1 the grouped code reduces to the one-group sampler draw for draw.
    rng = np.random.default_rng(3)
    y = jnp.asarray((rng.uniform(size=(20, 4)) < 0.5).astype(float))
    mask = jnp.asarray((rng.uniform(size=(20, 4)) > 0.1).astype(float))
    plain = _gibbs.State(theta=jnp.zeros((2, 20)), a=jnp.ones((2, 4)), d=jnp.zeros((2, 4)))
    grouped = plain._replace(group_mean=jnp.zeros((2, 1)), group_sd=jnp.ones((2, 1)))
    data = _gibbs.Data(y=y, mask=mask)
    data_grouped = data._replace(
        group=jnp.zeros(20, dtype=jnp.int32), group_size=jnp.asarray([20.0])
    )
    common: dict[str, Any] = dict(
        n_warmup=3, n_draws=5, thin=1, moves=_gibbs.Moves(collapsed_items=False), store_theta=True
    )
    keys = jax.random.split(jax.random.key(0), 2)
    first = _gibbs.run_chains(keys, plain, data, PRIOR, **common)
    second = _gibbs.run_chains(keys, grouped, data_grouped, PRIOR, **common)
    np.testing.assert_allclose(np.asarray(first.a), np.asarray(second.a), rtol=1e-12)
    np.testing.assert_allclose(
        np.asarray(first.theta), np.asarray(second.theta), rtol=1e-12, atol=1e-14
    )


def test_groups_are_refused_with_a_common_slope() -> None:
    state = _gibbs.State(
        theta=jnp.zeros(4),
        a=jnp.ones(2),
        d=jnp.zeros(2),
        group_mean=jnp.zeros(2),
        group_sd=jnp.ones(2),
    )
    data = _gibbs.Data(
        y=jnp.zeros((4, 2)),
        mask=jnp.ones((4, 2)),
        group=jnp.asarray([0, 0, 1, 1]),
        group_size=jnp.asarray([2.0, 2.0]),
    )
    with pytest.raises(SpecificationError, match="common_slope"):
        _gibbs.sweep(
            jax.random.key(0), state, data, PRIOR, _gibbs.Moves(common_slope=True, logistic=True)
        )


# --- public functions --------------------------------------------------------------------------


def _simulate(
    seed: int,
    sizes: tuple[int, ...],
    means: tuple[float, ...],
    sds: tuple[float, ...],
    n_items: int,
    *,
    logistic: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = np.repeat([f"g{g}" for g in range(len(sizes))], sizes)
    theta = np.concatenate([rng.normal(m, s, n) for n, m, s in zip(sizes, means, sds, strict=True)])
    scale = 1.7 if logistic else 1.0
    a = rng.uniform(0.6, 1.8, n_items) * scale
    d = rng.normal(0.0, 0.8, n_items) * scale
    eta = theta[:, None] * a + d
    prob = stats.logistic.cdf(eta) if logistic else stats.norm.cdf(eta)
    y = (rng.uniform(size=eta.shape) < prob).astype(float)
    return y, labels, theta


def _run(y: np.ndarray | pd.DataFrame, *, logistic: bool = False, **kwargs: Any) -> GibbsResult:
    sampler = gibbs_logistic_2pl if logistic else gibbs_probit_2pl
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        return sampler(y, **kwargs)


@pytest.mark.slow
@pytest.mark.parametrize("logistic", [False, True], ids=["probit", "logit"])
def test_recovery(logistic: bool) -> None:
    means, sds = (0.0, 0.6, -0.4), (1.0, 0.7, 1.4)
    y, labels, theta = _simulate(51, (800, 600, 500), means, sds, 10, logistic=logistic)
    res = _run(
        y,
        logistic=logistic,
        group=labels,
        key=jax.random.key(6),
        n_chains=2,
        n_warmup=300,
        n_draws=500,
    )
    summary = res.summary()
    assert res.group_names == ("g0", "g1", "g2")
    assert summary["rhat"].max() < 1.05
    # Against the groups' sample moments on the reference group's sample scale (the posterior
    # differs from the generating values by sampling error).
    ref = theta[labels == "g0"]
    for g in (1, 2):
        sample = (theta[labels == f"g{g}"] - ref.mean()) / ref.std()
        row_mean = summary.loc["group_mean"].loc[f"g{g}"]
        row_sd = summary.loc["group_sd"].loc[f"g{g}"]
        assert abs(row_mean["mean"] - sample.mean()) < 4 * row_mean["sd"] + 0.05, row_mean
        assert abs(row_sd["mean"] - sample.std()) < 4 * row_sd["sd"] + 0.05, row_sd
    assert np.corrcoef(theta, res.theta_mean)[0, 1] > 0.85
    assert res.group_sd_acceptance is not None and np.all(res.group_sd_acceptance > 0.8)


# The fast tests share the data shape and the static settings, so the kernel compiles once.
FAST: dict[str, Any] = dict(n_chains=2, n_warmup=20, n_draws=30, store_theta=True)


@pytest.mark.slow
def test_missing_responses_series_and_reference_group() -> None:
    y, labels, _ = _simulate(52, (40, 30, 30), (0.0, 0.5, -0.5), (1.0, 0.8, 1.2), 5)
    y[np.random.default_rng(1).uniform(size=y.shape) < 0.2] = np.nan
    frame = pd.DataFrame(y, columns=[f"q{j}" for j in range(5)])
    res = _run(frame, group=pd.Series(labels), reference_group="g1", key=jax.random.key(2), **FAST)
    assert res.group_names == ("g1", "g0", "g2")
    assert res.group_mean is not None and res.group_sd is not None
    assert res.group_mean.shape == (2, 30, 3)
    np.testing.assert_array_equal(res.group_mean[:, :, 0], 0.0)
    np.testing.assert_array_equal(res.group_sd[:, :, 0], 1.0)
    assert np.all(res.group_sd > 0.0)
    summary = res.summary()
    assert list(summary.loc["group_mean"].index) == ["g0", "g2"]
    assert list(summary.loc["group_sd"].index) == ["g0", "g2"]
    assert np.all(np.isfinite(summary.to_numpy()))
    assert res.theta is not None
    np.testing.assert_allclose(res.theta.mean(axis=(0, 1)), res.theta_mean, atol=1e-10)
    assert res.settings["n_groups"] == 3


def test_same_key_same_draws_and_warning() -> None:
    y, labels, _ = _simulate(53, (40, 30, 30), (0.0, 0.5, -0.5), (1.0, 0.8, 1.2), 5)
    with pytest.warns(ExperimentalWarning):
        first = gibbs_probit_2pl(y, group=labels, key=jax.random.key(3), **FAST)
    second = _run(y, group=labels, key=jax.random.key(3), **FAST)
    np.testing.assert_array_equal(first.a, second.a)
    assert first.group_mean is not None and second.group_mean is not None
    np.testing.assert_array_equal(first.group_mean, second.group_mean)
    np.testing.assert_array_equal(first.theta_mean, second.theta_mean)


def test_specification_errors() -> None:
    y, labels, _ = _simulate(54, (10, 6, 4), (0.0, 0.5, -0.5), (1.0, 0.8, 1.2), 5)
    with pytest.raises(SpecificationError, match="one label per person"):
        _run(y, group=labels[:-1], key=jax.random.key(0))
    with pytest.raises(SpecificationError, match="missing labels"):
        _run(
            y,
            group=np.array([None if i == 3 else v for i, v in enumerate(labels)]),
            key=jax.random.key(0),
        )
    with pytest.raises(SpecificationError, match="at least two labels"):
        _run(y, group=np.full(20, "g0"), key=jax.random.key(0))
    with pytest.raises(SpecificationError, match="at least two persons"):
        _run(y, group=np.concatenate([labels[:-1], ["g9"]]), key=jax.random.key(0))
    with pytest.raises(SpecificationError, match="reference_group"):
        _run(y, group=labels, reference_group="g7", key=jax.random.key(0))
    with pytest.raises(SpecificationError, match="needs group"):
        _run(y, reference_group="g0", key=jax.random.key(0))
    # 2 reference persons + 2 * 2 focal groups = 6 is not above 6 items.
    small = np.array(["g0"] * 2 + ["g1"] * 9 + ["g2"] * 9)
    with pytest.raises(SpecificationError, match="reference-group persons"):
        _run(np.c_[y, y[:, :1]], group=small, key=jax.random.key(0))
    with pytest.raises(SpecificationError, match="group_sd_sd"):
        from flexpyirt.experimental import GibbsPriors

        GibbsPriors(group_sd_sd=0.0)


# --- V95h: posterior against NUTS (NumPyro) ----------------------------------------------------


@cache
def _reference_fit() -> tuple[dict[str, Any], GibbsResult]:
    path = Path(__file__).parent / "reference" / "gibbs" / "v95h_groups_numpyro.json"
    ref: dict[str, Any] = json.loads(path.read_text())
    y = np.array(
        [[np.nan if v is None else v for v in row] for row in ref["responses"]], dtype=np.float64
    )
    res = _run(
        y,
        group=np.asarray(ref["group"]),
        key=jax.random.key(196),
        n_chains=4,
        n_warmup=1000,
        n_draws=5000,
        store_theta=True,
    )
    return ref, res


def _z_scores(draws: np.ndarray, ref: dict[str, list[float]]) -> tuple[np.ndarray, np.ndarray]:
    """Differences of posterior means and SDs in units of the MCSE of the difference."""
    k = draws.shape[2]
    z_mean, z_sd = np.empty(k), np.empty(k)
    for j in range(k):
        x = draws[:, :, j]
        z_mean[j] = (x.mean() - ref["mean"][j]) / np.hypot(mcse_mean(x), ref["mcse_mean"][j])
        z_sd[j] = (x.std(ddof=1) - ref["sd"][j]) / np.hypot(mcse_sd(x), ref["mcse_sd"][j])
    return z_mean, z_sd


@pytest.mark.slow
def test_reference_run_converged() -> None:
    ref, _ = _reference_fit()
    assert ref["meta"]["divergences"] == 0
    blocks = ("a", "d", "group_mean", "group_sd", "theta")
    assert max(max(ref[b]["rhat"]) for b in blocks) < 1.01


@pytest.mark.slow
def test_item_and_population_posterior_matches_nuts() -> None:
    ref, res = _reference_fit()
    assert res.group_names == ("g0", "g1", "g2")
    assert res.group_mean is not None and res.group_sd is not None
    for draws, values in (
        (res.a, ref["a"]),
        (res.d, ref["d"]),
        (res.group_mean[:, :, 1:], ref["group_mean"]),
        (res.group_sd[:, :, 1:], ref["group_sd"]),
    ):
        z_mean, z_sd = _z_scores(draws, values)
        assert np.max(np.abs(z_mean)) < 4.0, z_mean
        assert np.max(np.abs(z_sd)) < 4.0, z_sd


@pytest.mark.slow
def test_person_posterior_matches_nuts() -> None:
    ref, res = _reference_fit()
    assert res.theta is not None
    z_mean, z_sd = _z_scores(res.theta, ref["theta"])
    # 700 persons: a per-person bound of 4.5 MCSE, and the z-scores should look standard normal.
    assert np.max(np.abs(z_mean)) < 4.5
    assert np.max(np.abs(z_sd)) < 4.5
    assert 0.75 < np.mean(z_mean**2) < 1.3
    assert 0.75 < np.mean(z_sd**2) < 1.3
