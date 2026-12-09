r"""Experimental Rasch Gibbs sampler with several groups (DESIGN.md §43.21; V95p).

The external reference is a long NUTS run of the same model and priors in NumPyro
(``validation/numpyro/v95p_rasch_groups_reference.py``, committed as
``tests/reference/gibbs/v95p_rasch_groups_numpyro.json``).

The sampler runs the shared Pólya–Gamma sweep with one common slope :math:`\tau` and the
groups' parameters on the :math:`z` scale: :math:`\theta_i=\tau z_i`,
:math:`z_i\sim N(m_{g(i)},s_{g(i)}^2)` with the reference group at :math:`N(0,1)`, and priors on
:math:`m_g` and :math:`s_g`. The joint-distribution test (Geweke, 2004) checks the population step
and the moves with one slope; two deliberately broken moves must fail it.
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
from scipy import stats

from flexpyirt.errors import SpecificationError
from flexpyirt.experimental import (
    ExperimentalWarning,
    GibbsResult,
    _gibbs,
    gibbs_logistic_rasch,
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

# Three groups: 4 reference persons and two focal groups of 4. With one slope the scale move's
# shape is (n_1 + 2 (G - 1) - 1) / 2 = 3.5; the one-group shape (offset -(G - 1)) gives 1.5.
GROUP = jnp.asarray([0] * 4 + [1] * 4 + [2] * 4, dtype=jnp.int32)
GROUP_SIZE = jnp.asarray([4.0, 4.0, 4.0])
FOCAL_PERSON = 4


def _rasch_moves(**kwargs: Any) -> _gibbs.Moves:
    return _gibbs.Moves(logistic=True, common_slope=True, **kwargs)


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
    # The prior of the state: tau, d, and the z-scale population (m_g, s_g) and persons z_i.
    group_mean = jnp.where(
        focal,
        PRIOR.group_mean_mean + PRIOR.group_mean_sd * jax.random.normal(k_m, (n_groups,)),
        0.0,
    )
    group_sd = jnp.where(
        focal, _positive_normal(k_s, PRIOR.group_sd_mean, PRIOR.group_sd_sd, (n_groups,)), 1.0
    )
    z = group_mean[GROUP] + group_sd[GROUP] * jax.random.normal(k_t, (n_persons,))
    tau = _positive_normal(k_a, PRIOR.slope_mean, PRIOR.slope_sd, ())
    init = _gibbs.State(
        theta=z,
        a=jnp.full(n_items, tau),
        d=PRIOR.intercept_mean + PRIOR.intercept_sd * jax.random.normal(k_d, (n_items,)),
        group_mean=group_mean,
        group_sd=group_sd,
    )
    mask = jnp.ones((n_persons, n_items))

    def step(state: _gibbs.State, k: jax.Array) -> tuple[_gibbs.State, jax.Array]:
        assert state.group_mean is not None and state.group_sd is not None
        k_y, k_sweep = jax.random.split(k)
        eta = state.theta[:, None] * state.a[None, :] + state.d[None, :]
        y = (jax.random.uniform(k_y, eta.shape) < jax.nn.sigmoid(eta)).astype(eta.dtype)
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
                jnp.max(new.a) - jnp.min(new.a),
            ]
        )

    _, out = jax.lax.scan(step, init, jax.random.split(key_run, n_iter))
    return out


def _prior_z_scores(moves: _gibbs.Moves, seed: int, n_iter: int = 60_000) -> dict[str, float]:
    """Deviation of the simulator's first and second moments from the prior's, in MCSE units."""
    out = np.asarray(
        _successive_conditional(jax.random.key(seed), moves=moves, n_iter=n_iter, n_items=3)
    )
    # The reference group stays at N(0, 1) on the z scale, and the slopes stay tied.
    assert np.all(out[:, 6] == 0.0) and np.all(out[:, 7] == 1.0)
    assert np.max(out[:, 8]) == 0.0
    positive = stats.truncnorm(a=-1.0, b=np.inf, loc=1.0, scale=1.0)
    # A focal person: z = m + s e, so E z = 0 and var = s_mu^2 + E s^2.
    focal_var = 4.0 + float(positive.var() + positive.mean() ** 2)
    exact = {
        "tau": (float(positive.mean()), float(positive.var())),
        "d": (0.0, 4.0),
        "z_reference": (0.0, 1.0),
        "z_focal": (0.0, focal_var),
        "group_mean": (0.0, 4.0),
        "group_sd": (float(positive.mean()), float(positive.var())),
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
        # The PG draws make these slow, as for the one-group Rasch sampler.
        pytest.param(
            _rasch_moves(location=False, scale=False, collapsed_items=False),
            marks=pytest.mark.slow,
        ),
        pytest.param(
            _rasch_moves(location=True, scale=False, collapsed_items=False),
            marks=pytest.mark.slow,
        ),
        pytest.param(
            _rasch_moves(location=False, scale=True, collapsed_items=False),
            marks=pytest.mark.slow,
        ),
        pytest.param(
            _rasch_moves(location=False, scale=False, collapsed_items=True),
            marks=pytest.mark.slow,
        ),
        pytest.param(
            _rasch_moves(location=True, scale=True, collapsed_items=True),
            marks=pytest.mark.slow,
        ),
    ],
    ids=["plain", "location", "scale", "collapsed", "all"],
)
def test_joint_distribution(moves: _gibbs.Moves) -> None:
    z = _prior_z_scores(moves, seed=61)
    assert max(abs(v) for v in z.values()) < 4.0, z


@pytest.mark.slow
def test_joint_distribution_detects_a_location_move_that_leaves_the_group_means() -> None:
    # The one-group location move shifts every z but not the focal groups' m_g, which breaks the
    # focal persons' priors N(m_g, s_g^2).
    broken = _rasch_moves(location=True, scale=False, collapsed_items=False, move_group_means=False)
    z = _prior_z_scores(broken, seed=61)
    assert max(abs(v) for v in z.values()) > 8.0, z


@pytest.mark.slow
def test_joint_distribution_detects_the_one_group_jacobian() -> None:
    # The scale move's shape is (n_1 + 2 (G - 1) - 1) / 2; dropping the 2 (G - 1) of the focal
    # groups' m_g and s_g (offset -(G - 1) = -2) must fail the test.
    broken = _rasch_moves(
        location=False, scale=True, collapsed_items=False, scale_shape_offset=-2.0
    )
    z = _prior_z_scores(broken, seed=61)
    assert max(abs(v) for v in z.values()) > 8.0, z


@pytest.mark.slow
def test_one_group_kernel_is_the_plain_kernel() -> None:
    # With G = 1 the grouped code reduces to the one-group Rasch sampler draw for draw.
    rng = np.random.default_rng(4)
    y = jnp.asarray((rng.uniform(size=(20, 4)) < 0.5).astype(float))
    mask = jnp.asarray((rng.uniform(size=(20, 4)) > 0.1).astype(float))
    plain = _gibbs.State(theta=jnp.zeros((2, 20)), a=jnp.ones((2, 4)), d=jnp.zeros((2, 4)))
    grouped = plain._replace(group_mean=jnp.zeros((2, 1)), group_sd=jnp.ones((2, 1)))
    data = _gibbs.Data(y=y, mask=mask)
    data_grouped = data._replace(
        group=jnp.zeros(20, dtype=jnp.int32), group_size=jnp.asarray([20.0])
    )
    common: dict[str, Any] = dict(
        n_warmup=3, n_draws=5, thin=1, moves=_rasch_moves(collapsed_items=False), store_theta=True
    )
    keys = jax.random.split(jax.random.key(0), 2)
    first = _gibbs.run_chains(keys, plain, data, PRIOR, **common)
    second = _gibbs.run_chains(keys, grouped, data_grouped, PRIOR, **common)
    np.testing.assert_allclose(np.asarray(first.a), np.asarray(second.a), rtol=1e-12)
    np.testing.assert_allclose(
        np.asarray(first.theta), np.asarray(second.theta), rtol=1e-12, atol=1e-14
    )
    # The population is reported on the theta scale: the reference column is (0, tau).
    assert second.group_mean is not None and second.group_sd is not None
    np.testing.assert_array_equal(np.asarray(second.group_mean), 0.0)
    np.testing.assert_allclose(np.asarray(second.group_sd)[..., 0], np.asarray(second.a)[..., 0])


# --- public function ---------------------------------------------------------------------------


def _simulate(
    seed: int,
    sizes: tuple[int, ...],
    means: tuple[float, ...],
    sds: tuple[float, ...],
    n_items: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = np.repeat([f"g{g}" for g in range(len(sizes))], sizes)
    theta = np.concatenate([rng.normal(m, s, n) for n, m, s in zip(sizes, means, sds, strict=True)])
    d = np.linspace(-1.5, 1.2, n_items)
    prob = stats.logistic.cdf(theta[:, None] + d)
    y = (rng.uniform(size=prob.shape) < prob).astype(float)
    return y, labels, theta


def _run(y: np.ndarray | pd.DataFrame, **kwargs: Any) -> GibbsResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        return gibbs_logistic_rasch(y, **kwargs)


@pytest.mark.slow
@pytest.mark.parametrize("item_step", ["collapsed", "augmented"])
def test_recovery(item_step: str) -> None:
    means, sds = (0.0, 0.6, -0.5), (1.3, 0.8, 1.7)
    y, labels, theta = _simulate(71, (800, 600, 500), means, sds, 10)
    res = _run(
        y,
        group=labels,
        key=jax.random.key(8),
        n_chains=2,
        n_warmup=300,
        n_draws=500,
        item_step=item_step,
    )
    summary = res.summary()
    assert res.group_names == ("g0", "g1", "g2")
    assert summary["rhat"].max() < 1.05
    # Against the groups' sample moments on the logit scale with the reference group's sample mean
    # as origin (the posterior differs from the generating values by sampling error).
    ref = theta[labels == "g0"]
    tau = summary.loc[["latent_sd"]].iloc[0]
    assert abs(tau["mean"] - ref.std()) < 4 * tau["sd"] + 0.05, tau
    for g in (1, 2):
        sample = theta[labels == f"g{g}"] - ref.mean()
        row_mean = summary.loc["group_mean"].loc[f"g{g}"]
        row_sd = summary.loc["group_sd"].loc[f"g{g}"]
        assert abs(row_mean["mean"] - sample.mean()) < 4 * row_mean["sd"] + 0.05, row_mean
        assert abs(row_sd["mean"] - sample.std()) < 4 * row_sd["sd"] + 0.05, row_sd
    assert np.corrcoef(theta, res.theta_mean)[0, 1] > 0.85
    assert res.group_sd_acceptance is not None and np.all(res.group_sd_acceptance > 0.8)
    assert np.all(res.scale_acceptance > 0.8)


# The fast tests share the data shape and the static settings, so the kernel compiles once.
FAST: dict[str, Any] = dict(n_chains=2, n_warmup=20, n_draws=30, store_theta=True)


@pytest.mark.slow
def test_missing_responses_series_and_reference_group() -> None:
    y, labels, _ = _simulate(72, (40, 30, 30), (0.0, 0.5, -0.5), (1.2, 0.8, 1.4), 5)
    y[np.random.default_rng(1).uniform(size=y.shape) < 0.2] = np.nan
    frame = pd.DataFrame(y, columns=[f"q{j}" for j in range(5)])
    res = _run(frame, group=pd.Series(labels), reference_group="g1", key=jax.random.key(2), **FAST)
    assert res.settings["model"] == "rasch" and res.settings["n_groups"] == 3
    assert res.group_names == ("g1", "g0", "g2")
    assert res.latent_sd is not None and res.group_mean is not None and res.group_sd is not None
    assert res.group_mean.shape == res.group_sd.shape == (2, 30, 3)
    # Theta scale: the reference group's column is (0, tau).
    np.testing.assert_array_equal(res.group_mean[:, :, 0], 0.0)
    np.testing.assert_allclose(res.group_sd[:, :, 0], res.latent_sd, rtol=1e-15)
    assert np.all(res.group_sd > 0.0)
    np.testing.assert_array_equal(res.a, 1.0)
    summary = res.summary()
    parameters = list(summary.index.get_level_values("parameter").unique())
    assert parameters == ["d", "latent_sd", "group_mean", "group_sd"]
    assert list(summary.loc["group_mean"].index) == ["g0", "g2"]
    assert np.all(np.isfinite(summary.to_numpy()))
    assert res.theta is not None
    np.testing.assert_allclose(res.theta.mean(axis=(0, 1)), res.theta_mean, atol=1e-10)


def test_same_key_same_draws_and_warning() -> None:
    y, labels, _ = _simulate(73, (40, 30, 30), (0.0, 0.5, -0.5), (1.2, 0.8, 1.4), 5)
    with pytest.warns(ExperimentalWarning, match="gibbs_logistic_rasch"):
        first = gibbs_logistic_rasch(y, group=labels, key=jax.random.key(3), **FAST)
    second = _run(y, group=labels, key=jax.random.key(3), **FAST)
    assert first.group_mean is not None and second.group_mean is not None
    np.testing.assert_array_equal(first.group_mean, second.group_mean)
    np.testing.assert_array_equal(first.d, second.d)
    np.testing.assert_array_equal(first.theta_mean, second.theta_mean)


def test_specification_errors() -> None:
    y, labels, _ = _simulate(74, (10, 6, 4), (0.0, 0.5, -0.5), (1.0, 0.8, 1.2), 5)
    with pytest.raises(SpecificationError, match="one label per person"):
        _run(y, group=labels[:-1], key=jax.random.key(0))
    with pytest.raises(SpecificationError, match="at least two labels"):
        _run(y, group=np.full(20, "g0"), key=jax.random.key(0))
    with pytest.raises(SpecificationError, match="at least two persons"):
        _run(y, group=np.concatenate([labels[:-1], ["g9"]]), key=jax.random.key(0))
    with pytest.raises(SpecificationError, match="reference_group"):
        _run(y, group=labels, reference_group="g7", key=jax.random.key(0))
    with pytest.raises(SpecificationError, match="needs group"):
        _run(y, reference_group="g0", key=jax.random.key(0))
    # One reference person and more items than persons are fine: the one slope needs
    # n_1 + 2 (G - 1) > 1 only.
    small = np.array(["g0"] + ["g1"] * 2)
    res = _run(y[:3], group=small, key=jax.random.key(0), n_chains=1, n_warmup=1, n_draws=1)
    assert res.group_sd is not None


# --- V95p: posterior against NUTS (NumPyro) ----------------------------------------------------


@cache
def _reference_fit() -> tuple[dict[str, Any], GibbsResult]:
    path = Path(__file__).parent / "reference" / "gibbs" / "v95p_rasch_groups_numpyro.json"
    ref: dict[str, Any] = json.loads(path.read_text())
    y = np.array(
        [[np.nan if v is None else v for v in row] for row in ref["responses"]], dtype=np.float64
    )
    res = _run(
        y,
        group=np.asarray(ref["group"]),
        key=jax.random.key(197),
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
    blocks = ("latent_sd", "d", "group_mean", "group_sd", "theta")
    assert max(max(ref[b]["rhat"]) for b in blocks) < 1.01


@pytest.mark.slow
def test_item_and_population_posterior_matches_nuts() -> None:
    ref, res = _reference_fit()
    assert res.group_names == ("g0", "g1", "g2")
    assert res.latent_sd is not None and res.group_mean is not None and res.group_sd is not None
    for draws, values in (
        (res.latent_sd[:, :, None], ref["latent_sd"]),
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
    # A per-person bound of 4.5 MCSE, and the z-scores should look standard normal.
    assert np.max(np.abs(z_mean)) < 4.5
    assert np.max(np.abs(z_sd)) < 4.5
    assert 0.75 < np.mean(z_mean**2) < 1.3
    assert 0.75 < np.mean(z_sd**2) < 1.3
