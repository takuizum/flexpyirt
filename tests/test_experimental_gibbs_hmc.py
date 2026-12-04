"""HMC item step of the experimental 2PL Gibbs samplers (DESIGN.md §43.5; V95c).

The joint-distribution test (Geweke, 2004) runs the HMC sweep with a fixed step size and metric,
as after warm-up; dropping the log-Jacobian of ``u = log a`` must fail it. On simulated data the
posterior means and SDs must agree with the collapsed item step, which targets the same
conditional.
"""

from __future__ import annotations

import warnings
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import ndtr
from scipy import stats

from flexpyirt.errors import SpecificationError
from flexpyirt.experimental import (
    ExperimentalWarning,
    _gibbs,
    _gibbs_hmc,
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
)

# A fixed, non-identity metric and step size, as after warm-up (3 leapfrog steps).
N_ITEMS = 3
FIXED = _gibbs_hmc.Tuning(
    step_size=jnp.full(N_ITEMS, 0.5),
    chol=jnp.broadcast_to(jnp.array([[0.6, 0.0], [0.3, 1.2]]), (N_ITEMS, 2, 2)),
)


# --- leapfrog ----------------------------------------------------------------------------------


@pytest.mark.parametrize("logistic", [False, True])
def test_small_steps_conserve_energy(logistic: bool) -> None:
    """Exact gradients: the acceptance probability tends to 1 as the step size shrinks."""
    rng = np.random.default_rng(0)
    theta = jnp.asarray(rng.normal(size=200))
    a = jnp.asarray(rng.uniform(0.6, 1.8, 5))
    d = jnp.asarray(rng.normal(0.0, 0.8, 5))
    eta = theta[:, None] * a + d
    prob = jax.nn.sigmoid(eta) if logistic else ndtr(eta)
    y = jnp.asarray(rng.uniform(size=eta.shape) < prob, dtype=jnp.float64)
    data = _gibbs.Data(y=y, mask=jnp.ones_like(y))
    state = _gibbs.State(theta=theta, a=a, d=d)
    precision = _gibbs_hmc.item_precision(state, data, PRIOR, logistic)
    chol = jnp.linalg.cholesky(jnp.linalg.inv(precision))
    for step, tol in ((0.05, 1e-2), (0.005, 1e-4)):
        tuning = _gibbs_hmc.Tuning(step_size=jnp.full(5, step), chol=chol)
        _, accept_prob, _ = _gibbs_hmc.hmc_items(
            jax.random.key(1), state, data, PRIOR, tuning, _gibbs_hmc.HMCSettings(), logistic
        )
        assert float(jnp.min(accept_prob)) > 1.0 - tol


# --- joint-distribution test -------------------------------------------------------------------


@partial(jax.jit, static_argnames=("moves", "settings", "n_iter", "n_persons"))
def _successive_conditional(
    key: jax.Array,
    *,
    moves: _gibbs.Moves,
    settings: _gibbs_hmc.HMCSettings,
    n_iter: int,
    n_persons: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Geweke's successive-conditional simulator: y | parameters, then one HMC sweep given y."""
    key_init, key_run = jax.random.split(key)
    k_a, k_d, k_t = jax.random.split(key_init, 3)
    a0 = PRIOR.slope_mean + PRIOR.slope_sd * _gibbs.std_normal_above(
        k_a, jnp.full(N_ITEMS, -PRIOR.slope_mean / PRIOR.slope_sd)
    )
    d0 = PRIOR.intercept_mean + PRIOR.intercept_sd * jax.random.normal(k_d, (N_ITEMS,))
    init = _gibbs.State(theta=jax.random.normal(k_t, (n_persons,)), a=a0, d=d0)
    mask = jnp.ones((n_persons, N_ITEMS))

    def step(state: _gibbs.State, k: jax.Array) -> tuple[_gibbs.State, jax.Array]:
        k_y, k_s = jax.random.split(k)
        eta = state.theta[:, None] * state.a[None, :] + state.d[None, :]
        prob = jax.nn.sigmoid(eta) if moves.logistic else ndtr(eta)
        y = (jax.random.uniform(k_y, eta.shape) < prob).astype(eta.dtype)
        data = _gibbs.Data(y=y, mask=mask)
        new, *_ = _gibbs_hmc.sweep(k_s, state, data, PRIOR, moves, FIXED, settings)
        return new, jnp.stack([new.a[0], new.d[0], new.theta[0]])

    _, out = jax.lax.scan(step, init, jax.random.split(key_run, n_iter))
    return out[:, 0], out[:, 1], out[:, 2]


def _prior_z_scores(
    moves: _gibbs.Moves,
    seed: int,
    settings: _gibbs_hmc.HMCSettings | None = None,
    n_iter: int = 60_000,
) -> dict[str, float]:
    """Deviation of the simulator's first and second moments from the prior's, in MCSE units."""
    a, d, theta = (
        np.asarray(v)
        for v in _successive_conditional(
            jax.random.key(seed),
            moves=moves,
            settings=settings or _gibbs_hmc.HMCSettings(),
            n_iter=n_iter,
            n_persons=12,
        )
    )
    slope = stats.truncnorm(a=-1.0, b=np.inf, loc=1.0, scale=1.0)
    exact = {
        "a": (float(slope.mean()), float(slope.var())),
        "d": (0.0, 4.0),
        "theta": (0.0, 1.0),
    }
    z: dict[str, float] = {}
    for name, draws in (("a", a), ("d", d), ("theta", theta)):
        mean, var = exact[name]
        z[f"{name}_mean"] = float((draws.mean() - mean) / mcse_mean(draws[None, :]))
        sq = (draws - mean) ** 2
        z[f"{name}_var"] = float((sq.mean() - var) / mcse_mean(sq[None, :]))
    return z


@pytest.mark.slow
@pytest.mark.parametrize("logistic", [False, True], ids=["probit", "logit"])
@pytest.mark.parametrize("moves_on", [False, True], ids=["alone", "moves"])
def test_joint_distribution(logistic: bool, moves_on: bool) -> None:
    moves = _gibbs.Moves(location=moves_on, scale=moves_on, logistic=logistic)
    z = _prior_z_scores(moves, seed=11)
    assert max(abs(v) for v in z.values()) < 4.0, z


@pytest.mark.slow
def test_joint_distribution_detects_a_missing_log_jacobian() -> None:
    broken = _gibbs_hmc.HMCSettings(log_jacobian=False)
    moves = _gibbs.Moves(location=False, scale=False)
    z = _prior_z_scores(moves, seed=11, settings=broken)
    assert max(abs(v) for v in z.values()) > 8.0, z


# --- public functions --------------------------------------------------------------------------


def _simulate(seed: int, n_persons: int, n_items: int, *, logistic: bool) -> np.ndarray:
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=n_persons)
    a = rng.uniform(0.6, 1.8, n_items) * (1.7 if logistic else 1.0)
    d = rng.normal(0.0, 0.8, n_items) * (1.7 if logistic else 1.0)
    eta = theta[:, None] * a + d
    prob = stats.logistic.cdf(eta) if logistic else stats.norm.cdf(eta)
    y: np.ndarray = (rng.uniform(size=(n_persons, n_items)) < prob).astype(float)
    return y


def _run(y: np.ndarray, *, logistic: bool = False, **kwargs: Any) -> Any:
    sampler = gibbs_logistic_2pl if logistic else gibbs_probit_2pl
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        return sampler(y, **kwargs)


@pytest.mark.slow
@pytest.mark.parametrize("logistic", [False, True], ids=["probit", "logit"])
def test_agrees_with_collapsed_step(logistic: bool) -> None:
    """Posterior means and SDs within 4 MCSE of the difference (same posterior, both moves)."""
    y = _simulate(21, 500, 6, logistic=logistic)
    common: dict[str, Any] = dict(n_chains=4, n_warmup=400, n_draws=1500, logistic=logistic)
    hmc = _run(y, key=jax.random.key(5), item_step="hmc", **common)
    collapsed = _run(y, key=jax.random.key(6), item_step="collapsed", **common)
    assert hmc.summary()["rhat"].max() < 1.02
    assert hmc.item_acceptance.min() > 0.6
    for name in ("a", "d"):
        x, w = getattr(hmc, name), getattr(collapsed, name)
        for j in range(y.shape[1]):
            xj, wj = x[:, :, j], w[:, :, j]
            z_mean = (xj.mean() - wj.mean()) / np.hypot(mcse_mean(xj), mcse_mean(wj))
            z_sd = (xj.std(ddof=1) - wj.std(ddof=1)) / np.hypot(mcse_sd(xj), mcse_sd(wj))
            assert abs(z_mean) < 4.0, (name, j, z_mean)
            assert abs(z_sd) < 4.0, (name, j, z_sd)


@pytest.mark.slow
def test_same_key_same_draws_and_settings() -> None:
    y = _simulate(8, 120, 4, logistic=False)
    with pytest.warns(ExperimentalWarning):
        first = gibbs_probit_2pl(
            y, key=jax.random.key(3), n_chains=2, n_warmup=20, n_draws=15, item_step="hmc"
        )
    second = _run(y, key=jax.random.key(3), n_chains=2, n_warmup=20, n_draws=15, item_step="hmc")
    np.testing.assert_array_equal(first.a, second.a)
    np.testing.assert_array_equal(first.d, second.d)
    np.testing.assert_array_equal(first.theta_mean, second.theta_mean)
    assert first.settings["item_step"] == "hmc"
    step_size = np.asarray(first.settings["hmc_step_size"])
    steps = np.asarray(first.settings["hmc_leapfrog_steps"])
    assert steps.dtype.kind == "i"
    assert step_size.shape == (2, 4) and np.all(step_size > 0.0)
    assert steps.shape == (2, 4) and np.all((steps >= 1) & (steps <= 32))
    assert np.all((first.item_acceptance > 0.0) & (first.item_acceptance <= 1.0))
    other = _run(y, key=jax.random.key(4), n_chains=2, n_warmup=20, n_draws=15, item_step="hmc")
    assert not np.array_equal(first.a, other.a)


@pytest.mark.slow
def test_logistic_hmc_runs() -> None:
    y = _simulate(9, 120, 4, logistic=True)
    settings: dict[str, Any] = dict(n_chains=2, n_warmup=20, n_draws=10, logistic=True)
    res = _run(y, key=jax.random.key(0), item_step="hmc", **settings)
    assert res.settings["link"] == "logit"
    assert np.all(np.isfinite(res.a)) and np.all(res.a > 0.0)


@pytest.mark.parametrize("logistic", [False, True])
def test_specification_errors(logistic: bool) -> None:
    y = _simulate(9, 40, 4, logistic=logistic)
    with pytest.raises(SpecificationError, match="n_warmup >= 20"):
        _run(y, key=jax.random.key(0), item_step="hmc", n_warmup=19, logistic=logistic)
    with pytest.raises(SpecificationError, match="'hmc'"):
        _run(y, key=jax.random.key(0), item_step="nuts", logistic=logistic)
    with pytest.raises(SpecificationError, match="group or factors"):
        _run(
            y,
            key=jax.random.key(0),
            item_step="hmc",
            group=np.repeat([0, 1], 20),
            scale_move=False,
            logistic=logistic,
        )
    with pytest.raises(SpecificationError, match="group or factors"):
        _run(
            y,
            key=jax.random.key(0),
            item_step="hmc",
            factors={"f1": ["i0", "i1"], "f2": ["i2", "i3"]},
            logistic=logistic,
        )
