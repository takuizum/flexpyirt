r"""Joint person–item HMC step of the experimental 3PL Gibbs samplers (DESIGN.md §43.23).

``guessing_step="hmc"`` updates :math:`(\boldsymbol\theta,\log\mathbf a,\mathbf d,
\mathrm{logit}\,\mathbf g)` by one static HMC transition with the guessing indicators integrated
out, then the location and scale moves. The joint-distribution test (Geweke, 2004) runs the sweep
with a fixed step size and metric, as after warm-up; dropping the log-Jacobian of
:math:`u=\log a` or of :math:`\lambda=\mathrm{logit}\,g` must fail it.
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
    _gibbs_joint_hmc,
    gibbs_logistic_3pl,
    gibbs_probit_3pl,
    mcse_mean,
    mcse_sd,
)

# A wider guessing prior than the default Beta(5, 17), as in the 3PL tests.
GUESSING_ALPHA, GUESSING_BETA = 2.0, 5.0
PRIOR = _gibbs.Prior(
    slope_mean=jnp.asarray(1.0),
    slope_sd=jnp.asarray(1.0),
    intercept_mean=jnp.asarray(0.0),
    intercept_sd=jnp.asarray(1.0),
    guessing_alpha=jnp.asarray(GUESSING_ALPHA),
    guessing_beta=jnp.asarray(GUESSING_BETA),
)
N_ITEMS, N_PERSONS = 3, 10

# A fixed, non-identity metric and step size, as after warm-up (about 10 leapfrog steps).
FIXED = _gibbs_joint_hmc.JointTuning(
    step_size=jnp.asarray(0.3),
    person_sd=jnp.full(N_PERSONS, 0.9),
    item_chol=jnp.broadcast_to(
        jnp.array([[0.6, 0.0, 0.0], [-0.2, 0.8, 0.0], [0.1, 0.3, 0.9]]), (N_ITEMS, 3, 3)
    ),
)


def _data(
    seed: int, n_persons: int, n_items: int, *, logistic: bool
) -> tuple[_gibbs.Data, _gibbs.State]:
    rng = np.random.default_rng(seed)
    theta = jnp.asarray(rng.normal(size=n_persons))
    a = jnp.asarray(rng.uniform(0.6, 1.8, n_items))
    d = jnp.asarray(rng.normal(0.0, 0.8, n_items))
    g = jnp.asarray(rng.uniform(0.1, 0.3, n_items))
    eta = theta[:, None] * a + d
    known = jax.nn.sigmoid(eta) if logistic else ndtr(eta)
    y = jnp.asarray(rng.uniform(size=eta.shape) < g + (1.0 - g) * known, dtype=jnp.float64)
    mask = jnp.asarray(rng.uniform(size=eta.shape) > 0.1, dtype=jnp.float64)
    data = _gibbs.Data(y=y * mask, mask=mask)
    return data, _gibbs.State(theta=theta, a=a, d=d, g=g)


# --- kernel ------------------------------------------------------------------------------------


@pytest.mark.parametrize("logistic", [False, True], ids=["probit", "logit"])
def test_log_target_is_the_joint_step_target_plus_the_persons(logistic: bool) -> None:
    """The target is item 15's joint-step target per item, plus log a's Jacobian and N(0, 1)."""
    data, state = _data(0, 50, 4, logistic=logistic)
    assert state.g is not None
    lam = jnp.log(state.g) - jnp.log1p(-state.g)
    x = jnp.stack([jnp.log(state.a), state.d, lam], axis=-1)
    settings = _gibbs_joint_hmc.JointHMCSettings()
    value = _gibbs_joint_hmc.log_target(state.theta, x, data, PRIOR, logistic, settings)
    observed = data.mask > 0.0
    expected = sum(
        float(
            _gibbs._three_pl_item_log_posterior(
                jnp.stack([state.a[j], state.d[j], lam[j]]),
                state.theta,
                data.y[:, j],
                observed[:, j],
                PRIOR,
                logistic,
            )
        )
        for j in range(4)
    )
    expected += float(jnp.sum(jnp.log(state.a)) - 0.5 * jnp.sum(state.theta**2))
    np.testing.assert_allclose(float(value), expected, rtol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("logistic", [False, True], ids=["probit", "logit"])
def test_small_steps_conserve_energy(logistic: bool) -> None:
    """Exact gradients: the acceptance probability tends to 1 as the step size shrinks."""
    data, state = _data(1, 100, 4, logistic=logistic)
    settings = _gibbs_joint_hmc.JointHMCSettings(trajectory=0.5, max_steps=4)
    x = _gibbs_joint_hmc._items_to_x(state)
    for step, tol in ((0.02, 2e-2), (0.002, 2e-4)):
        tuning = _gibbs_joint_hmc.curvature_tuning(
            jnp.asarray(step), state.theta, x, data, PRIOR, logistic, settings
        )
        assert bool(jnp.all(jnp.isfinite(tuning.person_sd)))
        assert bool(jnp.all(jnp.isfinite(tuning.item_chol)))
        _, accept_prob, _ = _gibbs_joint_hmc.hmc_step(
            jax.random.key(1), state, data, PRIOR, tuning, settings, logistic
        )
        assert float(accept_prob) > 1.0 - tol


def test_rejection_keeps_the_state_bit_for_bit() -> None:
    """A step size far too large is rejected and leaves every value exactly as it was."""
    data, state = _data(2, 100, 4, logistic=False)
    tuning = _gibbs_joint_hmc.JointTuning(
        step_size=jnp.asarray(50.0),
        person_sd=jnp.ones(100),
        item_chol=jnp.broadcast_to(FIXED.item_chol[0], (4, 3, 3)),
    )
    new, accept_prob, accepted = _gibbs_joint_hmc.hmc_step(
        jax.random.key(3),
        state,
        data,
        PRIOR,
        tuning,
        _gibbs_joint_hmc.JointHMCSettings(max_steps=2),
        False,
    )
    assert float(accepted) == 0.0 and float(accept_prob) < 1e-6
    for name in ("theta", "a", "d", "g"):
        np.testing.assert_array_equal(getattr(new, name), getattr(state, name))


# --- joint-distribution test -------------------------------------------------------------------


def _positive_normal(
    key: jax.Array, mean: jax.Array, sd: jax.Array, shape: tuple[int, ...]
) -> jax.Array:
    return mean + sd * _gibbs.std_normal_above(key, jnp.full(shape, -mean / sd))


@partial(jax.jit, static_argnames=("moves", "settings", "n_iter"))
def _successive_conditional(
    key: jax.Array,
    *,
    moves: _gibbs.Moves,
    settings: _gibbs_joint_hmc.JointHMCSettings,
    n_iter: int,
) -> jax.Array:
    """Geweke's successive-conditional simulator: y | parameters, then one HMC sweep given y."""
    key_init, key_run = jax.random.split(key)
    k_a, k_d, k_g, k_t = jax.random.split(key_init, 4)
    init = _gibbs.State(
        theta=jax.random.normal(k_t, (N_PERSONS,)),
        a=_positive_normal(k_a, PRIOR.slope_mean, PRIOR.slope_sd, (N_ITEMS,)),
        d=PRIOR.intercept_mean + PRIOR.intercept_sd * jax.random.normal(k_d, (N_ITEMS,)),
        g=jax.random.beta(k_g, GUESSING_ALPHA, GUESSING_BETA, (N_ITEMS,)),
    )
    mask = jnp.ones((N_PERSONS, N_ITEMS))

    def step(state: _gibbs.State, k: jax.Array) -> tuple[_gibbs.State, jax.Array]:
        k_y, k_s = jax.random.split(k)
        assert state.g is not None
        eta = state.theta[:, None] * state.a[None, :] + state.d[None, :]
        known = jax.nn.sigmoid(eta) if moves.logistic else ndtr(eta)
        p = state.g + (1.0 - state.g) * known
        y = (jax.random.uniform(k_y, eta.shape) < p).astype(eta.dtype)
        new, _, _ = _gibbs_joint_hmc.sweep(
            k_s, state, _gibbs.Data(y=y, mask=mask), PRIOR, moves, FIXED, settings
        )
        assert new.g is not None
        return new, jnp.stack([new.a[0], new.d[0], new.g[0], new.g[2], new.theta[0]])

    _, out = jax.lax.scan(step, init, jax.random.split(key_run, n_iter))
    return out


def _prior_z_scores(
    moves: _gibbs.Moves,
    seed: int,
    settings: _gibbs_joint_hmc.JointHMCSettings | None = None,
    n_iter: int = 40_000,
) -> dict[str, float]:
    """Deviation of the simulator's first and second moments from the prior's, in MCSE units."""
    out = np.asarray(
        _successive_conditional(
            jax.random.key(seed),
            moves=moves,
            settings=settings or _gibbs_joint_hmc.JointHMCSettings(),
            n_iter=n_iter,
        )
    )
    slope = stats.truncnorm(a=-1.0, b=np.inf, loc=1.0, scale=1.0)
    guessing = stats.beta(GUESSING_ALPHA, GUESSING_BETA)
    exact = {
        "a": (float(slope.mean()), float(slope.var())),
        "d": (0.0, float(PRIOR.intercept_sd) ** 2),
        "g1": (float(guessing.mean()), float(guessing.var())),
        "g3": (float(guessing.mean()), float(guessing.var())),
        "theta": (0.0, 1.0),
    }
    z: dict[str, float] = {}
    for column, (name, (mean, var)) in enumerate(exact.items()):
        draws = out[:, column]
        z[f"{name}_mean"] = float((draws.mean() - mean) / mcse_mean(draws[None, :]))
        sq = (draws - mean) ** 2
        z[f"{name}_var"] = float((sq.mean() - var) / mcse_mean(sq[None, :]))
    return z


@pytest.mark.slow
@pytest.mark.parametrize("logistic", [False, True], ids=["probit", "logit"])
@pytest.mark.parametrize("moves_on", [False, True], ids=["alone", "moves"])
def test_joint_distribution(logistic: bool, moves_on: bool) -> None:
    moves = _gibbs.Moves(location=moves_on, scale=moves_on, logistic=logistic)
    z = _prior_z_scores(moves, seed=21)
    assert max(abs(v) for v in z.values()) < 4.0, z


@pytest.mark.slow
@pytest.mark.parametrize("broken", ["slope_jacobian", "guessing_jacobian"])
def test_joint_distribution_detects_a_missing_jacobian(broken: str) -> None:
    settings = _gibbs_joint_hmc.JointHMCSettings(**{broken: False})
    z = _prior_z_scores(_gibbs.Moves(location=False, scale=False), seed=21, settings=settings)
    assert max(abs(v) for v in z.values()) > 8.0, z


# --- public functions --------------------------------------------------------------------------


def _run(responses: Any, *, logistic: bool = False, **kwargs: Any) -> GibbsResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        sampler = gibbs_logistic_3pl if logistic else gibbs_probit_3pl
        return sampler(responses, guessing_step="hmc", **kwargs)


def _simulate(
    seed: int, n_persons: int, n_items: int, *, logistic: bool = False, missing: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=n_persons)
    a = np.linspace(0.8, 2.0, n_items)
    d = rng.normal(0.0, 1.0, n_items)
    g = np.linspace(0.1, 0.3, n_items)
    eta = theta[:, None] * a + d
    known = stats.logistic.cdf(eta) if logistic else stats.norm.cdf(eta)
    y = (rng.uniform(size=eta.shape) < g + (1.0 - g) * known).astype(np.float64)
    y[rng.uniform(size=y.shape) < missing] = np.nan
    return y, a, d, g, theta


@pytest.mark.slow
@pytest.mark.parametrize("logistic", [False, True], ids=["probit", "logistic"])
def test_recovery(logistic: bool) -> None:
    y, a, d, g, theta = _simulate(41, 1500, 10, logistic=logistic, missing=0.05)
    res = _run(y, logistic=logistic, key=jax.random.key(5), n_warmup=500, n_draws=1000)
    summary = res.summary()
    assert res.settings["model"] == "3pl"
    assert res.settings["guessing_step"] == "hmc"
    assert np.asarray(res.settings["hmc_step_size"]).shape == (4,)
    assert np.all(np.asarray(res.settings["hmc_leapfrog_steps"]) >= 1)
    assert res.g is not None and res.g.shape == (4, 1000, 10)
    assert summary["rhat"].max() < 1.05
    assert np.all((res.item_acceptance > 0.6) & (res.item_acceptance < 0.99))
    for name, truth in (("a", a), ("d", d), ("g", g)):
        for j, item in enumerate(res.item_names):
            row = summary.loc[name].loc[item]
            assert abs(row["mean"] - truth[j]) < 4 * row["sd"] + 0.05, (name, item, row)
    assert np.corrcoef(theta, res.theta_mean)[0, 1] > 0.75


@pytest.mark.slow
def test_same_key_same_draws_and_names() -> None:
    y, _, _, _, _ = _simulate(44, 60, 4, missing=0.1)
    frame = pd.DataFrame(y, columns=["w", "x", "y", "z"])
    settings: dict[str, Any] = dict(
        key=jax.random.key(3), n_chains=2, n_warmup=20, n_draws=20, store_theta=True
    )
    first = _run(frame, **settings)
    second = _run(frame, **settings)
    for name in ("a", "d", "g", "theta", "theta_mean"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
    assert first.item_names == ("w", "x", "y", "z")
    assert first.theta is not None
    np.testing.assert_allclose(first.theta.mean(axis=(0, 1)), first.theta_mean, atol=1e-10)
    assert list(first.summary().loc["g"].index) == ["w", "x", "y", "z"]


def test_specification_errors() -> None:
    y, _, _, _, _ = _simulate(45, 20, 3)
    key = jax.random.key(0)
    with pytest.raises(SpecificationError, match="n_warmup >= 20"):
        _run(y, key=key, n_warmup=10)
    with pytest.raises(SpecificationError, match="not available with group or factors"):
        _run(y, key=key, group=np.repeat([0, 1], 10))
    with pytest.raises(SpecificationError, match="not available with group or factors"):
        _run(y, logistic=True, key=key, factors={"f": ["item1", "item2", "item3"]})
    with pytest.raises(SpecificationError, match="item_step must be left at 'collapsed'"):
        _run(y, key=key, item_step="augmented")
    with pytest.raises(SpecificationError, match="'joint', 'conditional' or 'hmc'"):
        _run_raw(y, key=key, guessing_step="nuts")


def _run_raw(responses: Any, **kwargs: Any) -> GibbsResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        return gibbs_probit_3pl(responses, **kwargs)


# --- V95k: posterior against NUTS (NumPyro) ----------------------------------------------------


@cache
def _reference_fit() -> tuple[dict[str, Any], GibbsResult]:
    path = Path(__file__).parent / "reference" / "gibbs" / "v95k_3pl_numpyro.json"
    ref: dict[str, Any] = json.loads(path.read_text())
    y = np.array(
        [[np.nan if v is None else v for v in row] for row in ref["responses"]], dtype=np.float64
    )
    res = _run(
        y,
        logistic=True,
        key=jax.random.key(199),
        n_chains=4,
        n_warmup=1000,
        n_draws=2500,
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
@pytest.mark.parametrize("parameter", ["a", "d", "g"])
def test_item_posterior_matches_nuts(parameter: str) -> None:
    ref, res = _reference_fit()
    assert res.summary()["rhat"].max() < 1.01
    z_mean, z_sd = _z_scores(getattr(res, parameter), ref[parameter])
    assert np.max(np.abs(z_mean)) < 4.0, z_mean
    assert np.max(np.abs(z_sd)) < 4.0, z_sd


@pytest.mark.slow
def test_person_posterior_matches_nuts() -> None:
    ref, res = _reference_fit()
    assert res.theta is not None
    step = ref["meta"]["person_step"]
    z_mean, z_sd = _z_scores(res.theta[:, :, ::step], ref["theta"])
    # 120 persons: a per-person bound of 4.5 MCSE, and the z-scores should look standard normal.
    assert np.max(np.abs(z_mean)) < 4.5
    assert np.max(np.abs(z_sd)) < 4.5
    assert 0.6 < np.mean(z_mean**2) < 1.5
    assert 0.6 < np.mean(z_sd**2) < 1.5
