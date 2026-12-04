"""Experimental logistic Rasch Gibbs sampler (DESIGN.md §43.11; V95g).

The external reference is a long NUTS run of the same model and priors in NumPyro
(``validation/numpyro/v95g_rasch_reference.py``, committed as
``tests/reference/gibbs/v95g_rasch_numpyro.json``).

The sampler runs the shared Pólya–Gamma sweep with one common slope (``Moves(common_slope=True)``):
:math:`\\theta_i=\\tau z_i`, :math:`z_i\\sim N(0,1)`, :math:`a_j=\\tau`. The joint-distribution test
(Geweke, 2004) checks every conditional and the Jacobian of the scale move with one slope.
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
    gibbs_logistic_2pl,
    gibbs_logistic_rasch,
    mcse_mean,
    mcse_sd,
)

PRIOR = _gibbs.Prior(
    slope_mean=jnp.asarray(1.0),
    slope_sd=jnp.asarray(1.0),
    intercept_mean=jnp.asarray(0.0),
    intercept_sd=jnp.asarray(2.0),
)


def _rasch_moves(**kwargs: Any) -> _gibbs.Moves:
    return _gibbs.Moves(logistic=True, common_slope=True, **kwargs)


# --- joint-distribution test -------------------------------------------------------------------


@partial(jax.jit, static_argnames=("moves", "n_iter", "n_persons", "n_items"))
def _successive_conditional(
    key: jax.Array, *, moves: _gibbs.Moves, n_iter: int, n_persons: int, n_items: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Geweke's successive-conditional simulator: y | parameters, then one sweep given y."""
    key_init, key_run = jax.random.split(key)
    k_a, k_d, k_t = jax.random.split(key_init, 3)
    slope = PRIOR.slope_mean + PRIOR.slope_sd * _gibbs.std_normal_above(
        k_a, -PRIOR.slope_mean / PRIOR.slope_sd
    )
    d0 = PRIOR.intercept_mean + PRIOR.intercept_sd * jax.random.normal(k_d, (n_items,))
    init = _gibbs.State(
        theta=jax.random.normal(k_t, (n_persons,)), a=jnp.full(n_items, slope), d=d0
    )
    mask = jnp.ones((n_persons, n_items))

    def step(state: _gibbs.State, k: jax.Array) -> tuple[_gibbs.State, jax.Array]:
        k_y, k_s = jax.random.split(k)
        eta = state.theta[:, None] * state.a[None, :] + state.d[None, :]
        y = (jax.random.uniform(k_y, eta.shape) < jax.nn.sigmoid(eta)).astype(eta.dtype)
        new, _ = _gibbs.sweep(k_s, state, _gibbs.Data(y=y, mask=mask), PRIOR, moves)
        # The slopes stay tied: every entry is the common slope.
        spread = jnp.max(new.a) - jnp.min(new.a)
        return new, jnp.stack([new.a[0], new.d[0], new.theta[0], spread])

    _, out = jax.lax.scan(step, init, jax.random.split(key_run, n_iter))
    assert out.shape[1] == 4
    return out[:, 0], out[:, 1], out[:, 2:]


def _prior_z_scores(moves: _gibbs.Moves, seed: int, n_iter: int = 60_000) -> dict[str, float]:
    """Deviation of the simulator's first and second moments from the prior's, in MCSE units."""
    a, d, rest = (
        np.asarray(v)
        for v in _successive_conditional(
            jax.random.key(seed), moves=moves, n_iter=n_iter, n_persons=12, n_items=3
        )
    )
    z_person, spread = rest[:, 0], rest[:, 1]
    assert np.max(spread) == 0.0
    slope = stats.truncnorm(a=-1.0, b=np.inf, loc=1.0, scale=1.0)
    exact = {
        "a": (float(slope.mean()), float(slope.var())),
        "d": (0.0, 4.0),
        "z": (0.0, 1.0),
    }
    z: dict[str, float] = {}
    for name, draws in (("a", a), ("d", d), ("z", z_person)):
        mean, var = exact[name]
        z[f"{name}_mean"] = float((draws.mean() - mean) / mcse_mean(draws[None, :]))
        sq = (draws - mean) ** 2
        z[f"{name}_var"] = float((sq.mean() - var) / mcse_mean(sq[None, :]))
    # The Rasch person parameter tau * z has the prior's mean 0 (variance E tau^2).
    theta = a * z_person
    z["theta_mean"] = float(theta.mean() / mcse_mean(theta[None, :]))
    sq = theta**2
    second_moment = exact["a"][1] + exact["a"][0] ** 2
    z["theta_var"] = float((sq.mean() - second_moment) / mcse_mean(sq[None, :]))
    return z


@pytest.mark.parametrize(
    "moves",
    [
        # The PG draws make these slower than the probit ones; all slow, as for the logistic 2PL.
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
    z = _prior_z_scores(moves, seed=21)
    assert max(abs(v) for v in z.values()) < 4.0, z


@pytest.mark.slow
def test_joint_distribution_detects_the_2pl_jacobian() -> None:
    # With J slopes the scale move's shape is (N - J)/2; with one common slope it is (N - 1)/2.
    # Using the 2PL shape here (offset -(J - 1)/2 = -1 for J = 3) must fail the test.
    broken = _rasch_moves(
        location=False, scale=True, collapsed_items=False, scale_shape_offset=-1.0
    )
    z = _prior_z_scores(broken, seed=21)
    assert max(abs(v) for v in z.values()) > 8.0, z


def test_interweave_is_refused_with_a_common_slope() -> None:
    state = _gibbs.State(theta=jnp.zeros(4), a=jnp.ones(2), d=jnp.zeros(2))
    data = _gibbs.Data(y=jnp.zeros((4, 2)), mask=jnp.ones((4, 2)))
    moves = _gibbs.Moves(collapsed_items=False, interweave=True, common_slope=True)
    with pytest.raises(SpecificationError, match="interweave"):
        _gibbs.sweep(jax.random.key(0), state, data, PRIOR, moves)


# --- public function ---------------------------------------------------------------------------


def _simulate(
    seed: int, n_persons: int, n_items: int, *, tau: float, slopes: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    theta = rng.normal(0.0, tau, size=n_persons)
    d = rng.normal(0.0, 1.0, n_items)
    prob = stats.logistic.cdf(slopes * theta[:, None] + d)
    y = (rng.uniform(size=(n_persons, n_items)) < prob).astype(float)
    return y, theta, d


# The fast tests share the data shape and the static settings, so the kernel compiles once.
FAST: dict[str, Any] = dict(n_chains=2, n_warmup=20, n_draws=40, store_theta=True)


def _run(y: np.ndarray | pd.DataFrame, **kwargs: Any) -> GibbsResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        return gibbs_logistic_rasch(y, **kwargs)


@pytest.mark.slow
@pytest.mark.parametrize("item_step", ["collapsed", "augmented"])
def test_recovery(item_step: str) -> None:
    y, theta, d = _simulate(31, 1000, 8, tau=1.3)
    res = _run(y, key=jax.random.key(5), n_chains=2, n_warmup=300, n_draws=400, item_step=item_step)
    summary = res.summary()
    assert res.settings["model"] == "rasch"
    assert list(summary.index.get_level_values("parameter").unique()) == ["d", "latent_sd"]
    tau = summary.loc[["latent_sd"]].iloc[0]
    # Recovery against the generating values, which differ from the posterior by sampling error
    # (the sample mean and SD of theta are not exactly 0 and 1.3).
    assert abs(tau["mean"] - np.std(theta)) < 4 * tau["sd"] + 0.05, tau
    centered = summary.loc["d"]["mean"].to_numpy() - (d + theta.mean())
    np.testing.assert_allclose(centered, 0.0, atol=0.25)
    assert np.corrcoef(theta, res.theta_mean)[0, 1] > 0.8
    assert summary["rhat"].max() < 1.05
    np.testing.assert_array_equal(res.a, 1.0)
    if item_step == "collapsed":
        assert np.all(res.item_acceptance > 0.9)
    assert np.all(res.scale_acceptance > 0.9)


@pytest.mark.slow
def test_agrees_with_the_2pl_when_the_slopes_are_one() -> None:
    # With generating slopes 1 and tau = 1, the 2PL's slopes estimate tau and its intercepts the
    # Rasch intercepts. Different models and priors, so the check is loose.
    y, *_ = _simulate(32, 1000, 6, tau=1.0)
    common: dict[str, Any] = dict(key=jax.random.key(6), n_chains=2, n_warmup=300, n_draws=500)
    rasch = _run(y, **common).summary()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        two_pl = gibbs_logistic_2pl(y, **common).summary()
    # Each free 2PL slope departs from tau by its own posterior error, which moves that item's
    # intercept by up to about one posterior SD (largest 1.0 here).
    gap = (rasch.loc["d"]["mean"] - two_pl.loc["d"]["mean"]).abs() / two_pl.loc["d"]["sd"]
    assert gap.max() < 1.5, gap
    assert gap.mean() < 0.6, gap
    tau = rasch.loc[["latent_sd"]].iloc[0]
    assert abs(tau["mean"] - two_pl.loc["a"]["mean"].mean()) < 0.1, (tau, two_pl.loc["a"])


def test_missing_responses_names_and_theta_draws() -> None:
    y, *_ = _simulate(33, 80, 5, tau=1.2)
    y[np.random.default_rng(0).uniform(size=y.shape) < 0.2] = np.nan
    frame = pd.DataFrame(y, columns=[f"q{j}" for j in range(5)])
    res = _run(frame, key=jax.random.key(7), **FAST)
    assert res.item_names == ("q0", "q1", "q2", "q3", "q4")
    assert res.latent_sd is not None
    assert res.latent_sd.shape == (2, 40)
    assert np.all(res.latent_sd > 0.0)
    assert res.a.shape == res.d.shape == (2, 40, 5)
    assert res.theta is not None
    assert res.theta.shape == (2, 40, 80)
    # The reported persons are tau * z: their draws give the stored means and SDs.
    np.testing.assert_allclose(res.theta.mean(axis=(0, 1)), res.theta_mean, atol=1e-10)
    np.testing.assert_allclose(res.theta.std(axis=(0, 1), ddof=1), res.theta_sd, atol=1e-10)
    summary = res.summary()
    assert summary.shape[0] == 6
    assert np.all(np.isfinite(summary.to_numpy()))


def test_same_key_same_draws_and_warning() -> None:
    y, *_ = _simulate(34, 80, 5, tau=1.0)
    with pytest.warns(ExperimentalWarning, match="gibbs_logistic_rasch"):
        first = gibbs_logistic_rasch(y, key=jax.random.key(3), **FAST)
    second = _run(y, key=jax.random.key(3), **FAST)
    assert first.latent_sd is not None and second.latent_sd is not None
    np.testing.assert_array_equal(first.latent_sd, second.latent_sd)
    np.testing.assert_array_equal(first.d, second.d)


def test_specification_errors() -> None:
    y, *_ = _simulate(35, 80, 5, tau=1.0)
    with pytest.raises(SpecificationError, match="0, 1 or missing"):
        _run(y + 1.0, key=jax.random.key(0))
    with pytest.raises(SpecificationError, match="at least two persons"):
        _run(y[:1], key=jax.random.key(0))
    with pytest.raises(SpecificationError, match="item_step"):
        _run(y, key=jax.random.key(0), item_step="asis")
    with pytest.raises(SpecificationError, match="n_draws"):
        _run(y, key=jax.random.key(0), n_draws=0)
    # Fewer persons than items is fine for the Rasch scale move (one slope).
    res = _run(y[:3], key=jax.random.key(0), n_chains=1, n_warmup=1, n_draws=1)
    assert res.latent_sd is not None


# --- V95g: posterior against NUTS (NumPyro) ----------------------------------------------------


@cache
def _reference_fit() -> tuple[dict[str, Any], GibbsResult]:
    path = Path(__file__).parent / "reference" / "gibbs" / "v95g_rasch_numpyro.json"
    ref: dict[str, Any] = json.loads(path.read_text())
    y = np.array(
        [[np.nan if v is None else v for v in row] for row in ref["responses"]], dtype=np.float64
    )
    res = _run(
        y, key=jax.random.key(195), n_chains=4, n_warmup=1000, n_draws=5000, store_theta=True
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
    rhats = ref["latent_sd"]["rhat"] + ref["d"]["rhat"] + ref["theta"]["rhat"]
    assert max(rhats) < 1.01


@pytest.mark.slow
def test_item_posterior_matches_nuts() -> None:
    ref, res = _reference_fit()
    assert res.latent_sd is not None
    for draws, values in ((res.latent_sd[:, :, None], ref["latent_sd"]), (res.d, ref["d"])):
        z_mean, z_sd = _z_scores(draws, values)
        assert np.max(np.abs(z_mean)) < 4.0, z_mean
        assert np.max(np.abs(z_sd)) < 4.0, z_sd


@pytest.mark.slow
def test_person_posterior_matches_nuts() -> None:
    ref, res = _reference_fit()
    assert res.theta is not None
    z_mean, z_sd = _z_scores(res.theta, ref["theta"])
    # 500 persons: a per-person bound of 4.5 MCSE, and the z-scores should look standard normal.
    assert np.max(np.abs(z_mean)) < 4.5
    assert np.max(np.abs(z_sd)) < 4.5
    assert 0.75 < np.mean(z_mean**2) < 1.3
    assert 0.75 < np.mean(z_sd**2) < 1.3
