"""Experimental 2PL Gibbs samplers, probit and logistic (DESIGN.md §43; V95 c–e).

The joint-distribution test (Geweke, 2004) alternates a draw of the responses given the parameters
with one sweep given the responses; the parameters must then follow the prior. It checks every
conditional and the Jacobians of the group moves, and a deliberately broken scale move must fail it.
"""

from __future__ import annotations

import warnings
from functools import partial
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
    _gibbs,
    _polya_gamma,
    ess_basic,
    ess_bulk,
    ess_tail,
    gibbs_logistic_2pl,
    gibbs_probit_2pl,
    mcse_mean,
    rhat,
    rhat_basic,
)

PRIOR = _gibbs.Prior(
    slope_mean=jnp.asarray(1.0),
    slope_sd=jnp.asarray(1.0),
    intercept_mean=jnp.asarray(0.0),
    intercept_sd=jnp.asarray(2.0),
)


# --- truncated normal --------------------------------------------------------------------------


@pytest.mark.parametrize("lower", [-40.0, -6.0, -1.0, 0.0, 0.5, 3.0, 8.0, 20.0, 36.0])
def test_std_normal_above_moments(lower: float) -> None:
    n = 200_000
    x = np.asarray(_gibbs.std_normal_above(jax.random.key(1), jnp.full(n, lower)))
    assert np.all(np.isfinite(x))
    assert np.all(x >= min(lower, 37.0))
    exact = stats.truncnorm(a=lower, b=np.inf)
    mean, var = float(exact.mean()), float(exact.var())
    assert abs(x.mean() - mean) < 5.0 * np.sqrt(var / n)
    assert x.var() == pytest.approx(var, rel=0.03)


@pytest.mark.parametrize(
    ("lower", "upper"),
    [
        (-np.inf, np.inf),
        (-1.0, 2.0),
        (0.5, 0.6),
        (3.0, 3.5),
        (8.0, np.inf),
        (-np.inf, -6.0),
        (5.0, 5.0 + 1e-6),
        (-2.0, -1.999),
    ],
)
def test_std_normal_between_moments(lower: float, upper: float) -> None:
    n = 200_000
    x = np.asarray(
        _gibbs.std_normal_between(jax.random.key(2), jnp.full(n, lower), jnp.full(n, upper))
    )
    assert np.all(np.isfinite(x))
    assert np.all((x >= lower) & (x <= upper))
    exact = stats.truncnorm(a=lower, b=upper)
    mean, var = float(exact.mean()), float(exact.var())
    assert abs(x.mean() - mean) < 5.0 * np.sqrt(var / n) + 1e-12
    if upper - lower > 1e-2:  # SciPy's variance is inaccurate for very narrow intervals
        assert x.var() == pytest.approx(var, rel=0.03)
    else:
        assert x.std() < upper - lower


# --- diagnostics -------------------------------------------------------------------------------


def _ar1(rng: np.random.Generator, rho: float, n_chains: int, n: int) -> np.ndarray:
    eps = rng.normal(size=(n_chains, n))
    x = np.empty_like(eps)
    x[:, 0] = eps[:, 0] / np.sqrt(1 - rho**2)
    for t in range(1, n):
        x[:, t] = rho * x[:, t - 1] + eps[:, t]
    return x


def test_diagnostics_iid() -> None:
    x = np.random.default_rng(0).normal(size=(4, 2000))
    assert rhat(x) < 1.01
    assert rhat_basic(x) < 1.01
    assert ess_bulk(x) == pytest.approx(8000, rel=0.15)
    assert ess_basic(x) == pytest.approx(8000, rel=0.15)
    assert ess_tail(x) == pytest.approx(8000, rel=0.25)
    assert mcse_mean(x) == pytest.approx(1 / np.sqrt(8000), rel=0.15)


def test_diagnostics_ar1() -> None:
    rho = 0.9
    x = _ar1(np.random.default_rng(1), rho, 4, 10_000)
    expected = 40_000 * (1 - rho) / (1 + rho)
    assert ess_basic(x) == pytest.approx(expected, rel=0.2)
    assert ess_bulk(x) == pytest.approx(expected, rel=0.2)


def test_diagnostics_flags_unmixed_chains() -> None:
    x = np.random.default_rng(2).normal(size=(4, 1000)) + np.array([0.0, 0.0, 0.0, 1.0])[:, None]
    assert rhat(x) > 1.1
    # Same location, different scale: only the folded part of rank-normalized R-hat sees it.
    y = np.random.default_rng(3).normal(size=(4, 1000)) * np.array([1.0, 1.0, 1.0, 3.0])[:, None]
    assert rhat(y) > 1.05


def test_diagnostics_edge_cases() -> None:
    assert np.isnan(rhat(np.ones((2, 10))))
    assert np.isnan(ess_bulk(np.ones((2, 10))))
    # Odd chain length: the middle draw is dropped when splitting.
    assert np.isfinite(ess_bulk(np.random.default_rng(4).normal(size=(3, 101))))
    with pytest.raises(ValueError, match="shape"):
        rhat(np.zeros((2, 3, 4)))


# --- Pólya–Gamma -------------------------------------------------------------------------------


@pytest.mark.parametrize("c", [0.0, 0.3, 1.0, 2.5, 5.0, 12.0, 40.0, -3.0])
def test_polya_gamma_moments_and_laplace_transform(c: float) -> None:
    n = 200_000
    x = np.asarray(_polya_gamma.polya_gamma(jax.random.key(int(abs(c) * 10)), jnp.full(n, c)))
    assert np.all(x > 0.0)
    mean = float(_polya_gamma.polya_gamma_mean(jnp.asarray(c)))
    var = float(_polya_gamma.polya_gamma_variance(jnp.asarray(c)))
    assert abs(x.mean() - mean) < 4.5 * np.sqrt(var / n)
    # Var of (x - mean)^2 is bounded by the fourth moment; use the sample's.
    sq = (x - mean) ** 2
    assert abs(sq.mean() - var) < 4.5 * sq.std() / np.sqrt(n)
    for s in (0.5, 2.0, 10.0):
        e = np.exp(-s * x)
        exact = float(_polya_gamma.polya_gamma_laplace(jnp.asarray(c), jnp.asarray(s)))
        assert abs(e.mean() - exact) < 4.5 * e.std() / np.sqrt(n), s


def test_polya_gamma_shape_and_closed_forms() -> None:
    c = jnp.arange(6.0).reshape(2, 3)
    assert _polya_gamma.polya_gamma(jax.random.key(0), c).shape == (2, 3)
    assert _polya_gamma.polya_gamma(jax.random.key(0), jnp.zeros(4, dtype=int)).dtype == jnp.float64
    # Series expansions at 0 agree with the closed forms just outside their range.
    for f, edge in (
        (_polya_gamma.polya_gamma_mean, 1e-4),
        (_polya_gamma.polya_gamma_variance, 1e-2),
    ):
        below, above = float(f(jnp.asarray(edge * 0.999))), float(f(jnp.asarray(edge * 1.001)))
        assert below == pytest.approx(above, rel=1e-6)
    assert float(_polya_gamma.polya_gamma_laplace(jnp.asarray(2.0), jnp.asarray(0.0))) == 1.0


# --- joint-distribution test -------------------------------------------------------------------


@partial(jax.jit, static_argnames=("moves", "n_iter", "n_persons", "n_items"))
def _successive_conditional(
    key: jax.Array, *, moves: _gibbs.Moves, n_iter: int, n_persons: int, n_items: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Geweke's successive-conditional simulator: y | parameters, then one sweep given y."""
    key_init, key_run = jax.random.split(key)
    k_a, k_d, k_t = jax.random.split(key_init, 3)
    a0 = PRIOR.slope_mean + PRIOR.slope_sd * _gibbs.std_normal_above(
        k_a, jnp.full(n_items, -PRIOR.slope_mean / PRIOR.slope_sd)
    )
    d0 = PRIOR.intercept_mean + PRIOR.intercept_sd * jax.random.normal(k_d, (n_items,))
    init = _gibbs.State(theta=jax.random.normal(k_t, (n_persons,)), a=a0, d=d0)
    mask = jnp.ones((n_persons, n_items))

    def step(state: _gibbs.State, k: jax.Array) -> tuple[_gibbs.State, jax.Array]:
        k_y, k_s = jax.random.split(k)
        eta = state.theta[:, None] * state.a[None, :] + state.d[None, :]
        prob = jax.nn.sigmoid(eta) if moves.logistic else ndtr(eta)
        y = (jax.random.uniform(k_y, eta.shape) < prob).astype(eta.dtype)
        new, _ = _gibbs.sweep(k_s, state, _gibbs.Data(y=y, mask=mask), PRIOR, moves)
        return new, jnp.stack([new.a[0], new.d[0], new.theta[0]])

    _, out = jax.lax.scan(step, init, jax.random.split(key_run, n_iter))
    return out[:, 0], out[:, 1], out[:, 2]


def _prior_z_scores(moves: _gibbs.Moves, seed: int, n_iter: int = 60_000) -> dict[str, float]:
    """Deviation of the simulator's first and second moments from the prior's, in MCSE units."""
    a, d, theta = (
        np.asarray(v)
        for v in _successive_conditional(
            jax.random.key(seed), moves=moves, n_iter=n_iter, n_persons=12, n_items=3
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


@pytest.mark.parametrize(
    "moves",
    [
        _gibbs.Moves(location=False, scale=False, collapsed_items=False),
        _gibbs.Moves(location=True, scale=False, collapsed_items=False),
        pytest.param(
            _gibbs.Moves(location=False, scale=True, collapsed_items=False), marks=pytest.mark.slow
        ),
        pytest.param(
            _gibbs.Moves(location=False, scale=False, collapsed_items=True), marks=pytest.mark.slow
        ),
        pytest.param(
            _gibbs.Moves(location=True, scale=True, collapsed_items=True), marks=pytest.mark.slow
        ),
        _gibbs.Moves(location=False, scale=False, collapsed_items=False, interweave=True),
        pytest.param(
            _gibbs.Moves(location=True, scale=True, collapsed_items=False, interweave=True),
            marks=pytest.mark.slow,
        ),
        pytest.param(
            _gibbs.Moves(location=False, scale=False, collapsed_items=False, logistic=True),
            marks=pytest.mark.slow,
        ),
        pytest.param(
            _gibbs.Moves(location=True, scale=True, collapsed_items=True, logistic=True),
            marks=pytest.mark.slow,
        ),
    ],
    ids=[
        "plain",
        "location",
        "scale",
        "collapsed",
        "all",
        "asis",
        "asis_moves",
        "logistic",
        "logistic_all",
    ],
)
def test_joint_distribution(moves: _gibbs.Moves) -> None:
    z = _prior_z_scores(moves, seed=11)
    assert max(abs(v) for v in z.values()) < 4.0, z


def test_joint_distribution_detects_a_wrong_jacobian() -> None:
    broken = _gibbs.Moves(location=False, scale=True, collapsed_items=False, scale_shape_offset=2.0)
    z = _prior_z_scores(broken, seed=11)
    assert max(abs(v) for v in z.values()) > 8.0, z


# --- public function ---------------------------------------------------------------------------


def _simulate(
    seed: int, n_persons: int, n_items: int, *, logistic: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=n_persons)
    a = rng.uniform(0.6, 1.8, n_items) * (1.7 if logistic else 1.0)
    d = rng.normal(0.0, 0.8, n_items) * (1.7 if logistic else 1.0)
    eta = theta[:, None] * a + d
    prob = stats.logistic.cdf(eta) if logistic else stats.norm.cdf(eta)
    y = (rng.uniform(size=(n_persons, n_items)) < prob).astype(float)
    return y, theta, a, d


def _run(y: np.ndarray | pd.DataFrame, *, logistic: bool = False, **kwargs: Any) -> object:
    sampler = gibbs_logistic_2pl if logistic else gibbs_probit_2pl
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        return sampler(y, **kwargs)


@pytest.mark.parametrize(
    "item_step",
    [
        pytest.param("collapsed", marks=pytest.mark.slow),
        pytest.param("augmented", marks=pytest.mark.slow),
        pytest.param("asis", marks=pytest.mark.slow),
    ],
)
def test_recovery(item_step: str) -> None:
    y, theta, a, d = _simulate(5, 1500, 8)
    res = _run(y, key=jax.random.key(0), n_chains=2, n_warmup=300, n_draws=400, item_step=item_step)
    summary = res.summary()  # type: ignore[attr-defined]
    np.testing.assert_allclose(summary.loc["a"]["mean"].to_numpy(), a, atol=0.25)
    np.testing.assert_allclose(summary.loc["d"]["mean"].to_numpy(), d, atol=0.2)
    assert np.corrcoef(theta, res.theta_mean)[0, 1] > 0.85  # type: ignore[attr-defined]
    if item_step == "collapsed":
        # The augmented sweep mixes too slowly for this short run (DESIGN.md §43.5).
        assert summary["rhat"].max() < 1.05


@pytest.mark.slow
def test_logistic_recovery_and_item_steps_agree() -> None:
    y, theta, a, d = _simulate(15, 1500, 8, logistic=True)
    common: dict[str, Any] = dict(
        key=jax.random.key(4), n_chains=2, n_warmup=300, n_draws=600, logistic=True
    )
    collapsed = _run(y, item_step="collapsed", **common)
    augmented = _run(y, item_step="augmented", **common)
    summary = collapsed.summary()  # type: ignore[attr-defined]
    assert collapsed.settings["link"] == "logit"  # type: ignore[attr-defined]
    np.testing.assert_allclose(summary.loc["a"]["mean"].to_numpy(), a, atol=0.4)
    np.testing.assert_allclose(summary.loc["d"]["mean"].to_numpy(), d, atol=0.3)
    assert summary["rhat"].max() < 1.05
    assert np.corrcoef(theta, collapsed.theta_mean)[0, 1] > 0.85  # type: ignore[attr-defined]
    # Both item steps target the same posterior: posterior means within a few posterior SDs'
    # worth of Monte Carlo error (the augmented step's ESS is a few hundred here).
    other = augmented.summary()  # type: ignore[attr-defined]
    gap = (summary["mean"] - other["mean"]).abs() / summary["sd"]
    assert gap.max() < 0.35, gap


@pytest.mark.slow
def test_collapsed_step_mixes_better_for_large_slopes() -> None:
    y, *_ = _simulate(6, 1500, 6)
    common: dict[str, Any] = dict(key=jax.random.key(1), n_chains=2, n_warmup=200, n_draws=600)
    augmented = _run(y, item_step="augmented", **common).summary()  # type: ignore[attr-defined]
    collapsed = _run(y, item_step="collapsed", **common).summary()  # type: ignore[attr-defined]
    assert collapsed.loc["a"]["ess_bulk"].min() > 3.0 * augmented.loc["a"]["ess_bulk"].min()


def test_missing_responses_and_names() -> None:
    y, *_ = _simulate(7, 400, 5)
    y[np.random.default_rng(0).uniform(size=y.shape) < 0.2] = np.nan
    frame = pd.DataFrame(y, columns=[f"q{j}" for j in range(5)])
    res = _run(
        frame, key=jax.random.key(2), n_chains=2, n_warmup=100, n_draws=100, store_theta=True
    )
    assert res.item_names == ("q0", "q1", "q2", "q3", "q4")  # type: ignore[attr-defined]
    assert res.a.shape == (2, 100, 5)  # type: ignore[attr-defined]
    assert res.theta.shape == (2, 100, 400)  # type: ignore[attr-defined]
    np.testing.assert_allclose(res.theta.mean(axis=(0, 1)), res.theta_mean, atol=1e-10)  # type: ignore[attr-defined]
    np.testing.assert_allclose(res.theta.std(axis=(0, 1), ddof=1), res.theta_sd, atol=1e-10)  # type: ignore[attr-defined]
    assert np.all(np.isfinite(res.summary().to_numpy()))  # type: ignore[attr-defined]


def test_same_key_same_draws_and_warning() -> None:
    y, *_ = _simulate(8, 100, 4)
    with pytest.warns(ExperimentalWarning):
        first = gibbs_probit_2pl(y, key=jax.random.key(3), n_chains=2, n_warmup=10, n_draws=20)
    second = _run(y, key=jax.random.key(3), n_chains=2, n_warmup=10, n_draws=20)
    np.testing.assert_array_equal(first.a, second.a)  # type: ignore[attr-defined]
    np.testing.assert_array_equal(first.theta_mean, second.theta_mean)  # type: ignore[attr-defined]


def test_specification_errors() -> None:
    y, *_ = _simulate(9, 20, 4)
    with pytest.raises(SpecificationError, match="0, 1 or missing"):
        _run(y + 1.0, key=jax.random.key(0))
    with pytest.raises(SpecificationError, match="more persons than items"):
        _run(y[:4], key=jax.random.key(0))
    with pytest.raises(SpecificationError, match="n_draws"):
        _run(y, key=jax.random.key(0), n_draws=0)
    with pytest.raises(SpecificationError, match="item_step"):
        _run(y, key=jax.random.key(0), item_step="exact")
    with pytest.raises(SpecificationError, match="item_step"):
        _run(y, key=jax.random.key(0), item_step="asis", logistic=True)
    _run(y[:4], key=jax.random.key(0), scale_move=False, n_warmup=2, n_draws=2)


# --- items started in the tail of their conditional (DESIGN.md §43.24) -------------------------


def _tail_problem(
    seed: int, offset: float, logistic: bool = True
) -> tuple[_gibbs.Data, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """1,000 persons and 3 items; the conditional modes and a start ``offset`` farther from 0 in
    every intercept (toward extreme probabilities, where the tail is heavier than the Laplace
    normal's for both links)."""
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=1000)
    a, d = np.array([1.2, 0.9, 1.6]), np.array([0.3, -1.0, 0.8])
    cdf = stats.logistic.cdf if logistic else stats.norm.cdf
    prob = cdf(theta[:, None] * a + d)
    y = (rng.uniform(size=prob.shape) < prob).astype(float)
    data = _gibbs.Data(y=jnp.asarray(y), mask=jnp.ones_like(jnp.asarray(y)))
    th = jnp.asarray(theta)

    def newton(_step: int, b: jax.Array) -> jax.Array:
        _, grad, hess = _gibbs._item_log_posterior(b[:, 0], b[:, 1], th, data, PRIOR, logistic)
        updated: jax.Array = b - jnp.linalg.solve(hess, grad[..., None])[..., 0]
        return updated

    b = jax.lax.fori_loop(0, 30, newton, jnp.stack([jnp.ones(3), jnp.zeros(3)], axis=-1))
    a_hat, d_hat = b[:, 0], b[:, 1]
    return data, th, a_hat, d_hat, a_hat, d_hat + offset * jnp.sign(d_hat)


@pytest.mark.parametrize("logistic", [True, False], ids=["logit", "probit"])
@pytest.mark.parametrize("step", ["two_pl", "factors", "rasch_intercepts"])
def test_item_started_in_the_tail_is_not_frozen(step: str, logistic: bool) -> None:
    """The Laplace normal alone rejects every proposal from an intercept far beyond its
    conditional mode (1.5 logits or 1.0 probits, 17 to 21 posterior SDs for either link).
    Toward extreme probabilities the curvature of the majority responses vanishes
    (sigma(1 - sigma) for the logit; for the probit only the minority responses keep curvature
    1), so the log posterior falls off more slowly than the normal's and the importance ratio p/q
    is astronomically larger at the current value than near the mode. The defensive t component
    bounds that ratio, so the item leaves at once (here in over 75 of 100 draws). This froze
    items in chains of the pooled fit of the consensus calibration study (PR #321)."""
    data, theta, a_hat, d_hat, a_cur, d_cur = _tail_problem(3, 1.5 if logistic else 1.0, logistic)
    keys = jax.random.split(jax.random.key(5), 100)

    def step_once(k: jax.Array, defensive: bool) -> jax.Array:
        state = _gibbs.State(theta=theta, a=a_cur, d=d_cur)
        if step == "two_pl":
            new, _ = _gibbs._collapsed_items(k, state, data, PRIOR, 8, logistic, defensive)
            return new.d
        if step == "factors":
            one = data._replace(slope_mask=jnp.ones((3, 1)))
            state = _gibbs.State(theta=theta[:, None], a=a_cur[:, None], d=d_cur)
            new, _ = _gibbs._collapsed_items_factors(
                k, state, one, PRIOR, 8, logistic, False, defensive
            )
            return new.d
        # The 1-D intercept steps of the common-slope sampler, with the slope held at item 0's.
        state = _gibbs.State(theta=theta, a=jnp.full(3, a_hat[0]), d=d_cur)
        new, _ = _gibbs._collapsed_common_items(k, state, data, PRIOR, 8, logistic, defensive)
        return new.d

    frozen = np.asarray(jax.vmap(partial(step_once, defensive=False))(keys) != d_cur).sum(axis=0)
    assert np.all(frozen == 0), frozen
    moved = np.asarray(jax.vmap(partial(step_once, defensive=True))(keys) != d_cur).sum(axis=0)
    assert np.all(moved > 75), moved
    # The new values are near the mode, not somewhere else in the tail.
    new_d = jax.vmap(partial(step_once, defensive=True))(keys)
    if step != "rasch_intercepts":
        assert float(jnp.max(jnp.abs(jnp.median(new_d, axis=0) - d_hat))) < 0.2


def _graded_tail_problem() -> tuple[_gibbs.Data, jax.Array, jax.Array, jax.Array]:
    """1,000 persons and 4 probit graded items with 4 categories; the conditional modes
    ``(J, 4)`` (slope, thresholds) and the start: every threshold 1.0 farther toward the side
    the item's thresholds already lean to (toward extreme probabilities), 23 to 28 posterior SDs
    of a common shift."""
    rng = np.random.default_rng(3)
    theta = rng.normal(size=1000)
    a = np.array([1.2, 0.9, 1.6, 1.0])
    d = np.array([[1.5, 0.3, -1.0], [0.5, -0.5, -1.8], [2.2, 1.4, 0.6], [-0.2, -1.0, -2.0]])
    at_least = stats.norm.cdf(theta[:, None, None] * a[None, :, None] + d[None])
    y = (rng.uniform(size=(1000, 4, 1)) < at_least).sum(-1).astype(float)
    mask = jnp.ones((4, 3))
    data = _gibbs.Data(y=jnp.asarray(y), mask=jnp.ones((1000, 4)), threshold_mask=mask)
    th = jnp.asarray(theta)
    code = data.y.astype(jnp.int32)
    observed = data.mask > 0.0

    def log_post(b: jax.Array, code_j: jax.Array, observed_j: jax.Array) -> jax.Array:
        return _gibbs._graded_item_log_posterior(b, th, code_j, observed_j, mask[0], PRIOR)

    grad = jax.vmap(jax.grad(log_post), in_axes=(0, 1, 1))
    hess = jax.vmap(jax.hessian(log_post), in_axes=(0, 1, 1))

    def newton(_step: int, b: jax.Array) -> jax.Array:
        step = jnp.linalg.solve(hess(b, code, observed), grad(b, code, observed)[..., None])
        updated: jax.Array = b - step[..., 0]
        return updated

    mode = jax.lax.fori_loop(0, 30, newton, jnp.concatenate([a[:, None], d], axis=1))
    lean = jnp.sign(jnp.mean(mode[:, 1:], axis=1, keepdims=True))
    return data, th, mode, mode.at[:, 1:].add(1.0 * lean)


@pytest.mark.parametrize("step", ["one_factor", "factors"])
def test_graded_item_started_in_the_tail_is_not_frozen(step: str) -> None:
    """The collapsed graded step freezes like the binary ones (DESIGN.md §43.24): with the
    Laplace normal alone an item whose thresholds start 1.0 beyond their modes never moves in
    100 draws, and the defensive mixture moves it in over 75, to near its mode."""
    data, theta, mode, start = _graded_tail_problem()
    keys = jax.random.split(jax.random.key(5), 100)

    def step_once(k: jax.Array, defensive: bool) -> jax.Array:
        if step == "one_factor":
            state = _gibbs.State(theta=theta, a=start[:, 0], d=start[:, 1:])
            new, _ = _gibbs._collapsed_graded_items(k, state, data, PRIOR, 8, True, defensive)
            return new.d[:, 0]
        one = data._replace(slope_mask=jnp.ones((4, 1)))
        state = _gibbs.State(theta=theta[:, None], a=start[:, :1], d=start[:, 1:])
        new, _ = _gibbs._collapsed_graded_items_factors(
            k, state, one, PRIOR, 8, True, False, defensive
        )
        return new.d[:, 0]

    first = start[:, 1]
    frozen = np.asarray(jax.vmap(partial(step_once, defensive=False))(keys) != first).sum(axis=0)
    assert np.all(frozen == 0), frozen
    new_d = jax.vmap(partial(step_once, defensive=True))(keys)
    moved = np.asarray(new_d != first).sum(axis=0)
    assert np.all(moved > 75), moved
    assert float(jnp.max(jnp.abs(jnp.median(new_d, axis=0) - mode[:, 1]))) < 0.2


@pytest.mark.slow
def test_chain_started_in_the_tail_converges() -> None:
    """End to end: chain 0 starts with three intercepts 2.5 logits farther from 0. With the
    Laplace normal alone two of them never move (R-hat 1.86, the chain's item acceptance 0.68
    against 0.96); with the defensive proposal (the default) the chains agree."""
    y, *_ = _simulate(21, 1000, 10, logistic=True)
    data = _gibbs.Data(y=jnp.asarray(y), mask=jnp.ones_like(jnp.asarray(y)))
    from flexpyirt.experimental.gibbs import _initial_states

    inits = _initial_states(jax.random.key(0), y, 2, True)
    inits = inits._replace(d=inits.d.at[0, :3].add(2.5 * jnp.sign(inits.d[0, :3])))
    keys = jax.random.split(jax.random.key(1), 2)
    results = {}
    for defensive in (False, True):
        moves = _gibbs.Moves(logistic=True, defensive_items=defensive)
        out = _gibbs.run_chains(
            keys,
            inits,
            data,
            PRIOR,
            n_warmup=100,
            n_draws=300,
            thin=1,
            moves=moves,
            store_theta=False,
        )
        draws = np.asarray(out.d)
        results[defensive] = (
            max(rhat(draws[:, :, j]) for j in range(10)),
            np.asarray(out.acceptance)[:, 1],
        )
    worst, acceptance = results[False]
    assert worst > 1.5 and acceptance[0] < 0.8, results[False]
    worst, acceptance = results[True]
    assert worst < 1.05 and acceptance.min() > 0.9, results[True]
