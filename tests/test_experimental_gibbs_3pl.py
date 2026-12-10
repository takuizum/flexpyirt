r"""Experimental 3PL Gibbs samplers, probit and logistic (DESIGN.md §43.15; V95k).

The external reference is a long NUTS run of the logistic 3PL with the same priors in NumPyro
(``validation/numpyro/v95k_3pl_reference.py``, committed as
``tests/reference/gibbs/v95k_3pl_numpyro.json``).

:math:`P(y_{ij}=1\mid\theta_i)=g_j+(1-g_j)F(a_j\theta_i+d_j)`. The joint-distribution test
(Geweke, 2004) draws :math:`g_j` from its Beta prior and checks the plain sweep on the guessing
indicators (Béguin & Glas, 2001; Sahu, 2002), each group move, the collapsed item step, ASIS, the
joint step on :math:`(a_j,d_j,\mathrm{logit}\,g_j)`, the logistic sweep and several groups; an
indicator draw without :math:`1-g_j` and a joint step without the logit Jacobian must fail it.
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
    GibbsPriors,
    GibbsResult,
    _gibbs,
    gibbs_logistic_3pl,
    gibbs_probit_2pl,
    gibbs_probit_3pl,
    mcse_mean,
    mcse_sd,
)

# A wider guessing prior than the default Beta(5, 17), so that the test sees more of (0, 1).
GUESSING_ALPHA, GUESSING_BETA = 2.0, 5.0
PRIOR = _gibbs.Prior(
    slope_mean=jnp.asarray(1.0),
    slope_sd=jnp.asarray(1.0),
    intercept_mean=jnp.asarray(0.0),
    intercept_sd=jnp.asarray(1.0),
    group_mean_mean=jnp.asarray(0.0),
    group_mean_sd=jnp.asarray(2.0),
    group_sd_mean=jnp.asarray(1.0),
    group_sd_sd=jnp.asarray(1.0),
    guessing_alpha=jnp.asarray(GUESSING_ALPHA),
    guessing_beta=jnp.asarray(GUESSING_BETA),
)
N_ITEMS, N_PERSONS = 3, 8

# Three groups (6 reference persons, two focal groups of 4).
GROUP = jnp.asarray([0] * 6 + [1] * 4 + [2] * 4, dtype=jnp.int32)
GROUP_SIZE = jnp.asarray([6.0, 4.0, 4.0])


def _run(responses: Any, *, logistic: bool = False, **kwargs: Any) -> GibbsResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        if logistic:
            return gibbs_logistic_3pl(responses, **kwargs)
        return gibbs_probit_3pl(responses, **kwargs)


# --- joint-distribution test -------------------------------------------------------------------


def _positive_normal(key: jax.Array, mean: jax.Array, sd: jax.Array, shape: tuple[int, ...]) -> Any:
    return mean + sd * _gibbs.std_normal_above(key, jnp.full(shape, -mean / sd))


@partial(jax.jit, static_argnames=("moves", "n_iter", "grouped"))
def _successive_conditional(
    key: jax.Array, *, moves: _gibbs.Moves, n_iter: int, grouped: bool
) -> jax.Array:
    """Geweke's successive-conditional simulator: y | parameters, then one sweep given y."""
    n_persons = GROUP.shape[0] if grouped else N_PERSONS
    key_init, key_run = jax.random.split(key)
    k_a, k_d, k_g, k_t, k_m, k_s = jax.random.split(key_init, 6)
    init = _gibbs.State(
        theta=jax.random.normal(k_t, (n_persons,)),
        a=_positive_normal(k_a, PRIOR.slope_mean, PRIOR.slope_sd, (N_ITEMS,)),
        d=PRIOR.intercept_mean + PRIOR.intercept_sd * jax.random.normal(k_d, (N_ITEMS,)),
        g=jax.random.beta(k_g, GUESSING_ALPHA, GUESSING_BETA, (N_ITEMS,)),
    )
    data = _gibbs.Data(y=jnp.zeros((n_persons, N_ITEMS)), mask=jnp.ones((n_persons, N_ITEMS)))
    if grouped:
        assert PRIOR.group_mean_mean is not None and PRIOR.group_mean_sd is not None
        assert PRIOR.group_sd_mean is not None and PRIOR.group_sd_sd is not None
        n_groups = GROUP_SIZE.shape[0]
        focal = jnp.arange(n_groups) > 0
        group_mean = jnp.where(
            focal,
            PRIOR.group_mean_mean + PRIOR.group_mean_sd * jax.random.normal(k_m, (n_groups,)),
            0.0,
        )
        group_sd = jnp.where(
            focal, _positive_normal(k_s, PRIOR.group_sd_mean, PRIOR.group_sd_sd, (n_groups,)), 1.0
        )
        init = init._replace(
            theta=group_mean[GROUP] + group_sd[GROUP] * init.theta,
            group_mean=group_mean,
            group_sd=group_sd,
        )
        data = data._replace(group=GROUP, group_size=GROUP_SIZE)

    def step(state: _gibbs.State, k: jax.Array) -> tuple[_gibbs.State, jax.Array]:
        k_y, k_sweep = jax.random.split(k)
        assert state.g is not None
        eta = state.theta[:, None] * state.a[None, :] + state.d[None, :]
        known = jax.nn.sigmoid(eta) if moves.logistic else ndtr(eta)
        p = state.g + (1.0 - state.g) * known
        y = (jax.random.uniform(k_y, eta.shape) < p).astype(eta.dtype)
        new, _ = _gibbs.sweep(k_sweep, state, data._replace(y=y), PRIOR, moves)
        assert new.g is not None
        return new, jnp.stack([new.a[0], new.d[0], new.g[0], new.g[2], new.theta[0]])

    _, out = jax.lax.scan(step, init, jax.random.split(key_run, n_iter))
    return out


def _prior_z_scores(
    moves: _gibbs.Moves, seed: int, n_iter: int = 40_000, grouped: bool = False
) -> dict[str, float]:
    """Deviation of the simulator's first and second moments from the prior's, in MCSE units."""
    out = np.asarray(
        _successive_conditional(jax.random.key(seed), moves=moves, n_iter=n_iter, grouped=grouped)
    )
    slope = stats.truncnorm(a=-1.0, b=np.inf, loc=1.0, scale=1.0)
    guessing = stats.beta(GUESSING_ALPHA, GUESSING_BETA)
    exact = {
        "a": (float(slope.mean()), float(slope.var())),
        "d": (0.0, float(PRIOR.intercept_sd) ** 2),
        "g1": (float(guessing.mean()), float(guessing.var())),
        "g3": (float(guessing.mean()), float(guessing.var())),
        # Person 0 is in the reference group when grouped.
        "theta": (0.0, 1.0),
    }
    z: dict[str, float] = {}
    for column, (name, (mean, var)) in enumerate(exact.items()):
        draws = out[:, column]
        z[f"{name}_mean"] = float((draws.mean() - mean) / mcse_mean(draws[None, :]))
        sq = (draws - mean) ** 2
        z[f"{name}_var"] = float((sq.mean() - var) / mcse_mean(sq[None, :]))
    return z


def _moves(**kwargs: Any) -> _gibbs.Moves:
    settings: dict[str, Any] = dict(
        location=False,
        scale=False,
        collapsed_items=False,
        joint_guessing=False,
        marginal_theta=False,
    )
    settings.update(kwargs)
    return _gibbs.Moves(**settings)


@pytest.mark.parametrize(
    ("moves", "grouped"),
    [
        pytest.param(_moves(), False, marks=pytest.mark.slow),
        pytest.param(_moves(location=True), False, marks=pytest.mark.slow),
        pytest.param(_moves(scale=True), False, marks=pytest.mark.slow),
        pytest.param(_moves(collapsed_items=True), False, marks=pytest.mark.slow),
        pytest.param(_moves(interweave=True), False, marks=pytest.mark.slow),
        pytest.param(_moves(joint_guessing=True), False, marks=pytest.mark.slow),
        pytest.param(
            _moves(location=True, scale=True, collapsed_items=True, joint_guessing=True),
            False,
            marks=pytest.mark.slow,
        ),
        pytest.param(_moves(marginal_theta=True), False, marks=pytest.mark.slow),
        pytest.param(
            _moves(
                location=True,
                scale=True,
                collapsed_items=True,
                joint_guessing=True,
                marginal_theta=True,
            ),
            False,
            marks=pytest.mark.slow,
        ),
        pytest.param(
            _moves(
                location=True,
                scale=True,
                collapsed_items=True,
                joint_guessing=True,
                marginal_theta=True,
                logistic=True,
            ),
            False,
            marks=pytest.mark.slow,
        ),
        pytest.param(
            _moves(
                location=True,
                scale=True,
                collapsed_items=True,
                joint_guessing=True,
                marginal_theta=True,
            ),
            True,
            marks=pytest.mark.slow,
        ),
        pytest.param(_moves(logistic=True), False, marks=pytest.mark.slow),
        pytest.param(
            _moves(
                location=True, scale=True, collapsed_items=True, joint_guessing=True, logistic=True
            ),
            False,
            marks=pytest.mark.slow,
        ),
        pytest.param(
            _moves(location=True, scale=True, collapsed_items=True, joint_guessing=True),
            True,
            marks=pytest.mark.slow,
        ),
    ],
    ids=[
        "plain",
        "location",
        "scale",
        "collapsed",
        "asis",
        "joint",
        "marginal_theta",
        "all_marginal_theta",
        "logistic_all_marginal_theta",
        "groups_all_marginal_theta",
        "all",
        "logistic_plain",
        "logistic_all",
        "groups_all",
    ],
)
def test_joint_distribution(moves: _gibbs.Moves, grouped: bool) -> None:
    z = _prior_z_scores(moves, seed=43, grouped=grouped)
    assert max(abs(v) for v in z.values()) < 4.0, z


@pytest.mark.slow
def test_joint_distribution_detects_indicators_without_the_complement() -> None:
    # P(W = 1 | y = 1) = F / (g + F) instead of F / (g + (1 - g) F).
    z = _prior_z_scores(_moves(guessing_complement=False), seed=43)
    assert max(abs(v) for v in z.values()) > 8.0, z


@pytest.mark.slow
def test_joint_distribution_detects_a_joint_step_without_the_logit_jacobian() -> None:
    # Without the Jacobian the joint step targets Beta(alpha - 1, beta - 1) on g.
    z = _prior_z_scores(_moves(joint_guessing=True, guessing_jacobian=False), seed=43)
    assert max(abs(v) for v in z.values()) > 8.0, z


@pytest.mark.slow
def test_joint_distribution_detects_a_marginal_theta_step_without_the_proposal_ratio() -> None:
    z = _prior_z_scores(_moves(marginal_theta=True, theta_proposal_ratio=False), seed=43)
    assert max(abs(v) for v in z.values()) > 8.0, z


# --- kernel ------------------------------------------------------------------------------------


@pytest.mark.parametrize("logistic", [False, True])
def test_item_log_posterior_is_the_3pl_likelihood(logistic: bool) -> None:
    rng = np.random.default_rng(7)
    theta = rng.normal(size=40)
    y = (rng.uniform(size=40) < 0.6).astype(float)
    observed = rng.uniform(size=40) > 0.1
    cdf = stats.logistic.cdf if logistic else stats.norm.cdf
    guessing = stats.beta(GUESSING_ALPHA, GUESSING_BETA)
    values = []
    for a, d, g in ((0.7, -0.4, 0.2), (1.9, 1.3, 0.05)):
        p = g + (1.0 - g) * cdf(a * theta + d)
        loglik = np.sum(np.where(observed, np.where(y > 0.5, np.log(p), np.log1p(-p)), 0.0))
        # Normal priors without constants; the Beta density times dg/dlambda = g (1 - g).
        prior = -0.5 * (a - 1.0) ** 2 - 0.5 * d**2 + guessing.logpdf(g) + np.log(g * (1 - g))
        value = _gibbs._three_pl_item_log_posterior(
            jnp.asarray([a, d, np.log(g / (1.0 - g))]),
            jnp.asarray(theta),
            jnp.asarray(y),
            jnp.asarray(observed),
            PRIOR,
            logistic,
        )
        values.append((float(value), loglik + prior))
    # Equal up to the Beta normalizing constant, the same for both points.
    (first, first_exact), (second, second_exact) = values
    np.testing.assert_allclose(first - second, first_exact - second_exact, rtol=1e-10)


def test_guessing_is_refused_with_graded_common_slope_or_no_prior() -> None:
    state = _gibbs.State(theta=jnp.zeros(4), a=jnp.ones(3), d=jnp.zeros(3), g=jnp.full(3, 0.2))
    data = _gibbs.Data(y=jnp.zeros((4, 3)), mask=jnp.ones((4, 3)))
    for moves in (_gibbs.Moves(graded=True), _gibbs.Moves(common_slope=True)):
        with pytest.raises(SpecificationError, match="graded or common_slope"):
            _gibbs.sweep(jax.random.key(0), state, data, PRIOR, moves)
    no_prior = PRIOR._replace(guessing_alpha=None, guessing_beta=None)
    with pytest.raises(SpecificationError, match="guessing prior"):
        _gibbs.sweep(jax.random.key(0), state, data, no_prior, _gibbs.Moves())


# --- public functions --------------------------------------------------------------------------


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
    assert res.settings["guessing_step"] == "joint"
    assert res.g is not None and res.g.shape == (4, 1000, 10)
    assert summary["rhat"].max() < 1.1
    assert np.all(res.item_acceptance > 0.5)
    for name, truth in (("a", a), ("d", d), ("g", g)):
        for j, item in enumerate(res.item_names):
            row = summary.loc[name].loc[item]
            assert abs(row["mean"] - truth[j]) < 4 * row["sd"] + 0.05, (name, item, row)
    # Ten 3PL items carry little information about theta (logistic: about 0.79 here).
    assert np.corrcoef(theta, res.theta_mean)[0, 1] > 0.75


@pytest.mark.slow
def test_guessing_near_zero_agrees_with_the_2pl_sampler() -> None:
    # Beta(1, 1e6) holds g near 1e-6, where the 3PL is the 2PL.
    y, _, _, _, _ = _simulate(42, 300, 5)
    priors = GibbsPriors(guessing_alpha=1.0, guessing_beta=1.0e6)
    settings: dict[str, Any] = dict(key=jax.random.key(6), n_warmup=500, n_draws=3000)
    three = _run(y, priors=priors, **settings)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        two = gibbs_probit_2pl(y, priors=priors, **settings)
    assert three.g is not None and three.g.max() < 1e-4
    for name in ("a", "d"):
        first, second = getattr(three, name), getattr(two, name)
        for j in range(first.shape[2]):
            x, w = first[:, :, j], second[:, :, j]
            z_mean = (x.mean() - w.mean()) / np.hypot(mcse_mean(x), mcse_mean(w))
            z_sd = (x.std(ddof=1) - w.std(ddof=1)) / np.hypot(mcse_sd(x), mcse_sd(w))
            assert abs(z_mean) < 4.0 and abs(z_sd) < 4.0, (name, j, z_mean, z_sd)


@pytest.mark.slow
@pytest.mark.parametrize("logistic", [False, True], ids=["probit", "logistic"])
def test_missing_responses_and_names(logistic: bool) -> None:
    y, _, _, _, _ = _simulate(43, 60, 4, logistic=logistic, missing=0.2)
    frame = pd.DataFrame(y, columns=["w", "x", "y", "z"])
    res = _run(
        frame,
        logistic=logistic,
        key=jax.random.key(8),
        n_chains=2,
        n_warmup=20,
        n_draws=30,
        store_theta=True,
        guessing_step="conditional",
    )
    assert res.item_names == ("w", "x", "y", "z")
    assert res.settings["guessing_step"] == "conditional"
    assert res.g is not None and res.g.shape == (2, 30, 4)
    assert np.all((res.g > 0.0) & (res.g < 1.0))
    summary = res.summary()
    assert list(summary.loc["g"].index) == ["w", "x", "y", "z"]
    assert np.all(np.isfinite(summary[["mean", "sd"]].to_numpy()))
    assert res.theta is not None
    np.testing.assert_allclose(res.theta.mean(axis=(0, 1)), res.theta_mean, atol=1e-10)


@pytest.mark.slow
def test_same_key_same_draws_and_warning() -> None:
    y, _, _, _, _ = _simulate(44, 40, 3)
    with pytest.warns(ExperimentalWarning):
        first = gibbs_probit_3pl(y, key=jax.random.key(3), n_chains=2, n_warmup=10, n_draws=20)
    second = _run(y, key=jax.random.key(3), n_chains=2, n_warmup=10, n_draws=20)
    for name in ("a", "d", "g", "theta_mean"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
    with pytest.warns(ExperimentalWarning):
        gibbs_logistic_3pl(y, key=jax.random.key(3), n_chains=1, n_warmup=2, n_draws=2)


def test_specification_errors() -> None:
    y, _, _, _, _ = _simulate(45, 20, 3)
    key = jax.random.key(0)
    with pytest.raises(SpecificationError, match="0, 1 or missing"):
        _run(np.where(y == 1.0, 2.0, y), key=key)
    with pytest.raises(SpecificationError, match="guessing_step"):
        _run(y, guessing_step="both", key=key)
    with pytest.raises(SpecificationError, match="guessing_step"):
        _run(y, logistic=True, guessing_step="both", key=key)
    with pytest.raises(SpecificationError, match="item_step"):
        _run(y, logistic=True, item_step="asis", key=key)
    with pytest.raises(SpecificationError, match="guessing_alpha must be positive"):
        GibbsPriors(guessing_alpha=0.0)
    with pytest.raises(SpecificationError, match="guessing_beta must be finite"):
        GibbsPriors(guessing_beta=float("inf"))
    with pytest.raises(SpecificationError, match="reference_group needs group"):
        _run(y, reference_group="a", key=key)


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
        key=jax.random.key(198),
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
    ref, res = _reference_fit()
    assert ref["meta"]["divergences"] == 0
    assert max(max(ref[b]["rhat"]) for b in ("a", "d", "g", "theta")) < 1.01
    assert res.summary()["rhat"].max() < 1.01


@pytest.mark.slow
@pytest.mark.parametrize("parameter", ["a", "d", "g"])
def test_item_posterior_matches_nuts(parameter: str) -> None:
    ref, res = _reference_fit()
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


# --- mixing on easy items (#263; DESIGN.md §43.22) ----------------------------------------------


@pytest.mark.slow
def test_marginal_theta_step_improves_mixing_and_keeps_the_posterior(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The design of #263 (N = 3000, 12 items, g = 0.2): the easy items are where d and g trade
    # off and the indicators W mix slowly (minimum bulk ESS 28 before the step, about 165 after).
    rng = np.random.default_rng(7)
    n_persons, n_items = 3000, 12
    a = rng.uniform(0.7, 2.0, n_items)
    d = rng.normal(0.0, 1.0, n_items)
    theta = rng.normal(size=n_persons)
    y = rng.random((n_persons, n_items)) < 0.2 + 0.8 * stats.norm.cdf(theta[:, None] * a + d)
    y = y.astype(np.float64)

    def fit() -> GibbsResult:
        return gibbs_probit_3pl(y, key=jax.random.key(70), n_warmup=1500, n_draws=1500, n_chains=4)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        new = fit()
        monkeypatch.setattr(
            "flexpyirt.experimental.gibbs._gibbs.Moves",
            partial(_gibbs.Moves, marginal_theta=False),
        )
        old = fit()

    ess_new = new.summary()["ess_bulk"].min()
    ess_old = old.summary()["ess_bulk"].min()
    assert ess_new > 3.0 * ess_old, (ess_new, ess_old)
    # The posterior is the same: means agree within 4 combined MCSE, true values inside 99% bands.
    for name, truth in (("a", a), ("d", d)):
        x, z = getattr(new, name), getattr(old, name)
        for j in range(n_items):
            se = np.hypot(mcse_mean(x[:, :, j]), mcse_mean(z[:, :, j]))
            assert abs(x[:, :, j].mean() - z[:, :, j].mean()) < 4.0 * se, (name, j)
            lo, hi = np.quantile(x[:, :, j], [0.005, 0.995])
            assert lo < truth[j] < hi, (name, j, lo, truth[j], hi)
