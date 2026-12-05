r"""Experimental Gibbs sampler with several factors and 3PL guessing (DESIGN.md §43.18; V95n).

The external reference is a long NUTS run of the same model and priors in NumPyro
(``validation/numpyro/v95n_factors_3pl_reference.py``, committed as
``tests/reference/gibbs/v95n_factors_3pl_numpyro.json``).

:math:`P(y_{ij}=1\mid\boldsymbol\theta_i)=g_j+(1-g_j)F(\mathbf a_j^\top\boldsymbol\theta_i+d_j)`
with a confirmatory pattern of free slopes, :math:`\boldsymbol\theta_i\sim N(\mathbf 0,
\boldsymbol\Phi)` and :math:`g_j\sim\mathrm{Beta}(\alpha_g,\beta_g)`. The joint-distribution test
(Geweke, 2004) draws every parameter from its prior (:math:`\boldsymbol\Phi` from the LKJ prior by
the C-vine method) and checks the sweep given the guessing indicators (Béguin & Glas, 2001; Sahu,
2002), each move, the collapsed step, the joint step on
:math:`(\mathbf a_j,d_j,\mathrm{logit}\,g_j)` with masked slopes and everything together, for both
links and for correlated, orthogonal and grouped factors. Indicators drawn from the first factor
only and a joint step that checks the sign of the first slope only must fail it. With one factor
the sweep must give the draws of the one-factor 3PL.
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
import pytest
from jax.scipy.special import ndtr
from scipy import stats

from flexpyirt.errors import IdentificationError, SpecificationError
from flexpyirt.experimental import (
    ExperimentalWarning,
    GibbsResult,
    _gibbs,
    gibbs_logistic_3pl,
    gibbs_probit_3pl,
    mcse_mean,
    mcse_sd,
)

# A wider guessing prior than the default Beta(5, 17), as in the one-factor 3PL tests.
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
    correlation_concentration=jnp.asarray(1.0),
)

# Two factors: two items each and a cross-loading item, so three items on each factor.
SLOPE_MASK = jnp.asarray([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 1.0]])
N_PERSONS = 10

# Three groups (8 reference persons, two focal groups of 4) for orthogonal factors.
GROUP = jnp.asarray([0] * 8 + [1] * 4 + [2] * 4, dtype=jnp.int32)
GROUP_SIZE = jnp.asarray([8.0, 4.0, 4.0])


def _quiet(logistic: bool, *args: Any, **kwargs: Any) -> GibbsResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        function = gibbs_logistic_3pl if logistic else gibbs_probit_3pl
        result: GibbsResult = function(*args, **kwargs)
    return result


# --- joint-distribution test -------------------------------------------------------------------


def _positive_normal(key: jax.Array, mean: jax.Array, sd: jax.Array, shape: tuple[int, ...]) -> Any:
    return mean + sd * _gibbs.std_normal_above(key, jnp.full(shape, -mean / sd))


def _lkj_draw(key: jax.Array, n_factors: int) -> jax.Array:
    """LKJ(1) draw by the C-vine method: (z + 1) / 2 ~ Beta(1 + (K - 1 - k) / 2, same)."""
    pairs = _gibbs._partial_correlation_pairs(n_factors)
    shape = jnp.asarray([1.0 + (n_factors - 2 - k) / 2.0 for k, _ in pairs])
    z = 2.0 * jax.random.beta(key, shape, shape) - 1.0
    chol = _gibbs._cholesky_from_partial_correlations(z, n_factors)
    return chol @ chol.T


@partial(jax.jit, static_argnames=("moves", "n_iter", "variant"))
def _successive_conditional(
    key: jax.Array, *, moves: _gibbs.Moves, n_iter: int, variant: str
) -> jax.Array:
    """Geweke's successive-conditional simulator: y | parameters, then one sweep given y.

    ``variant`` is ``"correlated"``, ``"orthogonal"`` or ``"groups"`` (orthogonal, three groups).
    """
    n_items, n_factors = SLOPE_MASK.shape
    grouped = variant == "groups"
    n_persons = GROUP.shape[0] if grouped else N_PERSONS
    # The reference persons are the first 8 when grouped; their theta is N(0, 1).
    n_reference = 8 if grouped else n_persons
    key_init, key_run = jax.random.split(key)
    k_a, k_d, k_g, k_t, k_c, k_m, k_s = jax.random.split(key_init, 7)
    a = SLOPE_MASK * _positive_normal(k_a, PRIOR.slope_mean, PRIOR.slope_sd, (n_items, n_factors))
    d = PRIOR.intercept_sd * jax.random.normal(k_d, (n_items,))
    g = jax.random.beta(k_g, GUESSING_ALPHA, GUESSING_BETA, (n_items,))
    z = jax.random.normal(k_t, (n_persons, n_factors))
    data = _gibbs.Data(
        y=jnp.zeros((n_persons, n_items)),
        mask=jnp.ones((n_persons, n_items)),
        slope_mask=SLOPE_MASK,
    )
    if grouped:
        assert PRIOR.group_mean_mean is not None and PRIOR.group_mean_sd is not None
        assert PRIOR.group_sd_mean is not None and PRIOR.group_sd_sd is not None
        n_groups = GROUP_SIZE.shape[0]
        focal = (jnp.arange(n_groups) > 0)[:, None]
        group_mean = jnp.where(
            focal,
            PRIOR.group_mean_mean
            + PRIOR.group_mean_sd * jax.random.normal(k_m, (n_groups, n_factors)),
            0.0,
        )
        group_sd = jnp.where(
            focal,
            _positive_normal(k_s, PRIOR.group_sd_mean, PRIOR.group_sd_sd, (n_groups, n_factors)),
            1.0,
        )
        init = _gibbs.State(
            theta=group_mean[GROUP] + group_sd[GROUP] * z,
            a=a,
            d=d,
            g=g,
            group_mean=group_mean,
            group_sd=group_sd,
        )
        data = data._replace(group=GROUP, group_size=GROUP_SIZE)
    elif variant == "correlated":
        correlation = _lkj_draw(k_c, n_factors)
        theta = z @ jnp.linalg.cholesky(correlation).T
        init = _gibbs.State(theta=theta, a=a, d=d, g=g, correlation=correlation)
    else:
        init = _gibbs.State(theta=z, a=a, d=d, g=g)

    def step(state: _gibbs.State, k: jax.Array) -> tuple[_gibbs.State, jax.Array]:
        k_y, k_sweep = jax.random.split(k)
        assert state.g is not None
        eta = state.theta @ state.a.T + state.d[None, :]
        known = jax.nn.sigmoid(eta) if moves.logistic else ndtr(eta)
        p = state.g + (1.0 - state.g) * known
        y = (jax.random.uniform(k_y, eta.shape) < p).astype(eta.dtype)
        new, _ = _gibbs.sweep(k_sweep, state, data._replace(y=y), PRIOR, moves)
        assert new.g is not None
        if grouped:
            assert new.group_mean is not None and new.group_sd is not None
            extra = jnp.stack([new.group_mean[1, 1], new.group_sd[2, 0]])
        elif new.correlation is not None:
            extra = new.correlation[0, 1][None]
        else:
            extra = jnp.zeros((0,), dtype=eta.dtype)
        # The mean over persons of theta_i1^2 (last column) is sensitive to the scale.
        return new, jnp.concatenate(
            [
                jnp.stack(
                    [
                        new.a[0, 0],
                        new.a[4, 1],
                        new.d[0],
                        new.g[0],
                        new.g[4],
                        new.theta[0, 0],
                        new.theta[0, 1],
                    ]
                ),
                extra,
                jnp.mean(new.theta[:n_reference, 0] ** 2)[None],
            ]
        )

    _, out = jax.lax.scan(step, init, jax.random.split(key_run, n_iter))
    return out


def _prior_z_scores(
    moves: _gibbs.Moves, variant: str = "correlated", seed: int = 47, n_iter: int = 40_000
) -> dict[str, float]:
    """Deviation of the simulator's first and second moments from the prior's, in MCSE units."""
    out = np.asarray(
        _successive_conditional(jax.random.key(seed), moves=moves, n_iter=n_iter, variant=variant)
    )
    slope = stats.truncnorm(a=-1.0, b=np.inf, loc=1.0, scale=1.0)
    guessing = stats.beta(GUESSING_ALPHA, GUESSING_BETA)
    exact = {
        "a11": (float(slope.mean()), float(slope.var())),
        "a52": (float(slope.mean()), float(slope.var())),
        "d1": (0.0, 1.0),
        "g1": (float(guessing.mean()), float(guessing.var())),
        "g5": (float(guessing.mean()), float(guessing.var())),
        # Person 0 is in the reference group when grouped.
        "theta1": (0.0, 1.0),
        "theta2": (0.0, 1.0),
    }
    if variant == "groups":
        exact["group_mean"] = (0.0, 4.0)
        group_sd = stats.truncnorm(a=-1.0, b=np.inf, loc=1.0, scale=1.0)
        exact["group_sd"] = (float(group_sd.mean()), float(group_sd.var()))
    elif variant == "correlated":
        # LKJ(1) with K = 2: (rho + 1) / 2 ~ Beta(1, 1), variance 1 / 3.
        exact["rho"] = (0.0, 1.0 / 3.0)
    z: dict[str, float] = {}
    for column, (name, (mean, var)) in enumerate(exact.items()):
        draws = out[:, column]
        z[f"{name}_mean"] = float((draws.mean() - mean) / mcse_mean(draws[None, :]))
        sq = (draws - mean) ** 2
        z[f"{name}_var"] = float((sq.mean() - var) / mcse_mean(sq[None, :]))
    # Mean only (the reference persons when grouped): its variance has no simple closed form.
    x = out[:, -1]
    z["theta_sq_mean"] = float((x.mean() - 1.0) / mcse_mean(x[None, :]))
    return z


def _moves(**kwargs: Any) -> _gibbs.Moves:
    settings: dict[str, Any] = dict(
        factors=True, location=False, scale=False, collapsed_items=False, joint_guessing=False
    )
    settings.update(kwargs)
    return _gibbs.Moves(**settings)


ALL = dict(location=True, scale=True, collapsed_items=True, joint_guessing=True)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("moves", "variant"),
    [
        (_moves(), "correlated"),
        (_moves(location=True), "correlated"),
        (_moves(scale=True), "correlated"),
        (_moves(collapsed_items=True), "correlated"),
        (_moves(joint_guessing=True), "correlated"),
        (_moves(**ALL), "correlated"),
        (_moves(logistic=True), "correlated"),
        (_moves(logistic=True, joint_guessing=True), "correlated"),
        (_moves(logistic=True, **ALL), "correlated"),
        (_moves(), "orthogonal"),
        (_moves(joint_guessing=True), "orthogonal"),
        (_moves(**ALL), "orthogonal"),
        (_moves(logistic=True, **ALL), "orthogonal"),
        (_moves(**ALL), "groups"),
    ],
    ids=[
        "plain",
        "location",
        "scale",
        "collapsed",
        "joint",
        "all",
        "logistic_plain",
        "logistic_joint",
        "logistic_all",
        "orthogonal_plain",
        "orthogonal_joint",
        "orthogonal_all",
        "orthogonal_logistic_all",
        "groups_all",
    ],
)
def test_joint_distribution(moves: _gibbs.Moves, variant: str) -> None:
    z = _prior_z_scores(moves, variant)
    assert max(abs(v) for v in z.values()) < 4.0, z


@pytest.mark.slow
def test_joint_distribution_detects_indicators_from_the_first_factor_only() -> None:
    # W drawn with theta_i1 a_j1 + d_j (the one-factor predictor) instead of a_j' theta_i + d_j.
    z = _prior_z_scores(_moves(guessing_all_factors=False))
    assert max(abs(v) for v in z.values()) > 8.0, z


@pytest.mark.slow
def test_joint_distribution_detects_a_joint_step_that_checks_only_the_first_slope() -> None:
    # The one-factor sign check lets the cross-loading a_52 go negative in the joint step.
    z = _prior_z_scores(_moves(joint_guessing=True, joint_guessing_all_slopes=False))
    assert max(abs(v) for v in z.values()) > 8.0, z


# --- kernel ------------------------------------------------------------------------------------


@pytest.mark.parametrize("logistic", [False, True])
def test_item_log_posterior_is_the_multidimensional_3pl(logistic: bool) -> None:
    rng = np.random.default_rng(7)
    theta = rng.normal(size=(40, 2))
    y = (rng.uniform(size=40) < 0.6).astype(float)
    observed = rng.uniform(size=40) > 0.1
    cdf = stats.logistic.cdf if logistic else stats.norm.cdf
    guessing = stats.beta(GUESSING_ALPHA, GUESSING_BETA)
    mask = jnp.asarray([1.0, 0.0])
    values = []
    # The second slope is fixed: whatever its stored value, it must not enter.
    for a1, a2, d, g in ((0.7, 0.0, -0.4, 0.2), (1.9, 5.0, 1.3, 0.05)):
        p = g + (1.0 - g) * cdf(a1 * theta[:, 0] + d)
        loglik = np.sum(np.where(observed, np.where(y > 0.5, np.log(p), np.log1p(-p)), 0.0))
        prior = -0.5 * (a1 - 1.0) ** 2 - 0.5 * d**2 + guessing.logpdf(g) + np.log(g * (1 - g))
        value = _gibbs._three_pl_item_log_posterior_factors(
            jnp.asarray([a1, a2, d, np.log(g / (1.0 - g))]),
            jnp.asarray(theta),
            jnp.asarray(y),
            jnp.asarray(observed),
            mask,
            PRIOR,
            logistic,
        )
        values.append((float(value), loglik + prior))
    (first, first_exact), (second, second_exact) = values
    np.testing.assert_allclose(first - second, first_exact - second_exact, rtol=1e-10)


def _one_factor_inputs(grouped: bool) -> tuple[_gibbs.State, _gibbs.Data, jax.Array]:
    rng = np.random.default_rng(1)
    n_persons, n_items, n_chains = 30, 5, 2
    keys = jax.random.split(jax.random.key(3), 4)
    state = _gibbs.State(
        theta=jnp.zeros((n_chains, n_persons)),
        a=jnp.exp(0.2 * jax.random.normal(keys[0], (n_chains, n_items))),
        d=0.5 * jax.random.normal(keys[1], (n_chains, n_items)),
        g=jax.random.uniform(keys[3], (n_chains, n_items), minval=0.1, maxval=0.3),
    )
    data = _gibbs.Data(
        y=jnp.asarray((rng.uniform(size=(n_persons, n_items)) < 0.6).astype(float)),
        mask=jnp.asarray((rng.uniform(size=(n_persons, n_items)) > 0.1).astype(float)),
    )
    if grouped:
        data = data._replace(
            group=jnp.asarray([0] * 14 + [1] * 8 + [2] * 8),
            group_size=jnp.asarray([14.0, 8.0, 8.0]),
        )
        state = state._replace(
            group_mean=jnp.zeros((n_chains, 3)), group_sd=jnp.ones((n_chains, 3))
        )
    return state, data, keys[2]


ONE_FACTOR_MOVES = {
    "plain": _gibbs.Moves(location=False, scale=False, collapsed_items=False, joint_guessing=False),
    "conditional_all": _gibbs.Moves(joint_guessing=False),
    "joint_all": _gibbs.Moves(),
    "joint_augmented": _gibbs.Moves(collapsed_items=False),
    "logistic_joint_all": _gibbs.Moves(logistic=True),
    "logistic_conditional_augmented": _gibbs.Moves(
        logistic=True, collapsed_items=False, joint_guessing=False
    ),
}


@pytest.mark.slow
@pytest.mark.parametrize("grouped", [False, True], ids=["one_group", "groups"])
@pytest.mark.parametrize("name", list(ONE_FACTOR_MOVES))
def test_one_factor_gives_the_one_factor_3pl_draws(name: str, grouped: bool) -> None:
    moves = ONE_FACTOR_MOVES[name]
    state, data, key = _one_factor_inputs(grouped)
    settings: dict[str, Any] = dict(n_warmup=10, n_draws=50, thin=1, store_theta=True)
    keys = jax.random.split(key, 2)
    old = _gibbs.run_chains(keys, state, data, PRIOR, moves=moves, **settings)
    factor_state = state._replace(theta=state.theta[..., None], a=state.a[..., None])
    if grouped:
        assert state.group_mean is not None and state.group_sd is not None
        factor_state = factor_state._replace(
            group_mean=state.group_mean[..., None], group_sd=state.group_sd[..., None]
        )
    new = _gibbs.run_chains(
        keys,
        factor_state,
        data._replace(slope_mask=jnp.ones((data.y.shape[1], 1))),
        PRIOR,
        moves=moves._replace(factors=True),
        **settings,
    )
    assert new.theta is not None and old.theta is not None
    assert new.g is not None and old.g is not None
    pairs = [(new.a[..., 0], old.a), (new.d, old.d), (new.g, old.g), (new.theta[..., 0], old.theta)]
    pairs.append((new.acceptance[:, :3], old.acceptance))
    if grouped:
        assert new.group_sd is not None and old.group_sd is not None
        assert new.group_mean is not None and old.group_mean is not None
        pairs += [(new.group_mean[..., 0], old.group_mean), (new.group_sd[..., 0], old.group_sd)]
    for first, second in pairs:
        np.testing.assert_allclose(np.asarray(first), np.asarray(second), rtol=1e-10, atol=1e-12)


def test_guessing_with_factors_still_refused_with_graded_items() -> None:
    state = _gibbs.State(
        theta=jnp.zeros((4, 2)), a=SLOPE_MASK, d=jnp.zeros((5, 1)), g=jnp.full(5, 0.2)
    )
    data = _gibbs.Data(
        y=jnp.zeros((4, 5)),
        mask=jnp.ones((4, 5)),
        slope_mask=SLOPE_MASK,
        threshold_mask=jnp.ones((5, 1)),
    )
    with pytest.raises(SpecificationError, match="graded or common_slope"):
        _gibbs.sweep(jax.random.key(0), state, data, PRIOR, _moves(graded=True))


# --- public functions --------------------------------------------------------------------------


PATTERN = np.array([[1, 0]] * 4 + [[0, 1]] * 4 + [[1, 1]] * 2, dtype=float)
NAMES = [f"item{j + 1}" for j in range(10)]
FACTORS = {
    "F1": [NAMES[j] for j in range(10) if PATTERN[j, 0]],
    "F2": [NAMES[j] for j in range(10) if PATTERN[j, 1]],
}


def _simulate(
    seed: int, n_persons: int, correlation: float, logistic: bool, missing: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    phi = np.array([[1.0, correlation], [correlation, 1.0]])
    theta = rng.normal(size=(n_persons, 2)) @ np.linalg.cholesky(phi).T
    a = PATTERN * rng.uniform(1.0, 2.0, size=PATTERN.shape)
    d = rng.normal(0.0, 0.8, 10)
    g = rng.uniform(0.1, 0.3, 10)
    cdf = stats.logistic.cdf if logistic else stats.norm.cdf
    p = g + (1.0 - g) * cdf(theta @ a.T + d)
    y = (rng.uniform(size=p.shape) < p).astype(float)
    y[rng.uniform(size=y.shape) < missing] = np.nan
    return y, a, d, g


@pytest.mark.slow
@pytest.mark.parametrize("logistic", [False, True], ids=["probit", "logit"])
def test_recovery_of_loadings_correlation_and_guessing(logistic: bool) -> None:
    y, a, d, g = _simulate(61, 2000, 0.4, logistic, missing=0.05)
    res = _quiet(logistic, y, key=jax.random.key(9), n_warmup=500, n_draws=500, factors=FACTORS)
    summary = res.summary()
    assert res.settings["model"] == "3pl" and res.settings["n_factors"] == 2
    assert res.g is not None and res.g.shape == (4, 500, 10)
    assert res.a.shape == (4, 500, 10, 2)
    assert np.all(res.a[:, :, :4, 1] == 0.0) and np.all(res.a[:, :, 4:8, 0] == 0.0)
    assert np.all(res.a[:, :, PATTERN > 0] > 0.0)
    assert res.correlation_acceptance is not None and np.all(res.correlation_acceptance > 0.6)
    assert np.all(res.item_acceptance > 0.3)
    for k in range(2):
        for j, item in enumerate(NAMES):
            if PATTERN[j, k]:
                row = summary.loc[f"a{k + 1}"].loc[item]
                assert abs(row["mean"] - a[j, k]) < 4 * row["sd"] + 0.05, (item, k, row)
    for j, item in enumerate(NAMES):
        row = summary.loc["d"].loc[item]
        assert abs(row["mean"] - d[j]) < 4 * row["sd"] + 0.05, (item, row)
        row = summary.loc["g"].loc[item]
        assert abs(row["mean"] - g[j]) < 4 * row["sd"] + 0.02, (item, row)
    row = summary.loc["cor"].loc["F1~F2"]
    assert abs(row["mean"] - 0.4) < 4 * row["sd"] + 0.02, row
    # A loose guard: 4 x 500 draws, and the probit 3PL mixes more slowly (DESIGN.md §43.15).
    assert summary["rhat"].max() < 1.2, summary["rhat"].idxmax()


@pytest.mark.slow
@pytest.mark.parametrize("logistic", [False, True], ids=["probit", "logit"])
def test_one_factor_matches_the_function_without_factors(logistic: bool) -> None:
    y, _, _, _ = _simulate(62, 80, 0.0, logistic, missing=0.1)
    settings: dict[str, Any] = dict(key=jax.random.key(4), n_chains=2, n_warmup=10, n_draws=20)
    plain = _quiet(logistic, y, **settings)
    one = _quiet(logistic, y, factors={"F": NAMES}, **settings)
    assert one.g is not None and plain.g is not None
    np.testing.assert_allclose(one.a[..., 0], plain.a, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(one.d, plain.d, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(one.g, plain.g, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(one.theta_mean[:, 0], plain.theta_mean, rtol=1e-10, atol=1e-12)


@pytest.mark.slow
def test_orthogonal_groups_missing_and_summary() -> None:
    y, _, _, _ = _simulate(63, 120, 0.0, False, missing=0.2)
    res = _quiet(
        False,
        y,
        key=jax.random.key(11),
        n_chains=2,
        n_warmup=20,
        n_draws=30,
        store_theta=True,
        factors=FACTORS,
        correlated=False,
        group=["x"] * 60 + ["y"] * 60,
        guessing_step="conditional",
    )
    assert res.factor_correlation is None and res.settings["guessing_step"] == "conditional"
    assert res.group_mean is not None and res.group_mean.shape == (2, 30, 2, 2)
    summary = res.summary()
    assert list(summary.loc["g"].index) == NAMES
    assert list(summary.loc["a2"].index) == NAMES[4:]
    assert list(summary.loc["group_sd"].index) == ["y:F1", "y:F2"]
    assert np.all(np.isfinite(summary[["mean", "sd"]].to_numpy()))
    assert res.theta is not None and res.theta.shape == (2, 30, 120, 2)


@pytest.mark.slow
def test_same_key_same_draws_and_warning() -> None:
    y, _, _, _ = _simulate(64, 60, 0.3, True)
    settings: dict[str, Any] = dict(n_chains=2, n_warmup=10, n_draws=20, factors=FACTORS)
    with pytest.warns(ExperimentalWarning):
        first = gibbs_logistic_3pl(y, key=jax.random.key(3), **settings)
    second = _quiet(True, y, key=jax.random.key(3), **settings)
    assert first.g is not None and second.g is not None
    np.testing.assert_array_equal(first.a, second.a)
    np.testing.assert_array_equal(first.g, second.g)
    assert first.factor_correlation is not None and second.factor_correlation is not None
    np.testing.assert_array_equal(first.factor_correlation, second.factor_correlation)


def test_specification_errors() -> None:
    y, _, _, _ = _simulate(65, 30, 0.3, False)
    key = jax.random.key(0)

    def run(**kwargs: Any) -> GibbsResult:
        return _quiet(False, y, key=key, n_warmup=1, n_draws=1, **kwargs)

    # The three-indicator rule with guessing and two or more factors (DESIGN.md §43.18).
    with pytest.raises(IdentificationError, match="at least three items"):
        run(factors={"F1": NAMES[:8], "F2": NAMES[8:]})
    with pytest.raises(IdentificationError, match="at least three items"):
        run(factors={"F1": NAMES, "F2": NAMES[:2]}, correlated=False)
    with pytest.raises(SpecificationError, match="asis"):
        run(factors=FACTORS, item_step="asis")
    with pytest.raises(SpecificationError, match="orthogonal"):
        run(factors=FACTORS, group=["a"] * 15 + ["b"] * 15)
    with pytest.raises(SpecificationError, match="unknown items"):
        run(factors={"F1": ["item1", "nope"], "F2": NAMES})
    with pytest.raises(SpecificationError, match="correlated=False needs factors"):
        run(correlated=False)
    names = NAMES
    with pytest.raises(IdentificationError, match="fixed slope"):
        run(factors={"F1": names, "F2": names[:5]})


# --- V95n: posterior against NUTS (NumPyro) ----------------------------------------------------


@cache
def _reference_fit() -> tuple[dict[str, Any], GibbsResult]:
    path = Path(__file__).parent / "reference" / "gibbs" / "v95n_factors_3pl_numpyro.json"
    ref: dict[str, Any] = json.loads(path.read_text())
    y = np.array(
        [[np.nan if v is None else v for v in row] for row in ref["responses"]], dtype=np.float64
    )
    pattern = np.asarray(ref["meta"]["slope_mask"], dtype=bool)
    names = [f"item{j + 1}" for j in range(pattern.shape[0])]
    factors = {
        f"F{k + 1}": [names[j] for j in range(pattern.shape[0]) if pattern[j, k]]
        for k in range(pattern.shape[1])
    }
    res = _quiet(
        True,
        y,
        key=jax.random.key(201),
        n_chains=4,
        n_warmup=1000,
        n_draws=5000,
        store_theta=True,
        factors=factors,
    )
    return ref, res


def _reference_z(draws: np.ndarray, ref: dict[str, list[float]]) -> tuple[np.ndarray, np.ndarray]:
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
    assert max(max(ref[b]["rhat"]) for b in ("a", "d", "g", "cor", "theta")) < 1.01
    summary = res.summary()
    assert summary["rhat"].max() < 1.02, summary["rhat"].idxmax()
    assert summary.loc["g"]["ess_bulk"].min() > 200, summary.loc["g"]["ess_bulk"]
    assert summary.loc["cor"]["ess_bulk"].min() > 200, summary.loc["cor"]["ess_bulk"]


@pytest.mark.slow
def test_item_guessing_and_correlation_posterior_matches_nuts() -> None:
    ref, res = _reference_fit()
    assert res.slope_mask is not None and res.factor_correlation is not None
    assert res.g is not None
    rows, cols = np.nonzero(res.slope_mask)
    slopes = res.a[:, :, rows, cols]
    cor = res.factor_correlation[:, :, 1, 0][..., None]
    blocks = ((slopes, ref["a"]), (res.d, ref["d"]), (res.g, ref["g"]), (cor, ref["cor"]))
    for draws, values in blocks:
        z_mean, z_sd = _reference_z(draws, values)
        assert np.max(np.abs(z_mean)) < 4.0, z_mean
        assert np.max(np.abs(z_sd)) < 4.0, z_sd


@pytest.mark.slow
def test_person_posterior_matches_nuts() -> None:
    ref, res = _reference_fit()
    assert res.theta is not None
    step = ref["meta"]["person_step"]
    # Persons subset, factor-major columns as in the reference: (F1 of every step-th person, F2).
    draws = np.concatenate([res.theta[:, :, ::step, k] for k in range(res.theta.shape[3])], axis=2)
    z_mean, z_sd = _reference_z(draws, ref["theta"])
    assert np.max(np.abs(z_mean)) < 4.5, z_mean
    assert np.max(np.abs(z_sd)) < 4.5, z_sd
    assert 0.6 < np.mean(z_mean**2) < 1.5, np.mean(z_mean**2)
    assert 0.6 < np.mean(z_sd**2) < 1.5, np.mean(z_sd**2)
