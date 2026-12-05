r"""Experimental Gibbs sampler: correlated factors with several groups (DESIGN.md §43.19; V95o).

The reference group has :math:`\boldsymbol\theta_i\sim N(\mathbf 0,\boldsymbol\Phi_1)` and each
focal group :math:`N(\boldsymbol\mu_g,\mathbf D_g\boldsymbol\Phi_g\mathbf D_g)`, every
:math:`\boldsymbol\Phi_g` under the LKJ prior. The joint-distribution test (Geweke, 2004) draws
every group's parameters from their priors and checks the plain sweep, each move, the collapsed
step, the logistic link and graded items; an SD step that ignores the correlation and a scale move
with the one-group shape must fail it. With one group the new kernel path must give the draws of
the correlated sampler of §43.16. The external reference is a long NUTS run of the same model in
NumPyro (``validation/numpyro/v95o_factors_groups_reference.py``, committed as
``tests/reference/gibbs/v95o_factors_groups_numpyro.json``).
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

from flexpyirt.errors import SpecificationError
from flexpyirt.experimental import (
    ExperimentalWarning,
    GibbsResult,
    _gibbs,
    gibbs_logistic_2pl,
    gibbs_probit_2pl,
    gibbs_probit_3pl,
    gibbs_probit_graded,
    mcse_mean,
    mcse_sd,
)

PRIOR = _gibbs.Prior(
    slope_mean=jnp.asarray(1.0),
    slope_sd=jnp.asarray(1.0),
    intercept_mean=jnp.asarray(0.0),
    intercept_sd=jnp.asarray(1.0),
    group_mean_mean=jnp.asarray(0.0),
    group_mean_sd=jnp.asarray(2.0),
    group_sd_mean=jnp.asarray(1.0),
    group_sd_sd=jnp.asarray(1.0),
    correlation_concentration=jnp.asarray(1.0),
)

# Two factors: two items each and a cross-loading item (as in the tests of §43.16).
SLOPE_MASK = jnp.asarray([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 1.0]])
THRESHOLD_MASK = jnp.asarray([[1.0, 0.0], [1.0, 1.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
# Three groups: 8 reference persons, two focal groups of 4.
GROUP = jnp.asarray([0] * 8 + [1] * 4 + [2] * 4, dtype=jnp.int32)
GROUP_SIZE = jnp.asarray([8.0, 4.0, 4.0])
FOCAL_PERSON = 12  # first person of focal group 2


def _quiet(function: Any, *args: Any, **kwargs: Any) -> GibbsResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        result: GibbsResult = function(*args, **kwargs)
    return result


# --- joint-distribution test -------------------------------------------------------------------


def _positive_normal(key: jax.Array, mean: jax.Array, sd: jax.Array, shape: tuple[int, ...]) -> Any:
    return mean + sd * _gibbs.std_normal_above(key, jnp.full(shape, -mean / sd))


def _lkj_draws(key: jax.Array, n: int, n_factors: int, concentration: float) -> jax.Array:
    """``n`` LKJ draws by the C-vine method (Lewandowski, Kurowicka & Joe, 2009)."""
    pairs = _gibbs._partial_correlation_pairs(n_factors)
    shape = jnp.asarray([concentration + (n_factors - 2 - k) / 2.0 for k, _ in pairs])
    z = 2.0 * jax.random.beta(key, shape, shape, (n, len(pairs))) - 1.0
    chol = jax.vmap(lambda zz: _gibbs._cholesky_from_partial_correlations(zz, n_factors))(z)
    return jnp.einsum("gkm,glm->gkl", chol, chol)


def _ordered_prior(key: jax.Array) -> jax.Array:
    raw = PRIOR.intercept_sd * jax.random.normal(key, THRESHOLD_MASK.shape)
    real = jnp.where(THRESHOLD_MASK > 0.0, raw, -jnp.inf)
    return jnp.where(THRESHOLD_MASK > 0.0, -jnp.sort(-real, axis=1), 0.0)


@partial(jax.jit, static_argnames=("moves", "n_iter", "graded", "concentration"))
def _successive_conditional(
    key: jax.Array, *, moves: _gibbs.Moves, n_iter: int, graded: bool, concentration: float
) -> jax.Array:
    """Geweke's successive-conditional simulator: y | parameters, then one sweep given y."""
    assert PRIOR.group_mean_mean is not None and PRIOR.group_mean_sd is not None
    assert PRIOR.group_sd_mean is not None and PRIOR.group_sd_sd is not None
    prior = PRIOR._replace(correlation_concentration=jnp.asarray(concentration))
    n_items, n_factors = SLOPE_MASK.shape
    n_groups = GROUP_SIZE.shape[0]
    key_init, key_run = jax.random.split(key)
    k_a, k_d, k_t, k_c, k_m, k_s = jax.random.split(key_init, 6)
    a = SLOPE_MASK * _positive_normal(k_a, PRIOR.slope_mean, PRIOR.slope_sd, (n_items, n_factors))
    d = _ordered_prior(k_d) if graded else PRIOR.intercept_sd * jax.random.normal(k_d, (n_items,))
    focal = (jnp.arange(n_groups) > 0)[:, None]
    group_mean = jnp.where(
        focal,
        PRIOR.group_mean_mean + PRIOR.group_mean_sd * jax.random.normal(k_m, (n_groups, n_factors)),
        0.0,
    )
    group_sd = jnp.where(
        focal,
        _positive_normal(k_s, PRIOR.group_sd_mean, PRIOR.group_sd_sd, (n_groups, n_factors)),
        1.0,
    )
    correlation = _lkj_draws(k_c, n_groups, n_factors, concentration)
    z = jax.random.normal(k_t, (GROUP.shape[0], n_factors))
    chol = jnp.linalg.cholesky(correlation)[GROUP]
    theta = group_mean[GROUP] + group_sd[GROUP] * jnp.einsum("ikl,il->ik", chol, z)
    init = _gibbs.State(
        theta=theta,
        a=a,
        d=d,
        group_mean=group_mean,
        group_sd=group_sd,
        correlation=correlation,
    )
    data = _gibbs.Data(
        y=jnp.zeros((GROUP.shape[0], n_items)),
        mask=jnp.ones((GROUP.shape[0], n_items)),
        group=GROUP,
        group_size=GROUP_SIZE,
        slope_mask=SLOPE_MASK,
        threshold_mask=THRESHOLD_MASK if graded else None,
    )

    def step(state: _gibbs.State, k: jax.Array) -> tuple[_gibbs.State, jax.Array]:
        k_y, k_sweep = jax.random.split(k)
        eta = state.theta @ state.a.T
        u = jax.random.uniform(k_y, eta.shape)
        if graded:
            at_least = ndtr(eta[:, :, None] + state.d[None, :, :])
            y = jnp.sum(THRESHOLD_MASK[None] * (u[:, :, None] < at_least), axis=2)
        else:
            eta = eta + state.d[None, :]
            prob = jax.nn.sigmoid(eta) if moves.logistic else ndtr(eta)
            y = (u < prob).astype(eta.dtype)
        new, _ = _gibbs.sweep(k_sweep, state, data._replace(y=y), prior, moves)
        assert new.group_mean is not None and new.group_sd is not None
        assert new.correlation is not None
        return new, jnp.stack(
            [
                new.a[0, 0],
                new.a[4, 1],
                new.theta[0, 0],
                new.theta[FOCAL_PERSON, 1],
                new.group_mean[1, 1],
                new.group_sd[2, 0],
                new.correlation[0, 0, 1],
                new.correlation[2, 0, 1],
                new.d[1, 0] if graded else new.d[0],
                # Mean over the reference persons of theta_i1^2: expectation 1, sensitive to scale.
                jnp.mean(new.theta[:8, 0] ** 2),
            ]
        )

    _, out = jax.lax.scan(step, init, jax.random.split(key_run, n_iter))
    return out


def _z_scores(draws: np.ndarray, exact: dict[str, tuple[float, float]]) -> dict[str, float]:
    """First and second moments of each column against the exact ones, in MCSE units."""
    z: dict[str, float] = {}
    for column, (name, (mean, var)) in enumerate(exact.items()):
        x = draws[:, column]
        z[f"{name}_mean"] = float((x.mean() - mean) / mcse_mean(x[None, :]))
        sq = (x - mean) ** 2
        z[f"{name}_var"] = float((sq.mean() - var) / mcse_mean(sq[None, :]))
    return z


def _prior_z_scores(
    moves: _gibbs.Moves,
    graded: bool = False,
    seed: int = 47,
    n_iter: int = 40_000,
    concentration: float = 1.0,
) -> dict[str, float]:
    out = np.asarray(
        _successive_conditional(
            jax.random.key(seed),
            moves=moves,
            n_iter=n_iter,
            graded=graded,
            concentration=concentration,
        )
    )
    x = out[:, -1]
    z_extra = {"theta_sq_mean": float((x.mean() - 1.0) / mcse_mean(x[None, :]))}
    slope = stats.truncnorm(a=-1.0, b=np.inf, loc=1.0, scale=1.0)
    group_sd = stats.truncnorm(a=-1.0, b=np.inf, loc=1.0, scale=1.0)
    # A focal coordinate is mu + sigma * x with independent mu ~ N(0, 4), sigma, x ~ N(0, 1).
    focal_var = 4.0 + float(group_sd.var() + group_sd.mean() ** 2)
    # LKJ(eta) with K = 2: (rho + 1) / 2 ~ Beta(eta, eta), variance 1 / (2 eta + 1).
    rho_var = 1.0 / (2.0 * concentration + 1.0)
    top = 1.0 / np.sqrt(np.pi)  # the larger of two iid N(0, 1)
    exact = {
        "a11": (float(slope.mean()), float(slope.var())),
        "a52": (float(slope.mean()), float(slope.var())),
        "theta_reference": (0.0, 1.0),
        "theta_focal": (0.0, focal_var),
        "group_mean": (0.0, 4.0),
        "group_sd": (float(group_sd.mean()), float(group_sd.var())),
        "rho_reference": (0.0, rho_var),
        "rho_focal": (0.0, rho_var),
        "d": (top, 1.0 - top**2) if graded else (0.0, 1.0),
    }
    return _z_scores(out[:, :-1], exact) | z_extra


def _moves(**kwargs: Any) -> _gibbs.Moves:
    return _gibbs.Moves(factors=True, **kwargs)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("moves", "graded"),
    [
        (_moves(location=False, scale=False, collapsed_items=False), False),
        (_moves(location=True, scale=False, collapsed_items=False), False),
        (_moves(location=False, scale=True, collapsed_items=False), False),
        (_moves(location=False, scale=False, collapsed_items=True), False),
        (_moves(location=True, scale=True, collapsed_items=True), False),
        (_moves(location=False, scale=False, collapsed_items=False, logistic=True), False),
        (_moves(location=True, scale=True, collapsed_items=True, logistic=True), False),
        (_moves(location=True, scale=True, collapsed_items=True, graded=True), True),
    ],
    ids=[
        "plain",
        "location",
        "scale",
        "collapsed",
        "all",
        "logistic_plain",
        "logistic_all",
        "graded_all",
    ],
)
def test_joint_distribution(moves: _gibbs.Moves, graded: bool) -> None:
    z = _prior_z_scores(moves, graded)
    assert max(abs(v) for v in z.values()) < 4.0, z


@pytest.mark.slow
def test_joint_distribution_with_strong_correlations() -> None:
    # LKJ(0.5) puts more mass near |rho| = 1, where the cross terms B matter.
    moves = _moves(location=False, scale=True, collapsed_items=False)
    z = _prior_z_scores(moves, n_iter=80_000, concentration=0.5)
    assert max(abs(v) for v in z.values()) < 4.0, z


@pytest.mark.slow
def test_joint_distribution_detects_an_sd_step_that_ignores_the_correlation() -> None:
    # B_gk = 0 in the SD step treats each focal correlation matrix as the identity.
    broken = _moves(location=False, scale=False, collapsed_items=False, population_cross_term=False)
    z = _prior_z_scores(broken, n_iter=80_000, concentration=0.5)
    assert max(abs(v) for v in z.values()) > 8.0, z


@pytest.mark.slow
def test_joint_distribution_detects_a_scale_move_with_the_one_group_shape() -> None:
    # Offset -(G - 1): the Jacobian of the focal means and SDs is left out.
    broken = _moves(location=False, scale=True, collapsed_items=False, scale_shape_offset=-2.0)
    z = _prior_z_scores(broken)
    assert max(abs(v) for v in z.values()) > 8.0, z


# --- kernel ------------------------------------------------------------------------------------


def _one_group_inputs(graded: bool) -> tuple[_gibbs.State, _gibbs.Data, jax.Array]:
    rng = np.random.default_rng(2)
    n_persons, n_items, n_chains = 30, 5, 2
    keys = jax.random.split(jax.random.key(4), 3)
    a = SLOPE_MASK * jnp.exp(0.2 * jax.random.normal(keys[0], (n_chains, n_items, 2)))
    d = 0.5 * jax.random.normal(keys[1], (n_chains, n_items))
    data = _gibbs.Data(
        y=jnp.asarray((rng.uniform(size=(n_persons, n_items)) < 0.6).astype(float)),
        mask=jnp.asarray((rng.uniform(size=(n_persons, n_items)) > 0.1).astype(float)),
        slope_mask=SLOPE_MASK,
    )
    if graded:
        top = jnp.sum(THRESHOLD_MASK, axis=1).astype(int)
        codes = np.minimum((rng.uniform(size=(n_persons, n_items)) * 3).astype(int), top)
        data = data._replace(y=jnp.asarray(codes, dtype=float), threshold_mask=THRESHOLD_MASK)
        d = jnp.stack([d, d - 1.0], axis=-1) * THRESHOLD_MASK
    state = _gibbs.State(
        theta=jnp.zeros((n_chains, n_persons, 2)),
        a=a,
        d=d,
        correlation=jnp.broadcast_to(jnp.eye(2), (n_chains, 2, 2)),
    )
    return state, data, keys[2]


ONE_GROUP_MOVES = {
    "plain": _moves(location=False, scale=False, collapsed_items=False),
    "all": _moves(),
    "logistic_all": _moves(logistic=True),
    "graded_all": _moves(graded=True),
}


@pytest.mark.slow
@pytest.mark.parametrize("name", list(ONE_GROUP_MOVES))
def test_one_group_gives_the_correlated_factor_draws(name: str) -> None:
    moves = ONE_GROUP_MOVES[name]
    state, data, key = _one_group_inputs(moves.graded)
    settings: dict[str, Any] = dict(n_warmup=10, n_draws=50, thin=1, store_theta=True)
    keys = jax.random.split(key, 2)
    old = _gibbs.run_chains(keys, state, data, PRIOR, moves=moves, **settings)
    assert state.correlation is not None
    grouped = state._replace(
        correlation=state.correlation[:, None],
        group_mean=jnp.zeros((2, 1, 2)),
        group_sd=jnp.ones((2, 1, 2)),
    )
    n_persons = data.y.shape[0]
    new = _gibbs.run_chains(
        keys,
        grouped,
        data._replace(
            group=jnp.zeros(n_persons, dtype=jnp.int32),
            group_size=jnp.asarray([float(n_persons)]),
        ),
        PRIOR,
        moves=moves,
        **settings,
    )
    assert new.theta is not None and old.theta is not None
    assert new.correlation is not None and old.correlation is not None
    pairs = [
        (new.a, old.a),
        (new.d, old.d),
        (new.theta, old.theta),
        (new.correlation[:, :, 0], old.correlation),
        (new.acceptance[:, [0, 1, 3]], old.acceptance[:, [0, 1, 3]]),
    ]
    for first, second in pairs:
        np.testing.assert_allclose(np.asarray(first), np.asarray(second), rtol=1e-9, atol=1e-11)


@pytest.mark.slow
def test_defensive_proposal_density_is_normalized() -> None:
    # The mixture density integrates to 1 in one dimension (|P| = 1).
    x = np.linspace(-60.0, 60.0, 24_001)
    density = np.exp(np.asarray(_gibbs._defensive_log_q(jnp.asarray(x**2), 1)))
    assert abs(np.trapezoid(density, x) - 1.0) < 2e-3  # t_4 tail beyond 60 is about 1e-6
    # Draws: mean 0, variance (1 - w) + w * nu / (nu - 2) = 1.1.
    keys = jax.random.split(jax.random.key(0), 40_000)
    normal = jax.random.normal(jax.random.key(1), (40_000,))
    draws = np.asarray(
        jax.jit(jax.vmap(_gibbs._defensive_draw, in_axes=(0, None, None, 0)))(
            keys, jnp.asarray(0.0), jnp.asarray(1.0), normal
        )
    )
    assert abs(draws.mean()) < 0.02
    assert abs(draws.var() - 1.1) < 0.06


def test_sweep_refuses_a_single_correlation_with_groups() -> None:
    state = _gibbs.State(
        theta=jnp.zeros((4, 2)),
        a=SLOPE_MASK,
        d=jnp.zeros(5),
        group_mean=jnp.zeros((2, 2)),
        group_sd=jnp.ones((2, 2)),
        correlation=jnp.eye(2),
    )
    data = _gibbs.Data(
        y=jnp.zeros((4, 5)),
        mask=jnp.ones((4, 5)),
        slope_mask=SLOPE_MASK,
        group=jnp.asarray([0, 0, 1, 1], dtype=jnp.int32),
        group_size=jnp.asarray([2.0, 2.0]),
    )
    with pytest.raises(SpecificationError, match="per group, shape"):
        _gibbs.sweep(jax.random.key(0), state, data, PRIOR, _moves())
    with pytest.raises(SpecificationError, match="one correlation matrix"):
        _gibbs.sweep(
            jax.random.key(0),
            state._replace(group_mean=None, group_sd=None, correlation=jnp.eye(2)[None]),
            data._replace(group=None, group_size=None),
            PRIOR,
            _moves(),
        )


# --- public functions --------------------------------------------------------------------------

PATTERN = np.array([[1, 0]] * 5 + [[0, 1]] * 5 + [[1, 1]] * 2, dtype=float)
NAMES = [f"item{j + 1}" for j in range(PATTERN.shape[0])]
FACTORS = {
    f"F{k + 1}": [NAMES[j] for j in range(PATTERN.shape[0]) if PATTERN[j, k]] for k in range(2)
}
# Label: (means, SDs, correlation, persons).
POPULATIONS = {
    "ref": (np.zeros(2), np.ones(2), 0.3, 700),
    "f1": (np.array([0.5, -0.3]), np.array([1.2, 0.8]), 0.7, 500),
    "f2": (np.array([-0.4, 0.2]), np.array([0.9, 1.1]), -0.1, 500),
}


def _simulate(seed: int, scale: float = 1.0, missing: float = 0.0) -> tuple[np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    theta, labels = [], []
    for name, (mean, sd, rho, n) in POPULATIONS.items():
        n = int(n * scale)
        chol = np.linalg.cholesky(np.array([[1.0, rho], [rho, 1.0]]))
        theta.append(mean + (rng.normal(size=(n, 2)) @ chol.T) * sd)
        labels += [name] * n
    theta_all = np.concatenate(theta)
    a = PATTERN * rng.uniform(0.9, 1.8, PATTERN.shape)
    d = rng.normal(0.0, 0.7, PATTERN.shape[0])
    p = stats.norm.cdf(theta_all @ a.T + d)
    y = (rng.uniform(size=p.shape) < p).astype(float)
    y[rng.uniform(size=y.shape) < missing] = np.nan
    return y, labels


@pytest.mark.slow
def test_recovery_of_group_means_sds_and_correlations() -> None:
    y, labels = _simulate(61, missing=0.05)
    res = _quiet(
        gibbs_probit_2pl,
        y,
        key=jax.random.key(12),
        n_warmup=500,
        n_draws=1000,
        factors=FACTORS,
        group=labels,
    )
    assert res.group_names == ("ref", "f1", "f2")
    assert res.factor_correlation is not None and res.factor_correlation.shape == (4, 1000, 3, 2, 2)
    assert res.settings["correlated"] is True and res.settings["n_groups"] == 3
    summary = res.summary()
    assert summary["rhat"].max() < 1.05, summary["rhat"].idxmax()
    assert res.correlation_acceptance is not None and np.all(res.correlation_acceptance > 0.6)
    assert res.group_sd_acceptance is not None and np.all(res.group_sd_acceptance > 0.6)
    for name, (mean, sd, rho, _n) in POPULATIONS.items():
        row = summary.loc["cor"].loc[f"{name}:F1~F2"]
        assert abs(row["mean"] - rho) < 4 * row["sd"] + 0.02, (name, row)
        if name == "ref":
            continue
        for k, factor in enumerate(("F1", "F2")):
            row = summary.loc["group_mean"].loc[f"{name}:{factor}"]
            assert abs(row["mean"] - mean[k]) < 4 * row["sd"] + 0.02, (name, factor, row)
            row = summary.loc["group_sd"].loc[f"{name}:{factor}"]
            assert abs(row["mean"] - sd[k]) < 4 * row["sd"] + 0.02, (name, factor, row)
    # Reference columns are fixed.
    assert np.all(res.factor_correlation[:, :, :, [0, 1], [0, 1]] == 1.0)
    assert res.group_mean is not None and np.all(res.group_mean[:, :, 0] == 0.0)
    assert res.group_sd is not None and np.all(res.group_sd[:, :, 0] == 1.0)


@pytest.mark.slow
def test_logistic_and_graded_run_with_correlated_groups() -> None:
    y, labels = _simulate(62, scale=0.4)
    settings: dict[str, Any] = dict(n_chains=2, n_warmup=200, n_draws=200, factors=FACTORS)
    logistic = _quiet(gibbs_logistic_2pl, y, key=jax.random.key(13), group=labels, **settings)
    assert logistic.settings["link"] == "logit"
    assert logistic.factor_correlation is not None
    assert logistic.factor_correlation.shape == (2, 200, 3, 2, 2)
    graded_y = y + (np.random.default_rng(63).uniform(size=y.shape) < 0.3) * y
    graded = _quiet(gibbs_probit_graded, graded_y, key=jax.random.key(14), group=labels, **settings)
    rows = graded.summary().loc["cor"]
    assert list(rows.index) == ["ref:F1~F2", "f1:F1~F2", "f2:F1~F2"]
    assert np.all(np.isfinite(rows[["mean", "sd"]].to_numpy()))


@pytest.mark.slow
def test_same_key_same_draws_and_summary_rows() -> None:
    y, labels = _simulate(64, scale=0.1)
    settings: dict[str, Any] = dict(
        n_chains=2, n_warmup=10, n_draws=20, factors=FACTORS, group=labels, reference_group="f1"
    )
    first = _quiet(gibbs_probit_2pl, y, key=jax.random.key(3), **settings)
    second = _quiet(gibbs_probit_2pl, y, key=jax.random.key(3), **settings)
    assert first.factor_correlation is not None and second.factor_correlation is not None
    np.testing.assert_array_equal(first.factor_correlation, second.factor_correlation)
    np.testing.assert_array_equal(first.a, second.a)
    assert first.group_names == ("f1", "ref", "f2")
    summary = first.summary()
    assert list(summary.loc["group_sd"].index) == ["ref:F1", "ref:F2", "f2:F1", "f2:F2"]
    assert list(summary.loc["cor"].index) == ["f1:F1~F2", "ref:F1~F2", "f2:F1~F2"]


def test_guessing_with_correlated_factors_and_groups_is_refused() -> None:
    # Items 18 and 19 of DESIGN.md §43 are each tested with the other features, not all three.
    y, labels = _simulate(66, scale=0.1)
    with pytest.raises(SpecificationError, match="and several groups is not available"):
        _quiet(gibbs_probit_3pl, y, key=jax.random.key(0), factors=FACTORS, group=labels)


def test_scale_move_needs_enough_reference_persons() -> None:
    y, labels = _simulate(65, scale=0.1)
    # 3 reference persons + 2 * 2 focal groups = 7 against 7 free slopes on F1.
    keep = np.r_[0:3, 70:120]
    with pytest.raises(SpecificationError, match="reference-group persons"):
        _quiet(
            gibbs_probit_2pl,
            y[keep],
            key=jax.random.key(0),
            n_warmup=1,
            n_draws=1,
            factors=FACTORS,
            group=[labels[i] for i in keep],
        )


# --- V95o: posterior against NUTS (NumPyro) ----------------------------------------------------


@cache
def _reference_fit() -> tuple[dict[str, Any], GibbsResult]:
    path = Path(__file__).parent / "reference" / "gibbs" / "v95o_factors_groups_numpyro.json"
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
        gibbs_probit_2pl,
        y,
        key=jax.random.key(211),
        n_chains=4,
        n_warmup=1000,
        n_draws=5000,
        store_theta=True,
        factors=factors,
        group=ref["group"],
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
    ref, _ = _reference_fit()
    assert ref["meta"]["divergences"] == 0
    blocks = ("a", "d", "group_mean", "group_sd", "cor", "theta")
    assert max(max(ref[b]["rhat"]) for b in blocks) < 1.01


@pytest.mark.slow
def test_item_and_population_posterior_matches_nuts() -> None:
    ref, res = _reference_fit()
    assert res.slope_mask is not None and res.factor_correlation is not None
    assert res.group_mean is not None and res.group_sd is not None
    rows, cols = np.nonzero(res.slope_mask)
    slopes = res.a[:, :, rows, cols]
    # Focal groups, group-major then factor; correlations of every group, reference first.
    means = res.group_mean[:, :, 1:, :].reshape(*res.group_mean.shape[:2], -1)
    sds = res.group_sd[:, :, 1:, :].reshape(*res.group_sd.shape[:2], -1)
    cor = res.factor_correlation[:, :, :, 1, 0]
    blocks = (
        (slopes, ref["a"]),
        (res.d, ref["d"]),
        (means, ref["group_mean"]),
        (sds, ref["group_sd"]),
        (cor, ref["cor"]),
    )
    for draws, values in blocks:
        z_mean, z_sd = _reference_z(draws, values)
        assert np.max(np.abs(z_mean)) < 4.0, z_mean
        assert np.max(np.abs(z_sd)) < 4.0, z_sd


@pytest.mark.slow
def test_person_posterior_matches_nuts() -> None:
    ref, res = _reference_fit()
    assert res.theta is not None
    step = ref["meta"]["person_step"]
    draws = np.concatenate([res.theta[:, :, ::step, k] for k in range(res.theta.shape[3])], axis=2)
    z_mean, z_sd = _reference_z(draws, ref["theta"])
    assert np.max(np.abs(z_mean)) < 4.5
    assert np.max(np.abs(z_sd)) < 4.5
    assert 0.6 < np.mean(z_mean**2) < 1.5
    assert 0.6 < np.mean(z_sd**2) < 1.5
