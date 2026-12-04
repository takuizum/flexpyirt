r"""Experimental Gibbs sampler with several factors (DESIGN.md §43.16; V95l).

The external reference is a long NUTS run of the same model and priors in NumPyro
(``validation/numpyro/v95l_factors_reference.py``, committed as
``tests/reference/gibbs/v95l_factors_numpyro.json``).

:math:`P(y_{ij}=1\mid\boldsymbol\theta_i)=F(\mathbf a_j^\top\boldsymbol\theta_i+d_j)` with a
confirmatory pattern of free slopes and :math:`\boldsymbol\theta_i\sim N(\mathbf 0,
\boldsymbol\Phi)`, :math:`\boldsymbol\Phi\sim\mathrm{LKJ}(\eta)`. The joint-distribution test
(Geweke, 2004) draws :math:`\boldsymbol\Phi` from the LKJ prior by the C-vine method
(Lewandowski, Kurowicka & Joe, 2009) and checks the plain sweep, each move, the collapsed step,
the logistic link, graded items, orthogonal factors with groups and the correlation step alone; a
correlation step without the Jacobian of the partial-correlation transform and scale moves that
ignore the correlation must fail it. With one factor the sweep must give the one-factor draws.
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

from flexpyirt.errors import IdentificationError, SpecificationError
from flexpyirt.experimental import (
    ExperimentalWarning,
    GibbsResult,
    _gibbs,
    gibbs_logistic_2pl,
    gibbs_probit_2pl,
    gibbs_probit_graded,
    mcse_mean,
    mcse_sd,
)
from flexpyirt.experimental import gibbs as gibbs_module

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

# Two factors: two items each and a cross-loading item.
SLOPE_MASK = jnp.asarray([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 1.0]])
# Graded variant: items 1, 3 and 4 have three categories.
THRESHOLD_MASK = jnp.asarray([[1.0, 0.0], [1.0, 1.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
N_PERSONS = 10

# Three groups (8 reference persons, two focal groups of 4) for orthogonal factors.
GROUP = jnp.asarray([0] * 8 + [1] * 4 + [2] * 4, dtype=jnp.int32)
GROUP_SIZE = jnp.asarray([8.0, 4.0, 4.0])


def _quiet(function: Any, *args: Any, **kwargs: Any) -> GibbsResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        result: GibbsResult = function(*args, **kwargs)
    return result


# --- joint-distribution test -------------------------------------------------------------------


def _positive_normal(key: jax.Array, mean: jax.Array, sd: jax.Array, shape: tuple[int, ...]) -> Any:
    return mean + sd * _gibbs.std_normal_above(key, jnp.full(shape, -mean / sd))


def _lkj_draw(key: jax.Array, n_factors: int, concentration: float) -> jax.Array:
    """LKJ draw by the C-vine method: (z + 1) / 2 ~ Beta(eta + (K - 1 - k) / 2, same), k 1-based."""
    pairs = _gibbs._partial_correlation_pairs(n_factors)
    shape = jnp.asarray([concentration + (n_factors - 2 - k) / 2.0 for k, _ in pairs])
    z = 2.0 * jax.random.beta(key, shape, shape) - 1.0
    chol = _gibbs._cholesky_from_partial_correlations(z, n_factors)
    return chol @ chol.T


def _ordered_prior(key: jax.Array) -> jax.Array:
    """Thresholds from their prior: iid normals sorted in decreasing order, padding 0."""
    raw = PRIOR.intercept_sd * jax.random.normal(key, THRESHOLD_MASK.shape)
    real = jnp.where(THRESHOLD_MASK > 0.0, raw, -jnp.inf)
    return jnp.where(THRESHOLD_MASK > 0.0, -jnp.sort(-real, axis=1), 0.0)


@partial(jax.jit, static_argnames=("moves", "n_iter", "variant", "concentration"))
def _successive_conditional(
    key: jax.Array, *, moves: _gibbs.Moves, n_iter: int, variant: str, concentration: float
) -> jax.Array:
    r"""Geweke's successive-conditional simulator: y | parameters, then one sweep given y.

    ``variant`` is ``"binary"`` (correlated factors), ``"graded"`` (correlated, graded items) or
    ``"groups"`` (orthogonal factors, three groups). ``concentration`` is :math:`\eta` of the
    LKJ prior.
    """
    prior = PRIOR._replace(correlation_concentration=jnp.asarray(concentration))
    n_items, n_factors = SLOPE_MASK.shape
    grouped = variant == "groups"
    graded = variant == "graded"
    n_persons = GROUP.shape[0] if grouped else N_PERSONS
    key_init, key_run = jax.random.split(key)
    k_a, k_d, k_t, k_c, k_m, k_s = jax.random.split(key_init, 6)
    a = SLOPE_MASK * _positive_normal(k_a, PRIOR.slope_mean, PRIOR.slope_sd, (n_items, n_factors))
    d = _ordered_prior(k_d) if graded else PRIOR.intercept_sd * jax.random.normal(k_d, (n_items,))
    z = jax.random.normal(k_t, (n_persons, n_factors))
    data = _gibbs.Data(
        y=jnp.zeros((n_persons, n_items)),
        mask=jnp.ones((n_persons, n_items)),
        slope_mask=SLOPE_MASK,
        threshold_mask=THRESHOLD_MASK if graded else None,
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
            group_mean=group_mean,
            group_sd=group_sd,
        )
        data = data._replace(group=GROUP, group_size=GROUP_SIZE)
    else:
        correlation = _lkj_draw(k_c, n_factors, concentration)
        theta = z @ jnp.linalg.cholesky(correlation).T
        init = _gibbs.State(theta=theta, a=a, d=d, correlation=correlation)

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
        if grouped:
            assert new.group_mean is not None and new.group_sd is not None
            extra = jnp.stack([new.group_mean[1, 1], new.group_sd[2, 0]])
        else:
            assert new.correlation is not None
            # The mean over persons of theta_i1^2 has expectation 1 and is sensitive to the scale.
            extra = jnp.stack(
                [
                    new.correlation[0, 1],
                    new.d[1, 0] if graded else new.d[0],
                    jnp.mean(new.theta[:, 0] ** 2),
                ]
            )
        return new, jnp.concatenate(
            [jnp.stack([new.a[0, 0], new.a[4, 1], new.theta[0, 0], new.theta[0, 1]]), extra]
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
    variant: str = "binary",
    seed: int = 45,
    n_iter: int = 40_000,
    concentration: float = 1.0,
) -> dict[str, float]:
    out = np.asarray(
        _successive_conditional(
            jax.random.key(seed),
            moves=moves,
            n_iter=n_iter,
            variant=variant,
            concentration=concentration,
        )
    )
    z_extra: dict[str, float] = {}
    if variant != "groups":
        # Mean only: its variance has no simple closed form.
        x = out[:, -1]
        z_extra["theta_sq_mean"] = float((x.mean() - 1.0) / mcse_mean(x[None, :]))
        out = out[:, :-1]
    slope = stats.truncnorm(a=-1.0, b=np.inf, loc=1.0, scale=1.0)
    exact = {
        "a11": (float(slope.mean()), float(slope.var())),
        "a52": (float(slope.mean()), float(slope.var())),
        # Person 0 is in the reference group when grouped.
        "theta1": (0.0, 1.0),
        "theta2": (0.0, 1.0),
    }
    if variant == "groups":
        exact["group_mean"] = (0.0, 4.0)
        group_sd = stats.truncnorm(a=-1.0, b=np.inf, loc=1.0, scale=1.0)
        exact["group_sd"] = (float(group_sd.mean()), float(group_sd.var()))
    else:
        # LKJ(eta) with K = 2: (rho + 1) / 2 ~ Beta(eta, eta), variance 1 / (2 eta + 1).
        exact["rho"] = (0.0, 1.0 / (2.0 * concentration + 1.0))
        if variant == "graded":
            # The larger of two iid N(0, 1): mean 1 / sqrt(pi), second moment 1.
            top = 1.0 / np.sqrt(np.pi)
            exact["d_top"] = (top, 1.0 - top**2)
        else:
            exact["d"] = (0.0, 1.0)
    return _z_scores(out, exact) | z_extra


def _moves(**kwargs: Any) -> _gibbs.Moves:
    return _gibbs.Moves(factors=True, **kwargs)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("moves", "variant"),
    [
        (_moves(location=False, scale=False, collapsed_items=False), "binary"),
        (_moves(location=True, scale=False, collapsed_items=False), "binary"),
        (_moves(location=False, scale=True, collapsed_items=False), "binary"),
        (_moves(location=False, scale=False, collapsed_items=True), "binary"),
        (_moves(location=True, scale=True, collapsed_items=True), "binary"),
        (_moves(location=True, scale=True, collapsed_items=True, logistic=True), "binary"),
        (_moves(location=False, scale=False, collapsed_items=False, logistic=True), "binary"),
        (_moves(location=False, scale=False, collapsed_items=False, graded=True), "graded"),
        (_moves(location=True, scale=True, collapsed_items=True, graded=True), "graded"),
        (_moves(location=True, scale=True, collapsed_items=True), "groups"),
        (_moves(location=True, scale=True, collapsed_items=False), "groups"),
    ],
    ids=[
        "plain",
        "location",
        "scale",
        "collapsed",
        "all",
        "logistic_all",
        "logistic_plain",
        "graded_plain",
        "graded_all",
        "groups_all",
        "groups_augmented",
    ],
)
def test_joint_distribution(moves: _gibbs.Moves, variant: str) -> None:
    z = _prior_z_scores(moves, variant)
    assert max(abs(v) for v in z.values()) < 4.0, z


@pytest.mark.slow
def test_joint_distribution_with_strong_correlations() -> None:
    # LKJ(0.5) puts more mass near |rho| = 1, where the scale moves' cross term B_k matters.
    moves = _moves(location=False, scale=True, collapsed_items=False)
    z = _prior_z_scores(moves, n_iter=80_000, concentration=0.5)
    assert max(abs(v) for v in z.values()) < 4.0, z


@pytest.mark.slow
def test_joint_distribution_detects_scale_moves_that_ignore_the_correlation() -> None:
    # The one-factor (orthogonal) scale move applied to correlated factors targets the wrong
    # distribution: the persons' prior N(0, Phi) is not invariant along T_s. The error grows with
    # |rho|, hence LKJ(0.5); it shows in the scale of theta.
    broken = _moves(location=False, scale=True, collapsed_items=False, scale_cross_term=False)
    z = _prior_z_scores(broken, n_iter=160_000, concentration=0.5)
    assert max(abs(v) for v in z.values()) > 8.0, z


@partial(jax.jit, static_argnames=("n_factors", "n_iter", "jacobian"))
def _correlation_chain(
    key: jax.Array, *, n_factors: int, n_iter: int, jacobian: bool, concentration: float = 1.0
) -> jax.Array:
    """Alternate theta | Phi (exact, no data) and the correlation step; Phi must follow LKJ."""
    n_persons = 6
    prior = PRIOR._replace(correlation_concentration=jnp.asarray(concentration))
    key_init, key_run = jax.random.split(key)
    correlation = _lkj_draw(key_init, n_factors, concentration)
    state = _gibbs.State(
        theta=jnp.zeros((n_persons, n_factors)),
        a=jnp.zeros((1, n_factors)),
        d=jnp.zeros(1),
        correlation=correlation,
    )
    pairs = _gibbs._partial_correlation_pairs(n_factors)
    rows = jnp.asarray([row for _k, row in pairs])
    cols = jnp.asarray([k for k, _row in pairs])

    def step(state: _gibbs.State, k: jax.Array) -> tuple[_gibbs.State, jax.Array]:
        k_t, k_c = jax.random.split(k)
        assert state.correlation is not None
        chol = jnp.linalg.cholesky(state.correlation)
        theta = jax.random.normal(k_t, (n_persons, n_factors)) @ chol.T
        new, _ = _gibbs._draw_correlation(k_c, state._replace(theta=theta), prior, 8, jacobian)
        assert new.correlation is not None
        return new, new.correlation[rows, cols]

    _, out = jax.lax.scan(step, state, jax.random.split(key_run, n_iter))
    return out


def _correlation_z_scores(
    n_factors: int, jacobian: bool, concentration: float = 1.0
) -> dict[str, float]:
    out = np.asarray(
        _correlation_chain(
            jax.random.key(46),
            n_factors=n_factors,
            n_iter=40_000,
            jacobian=jacobian,
            concentration=concentration,
        )
    )
    var = 1.0 / (2.0 * concentration + n_factors - 1.0)
    pairs = _gibbs._partial_correlation_pairs(n_factors)
    return _z_scores(out, {f"rho{k}{row}": (0.0, var) for k, row in pairs})


@pytest.mark.slow
@pytest.mark.parametrize(("n_factors", "concentration"), [(3, 1.0), (4, 2.0)])
def test_correlation_step_keeps_the_lkj_prior(n_factors: int, concentration: float) -> None:
    z = _correlation_z_scores(n_factors, jacobian=True, concentration=concentration)
    assert max(abs(v) for v in z.values()) < 4.0, z


@pytest.mark.slow
def test_correlation_step_without_the_jacobian_is_detected() -> None:
    z = _correlation_z_scores(3, jacobian=False)
    assert max(abs(v) for v in z.values()) > 8.0, z


# --- kernel ------------------------------------------------------------------------------------


@pytest.mark.parametrize("n_factors", [2, 3, 4])
def test_partial_correlation_jacobian_matches_autodiff(n_factors: int) -> None:
    # log |d vech(Phi) / d z| = sum (K - k - 1) / 2 log(1 - z_kl^2), k 1-based (Joe, 2006).
    pairs = _gibbs._partial_correlation_pairs(n_factors)
    rows = jnp.asarray([row for _k, row in pairs])
    cols = jnp.asarray([k for k, _row in pairs])
    z = jnp.asarray(np.random.default_rng(n_factors).uniform(-0.8, 0.8, len(pairs)))

    def off_diagonal(z: jax.Array) -> jax.Array:
        chol = _gibbs._cholesky_from_partial_correlations(z, n_factors)
        return (chol @ chol.T)[rows, cols]

    _, log_det = jnp.linalg.slogdet(jax.jacfwd(off_diagonal)(z))
    level = np.asarray([k for k, _ in pairs])
    closed = np.sum((n_factors - level - 2) / 2.0 * np.log1p(-(np.asarray(z) ** 2)))
    np.testing.assert_allclose(float(log_det), closed, rtol=1e-10, atol=1e-12)
    chol = _gibbs._cholesky_from_partial_correlations(z, n_factors)
    np.testing.assert_allclose(np.diag(np.asarray(chol @ chol.T)), 1.0, rtol=1e-12)
    np.testing.assert_allclose(
        np.asarray(_gibbs._partial_correlations_from_cholesky(chol)), np.asarray(z), rtol=1e-10
    )
    # |Phi| = prod (1 - z^2).
    np.testing.assert_allclose(
        float(jnp.linalg.det(chol @ chol.T)), float(jnp.prod(1.0 - z**2)), rtol=1e-10
    )


def _one_factor_inputs(grouped: bool, graded: bool) -> tuple[_gibbs.State, _gibbs.Data, jax.Array]:
    rng = np.random.default_rng(1)
    n_persons, n_items, n_chains = 30, 5, 2
    keys = jax.random.split(jax.random.key(3), 3)
    a = jnp.exp(0.2 * jax.random.normal(keys[0], (n_chains, n_items)))
    d = 0.5 * jax.random.normal(keys[1], (n_chains, n_items))
    data = _gibbs.Data(
        y=jnp.asarray((rng.uniform(size=(n_persons, n_items)) < 0.6).astype(float)),
        mask=jnp.asarray((rng.uniform(size=(n_persons, n_items)) > 0.1).astype(float)),
    )
    if graded:
        threshold_mask = jnp.asarray([[1, 0], [1, 1], [1, 1], [1, 0], [1, 1]], dtype=float)
        top = jnp.sum(threshold_mask, axis=1).astype(int)
        codes = np.minimum((rng.uniform(size=(n_persons, n_items)) * 3).astype(int), top)
        data = data._replace(y=jnp.asarray(codes, dtype=float), threshold_mask=threshold_mask)
        d = jnp.stack([d, d - 1.0], axis=-1) * threshold_mask
    state = _gibbs.State(theta=jnp.zeros((n_chains, n_persons)), a=a, d=d)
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
    "plain": _gibbs.Moves(location=False, scale=False, collapsed_items=False),
    "location": _gibbs.Moves(location=True, scale=False, collapsed_items=False),
    "scale": _gibbs.Moves(location=False, scale=True, collapsed_items=False),
    "collapsed": _gibbs.Moves(location=False, scale=False),
    "all": _gibbs.Moves(),
    "logistic_all": _gibbs.Moves(logistic=True),
    "logistic_augmented": _gibbs.Moves(logistic=True, collapsed_items=False),
    "graded_plain": _gibbs.Moves(graded=True, location=False, scale=False, collapsed_items=False),
    "graded_all": _gibbs.Moves(graded=True),
    "graded_augmented": _gibbs.Moves(graded=True, collapsed_items=False),
}


@pytest.mark.slow
@pytest.mark.parametrize("grouped", [False, True], ids=["one_group", "groups"])
@pytest.mark.parametrize("name", list(ONE_FACTOR_MOVES))
def test_one_factor_gives_the_one_factor_draws(name: str, grouped: bool) -> None:
    moves = ONE_FACTOR_MOVES[name]
    state, data, key = _one_factor_inputs(grouped, moves.graded)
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
    pairs = [(new.a[..., 0], old.a), (new.d, old.d), (new.theta[..., 0], old.theta)]
    pairs.append((new.acceptance[:, :3], old.acceptance))
    if grouped:
        assert new.group_sd is not None and old.group_sd is not None
        assert new.group_mean is not None and old.group_mean is not None
        pairs += [(new.group_mean[..., 0], old.group_mean), (new.group_sd[..., 0], old.group_sd)]
    for first, second in pairs:
        np.testing.assert_allclose(np.asarray(first), np.asarray(second), rtol=1e-9, atol=1e-11)


def test_factor_sweep_refusals() -> None:
    state = _gibbs.State(theta=jnp.zeros((4, 2)), a=jnp.ones((5, 2)), d=jnp.zeros(5))
    data = _gibbs.Data(y=jnp.zeros((4, 5)), mask=jnp.ones((4, 5)), slope_mask=SLOPE_MASK)
    key = jax.random.key(0)
    with pytest.raises(SpecificationError, match="interweave"):
        _gibbs.sweep(key, state, data, PRIOR, _moves(collapsed_items=False, interweave=True))
    with pytest.raises(SpecificationError, match="slope_mask"):
        _gibbs.sweep(key, state, data._replace(slope_mask=None), PRIOR, _moves())
    grouped = state._replace(
        group_mean=jnp.zeros((2, 2)), group_sd=jnp.ones((2, 2)), correlation=jnp.eye(2)
    )
    with pytest.raises(SpecificationError, match="orthogonal"):
        _gibbs.sweep(
            key,
            grouped,
            data._replace(group=jnp.zeros(4, dtype=jnp.int32), group_size=jnp.asarray([4.0, 0.0])),
            PRIOR,
            _moves(),
        )
    guessing_prior = PRIOR._replace(
        guessing_alpha=jnp.asarray(5.0), guessing_beta=jnp.asarray(17.0)
    )
    with pytest.raises(SpecificationError, match="several factors"):
        _gibbs.sweep(key, state._replace(g=jnp.full(5, 0.2)), data, guessing_prior, _moves())


def test_factors_with_guessing_are_refused() -> None:
    responses = np.random.default_rng(0).integers(0, 2, size=(30, 5)).astype(float)
    with pytest.raises(SpecificationError, match="guessing"):
        gibbs_module._run(
            responses,
            key=jax.random.key(0),
            logistic=True,
            guessing=True,
            n_chains=1,
            n_warmup=1,
            n_draws=1,
            thin=1,
            priors=None,
            item_step="collapsed",
            location_move=True,
            scale_move=True,
            store_theta=False,
            factors={"F1": ["item1", "item2", "item3", "item4", "item5"]},
        )


# --- public functions --------------------------------------------------------------------------


def _simulate(
    seed: int,
    n_persons: int,
    pattern: np.ndarray,
    correlation: float,
    missing: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_items, n_factors = pattern.shape
    phi = np.full((n_factors, n_factors), correlation) + (1.0 - correlation) * np.eye(n_factors)
    theta = rng.normal(size=(n_persons, n_factors)) @ np.linalg.cholesky(phi).T
    a = pattern * rng.uniform(0.8, 1.8, size=pattern.shape)
    d = np.asarray(rng.normal(0.0, 0.8, n_items), dtype=np.float64)
    y = (rng.uniform(size=(n_persons, n_items)) < stats.norm.cdf(theta @ a.T + d)).astype(float)
    y[rng.uniform(size=y.shape) < missing] = np.nan
    return y, a, d, theta


PATTERN = np.array([[1, 0]] * 4 + [[0, 1]] * 4 + [[1, 1]] * 2, dtype=float)
FACTORS = {
    "F1": [f"item{j + 1}" for j in range(10) if PATTERN[j, 0]],
    "F2": [f"item{j + 1}" for j in range(10) if PATTERN[j, 1]],
}


@pytest.mark.slow
@pytest.mark.parametrize("item_step", ["collapsed", "augmented"])
def test_recovery_of_loadings_and_correlation(item_step: str) -> None:
    y, a, d, theta = _simulate(51, 1500, PATTERN, 0.4, missing=0.05)
    res = _quiet(
        gibbs_probit_2pl,
        y,
        key=jax.random.key(7),
        n_warmup=500,
        n_draws=1000,
        item_step=item_step,
        factors=FACTORS,
    )
    summary = res.summary()
    assert res.factor_names == ("F1", "F2")
    assert res.a.shape == (4, 1000, 10, 2)
    assert np.all(res.a[:, :, :4, 1] == 0.0) and np.all(res.a[:, :, 4:8, 0] == 0.0)
    if item_step == "collapsed":
        assert summary["rhat"].max() < 1.05, summary["rhat"].idxmax()
        assert np.all(res.item_acceptance > 0.6)
    assert res.correlation_acceptance is not None and np.all(res.correlation_acceptance > 0.6)
    assert np.all(res.scale_acceptance > 0.3)
    for k in range(2):
        for j, item in enumerate(res.item_names):
            if PATTERN[j, k]:
                row = summary.loc[f"a{k + 1}"].loc[item]
                assert abs(row["mean"] - a[j, k]) < 4 * row["sd"] + 0.05, (item, k, row)
    for j, item in enumerate(res.item_names):
        row = summary.loc["d"].loc[item]
        assert abs(row["mean"] - d[j]) < 4 * row["sd"] + 0.05, (item, row)
    row = summary.loc["cor"].loc["F1~F2"]
    assert abs(row["mean"] - 0.4) < 4 * row["sd"] + 0.02, row
    assert res.theta_mean.shape == (1500, 2)
    for k in range(2):
        assert np.corrcoef(theta[:, k], res.theta_mean[:, k])[0, 1] > 0.75


@pytest.mark.slow
def test_logistic_and_graded_recovery_with_factors() -> None:
    y, _, _, _ = _simulate(52, 800, PATTERN, 0.3)
    res = _quiet(
        gibbs_logistic_2pl, y, key=jax.random.key(8), n_warmup=300, n_draws=500, factors=FACTORS
    )
    assert res.settings["link"] == "logit" and res.settings["n_factors"] == 2
    assert res.summary()["rhat"].max() < 1.05
    # Graded items with a factor pattern: codes 0..2 from two thresholds.
    rng = np.random.default_rng(53)
    theta = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], size=800)
    eta = theta @ (PATTERN * 1.3).T
    codes = rng.uniform(size=eta.shape)[:, :, None] < stats.norm.cdf(eta[:, :, None] + [0.6, -0.6])
    graded = _quiet(
        gibbs_probit_graded,
        codes.sum(axis=2).astype(float),
        key=jax.random.key(9),
        n_warmup=300,
        n_draws=500,
        factors=FACTORS,
    )
    summary = graded.summary()
    assert summary["rhat"].max() < 1.05
    row = summary.loc["cor"].loc["F1~F2"]
    assert abs(row["mean"] - 0.5) < 4 * row["sd"] + 0.02, row
    for k in range(2):
        rows = summary.loc[f"a{k + 1}"]
        assert np.all(np.abs(rows["mean"] - 1.3) < 4 * rows["sd"] + 0.1), rows


@pytest.mark.slow
@pytest.mark.parametrize(
    ("function", "extra"),
    [
        (gibbs_probit_2pl, {}),
        (gibbs_probit_2pl, {"item_step": "augmented"}),
        (gibbs_logistic_2pl, {}),
        (gibbs_probit_2pl, {"group": ["a"] * 30 + ["b"] * 15 + ["c"] * 15}),
        (gibbs_probit_graded, {}),
    ],
    ids=["probit", "probit_augmented", "logistic", "groups", "graded"],
)
def test_one_factor_matches_the_function_without_factors(function: Any, extra: Any) -> None:
    rng = np.random.default_rng(54)
    y = (rng.uniform(size=(60, 6)) < 0.6).astype(float)
    if function is gibbs_probit_graded:
        y = y + (rng.uniform(size=y.shape) < 0.4)
    y[rng.uniform(size=y.shape) < 0.1] = np.nan
    settings: dict[str, Any] = dict(key=jax.random.key(10), n_chains=2, n_warmup=20, n_draws=40)
    plain = _quiet(function, y, **settings, **extra)
    names = [f"item{j + 1}" for j in range(6)]
    factor = _quiet(function, y, **settings, **extra, factors={"theta": names})
    assert factor.factor_names == ("theta",) and factor.factor_correlation is None
    np.testing.assert_allclose(factor.a[..., 0], plain.a, rtol=1e-9)
    np.testing.assert_allclose(factor.d, plain.d, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(factor.theta_mean[:, 0], plain.theta_mean, rtol=1e-8, atol=1e-11)
    if plain.group_sd is not None:
        assert factor.group_sd is not None
        np.testing.assert_allclose(factor.group_sd[..., 0], plain.group_sd, rtol=1e-9)


@pytest.mark.slow
def test_missing_responses_names_summary_and_orthogonal_groups() -> None:
    y, _, _, _ = _simulate(55, 120, PATTERN, 0.0, missing=0.2)
    frame = pd.DataFrame(y, columns=[f"q{j}" for j in range(10)])
    factors = {
        "verbal": [f"q{j}" for j in range(10) if PATTERN[j, 0]],
        "math": lambda name: PATTERN[int(name[1:]), 1] > 0,
    }
    res = _quiet(
        gibbs_probit_2pl,
        frame,
        key=jax.random.key(11),
        n_chains=2,
        n_warmup=30,
        n_draws=40,
        store_theta=True,
        factors=factors,
        correlated=False,
        group=["x"] * 60 + ["y"] * 60,
    )
    assert res.factor_names == ("verbal", "math") and res.factor_correlation is None
    assert res.correlation_acceptance is None and res.settings["correlated"] is False
    assert res.group_mean is not None and res.group_mean.shape == (2, 40, 2, 2)
    assert res.slope_mask is not None and res.slope_mask.sum() == 12
    summary = res.summary()
    assert list(summary.loc["a2"].index) == ["q4", "q5", "q6", "q7", "q8", "q9"]
    assert "cor" not in summary.index.get_level_values(0)
    assert list(summary.loc["group_sd"].index) == ["y:verbal", "y:math"]
    assert np.all(np.isfinite(summary[["mean", "sd"]].to_numpy()))
    assert res.theta is not None and res.theta.shape == (2, 40, 120, 2)
    np.testing.assert_allclose(res.theta.mean(axis=(0, 1)), res.theta_mean, atol=1e-10)


@pytest.mark.slow
def test_same_key_same_draws_and_warning() -> None:
    y, _, _, _ = _simulate(56, 50, PATTERN, 0.3)
    settings: dict[str, Any] = dict(n_chains=2, n_warmup=10, n_draws=20, factors=FACTORS)
    with pytest.warns(ExperimentalWarning):
        first = gibbs_probit_2pl(y, key=jax.random.key(3), **settings)
    second = _quiet(gibbs_probit_2pl, y, key=jax.random.key(3), **settings)
    np.testing.assert_array_equal(first.a, second.a)
    assert first.factor_correlation is not None and second.factor_correlation is not None
    np.testing.assert_array_equal(first.factor_correlation, second.factor_correlation)
    np.testing.assert_array_equal(first.theta_mean, second.theta_mean)


def test_specification_errors() -> None:
    y, _, _, _ = _simulate(57, 30, PATTERN, 0.3)
    key = jax.random.key(0)

    def run(**kwargs: Any) -> GibbsResult:
        return _quiet(gibbs_probit_2pl, y, key=key, n_warmup=1, n_draws=1, **kwargs)

    with pytest.raises(SpecificationError, match="unknown items"):
        run(factors={"F1": ["item1", "nope"], "F2": ["item2"]})
    with pytest.raises(SpecificationError, match="load on no factor"):
        run(factors={"F1": ["item1", "item2"], "F2": ["item3"]})
    with pytest.raises(SpecificationError, match="has no items"):
        run(factors={"F1": [f"item{j + 1}" for j in range(10)], "F2": []})
    with pytest.raises(SpecificationError, match="single string"):
        run(factors={"F1": "item1"})
    with pytest.raises(SpecificationError, match="non-empty mapping"):
        run(factors={})
    with pytest.raises(SpecificationError, match="asis"):
        run(factors=FACTORS, item_step="asis")
    with pytest.raises(SpecificationError, match="orthogonal"):
        run(factors=FACTORS, group=["a"] * 15 + ["b"] * 15)
    with pytest.raises(SpecificationError, match="correlated=False needs factors"):
        run(correlated=False)
    with pytest.raises(SpecificationError, match="free slopes on a factor"):
        _quiet(gibbs_probit_2pl, y[:6], key=key, factors=FACTORS)
    names = [f"item{j + 1}" for j in range(10)]
    with pytest.raises(IdentificationError, match="fixed slope"):
        run(factors={"F1": names, "F2": names[:5]})
    with pytest.raises(IdentificationError, match="same items"):
        run(factors={"F1": names, "F2": names}, correlated=False)
    with pytest.raises(SpecificationError, match="correlation_concentration"):
        from flexpyirt.experimental import GibbsPriors

        GibbsPriors(correlation_concentration=0.0)


# --- V95l: posterior against NUTS (NumPyro) ----------------------------------------------------


@cache
def _reference_fit() -> tuple[dict[str, Any], GibbsResult]:
    path = Path(__file__).parent / "reference" / "gibbs" / "v95l_factors_numpyro.json"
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
        key=jax.random.key(199),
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
    ref, _ = _reference_fit()
    assert ref["meta"]["divergences"] == 0
    assert max(max(ref[b]["rhat"]) for b in ("a", "d", "cor", "theta")) < 1.01


@pytest.mark.slow
def test_item_and_correlation_posterior_matches_nuts() -> None:
    ref, res = _reference_fit()
    assert res.slope_mask is not None and res.factor_correlation is not None
    rows, cols = np.nonzero(res.slope_mask)
    slopes = res.a[:, :, rows, cols]
    pairs = [(k, m) for k in range(res.slope_mask.shape[1]) for m in range(k + 1, 2)]
    cor = np.stack([res.factor_correlation[:, :, m, k] for k, m in pairs], axis=2)
    for draws, values in ((slopes, ref["a"]), (res.d, ref["d"]), (cor, ref["cor"])):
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
    assert np.max(np.abs(z_mean)) < 4.5
    assert np.max(np.abs(z_sd)) < 4.5
    assert 0.6 < np.mean(z_mean**2) < 1.5
    assert 0.6 < np.mean(z_sd**2) < 1.5
