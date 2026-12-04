r"""Experimental probit graded Gibbs sampler (DESIGN.md §43.14; V95j).

The external reference is a long NUTS run of the same model and priors in NumPyro
(``validation/numpyro/v95j_graded_reference.py``, committed as
``tests/reference/gibbs/v95j_graded_numpyro.json``).

:math:`P(y_{ij}\ge k\mid\theta_i)=\Phi(a_j\theta_i+d_{jk})` with ordered thresholds. The
joint-distribution test (Geweke, 2004) draws the thresholds from their prior by sorting iid
normals and checks the plain sweep (Albert & Chib, 1993), the collapsed item step (Cowles, 1996),
each group move and several groups; a Metropolis ratio without the proposal density and a location
move that shifts only the first threshold must fail it.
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
    gibbs_probit_2pl,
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
)

# Items with 2, 3 and 4 categories; the thresholds are padded to 3.
THRESHOLD_MASK = jnp.asarray([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
N_PERSONS = 8

# Three groups (6 reference persons, two focal groups of 4).
GROUP = jnp.asarray([0] * 6 + [1] * 4 + [2] * 4, dtype=jnp.int32)
GROUP_SIZE = jnp.asarray([6.0, 4.0, 4.0])


def _run(responses: Any, **kwargs: Any) -> GibbsResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        return gibbs_probit_graded(responses, **kwargs)


# --- joint-distribution test -------------------------------------------------------------------


def _positive_normal(key: jax.Array, mean: jax.Array, sd: jax.Array, shape: tuple[int, ...]) -> Any:
    return mean + sd * _gibbs.std_normal_above(key, jnp.full(shape, -mean / sd))


def _ordered_prior(key: jax.Array) -> jax.Array:
    """Thresholds from their prior: iid normals sorted in decreasing order, padding 0."""
    n_items, width = THRESHOLD_MASK.shape
    raw = PRIOR.intercept_mean + PRIOR.intercept_sd * jax.random.normal(key, (n_items, width))
    # Sort only the real entries: padding goes to the end as -inf, then back to 0.
    real = jnp.where(THRESHOLD_MASK > 0.0, raw, -jnp.inf)
    ordered = -jnp.sort(-real, axis=1)
    return jnp.where(THRESHOLD_MASK > 0.0, ordered, 0.0)


@partial(jax.jit, static_argnames=("moves", "n_iter", "grouped"))
def _successive_conditional(
    key: jax.Array, *, moves: _gibbs.Moves, n_iter: int, grouped: bool
) -> jax.Array:
    """Geweke's successive-conditional simulator: y | parameters, then one sweep given y."""
    n_items = THRESHOLD_MASK.shape[0]
    n_persons = GROUP.shape[0] if grouped else N_PERSONS
    key_init, key_run = jax.random.split(key)
    k_a, k_d, k_t, k_m, k_s = jax.random.split(key_init, 5)
    init = _gibbs.State(
        theta=jax.random.normal(k_t, (n_persons,)),
        a=_positive_normal(k_a, PRIOR.slope_mean, PRIOR.slope_sd, (n_items,)),
        d=_ordered_prior(k_d),
    )
    data = _gibbs.Data(
        y=jnp.zeros((n_persons, n_items)),
        mask=jnp.ones((n_persons, n_items)),
        threshold_mask=THRESHOLD_MASK,
    )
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
        eta = state.theta[:, None] * state.a[None, :]
        u = jax.random.uniform(k_y, eta.shape)
        at_least = ndtr(eta[:, :, None] + state.d[None, :, :])
        y = jnp.sum(THRESHOLD_MASK[None] * (u[:, :, None] < at_least), axis=2)
        new, _ = _gibbs.sweep(k_sweep, state, data._replace(y=y), PRIOR, moves)
        return new, jnp.stack(
            [new.a[0], new.a[2], new.d[0, 0], new.d[2, 0], new.d[2, 1], new.d[2, 2], new.theta[0]]
        )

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
    # Order statistics of three iid N(0, 1): the largest has mean 3 / (2 sqrt(pi)) and second
    # moment 1 + sqrt(3) / (2 pi); the middle one mean 0 and second moment 1 - sqrt(3) / pi.
    top_mean = 3.0 / (2.0 * np.sqrt(np.pi))
    top_var = 1.0 + np.sqrt(3.0) / (2.0 * np.pi) - top_mean**2
    middle_var = 1.0 - np.sqrt(3.0) / np.pi
    sd = float(PRIOR.intercept_sd)
    exact = {
        "a_binary": (float(slope.mean()), float(slope.var())),
        "a_graded": (float(slope.mean()), float(slope.var())),
        "d_binary": (0.0, sd**2),
        "d1": (sd * top_mean, sd**2 * top_var),
        "d2": (0.0, sd**2 * middle_var),
        "d3": (-sd * top_mean, sd**2 * top_var),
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
    return _gibbs.Moves(graded=True, **kwargs)


@pytest.mark.parametrize(
    ("moves", "grouped"),
    [
        pytest.param(
            _moves(location=False, scale=False, collapsed_items=False),
            False,
            marks=pytest.mark.slow,
        ),
        pytest.param(
            _moves(location=True, scale=False, collapsed_items=False), False, marks=pytest.mark.slow
        ),
        pytest.param(
            _moves(location=False, scale=True, collapsed_items=False), False, marks=pytest.mark.slow
        ),
        pytest.param(
            _moves(location=False, scale=False, collapsed_items=True), False, marks=pytest.mark.slow
        ),
        pytest.param(
            _moves(location=True, scale=True, collapsed_items=True), False, marks=pytest.mark.slow
        ),
        pytest.param(
            _moves(location=True, scale=True, collapsed_items=True), True, marks=pytest.mark.slow
        ),
    ],
    ids=["plain", "location", "scale", "collapsed", "all", "groups_all"],
)
def test_joint_distribution(moves: _gibbs.Moves, grouped: bool) -> None:
    z = _prior_z_scores(moves, seed=43, grouped=grouped)
    assert max(abs(v) for v in z.values()) < 4.0, z


@pytest.mark.slow
def test_joint_distribution_detects_a_ratio_without_the_proposal_density() -> None:
    # Dropping -log q(b') + log q(b) makes the independence sampler target p * q, not p.
    broken = _moves(
        location=False, scale=False, collapsed_items=True, threshold_proposal_ratio=False
    )
    z = _prior_z_scores(broken, seed=43)
    assert max(abs(v) for v in z.values()) > 8.0, z


@pytest.mark.slow
def test_joint_distribution_detects_a_location_move_that_shifts_one_threshold() -> None:
    # The 2PL location move applied to the first threshold only: the likelihood is no longer
    # invariant along the move, so it must shift every threshold.
    broken = _moves(location=True, scale=False, collapsed_items=False, count_thresholds=False)
    z = _prior_z_scores(broken, seed=43)
    assert max(abs(v) for v in z.values()) > 8.0, z


# --- kernel ------------------------------------------------------------------------------------


def test_two_categories_are_the_probit_2pl_likelihood() -> None:
    # With K = 2 the collapsed target is the probit 2PL item log posterior with d = d_1.
    rng = np.random.default_rng(7)
    theta = jnp.asarray(rng.normal(size=40))
    y = jnp.asarray((rng.uniform(size=(40, 1)) < 0.6).astype(float))
    mask = jnp.asarray((rng.uniform(size=(40, 1)) > 0.1).astype(float))
    data = _gibbs.Data(y=y, mask=mask)
    for a, d in ((0.7, -0.4), (1.9, 1.3)):
        value, _, _ = _gibbs._item_log_posterior(
            jnp.asarray([a]), jnp.asarray([d]), theta, data, PRIOR, False
        )
        graded = _gibbs._graded_item_log_posterior(
            jnp.asarray([a, d]),
            theta,
            y[:, 0].astype(jnp.int32),
            mask[:, 0] > 0.0,
            jnp.asarray([1.0]),
            PRIOR,
        )
        np.testing.assert_allclose(float(graded), float(value[0]), rtol=1e-12)


def test_log_prob_between_is_accurate_in_both_tails() -> None:
    lower = jnp.asarray([-40.0, 8.0, -1.0, -9.0])
    upper = jnp.asarray([-39.0, 9.0, 1.0, -8.5])
    # The lower-tail pair by scipy's log CDF; the others by the side without cancellation.
    expected = [
        float(
            stats.norm.logcdf(-39.0)
            + np.log1p(-np.exp(stats.norm.logcdf(-40.0) - stats.norm.logcdf(-39.0)))
        ),
        float(np.log(stats.norm.sf(8.0) - stats.norm.sf(9.0))),
        float(np.log(stats.norm.cdf(1.0) - stats.norm.cdf(-1.0))),
        float(np.log(stats.norm.cdf(-8.5) - stats.norm.cdf(-9.0))),
    ]
    np.testing.assert_allclose(
        np.asarray(_gibbs._log_prob_between(lower, upper)), expected, rtol=1e-10
    )


def test_graded_moves_are_refused_with_logistic_or_interweave() -> None:
    state = _gibbs.State(theta=jnp.zeros(4), a=jnp.ones(3), d=jnp.zeros((3, 3)))
    data = _gibbs.Data(y=jnp.zeros((4, 3)), mask=jnp.ones((4, 3)), threshold_mask=THRESHOLD_MASK)
    for moves in (_moves(logistic=True), _moves(collapsed_items=False, interweave=True)):
        with pytest.raises(SpecificationError, match="probit only"):
            _gibbs.sweep(jax.random.key(0), state, data, PRIOR, moves)
    with pytest.raises(SpecificationError, match="threshold_mask"):
        _gibbs.sweep(jax.random.key(0), state, data._replace(threshold_mask=None), PRIOR, _moves())


# --- public function ---------------------------------------------------------------------------


def _simulate(
    seed: int, n_persons: int, n_categories: tuple[int, ...], missing: float = 0.0
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=n_persons)
    a = np.linspace(0.8, 1.8, len(n_categories))
    thresholds = [np.sort(rng.normal(0.0, 1.0, k - 1))[::-1] for k in n_categories]
    y = np.empty((n_persons, len(n_categories)))
    for j, d in enumerate(thresholds):
        at_least = stats.norm.cdf(a[j] * theta[:, None] + d[None, :])
        y[:, j] = (rng.uniform(size=n_persons)[:, None] < at_least).sum(axis=1)
    y[rng.uniform(size=y.shape) < missing] = np.nan
    return y, a, thresholds, theta


@pytest.mark.slow
@pytest.mark.parametrize("item_step", ["collapsed", "augmented"])
def test_recovery(item_step: str) -> None:
    y, a, thresholds, theta = _simulate(31, 800, (2, 3, 4, 5, 4, 3), missing=0.05)
    res = _run(y, key=jax.random.key(5), n_warmup=500, n_draws=1000, item_step=item_step)
    summary = res.summary()
    assert res.settings["model"] == "graded"
    assert res.n_categories == (2, 3, 4, 5, 4, 3)
    if item_step == "collapsed":
        assert summary["rhat"].max() < 1.05
        assert np.all(res.item_acceptance > 0.6)
    for j, item in enumerate(res.item_names):
        row = summary.loc["a"].loc[item]
        assert abs(row["mean"] - a[j]) < 4 * row["sd"] + 0.05, (item, row)
        for k, value in enumerate(thresholds[j]):
            row = summary.loc[f"d{k + 1}"].loc[item]
            assert abs(row["mean"] - value) < 4 * row["sd"] + 0.05, (item, k, row)
    assert np.corrcoef(theta, res.theta_mean)[0, 1] > 0.85


@pytest.mark.slow
def test_binary_items_agree_with_the_2pl_sampler() -> None:
    y, _, _, _ = _simulate(32, 300, (2, 2, 2, 2, 2))
    settings: dict[str, Any] = dict(key=jax.random.key(6), n_warmup=500, n_draws=3000)
    graded = _run(y, **settings)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        twopl = gibbs_probit_2pl(y, **settings)
    for name, first, second in (("a", graded.a, twopl.a), ("d", graded.d[..., 0], twopl.d)):
        for j in range(first.shape[2]):
            x, w = first[:, :, j], second[:, :, j]
            z_mean = (x.mean() - w.mean()) / np.hypot(mcse_mean(x), mcse_mean(w))
            z_sd = (x.std(ddof=1) - w.std(ddof=1)) / np.hypot(mcse_sd(x), mcse_sd(w))
            assert abs(z_mean) < 4.0 and abs(z_sd) < 4.0, (name, j, z_mean, z_sd)


@pytest.mark.slow
def test_missing_responses_empty_category_and_names() -> None:
    y, _, _, _ = _simulate(33, 60, (2, 3, 4), missing=0.2)
    # Category 1 of the third item never occurs, and n_categories adds an unobserved top category
    # to the second item.
    y[y[:, 2] == 1.0, 2] = 2.0
    frame = pd.DataFrame(y, columns=["x", "y", "z"])
    res = _run(
        frame,
        n_categories=[2, 4, 4],
        key=jax.random.key(8),
        n_chains=2,
        n_warmup=20,
        n_draws=30,
        store_theta=True,
    )
    assert res.item_names == ("x", "y", "z")
    assert res.n_categories == (2, 4, 4)
    assert res.d.shape == (2, 30, 3, 3)
    assert np.all(np.isnan(res.d[:, :, 0, 1:])) and np.all(np.isfinite(res.d[:, :, 1:, :]))
    assert np.all(np.diff(res.d[:, :, 1:, :], axis=3) < 0.0)
    summary = res.summary()
    assert list(summary.loc["d3"].index) == ["y", "z"]
    assert np.all(np.isfinite(summary[["mean", "sd"]].to_numpy()))
    assert res.theta is not None
    np.testing.assert_allclose(res.theta.mean(axis=(0, 1)), res.theta_mean, atol=1e-10)


@pytest.mark.slow
def test_same_key_same_draws_and_warning() -> None:
    y, _, _, _ = _simulate(34, 40, (3, 2, 4))
    with pytest.warns(ExperimentalWarning):
        first = gibbs_probit_graded(y, key=jax.random.key(3), n_chains=2, n_warmup=10, n_draws=20)
    second = _run(y, key=jax.random.key(3), n_chains=2, n_warmup=10, n_draws=20)
    np.testing.assert_array_equal(first.a, second.a)
    np.testing.assert_array_equal(first.d, second.d)
    np.testing.assert_array_equal(first.theta_mean, second.theta_mean)


def test_specification_errors() -> None:
    y, _, _, _ = _simulate(35, 20, (3, 2, 4))
    key = jax.random.key(0)
    with pytest.raises(SpecificationError, match="integer category codes"):
        _run(np.where(y == 1.0, 0.5, y), key=key)
    with pytest.raises(SpecificationError, match="integer category codes"):
        _run(np.where(y == 1.0, -1.0, y), key=key)
    with pytest.raises(SpecificationError, match="integers >= 2"):
        _run(y, n_categories=1, key=key)
    with pytest.raises(SpecificationError, match="one per item"):
        _run(y, n_categories=[3, 3], key=key)
    with pytest.raises(SpecificationError, match="has code 3"):
        _run(y, n_categories=[3, 2, 3], key=key)
    with pytest.raises(SpecificationError, match="item_step"):
        _run(y, item_step="asis", key=key)  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="reference_group needs group"):
        _run(y, reference_group="a", key=key)
    with pytest.raises(SpecificationError, match="more persons than items"):
        _run(y[:3], key=key)


# --- V95j: posterior against NUTS (NumPyro) ----------------------------------------------------


@cache
def _reference_fit() -> tuple[dict[str, Any], GibbsResult]:
    path = Path(__file__).parent / "reference" / "gibbs" / "v95j_graded_numpyro.json"
    ref: dict[str, Any] = json.loads(path.read_text())
    y = np.array(
        [[np.nan if v is None else v for v in row] for row in ref["responses"]], dtype=np.float64
    )
    res = _run(
        y,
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


def _real_thresholds(res: GibbsResult) -> np.ndarray:
    """Thresholds item-major over the real ones, shape (chains, draws, sum_j (K_j - 1))."""
    assert res.n_categories is not None
    columns = [res.d[:, :, j, k] for j, n in enumerate(res.n_categories) for k in range(n - 1)]
    return np.stack(columns, axis=2)


@pytest.mark.slow
def test_reference_run_converged() -> None:
    ref, _ = _reference_fit()
    assert ref["meta"]["divergences"] == 0
    assert max(max(ref[b]["rhat"]) for b in ("a", "d", "theta")) < 1.01


@pytest.mark.slow
def test_item_posterior_matches_nuts() -> None:
    ref, res = _reference_fit()
    assert res.n_categories == tuple(ref["meta"]["n_categories"])
    for draws, values in ((res.a, ref["a"]), (_real_thresholds(res), ref["d"])):
        z_mean, z_sd = _z_scores(draws, values)
        assert np.max(np.abs(z_mean)) < 4.0, z_mean
        assert np.max(np.abs(z_sd)) < 4.0, z_sd


@pytest.mark.slow
def test_person_posterior_matches_nuts() -> None:
    ref, res = _reference_fit()
    assert res.theta is not None
    step = ref["meta"]["person_step"]
    z_mean, z_sd = _z_scores(res.theta[:, :, ::step], ref["theta"])
    # 100 persons: a per-person bound of 4.5 MCSE, and the z-scores should look standard normal.
    assert np.max(np.abs(z_mean)) < 4.5
    assert np.max(np.abs(z_sd)) < 4.5
    assert 0.6 < np.mean(z_mean**2) < 1.5
    assert 0.6 < np.mean(z_sd**2) < 1.5
