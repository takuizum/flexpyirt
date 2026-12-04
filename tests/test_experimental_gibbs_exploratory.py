"""Exploratory models in the Gibbs sampler (experimental; DESIGN.md §43.17).

The joint-distribution test (Geweke, 2004) runs on rotation-invariant statistics, because the
exploratory posterior is invariant under orthogonal rotations; the rotation and alignment of the
draws are tested on synthetic draws with known rotations, sign flips and permutations; recovery is
checked up to rotation (Tucker congruence after Procrustes) and against BA-EM's exploratory fit;
V95m compares rotation-invariant quantities with NUTS in NumPyro.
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
from scipy.optimize import linear_sum_assignment
from scipy.special import expit
from scipy.special import ndtr as normal_cdf

from flexpyirt import BAEM, Model, TwoPL, fit
from flexpyirt.errors import SpecificationError
from flexpyirt.experimental import (
    ExperimentalWarning,
    GibbsResult,
    _gibbs,
    _gibbs_exploratory,
    gibbs_logistic_2pl,
    gibbs_logistic_rasch,
    gibbs_probit_2pl,
    gibbs_probit_graded,
    mcse_mean,
)
from flexpyirt.rotation import rotate

# Rotation-invariant prior: a_j ~ N(0, I) (slope_mean is 0 for the exploratory model).
PRIOR = _gibbs.Prior(
    slope_mean=jnp.asarray(0.0),
    slope_sd=jnp.asarray(1.0),
    intercept_mean=jnp.asarray(0.0),
    intercept_sd=jnp.asarray(1.0),
)
N_ITEMS, N_FACTORS, N_PERSONS = 5, 2, 10
SLOPE_MASK = jnp.ones((N_ITEMS, N_FACTORS))
THRESHOLD_MASK = jnp.asarray([[1.0, 0.0], [1.0, 1.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0]])


def _quiet(function: Any, *args: Any, **kwargs: Any) -> GibbsResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        result: GibbsResult = function(*args, **kwargs)
    return result


def _moves(**kwargs: Any) -> _gibbs.Moves:
    return _gibbs.Moves(factors=True, unconstrained_slopes=True, **kwargs)


# --- joint-distribution test -------------------------------------------------------------------


def _ordered_prior(key: jax.Array) -> jax.Array:
    raw = PRIOR.intercept_sd * jax.random.normal(key, THRESHOLD_MASK.shape)
    real = jnp.where(THRESHOLD_MASK > 0.0, raw, -jnp.inf)
    return jnp.where(THRESHOLD_MASK > 0.0, -jnp.sort(-real, axis=1), 0.0)


@partial(jax.jit, static_argnames=("moves", "n_iter", "graded"))
def _successive_conditional(
    key: jax.Array, *, moves: _gibbs.Moves, n_iter: int, graded: bool
) -> jax.Array:
    """Geweke's successive-conditional simulator on rotation-invariant statistics."""
    key_init, key_run = jax.random.split(key)
    k_a, k_d, k_t = jax.random.split(key_init, 3)
    a = PRIOR.slope_sd * jax.random.normal(k_a, (N_ITEMS, N_FACTORS))
    d = _ordered_prior(k_d) if graded else PRIOR.intercept_sd * jax.random.normal(k_d, (N_ITEMS,))
    theta = jax.random.normal(k_t, (N_PERSONS, N_FACTORS))
    data = _gibbs.Data(
        y=jnp.zeros((N_PERSONS, N_ITEMS)),
        mask=jnp.ones((N_PERSONS, N_ITEMS)),
        slope_mask=SLOPE_MASK,
        threshold_mask=THRESHOLD_MASK if graded else None,
    )
    init = _gibbs.State(theta=theta, a=a, d=d)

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
        new, _ = _gibbs.sweep(k_sweep, state, data._replace(y=y), PRIOR, moves)
        a0, a1, t0 = new.a[0], new.a[1], new.theta[0]
        stats_ = jnp.stack(
            [
                a0 @ a0,
                a0 @ a1,
                a0 @ t0,
                t0 @ t0,
                new.d[1, 0] if graded else new.d[0],
                jnp.mean(jnp.sum(new.theta**2, axis=1)) / N_FACTORS,
            ]
        )
        return new, stats_

    _, out = jax.lax.scan(step, init, jax.random.split(key_run, n_iter))
    return out


def _prior_z_scores(
    moves: _gibbs.Moves, *, graded: bool = False, seed: int = 46, n_iter: int = 40_000
) -> dict[str, float]:
    out = np.asarray(
        _successive_conditional(jax.random.key(seed), moves=moves, n_iter=n_iter, graded=graded)
    )
    # With K = 2 and unit prior variances: |a|^2 and |theta|^2 are chi^2_2 (mean 2, variance 4);
    # a_1'a_2 and a'theta have mean 0 and variance 2.
    top = 1.0 / np.sqrt(np.pi)
    exact = {
        "aa11": (2.0, 4.0),
        "aa12": (0.0, 2.0),
        "a_theta": (0.0, 2.0),
        "theta_sq": (2.0, 4.0),
        "d": (top, 1.0 - top**2) if graded else (0.0, 1.0),
    }
    z: dict[str, float] = {}
    for column, (name, (mean, var)) in enumerate(exact.items()):
        x = out[:, column]
        z[f"{name}_mean"] = float((x.mean() - mean) / mcse_mean(x[None, :]))
        sq = (x - mean) ** 2
        z[f"{name}_var"] = float((sq.mean() - var) / mcse_mean(sq[None, :]))
    x = out[:, -1]
    z["theta_sq_mean_mean"] = float((x.mean() - 1.0) / mcse_mean(x[None, :]))
    return z


@pytest.mark.slow
@pytest.mark.parametrize(
    ("moves", "graded"),
    [
        (_moves(location=False, scale=False, collapsed_items=False), False),
        (_moves(location=True, scale=False, collapsed_items=False), False),
        (_moves(location=False, scale=True, collapsed_items=False), False),
        (_moves(location=False, scale=False, collapsed_items=True), False),
        (_moves(location=True, scale=True, collapsed_items=True), False),
        (_moves(location=True, scale=True, collapsed_items=True, logistic=True), False),
        (_moves(location=False, scale=False, collapsed_items=False, logistic=True), False),
        (_moves(location=False, scale=False, collapsed_items=False, graded=True), True),
        (_moves(location=True, scale=True, collapsed_items=True, graded=True), True),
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
    ],
)
def test_joint_distribution(moves: _gibbs.Moves, graded: bool) -> None:
    z = _prior_z_scores(moves, graded=graded)
    assert max(abs(v) for v in z.values()) < 4.0, z


@pytest.mark.slow
def test_joint_distribution_detects_truncated_slopes() -> None:
    # The confirmatory slope step (each slope truncated to be positive) under the exploratory
    # prior: the sampler then targets the truncated posterior, which a_1'a_2 shows at once.
    broken = _gibbs.Moves(factors=True, location=False, scale=False, collapsed_items=False)
    z = _prior_z_scores(broken, n_iter=20_000)
    assert max(abs(v) for v in z.values()) > 8.0, z


def test_unconstrained_slope_refusals() -> None:
    state = _gibbs.State(theta=jnp.zeros((4, 2)), a=jnp.ones((5, 2)), d=jnp.zeros(5))
    data = _gibbs.Data(y=jnp.zeros((4, 5)), mask=jnp.ones((4, 5)), slope_mask=SLOPE_MASK)
    key = jax.random.key(0)
    with pytest.raises(SpecificationError, match="needs factors"):
        _gibbs.sweep(
            key,
            state._replace(theta=jnp.zeros(4), a=jnp.ones(5)),
            data._replace(slope_mask=None),
            PRIOR,
            _gibbs.Moves(unconstrained_slopes=True),
        )
    with pytest.raises(SpecificationError, match="orthogonal factors and one group"):
        _gibbs.sweep(
            key,
            state._replace(correlation=jnp.eye(2)),
            data,
            PRIOR._replace(correlation_concentration=jnp.asarray(1.0)),
            _moves(),
        )


# --- rotation and alignment of the draws -------------------------------------------------------


def _haar(rng: np.random.Generator, n: int, k: int) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(n, k, k)))
    out: np.ndarray = q * np.sign(np.diagonal(r, axis1=1, axis2=2))[:, None, :]
    return out


LOADINGS = np.array(
    [
        [0.75, 0.05],
        [0.70, 0.00],
        [0.65, 0.10],
        [0.40, 0.45],
        [0.05, 0.70],
        [0.00, 0.80],
        [0.10, 0.60],
    ]
)


def test_alignment_recovers_known_permutations_and_signs() -> None:
    rng = np.random.default_rng(5)
    n_draws, n_factors = 200, 3
    base = np.column_stack([LOADINGS, rng.uniform(0.0, 0.3, len(LOADINGS))])
    perms = np.stack([rng.permutation(n_factors) for _ in range(n_draws)])
    signs = rng.choice([-1.0, 1.0], size=(n_draws, n_factors))
    noise = 0.02 * rng.normal(size=(n_draws, *base.shape))
    draws = np.take_along_axis((base + noise)[:, :, :], perms[:, None, :], axis=2) * signs[:, None]
    permutation, sign, reference = _gibbs_exploratory.align_signed_permutations(draws, base)
    aligned = np.take_along_axis(draws, permutation[:, None, :], axis=2) * sign[:, None, :]
    np.testing.assert_allclose(aligned, base + noise, atol=1e-12)
    np.testing.assert_allclose(reference, base, atol=0.01)
    # Started from a scrambled draw, the final reference is the base up to one signed permutation.
    _, _, reference2 = _gibbs_exploratory.align_signed_permutations(draws, draws[7])
    cross = reference2.T @ base
    order = np.empty(n_factors, dtype=int)
    rows, cols = linear_sum_assignment(-np.abs(cross))
    order[cols] = rows
    sign = np.sign(cross[order, np.arange(n_factors)])
    np.testing.assert_allclose(reference2[:, order] * sign, base, atol=0.01)


@pytest.mark.parametrize("rotation", ["oblimin", "varimax", "geomin", "none"])
def test_rotate_and_align_undoes_known_rotations(rotation: str) -> None:
    rng = np.random.default_rng(6)
    n_chains, n_draws = 2, 15
    # Slopes whose standardized loadings are LOADINGS, turned by a random orthogonal R per draw.
    slopes0 = LOADINGS / np.sqrt(1.0 - np.sum(LOADINGS**2, axis=1, keepdims=True))
    rotations = _haar(rng, n_chains * n_draws, 2)
    slopes = (slopes0 @ rotations).reshape(n_chains, n_draws, *slopes0.shape)
    out = _gibbs_exploratory.rotate_and_align(slopes, scale=1.0, rotation=rotation)
    flat = out.loadings.reshape(-1, *LOADINGS.shape)
    # Every draw is the same matrix after rotation and alignment.
    np.testing.assert_allclose(flat, np.broadcast_to(flat[0], flat.shape), atol=1e-6)
    np.testing.assert_allclose(
        out.communality,
        np.broadcast_to(np.sum(LOADINGS**2, axis=1), out.communality.shape),
        atol=1e-12,
    )
    if rotation != "none":
        expected = rotate(LOADINGS, method=rotation)  # type: ignore[arg-type]
        lam = expected.loadings.to_numpy()
        # Equal up to a common signed permutation of the columns.
        cross = flat[0].T @ lam
        order = np.argmax(np.abs(cross), axis=1)
        sign = np.sign(cross[np.arange(2), order])
        np.testing.assert_allclose(flat[0], lam[:, order] * sign, atol=1e-6)
        assert out.oblique == expected.oblique
    # The slopes and persons are transformed together (G H' = I), so eta is unchanged.
    raw = slopes.reshape(-1, *slopes0.shape)
    theta = rng.normal(size=(n_chains * n_draws, 4, 2))
    rotated_theta = theta @ out.person_transform.reshape(-1, 2, 2)
    eta = np.einsum("sjk,snk->snj", raw, theta)
    eta_rotated = np.einsum("sjk,snk->snj", out.slopes.reshape(raw.shape), rotated_theta)
    np.testing.assert_allclose(eta_rotated, eta, atol=1e-10)


def test_rotate_and_align_reports_unconverged_draws() -> None:
    rng = np.random.default_rng(7)
    slopes = rng.normal(size=(1, 3, len(LOADINGS), 2))
    out = _gibbs_exploratory.rotate_and_align(
        slopes, scale=1.0, rotation="oblimin", rotation_options={"max_iter": 1}
    )
    assert out.n_unconverged > 0


# --- public functions --------------------------------------------------------------------------


def _simulate(seed: int, n_persons: int, logistic: bool) -> tuple[pd.DataFrame, np.ndarray]:
    """Two correlated factors (rho 0.3), standardized loadings LOADINGS plus one more item."""
    rng = np.random.default_rng(seed)
    lam = np.vstack([LOADINGS, [0.0, 0.7]])
    scale = 1.702 if logistic else 1.0
    slopes = scale * lam / np.sqrt(1.0 - np.sum(lam**2, axis=1, keepdims=True))
    theta = rng.multivariate_normal([0.0, 0.0], [[1.0, 0.3], [0.3, 1.0]], n_persons)
    eta = theta @ slopes.T + rng.normal(0.0, 0.5, len(lam))
    prob = expit(eta) if logistic else normal_cdf(eta)
    y = (rng.random(eta.shape) < prob).astype(float)
    return pd.DataFrame(y, columns=[f"i{j}" for j in range(len(lam))]), lam


def _congruence(estimate: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Tucker congruence per factor after an orthogonal Procrustes rotation onto the truth."""
    u, _, vt = np.linalg.svd(estimate.T @ truth)
    turned = estimate @ (u @ vt)
    out: np.ndarray = np.sum(turned * truth, axis=0) / np.sqrt(
        np.sum(turned**2, axis=0) * np.sum(truth**2, axis=0)
    )
    return out


@pytest.mark.slow
@pytest.mark.parametrize("item_step", ["collapsed", "augmented"])
def test_recovery_up_to_rotation(item_step: str) -> None:
    data, lam = _simulate(11, 1500, logistic=False)
    res = _quiet(
        gibbs_probit_2pl,
        data,
        key=jax.random.key(1),
        factors=2,
        n_chains=2,
        n_warmup=300,
        n_draws=300,
        item_step=item_step,
    )
    assert res.loadings is not None and res.communality is not None
    mean = res.loadings.mean(axis=(0, 1))
    assert np.all(_congruence(mean, lam) > 0.95), _congruence(mean, lam)
    np.testing.assert_allclose(res.communality.mean(axis=(0, 1)), np.sum(lam**2, axis=1), atol=0.12)
    assert res.factor_correlation is not None
    # The population value is the oblimin correlation of the true loadings in orthogonal form
    # (Lambda L with Phi = L L'), not the generating 0.3: the items have cross-loadings.
    orthogonal = lam @ np.linalg.cholesky(np.array([[1.0, 0.3], [0.3, 1.0]]))
    expected = abs(rotate(orthogonal, method="oblimin").phi.to_numpy()[0, 1])
    assert abs(abs(res.factor_correlation[:, :, 0, 1].mean()) - expected) < 0.08, expected
    summary = res.summary()
    assert summary.loc["F1"].shape[0] == len(lam) and "h2" in summary.index.get_level_values(0)
    if item_step == "collapsed":
        # The augmented step mixes slowly at this N (the augmentation coupling of §43.5; the
        # rotation-invariant communalities show the same R-hat), so only the default is checked.
        assert summary["rhat"].max() < 1.1


@pytest.mark.slow
def test_logistic_and_graded_recovery() -> None:
    data, lam = _simulate(12, 1500, logistic=True)
    res = _quiet(
        gibbs_logistic_2pl,
        data,
        key=jax.random.key(2),
        factors=2,
        n_chains=2,
        n_warmup=300,
        n_draws=300,
        rotation="geomin",
    )
    assert res.loadings is not None
    assert np.all(_congruence(res.loadings.mean(axis=(0, 1)), lam) > 0.95)
    # Graded: three categories from the probit latent response.
    rng = np.random.default_rng(13)
    slopes = lam / np.sqrt(1.0 - np.sum(lam**2, axis=1, keepdims=True))
    theta = rng.multivariate_normal([0.0, 0.0], [[1.0, 0.3], [0.3, 1.0]], 1500)
    latent = theta @ slopes.T + rng.normal(size=(1500, len(lam)))
    codes = np.digitize(latent, [-0.6, 0.7]).astype(float)
    graded = _quiet(
        gibbs_probit_graded,
        codes,
        key=jax.random.key(3),
        factors=2,
        n_chains=2,
        n_warmup=300,
        n_draws=300,
        rotation="varimax",
    )
    assert graded.loadings is not None and graded.factor_correlation is None
    assert np.all(_congruence(graded.loadings.mean(axis=(0, 1)), lam) > 0.95)


@pytest.mark.slow
def test_agrees_with_the_baem_exploratory_fit() -> None:
    data, _ = _simulate(14, 1000, logistic=True)
    items = list(data.columns)
    model = Model.uniform(TwoPL(), items=items).with_exploratory_factors(2)
    mml = fit(model, data, method=BAEM(tol=1e-7)).loadings(rotation="oblimin")
    res = _quiet(
        gibbs_logistic_2pl,
        data,
        key=jax.random.key(4),
        factors=2,
        n_chains=4,
        n_warmup=500,
        n_draws=500,
    )
    assert res.loadings is not None and res.factor_correlation is not None
    mean = res.loadings.mean(axis=(0, 1))
    pattern = mml.pattern.to_numpy()
    # Match BA-EM's columns to the Gibbs ones (order and sign are arbitrary in each).
    cross = pattern.T @ mean
    order = np.argmax(np.abs(cross), axis=0)
    sign = np.sign(cross[order, np.arange(2)])
    np.testing.assert_allclose(mean, pattern[:, order] * sign, atol=0.06)
    phi = res.factor_correlation[:, :, 0, 1].mean()
    assert abs(phi - sign[0] * sign[1] * mml.phi.to_numpy()[0, 1]) < 0.06


@pytest.mark.slow
def test_persons_names_missing_and_none_rotation() -> None:
    data, _ = _simulate(15, 300, logistic=False)
    data.iloc[::7, 2] = np.nan
    res = _quiet(
        gibbs_probit_2pl,
        data,
        key=jax.random.key(5),
        factors=2,
        n_chains=2,
        n_warmup=100,
        n_draws=100,
        store_theta=True,
        rotation="none",
    )
    assert res.factor_names == ("F1", "F2") and res.settings["rotation"] == "none"
    assert res.factor_correlation is None
    assert res.theta is not None and res.theta.shape == (2, 100, 300, 2)
    np.testing.assert_allclose(res.theta_mean, res.theta.mean(axis=(0, 1)))
    assert np.all(np.isfinite(res.theta_sd))
    unstored = _quiet(
        gibbs_probit_2pl,
        data,
        key=jax.random.key(5),
        factors=2,
        n_chains=2,
        n_warmup=100,
        n_draws=100,
        rotation="none",
    )
    assert np.all(np.isnan(unstored.theta_mean))
    assert unstored.loadings is not None and res.loadings is not None
    np.testing.assert_array_equal(unstored.loadings, res.loadings)


@pytest.mark.slow
def test_same_key_same_draws_and_warning() -> None:
    data, _ = _simulate(16, 200, logistic=False)
    kwargs: dict[str, Any] = dict(
        key=jax.random.key(6), factors=2, n_chains=2, n_warmup=50, n_draws=50
    )
    with pytest.warns(ExperimentalWarning):
        first = gibbs_probit_2pl(data, **kwargs)
    second = _quiet(gibbs_probit_2pl, data, **kwargs)
    assert first.loadings is not None and second.loadings is not None
    np.testing.assert_array_equal(first.loadings, second.loadings)
    np.testing.assert_array_equal(first.a, second.a)


def test_specification_errors() -> None:
    data, _ = _simulate(17, 60, logistic=False)
    base: dict[str, Any] = dict(key=jax.random.key(0), n_chains=1, n_warmup=1, n_draws=1)
    cases: list[tuple[Any, dict[str, Any], str]] = [
        (gibbs_probit_2pl, {"factors": 1}, "at least two factors"),
        (gibbs_probit_2pl, {"factors": 8}, "at least 9 items"),
        (gibbs_probit_2pl, {"factors": 2, "correlated": False}, "confirmatory pattern"),
        (gibbs_probit_2pl, {"factors": 2, "group": np.repeat([0, 1], 30)}, "several groups"),
        (gibbs_probit_2pl, {"factors": 2, "item_step": "asis"}, "asis"),
        (gibbs_probit_2pl, {"factors": 2, "rotation": "bogus"}, "rotation must be one of"),
        (gibbs_probit_2pl, {"factors": 2, "rotation_options": {"bogus": 1}}, "bogus"),
        (
            gibbs_probit_2pl,
            {"factors": 2, "rotation": "none", "rotation_options": {"gamma": 1}},
            "other than 'none'",
        ),
        (gibbs_probit_2pl, {"rotation": "varimax"}, "exploratory model"),
        (
            gibbs_probit_2pl,
            {"factors": {"F1": list(data.columns)}, "rotation_options": {}},
            "exploratory model",
        ),
    ]
    for function, extra, match in cases:
        with pytest.raises((SpecificationError, TypeError), match=match):
            _quiet(function, data, **base, **extra)
    with pytest.raises(TypeError):
        _quiet(gibbs_logistic_rasch, data, **base, factors=2)


# --- V95m: NUTS reference -----------------------------------------------------------------------

REFERENCE = Path(__file__).parent / "reference" / "gibbs" / "v95m_exploratory_numpyro.json"


@cache
def _reference_fit() -> tuple[dict[str, Any], GibbsResult]:
    ref = json.loads(REFERENCE.read_text())
    meta = ref["meta"]
    y = np.asarray(ref["responses"], dtype=float)
    res = _quiet(
        gibbs_logistic_2pl,
        y,
        key=jax.random.key(meta["gibbs_key"]),
        factors=meta["n_factors"],
        n_chains=4,
        n_warmup=1000,
        n_draws=meta["gibbs_draws"],
        store_theta=True,
        priors=None,
    )
    return ref, res


def _invariants(res: GibbsResult, person_step: int) -> dict[str, np.ndarray]:
    """Rotation-invariant draws, (chains, draws, columns): as the reference script computes them."""
    assert res.communality is not None and res.loadings is not None and res.theta is not None
    n_chains, n_draws, n_items, n_factors = res.loadings.shape
    # Lambda* Phi Lambda*' = Lambda Lambda' and theta*' Phi^-1 theta* = |theta|^2 (DESIGN §43.17).
    phi = (
        np.broadcast_to(np.eye(n_factors), (n_chains, n_draws, n_factors, n_factors))
        if res.factor_correlation is None
        else res.factor_correlation
    )
    cross = np.einsum("cdjk,cdkl,cdml->cdjm", res.loadings, phi, res.loadings)
    upper = np.triu_indices(n_items, k=1)
    theta = res.theta[:, :, ::person_step]
    theta_sq = np.einsum("cdnk,cdkl,cdnl->cdn", theta, np.linalg.inv(phi), theta)
    return {
        "h2": res.communality,
        "d": res.d,
        "cross": cross[:, :, upper[0], upper[1]],
        "theta_sq": theta_sq,
    }


def _reference_z(draws: np.ndarray, ref: dict[str, list[float]]) -> tuple[np.ndarray, np.ndarray]:
    mean = draws.mean(axis=(0, 1))
    sd = draws.std(axis=(0, 1), ddof=1)
    mcse = np.array([mcse_mean(draws[:, :, i]) for i in range(draws.shape[2])])
    # MCSE of the SD by the delta method on the second central moment.
    centered = (draws - mean) ** 2
    mcse_sd = np.array([mcse_mean(centered[:, :, i]) for i in range(draws.shape[2])]) / (2 * sd)
    z_mean = (mean - np.asarray(ref["mean"])) / np.sqrt(mcse**2 + np.asarray(ref["mcse_mean"]) ** 2)
    z_sd = (sd - np.asarray(ref["sd"])) / np.sqrt(mcse_sd**2 + np.asarray(ref["mcse_sd"]) ** 2)
    return z_mean, z_sd


@pytest.mark.slow
def test_reference_run_converged() -> None:
    ref, _ = _reference_fit()
    assert ref["meta"]["divergences"] == 0
    rhats = ref["h2"]["rhat"] + ref["d"]["rhat"] + ref["cross"]["rhat"]
    assert max(rhats) < 1.01


@pytest.mark.slow
def test_invariants_match_nuts() -> None:
    ref, res = _reference_fit()
    invariants = _invariants(res, ref["meta"]["person_step"])
    for name in ("h2", "d", "cross"):
        z_mean, z_sd = _reference_z(invariants[name], ref[name])
        assert np.max(np.abs(z_mean)) < 4.0, (name, z_mean)
        assert np.max(np.abs(z_sd)) < 4.0, (name, z_sd)
    z_mean, z_sd = _reference_z(invariants["theta_sq"], ref["theta_sq"])
    assert np.max(np.abs(z_mean)) < 4.5 and np.max(np.abs(z_sd)) < 4.5
    assert 0.6 < np.mean(z_mean**2) < 1.5 and 0.6 < np.mean(z_sd**2) < 1.5
