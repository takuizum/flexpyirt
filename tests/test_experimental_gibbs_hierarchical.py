"""2PL Gibbs samplers with a hierarchical item prior and item covariates (DESIGN.md §49; V100a–c).

The joint-distribution test (Geweke, 2004) alternates a draw of the responses given the parameters
with one sweep; the persons, items, coefficients and item covariance must then follow the prior.
Its reference moments come from forward draws of the prior with SciPy's inverse-Wishart sampler,
which shares no code with the sampler's Bartlett draw.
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
    GibbsPriors,
    _gibbs,
    gibbs_logistic_2pl,
    gibbs_probit_2pl,
    mcse_mean,
    mcse_sd,
)
from flexpyirt.experimental import _gibbs_hierarchical as hier

X_SMALL = np.array([[1.0, -1.0], [1.0, 0.2], [1.0, 0.8]])
DF, SCALE = 10.0, np.diag([0.25, 1.0]) * 7.0
PRIOR = hier.Prior(
    covariates=jnp.asarray(X_SMALL),
    coefficient_precision=jnp.asarray(1.0),
    covariance_df=jnp.asarray(DF),
    covariance_scale=jnp.asarray(SCALE),
)
NAMES = ("u1", "b1", "theta1", "B11", "B22", "S11", "S22", "S12")


@partial(jax.jit, static_argnames=("moves", "n_iter", "n_persons"))
def _successive_conditional(
    key: jax.Array, *, moves: hier.Moves, n_iter: int, n_persons: int
) -> jax.Array:
    key_init, key_run = jax.random.split(key)
    k1, k2, k3, k4 = jax.random.split(key_init, 4)
    coef = jax.random.normal(k1, (2, 2))
    cov = hier.draw_inverse_wishart(k2, PRIOR.covariance_df, PRIOR.covariance_scale)
    xi = PRIOR.covariates @ coef + jax.random.normal(k3, (3, 2)) @ jnp.linalg.cholesky(cov).T
    init = hier.State(
        theta=jax.random.normal(k4, (n_persons,)),
        u=xi[:, 0],
        b=xi[:, 1],
        coefficients=coef,
        covariance=cov,
    )
    mask = jnp.ones((n_persons, 3))

    def step(state: hier.State, k: jax.Array) -> tuple[hier.State, jax.Array]:
        k_y, k_s = jax.random.split(k)
        eta = jnp.exp(state.u)[None, :] * (state.theta[:, None] - state.b[None, :])
        prob = jax.nn.sigmoid(eta) if moves.logistic else ndtr(eta)
        y = (jax.random.uniform(k_y, eta.shape) < prob).astype(eta.dtype)
        new, _ = hier.sweep(k_s, state, _gibbs.Data(y=y, mask=mask), PRIOR, moves)
        out = jnp.stack(
            [
                new.u[0],
                new.b[0],
                new.theta[0],
                new.coefficients[0, 0],
                new.coefficients[1, 1],
                new.covariance[0, 0],
                new.covariance[1, 1],
                new.covariance[0, 1],
            ]
        )
        return new, out

    _, out = jax.lax.scan(step, init, jax.random.split(key_run, n_iter))
    return out


@cache
def _prior_reference(n: int = 2_000_000, seed: int = 0) -> np.ndarray:
    """Forward draws of the prior of the same quantities."""
    rng = np.random.default_rng(seed)
    coef = rng.normal(size=(n, 2, 2))
    cov = stats.invwishart(df=DF, scale=SCALE).rvs(size=n, random_state=rng)
    mean = np.einsum("k,nkc->nc", X_SMALL[0], coef)
    xi = mean + np.einsum("nij,nj->ni", np.linalg.cholesky(cov), rng.normal(size=(n, 2)))
    theta = rng.normal(size=n)
    return np.stack(
        [
            xi[:, 0],
            xi[:, 1],
            theta,
            coef[:, 0, 0],
            coef[:, 1, 1],
            cov[:, 0, 0],
            cov[:, 1, 1],
            cov[:, 0, 1],
        ],
        axis=1,
    )


def _prior_z_scores(moves: hier.Moves, seed: int, n_iter: int = 100_000) -> dict[str, float]:
    out = np.asarray(
        _successive_conditional(jax.random.key(seed), moves=moves, n_iter=n_iter, n_persons=12)
    )
    ref = _prior_reference()
    z: dict[str, float] = {}
    for k, name in enumerate(NAMES):
        x, r = out[:, k], ref[:, k]
        mean, var = r.mean(), r.var()
        se_ref = r.std() / np.sqrt(len(r))
        z[f"{name}_mean"] = float((x.mean() - mean) / np.hypot(mcse_mean(x[None]), se_ref))
        sq, sq_ref = (x - mean) ** 2, (r - mean) ** 2
        se_sq = sq_ref.std() / np.sqrt(len(r))
        z[f"{name}_var"] = float((sq.mean() - var) / np.hypot(mcse_mean(sq[None]), se_sq))
    return z


@pytest.mark.parametrize(
    "moves",
    [
        pytest.param(hier.Moves(location=False, scale=False), marks=pytest.mark.slow),
        pytest.param(hier.Moves(), marks=pytest.mark.slow),
        pytest.param(hier.Moves(logistic=True), marks=pytest.mark.slow),
        pytest.param(hier.Moves(location=True, scale=False), marks=pytest.mark.slow),
    ],
    ids=["plain", "moves", "logistic_moves", "location"],
)
def test_joint_distribution(moves: hier.Moves) -> None:
    z = _prior_z_scores(moves, seed=7)
    assert max(abs(v) for v in z.values()) < 4.0, z


@pytest.mark.slow
def test_joint_distribution_detects_a_wrong_jacobian() -> None:
    broken = hier.Moves(location=False, scale=True, scale_shape_offset=2.0)
    z = _prior_z_scores(broken, seed=7)
    assert max(abs(v) for v in z.values()) > 5.0, z


def test_inverse_wishart_draw_moments() -> None:
    keys = jax.random.split(jax.random.key(0), 200_000)
    draws = np.asarray(
        jax.vmap(lambda k: hier.draw_inverse_wishart(k, jnp.asarray(DF), jnp.asarray(SCALE)))(keys)
    )
    expected = SCALE / (DF - 3.0)
    se = draws.std(axis=0) / np.sqrt(len(draws))
    assert np.all(np.abs(draws.mean(axis=0) - expected) < 4.5 * se)


def test_coefficient_draw_matches_the_normal_conditional() -> None:
    rng = np.random.default_rng(1)
    x = np.column_stack([np.ones(15), rng.normal(size=15)])
    xi = rng.normal(size=(15, 2))
    precision = np.array([[4.0, 1.0], [1.0, 2.0]])
    tau = 0.5
    keys = jax.random.split(jax.random.key(1), 100_000)
    draws = np.asarray(
        jax.vmap(
            lambda k: hier.draw_coefficients(
                k, jnp.asarray(xi), jnp.asarray(x), jnp.asarray(precision), jnp.asarray(tau)
            )
        )(keys)
    )
    vec = np.concatenate([draws[..., 0], draws[..., 1]], axis=-1)
    # Direct form: sum over items of (I2 kron x_j) Omega (I2 kron x_j^T), prior tau I.
    full = tau * np.eye(4)
    rhs = np.zeros(4)
    for j in range(15):
        design = np.kron(np.eye(2), x[j][None, :])
        full += design.T @ precision @ design
        rhs += design.T @ precision @ xi[j]
    cov = np.linalg.inv(full)
    se = np.sqrt(np.diag(cov) / len(vec))
    np.testing.assert_array_less(np.abs(vec.mean(axis=0) - cov @ rhs), 4.5 * se)
    np.testing.assert_allclose(np.cov(vec.T), cov, rtol=0.03, atol=1e-3)


# --- public function ---------------------------------------------------------------------------


def _simulate(
    seed: int, n_persons: int, n_items: int, *, logistic: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n_items, 2))
    coef = np.array([[0.1, -0.2], [0.25, 0.6], [-0.15, -0.4]])
    cov = np.array([[0.09, 0.03], [0.03, 0.36]])
    xi = np.column_stack([np.ones(n_items), x]) @ coef + rng.multivariate_normal(
        [0.0, 0.0], cov, n_items
    )
    theta = rng.normal(size=n_persons)
    eta = np.exp(xi[:, 0]) * (theta[:, None] - xi[:, 1])
    prob = stats.logistic.cdf(eta) if logistic else stats.norm.cdf(eta)
    y = (rng.uniform(size=eta.shape) < prob).astype(float)
    return y, x, coef, cov


def _run(y: Any, *, logistic: bool = True, **kwargs: Any) -> Any:
    sampler = gibbs_logistic_2pl if logistic else gibbs_probit_2pl
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        return sampler(y, **kwargs)


def test_result_fields_summary_and_names() -> None:
    y, x, _, _ = _simulate(0, 120, 8)
    names = [f"q{j}" for j in range(8)]
    frame = pd.DataFrame(y, columns=names)
    cov_frame = pd.DataFrame(x[::-1], index=names[::-1], columns=["length", "words"])
    result = _run(
        frame,
        key=jax.random.key(0),
        item_covariates=cov_frame,
        n_chains=2,
        n_warmup=20,
        n_draws=30,
    )
    assert result.covariate_names == ("(intercept)", "length", "words")
    np.testing.assert_allclose(result.covariates[:, 1:], x)
    assert result.coefficients.shape == (2, 30, 3, 2)
    assert result.item_covariance.shape == (2, 30, 2, 2)
    assert result.a.shape == (2, 30, 8) and np.all(result.a > 0)
    assert result.settings["item_covariates"] is True
    summary = result.summary()
    assert ("coef_b", "words") in summary.index
    assert ("item_cor", "log_a~b") in summary.index
    assert ("a", "q3") in summary.index
    again = _run(
        frame,
        key=jax.random.key(0),
        item_covariates=cov_frame,
        n_chains=2,
        n_warmup=20,
        n_draws=30,
    )
    np.testing.assert_array_equal(again.coefficients, result.coefficients)
    pytest.importorskip("arviz")
    data = result.to_inference_data()
    posterior = data["posterior"]
    assert posterior["coefficients"].dims == ("chain", "draw", "covariate", "item_parameter")
    assert list(posterior["coefficients"].coords["covariate"].values) == list(
        result.covariate_names
    )
    assert posterior["item_covariance"].shape == (2, 30, 2, 2)
    assert data["constant_data"]["covariates"].shape == (8, 3)


def test_specification_errors() -> None:
    y, x, _, _ = _simulate(0, 60, 6)
    key = jax.random.key(0)
    with pytest.raises(SpecificationError, match="item_step"):
        _run(y, key=key, item_covariates=x, item_step="augmented")
    with pytest.raises(SpecificationError, match="one group"):
        _run(y, key=key, item_covariates=x, group=np.repeat([0, 1], 30))
    with pytest.raises(SpecificationError, match="one row per item"):
        _run(y, key=key, item_covariates=x[:5])
    with pytest.raises(SpecificationError, match="intercept=False"):
        _run(y, key=key, intercept=False)
    with pytest.raises(IdentificationError, match="full column rank"):
        _run(y, key=key, item_covariates=np.column_stack([x, x[:, 0]]))
    with pytest.raises(IdentificationError, match="more items"):
        _run(y[:, :3], key=key, item_covariates=x[:3])
    with pytest.raises(SpecificationError, match="covariance_df"):
        GibbsPriors(covariance_df=1.0)


@pytest.mark.slow
@pytest.mark.parametrize("logistic", [True, False], ids=["logit", "probit"])
def test_recovery_of_coefficients_and_covariance(logistic: bool) -> None:
    y, x, coef, cov = _simulate(5, 2000, 40, logistic=logistic)
    result = _run(
        y,
        logistic=logistic,
        key=jax.random.key(1),
        item_covariates=x,
        n_warmup=500,
        n_draws=1000,
    )
    draws = result.coefficients.reshape(-1, 3, 2)
    z = (draws.mean(axis=0) - coef) / draws.std(axis=0)
    assert np.all(np.abs(z) < 3.0), z
    sd = np.sqrt(np.diagonal(result.item_covariance, axis1=-2, axis2=-1)).reshape(-1, 2)
    np.testing.assert_allclose(sd.mean(axis=0), np.sqrt(np.diag(cov)), rtol=0.3)
    summary = result.summary()
    assert summary["rhat"].max() < 1.02
    assert result.item_acceptance.min() > 0.8


# --- V100b: posterior against NUTS (NumPyro) ---------------------------------------------------

REFERENCE = Path(__file__).parent / "reference" / "gibbs" / "v101_hierarchical_numpyro.json"


@cache
def _nuts_comparison() -> tuple[dict[str, Any], Any]:
    ref: dict[str, Any] = json.loads(REFERENCE.read_text())
    y = np.array(
        [[np.nan if v is None else v for v in row] for row in ref["responses"]], dtype=np.float64
    )
    result = _run(
        y,
        key=jax.random.key(100),
        item_covariates=np.asarray(ref["covariates"]),
        n_warmup=1000,
        n_draws=5000,
        store_theta=True,
    )
    return ref, result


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
def test_nuts_reference_run_converged() -> None:
    ref, _ = _nuts_comparison()
    blocks = ("a", "d", "coefficients", "item_covariance", "theta")
    assert max(max(ref[b]["rhat"]) for b in blocks) < 1.01
    assert ref["meta"]["divergences"] <= 5


@pytest.mark.slow
@pytest.mark.parametrize("parameter", ["a", "d", "coefficients", "item_covariance"])
def test_posterior_matches_nuts(parameter: str) -> None:
    ref, result = _nuts_comparison()
    if parameter == "coefficients":
        draws = result.coefficients.reshape(*result.coefficients.shape[:2], -1)
    elif parameter == "item_covariance":
        cov = result.item_covariance
        draws = np.stack([cov[..., 0, 0], cov[..., 1, 1], cov[..., 0, 1]], axis=-1)
    else:
        draws = getattr(result, parameter)
    z_mean, z_sd = _z_scores(draws, ref[parameter])
    print(parameter, np.abs(z_mean).max().round(2), np.abs(z_sd).max().round(2))
    assert np.max(np.abs(z_mean)) < 4.0, z_mean
    assert np.max(np.abs(z_sd)) < 4.0, z_sd


@pytest.mark.slow
def test_person_posterior_matches_nuts() -> None:
    ref, result = _nuts_comparison()
    z_mean, z_sd = _z_scores(result.theta, ref["theta"])
    print(
        "theta",
        np.abs(z_mean).max().round(2),
        np.abs(z_sd).max().round(2),
        np.mean(z_mean**2).round(2),
        np.mean(z_sd**2).round(2),
    )
    assert np.max(np.abs(z_mean)) < 4.5
    assert np.max(np.abs(z_sd)) < 4.5
    assert 0.75 < np.mean(z_mean**2) < 1.3
    assert 0.75 < np.mean(z_sd**2) < 1.3
