"""Helpers shared by ``tests/test_copula_combinations*.py`` (DESIGN.md §40.3–40.5, V83).

The tests are split into three modules so that each runs on its own pytest-xdist worker and in
its own CI shard: together they took hours on one worker.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from flexpyirt import (
    FitResult,
    Model,
    Quadrature,
    _core,
)
from flexpyirt._compile import LATENT_ITEM, compile_problem, prepare
from flexpyirt.information import information_matrix, test_information
from tests._copula_direct import (
    direct_loglik,
    logistic_probs,
)

Problem = tuple[_core.CompiledProblem, jax.Array, pd.DataFrame]


def _compile(
    spec: Model, data: pd.DataFrame, quad: Quadrature, table: pd.DataFrame | None = None
) -> Problem:
    """The compiled problem, its starting ``eta`` and the validated parameter table."""
    prep = prepare(spec, data, group=None, item_names=None, table=table)
    comp = compile_problem(spec, prep.y, prep.group, prep.table, quad)
    return comp.problem, jnp.asarray(comp.eta0), prep.table


def _values(table: pd.DataFrame, eta: np.ndarray | jax.Array) -> pd.Series:
    """Parameter values by ``(item, param)`` with the free ones taken from ``eta``."""
    out = table.copy()
    free = out["free"].to_numpy(dtype=bool)
    out.loc[free, "value"] = np.asarray(eta)[out.loc[free, "free_id"].to_numpy(dtype=int)]
    series: pd.Series = out.set_index(["item", "param"])["value"]
    return series


def _fisher_identity(prob: _core.CompiledProblem, eta: jax.Array) -> None:
    """The gradient of Q at its own E-step point is the gradient of the log-likelihood."""
    counts, loglik = _core.e_step(prob, eta)
    np.testing.assert_allclose(loglik, _core.marginal_loglik(prob, eta), rtol=1e-13)
    grad_q = jax.grad(lambda e: _core.expected_complete_loglik(prob, e, counts))(eta)
    grad_l = jax.grad(lambda e: _core.marginal_loglik(prob, e))(eta)
    assert float(jnp.max(jnp.abs(grad_l))) > 1.0  # not a stationary point: the check has teeth
    np.testing.assert_allclose(grad_q, grad_l, rtol=1e-8, atol=1e-8)
    n_obs = float(jnp.sum(prob.counts))
    for c in counts.c:
        np.testing.assert_allclose(jnp.sum(c), n_obs, rtol=1e-12)


def _em_is_monotone(prob: _core.CompiledProblem, eta: jax.Array, n_iter: int = 3) -> jax.Array:
    @jax.jit
    def step(e: jax.Array) -> tuple[jax.Array, jax.Array]:
        counts, loglik = _core.e_step(prob, e)
        return _core.m_step(prob, e, counts, 3), loglik

    values = []
    for _ in range(n_iter):
        eta, loglik = step(eta)
        values.append(float(loglik))
    assert np.all(np.diff(values) > 0)
    return eta


def _central_difference_se(prob: _core.CompiledProblem, eta: jax.Array) -> np.ndarray:
    """SEs from the inverse of a central-difference Hessian of the log-likelihood."""
    grad = jax.jit(jax.grad(lambda e: _core.marginal_loglik(prob, e)))
    step = 1e-5
    numeric = np.stack(
        [
            np.asarray(grad(eta.at[i].add(step)) - grad(eta.at[i].add(-step))) / (2 * step)
            for i in range(eta.shape[0])
        ]
    )
    out: np.ndarray = np.sqrt(np.diag(np.linalg.inv(-0.5 * (numeric + numeric.T))))
    return out


def _mvn_weights(grid: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    weights = np.exp(-0.5 * np.einsum("qi,ij,qj->q", grid, np.linalg.inv(covariance), grid))
    out: np.ndarray = weights / weights.sum()
    return out


ITEMS = [f"q{j}" for j in range(8)]


def _multidimensional_direct(
    values: pd.Series,
    data: pd.DataFrame,
    grid: np.ndarray,
    covariance: np.ndarray,
    testlets: dict[str, list[str]],
) -> float:
    """Direct log-likelihood on the full product grid ``grid`` (no dimension reduction)."""
    names = list(data.columns)
    n_factors = grid.shape[1]
    slopes = np.array([[values[(i, f"a{m + 1}")] for m in range(n_factors)] for i in names])
    intercepts = np.array([values[(i, "d")] for i in names])
    located = [
        ([names.index(i) for i in members], float(values[(LATENT_ITEM, f"delta_{name}")]))
        for name, members in testlets.items()
    ]
    return direct_loglik(
        data.to_numpy(),
        logistic_probs(grid, slopes, intercepts),
        _mvn_weights(grid, covariance),
        located,
    )


def _check_information_matrix(res: FitResult, n_factors: int) -> None:
    """The test matrix carries the testlets' joint information on every axis (#237)."""
    rng = np.random.default_rng(4)
    theta = rng.normal(size=(5, n_factors))
    matrices = information_matrix(res, theta)
    assert matrices.shape == (5, n_factors, n_factors)
    np.testing.assert_allclose(matrices, np.swapaxes(matrices, 1, 2), atol=1e-12)
    for _ in range(3):
        direction = rng.normal(size=n_factors)
        unit = direction / np.linalg.norm(direction)
        got = test_information(res, theta, direction=direction)["information"].to_numpy()
        np.testing.assert_allclose(np.einsum("m,tmn,n->t", unit, matrices, unit), got, rtol=1e-12)
    # The copula adds information beyond the items' margins taken as independent.
    items = sum(information_matrix(res, theta, item=i) for i in res._model.item_names)
    assert not np.allclose(matrices, items)
