"""Testlet copulas in bifactor models (DESIGN.md §40.4).

``Model.with_bifactor().with_copula()``: the dimension-reduced likelihood against the row-by-row
likelihood of ``tests/_copula_direct.py`` on the full three-dimensional grid, Fisher's identity,
the testlets a bifactor model accepts, and a parameter-recovery fit with its standard errors and
information.
"""

from __future__ import annotations

from functools import cache

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from flexpyirt import (
    BAEM,
    FitResult,
    Model,
    Quadrature,
    TwoPL,
    _core,
    fit,
    simulate_responses,
)
from flexpyirt.errors import SpecificationError
from tests._copula_combinations import (
    _central_difference_se,
    _check_information_matrix,
    _compile,
    _em_is_monotone,
    _fisher_identity,
    _multidimensional_direct,
    _values,
)
from tests._copula_direct import (
    simulate_frank,
)

# ---------------------------------------------------------------------------------------------
# Bifactor models (DESIGN.md §40.4)
# ---------------------------------------------------------------------------------------------

BIFACTOR_ITEMS = [f"i{j}" for j in range(10)]
BIFACTOR_SPECIFIC = {"s1": BIFACTOR_ITEMS[:4], "s2": BIFACTOR_ITEMS[4:8]}
# Inside a specific factor; a specific-factor item with an item without one; no specific factor.
BIFACTOR_TESTLETS = {"inside": ["i0", "i1"], "mixed": ["i7", "i8"]}
BIFACTOR_COLUMNS = [[0, 1], [7, 8]]
BIFACTOR_DELTAS = (3.0, 2.5)


@cache
def _bifactor_data() -> pd.DataFrame:
    rng = np.random.default_rng(17)
    n = 2500
    slopes = np.zeros((10, 3))
    slopes[:, 0] = rng.uniform(1.0, 1.6, 10)
    slopes[:4, 1] = rng.uniform(0.8, 1.3, 4)
    slopes[4:8, 2] = rng.uniform(0.8, 1.3, 4)
    d = rng.normal(0.0, 0.7, 10)
    theta = rng.normal(size=(n, 3))
    p1 = 1 / (1 + np.exp(-(theta @ slopes.T + d)))
    y = simulate_frank(rng, p1, list(zip(BIFACTOR_COLUMNS, BIFACTOR_DELTAS, strict=True)))
    y[rng.random(y.shape) < 0.05] = np.nan
    return pd.DataFrame(y, columns=BIFACTOR_ITEMS)


def _bifactor_spec(testlets: dict[str, list[str]] | None = None) -> Model:
    return (
        Model.uniform(TwoPL(), items=BIFACTOR_ITEMS)
        .with_bifactor(specific=BIFACTOR_SPECIFIC)
        .with_copula(testlets=BIFACTOR_TESTLETS if testlets is None else testlets)
    )


def test_bifactor_loglik_and_fisher_identity() -> None:
    """The reduced likelihood equals the sum over the full three-dimensional grid."""
    data = _bifactor_data().iloc[:400]
    quad = Quadrature.equispaced(11)
    testlets = {"inside": ["i0", "i1"], "mixed": ["i7", "i8"], "s2": ["i4", "i5", "i6"]}
    prob, eta, table = _compile(_bifactor_spec(testlets), data, quad)
    assert prob.reduction is not None
    assert [block.grid_block for block in prob.copulas] == [0, 1, 1]
    want = _multidimensional_direct(
        _values(table, eta), data, np.asarray(quad.grid(3)), np.eye(3), testlets
    )
    np.testing.assert_allclose(_core.marginal_loglik(prob, eta), want, rtol=1e-11)
    _fisher_identity(prob, eta)
    _em_is_monotone(prob, eta)


@pytest.mark.slow
def test_bifactor_testlet_without_a_specific_factor() -> None:
    data = _bifactor_data().iloc[:300]
    quad = Quadrature.equispaced(11)
    testlets = {"general": ["i8", "i9"]}
    prob, eta, table = _compile(_bifactor_spec(testlets), data, quad)
    assert prob.copulas[0].grid_block == 2  # the block of items without a specific factor
    want = _multidimensional_direct(
        _values(table, eta), data, np.asarray(quad.grid(3)), np.eye(3), testlets
    )
    np.testing.assert_allclose(_core.marginal_loglik(prob, eta), want, rtol=1e-11)
    _fisher_identity(prob, eta)


def test_a_testlet_across_specific_factors_is_rejected() -> None:
    with pytest.raises(SpecificationError, match="within one specific factor"):
        _bifactor_spec({"bad": ["i3", "i4"]})
    with pytest.raises(SpecificationError, match="within one specific factor"):
        Model.uniform(TwoPL(), items=BIFACTOR_ITEMS).with_copula(
            testlets={"bad": ["i0", "i5", "i9"]}
        ).with_bifactor(specific=BIFACTOR_SPECIFIC)
    with pytest.raises(SpecificationError, match="within one specific factor"):
        Model.uniform(TwoPL(), items=BIFACTOR_ITEMS).with_two_tier(
            primary={"p1": BIFACTOR_ITEMS[:5], "p2": BIFACTOR_ITEMS[5:]},
            specific={"s1": ["i0", "i5"], "s2": ["i1", "i6"]},
        ).with_copula(testlets={"bad": ["i0", "i1"]})


@cache
def _bifactor_fit() -> FitResult:
    return fit(
        _bifactor_spec(),
        _bifactor_data(),
        quadrature=Quadrature.equispaced(11),
        method=BAEM(tol=1e-7, max_iter=3000),
    )


@pytest.mark.slow
def test_bifactor_fit() -> None:
    res, data = _bifactor_fit(), _bifactor_data()
    quad = Quadrature.equispaced(11)
    assert res.converged
    prob, _, table = _compile(_bifactor_spec(), data, quad)
    eta = jnp.asarray(res._eta)
    want = _multidimensional_direct(
        _values(table, eta), data, np.asarray(quad.grid(3)), np.eye(3), BIFACTOR_TESTLETS
    )
    np.testing.assert_allclose(res.loglik, want, rtol=1e-11)
    grad = jax.grad(lambda e: _core.marginal_loglik(prob, e))(eta)
    assert float(jnp.max(jnp.abs(grad))) < 1e-2
    assert res.vcov is not None
    se = np.sqrt(np.diag(res.vcov))
    np.testing.assert_allclose(se, _central_difference_se(prob, eta), rtol=1e-4)
    hessian = np.asarray(_core.information_hessian(prob, eta))
    np.testing.assert_allclose(se, np.sqrt(np.diag(np.linalg.inv(hessian))), rtol=1e-6)
    copulas = res.copulas
    assert copulas is not None
    z = (copulas["delta"].to_numpy() - np.array(BIFACTOR_DELTAS)) / copulas["delta_se"].to_numpy()
    assert np.all(np.abs(z) < 3.5)
    independent = fit(
        Model.uniform(TwoPL(), items=BIFACTOR_ITEMS).with_bifactor(specific=BIFACTOR_SPECIFIC),
        data,
        quadrature=quad,
    )
    assert res.loglik > independent.loglik + 10
    scores = res.score(data.iloc[:50], method="EAP")
    assert np.all(np.isfinite(scores.to_numpy(dtype=float)))
    loaded = FitResult.from_json(res.to_json())
    pd.testing.assert_frame_equal(loaded.parameters, res.parameters)
    simulated = simulate_responses(res, n_obs=4000, key=jax.random.PRNGKey(5)).responses
    np.testing.assert_allclose(simulated.mean().to_numpy(), data.mean().to_numpy(), atol=0.04)


@pytest.mark.slow
def test_information_matrix_of_the_bifactor_fit() -> None:
    _check_information_matrix(_bifactor_fit(), 3)
