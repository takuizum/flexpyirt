"""Testlet copulas combined with other model structures (DESIGN.md §40.3–40.5, V83).

``Model.with_copula()`` with latent distributions other than ``Normal``, with parameters shared
across items and testlets, and with multidimensional models (``with_factors``,
``with_bifactor``, ``with_two_tier``). Each combination is checked against the row-by-row
likelihood of ``tests/_copula_direct.py`` (an implementation of the definition that does not
use ``flexpyirt._copula`` or any dimension reduction), Fisher's identity, central differences
of the gradient and a parameter-recovery fit; the multidimensional likelihoods are also checked
against an R implementation (V83).
"""

from __future__ import annotations

import json
from functools import cache
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
import scipy.optimize

from flexpyirt import (
    BAEM,
    GRM,
    DavidianCurve,
    EmpiricalHistogram,
    FitResult,
    Model,
    Normal,
    NormalMixture,
    Quadrature,
    TwoPL,
    _core,
    fit,
    simulate_responses,
)
from flexpyirt._compile import LATENT_ITEM, compile_problem, prepare
from flexpyirt.errors import SpecificationError
from flexpyirt.information import information_matrix, test_information
from flexpyirt.items import ItemModel
from flexpyirt.latent import LatentSpec
from tests._copula_direct import (
    direct_loglik,
    logistic_probs,
    simulate_frank,
    sub_pattern_probability,
)
from tests._reference import REFERENCE_DIR, check_reference_meta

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


# ---------------------------------------------------------------------------------------------
# 1. Latent distributions other than Normal (DESIGN.md §40.3)
# ---------------------------------------------------------------------------------------------

ITEMS = [f"q{j}" for j in range(8)]
TESTLETS = {"t1": ["q0", "q1", "q2"], "t2": ["q4", "q5"]}
TESTLET_COLUMNS = [[0, 1, 2], [4, 5]]
DELTAS = (3.0, 1.5)
LATENTS: dict[str, LatentSpec] = {
    "empirical_histogram": EmpiricalHistogram(),
    "davidian": DavidianCurve(degree=2),
    "mixture": NormalMixture(n_components=2),
}


@cache
def _skewed_data() -> pd.DataFrame:
    """Binary responses, two Frank testlets, a bimodal latent trait, 6% missing."""
    rng = np.random.default_rng(83)
    n = 1500
    a = rng.uniform(0.9, 1.6, len(ITEMS))
    d = rng.normal(0.0, 0.7, len(ITEMS))
    theta = np.where(rng.random(n) < 0.7, rng.normal(-0.45, 0.6, n), rng.normal(1.05, 0.5, n))
    p1 = 1 / (1 + np.exp(-(a * theta[:, None] + d)))
    y = simulate_frank(rng, p1, list(zip(TESTLET_COLUMNS, DELTAS, strict=True)))
    y[rng.random(y.shape) < 0.06] = np.nan
    return pd.DataFrame(y, columns=ITEMS)


def _latent_spec(name: str) -> Model:
    return (
        Model.uniform(TwoPL(), items=ITEMS)
        .with_latent(LATENTS[name])
        .with_copula(testlets=TESTLETS)
    )


def _unidimensional_direct(
    prob: _core.CompiledProblem, eta: jax.Array, table: pd.DataFrame, data: pd.DataFrame
) -> float:
    """Direct log-likelihood with the latent weights of the problem (the copula is under test)."""
    values = _values(table, eta)
    nodes = np.asarray(prob.nodes)
    slopes = np.array([[values[(i, "a")]] for i in ITEMS])
    intercepts = np.array([values[(i, "d")] for i in ITEMS])
    weights = np.exp(np.asarray(_core._latent_log_weights(prob, eta)))[0]
    testlets = [
        (cols, float(values[(LATENT_ITEM, f"delta_{name}")]))
        for cols, name in zip(TESTLET_COLUMNS, TESTLETS, strict=True)
    ]
    return direct_loglik(
        data.to_numpy(), logistic_probs(nodes, slopes, intercepts), weights, testlets
    )


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(LATENTS))
def test_latent_distributions_loglik_and_fisher_identity(name: str) -> None:
    data = _skewed_data().iloc[:400]
    prob, eta, table = _compile(_latent_spec(name), data, Quadrature.equispaced(31))
    deltas = table[table["param"].str.startswith("delta_")]
    assert list(deltas["item"]) == [LATENT_ITEM, LATENT_ITEM]
    want = _unidimensional_direct(prob, eta, table, data)
    np.testing.assert_allclose(_core.marginal_loglik(prob, eta), want, rtol=1e-11)
    _fisher_identity(prob, eta)


@cache
def _latent_fit(name: str) -> FitResult:
    if name == "empirical_histogram":
        # The histogram weights converge slowly under plain EM (as without testlets).
        method = BAEM(tol=1e-6, max_iter=20000, squarem=True)
    else:
        method = BAEM(tol=1e-7, max_iter=3000)
    return fit(_latent_spec(name), _skewed_data(), method=method)


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(LATENTS))
def test_latent_distributions_fit(name: str) -> None:
    """Converged fit: direct log-likelihood, SEs, recovery, scores, simulation, JSON."""
    res, data = _latent_fit(name), _skewed_data()
    assert res.converged
    prob, _, table = _compile(_latent_spec(name), data, Quadrature())
    if name == "empirical_histogram":
        assert res._eh_weights is not None
        prob = _core._with_eh_weights(prob, jnp.asarray(res._eh_weights))
    eta = jnp.asarray(res._eta)
    want = _unidimensional_direct(prob, eta, table, data)
    np.testing.assert_allclose(res.loglik, want, rtol=1e-10)
    copulas = res.copulas
    assert copulas is not None
    z = (copulas["delta"].to_numpy() - np.array(DELTAS)) / copulas["delta_se"].to_numpy()
    assert np.all(np.abs(z) < 3.5)
    # The normal model is nested in each of these latent distributions.
    normal = fit(Model.uniform(TwoPL(), items=ITEMS).with_copula(testlets=TESTLETS), data)
    assert res.loglik > normal.loglik + 1.0
    assert res.vcov is not None
    se = np.sqrt(np.diag(res.vcov))
    # (EH: the SEs are conditional on the histogram weights, as without testlets.)
    np.testing.assert_allclose(se, _central_difference_se(prob, eta), rtol=2e-3)
    scores = res.score(data, method="EAP")
    assert np.all(np.isfinite(scores[["theta", "se"]].to_numpy()))
    simulated = simulate_responses(res, n_obs=4000, key=jax.random.PRNGKey(1)).responses
    np.testing.assert_allclose(simulated.mean().to_numpy(), data.mean().to_numpy(), atol=0.04)
    loaded = FitResult.from_json(res.to_json())
    pd.testing.assert_frame_equal(loaded.parameters, res.parameters)
    pd.testing.assert_frame_equal(loaded.score(data), scores)


# ---------------------------------------------------------------------------------------------
# 2. Parameters shared across items and testlets (DESIGN.md §40.5)
# ---------------------------------------------------------------------------------------------

COMMON_SLOPE = 1.2
COMMON_DELTA = 2.5


@cache
def _common_data() -> pd.DataFrame:
    """One slope for every item and one dependence parameter for both testlets."""
    rng = np.random.default_rng(216)
    n = 2000
    d = rng.normal(0.0, 0.8, len(ITEMS))
    theta = rng.normal(size=n)
    p1 = 1 / (1 + np.exp(-(COMMON_SLOPE * theta[:, None] + d)))
    y = simulate_frank(rng, p1, [(cols, COMMON_DELTA) for cols in TESTLET_COLUMNS])
    y[rng.random(y.shape) < 0.05] = np.nan
    return pd.DataFrame(y, columns=ITEMS)


def _common_spec() -> Model:
    return (
        Model.uniform(TwoPL(), items=ITEMS)
        .with_copula(testlets=TESTLETS)
        .equal_across_items(items=None, params=["a"])
    )


def _common_table(data: pd.DataFrame) -> pd.DataFrame:
    """The default table with the two ``delta`` rows sharing one ``free_id``."""
    table = _common_spec().parameter_table(data)
    deltas = table.index[table["param"].str.startswith("delta_")]
    table.loc[deltas, "free_id"] = table.loc[deltas[0], "free_id"]
    free = table["free"].to_numpy(dtype=bool)
    table.loc[free, "free_id"] = pd.factorize(table.loc[free, "free_id"])[0]
    return table


def test_shared_parameters_form_one_component() -> None:
    data = _common_data().iloc[:400]
    prob, eta, table = _compile(
        _common_spec(), data, Quadrature.equispaced(31), _common_table(data)
    )
    # One slope, eight intercepts, one dependence parameter.
    assert eta.shape[0] == 10
    assert len(prob.coupled) == 1
    block = prob.coupled[0]
    assert block.testlets == (0, 1)
    assert block.slot_free_index.shape[0] == 10
    # The component's members are the three items outside the testlets.
    assert sum(int(mem.positions.shape[0]) for mem in block.members) == 3
    want = _unidimensional_direct(prob, eta, table, data)
    np.testing.assert_allclose(_core.marginal_loglik(prob, eta), want, rtol=1e-11)
    _fisher_identity(prob, eta)
    _em_is_monotone(prob, eta)


@pytest.mark.slow
def test_a_testlet_sharing_with_an_outside_item() -> None:
    """q0 (testlet t1) and q3 (no testlet) share a slope: one component; t2 stays on its own."""
    data = _common_data().iloc[:400]
    spec = (
        Model.uniform(TwoPL(), items=ITEMS)
        .with_copula(testlets=TESTLETS)
        .equal_across_items(items=["q0", "q3"], params=["a"])
    )
    prob, eta, table = _compile(spec, data, Quadrature.equispaced(31))
    assert eta.shape[0] == 17
    assert len(prob.coupled) == 1
    assert prob.coupled[0].testlets == (0,)
    # t1's three items (six distinct parameters), its delta, and q3's intercept.
    assert prob.coupled[0].slot_free_index.shape[0] == 8
    want = _unidimensional_direct(prob, eta, table, data)
    np.testing.assert_allclose(_core.marginal_loglik(prob, eta), want, rtol=1e-11)
    _fisher_identity(prob, eta)
    moved = _em_is_monotone(prob, eta)
    values = _values(table, moved)
    assert values[("q0", "a")] == values[("q3", "a")] != values[("q1", "a")]


@pytest.mark.slow
def test_two_groups_with_parameters_shared_across_items() -> None:
    """Shared across items and across groups: the components span the groups."""
    data = _common_data().iloc[:400]
    group = np.where(np.arange(len(data)) % 2 == 0, "g1", "g2")
    spec = (
        Model.uniform(TwoPL(), items=ITEMS)
        .with_copula(testlets=TESTLETS)
        .with_groups(g1=Normal.standard(), g2=Normal.free())
        .equal_across_groups(items=None)
        .equal_across_items(items=["q1", "q4", "q6"], params=["a"])
    )
    prep = prepare(spec, data, group=group, item_names=None, table=None)
    comp = compile_problem(spec, prep.y, prep.group, prep.table, Quadrature.equispaced(31))
    prob, eta = comp.problem, jnp.asarray(comp.eta0)
    assert len(prob.coupled) == 1
    assert prob.coupled[0].testlets == (0, 1)
    _fisher_identity(prob, eta)
    _em_is_monotone(prob, eta)


def test_delta_cannot_share_with_a_latent_parameter() -> None:
    data = _common_data().iloc[:200]
    spec = Model.uniform(TwoPL(), items=ITEMS).with_copula(testlets=TESTLETS)
    spec = spec.with_latent(DavidianCurve(degree=2))
    table = spec.parameter_table(data)
    phi = table.index[table["param"] == "phi_1"][0]
    delta = table.index[table["param"] == "delta_t1"][0]
    table.loc[delta, "free_id"] = table.loc[phi, "free_id"]
    with pytest.raises(SpecificationError, match="dependence parameter"):
        prepare(spec, data, group=None, item_names=None, table=table)


@pytest.mark.slow
def test_shared_parameters_fit() -> None:
    data = _common_data()
    table = _common_table(data)
    res = fit(_common_spec(), data, table=table, method=BAEM(tol=1e-9, max_iter=2000))
    assert res.converged
    assert res.n_params == 10
    prob, _, table = _compile(_common_spec(), data, Quadrature(), table)
    eta = jnp.asarray(res._eta)
    # The joint M-step reaches a stationary point of the log-likelihood.
    grad = jax.grad(lambda e: _core.marginal_loglik(prob, e))(eta)
    assert float(jnp.max(jnp.abs(grad))) < 1e-3
    np.testing.assert_allclose(
        res.loglik, _unidimensional_direct(prob, eta, table, data), rtol=1e-11
    )
    assert res.vcov is not None
    se = np.sqrt(np.diag(res.vcov))
    np.testing.assert_allclose(se, _central_difference_se(prob, eta), rtol=1e-4)
    hessian = fit(
        _common_spec(), data, table=table, method=BAEM(tol=1e-9, max_iter=2000), se="hessian"
    )
    np.testing.assert_allclose(res.parameters["se"], hessian.parameters["se"], rtol=1e-6)
    slopes = res.items["a"].to_numpy()
    assert np.ptp(slopes) == 0.0
    slope_se = float(res.parameters.loc[res.parameters["param"] == "a", "se"].iloc[0])
    assert abs(slopes[0] - COMMON_SLOPE) < 3.5 * slope_se
    copulas = res.copulas
    assert copulas is not None
    assert copulas["delta"].iloc[0] == copulas["delta"].iloc[1]
    assert abs(copulas["delta"].iloc[0] - COMMON_DELTA) < 3.5 * copulas["delta_se"].iloc[0]
    # The constrained model is nested in the free one and close to it (the constraints hold).
    free = fit(
        Model.uniform(TwoPL(), items=ITEMS).with_copula(testlets=TESTLETS),
        data,
        method=BAEM(tol=1e-9, max_iter=2000),
    )
    assert free.n_params == 18
    assert 0.0 <= 2 * (free.loglik - res.loglik) < 30.0  # chi2(8): 0.9999 quantile is 31.8


# ---------------------------------------------------------------------------------------------
# 3. Multidimensional models (DESIGN.md §40.3, §40.4)
# ---------------------------------------------------------------------------------------------

FACTORS = {"f1": ["q0", "q1", "q2", "q3"], "f2": ["q4", "q5", "q6", "q7"]}
FACTOR_TESTLETS = {"within": ["q0", "q1", "q2"], "across": ["q3", "q4"]}
FACTOR_COLUMNS = [[0, 1, 2], [3, 4]]
FACTOR_DELTAS = (3.0, 2.0)


@cache
def _factor_data() -> pd.DataFrame:
    rng = np.random.default_rng(2)
    n = 2000
    slopes = np.zeros((8, 2))
    slopes[:4, 0] = rng.uniform(1.0, 1.7, 4)
    slopes[4:, 1] = rng.uniform(1.0, 1.7, 4)
    d = rng.normal(0.0, 0.7, 8)
    cov = np.array([[1.0, 0.5], [0.5, 1.0]])
    theta = rng.multivariate_normal(np.zeros(2), cov, size=n)
    p1 = 1 / (1 + np.exp(-(theta @ slopes.T + d)))
    y = simulate_frank(rng, p1, list(zip(FACTOR_COLUMNS, FACTOR_DELTAS, strict=True)))
    y[rng.random(y.shape) < 0.05] = np.nan
    return pd.DataFrame(y, columns=ITEMS)


def _factor_spec() -> Model:
    return (
        Model.uniform(TwoPL(), items=ITEMS)
        .with_factors(FACTORS)
        .with_copula(testlets=FACTOR_TESTLETS)
    )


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


@pytest.mark.slow
def test_factors_loglik_and_fisher_identity() -> None:
    data = _factor_data().iloc[:400]
    quad = Quadrature.equispaced(15)
    table = _factor_spec().parameter_table(data)
    table.loc[table["param"] == "cor_12", "value"] = 0.4
    prob, eta, table = _compile(_factor_spec(), data, quad, table)
    assert prob.reduction is None and not prob.coupled
    covariance = np.array([[1.0, 0.4], [0.4, 1.0]])
    want = _multidimensional_direct(
        _values(table, eta), data, np.asarray(quad.grid(2)), covariance, FACTOR_TESTLETS
    )
    np.testing.assert_allclose(_core.marginal_loglik(prob, eta), want, rtol=1e-11)
    _fisher_identity(prob, eta)
    _em_is_monotone(prob, eta)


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


def test_unsupported_structures_still_raise() -> None:
    base = Model.uniform(TwoPL(), items=ITEMS).with_copula(testlets=TESTLETS)
    with pytest.raises(SpecificationError, match="latent regression"):
        base.with_latent_regression(["x"])
    design = pd.DataFrame({"easy": [1.0, 0.0] * 4}, index=ITEMS)
    with pytest.raises(SpecificationError, match="item designs"):
        base.with_item_design(design, param="d")
    with pytest.raises(SpecificationError, match="testlet copulas"):
        base.with_exploratory_factors(2)


# ---------------------------------------------------------------------------------------------
# V83: pattern log-likelihoods against an independent R implementation (DESIGN.md §40.9)
# ---------------------------------------------------------------------------------------------


@cache
def _v83() -> dict[str, Any]:
    raw: dict[str, Any] = json.loads((REFERENCE_DIR / "v83_copula_combinations.json").read_text())
    check_reference_meta(raw["meta"])
    return raw


def _v83_spec(name: str, case: dict[str, Any]) -> Model:
    items: dict[str, ItemModel] = {
        item: TwoPL() if k == 2 else GRM(k)
        for item, k in zip(case["items"], case["n_categories"], strict=True)
    }
    slopes = np.asarray(case["slopes"])

    def loading(factor: int) -> list[str]:
        return [item for item, a in zip(case["items"], slopes[:, factor], strict=True) if a != 0]

    base = Model.from_items(items)
    if name == "factors":
        base = base.with_factors({"f1": loading(0), "f2": loading(1)})
    elif name == "bifactor":
        base = base.with_bifactor(specific={"s1": loading(1), "s2": loading(2)})
    else:
        base = base.with_two_tier(
            primary={"p1": loading(0), "p2": loading(1)},
            specific={"s1": loading(2), "s2": loading(3)},
        )
    return base.with_copula(testlets={t["name"]: t["items"] for t in case["testlets"]})


@pytest.mark.parametrize("name", ["factors", "bifactor", "two_tier"])
def test_v83_pattern_logliks_match_r(name: str) -> None:
    case = _v83()["cases"][name]
    spec = _v83_spec(name, case)
    patterns = pd.DataFrame(case["patterns"], columns=case["items"], dtype=float)
    table = spec.parameter_table(patterns)
    slopes = np.asarray(case["slopes"])
    covariance = np.asarray(case["covariance"])
    wanted: dict[tuple[str, str], float] = {}
    for j, item in enumerate(case["items"]):
        for m in range(slopes.shape[1]):
            wanted[(item, f"a{m + 1}")] = float(slopes[j, m])
        intercepts = np.atleast_1d(case["intercepts"][j])
        if len(intercepts) == 1:
            wanted[(item, "d")] = float(intercepts[0])
        else:
            wanted.update({(item, f"d{k + 1}"): float(v) for k, v in enumerate(intercepts)})
    for testlet in case["testlets"]:
        wanted[(LATENT_ITEM, f"delta_{testlet['name']}")] = float(testlet["delta"])
    for i in range(covariance.shape[0]):
        for j in range(i + 1, covariance.shape[0]):
            if (table["param"] == f"cor_{i + 1}{j + 1}").any():
                wanted[(LATENT_ITEM, f"cor_{i + 1}{j + 1}")] = float(covariance[i, j])
            else:
                assert covariance[i, j] == 0.0
    keys = list(zip(table["item"], table["param"], strict=True))
    assert set(wanted) <= set(keys)
    for row, key in zip(table.index, keys, strict=True):
        if key in wanted:
            table.loc[row, "value"] = wanted[key]
        else:
            # Means 0, variances 1, slopes on factors an item does not load on 0.
            assert not table.loc[row, "free"], key
    table["free"] = False
    table["free_id"] = -1
    lower, upper = case["bounds"]
    quad = Quadrature.equispaced(int(case["n_points"]), bounds=(float(lower), float(upper)))
    prep = prepare(spec, patterns, group=None, item_names=None, table=table)
    comp = compile_problem(spec, prep.y, prep.group, prep.table, quad)
    assert comp.eta0.shape[0] == 0
    log_joint = _core._log_joint(comp.problem, jnp.asarray(comp.eta0))
    got = np.asarray(jax.scipy.special.logsumexp(log_joint, axis=1))
    got = got[: comp.n_patterns][comp.inverse]
    np.testing.assert_allclose(got, np.asarray(case["loglik"]), rtol=1e-10, atol=1e-12)


# ---------------------------------------------------------------------------------------------
# Multidimensional fits: standard errors, recovery, scores, information (slow)
# ---------------------------------------------------------------------------------------------


@cache
def _factor_fit() -> FitResult:
    return fit(_factor_spec(), _factor_data(), method=BAEM(tol=1e-8, max_iter=2000))


@pytest.mark.slow
def test_factors_fit() -> None:
    res, data = _factor_fit(), _factor_data()
    assert res.converged
    prob, _, table = _compile(_factor_spec(), data, Quadrature.default(2))
    eta = jnp.asarray(res._eta)
    values = _values(table, eta)
    cor = float(values[(LATENT_ITEM, "cor_12")])
    grid = np.asarray(Quadrature.default(2).grid(2))
    covariance = np.array([[1.0, cor], [cor, 1.0]])
    want = _multidimensional_direct(values, data, grid, covariance, FACTOR_TESTLETS)
    np.testing.assert_allclose(res.loglik, want, rtol=1e-11)
    grad = jax.grad(lambda e: _core.marginal_loglik(prob, e))(eta)
    assert float(jnp.max(jnp.abs(grad))) < 1e-3
    assert res.vcov is not None
    se = np.sqrt(np.diag(res.vcov))
    np.testing.assert_allclose(se, _central_difference_se(prob, eta), rtol=1e-4)
    copulas = res.copulas
    assert copulas is not None
    z = (copulas["delta"].to_numpy() - np.array(FACTOR_DELTAS)) / copulas["delta_se"].to_numpy()
    assert np.all(np.abs(z) < 3.5)
    cor_se = float(res.parameters.loc[res.parameters["param"] == "cor_12", "se"].iloc[0])
    assert abs(cor - 0.5) < 3.5 * cor_se
    independent = fit(Model.uniform(TwoPL(), items=ITEMS).with_factors(FACTORS), data)
    assert res.loglik > independent.loglik + 20


def _row_log_likelihood(
    values: pd.Series, row: np.ndarray, testlets: dict[str, list[str]], n_factors: int
) -> Any:
    """``theta -> log L(theta | row)`` of one response row, from the definition (NumPy)."""
    slopes = np.array([[values[(i, f"a{m + 1}")] for m in range(n_factors)] for i in ITEMS])
    intercepts = np.array([values[(i, "d")] for i in ITEMS])
    located = [
        ([ITEMS.index(i) for i in members], float(values[(LATENT_ITEM, f"delta_{name}")]))
        for name, members in testlets.items()
    ]
    inside = {c for cols, _ in located for c in cols}

    def loglik(theta: np.ndarray) -> float:
        probs = logistic_probs(np.atleast_2d(theta), slopes, intercepts)
        total = 0.0
        for j, y in enumerate(row):
            if j not in inside and not np.isnan(y):
                total += float(np.log(probs[j][0, int(y)]))
        for cols, delta in located:
            cell = sub_pattern_probability([probs[c] for c in cols], list(row[cols]), delta)
            total += float(np.log(cell[0]))
        return total

    return loglik


@pytest.mark.slow
def test_factors_scores_and_information() -> None:
    """EAP, MAP and ML against the definition; the information matrix against differences."""
    res, data = _factor_fit(), _factor_data()
    rows = data.iloc[:6]
    _, _, table = _compile(_factor_spec(), data, Quadrature.default(2))
    values = _values(table, res._eta)
    cor = float(values[(LATENT_ITEM, "cor_12")])
    covariance = np.array([[1.0, cor], [cor, 1.0]])
    precision = np.linalg.inv(covariance)
    grid = np.asarray(Quadrature.default(2).grid(2))
    weights = _mvn_weights(grid, covariance)
    eap = res.score(rows, method="EAP")
    map_ = res.score(rows, method="MAP")
    ml = res.score(rows, method="ML")
    wle = res.score(rows, method="WLE")
    pv = res.score(rows, method="PV", n_draws=2000, key=jax.random.PRNGKey(3))
    columns = ["theta_f1", "theta_f2"]
    for i, row in enumerate(rows.to_numpy()):
        loglik = _row_log_likelihood(values, row, FACTOR_TESTLETS, 2)
        like = np.exp([loglik(t) for t in grid]) * weights
        posterior_mean = (like[:, None] * grid).sum(axis=0) / like.sum()
        np.testing.assert_allclose(eap.loc[i, columns].to_numpy(float), posterior_mean, rtol=1e-8)
        best = scipy.optimize.minimize(
            lambda t, f=loglik: -(f(t) - 0.5 * t @ precision @ t),
            posterior_mean,
            method="Nelder-Mead",
            options={"xatol": 1e-7, "fatol": 1e-12},
        )
        np.testing.assert_allclose(map_.loc[i, columns].to_numpy(float), best.x, atol=1e-4)
        got_ml = ml.loc[i, columns].to_numpy(float)
        if np.all(np.isfinite(got_ml)):
            best = scipy.optimize.minimize(
                lambda t, f=loglik: -f(t),
                got_ml,
                method="Nelder-Mead",
                options={"xatol": 1e-7, "fatol": 1e-12},
            )
            np.testing.assert_allclose(got_ml, best.x, atol=1e-3)
        draws = pv.loc[i, [f"pv{m}_f1" for m in range(1, 2001)]].to_numpy(float)
        assert abs(draws.mean() - posterior_mean[0]) < 0.08
    assert np.all(np.isfinite(wle[columns].to_numpy(float)))
    # The same responses carry less information than under local independence.
    independent = fit(Model.uniform(TwoPL(), items=ITEMS).with_factors(FACTORS), data)
    assert eap["se_f1"].mean() > independent.score(rows, method="EAP")["se_f1"].mean()

    # Test information in a direction: sum of the items outside the testlets and the testlets'
    # joint responses, from central differences of the log cell probabilities.
    theta = np.array([0.3, -0.5])
    direction = np.array([0.6, 0.8])
    slopes = np.array([[values[(i, f"a{m + 1}")] for m in range(2)] for i in ITEMS])
    intercepts = np.array([values[(i, "d")] for i in ITEMS])

    def cells(point: np.ndarray) -> list[np.ndarray]:
        probs = logistic_probs(np.atleast_2d(point), slopes, intercepts)
        out = [probs[j][0] for j in (5, 6, 7)]
        for cols, name in zip(FACTOR_COLUMNS, FACTOR_TESTLETS, strict=True):
            delta = float(values[(LATENT_ITEM, f"delta_{name}")])
            patterns = np.stack(np.unravel_index(np.arange(2 ** len(cols)), (2,) * len(cols)), 1)
            out.append(
                np.array(
                    [
                        sub_pattern_probability(
                            [probs[c] for c in cols], [float(v) for v in pattern], delta
                        )[0]
                        for pattern in patterns
                    ]
                )
            )
        return out

    step = 1e-5
    info = np.zeros((2, 2))
    base = cells(theta)
    slopes_by_axis = []
    for axis in range(2):
        shift = np.zeros(2)
        shift[axis] = step
        up, down = cells(theta + shift), cells(theta - shift)
        slopes_by_axis.append(
            [(np.log(u) - np.log(d)) / (2 * step) for u, d in zip(up, down, strict=True)]
        )
    for k, table_k in enumerate(base):
        for m in range(2):
            for n in range(2):
                info[m, n] += np.sum(table_k * slopes_by_axis[m][k] * slopes_by_axis[n][k])
    got = test_information(res, theta[None, :], direction=direction)
    np.testing.assert_allclose(got["information"].iloc[0], direction @ info @ direction, rtol=1e-6)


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
@pytest.mark.parametrize("name", ["factors", "bifactor"])
def test_information_matrix_of_multidimensional_fits(name: str) -> None:
    """The test matrix carries the testlets' joint information on every axis (#237)."""
    res = _factor_fit() if name == "factors" else _bifactor_fit()
    n_factors = 2 if name == "factors" else 3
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
