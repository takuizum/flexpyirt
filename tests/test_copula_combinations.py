"""Testlet copulas with other latent distributions and shared parameters (DESIGN.md §40.3, §40.5).

``Model.with_copula()`` with latent distributions other than ``Normal`` and with parameters
shared across items and testlets. Each combination is checked against the row-by-row likelihood
of ``tests/_copula_direct.py`` (an implementation of the definition that does not use
``flexpyirt._copula`` or any dimension reduction), Fisher's identity, central differences of the
gradient and a parameter-recovery fit. The multidimensional combinations are in
``tests/test_copula_combinations_factors.py`` and ``tests/test_copula_combinations_bifactor.py``.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from flexpyirt import (
    BAEM,
    MHRM,
    SOMALA,
    DavidianCurve,
    EmpiricalHistogram,
    FitResult,
    Model,
    Normal,
    NormalMixture,
    Quadrature,
    TwoPL,
    _core,
    dif_effect_sizes,
    fit,
    project,
    simulate_responses,
)
from flexpyirt._compile import LATENT_ITEM, compile_problem, prepare
from flexpyirt.errors import SpecificationError
from flexpyirt.factor_copula import FactorCopula
from flexpyirt.latent import LatentSpec
from tests._copula_combinations import (
    ITEMS,
    _central_difference_se,
    _compile,
    _em_is_monotone,
    _fisher_identity,
    _values,
)
from tests._copula_direct import (
    direct_loglik,
    logistic_probs,
    simulate_frank,
)

# ---------------------------------------------------------------------------------------------
# 1. Latent distributions other than Normal (DESIGN.md §40.3)
# ---------------------------------------------------------------------------------------------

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


def test_unsupported_structures_still_raise() -> None:
    base = Model.uniform(TwoPL(), items=ITEMS).with_copula(testlets=TESTLETS)
    with pytest.raises(SpecificationError, match="latent regression"):
        base.with_latent_regression(["x"])
    design = pd.DataFrame({"easy": [1.0, 0.0] * 4}, index=ITEMS)
    with pytest.raises(SpecificationError, match="item designs"):
        base.with_item_design(design, param="d")
    with pytest.raises(SpecificationError, match="testlet copulas"):
        base.with_exploratory_factors(2)


def _two_factor_spec() -> Model:
    return Model.uniform(TwoPL(), items=ITEMS).with_factors({"f1": ITEMS[:4], "f2": ITEMS[4:]})


def _bifactor_spec() -> Model:
    return Model.uniform(TwoPL(), items=ITEMS).with_bifactor(
        specific={"s1": ITEMS[:4], "s2": ITEMS[4:]}
    )


def _at_start(spec: Model, data: pd.DataFrame, group: np.ndarray | None = None) -> FitResult:
    """Every parameter fixed at its starting value: a FitResult without an estimation run."""
    table = spec.parameter_table(data, group=group)
    table["free"] = False
    return fit(spec, data, group=group, table=table, se=None, progress=False)


@pytest.mark.parametrize("method", [MHRM(), SOMALA()], ids=["mhrm", "somala"])
@pytest.mark.parametrize("structure", ["factors", "unidimensional", "bifactor"])
def test_stochastic_methods_reject_testlet_copulas(method: MHRM | SOMALA, structure: str) -> None:
    """Both have no testlet term, so they would return the fit without copulas (#421)."""
    data = _common_data().iloc[:100]
    base = {
        "factors": _two_factor_spec(),
        "unidimensional": Model.uniform(TwoPL(), items=ITEMS),
        "bifactor": _bifactor_spec(),
    }[structure]
    spec = base.with_copula(testlets=TESTLETS)
    key = jax.random.key(0)
    message = rf"{type(method).__name__} does not support testlet copulas.*method=BAEM\(\)"
    with pytest.raises(SpecificationError, match=message):
        fit(spec, data, method=method, key=key)
    # The same with a table, also one whose dependence parameters are all fixed.
    table = spec.parameter_table(data)
    with pytest.raises(SpecificationError, match=message):
        fit(spec, data, method=method, key=key, table=table)
    table.loc[table["param"].str.startswith("delta_"), "free"] = False
    with pytest.raises(SpecificationError, match=message):
        fit(spec, data, method=method, key=key, table=table)


@pytest.mark.slow
def test_baem_moves_the_dependence_parameters_of_a_two_factor_model() -> None:
    """The fit the refusal points to: delta leaves its start and raises the log-likelihood."""
    data = _common_data().iloc[:400]
    spec = _two_factor_spec().with_copula(testlets=TESTLETS)
    options: dict[str, Any] = {
        "quadrature": Quadrature.equispaced(9),
        "se": None,
        "progress": False,
        "method": BAEM(tol=1e-2, max_iter=30),
    }
    res = fit(spec, data, **options)
    plain = fit(_two_factor_spec(), data, **options)
    assert res.copulas is not None
    assert (res.copulas["delta"] > 1.5).all()  # start: 1
    assert res.loglik > plain.loglik + 5.0


@pytest.mark.parametrize("method", ["MML", "logistic_kernel", "normal_ogive"])
@pytest.mark.parametrize("structure", ["factors", "bifactor"])
def test_project_rejects_testlet_copulas(method: Any, structure: str) -> None:
    """The projected model has no testlets, and MML has no counts of their items (#421)."""
    data = _common_data().iloc[:100]
    base = _two_factor_spec() if structure == "factors" else _bifactor_spec()
    res = _at_start(base.with_copula(testlets=TESTLETS), data)
    with pytest.raises(SpecificationError, match=r"project\(\) is not available.*testlet copulas"):
        project(res, data, method=method, se=None)


def test_dif_effect_sizes_with_data_reject_testlet_copulas() -> None:
    """The RMSD has no expected counts for testlet items; the model-based columns need none."""
    data = _common_data().iloc[:200]
    group = np.where(np.arange(len(data)) % 2 == 0, "g1", "g2")
    base = Model.uniform(TwoPL(), items=ITEMS).with_groups(g1=Normal(), g2=Normal())
    res = _at_start(base.with_copula(testlets=TESTLETS), data, group)
    plain = _at_start(base, data, group)
    with pytest.raises(SpecificationError, match=r"with data= is not available.*testlet copulas"):
        dif_effect_sizes(res, data=data, group=group)
    pd.testing.assert_frame_equal(dif_effect_sizes(res), dif_effect_sizes(plain))


@pytest.mark.parametrize("method", [MHRM(), SOMALA()], ids=["mhrm", "somala"])
def test_stochastic_methods_reject_factor_copulas_as_an_item_model(method: MHRM | SOMALA) -> None:
    """``FactorCopula`` is an item model, not a testlet copula: refused by the item-model check."""
    data = _common_data().iloc[:100]
    spec = Model.uniform(FactorCopula(2), items=ITEMS).with_factors(
        {"f1": ITEMS, "f2": ITEMS}, correlated=False
    )
    assert not spec.has_copulas
    with pytest.raises(SpecificationError, match=r"supports the item models.*FactorCopula"):
        fit(spec, data, method=method, key=jax.random.key(0))
