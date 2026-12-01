"""Estimation with testlet copulas (``Model.with_copula``; DESIGN.md §40.3–40.6).

The copula values and cell tables are checked in ``tests/test_copulas.py`` (sirt: V68). Here the
compiled likelihood, E-step and M-step are checked against a direct computation and against
identities of the EM algorithm.
"""

from __future__ import annotations

import json
from collections.abc import Callable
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
    Nominal,
    Normal,
    Quadrature,
    Rasch,
    TwoPL,
    _core,
    classification_accuracy,
    dimensionality,
    empirical_item_curve,
    fit,
    model_parallel_analysis,
    reliability,
    score_distribution,
    simulate_responses,
    summed_score_table,
    test_information,
)
from flexpyirt._compile import compile_problem, prepare
from flexpyirt._copula import cell_probabilities
from flexpyirt.copulas import BoundaryMixture, CookJohnson, Copula, Frank
from flexpyirt.errors import HeywoodWarning, IdentificationError, SpecificationError
from flexpyirt.information import item_information
from tests._reference import REFERENCE_DIR, check_reference_meta

ITEMS = [f"q{j}" for j in range(8)]
CLUSTER = np.array([1, 1, 1, 0, 2, 2, 0, 0])
TESTLETS = {"t1": ["q0", "q1", "q2"], "t2": ["q4", "q5"]}
FAMILIES: dict[str, tuple[Copula, tuple[float, float]]] = {
    "frank": (Frank(), (3.0, 1.5)),
    "cook_johnson": (CookJohnson(), (1.5, 0.8)),
    "boundary_mixture": (BoundaryMixture(), (0.4, 0.2)),
}


@cache
def _data(name: str, missing: bool = False) -> pd.DataFrame:
    """Binary responses with two testlets drawn from the copula's own cell table."""
    copula, deltas = FAMILIES[name]
    rng = np.random.default_rng(40)
    n = 1500
    a = rng.uniform(0.8, 1.6, len(ITEMS))
    d = rng.normal(0.0, 0.8, len(ITEMS))
    theta = rng.normal(size=n)
    p1 = 1 / (1 + np.exp(-(a * theta[:, None] + d)))
    y = (rng.random(p1.shape) < p1).astype(float)
    for c, delta in enumerate(deltas, start=1):
        members = np.flatnonzero(c == CLUSTER)
        probs = [jnp.asarray(np.stack([1 - p1[:, j], p1[:, j]], axis=-1)) for j in members]
        table = np.asarray(cell_probabilities(copula, probs, jnp.asarray(delta))).reshape(n, -1)
        table = table / table.sum(axis=1, keepdims=True)
        cell = (rng.random(n)[:, None] > np.cumsum(table, axis=1)).sum(axis=1)
        cell = np.minimum(cell, table.shape[1] - 1)
        y[:, members] = np.stack(np.unravel_index(cell, (2,) * len(members)), axis=-1)
    if missing:
        y[rng.random(y.shape) < 0.08] = np.nan
    return pd.DataFrame(y, columns=ITEMS)


def _spec(name: str) -> Model:
    return Model.uniform(TwoPL(), items=ITEMS).with_copula(
        testlets=TESTLETS, copula=FAMILIES[name][0]
    )


@cache
def _fit(name: str, missing: bool = False) -> FitResult:
    return fit(_spec(name), _data(name, missing), method=BAEM(tol=1e-9, max_iter=2000))


def _problem(name: str, missing: bool) -> tuple[_core.CompiledProblem, jax.Array]:
    spec, data = _spec(name), _data(name, missing)
    prep = prepare(spec, data, group=None, item_names=None, table=None)
    comp = compile_problem(spec, prep.y, prep.group, prep.table, Quadrature())
    return comp.problem, jnp.asarray(comp.eta0)


def _direct_loglik(res: FitResult, data: pd.DataFrame, copula: Copula) -> float:
    """Row by row: testlet cell tables (summed over missing items) times the other items."""
    quad = Quadrature()
    theta = np.asarray(quad.grid(1))[:, 0]
    weights = np.exp(-0.5 * theta**2)
    weights /= weights.sum()
    items = res.items.set_index("item")
    p1 = 1 / (
        1 + np.exp(-(items["a"].to_numpy() * theta[:, None] + items["d"].to_numpy()))
    )  # (Q, J)
    y = data.to_numpy()
    like = np.ones((len(y), len(theta)))
    for j in np.flatnonzero(CLUSTER == 0):
        observed = ~np.isnan(y[:, j])
        like[observed] *= np.where(y[observed, j][:, None] == 1, p1[:, j], 1 - p1[:, j])
    copulas = res.copulas
    assert copulas is not None
    for c, delta in enumerate(copulas["delta"], start=1):
        members = np.flatnonzero(c == CLUSTER)
        probs = [jnp.asarray(np.stack([1 - p1[:, j], p1[:, j]], axis=-1)) for j in members]
        table = np.asarray(cell_probabilities(copula, probs, jnp.asarray(delta)))
        for i, row in enumerate(y[:, members]):
            index = tuple(slice(None) if np.isnan(v) else int(v) for v in row)
            cell = table[(slice(None), *index)]
            like[i] *= cell.reshape(len(theta), -1).sum(axis=1)
    return float(np.sum(np.log(like @ weights)))


@pytest.mark.slow
@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_loglik_matches_a_direct_computation(name: str, missing: bool) -> None:
    res = _fit(name, missing)
    want = _direct_loglik(res, _data(name, missing), FAMILIES[name][0])
    np.testing.assert_allclose(res.loglik, want, rtol=1e-11)


def test_em_steps_with_fixed_and_free_parameters() -> None:
    """Fast check of the M-step: EM is monotone, fixed parameters stay, free ones move."""
    data, spec = _data("frank"), _spec("frank")
    table = spec.parameter_table(data)
    fixed = ((table["item"] == "q0") & (table["param"] == "a")) | (table["param"] == "delta_t2")
    table.loc[fixed, "free"] = False
    table.loc[fixed, "free_id"] = -1
    free = table["free"].to_numpy()
    table.loc[free, "free_id"] = np.arange(int(free.sum()))
    prep = prepare(spec, data, group=None, item_names=None, table=table)
    comp = compile_problem(spec, prep.y, prep.group, prep.table, Quadrature())
    prob, eta = comp.problem, jnp.asarray(comp.eta0)
    assert eta.shape[0] == 16
    # delta_t2 is fixed: the second testlet's vector holds its items' parameters only.
    assert prob.copulas[1].delta_free_index == -1
    assert prob.copulas[0].slot_free_index.shape[0] == 6
    assert prob.copulas[1].slot_free_index.shape[0] == 4

    @jax.jit
    def step(e: jax.Array) -> tuple[jax.Array, jax.Array]:
        counts, loglik = _core.e_step(prob, e)
        return _core.m_step(prob, e, counts, 2), loglik

    values = []
    for _ in range(3):
        eta, loglik = step(eta)
        values.append(float(loglik))
    assert np.all(np.diff(values) > 0)
    assert float(jnp.max(jnp.abs(eta - jnp.asarray(comp.eta0)))) > 1e-3


def test_e_step_of_compiled_testlets() -> None:
    """Fast check of the compiled testlets: one E-step at the starting values, with missing data."""
    prob, eta = _problem("frank", True)
    counts, loglik = jax.jit(_core.e_step)(prob, eta)
    assert np.isfinite(loglik)
    assert len(prob.copulas) == len(counts.c) == 2
    # With missing responses the sub-patterns are those of the data, not every cell.
    assert prob.copulas[0].incidence.shape[1] == 8
    assert prob.copulas[0].incidence.shape[0] > 8
    for c in counts.c:
        np.testing.assert_allclose(jnp.sum(c), jnp.sum(prob.counts), rtol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("name", ["frank", "cook_johnson"])
def test_fisher_identity_of_the_e_step(name: str, missing: bool) -> None:
    r"""The gradient of Q at its own E-step point is the gradient of the log-likelihood."""
    prob, eta = _problem(name, missing)
    counts, loglik = _core.e_step(prob, eta)
    np.testing.assert_allclose(loglik, _core.marginal_loglik(prob, eta), rtol=1e-13)
    grad_q = jax.grad(lambda e: _core.expected_complete_loglik(prob, e, counts))(eta)
    grad_l = jax.grad(lambda e: _core.marginal_loglik(prob, e))(eta)
    np.testing.assert_allclose(grad_q, grad_l, rtol=1e-8, atol=1e-8)
    # Testlet items are missing for the families: all their information is in the testlets.
    n_obs = float(jnp.sum(prob.counts))
    for block, c in zip(prob.copulas, counts.c, strict=True):
        np.testing.assert_allclose(jnp.sum(c), n_obs, rtol=1e-12)
        assert block.incidence.shape[0] == c.shape[0]
        assert bool(jnp.all(prob.y[:, jnp.asarray([0, 1, 2, 4, 5])] == -1))


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_em_is_monotone_and_reaches_a_stationary_point(name: str) -> None:
    prob, eta = _problem(name, False)
    values = []
    for _ in range(6):
        counts, loglik = _core.e_step(prob, eta)
        values.append(float(loglik))
        eta = _core.m_step(prob, eta, counts, 5)
    assert np.all(np.diff(values) > -1e-9)
    res = _fit(name)
    assert res.converged
    assert res.loglik >= values[-1]
    if name != "boundary_mixture":  # min / max: no gradient at a kink
        prob, _ = _problem(name, False)
        grad = jax.grad(lambda e: _core.marginal_loglik(prob, e))(jnp.asarray(res._eta))
        assert float(jnp.max(jnp.abs(grad))) < 1e-3


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_recovers_the_dependence_and_beats_independence(name: str) -> None:
    res = _fit(name)
    copulas = res.copulas
    assert copulas is not None
    assert list(copulas["testlet"]) == ["t1", "t2"]
    assert list(copulas["copula"]) == [name, name]
    z = (copulas["delta"].to_numpy() - np.array(FAMILIES[name][1])) / copulas["delta_se"].to_numpy()
    assert np.all(np.abs(z) < 3.5)
    assert np.all((copulas["kendall_tau"] > 0) & (copulas["kendall_tau"] < 1))
    assert np.all(copulas["kendall_tau_se"] > 0)
    independent = fit(Model.uniform(TwoPL(), items=ITEMS), _data(name))
    assert res.loglik > independent.loglik + 20
    assert res.n_params == independent.n_params + 2
    assert "Testlet copulas" in res.summary()


@pytest.mark.slow
def test_delta_at_its_lower_bound_is_the_independence_model() -> None:
    data = _data("frank")
    spec = _spec("frank")
    table = spec.parameter_table(data)
    deltas = table["param"].str.startswith("delta_")
    table.loc[deltas, ["value", "free", "free_id"]] = [1e-4, False, -1]
    fixed = fit(spec, data, table=table, method=BAEM(tol=1e-9))
    independent = fit(Model.uniform(TwoPL(), items=ITEMS), data, method=BAEM(tol=1e-9))
    np.testing.assert_allclose(fixed.loglik, independent.loglik, atol=5e-2)
    np.testing.assert_allclose(
        fixed.items[["a", "d"]].to_numpy(), independent.items[["a", "d"]].to_numpy(), atol=2e-3
    )
    assert fixed.n_params == independent.n_params


@pytest.mark.slow
@pytest.mark.parametrize("name", ["frank", "cook_johnson"])
def test_standard_errors(name: str) -> None:
    """Oakes equals the Hessian, which equals a central difference of the gradient."""
    oakes = _fit(name)
    data = _data(name)
    hessian = fit(_spec(name), data, method=BAEM(tol=1e-9, max_iter=2000), se="hessian")
    np.testing.assert_allclose(oakes.parameters["se"], hessian.parameters["se"], rtol=1e-6)
    prob, _ = _problem(name, False)
    eta = jnp.asarray(oakes._eta)
    grad = jax.jit(jax.grad(lambda e: _core.marginal_loglik(prob, e)))
    step = 1e-5
    numeric = np.stack(
        [
            np.asarray(grad(eta.at[i].add(step)) - grad(eta.at[i].add(-step))) / (2 * step)
            for i in range(eta.shape[0])
        ]
    )
    vcov = np.linalg.inv(-0.5 * (numeric + numeric.T))
    assert oakes.vcov is not None
    np.testing.assert_allclose(np.sqrt(np.diag(oakes.vcov)), np.sqrt(np.diag(vcov)), rtol=1e-4)


@pytest.mark.slow
def test_eap_scores_and_rasch_items() -> None:
    res = _fit("frank", True)
    scores = res.score(_data("frank", True), method="EAP")
    assert np.all(np.isfinite(scores[["theta", "se"]].to_numpy()))
    # The same responses carry less information than under local independence.
    independent = fit(Model.uniform(TwoPL(), items=ITEMS), _data("frank", True))
    assert scores["se"].mean() > independent.score(_data("frank", True), method="EAP")["se"].mean()
    rasch = fit(Model.uniform(Rasch(), items=ITEMS).with_copula(testlets=TESTLETS), _data("frank"))
    assert rasch.converged
    assert rasch.copulas is not None and np.all(rasch.copulas["delta"] > 0.5)


@pytest.mark.slow
def test_downstream_features_that_assume_local_independence_raise() -> None:
    """Every guarded entry point (DESIGN.md §40.6) raises for a fit with testlet copulas."""
    res, data = _fit("frank"), _data("frank")
    key = jax.random.key(0)
    calls: dict[str, Callable[[], object]] = {
        "item_fit": lambda: res.item_fit(data),
        "person_fit": lambda: res.person_fit(data),
        "local_dependence": lambda: res.local_dependence(data),
        "jsi": lambda: res.jsi(data),
        "m2": lambda: res.m2(data),
        "MAP": lambda: res.score(data, method="MAP"),
        "EAPsum": lambda: res.score(data, method="EAPsum"),
        "PV": lambda: res.score(data, method="PV", key=key),
        "bootstrap": lambda: res.bootstrap(data, n_replicates=2, key=key),
        "profile_ci": lambda: res.profile_ci(data),
        "lagrange": lambda: res.lagrange(data, ["q0.a"]),
        "to_json": lambda: res.to_json(),
        "item_information": lambda: item_information(res, [0.0]),
        "test_information": lambda: test_information(res, [0.0]),
        "reliability": lambda: reliability(res),
        "summed_score_table": lambda: summed_score_table(res),
        "score_distribution": lambda: score_distribution(res),
        "classification_accuracy": lambda: classification_accuracy(
            res, cut_scores=[4], method="lee", scale="summed_score"
        ),
        "empirical_item_curve": lambda: empirical_item_curve(res, data),
        "simulate_responses": lambda: simulate_responses(res, n_obs=5, key=key),
        "model_parallel_analysis": lambda: model_parallel_analysis(
            res, data, key=key, n_replications=2
        ),
        "dimensionality": lambda: dimensionality(data, key=key, fit=res, n_replications=2),
        "sandwich": lambda: fit(_spec("frank"), data, se="sandwich"),
    }
    for name, call in calls.items():
        try:
            call()
        except SpecificationError as error:
            assert "testlet copulas" in str(error), name
        else:
            pytest.fail(f"{name} did not raise for a fit with testlet copulas")


@pytest.mark.slow
def test_dependence_parameter_at_its_bound_warns() -> None:
    """Locally independent data: delta ends at its lower bound and the fit says so."""
    rng = np.random.default_rng(7)
    theta = rng.normal(size=800)
    p1 = 1 / (1 + np.exp(-(theta[:, None] + np.linspace(-1.0, 1.0, 6))))
    y = (rng.random(p1.shape) < p1).astype(float)
    # Make the testlet's two items negatively dependent given theta.
    flip = rng.random(800) < 0.5
    y[flip, 1] = 1 - y[flip, 0]
    items = [f"i{j}" for j in range(6)]
    spec = Model.uniform(TwoPL(), items=items).with_copula(testlets={"t": ["i0", "i1"]})
    with pytest.warns(HeywoodWarning, match="delta_t"):
        res = fit(spec, pd.DataFrame(y, columns=items))
    copulas = res.copulas
    assert copulas is not None and copulas["delta"].iloc[0] < 1e-3
    assert "Testlet copulas" in res._repr_html_()


def test_specification_errors() -> None:
    base = Model.uniform(TwoPL(), items=ITEMS)
    with pytest.raises(SpecificationError, match="at least one testlet"):
        base.with_copula(testlets={})
    with pytest.raises(SpecificationError, match="at least two items"):
        base.with_copula(testlets={"t": ["q0"]})
    with pytest.raises(SpecificationError, match="nominal items"):
        Model.from_items({"n": Nominal(3), "a": TwoPL(), "b": TwoPL()}).with_copula(
            testlets={"t": ["n", "a"]}
        )
    with pytest.raises(SpecificationError, match="Unknown items"):
        base.with_copula(testlets={"t": ["q0", "nope"]})
    with pytest.raises(SpecificationError, match="at most one testlet"):
        base.with_copula(testlets={"t": ["q0", "q1"], "u": ["q1", "q2"]})
    with pytest.raises(SpecificationError, match="duplicated items"):
        base.with_copula(testlets={"t": ["q0", "q0", "q1"]})
    with pytest.raises(SpecificationError, match="not a single string"):
        base.with_copula(testlets={"t": "q0"})
    with pytest.raises(SpecificationError, match="name every testlet"):
        base.with_copula(testlets=TESTLETS, copula={"t1": Frank()})
    with pytest.raises(SpecificationError, match="needs a copula from"):
        base.with_copula(testlets=TESTLETS, copula="frank")  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="already has testlets"):
        base.with_copula(testlets=TESTLETS).with_copula(testlets={"v": ["q6", "q7"]})
    with pytest.raises(IdentificationError, match="holds every item"):
        base.with_copula(testlets={"all": ITEMS})
    with pytest.raises(SpecificationError, match="joint response cells"):
        Model.uniform(TwoPL(), items=[f"i{j}" for j in range(14)]).with_copula(
            testlets={"big": [f"i{j}" for j in range(13)]}
        )
    with pytest.raises(SpecificationError, match="multiple groups"):
        base.with_copula(testlets=TESTLETS).with_groups({"a": Normal(), "b": Normal()})
    with pytest.raises(SpecificationError, match="equal_across_items"):
        base.with_copula(testlets=TESTLETS).equal_across_items(items=["q0", "q3"], params=["a"])


def test_shared_free_ids_in_the_table_are_rejected() -> None:
    data, spec = _data("frank"), _spec("frank")
    table = spec.parameter_table(data)
    slopes = table.index[(table["param"] == "a") & table["item"].isin(["q0", "q1"])]
    table.loc[slopes, "free_id"] = table.loc[slopes[0], "free_id"]
    with pytest.raises(SpecificationError, match="testlet"):
        fit(spec, data, table=table)


SIRT_TYPES: dict[str, Copula] = {
    "frank": Frank(),
    "cook.johnson": CookJohnson(),
    "bound.mixt": BoundaryMixture(),
}


@pytest.mark.slow
@pytest.mark.parametrize("variant", ["rasch", "slopes"])
@pytest.mark.parametrize("copula_type", sorted(SIRT_TYPES))
def test_fit_matches_sirt(copula_type: str, variant: str) -> None:
    """V68 (c): ``rasch.copula2()`` end to end, ``P = plogis(a (theta - b))`` so ``d = -a b``."""
    ref = json.loads((REFERENCE_DIR / "v68_copula.json").read_text())
    check_reference_meta(ref["meta"])
    setup = ref["fit"]
    case = setup["cases"][f"{copula_type}_{variant}"]
    assert setup["nodes"] == [-6, 6] and setup["quadpts"] == 61  # the default Quadrature()
    items = setup["items"]
    data = pd.DataFrame(np.asarray(setup["responses"], dtype=float), columns=items)
    spec = Model.uniform(TwoPL(), items=items)
    if variant == "rasch":
        for item in items:
            spec = spec.fix(item=item, a=1.0)
    cluster = np.asarray(setup["itemcluster"])
    testlets = {f"t{c}": [items[j] for j in np.flatnonzero(cluster == c)] for c in (1, 2)}
    spec = spec.with_copula(testlets=testlets, copula=SIRT_TYPES[copula_type])
    res = fit(spec, data, method=BAEM(tol=1e-10, max_iter=5000))
    assert res.converged
    slopes, difficulties = np.asarray(case["a"]), np.asarray(case["b"])
    np.testing.assert_allclose(res.loglik, case["loglik"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(res.items["a"], slopes, atol=1e-6)
    np.testing.assert_allclose(res.items["d"], -slopes * difficulties, atol=1e-6)
    copulas = res.copulas
    assert copulas is not None
    np.testing.assert_allclose(copulas["delta"], case["delta"], atol=1e-6)
