"""Item information, JSI, equated-score SEs and simulation with testlet copulas (DESIGN.md §40.6).

- Item and test information against V82 (mirt's ``iteminfo()`` and an independent R computation
  of the testlet information, four copula families, binary and graded items).
- JSI against independent refits of the model without each item (its testlet shrunk).
- Standard errors of equated scores against finite differences of the public equating functions.
- Simulation from a ``Model`` against simulation from a fit and against the cell table.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from flexpyirt import (
    BAEM,
    GRM,
    FitResult,
    Model,
    TwoPL,
    _core,
    fit,
    irt_equate,
    simulate_responses,
    test_information,
)
from flexpyirt._compile import LATENT_ITEM
from flexpyirt._copula import cell_probabilities
from flexpyirt.copulas import BoundaryMixture, CookJohnson, Copula, Frank, GumbelHougaard
from flexpyirt.errors import FlexpyirtWarning, SpecificationError
from flexpyirt.information import information_matrix, item_information
from flexpyirt.items import ItemModel
from tests._reference import REFERENCE_DIR, check_reference_meta
from tests.test_copula_fit import ITEMS, TESTLETS, _data, _fit, _spec

FAMILIES: dict[str, Copula] = {
    "frank": Frank(),
    "cook_johnson": CookJohnson(),
    "boundary_mixture": BoundaryMixture(),
    "gumbel_hougaard": GumbelHougaard(),
}


def _v82() -> dict[str, Any]:
    ref: dict[str, Any] = json.loads((REFERENCE_DIR / "v82_copula_information.json").read_text())
    check_reference_meta(ref["meta"])
    return ref


def _fixed_fit(ref: dict[str, Any], family: str) -> FitResult:
    """A ``FitResult`` with every parameter fixed at the V82 values."""
    items: dict[str, ItemModel] = {}
    values: dict[tuple[str, str], float] = {}
    for name, item in ref["items"].items():
        if item["type"] == "2PL":
            items[name] = TwoPL()
            values[name, "d"] = item["d"]
        else:
            thresholds = np.atleast_1d(item["d"])
            items[name] = GRM(n_categories=len(thresholds) + 1)
            for k, d in enumerate(thresholds, start=1):
                values[name, f"d{k}"] = float(d)
        values[name, "a"] = item["a"]
    for testlet, delta in ref["cases"][family]["delta"].items():
        values[LATENT_ITEM, f"delta_{testlet}"] = delta
    spec = Model.from_items(items).with_copula(testlets=ref["testlets"], copula=FAMILIES[family])
    data = pd.DataFrame(
        {name: np.arange(12) % model.kernel.n_categories for name, model in spec.items}
    )
    table = spec.parameter_table(data)
    table["value"] = [
        values.get((item, param), value)
        for item, param, value in zip(table["item"], table["param"], table["value"], strict=True)
    ]
    table["free"] = False
    table["free_id"] = -1
    return fit(spec, data, table=table, se=None)


@pytest.mark.parametrize("family", list(FAMILIES))
def test_v82_item_and_test_information(family: str) -> None:
    ref = _v82()
    res = _fixed_fit(ref, family)
    theta = np.asarray(ref["theta"])
    case = ref["cases"][family]

    # Cell tables of graded and binary items against R's inclusion-exclusion.
    from flexpyirt.information import _problem

    prob, eta = _problem(res)
    for c, (name, _, _) in enumerate(res._model.copulas):
        block = prob.copulas[c]
        members = []
        for f, pos in zip(block.member_family, block.member_position, strict=True):
            fam = prob.families[f]
            xi = _core._expand(eta, fam.fixed_values, fam.free_index)[0, pos]
            members.append(jnp.exp(fam.kernel.log_prob(jnp.asarray(theta)[:, None], xi)))
        table = np.asarray(
            cell_probabilities(FAMILIES[family], members, jnp.asarray(case["delta"][name]))
        )
        want = np.asarray(case["cell_tables"][name])
        np.testing.assert_allclose(table.reshape(len(theta), -1), want, rtol=1e-12, atol=1e-15)

    # Item information: the margin's information, mirt's iteminfo().
    info = item_information(res, theta)
    for name in ref["items"]:
        np.testing.assert_allclose(info[name], ref["item_information"][name], rtol=1e-10)
        np.testing.assert_allclose(
            information_matrix(res, theta, item=name)[:, 0, 0],
            ref["item_information"][name],
            rtol=1e-10,
        )
    # Test information: testlets as one observation each (R: Richardson-extrapolated slopes).
    total = test_information(res, theta)["information"].to_numpy()
    np.testing.assert_allclose(total, case["test_information"], rtol=1e-8)
    np.testing.assert_allclose(information_matrix(res, theta)[:, 0, 0], total, rtol=1e-12)
    # The items of a testlet do not add up: the sum over the columns is not the test information.
    assert not np.allclose(info.sum(axis=1).to_numpy(), total, rtol=1e-3)


def _refit_without(data: pd.DataFrame, removed: str) -> FitResult:
    """The model fitted without ``removed``: its testlet shrunk (dropped with one item left)."""
    items = [i for i in ITEMS if i != removed]
    testlets = {
        name: [i for i in members if i != removed]
        for name, members in TESTLETS.items()
        if len([i for i in members if i != removed]) >= 2
    }
    spec = Model.uniform(TwoPL(), items=items).with_copula(testlets=testlets, copula=Frank())
    return fit(spec, data[items], method=BAEM(tol=1e-11, max_iter=5000), se="hessian")


@pytest.mark.slow
def test_jsi_matches_refits_without_each_item() -> None:
    """q0 leaves a two-item testlet, q4 dissolves one, q3 is on its own."""
    res, data = _fit("frank"), _data("frank")
    result = res.jsi(data, tol=1e-9)
    assert result.converged.all()
    full = res.items.set_index("item")["a"]
    for removed in ("q0", "q4", "q3"):
        refit = _refit_without(data, removed).items.set_index("item")
        want = (full.loc[refit.index] - refit["a"]) / refit["a_se"]
        got = result.matrix.loc[removed, list(refit.index)]
        np.testing.assert_allclose(got.to_numpy(), want.to_numpy(), atol=2e-5)
    # The approximations run with testlets too and stay close to the refit.
    with pytest.warns(FlexpyirtWarning, match="approximate the refit"):
        newton = res.jsi(data, method="newton", newton_steps=2)
    off = ~np.eye(len(ITEMS), dtype=bool)
    assert np.max(np.abs((newton.matrix - result.matrix).to_numpy()[off])) < 0.05


def _with_eta(res: FitResult, eta: np.ndarray) -> FitResult:
    """``res`` with its free parameters replaced by ``eta`` (estimates updated to match)."""
    table = res.parameters.copy()
    free = table["free"].to_numpy(dtype=bool)
    estimate = table["estimate"].to_numpy(dtype=float).copy()
    estimate[free] = eta[table.loc[free, "free_id"].to_numpy(dtype=int)]
    table["estimate"] = estimate
    return replace(res, parameters=table, _eta=np.asarray(eta, dtype=np.float64))


@pytest.mark.slow
def test_equated_score_standard_errors_match_finite_differences() -> None:
    new = _fit("frank")
    sample = simulate_responses(new, n_obs=1500, key=jax.random.PRNGKey(5)).responses
    old = fit(_spec("frank"), sample, method=BAEM(tol=1e-9, max_iter=2000))
    assert new.vcov is not None and old.vcov is not None
    methods: tuple[Literal["observed_score", "true_score"], ...] = ("observed_score", "true_score")
    for method in methods:
        got = irt_equate(new, old, method=method, se=True).table
        rows = got["score"].between(1, len(ITEMS) - 1).to_numpy()

        def equated(
            e_new: np.ndarray,
            e_old: np.ndarray,
            method: Literal["observed_score", "true_score"] = method,
            rows: np.ndarray = rows,
        ) -> np.ndarray:
            out = irt_equate(_with_eta(new, e_new), _with_eta(old, e_old), method=method)
            return np.asarray(out.table["equated"].to_numpy(dtype=float)[rows])

        variance = np.zeros(int(rows.sum()))
        delta_columns = []
        for which, res in (("new", new), ("old", old)):
            eta = np.asarray(res._eta, dtype=np.float64)
            jac = np.empty((int(rows.sum()), eta.size))
            for k in range(eta.size):
                step = 1e-6 * max(1.0, abs(eta[k]))
                up, down = eta.copy(), eta.copy()
                up[k] += step
                down[k] -= step
                if which == "new":
                    diff = equated(up, old._eta) - equated(down, old._eta)
                else:
                    diff = equated(new._eta, up) - equated(new._eta, down)
                jac[:, k] = diff / (2 * step)
            variance += np.einsum("sp,pq,sq->s", jac, np.asarray(res.vcov), jac)
            table = res.parameters
            deltas = table[table["param"].str.startswith("delta_") & table["free"]]
            delta_columns.append(jac[:, deltas["free_id"].to_numpy(dtype=int)])
        np.testing.assert_allclose(got.loc[rows, "equated_se"], np.sqrt(variance), rtol=1e-4)
        dependence = np.abs(np.concatenate(delta_columns, axis=1)).max()
        if method == "true_score":
            assert dependence < 1e-8  # the TCC uses the margins only
        else:
            assert dependence > 1e-3  # score distributions depend on the copula


@pytest.mark.slow
def test_simulation_from_a_model_with_dependence_parameters() -> None:
    res = _fit("frank")
    copulas = res.copulas
    assert copulas is not None
    dependence = dict(zip(copulas["testlet"], copulas["delta"], strict=True))
    key = jax.random.PRNGKey(11)
    from_model = simulate_responses(
        _spec("frank"), n_obs=300, key=key, parameters=res.items, dependence=dependence
    )
    from_fit = simulate_responses(res, n_obs=300, key=key)
    pd.testing.assert_frame_equal(from_model.responses, from_fit.responses)

    # At theta = 0 the joint responses of testlet t1 follow its cell table.
    n = 20000
    sim = simulate_responses(
        _spec("frank"),
        theta=np.zeros(n),
        key=jax.random.PRNGKey(12),
        parameters=res.items,
        dependence=dependence,
    )
    items = res.items.set_index("item")
    members = TESTLETS["t1"]
    p1 = 1 / (1 + np.exp(-items.loc[members, "d"].to_numpy()))
    probs = [jnp.asarray([[1 - p, p]]) for p in p1]
    table = np.asarray(cell_probabilities(Frank(), probs, jnp.asarray(dependence["t1"])))
    expected = n * table.reshape(-1) / table.sum()
    cells = np.ravel_multi_index(sim.responses[members].to_numpy(dtype=int).T, table.shape[1:])
    observed = np.bincount(cells, minlength=expected.size)
    assert stats.chisquare(observed, expected).pvalue > 1e-3


@pytest.mark.slow
def test_simulation_dependence_argument_is_checked() -> None:
    bank = pd.DataFrame({"item": ITEMS, "a": 1.0, "d": 0.0})
    key = jax.random.PRNGKey(0)
    with pytest.raises(SpecificationError, match="pass dependence="):
        simulate_responses(_spec("frank"), n_obs=5, key=key, parameters=bank)
    with pytest.raises(SpecificationError, match="every testlet exactly"):
        simulate_responses(
            _spec("frank"), n_obs=5, key=key, parameters=bank, dependence={"t1": 2.0}
        )
    with pytest.raises(SpecificationError, match="outside the bounds"):
        simulate_responses(
            _spec("frank"),
            n_obs=5,
            key=key,
            parameters=bank,
            dependence={"t1": 2.0, "t2": -1.0},
        )
    with pytest.raises(SpecificationError, match="must be a number"):
        simulate_responses(
            _spec("frank"),
            n_obs=5,
            key=key,
            parameters=bank,
            dependence={"t1": 2.0, "t2": "x"},  # type: ignore[dict-item]
        )
    with pytest.raises(SpecificationError, match="has none"):
        simulate_responses(
            Model.uniform(TwoPL(), items=ITEMS),
            n_obs=5,
            key=key,
            parameters=bank,
            dependence={"t1": 2.0},
        )
    sim = simulate_responses(
        _spec("frank"), n_obs=5, key=key, parameters=bank, dependence={"t1": 2.0, "t2": 0.5}
    )
    assert sim.responses.shape == (5, len(ITEMS))
