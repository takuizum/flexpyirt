"""Testlet copulas in correlated-factor models (DESIGN.md §40.3, §40.4, V83).

``Model.with_factors().with_copula()`` checked against the row-by-row likelihood of
``tests/_copula_direct.py`` on the full product grid, Fisher's identity, central differences of
the gradient, a parameter-recovery fit, scores and information; and the pattern
log-likelihoods of factor, bifactor and two-tier models with testlets against an R
implementation (V83).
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
    FitResult,
    Model,
    Quadrature,
    TwoPL,
    _core,
    fit,
)
from flexpyirt._compile import LATENT_ITEM, compile_problem, prepare
from flexpyirt.information import test_information
from flexpyirt.items import ItemModel
from tests._copula_combinations import (
    ITEMS,
    _central_difference_se,
    _check_information_matrix,
    _compile,
    _em_is_monotone,
    _fisher_identity,
    _multidimensional_direct,
    _mvn_weights,
    _values,
)
from tests._copula_direct import (
    logistic_probs,
    simulate_frank,
    sub_pattern_probability,
)
from tests._reference import REFERENCE_DIR, check_reference_meta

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


@pytest.mark.slow
def test_information_matrix_of_the_factor_fit() -> None:
    _check_information_matrix(_factor_fit(), 2)
