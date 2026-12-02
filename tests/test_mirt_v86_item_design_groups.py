"""V86: item designs with multiple groups and factors against TAM (VALIDATION.md V86, §39).

Reference values come from ``validation/r/v86_item_design_groups_reference.R`` (#184):

- ``groups``: a Rasch LLTM in two groups, each N(mu_g, s_g^2) (``tam.mml(A = , group = )``);
- ``groups_2pl``: a 2PL with free slopes and designed intercepts, both common to two groups, the
  first N(mu1, 1) (``tam.mml.2pl(A = , group = , irtmodel = "2PL")``);
- ``twodim``: a between-item two-dimensional Rasch LLTM with free means and a free covariance
  matrix (``tam.mml(A = , Q = )``).

Every latent mean is free and the designs have no intercept column: TAM's covariance update is
not the maximum-likelihood one when a mean is fixed (VALIDATION.md V86).

The design coefficients, slopes, latent means and (co)variances and the log-likelihood are
compared with TAM. As in V67, TAM's ``se.xsi`` are not the inverse observed information, so the
standard errors are checked against a central-difference Hessian of the marginal log-likelihood
in the design parameterization.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from flexpyirt import BAEM, FitResult, Model, Normal, Quadrature, Rasch, TwoPL, fit
from flexpyirt._compile import compile_problem, prepare
from flexpyirt._core import marginal_loglik
from flexpyirt.item_design import _design_matrix
from tests._reference import check_reference_meta

# Reference comparison: nightly and release-PR CI only (CONTRIBUTING.md, "Tests").
pytestmark = pytest.mark.slow

REFERENCE = Path(__file__).parent / "reference" / "v86_item_design_groups.json"
QUAD_1D = Quadrature.equispaced(81, bounds=(-8, 8))
QUAD_2D = Quadrature.equispaced(41, bounds=(-8, 8))
CASES = ["groups", "groups_2pl", "twodim"]
TOL_PARAM = 1e-6
TOL_LOGLIK = 1e-6
# TAM's reported log-likelihood of tam.mml.2pl with groups is 1.5e-6 below the likelihood at its
# own estimates (test_loglik_at_tam_estimates_is_the_maximum), so its deviance is checked at 1e-5.
TOL_LOGLIK_TAM_2PL = 1e-5
# TAM's 2PL stops with its latent moments still moving by about 1e-6 (TAM latches its variance
# convergence flag once), while flexpyirt's likelihood at TAM's estimates equals its maximum; the
# slopes and latent moments of that case are checked at 1e-5.
TOL_PARAM_TAM_2PL = 1e-5
TOL_AT_TAM = 1e-7
TOL_SE_REL = 1e-4


@cache
def _raw() -> dict[str, Any]:
    raw = dict(json.loads(REFERENCE.read_text()))
    check_reference_meta(raw["meta"], require_grid_check=True)
    return raw


def _spec(
    name: str,
) -> tuple[Model, pd.DataFrame, np.ndarray | None, Quadrature, pd.DataFrame | None]:
    case = _raw()["cases"][name]
    items = case["items"]
    design = pd.DataFrame(
        [row["values"] for row in case["design"]],
        index=pd.MultiIndex.from_tuples([(row["item"], row["param"]) for row in case["design"]]),
        columns=case["features"],
    )
    data = pd.DataFrame(np.asarray(case["responses"], dtype=float), columns=items)
    if name == "twodim":
        dims = np.asarray(case["dims"])
        factors = {f"f{k}": [i for i, d in zip(items, dims, strict=True) if d == k] for k in (1, 2)}
        spec = Model.uniform(Rasch(), items=items).with_factors(factors).with_item_design(design)
        # Free factor means (only through the parameter table for several factors).
        table = spec.parameter_table(data)
        means = table["param"].isin(["mean_1", "mean_2"]).to_numpy()
        table.loc[means, "free"] = True
        table.loc[means, "free_id"] = [int(table["free_id"].max()) + 1 + k for k in range(2)]
        return spec, data, None, QUAD_2D, table
    item_model = Rasch() if name == "groups" else TwoPL()
    first = Normal.free() if name == "groups" else Normal(free_mean=True)
    spec = (
        Model.uniform(item_model, items=items)
        .with_groups(g1=first, g2=Normal.free())
        .equal_across_groups(items=None)
    )
    group = np.where(np.asarray(case["group"]) == 1, "g1", "g2")
    return spec.with_item_design(design), data, group, QUAD_1D, None


@cache
def _fit(name: str) -> FitResult:
    spec, data, group, quad, table = _spec(name)
    method = BAEM(tol=1e-10, max_iter=50000)
    return fit(spec, data, group=group, quadrature=quad, method=method, table=table)


def _latent(res: FitResult, param: str, group: str | None = None) -> float:
    rows = res.parameters[res.parameters["item"] == "__latent__"]
    if group is not None:
        rows = rows[rows["group"] == group]
    return float(rows.loc[rows["param"] == param, "estimate"].iloc[0])


@pytest.mark.parametrize("name", CASES)
def test_estimates_match_tam(name: str) -> None:
    case = _raw()["cases"][name]
    res = _fit(name)
    assert res.converged
    tol = TOL_LOGLIK_TAM_2PL if name == "groups_2pl" else TOL_LOGLIK
    assert res.loglik == pytest.approx(case["loglik"], abs=tol)
    tol_moment = TOL_PARAM_TAM_2PL if name == "groups_2pl" else TOL_PARAM
    design = res.item_design
    assert design is not None
    np.testing.assert_allclose(design["estimate"], case["beta"], atol=TOL_PARAM)
    if name == "twodim":
        cov = np.asarray(case["covariance"])
        assert _latent(res, "mean_1") == pytest.approx(case["means"][0], abs=tol_moment)
        assert _latent(res, "mean_2") == pytest.approx(case["means"][1], abs=tol_moment)
        assert _latent(res, "var_1") == pytest.approx(cov[0, 0], abs=tol_moment)
        assert _latent(res, "var_2") == pytest.approx(cov[1, 1], abs=tol_moment)
        cor = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
        assert _latent(res, "cor_12") == pytest.approx(cor, abs=tol_moment)
    else:
        for g, want in zip(("g1", "g2"), case["means"], strict=True):
            assert _latent(res, "mean", g) == pytest.approx(want, abs=tol_moment)
        for g, want in zip(("g1", "g2"), case["variances"], strict=True):
            assert _latent(res, "var", g) == pytest.approx(want, abs=tol_moment)
    params = res.parameters
    if name == "groups_2pl":
        for g in ("g1", "g2"):
            slopes = params.loc[(params["param"] == "a") & (params["group"] == g), "estimate"]
            np.testing.assert_allclose(slopes, case["slopes"], atol=tol_moment)
    # Every structured parameter is a derived row equal to q' beta, in every group.
    for row in case["design"]:
        rows = params[(params["item"] == row["item"]) & (params["param"] == row["param"])]
        assert not rows["free"].any()
        np.testing.assert_allclose(
            rows["estimate"], float(np.dot(row["values"], design["estimate"])), atol=1e-12
        )


def _loglik_function(name: str) -> Callable[[np.ndarray], float]:
    """The marginal log-likelihood of case ``name`` in the design parameterization."""
    spec, data, group, quad, table = _spec(name)
    prep = prepare(spec, data, group=group, item_names=None, table=table)
    comp = compile_problem(spec, prep.y, prep.group, prep.table, quad)
    design, _, _, _ = _design_matrix(spec, prep.table, int(comp.eta0.shape[0]))

    jitted = jax.jit(lambda e: marginal_loglik(comp.problem, jnp.asarray(design) @ e))

    def loglik(e: np.ndarray) -> float:
        return float(jitted(jnp.asarray(e)))

    return loglik


def _tam_eta(name: str) -> np.ndarray:
    """TAM's estimates in flexpyirt's design parameterization (free rows in eta order, beta)."""
    case = _raw()["cases"][name]
    res = _fit(name)
    free = res.parameters[res.parameters["free"]].sort_values("free_id")
    free = free.drop_duplicates("free_id")
    groups = {"g1": 0, "g2": 1}
    values = []
    for group, item, param in zip(free["group"], free["item"], free["param"], strict=True):
        if item != "__latent__":
            assert param == "a"
            values.append(case["slopes"][case["items"].index(item)])
        elif param == "mean":
            values.append(case["means"][groups[group]])
        elif param == "var":
            values.append(case["variances"][groups[group]])
        elif param.startswith("mean_"):
            values.append(case["means"][int(param[-1]) - 1])
        else:
            cov = np.asarray(case["covariance"])
            if param.startswith("var_"):
                values.append(cov[int(param[-1]) - 1, int(param[-1]) - 1])
            else:
                values.append(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]))
    return np.concatenate([values, case["beta"]])


@pytest.mark.parametrize("name", CASES)
def test_loglik_at_tam_estimates_is_the_maximum(name: str) -> None:
    """flexpyirt's log-likelihood at TAM's estimates equals its maximum: the same optimum."""
    res = _fit(name)
    assert _loglik_function(name)(_tam_eta(name)) == pytest.approx(res.loglik, abs=TOL_AT_TAM)


@pytest.mark.parametrize("name", CASES)
def test_standard_errors_equal_finite_difference_hessian(name: str) -> None:
    res = _fit(name)
    assert res.item_design is not None
    eta = np.concatenate([res._eta, res.item_design["estimate"].to_numpy()])
    loglik = _loglik_function(name)

    n = eta.shape[0]
    hess = np.zeros((n, n))
    step = 1e-4
    for i in range(n):
        for j in range(i, n):

            def at(u: float, v: float, i: int = i, j: int = j) -> float:
                e = eta.copy()
                e[i] += u
                e[j] += v
                return loglik(e)

            value = (at(step, step) - at(step, -step) - at(-step, step) + at(-step, -step)) / (
                4 * step * step
            )
            hess[i, j] = hess[j, i] = value
    want = np.sqrt(np.diag(np.linalg.inv(-hess)))
    k = len(res.item_design)
    np.testing.assert_allclose(res.item_design["se"], want[-k:], rtol=TOL_SE_REL)
    assert res.vcov is not None
    np.testing.assert_allclose(np.sqrt(np.diag(res.vcov)), want[:-k], rtol=TOL_SE_REL)


@pytest.mark.parametrize("name", ["groups", "twodim"])
def test_json_round_trip(name: str) -> None:
    res = _fit(name)
    loaded = FitResult.from_json(res.to_json())
    pd.testing.assert_frame_equal(loaded.parameters, res.parameters, check_exact=True)
    assert loaded.item_design is not None and res.item_design is not None
    pd.testing.assert_frame_equal(loaded.item_design, res.item_design, check_exact=True)
