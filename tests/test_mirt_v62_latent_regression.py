"""V62: latent regression against R mirt ``mirt(covdata =, formula =)`` (VALIDATION.md V62, #179).

Reference values come from ``validation/r/v62_latent_regression_reference.R``: a 2PL with a
continuous and a binary covariate and 5% missing responses, a 4-category GRM with two continuous
covariates, and a Rasch model with a free residual variance, all with 101 points on [-10, 10]
(DESIGN.md §34).

The standard errors are checked through the log-likelihood function: flexpyirt reproduces mirt's
log-likelihood at parameter vectors around the estimates, and its SEs equal those from a
finite-difference Hessian of that function. The SEs of the coefficients are also compared with
mirt's ``SE.type = "Richardson"`` (wrong up to mirt 1.48.5) and ``"Oakes"`` (too small up to
1.48.7; still 6% off when the residual variance is free, so not compared for the Rasch case).
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from flexpyirt import BAEM, GRM, FitResult, Model, Quadrature, Rasch, TwoPL, fit
from flexpyirt._compile import LATENT_ITEM, compile_problem, prepare
from flexpyirt._core import CompiledProblem, marginal_loglik
from flexpyirt.items import ItemModel
from tests._reference import check_reference_meta

# mirt reference comparison: nightly and release-PR CI only (CONTRIBUTING.md, "Tests").
pytestmark = pytest.mark.slow

REFERENCE = Path(__file__).parent / "reference" / "v62_latent_regression.json"
QUAD = Quadrature.equispaced(101, bounds=(-10, 10))
CASES = ("2pl", "grm", "rasch")
TOL_LOGLIK_REL = 1e-8
TOL_PARAM = 1e-4
TOL_LOGLIK_PERTURBED = 1e-6
TOL_SE_FD_REL = 1e-4
TOL_SE_MIRT_REL = 1e-6  # measured 3.4e-8 (Richardson)
TOL_EAP = 1e-5
TOL_MAP = 1e-4
_ITEM_MODELS: dict[str, ItemModel] = {
    "2PL": TwoPL(),
    "graded": GRM(n_categories=4),
    "Rasch": Rasch(),
}


@cache
def _raw() -> dict[str, Any]:
    raw = dict(json.loads(REFERENCE.read_text()))
    check_reference_meta(raw["meta"], require_grid_check=True)
    for case in raw["cases"].values():
        assert case["meta"]["converged"] is True
        assert case["meta"]["grid_check"] == raw["meta"]["theta_lim"]
    return raw


def _case(name: str) -> dict[str, Any]:
    return dict(_raw()["cases"][name])


def _data(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    case = _case(name)
    rows = [[np.nan if v is None else v for v in row] for row in case["responses"]]
    y = pd.DataFrame(np.asarray(rows, dtype=float), columns=case["items"])
    return y, pd.DataFrame(case["covdata"])[case["covariates"]]


def _spec(name: str) -> Model:
    case = _case(name)
    item_model = _ITEM_MODELS[case["itemtype"]]
    return Model.uniform(item_model, items=case["items"]).with_latent_regression(case["covariates"])


@cache
def _fit(name: str) -> FitResult:
    y, cov = _data(name)
    return fit(
        _spec(name),
        y,
        covariates=cov,
        method=BAEM(tol=1e-9, max_iter=20000),
        quadrature=QUAD,
        se="oakes",
    )


@cache
def _problem(name: str) -> tuple[CompiledProblem, pd.DataFrame]:
    y, cov = _data(name)
    spec = _spec(name)
    prep = prepare(spec, y, group=None, item_names=None, table=None, covariates=cov)
    comp = compile_problem(spec, prep.y, prep.group, prep.table, QUAD, covariates=prep.covariates)
    return comp.problem, prep.table


def _mirt_key(item: str, param: str) -> tuple[str, str]:
    """Return mirt's ``(item, name)`` of a flexpyirt parameter-table row."""
    if item == LATENT_ITEM:
        if param.startswith("beta_"):
            return "BETA", "F1_" + param.removeprefix("beta_")
        return "GROUP", {"mean": "MEAN_1", "var": "COV_11"}[param]
    return item, {"a": "a1"}.get(param, param)


def _eta_from_mirt(name: str, values: list[float]) -> np.ndarray:
    """flexpyirt's free-parameter vector from mirt's estimated parameters ``values``."""
    case = _case(name)
    est = case["estimated"]
    lookup = dict(zip(zip(est["item"], est["name"], strict=True), values, strict=True))
    _, table = _problem(name)
    free = table[table["free"]]
    eta = np.zeros(int(free["free_id"].max()) + 1)
    for item, param, fid in zip(free["item"], free["param"], free["free_id"], strict=True):
        eta[fid] = lookup[_mirt_key(item, param)]
    assert len(free) == len(values)
    return eta


@pytest.mark.parametrize("name", CASES)
def test_loglik(name: str) -> None:
    res = _fit(name)
    assert res.converged
    assert res.loglik == pytest.approx(_case(name)["loglik"], rel=TOL_LOGLIK_REL)


@pytest.mark.parametrize("name", CASES)
def test_estimates(name: str) -> None:
    case = _case(name)
    est = _eta_from_mirt(name, case["estimated"]["value"])
    np.testing.assert_allclose(_fit(name)._eta, est, atol=TOL_PARAM)
    lat = _fit(name).latent.iloc[0]
    for cov in case["covariates"]:
        assert lat[f"beta_{cov}"] == pytest.approx(case["beta"][cov], abs=TOL_PARAM)
    assert lat["var"] == pytest.approx(case["var"], abs=TOL_PARAM)


@pytest.mark.parametrize("name", CASES)
def test_loglik_function_matches_mirt_around_the_estimates(name: str) -> None:
    prob, _ = _problem(name)
    for point in _case(name)["perturbed"]:
        eta = jnp.asarray(_eta_from_mirt(name, point["values"]))
        assert float(marginal_loglik(prob, eta)) == pytest.approx(
            point["loglik"], abs=TOL_LOGLIK_PERTURBED
        )


@pytest.mark.parametrize("name", CASES)
def test_standard_errors_equal_finite_difference_hessian(name: str) -> None:
    prob, _ = _problem(name)
    eta = jnp.asarray(_fit(name)._eta)
    grad = jax.jit(jax.grad(lambda e: marginal_loglik(prob, e)))
    step = 1e-5
    columns = []
    for k in range(eta.shape[0]):
        unit = jnp.zeros_like(eta).at[k].set(step)
        columns.append((np.asarray(grad(eta + unit)) - np.asarray(grad(eta - unit))) / (2 * step))
    hessian = np.column_stack(columns)
    vcov = np.linalg.inv(-0.5 * (hessian + hessian.T))
    se_fd = np.sqrt(np.diag(vcov))
    res = _fit(name)
    free = res.parameters[res.parameters["free"]].drop_duplicates("free_id")
    se = np.empty(eta.shape[0])
    se[free["free_id"].to_numpy()] = free["se"].to_numpy()
    np.testing.assert_allclose(se, se_fd, rtol=TOL_SE_FD_REL)


@pytest.mark.parametrize(
    ("name", "se_type"),
    [*((name, "richardson") for name in CASES), ("2pl", "oakes"), ("grm", "oakes")],
)
def test_coefficient_standard_errors_match_mirt(name: str, se_type: str) -> None:
    case = _case(name)
    res = _fit(name)
    ref = case[f"mirt_beta_se_{se_type}"]
    values = list(ref.values()) if isinstance(ref, dict) else list(np.atleast_1d(ref))
    assert len(values) == len(case["covariates"])
    for covariate, value in zip(case["covariates"], values, strict=True):
        got = float(res.latent[f"beta_{covariate}_se"].iloc[0])
        assert got == pytest.approx(value, rel=TOL_SE_MIRT_REL), covariate


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("method", ["EAP", "MAP"])
def test_scores(name: str, method: str) -> None:
    y, cov = _data(name)
    ref = _case(name)[method.lower()]
    scores = _fit(name).score(y, covariates=cov, method=method)  # type: ignore[arg-type]
    tol = TOL_EAP if method == "EAP" else TOL_MAP
    np.testing.assert_allclose(scores["theta"], ref["theta"], atol=tol)
    np.testing.assert_allclose(scores["se"], ref["se"], atol=tol)
