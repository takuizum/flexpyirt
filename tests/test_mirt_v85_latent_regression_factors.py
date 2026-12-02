"""V85: latent regression with two correlated factors against R mirt (VALIDATION.md V85, #179).

Reference values come from ``validation/r/v85_latent_regression_factors_reference.R``: a
confirmatory 2PL with two correlated factors (items 1-5 on F1, 6-10 on F2), N = 1000, a normal
and a binary covariate on both factors, 5% missing responses, 31 points per factor on [-6, 6]
(DESIGN.md §34.12).

As in V62, mirt's latent-regression standard errors are not used. flexpyirt reproduces mirt's
log-likelihood at parameter vectors around the estimates, and its SEs equal those from a
finite-difference Hessian of that function.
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

from flexpyirt import BAEM, FitResult, Model, Quadrature, TwoPL, fit
from flexpyirt._compile import LATENT_ITEM, compile_problem, prepare
from flexpyirt._core import CompiledProblem, marginal_loglik
from tests._reference import check_reference_meta

# mirt reference comparison: nightly and release-PR CI only (CONTRIBUTING.md, "Tests").
pytestmark = pytest.mark.slow

REFERENCE = Path(__file__).parent / "reference" / "v85_latent_regression_factors.json"
QUAD = Quadrature.equispaced(31, bounds=(-6, 6))
TOL_LOGLIK_REL = 1e-8
TOL_PARAM = 1e-4
TOL_LOGLIK_PERTURBED = 1e-6
TOL_SE_FD_REL = 1e-4
TOL_EAP = 1e-5
TOL_MAP = 1e-4
FACTORS = ("F1", "F2")


@cache
def _raw() -> dict[str, Any]:
    raw = dict(json.loads(REFERENCE.read_text()))
    check_reference_meta(raw["meta"], require_grid_check=True)
    assert raw["meta"]["converged"] is True
    return raw


def _data() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = _raw()
    rows = [[np.nan if v is None else v for v in row] for row in raw["responses"]]
    y = pd.DataFrame(np.asarray(rows, dtype=float), columns=raw["items"])
    return y, pd.DataFrame(raw["covdata"])[raw["covariates"]]


def _spec() -> Model:
    raw = _raw()
    return (
        Model.uniform(TwoPL(), items=raw["items"])
        .with_factors({f: raw["factors"][f] for f in FACTORS}, correlated=True)
        .with_latent_regression(raw["covariates"])
    )


@cache
def _fit() -> FitResult:
    y, cov = _data()
    return fit(
        _spec(),
        y,
        covariates=cov,
        method=BAEM(tol=1e-9, max_iter=20000),
        quadrature=QUAD,
        se="oakes",
    )


@cache
def _problem() -> tuple[CompiledProblem, pd.DataFrame]:
    y, cov = _data()
    spec = _spec()
    prep = prepare(spec, y, group=None, item_names=None, table=None, covariates=cov)
    comp = compile_problem(spec, prep.y, prep.group, prep.table, QUAD, covariates=prep.covariates)
    return comp.problem, prep.table


def _mirt_key(item: str, param: str) -> tuple[str, str]:
    """Return mirt's ``(item, name)`` of a flexpyirt parameter-table row."""
    if item == LATENT_ITEM:
        if param.startswith("beta_"):
            covariate, factor = param.removeprefix("beta_").rsplit("_", 1)
            return "BETA", f"F{factor}_{covariate}"
        if param == "cor_12":
            return "GROUP", "COV_21"
        raise KeyError(param)
    return item, param


def _eta_from_mirt(values: list[float]) -> np.ndarray:
    """flexpyirt's free-parameter vector from mirt's estimated parameters ``values``."""
    est = _raw()["estimated"]
    lookup = dict(zip(zip(est["item"], est["name"], strict=True), values, strict=True))
    _, table = _problem()
    free = table[table["free"]]
    eta = np.zeros(int(free["free_id"].max()) + 1)
    for item, param, fid in zip(free["item"], free["param"], free["free_id"], strict=True):
        eta[fid] = lookup[_mirt_key(item, param)]
    assert len(free) == len(values)
    return eta


def test_loglik() -> None:
    res = _fit()
    assert res.converged
    assert res.loglik == pytest.approx(_raw()["loglik"], rel=TOL_LOGLIK_REL)


def test_estimates() -> None:
    raw = _raw()
    est = _eta_from_mirt(raw["estimated"]["value"])
    np.testing.assert_allclose(_fit()._eta, est, atol=TOL_PARAM)
    lat = _fit().latent.iloc[0]
    for m, factor in enumerate(FACTORS, start=1):
        for cov in raw["covariates"]:
            assert lat[f"beta_{cov}_{m}"] == pytest.approx(raw["beta"][factor][cov], abs=TOL_PARAM)
    assert lat["cor_12"] == pytest.approx(raw["cor"], abs=TOL_PARAM)


def test_loglik_function_matches_mirt_around_the_estimates() -> None:
    prob, _ = _problem()
    for point in _raw()["perturbed"]:
        eta = jnp.asarray(_eta_from_mirt(point["values"]))
        assert float(marginal_loglik(prob, eta)) == pytest.approx(
            point["loglik"], abs=TOL_LOGLIK_PERTURBED
        )


def test_standard_errors_equal_finite_difference_hessian() -> None:
    prob, _ = _problem()
    eta = jnp.asarray(_fit()._eta)
    grad = jax.jit(jax.grad(lambda e: marginal_loglik(prob, e)))
    step = 1e-5
    columns = []
    for k in range(eta.shape[0]):
        unit = jnp.zeros_like(eta).at[k].set(step)
        columns.append((np.asarray(grad(eta + unit)) - np.asarray(grad(eta - unit))) / (2 * step))
    hessian = np.column_stack(columns)
    vcov = np.linalg.inv(-0.5 * (hessian + hessian.T))
    se_fd = np.sqrt(np.diag(vcov))
    res = _fit()
    free = res.parameters[res.parameters["free"]].drop_duplicates("free_id")
    se = np.empty(eta.shape[0])
    se[free["free_id"].to_numpy()] = free["se"].to_numpy()
    np.testing.assert_allclose(se, se_fd, rtol=TOL_SE_FD_REL)


@pytest.mark.parametrize("method", ["EAP", "MAP"])
def test_scores(method: str) -> None:
    y, cov = _data()
    ref = _raw()[method.lower()]
    scores = _fit().score(y, covariates=cov, method=method)  # type: ignore[arg-type]
    tol = TOL_EAP if method == "EAP" else TOL_MAP
    theta = scores[[f"theta_{f}" for f in FACTORS]].to_numpy()
    se = scores[[f"se_{f}" for f in FACTORS]].to_numpy()
    np.testing.assert_allclose(theta, np.asarray(ref["theta"]), atol=tol)
    np.testing.assert_allclose(se, np.asarray(ref["se"]), atol=tol)
