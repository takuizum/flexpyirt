"""V69b: latent regression with multiple groups (VALIDATION.md V69, DESIGN.md §34.11, #179).

Reference values come from ``validation/r/v69_latent_regression_groups_reference.R``: two groups
of 1000, a 2PL with 10 items equal across groups, covariates ``x1`` (normal) and ``x2``
(binary), 5% missing responses, 101 points on [-10, 10]. mirt's ``multipleGroup()`` does not take
a latent regression, so:

- ``shared`` (B's intercept free, both residual variances 1, shared coefficients) equals the
  single-group ``mirt(covdata =, formula = ~ gB + x1 + x2)`` with the group dummy ``gB``;
- ``by_group`` (group-specific coefficients) equals ``formula = ~ gB * (x1 + x2)``;
- ``free_var`` (``by_group`` with B's residual variance free) has no single-group mirt form; its
  reference is the maximizer of an R implementation of the marginal log-likelihood, which the R
  script first checks against mirt's log-likelihood (within 2e-12).

As in V62, the SEs are checked against a central-difference Hessian of the log-likelihood, and
the log-likelihood function itself against the reference at perturbed parameters.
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

from flexpyirt import BAEM, FitResult, Model, Normal, Quadrature, TwoPL, fit
from flexpyirt._compile import LATENT_ITEM, compile_problem, prepare
from flexpyirt._core import CompiledProblem, marginal_loglik
from tests._reference import check_reference_meta

# Reference comparison: nightly and release-PR CI only (CONTRIBUTING.md, "Tests").
pytestmark = pytest.mark.slow

REFERENCE = Path(__file__).parent / "reference" / "v69_latent_regression_groups.json"
QUAD = Quadrature.equispaced(101, bounds=(-10, 10))
CASES = ("shared", "by_group", "free_var")
COVARIATES = ("x1", "x2")
TOL_LOGLIK_REL = 1e-8
TOL_PARAM = 1e-4
TOL_LOGLIK_PERTURBED = 1e-6
TOL_SE_FD_REL = 1e-4
TOL_EAP = 1e-5
TOL_MAP = 1e-4


@cache
def _raw() -> dict[str, Any]:
    raw = dict(json.loads(REFERENCE.read_text()))
    check_reference_meta(raw["meta"], require_grid_check=True)
    assert raw["meta"]["r_function_vs_mirt_max_abs"] < 1e-8
    for name in ("shared", "by_group"):
        assert raw[name]["meta"]["converged"] is True
        assert raw[name]["meta"]["grid_check"] == raw["meta"]["theta_lim"]
    assert raw["free_var"]["meta"]["max_abs_gradient"] < 1e-7
    return raw


def _data() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    raw = _raw()
    rows = [[np.nan if v is None else v for v in row] for row in raw["responses"]]
    y = pd.DataFrame(np.asarray(rows, dtype=float), columns=raw["items"])
    return y, np.asarray(raw["group"]), pd.DataFrame(raw["covdata"])[list(COVARIATES)]


def _spec(name: str) -> Model:
    focal = Normal.free() if name == "free_var" else Normal(free_mean=True)
    return (
        Model.uniform(TwoPL(), items=_raw()["items"])
        .with_groups(A=Normal.standard(), B=focal)
        .equal_across_groups(items=None)
        .with_latent_regression(COVARIATES)
    )


@cache
def _table(name: str) -> pd.DataFrame:
    y, group, _ = _data()
    table = _spec(name).parameter_table(y, group=group)
    if name != "shared":
        # Group-specific coefficients: B's beta rows get their own free_id (DESIGN.md §34.11).
        is_b_beta = (
            (table["group"] == "B")
            & (table["item"] == LATENT_ITEM)
            & table["param"].str.startswith("beta_")
        )
        table.loc[is_b_beta, "free_id"] = -1
    return table


@cache
def _fit(name: str) -> FitResult:
    y, group, cov = _data()
    return fit(
        _spec(name),
        y,
        group=group,
        covariates=cov,
        table=_table(name),
        method=BAEM(tol=1e-9, max_iter=20000),
        quadrature=QUAD,
        se="oakes",
    )


@cache
def _problem(name: str) -> tuple[CompiledProblem, pd.DataFrame]:
    y, group, cov = _data()
    spec = _spec(name)
    prep = prepare(spec, y, group=group, item_names=None, table=_table(name), covariates=cov)
    comp = compile_problem(spec, prep.y, prep.group, prep.table, QUAD, covariates=prep.covariates)
    return comp.problem, prep.table


def _reference_value(name: str, values: list[float], group: str, item: str, param: str) -> float:
    """The reference value of one flexpyirt parameter-table row."""
    raw = _raw()
    if name == "free_var":
        label = f"{group}.{param}" if item == LATENT_ITEM else f"{item}.{param}"
        return float(values[raw["free_var"]["names"].index(label)])
    est = raw[name]["estimated"]
    lookup = dict(zip(zip(est["item"], est["name"], strict=True), values, strict=True))
    if item != LATENT_ITEM:
        return float(lookup[(item, {"a": "a1"}.get(param, param))])
    if param == "mean":
        return float(lookup[("BETA", "F1_gB")])
    cov = param.removeprefix("beta_")
    out = float(lookup[("BETA", f"F1_{cov}")])
    if name == "by_group" and group == "B":
        out += float(lookup[("BETA", f"F1_gB:{cov}")])
    return out


def _eta_from_reference(name: str, values: list[float]) -> np.ndarray:
    """flexpyirt's free-parameter vector from the reference's estimated values."""
    _, table = _problem(name)
    free = table[table["free"]]
    eta = np.full(int(free["free_id"].max()) + 1, np.nan)
    for group, item, param, fid in zip(
        free["group"], free["item"], free["param"], free["free_id"], strict=True
    ):
        value = _reference_value(name, values, group, item, param)
        if not np.isnan(eta[fid]):
            assert eta[fid] == pytest.approx(value)
        eta[fid] = value
    assert not np.any(np.isnan(eta))
    return eta


def _estimated(name: str) -> list[float]:
    case = _raw()[name]
    return list(case["estimate"] if name == "free_var" else case["estimated"]["value"])


def test_table_shares_coefficients_by_default() -> None:
    table = _table("shared")
    beta = table[(table["item"] == LATENT_ITEM) & table["param"].str.startswith("beta_")]
    assert beta.groupby("param")["free_id"].nunique().eq(1).all()
    by_group = _problem("by_group")[1]
    beta = by_group[(by_group["item"] == LATENT_ITEM) & by_group["param"].str.startswith("beta_")]
    assert beta.groupby("param")["free_id"].nunique().eq(2).all()


@pytest.mark.parametrize("name", CASES)
def test_loglik(name: str) -> None:
    res = _fit(name)
    assert res.converged
    assert res.loglik == pytest.approx(_raw()[name]["loglik"], rel=TOL_LOGLIK_REL)


@pytest.mark.parametrize("name", CASES)
def test_estimates(name: str) -> None:
    expected = _eta_from_reference(name, _estimated(name))
    np.testing.assert_allclose(_fit(name)._eta, expected, atol=TOL_PARAM)


@pytest.mark.parametrize("name", CASES)
def test_loglik_function_matches_reference_around_the_estimates(name: str) -> None:
    prob, _ = _problem(name)
    for point in _raw()[name]["perturbed"]:
        eta = jnp.asarray(_eta_from_reference(name, point["values"]))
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
    se_fd = np.sqrt(np.diag(np.linalg.inv(-0.5 * (hessian + hessian.T))))
    res = _fit(name)
    free = res.parameters[res.parameters["free"]].drop_duplicates("free_id")
    se = np.empty(eta.shape[0])
    se[free["free_id"].to_numpy()] = free["se"].to_numpy()
    np.testing.assert_allclose(se, se_fd, rtol=TOL_SE_FD_REL)


@pytest.mark.parametrize(
    ("name", "method"),
    [
        ("shared", "EAP"),
        ("shared", "MAP"),
        ("by_group", "EAP"),
        ("by_group", "MAP"),
        ("free_var", "EAP"),
    ],
)
def test_scores(name: str, method: str) -> None:
    y, group, cov = _data()
    ref = _raw()[name][method.lower()]
    scores = _fit(name).score(y, group=group, covariates=cov, method=method)  # type: ignore[arg-type]
    tol = TOL_EAP if method == "EAP" else TOL_MAP
    np.testing.assert_allclose(scores["theta"], ref["theta"], atol=tol)
    np.testing.assert_allclose(scores["se"], ref["se"], atol=tol)
