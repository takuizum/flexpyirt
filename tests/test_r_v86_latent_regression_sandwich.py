"""V86: cross-product and sandwich SEs of latent regressions against R (VALIDATION.md V86, #179).

Reference values come from ``validation/r/v86_latent_regression_sandwich_reference.R``, an
independent R implementation of the discretized marginal log-likelihood of DESIGN.md §34.4 (no
mirt: its latent-regression SEs are unreliable and it has no weights or clusters with covariates).
The R script maximizes the (weighted) log-likelihood, takes each person's score by
``numDeriv::jacobian`` and builds ``se="crossprod"``, ``se="sandwich"`` and the cluster-robust
sandwich (DESIGN.md §34.13). Cases: two groups with shared coefficients (unweighted, and with
sampling weights and 40 clusters) and two correlated factors.
"""

from __future__ import annotations

import json
import warnings
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from flexpyirt import BAEM, FitResult, Model, Normal, Quadrature, TwoPL, fit
from flexpyirt._compile import LATENT_ITEM
from flexpyirt.errors import FlexpyirtWarning

# R reference comparison: nightly and release-PR CI only (CONTRIBUTING.md, "Tests").
pytestmark = pytest.mark.slow

REFERENCE = Path(__file__).parent / "reference" / "v86_latent_regression_sandwich.json"
ITEMS = [f"q{j}" for j in range(1, 9)]
TOL_ESTIMATE = 1e-5
TOL_SE_REL = 1e-5


@cache
def _case(name: str) -> dict[str, Any]:
    return dict(json.loads(REFERENCE.read_text())["cases"][name])


def _data(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    case = _case(name)
    y = pd.DataFrame(np.asarray(case["responses"], dtype=float), columns=ITEMS)
    return y, pd.DataFrame(case["covdata"])[["x1", "x2"]]


def _quadrature(name: str) -> Quadrature:
    case = _case(name)
    return Quadrature.equispaced(case["n_points"], bounds=tuple(case["bounds"]))


def _spec(name: str) -> Model:
    base = Model.uniform(TwoPL(), items=ITEMS)
    if name == "groups":
        base = base.with_groups(A=Normal.standard(), B=Normal(free_mean=True)).equal_across_groups(
            items=None
        )
    else:
        base = base.with_factors({"F1": ITEMS[:4], "F2": ITEMS[4:]}, correlated=True)
    return base.with_latent_regression(["x1", "x2"])


@cache
def _fit(name: str, se: str, weighted: bool = False, clustered: bool = False) -> FitResult:
    case = _case(name)
    y, cov = _data(name)
    kwargs: dict[str, Any] = {}
    if name == "groups":
        kwargs["group"] = np.asarray(case["group"])
    if weighted:
        kwargs["weights"] = np.asarray(case["weights"])
    if clustered:
        kwargs["cluster"] = np.asarray(case["cluster"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FlexpyirtWarning)  # crossprod with weights
        return fit(
            _spec(name),
            y,
            covariates=cov,
            quadrature=_quadrature(name),
            method=BAEM(tol=1e-10, max_iter=20000),
            se=se,  # type: ignore[arg-type]
            **kwargs,
        )


def _r_name(group: str, item: str, param: str) -> str:
    if item == LATENT_ITEM:
        return f"{group}.mean" if param == "mean" else param
    return f"{item}.{param}"


def _by_r_name(res: FitResult, column: str) -> dict[str, float]:
    free = res.parameters[res.parameters["free"]].drop_duplicates("free_id")
    return {
        _r_name(g, i, p): float(v)
        for g, i, p, v in zip(free["group"], free["item"], free["param"], free[column], strict=True)
    }


def _compare(res: FitResult, ref: dict[str, Any], names: list[str], se_key: str) -> None:
    est = _by_r_name(res, "estimate")
    se = _by_r_name(res, "se")
    assert sorted(est) == sorted(names)
    np.testing.assert_allclose(
        [est[n] for n in names], ref["estimate"], atol=TOL_ESTIMATE, err_msg="estimates"
    )
    np.testing.assert_allclose([se[n] for n in names], ref[se_key], rtol=TOL_SE_REL, err_msg=se_key)


@pytest.mark.parametrize("se", ["crossprod", "sandwich"])
def test_groups_unweighted(se: str) -> None:
    case = _case("groups")
    _compare(_fit("groups", se), case["unweighted"], case["names"], se)


@pytest.mark.parametrize("se", ["crossprod", "sandwich"])
def test_groups_weighted(se: str) -> None:
    case = _case("groups")
    _compare(_fit("groups", se, weighted=True), case["weighted"], case["names"], se)


def test_groups_weighted_cluster_sandwich() -> None:
    case = _case("groups")
    res = _fit("groups", "sandwich", weighted=True, clustered=True)
    _compare(res, case["weighted"], case["names"], "sandwich_cluster")


@pytest.mark.parametrize("se", ["crossprod", "sandwich"])
def test_factors(se: str) -> None:
    case = _case("factors")
    _compare(_fit("factors", se), case["unweighted"], case["names"], se)
