"""V63: equated-score SEs and chain linking against equateIRT (VALIDATION.md V63, #180).

Reference values come from ``validation/r/v63_equating_se_reference.R``: equateIRT's ``est2pl``
forms test1-test3 (2PL, separate calibrations, estimates and covariance matrices), direct
Haebara and Stocking–Lord links on a 30-point Gauss–Hermite grid (``direc()``), the chain
test1 -> test2 -> test3 (``chainec()``) and ``score(..., se = TRUE)`` for true-score and
observed-score equating. flexpyirt fits are fixed at those estimates and covariance matrices.

equateIRT's link ``test1.test2`` puts form 1 on form 2's scale and its ``score()`` converts the
scores of form 2 into form 1's, so the flexpyirt counterpart is
``irt_equate(test2, test1, link=link(test1, test2).inverse())`` (DESIGN.md §35).
"""

from __future__ import annotations

import dataclasses
import json
import warnings
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from flexpyirt import (
    BAEM,
    FitResult,
    LinkResult,
    Model,
    Quadrature,
    TwoPL,
    fit,
    irt_equate,
    link,
    link_chain,
)
from flexpyirt.linking import LinkMethod
from tests._reference import check_reference_meta

REFERENCE = Path(__file__).parent / "reference" / "v63_equating_se.json"
FORMS = ("test1", "test2", "test3")
METHODS: dict[str, LinkMethod] = {"haebara": "haebara", "stocking_lord": "stocking_lord"}
# nlminb (equateIRT) against Newton to 1e-12 (flexpyirt): constants and their covariance.
TOL_CONSTANT = 1e-7
TOL_VCOV_REL = 1e-6
TOL_EQUATED = 1e-6
TOL_SE_REL = 1e-6
TOL_SE_ABS = 1e-12


@cache
def _reference() -> dict[str, Any]:
    raw = dict(json.loads(REFERENCE.read_text()))
    check_reference_meta(raw["meta"])
    return raw


@cache
def _fit(name: str) -> FitResult:
    """A 2PL fit of ``name`` with its estimates and covariance replaced by est2pl's."""
    form = _reference()["forms"][name]
    items = list(form["items"])
    a = np.asarray(form["a"], dtype=float)
    d = np.asarray(form["d"], dtype=float)
    vcov = np.asarray(form["vcov"], dtype=float)  # order (d_1..d_J, a_1..a_J)
    rng = np.random.default_rng(63)
    theta = rng.normal(size=500)
    p = 1 / (1 + np.exp(-(np.outer(theta, a) + d)))
    data = pd.DataFrame((rng.random(p.shape) < p).astype(float), columns=items)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = fit(
            Model.uniform(TwoPL(), items=items),
            data,
            quadrature=Quadrature.equispaced(61, bounds=(-6, 6)),
            method=BAEM(tol=1e-3),
            se=None,
        )
    params = res.parameters.copy()
    eta = np.zeros_like(res._eta)
    order = np.zeros(eta.shape[0], dtype=int)
    n_items = len(items)
    for k, item in enumerate(items):
        for param, value, position in (("a", a[k], n_items + k), ("d", d[k], k)):
            rows = (params["item"] == item) & (params["param"] == param)
            fid = int(params.loc[rows, "free_id"].iloc[0])
            eta[fid] = value
            order[fid] = position
            params.loc[rows, "estimate"] = value
    cov = vcov[np.ix_(order, order)]
    free = params["free_id"].to_numpy()
    params["se"] = np.where(free >= 0, np.sqrt(np.diag(cov))[np.maximum(free, 0)], np.nan)
    return dataclasses.replace(res, _eta=eta, vcov=cov, parameters=params)


@cache
def _links(key: str) -> tuple[LinkResult, LinkResult, LinkResult]:
    ref = _reference()
    nodes = np.asarray(ref["link_nodes"], dtype=float)
    weights = np.asarray(ref["link_weights"], dtype=float)
    l12 = link(
        _fit("test1"), _fit("test2"), method=METHODS[key], nodes=nodes, weights=weights, tol=1e-12
    )
    l23 = link(
        _fit("test2"), _fit("test3"), method=METHODS[key], nodes=nodes, weights=weights, tol=1e-12
    )
    return l12, l23, link_chain([l12, l23])


@pytest.mark.parametrize("key", list(METHODS))
@pytest.mark.parametrize(("name", "index"), [("link12", 0), ("link23", 1), ("chain13", 2)])
def test_link_constants_and_covariance(key: str, name: str, index: int) -> None:
    want = _reference()["cases"][key][name]
    got = _links(key)[index]
    assert pytest.approx(want["A"], abs=TOL_CONSTANT) == got.A
    assert pytest.approx(want["B"], abs=TOL_CONSTANT) == got.B
    assert got.vcov is not None
    np.testing.assert_allclose(got.vcov, np.asarray(want["vcov"]), rtol=TOL_VCOV_REL)


@pytest.mark.parametrize("key", list(METHODS))
@pytest.mark.parametrize("method", ["tse", "ose"])
@pytest.mark.parametrize("path", ["12", "13"])
def test_equated_scores_and_standard_errors(key: str, method: str, path: str) -> None:
    want = _reference()["cases"][key][f"{method}{path}"]
    l12, _, chain = _links(key)
    new, lk = ("test2", l12.inverse()) if path == "12" else ("test3", chain.inverse())
    kwargs: dict[str, Any] = {"method": "true_score"}
    if method == "ose":
        kwargs = {
            "method": "observed_score",
            "population": "synthetic",
            "synthetic_weight": float(_reference()["synthetic_weight"]),
        }
    table = irt_equate(_fit(new), _fit("test1"), link=lk, se=True, **kwargs).table
    table = table.set_index("score")
    scores = np.asarray(want["score"], dtype=int)
    np.testing.assert_allclose(
        table.loc[scores, "equated"], np.asarray(want["equated"]), atol=TOL_EQUATED
    )
    np.testing.assert_allclose(
        table.loc[scores, "equated_se"],
        np.asarray(want["se"]),
        rtol=TOL_SE_REL,
        atol=TOL_SE_ABS,
    )
    if method == "tse":
        # equateIRT reports theta on the new form's own scale; flexpyirt on the old form's. At
        # the maximum score flexpyirt has +inf (beyond the curve's range) where equateIRT's
        # Newton stops at a large finite value.
        theta = table.loc[scores, "theta"].to_numpy()
        inside = np.isfinite(theta)
        own = (theta[inside] - lk.B) / lk.A
        np.testing.assert_allclose(own, np.asarray(want["theta"])[inside], atol=TOL_EQUATED)
        assert np.all(np.asarray(want["theta"])[~inside] > 20.0)
