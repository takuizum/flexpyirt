"""V70: simultaneous linking of several forms against equateMultiple (VALIDATION.md V70, #180).

Reference values come from ``validation/r/v70_link_multiple_reference.R``: equateIRT's ``est2pl``
and ``est3pl`` (five forms each, a cycle of common items), ``equateMultiple::multiec()`` with the
methods mean-mean, mean-gmean, irf (Haebara) and trf (Stocking–Lord) on base form 1 (irf also on
base form 3), and ``score(..., se = TRUE)`` of the irf, base 1 result for the 2PL forms.
flexpyirt fits are fixed at the stored estimates and covariance matrices, converted from
equateMultiple's IRT parameterization ``(c, b, a)`` to flexpyirt's ``(a, d, g)`` with
:math:`d=-ab` by the delta method.

equateMultiple's ``score()`` for form ``t`` converts the base form's scores into form ``t``'s, so
the flexpyirt counterpart is ``irt_equate(base, form_t, link=multi.links[t].inverse())`` (as for
equateIRT's ``score()``, V63).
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
    Model,
    MultipleLinkResult,
    Quadrature,
    ThreePL,
    TwoPL,
    fit,
    irt_equate,
    link_multiple,
)
from flexpyirt.linking import MultipleLinkMethod
from tests._reference import check_reference_meta

pytestmark = pytest.mark.slow

REFERENCE = Path(__file__).parent / "reference" / "v70_link_multiple.json"
CASES: dict[str, tuple[MultipleLinkMethod, int]] = {
    "mean_mean": ("mean_mean", 0),
    "mean_geometric_mean": ("mean_geometric_mean", 0),
    "haebara": ("haebara", 0),
    "stocking_lord": ("stocking_lord", 0),
    "haebara_base3": ("haebara", 2),
}
# nlminb (equateMultiple) against Newton to 1e-12 (flexpyirt). equateMultiple's mean-mean stops
# its proportional fitting when the slope constants change by less than 1e-7 (constants off by
# up to 2.3e-7), and differentiates it numerically (numDeriv) with a stopping rule of 1e-5, so
# its covariance is off by up to 3.4e-4 of the largest entry; flexpyirt solves the equations to
# rounding and differentiates them exactly (checked by central differences in
# tests/test_link_multiple.py).
TOL_CONSTANT = {"mean_mean": 5e-7}
TOL_CONSTANT_DEFAULT = 1e-8
TOL_VCOV = {"mean_mean": 1e-3}
"""Tolerance on the covariance relative to its largest entry."""
TOL_VCOV_DEFAULT = 1e-8
TOL_EQUATED = 1e-6
TOL_SE_REL = 1e-6
TOL_SE_ABS = 1e-12


@cache
def _reference() -> dict[str, Any]:
    raw = dict(json.loads(REFERENCE.read_text()))
    check_reference_meta(raw["meta"])
    return raw


@cache
def _fit(dataset: str, name: str) -> FitResult:
    """A fit of form ``name`` with its estimates and covariance replaced by the reference's."""
    form = _reference()["datasets"][dataset]["forms"][name]
    labels = list(form["names"])
    values = dict(zip(labels, np.asarray(form["values"], dtype=float), strict=True))
    order = {label: k for k, label in enumerate(form["vcov_names"])}
    vcov_irt = np.asarray(form["vcov"], dtype=float)
    items = [label.split(".", 1)[1] for label in labels if label.startswith("Dffclt.")]
    a = np.array([values[f"Dscrmn.{i}"] for i in items])
    b = np.array([values[f"Dffclt.{i}"] for i in items])
    three = dataset == "3pl"
    g = np.array([values[f"Gussng.{i}"] for i in items]) if three else np.zeros(len(items))
    rng = np.random.default_rng(70)
    theta = rng.normal(size=600)
    p = g + (1 - g) / (1 + np.exp(-(np.outer(theta, a) - a * b)))
    data = pd.DataFrame((rng.random(p.shape) < p).astype(float), columns=items)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = fit(
            Model.uniform(ThreePL() if three else TwoPL(), items=items),
            data,
            quadrature=Quadrature.equispaced(41, bounds=(-6, 6)),
            method=BAEM(tol=1e-2, max_iter=50),
            se=None,
        )
    params = res.parameters.copy()
    n_free = res._eta.shape[0]
    eta = np.zeros(n_free)
    # Jacobian of flexpyirt's free parameters with respect to the reference's (c, b, a).
    jac = np.zeros((n_free, vcov_irt.shape[0]))
    for k, item in enumerate(items):
        new_values = {"a": a[k], "d": -a[k] * b[k], "g": g[k]}
        derivs = {
            "a": {f"Dscrmn.{item}": 1.0},
            "d": {f"Dscrmn.{item}": -b[k], f"Dffclt.{item}": -a[k]},
            "g": {f"Gussng.{item}": 1.0},
        }
        for param, value in new_values.items():
            rows = (params["item"] == item) & (params["param"] == param)
            if not rows.any():
                continue
            fid = int(params.loc[rows, "free_id"].iloc[0])
            if fid < 0:
                continue
            eta[fid] = value
            params.loc[rows, "estimate"] = value
            for label, deriv in derivs[param].items():
                jac[fid, order[label]] = deriv
    cov = jac @ vcov_irt @ jac.T
    free = params["free_id"].to_numpy()
    params["se"] = np.where(free >= 0, np.sqrt(np.diag(cov))[np.maximum(free, 0)], np.nan)
    return dataclasses.replace(res, _eta=eta, vcov=cov, parameters=params)


def _fits(dataset: str) -> dict[str, FitResult]:
    return {name: _fit(dataset, name) for name in _reference()["form_names"]}


@cache
def _multiple(dataset: str, key: str) -> MultipleLinkResult:
    ref = _reference()
    method, base = CASES[key]
    return link_multiple(
        _fits(dataset),
        base=base,
        method=method,
        nodes=np.asarray(ref["link_nodes"], dtype=float),
        weights=np.asarray(ref["link_weights"], dtype=float),
        tol=1e-12,
    )


@pytest.mark.parametrize("dataset", ["2pl", "3pl"])
@pytest.mark.parametrize("key", list(CASES))
def test_constants_and_covariance(dataset: str, key: str) -> None:
    want = _reference()["datasets"][dataset]["cases"][key]
    got = _multiple(dataset, key)
    assert got.converged
    tol = TOL_CONSTANT.get(key, TOL_CONSTANT_DEFAULT)
    np.testing.assert_allclose(got.constants["A"], want["A"], atol=tol, rtol=0)
    np.testing.assert_allclose(got.constants["B"], want["B"], atol=tol, rtol=0)
    assert got.vcov is not None
    vcov = np.asarray(want["vcov"])
    tol_vcov = TOL_VCOV.get(key, TOL_VCOV_DEFAULT)
    np.testing.assert_allclose(got.vcov, vcov, rtol=0, atol=tol_vcov * np.max(np.abs(vcov)))
    for name in ("A_se", "B_se"):
        np.testing.assert_allclose(got.constants[name], want[name], rtol=tol_vcov, atol=0)


@pytest.mark.parametrize("method", ["tse", "ose"])
@pytest.mark.parametrize("form", ["form2", "form3", "form4", "form5"])
def test_equated_scores_and_standard_errors(method: str, form: str) -> None:
    ref = _reference()
    want = ref["datasets"]["2pl"]["cases"]["haebara"][method]
    multi = _multiple("2pl", "haebara")
    kwargs: dict[str, Any] = {"method": "true_score"}
    if method == "ose":
        kwargs = {
            "method": "observed_score",
            "population": "synthetic",
            "synthetic_weight": float(ref["synthetic_weight"]),
        }
    fits = _fits("2pl")
    table = irt_equate(
        fits["form1"], fits[form], link=multi.links[form].inverse(), se=True, **kwargs
    ).table.set_index("score")
    scores = np.asarray(want["form1"], dtype=int)
    np.testing.assert_allclose(
        table.loc[scores, "equated"], want[f"{form}.as.form1"], atol=TOL_EQUATED
    )
    np.testing.assert_allclose(
        table.loc[scores, "equated_se"],
        want[f"StdErr_{form}.as.form1"],
        rtol=TOL_SE_REL,
        atol=TOL_SE_ABS,
    )
