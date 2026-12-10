"""V92: profile intervals and score tests under sampling weights and clusters (DESIGN §37.8, §38.8).

Reference values come from ``validation/r/v92_weighted_profile_lagrange_reference.R`` (VALIDATION.md
V92). mirt has neither, so R recomputes them: mirt with ``survey.weights`` for the fits and every
restricted refit of a profile; the design effects and the generalized score statistics from
numDeriv person scores and a numDeriv Hessian of a weighted log-likelihood written in R (checked
there against mirt's Oakes covariance).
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
from flexpyirt.errors import FlexpyirtWarning
from tests._reference import check_reference_meta

# mirt reference comparison: nightly and release-PR CI only (CONTRIBUTING.md, "Tests").
pytestmark = pytest.mark.slow

REFERENCE_DIR = Path(__file__).parent / "reference"

TOL_END = 1e-6
"""Profile end points (absolute): uniroot on mirt refits at TOL = 1e-10 vs Brent's method."""
TOL_DELTA = 1e-5
"""Design effects, relative (numDeriv Richardson scores and Hessian on the R side)."""
TOL_X2 = 1e-5
"""Generalized score statistics, relative."""


@cache
def load(name: str) -> dict[str, Any]:
    raw = dict(json.loads((REFERENCE_DIR / f"v92_{name}.json").read_text(encoding="utf-8")))
    check_reference_meta(raw["meta"], require_grid_check=True)
    return raw


def _quadrature(raw: dict[str, Any]) -> Quadrature:
    lower, upper = raw["meta"]["theta_lim"]
    return Quadrature.equispaced(int(raw["meta"]["quadpts"]), bounds=(lower, upper))


def _data(raw: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(np.asarray(raw["responses"], dtype=float), columns=raw["items"])


@cache
def profile_fit() -> FitResult:
    raw = load("profile_school")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FlexpyirtWarning)
        return fit(
            Model.uniform(TwoPL(), items=raw["items"]),
            _data(raw),
            weights=np.asarray(raw["weights"], dtype=float),
            se=None,
            quadrature=_quadrature(raw),
            method=BAEM(tol=1e-10),
        )


@cache
def lagrange_fit() -> FitResult:
    raw = load("lagrange_twogroup")
    spec = (
        Model.uniform(TwoPL(), items=raw["items"])
        .with_groups(ref=Normal.standard(), focal=Normal.free())
        .equal_across_groups(items=raw["items"])
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FlexpyirtWarning)
        return fit(
            spec,
            _data(raw),
            group=np.asarray(raw["group"]),
            weights=np.asarray(raw["weights"], dtype=float),
            se=None,
            quadrature=_quadrature(raw),
            method=BAEM(tol=1e-10),
        )


def test_weighted_fits_match_mirt() -> None:
    raw = load("profile_school")
    res = profile_fit()
    assert res.loglik == pytest.approx(raw["loglik"], abs=1e-6)
    np.testing.assert_allclose(res._eta, np.asarray(raw["estimates"]), atol=1e-6)
    raw2 = load("lagrange_twogroup")
    assert lagrange_fit().loglik == pytest.approx(raw2["loglik"], abs=1e-6)


@pytest.mark.parametrize("design", ["weights", "cluster"])
def test_profile_ci(design: str) -> None:
    raw = load("profile_school")
    expected = [p for p in raw["profiles"] if p["design"] == design]
    labels = [f"{p['item']}.{'a' if p['name'] == 'a1' else p['name']}" for p in expected]
    ci = profile_fit().profile_ci(
        _data(raw),
        params=labels,
        weights=np.asarray(raw["weights"], dtype=float),
        cluster=np.asarray(raw["cluster"]) if design == "cluster" else None,
    )
    for row, ref in zip(ci.itertuples(), expected, strict=True):
        assert row.design_effect == pytest.approx(ref["delta"], rel=TOL_DELTA), row.parameter
        assert row.lower == pytest.approx(ref["lower"], abs=TOL_END), row.parameter
        assert row.upper == pytest.approx(ref["upper"], abs=TOL_END), row.parameter


@pytest.mark.parametrize("design", ["weights", "cluster"])
def test_lagrange(design: str) -> None:
    raw = load("lagrange_twogroup")
    expected = [t for t in raw["tests"] if t["design"] == design]
    tests = [list(t["parameters"]) if isinstance(t["parameters"], list) else [t["parameters"]]
             for t in expected]  # fmt: skip
    out = lagrange_fit().lagrange(
        _data(raw),
        tests,
        group=np.asarray(raw["group"]),
        weights=np.asarray(raw["weights"], dtype=float),
        cluster=np.asarray(raw["cluster"]) if design == "cluster" else None,
    )
    np.testing.assert_allclose(out["X2"], [t["X2"] for t in expected], rtol=TOL_X2)
    assert out["df"].tolist() == [t["df"] for t in expected]
