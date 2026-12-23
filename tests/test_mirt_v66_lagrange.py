"""V66: Lagrange multiplier (score) tests (VALIDATION.md V66, DESIGN.md §38, #183).

Reference values come from ``validation/r/v66_lagrange_reference.R``: LSAT7 Rasch (releasing each
fixed slope, and two together) and a two-group 2PL with intercept DIF in one item (releasing
group B's intercept, slope and both, for every item), 81 points on [-8, 8].

The reference ``X2`` is the score statistic built from mirt's pieces: the Richardson gradient of
mirt's log-likelihood over every free parameter of the released model and mirt's Oakes information
of that model. mirt's own ``lagrange()`` (``mirt_lagrange``) uses only the released parameters'
part of the score: that is the same statistic when a fixed parameter is released (Rasch case), but
not when an equality across groups is split (DIF case).
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from flexpyirt import BAEM, FitResult, Model, Normal, Quadrature, Rasch, TwoPL, fit
from tests._reference import check_reference_meta

# mirt reference comparison: nightly and release-PR CI only (CONTRIBUTING.md, "Tests").
pytestmark = pytest.mark.slow

REFERENCE = Path(__file__).parent / "reference" / "v66_lagrange.json"
QUAD = Quadrature.equispaced(81, bounds=(-8, 8))
# The reference differentiates mirt's log-likelihood numerically (Richardson).
TOL_X2_REL = 1e-5
TOL_X2_MIRT = 2e-5  # mirt's own lagrange(); measured 9.4e-6 (its numerical derivatives)
TOL_X2_ABS = 1e-6


@cache
def _raw() -> dict[str, Any]:
    raw = dict(json.loads(REFERENCE.read_text()))
    check_reference_meta(raw["meta"], require_grid_check=True)
    return raw


@cache
def _fit(name: str) -> tuple[FitResult, pd.DataFrame, np.ndarray | None]:
    case = _raw()["cases"][name]
    data = pd.DataFrame(np.asarray(case["responses"], dtype=float), columns=case["items"])
    method = BAEM(tol=1e-9, max_iter=20000)
    if name == "rasch":
        spec = Model.uniform(Rasch(), items=case["items"])
        return fit(spec, data, quadrature=QUAD, method=method), data, None
    group = np.asarray(case["group"])
    spec = (
        Model.uniform(TwoPL(), items=case["items"])
        .with_groups(A=Normal.standard(), B=Normal.free())
        .equal_across_groups(items=case["items"])
    )
    return fit(spec, data, group=group, quadrature=QUAD, method=method), data, group


@pytest.mark.parametrize("name", ["rasch", "dif"])
def test_fit_matches(name: str) -> None:
    res, _, _ = _fit(name)
    assert res.loglik == pytest.approx(_raw()["cases"][name]["loglik"], abs=1e-6)


@pytest.mark.parametrize("name", ["rasch", "dif"])
def test_lagrange_matches_recomputation(name: str) -> None:
    tests = _raw()["cases"][name]["tests"]
    labels = [t if isinstance(t, list) else [t] for t in tests["labels"]]
    res, data, group = _fit(name)
    out = res.lagrange(data, labels, group=group)
    np.testing.assert_array_equal(out["df"].to_numpy(), np.asarray(tests["df"]))
    np.testing.assert_allclose(
        out["X2"].to_numpy(), np.asarray(tests["X2"]), rtol=TOL_X2_REL, atol=TOL_X2_ABS
    )


def test_lagrange_matches_mirt_when_a_fixed_parameter_is_released() -> None:
    tests = _raw()["cases"]["rasch"]["tests"]
    labels = [t if isinstance(t, list) else [t] for t in tests["labels"]]
    res, data, group = _fit("rasch")
    out = res.lagrange(data, labels, group=group)
    np.testing.assert_allclose(out["X2"].to_numpy(), tests["mirt_lagrange"]["X2"], rtol=TOL_X2_MIRT)
