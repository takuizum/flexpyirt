"""Standard errors of rotated loadings against an R delta method (VALIDATION.md V77, DESIGN §41.7).

Reference ``tests/reference/v77_rotation_se.json`` comes from
``validation/r/v77_rotation_se_reference.R``: mirt refits the V75 data, and the rotated loadings,
factor correlations and rotated slopes are differentiated with respect to the free slopes by
numDeriv's Richardson central differences, each evaluation rerunning GPArotation from the rotation
at the estimate; the Jacobian times mirt's Oakes covariance gives the SEs. flexpyirt's come from
implicit differentiation of the rotation with its own fit and Oakes covariance, so the tolerance
covers the V75 differences in the estimates and SEs.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests._reference import check_reference_meta
from tests.test_mirt_v75_exploratory import _fit

pytestmark = pytest.mark.slow

REFERENCE_FILE = Path(__file__).parent / "reference" / "v77_rotation_se.json"
TOL_SE_REL = 5e-3
TOL_PATTERN = 1e-4

ROTATIONS: dict[str, dict[str, Any]] = {
    "oblimin": {"rotation": "oblimin"},
    "geominQ": {"rotation": "geomin"},
    "varimax": {"rotation": "varimax"},
}


@cache
def _reference() -> dict[str, Any]:
    raw: dict[str, Any] = json.loads(REFERENCE_FILE.read_text())
    check_reference_meta(raw["meta"])
    return raw


@pytest.mark.parametrize("key", ["2pl_2d", "2pl_3d"])
@pytest.mark.parametrize("mirt_rotation", list(ROTATIONS))
def test_rotated_standard_errors_match_r_delta_method(key: str, mirt_rotation: str) -> None:
    ref = _reference()["cases"][key]["rotations"][mirt_rotation]
    kwargs = dict(ROTATIONS[mirt_rotation])
    rotation = kwargs.pop("rotation")
    res = _fit(key)
    lo = res.loadings(rotation=rotation, se=True, **kwargs)
    assert lo.pattern_se is not None
    np.testing.assert_allclose(lo.pattern.to_numpy(), np.asarray(ref["pattern"]), atol=TOL_PATTERN)
    np.testing.assert_allclose(
        lo.pattern_se.to_numpy(), np.asarray(ref["pattern_se"]), rtol=TOL_SE_REL
    )
    phi_ref = ref.get("phi_se")
    # jsonlite: one correlation is a scalar; an orthogonal rotation has none (empty).
    phi_ref = [phi_ref] if isinstance(phi_ref, float) else phi_ref
    if phi_ref:
        assert lo.phi_se is not None
        d = lo.phi.shape[0]
        got = lo.phi_se.to_numpy()[np.triu_indices(d, 1)]
        # R's upper.tri() is column-major: (1,2), (1,3), (2,3) for three factors.
        order = [(i, j) for j in range(d) for i in range(j)]
        want = {pair: v for pair, v in zip(order, phi_ref, strict=True)}
        expect = [want[(int(i), int(j))] for i, j in zip(*np.triu_indices(d, 1), strict=True)]
        np.testing.assert_allclose(got, expect, rtol=TOL_SE_REL)
    rotated = res.rotate(rotation, **kwargs)
    d = lo.pattern.shape[1]
    slope_se = rotated.items[[f"a{m + 1}_se" for m in range(d)]].to_numpy(dtype=float)
    np.testing.assert_allclose(slope_se, np.asarray(ref["slopes_se"]), rtol=TOL_SE_REL)
