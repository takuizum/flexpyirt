"""Analytic rotation against GPArotation (VALIDATION.md V76a, DESIGN.md §41.6).

Reference ``tests/reference/v76_rotation.json`` comes from
``validation/r/v76_rotation_reference.R``: GPArotation's ``GPForth`` / ``GPFoblq`` with
``eps = 1e-10`` from the identity, and mirt's own promax (with a tightly converged varimax), on
Harman's 24 tests (4-factor ML loadings) and a 3-factor matrix in an arbitrary orientation. Both
sides reflect each column so that its largest absolute loading is positive.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pandas as pd
import pytest

from flexpyirt import rotate
from flexpyirt.errors import SpecificationError

REFERENCE_FILE = Path(__file__).parent / "reference" / "v76_rotation.json"
TOL_LOADINGS = 1e-6
TOL_PHI = 1e-6
TOL_CRITERION = 1e-8  # relative
TOL_PROMAX = 1e-6

# Reference key -> rotate() arguments.
CASES: dict[str, dict[str, Any]] = {
    "quartimin": {"method": "quartimin"},
    "oblimin_0.5": {"method": "oblimin", "gamma": 0.5},
    "oblimin_normalized": {"method": "oblimin", "normalize": True},
    "geomin_oblique": {"method": "geomin"},
    "geomin_orthogonal": {"method": "geomin", "oblique": False},
    "varimax": {"method": "varimax"},
    "varimax_normalized": {"method": "varimax", "normalize": True},
    "quartimax": {"method": "quartimax"},
    "target_oblique": {"method": "target"},
    "target_orthogonal": {"method": "target", "oblique": False},
    "promax": {"method": "promax"},
}


@cache
def _reference() -> dict[str, Any]:
    raw: dict[str, Any] = json.loads(REFERENCE_FILE.read_text())
    assert raw["meta"]["converged"] is True
    cases: dict[str, Any] = raw["cases"]
    return cases


def _target(case: dict[str, Any]) -> np.ndarray:
    return np.array(
        [[np.nan if v is None else v for v in row] for row in case["target"]], dtype=float
    )


@pytest.mark.parametrize("matrix", ["harman", "irt3"])
@pytest.mark.parametrize("key", list(CASES))
def test_rotation_matches_gparotation(matrix: str, key: str) -> None:
    case = _reference()[matrix]
    ref = case["rotations"][key]
    a = np.asarray(case["loadings"], dtype=float)
    kwargs = dict(CASES[key])
    if kwargs["method"] == "target":
        kwargs["target"] = _target(case)
    res = rotate(a, **kwargs)
    assert res.converged
    tol = TOL_PROMAX if key == "promax" else TOL_LOADINGS
    np.testing.assert_allclose(res.loadings.to_numpy(), np.asarray(ref["loadings"]), atol=tol)
    np.testing.assert_allclose(res.phi.to_numpy(), np.asarray(ref["phi"]), atol=TOL_PHI)
    if ref["criterion"] is not None:
        assert res.criterion == pytest.approx(ref["criterion"], rel=TOL_CRITERION, abs=1e-12)


def test_structure_and_identities() -> None:
    a = np.asarray(_reference()["harman"]["loadings"], dtype=float)
    obl = rotate(a, method="oblimin")
    t = obl.rotation_matrix
    np.testing.assert_allclose(obl.loadings.to_numpy(), a @ np.linalg.inv(t).T, atol=1e-12)
    np.testing.assert_allclose(obl.phi.to_numpy(), t.T @ t, atol=1e-12)
    np.testing.assert_allclose(np.diag(obl.phi.to_numpy()), 1.0, atol=1e-12)
    np.testing.assert_allclose(
        obl.structure.to_numpy(), obl.loadings.to_numpy() @ obl.phi.to_numpy(), atol=1e-12
    )
    orth = rotate(a, method="varimax")
    np.testing.assert_allclose(orth.rotation_matrix.T @ orth.rotation_matrix, np.eye(4), atol=1e-12)
    # Communalities do not change under orthogonal rotation.
    np.testing.assert_allclose((orth.loadings.to_numpy() ** 2).sum(1), (a**2).sum(1), atol=1e-12)
    assert orth.phi.equals(pd.DataFrame(np.eye(4), index=orth.phi.index, columns=orth.phi.columns))


def test_dataframe_labels_kept() -> None:
    a = pd.DataFrame(
        np.asarray(_reference()["irt3"]["loadings"]),
        index=[f"q{j}" for j in range(12)],
        columns=["x", "y", "z"],
    )
    res = rotate(a, method="geomin")
    assert list(res.loadings.index) == list(a.index)
    assert list(res.loadings.columns) == ["x", "y", "z"]
    assert list(res.phi.columns) == ["x", "y", "z"]


def test_random_starts_find_the_same_minimum() -> None:
    a = np.asarray(_reference()["harman"]["loadings"], dtype=float)
    single = rotate(a, method="geomin")
    multi = rotate(a, method="geomin", n_starts=10, key=jax.random.key(0))
    assert multi.criterion <= single.criterion + 1e-10
    assert multi.n_local_minima >= 1


def test_orientation_of_the_input_does_not_matter() -> None:
    a = np.asarray(_reference()["irt3"]["loadings"], dtype=float)
    q, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))
    for method in ("varimax", "quartimin"):
        r1, r2 = rotate(a, method=method), rotate(a @ q, method=method)
        assert r2.criterion == pytest.approx(r1.criterion, rel=1e-8)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"method": "varimax", "oblique": True}, "orthogonal"),
        ({"method": "promax", "oblique": False}, "oblique"),
        ({"method": "nope"}, "method must be one of"),
        ({"method": "target"}, "needs a target"),
        ({"method": "oblimin", "target": np.zeros((12, 3))}, "only used with"),
        ({"method": "geomin", "delta": 0.0}, "delta must be positive"),
        ({"method": "geomin", "n_starts": 3}, "PRNG key"),
        ({"method": "promax", "kappa": 1.0}, "kappa"),
    ],
)
def test_invalid_options(kwargs: dict[str, Any], match: str) -> None:
    a = np.asarray(_reference()["irt3"]["loadings"], dtype=float)
    with pytest.raises(SpecificationError, match=match):
        rotate(a, **kwargs)


def test_invalid_loadings() -> None:
    with pytest.raises(SpecificationError, match="two factors"):
        rotate(np.ones((5, 1)))
    with pytest.raises(SpecificationError, match="finite"):
        rotate(np.array([[np.nan, 1.0], [1.0, 0.0], [0.5, 0.5]]))
