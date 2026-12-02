"""Exploratory MIRT against R mirt (VALIDATION.md V75 and V76b, DESIGN.md §41).

Reference ``tests/reference/v75_exploratory.json`` comes from
``validation/r/v75_exploratory_reference.R``: ``mirt(data, D, itemtype = )`` on the same product
grid (31 points per dimension for two factors, 15 for three, on [-6, 6]), ``TOL = 1e-8``,
``SE.type = "Oakes"``, with mirt's exploratory identification (the last items are the anchors,
as flexpyirt's default). The four-factor case is fitted with ``Quadrature.qmc()`` (one stage,
DESIGN.md §41.5) against mirt's EM on an 11^4 grid, so its tolerances are those of V60.

V76b compares ``loadings()``, ``rotate()`` and rotated EAP scores with mirt's
``summary(rotate = )``, ``coef(rotate = )`` and ``fscores(rotate = )``. mirt calls GPArotation with
its default tolerance (``eps = 1e-5``), which, with the estimation differences, sets the 1e-4
tolerances of the rotated quantities.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from flexpyirt import BAEM, GPCM, GRM, FitResult, Model, Quadrature, TwoPL, fit
from tests._reference import check_reference_meta

# mirt reference comparison: nightly and release-PR CI only (CONTRIBUTING.md, "Tests").
pytestmark = pytest.mark.slow

REFERENCE_FILE = Path(__file__).parent / "reference" / "v75_exploratory.json"
GRID_CASES = ["2pl_2d", "2pl_3d", "grm_2d", "gpcm_2d"]
TOL_PARAM = 1e-4
TOL_LOGLIK_REL = 1e-6
TOL_SE_REL = 1e-3
# Four factors: QMC against mirt's 11^4 grid (quadrature error of both fits, as V60).
TOL_PARAM_QMC = 2e-2
TOL_LOGLIK_QMC = 1.5
TOL_SE_REL_QMC = 3e-2
# Rotated quantities: mirt's GPArotation tolerance (eps = 1e-5) and the estimation differences.
TOL_ROTATED = 1e-4
TOL_EAP = 1e-4

# mirt rotate = -> flexpyirt rotation arguments.
ROTATIONS: dict[str, dict[str, Any]] = {
    "oblimin": {"rotation": "oblimin"},
    "quartimin": {"rotation": "quartimin"},
    "geominQ": {"rotation": "geomin"},
    "geominT": {"rotation": "geomin", "oblique": False},
    "varimax": {"rotation": "varimax"},
    "quartimax": {"rotation": "quartimax"},
    "promax": {"rotation": "promax"},
}


@cache
def _reference() -> dict[str, Any]:
    raw: dict[str, Any] = json.loads(REFERENCE_FILE.read_text())
    check_reference_meta(raw["meta"])
    for case in raw["cases"].values():
        check_reference_meta(case["meta"], require_grid_check=True)
    return raw


def _case(key: str) -> dict[str, Any]:
    case: dict[str, Any] = _reference()["cases"][key]
    return case


def _item_model(case: dict[str, Any]) -> Any:
    n_cat = int(np.max(case["patterns"])) + 1
    return {"2PL": TwoPL(), "graded": GRM(n_cat), "gpcm": GPCM(n_cat)}[case["meta"]["itemtype"]]


@cache
def _fit(key: str) -> FitResult:
    case = _case(key)
    data = pd.DataFrame(np.asarray(case["patterns"], dtype=float), columns=case["items"])
    data = data.loc[data.index.repeat(np.asarray(case["counts"], dtype=int))]
    d = case["meta"]["n_factors"]
    spec = Model.uniform(_item_model(case), items=case["items"]).with_exploratory_factors(d)
    if d <= 3:
        lo, hi = case["meta"]["theta_lim"]
        quadrature = Quadrature.equispaced(case["meta"]["quadpts"], bounds=(lo, hi))
    else:
        quadrature = Quadrature.qmc(10_000)
    return fit(spec, data, method=BAEM(tol=1e-8), quadrature=quadrature)


def _mirt_signs(case: dict[str, Any], n_factors: int) -> np.ndarray:
    """Reflections of mirt's unrotated factors relative to flexpyirt's (positive column sums)."""
    slopes = np.array(
        [[case["params"][i][f"a{m + 1}"] for m in range(n_factors)] for i in case["items"]]
    )
    return np.where(slopes.sum(axis=0) < 0.0, -1.0, 1.0)


def _check_unrotated(key: str, tol_param: float, tol_loglik: float, tol_se: float) -> None:
    case = _case(key)
    res = _fit(key)
    assert res.converged
    d = case["meta"]["n_factors"]
    sign = _mirt_signs(case, d)
    params = res.parameters.set_index(["item", "param"])
    fixed = set(zip(case["fixed_zero"]["item"], case["fixed_zero"]["param"], strict=True))
    for item in case["items"]:
        for name, value in case["params"][item].items():
            if name.endswith("_se") or (item, name) not in params.index:
                continue
            row = params.loc[(item, name)]
            if (item, name) in fixed:
                assert not bool(row["free"]) and float(row["estimate"]) == 0.0, (item, name)
                continue
            flip = sign[int(name[1:]) - 1] if name.startswith("a") else 1.0
            assert float(row["estimate"]) == pytest.approx(flip * value, abs=tol_param), (
                item,
                name,
            )
            se_ref = case["params"][item].get(f"{name}_se")
            if se_ref is not None:
                assert float(row["se"]) == pytest.approx(se_ref, rel=tol_se), (item, name)
    if tol_loglik < 1.0:
        assert res.loglik == pytest.approx(case["loglik"], rel=tol_loglik)
    else:
        assert res.loglik == pytest.approx(case["loglik"], abs=tol_loglik)


@pytest.mark.parametrize("key", GRID_CASES)
def test_unrotated_fit_matches_mirt(key: str) -> None:
    _check_unrotated(key, TOL_PARAM, TOL_LOGLIK_REL, TOL_SE_REL)


def test_four_factors_one_stage_qmc_matches_mirt_grid() -> None:
    _check_unrotated("2pl_4d", TOL_PARAM_QMC, TOL_LOGLIK_QMC, TOL_SE_REL_QMC)


def test_unrotated_loadings_match_mirt() -> None:
    for key in GRID_CASES:
        case = _case(key)
        d = case["meta"]["n_factors"]
        lo = _fit(key).loadings(rotation="none")
        ref = np.asarray(case["rotated"]["none"]["loadings"])
        # mirt's summary reflects each column to a positive largest loading.
        got = lo.pattern.to_numpy()
        got = got * np.sign(got[np.argmax(np.abs(got), axis=0), np.arange(d)])
        np.testing.assert_allclose(got, ref, atol=TOL_ROTATED, err_msg=key)
        np.testing.assert_allclose(
            lo.communality.to_numpy(), case["rotated"]["none"]["h2"], atol=TOL_ROTATED
        )


@pytest.mark.parametrize("key", GRID_CASES)
@pytest.mark.parametrize("mirt_rotation", list(ROTATIONS))
def test_rotations_match_mirt(key: str, mirt_rotation: str) -> None:
    case = _case(key)
    ref = case["rotated"][mirt_rotation]
    kwargs = dict(ROTATIONS[mirt_rotation])
    rotation = kwargs.pop("rotation")
    res = _fit(key)
    lo = res.loadings(rotation=rotation, **kwargs)
    np.testing.assert_allclose(lo.pattern.to_numpy(), np.asarray(ref["loadings"]), atol=TOL_ROTATED)
    np.testing.assert_allclose(lo.phi.to_numpy(), np.asarray(ref["phi"]), atol=TOL_ROTATED)
    np.testing.assert_allclose(lo.communality.to_numpy(), np.asarray(ref["h2"]), atol=TOL_ROTATED)

    rotated = res.rotate(rotation, se=False, **kwargs)
    assert rotated.loglik == res.loglik
    d = case["meta"]["n_factors"]
    slopes = rotated.items[[f"a{m + 1}" for m in range(d)]].to_numpy(dtype=float)
    np.testing.assert_allclose(slopes, np.asarray(ref["slopes"]), atol=10 * TOL_ROTATED)
    patterns = pd.DataFrame(np.asarray(case["eap_patterns"], dtype=float), columns=case["items"])
    scores = rotated.score(patterns, method="EAP")
    eap = scores[[f"theta_F{m + 1}" for m in range(d)]].to_numpy()
    np.testing.assert_allclose(eap, np.asarray(ref["eap"]), atol=TOL_EAP)


def test_unrotated_eap_matches_mirt() -> None:
    for key in GRID_CASES:
        case = _case(key)
        d = case["meta"]["n_factors"]
        sign = _mirt_signs(case, d)
        patterns = pd.DataFrame(
            np.asarray(case["eap_patterns"], dtype=float), columns=case["items"]
        )
        scores = _fit(key).score(patterns, method="EAP")
        eap = scores[[f"theta_F{m + 1}" for m in range(d)]].to_numpy() * sign
        np.testing.assert_allclose(eap, np.asarray(case["rotated"]["none"]["eap"]), atol=TOL_EAP)
