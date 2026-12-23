"""Agreement with R mirt for a 4-factor confirmatory 2PL fitted with QMC (VALIDATION.md V60, #164).

Reference ``tests/reference/v60_qmc.json`` comes from ``validation/r/v60_qmc_reference.R``:
mirt's ordinary EM on a 13^4 = 28,561-node product grid on [-4.8, 4.8], ``TOL = 1e-6``,
``SE.type = "Oakes"``. flexpyirt fits the same data with ``Quadrature.qmc(10_000)`` (DESIGN.md
§31), so both sides carry quadrature error; the tolerances come from that, not from the 1e-4 of
the product-grid cases. mirt's own ``method = "QMCEM"`` (stored under ``mirt_qmcem``) is a second
comparison since mirt 1.48.7: up to 1.48.5 it drifted to near-1 correlations on this case
(fixed upstream in philchalmers/mirt ``5e02e1d``; VALIDATION.md V60).
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from flexpyirt import BAEM, FitResult, Model, Quadrature, TwoPL, fit
from tests._reference import check_reference_meta

# mirt reference comparison: nightly and release-PR CI only (CONTRIBUTING.md, "Tests").
pytestmark = pytest.mark.slow

REFERENCE_FILE = Path(__file__).parent / "reference" / "v60_qmc.json"
N_POINTS = 10_000
TOL_PARAM = 1.5e-2  # measured 5.3e-3 (quadrature error of both fits)
TOL_COR = 5e-3  # measured 2.0e-3
TOL_LOGLIK = 1.0  # measured 0.48
TOL_SE_REL = 2e-2  # measured 4.6e-3 (items), 5.5e-3 (correlations)


@cache
def _reference() -> dict[str, Any]:
    raw: dict[str, Any] = json.loads(REFERENCE_FILE.read_text())
    check_reference_meta(raw["meta"], require_grid_check=True)
    case: dict[str, Any] = raw["cases"]["qmc4d_2pl"]
    check_reference_meta(case["meta"], require_grid_check=True)
    return case


@cache
def _fit() -> FitResult:
    case = _reference()
    data = pd.DataFrame(np.asarray(case["patterns"], dtype=float), columns=case["items"])
    data = data.loc[data.index.repeat(np.asarray(case["counts"], dtype=int))]
    spec = Model.uniform(TwoPL(), items=case["items"]).with_factors(case["factors"])
    return fit(spec, data, method=BAEM(tol=1e-6), quadrature=Quadrature.qmc(N_POINTS))


def _free_item_params(case: dict[str, Any]) -> list[tuple[str, str]]:
    ref = case["estimates"]["params"]
    return [
        (item, name)
        for item in case["items"]
        for name in ref[item]
        if not name.endswith("_se") and ref[item].get(f"{name}_se") is not None
    ]


def test_items_correlations_and_loglik_match_mirt_em() -> None:
    case = _reference()
    res = _fit()
    assert res.converged
    params = res.parameters.set_index(["item", "param"])
    ref = case["estimates"]["params"]
    for item, name in _free_item_params(case):
        got = float(params.at[(item, name), "estimate"])  # type: ignore[arg-type]
        assert got == pytest.approx(ref[item][name], abs=TOL_PARAM), (item, name)
    for name, value in case["estimates"]["latent"].items():
        if name.endswith("_se"):
            continue
        assert float(res.latent[name].iloc[0]) == pytest.approx(value, abs=TOL_COR), name
    assert res.loglik == pytest.approx(case["loglik"], abs=TOL_LOGLIK)


def test_oakes_standard_errors_match_mirt_em() -> None:
    case = _reference()
    res = _fit()
    params = res.parameters.set_index(["item", "param"])
    ref = case["estimates"]["params"]
    for item, name in _free_item_params(case):
        got = float(params.at[(item, name), "se"])  # type: ignore[arg-type]
        assert got == pytest.approx(ref[item][f"{name}_se"], rel=TOL_SE_REL), (item, name)
    for name, value in case["estimates"]["latent"].items():
        if name.endswith("_se"):
            got = float(res.latent[name].iloc[0])
            assert got == pytest.approx(value, rel=TOL_SE_REL), name


def test_mirt_qmcem_agrees_since_its_fix() -> None:
    # mirt's QMCEM (10,000 Halton points, default TOL = 1e-4, no SEs) double-counted the latent
    # density up to 1.48.5 and ended at correlations of 0.91-0.97 and a log-likelihood 252 below
    # EM's; philchalmers/mirt 5e02e1d fixed it. Measured against flexpyirt on 1.48.7 (c917f79):
    # estimates 4.1e-3, correlations 1.6e-3, log-likelihood 0.41.
    qmcem = _reference()["mirt_qmcem"]
    res = _fit()
    params = res.parameters.set_index(["item", "param"])
    for item, values in qmcem["params"].items():
        for name, value in values.items():
            if (item, name) in params.index and params.at[(item, name), "free"]:
                got = float(params.at[(item, name), "estimate"])  # type: ignore[arg-type]
                assert got == pytest.approx(value, abs=TOL_PARAM), (item, name)
    for name, value in qmcem["latent"].items():
        assert float(res.latent[name].iloc[0]) == pytest.approx(value, abs=TOL_COR), name
    assert res.loglik == pytest.approx(qmcem["loglik"], abs=TOL_LOGLIK)
