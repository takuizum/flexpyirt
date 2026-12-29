"""V87: statistics after a latent-regression fit (VALIDATION.md V87, DESIGN.md §34.14, #179).

Reference values come from ``validation/r/v87_latent_regression_downstream_reference.R``: a 2PL
with 10 items, N = 1000, a normal and a binary covariate, complete data, 101 points on [-10, 10].
mirt (``covdata =``, ``formula =``) gives infit / outfit, person fit and test information. Its
S-X2 and EAPsum ignore the covariates and its ``M2()`` and ``residuals(type = "LD")`` stop on
latent regressions, so S-X2, per-person EAPsum, LD X2 / G2, M2 and JSI are recomputed in R from
mirt's estimates with each person's prior (DESIGN.md §34.14).
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from flexpyirt import BAEM, FitResult, Model, Quadrature, TwoPL, fit, test_information
from tests._reference import check_reference_meta

# mirt reference comparison: nightly and release-PR CI only (CONTRIBUTING.md, "Tests").
pytestmark = pytest.mark.slow

REFERENCE = Path(__file__).parent / "reference" / "v87_latent_regression_downstream.json"
QUAD = Quadrature.equispaced(101, bounds=(-10, 10))
TOL_PARAM = 1e-4
TOL_STAT_REL = 1e-4
TOL_SCORE = 1e-4


@cache
def _raw() -> dict[str, Any]:
    raw = dict(json.loads(REFERENCE.read_text()))
    check_reference_meta(raw["meta"], require_grid_check=True)
    assert raw["meta"]["converged"] is True
    return raw


def _data() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = _raw()
    y = pd.DataFrame(np.asarray(raw["responses"], dtype=float), columns=raw["items"])
    return y, pd.DataFrame(raw["covdata"])[raw["covariates"]]


@cache
def _fit() -> FitResult:
    raw = _raw()
    y, cov = _data()
    spec = Model.uniform(TwoPL(), items=raw["items"]).with_latent_regression(raw["covariates"])
    return fit(
        spec, y, covariates=cov, quadrature=QUAD, method=BAEM(tol=1e-10, max_iter=20000), se=None
    )


def test_estimates_equal_mirt() -> None:
    raw = _raw()
    est = _fit().items.set_index("item")
    np.testing.assert_allclose(est["a"], raw["estimates"]["a"], atol=TOL_PARAM)
    np.testing.assert_allclose(est["d"], raw["estimates"]["d"], atol=TOL_PARAM)
    lat = _fit().latent.iloc[0]
    np.testing.assert_allclose(
        [lat["beta_x1"], lat["beta_x2"]], raw["estimates"]["beta"], atol=TOL_PARAM
    )
    assert abs(raw["loglik_check"]) < 1e-8


def test_s_x2() -> None:
    y, cov = _data()
    ref = _raw()["s_x2"]
    got = _fit().item_fit(y, covariates=cov)
    np.testing.assert_allclose(got["s_x2"], ref["stat"], rtol=TOL_STAT_REL)
    np.testing.assert_array_equal(got["df"], ref["df"])


def test_infit_outfit() -> None:
    y, cov = _data()
    ref = _raw()["infit"]
    got = _fit().item_fit(y, covariates=cov, statistics=["infit", "outfit"])
    for column in ("infit", "outfit", "z_infit", "z_outfit"):
        np.testing.assert_allclose(got[column], ref[column], rtol=TOL_STAT_REL, atol=1e-5)


def test_person_fit() -> None:
    y, cov = _data()
    ref = _raw()["personfit"]
    got = _fit().person_fit(y, covariates=cov)
    np.testing.assert_allclose(got["lz"], ref["zh"], atol=1e-4)
    np.testing.assert_allclose(got["infit"], ref["infit"], atol=1e-4)
    np.testing.assert_allclose(got["outfit"], ref["outfit"], atol=1e-4)


def test_eapsum_uses_each_persons_prior() -> None:
    y, cov = _data()
    ref = _raw()["eapsum"]
    got = _fit().score(y, covariates=cov, method="EAPsum")
    np.testing.assert_allclose(got["theta"], ref["theta"], atol=TOL_SCORE)
    np.testing.assert_allclose(got["se"], ref["se"], atol=TOL_SCORE)


def test_test_information() -> None:
    ref = _raw()["test_information"]
    got = test_information(_fit(), np.asarray(ref["theta"]))
    np.testing.assert_allclose(got["information"], ref["information"], rtol=TOL_STAT_REL)


def test_local_dependence() -> None:
    y, cov = _data()
    ref = _raw()["ld"]
    pairs = _fit().local_dependence(y, covariates=cov).pairs
    np.testing.assert_allclose(pairs["x2"], ref["x2"], rtol=TOL_STAT_REL, atol=1e-6)
    np.testing.assert_allclose(pairs["g2"], ref["g2"], rtol=TOL_STAT_REL, atol=1e-6)


def test_m2() -> None:
    y, cov = _data()
    ref = _raw()["m2"]
    got = _fit().m2(y, covariates=cov).iloc[0]
    assert got["m2"] == pytest.approx(ref["stat"], rel=TOL_STAT_REL)
    assert got["df"] == ref["df"]
    assert got["p"] == pytest.approx(ref["p"], rel=1e-3)


def test_jsi() -> None:
    raw = _raw()
    y, cov = _data()
    matrix = _fit().jsi(y, covariates=cov).matrix
    for case in raw["jsi"]:
        removed = raw["items"][case["removed"] - 1]
        kept = [raw["items"][k - 1] for k in case["items"]]
        np.testing.assert_allclose(
            matrix.loc[removed, kept].to_numpy(dtype=float), case["jsi"], rtol=1e-3, atol=1e-3
        )
