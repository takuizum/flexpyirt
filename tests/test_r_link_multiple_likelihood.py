"""V100: likelihood-based simultaneous linking against equateMultiple (VALIDATION.md V100).

Reference values come from ``validation/r/v100_link_multiple_likelihood_reference.R``:
``equateMultiple::multiec()`` with the methods ``lik`` (the full covariance matrix of each form;
base forms 1 and 3) and ``indlik`` (the variances only) on the forms of V70 (equateIRT's ``est2pl``
and ``est3pl``; the fits fixed at those estimates and covariance matrices are V70's,
``tests/test_r_link_multiple.py``).

``multiec()`` stops its BFGS at a relative change of 1e-8 of the objective, which leaves the
constants accurate to about 1e-5, so the reference also holds the minimum of the same objective
functions of the package found by ``nlminb()`` from that solution ("polished"). The covariance
matrix is the delta-method one (``obsinf = FALSE``), which equateMultiple computes at its own
solution with forward differences.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from flexpyirt import MultipleLinkResult, link_multiple
from flexpyirt.linking import MultipleLinkMethod
from tests._reference import check_reference_meta
from tests.test_r_link_multiple import _fits

pytestmark = pytest.mark.slow

REFERENCE = Path(__file__).parent / "reference" / "v100_link_multiple_likelihood.json"
CASES: dict[str, tuple[MultipleLinkMethod, int]] = {
    "likelihood": ("likelihood", 0),
    "likelihood_base3": ("likelihood", 2),
    "independent_likelihood": ("independent_likelihood", 0),
}
TOL_POLISHED = 2e-7
"""Constants against the polished minimum (observed 3.2e-8; its gradient is about 1e-5)."""
TOL_MULTIEC = 2e-4
"""Constants against multiec() itself (observed 5.9e-5)."""
TOL_VCOV = 2e-3
"""Covariance relative to its largest entry (observed 3.6e-4)."""
TOL_CRITERION = 1e-9


@cache
def _reference() -> dict[str, Any]:
    raw = dict(json.loads(REFERENCE.read_text()))
    check_reference_meta(raw["meta"])
    return raw


@cache
def _multiple(dataset: str, key: str) -> MultipleLinkResult:
    method, base = CASES[key]
    return link_multiple(_fits(dataset), base=base, method=method, tol=1e-12)


@pytest.mark.parametrize("dataset", ["2pl", "3pl"])
@pytest.mark.parametrize("key", list(CASES))
def test_constants_and_covariance(dataset: str, key: str) -> None:
    want = _reference()["datasets"][dataset]["cases"][key]
    got = _multiple(dataset, key)
    assert got.converged
    assert want["convergence"] == 0 and want["base"] == CASES[key][1] + 1
    for name in ("A", "B"):
        np.testing.assert_allclose(
            got.constants[name], want[f"{name}_polished"], atol=TOL_POLISHED, rtol=0
        )
        np.testing.assert_allclose(got.constants[name], want[name], atol=TOL_MULTIEC, rtol=0)
    assert got.vcov is not None
    vcov = np.asarray(want["vcov"])
    np.testing.assert_allclose(got.vcov, vcov, rtol=0, atol=TOL_VCOV * np.max(np.abs(vcov)))
    for name in ("A_se", "B_se"):
        np.testing.assert_allclose(got.constants[name], want[name], rtol=TOL_VCOV, atol=0)


@pytest.mark.parametrize("dataset", ["2pl", "3pl"])
def test_criterion(dataset: str) -> None:
    cases = _reference()["datasets"][dataset]["cases"]
    # indlik's objective is the weighted residual sum of squares itself.
    independent = _multiple(dataset, "independent_likelihood")
    assert independent.criterion == pytest.approx(
        cases["independent_likelihood"]["objective_polished"], rel=TOL_CRITERION
    )
    # lik's objective is minus the log-likelihood: half the criterion plus a constant that
    # holds the determinants of the covariance matrices, so only its independence of the base
    # form is compared.
    base1, base3 = _multiple(dataset, "likelihood"), _multiple(dataset, "likelihood_base3")
    assert base1.criterion == pytest.approx(base3.criterion, rel=TOL_CRITERION)
    assert cases["likelihood"]["objective_polished"] == pytest.approx(
        cases["likelihood_base3"]["objective_polished"], rel=TOL_CRITERION
    )


@pytest.mark.parametrize("dataset", ["2pl", "3pl"])
def test_observed_information_is_close(dataset: str) -> None:
    """equateMultiple's default SEs (inverse observed information) are near the delta method's."""
    want = _reference()["datasets"][dataset]["cases"]["likelihood"]
    got = _multiple(dataset, "likelihood")
    assert got.vcov is not None
    ratio = np.sqrt(np.diag(np.asarray(want["vcov_observed_information"])) / np.diag(got.vcov))
    assert np.all((ratio > 0.9) & (ratio < 1.05))
