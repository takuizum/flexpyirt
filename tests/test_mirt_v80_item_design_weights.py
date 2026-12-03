"""V80: item designs with sampling weights against TAM (VALIDATION.md V80, DESIGN.md §39.10).

Reference values come from ``validation/r/v80_item_design_weights_reference.R`` (#184):

- ``rasch``: a weighted Rasch LLTM, N(mu, s^2) (``tam.mml(A = , pweights = )``);
- ``twopl``: a weighted 2PL with free slopes and designed intercepts, N(mu, 1)
  (``tam.mml.2pl(A = , pweights = , irtmodel = "2PL")``).

Both maximize the weighted log-likelihood; TAM rescales the weights to sum to N, which scales
its log-likelihood by N / sum(w) and leaves the estimates unchanged. The design coefficients,
slopes, latent moments and the weighted log-likelihood are compared with TAM. TAM has no
design-based sandwich; the weighted sandwich standard errors are checked in the unit tests (an
indicator design equals ``equal_across_items()``, whose weighted sandwich is validated against R
separately).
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

from flexpyirt import BAEM, FitResult, Model, Normal, Quadrature, Rasch, TwoPL, fit
from flexpyirt.errors import FlexpyirtWarning
from tests._reference import check_reference_meta

# Reference comparison: nightly and release-PR CI only (CONTRIBUTING.md, "Tests").
pytestmark = pytest.mark.slow

REFERENCE = Path(__file__).parent / "reference" / "v80_item_design_weights.json"
QUAD = Quadrature.equispaced(81, bounds=(-8, 8))
CASES = ["rasch", "twopl"]
TOL_PARAM = 1e-6
TOL_LOGLIK = 1e-6


@cache
def _raw() -> dict[str, Any]:
    raw = dict(json.loads(REFERENCE.read_text()))
    check_reference_meta(raw["meta"], require_grid_check=True)
    return raw


@cache
def _fit(name: str, se: str | None = "oakes") -> FitResult:
    case = _raw()["cases"][name]
    items = case["items"]
    design = pd.DataFrame(
        [row["values"] for row in case["design"]],
        index=pd.MultiIndex.from_tuples([(row["item"], row["param"]) for row in case["design"]]),
        columns=case["features"],
    )
    data = pd.DataFrame(np.asarray(case["responses"], dtype=float), columns=items)
    item_model = Rasch() if name == "rasch" else TwoPL()
    latent = Normal.free() if name == "rasch" else Normal(free_mean=True)
    spec = Model.uniform(item_model, items=items).with_latent(latent).with_item_design(design)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FlexpyirtWarning)  # Oakes SEs with sampling weights
        return fit(
            spec,
            data,
            weights=np.asarray(case["weights"]),
            quadrature=QUAD,
            method=BAEM(tol=1e-10, max_iter=50000),
            se=se,  # type: ignore[arg-type]
        )


def _latent(res: FitResult, param: str) -> float:
    rows = res.parameters[res.parameters["item"] == "__latent__"]
    return float(rows.loc[rows["param"] == param, "estimate"].iloc[0])


@pytest.mark.parametrize("name", CASES)
def test_estimates_match_tam(name: str) -> None:
    case = _raw()["cases"][name]
    res = _fit(name)
    assert res.converged
    # TAM rescales pweights to sum to N, so its log-likelihood is ours times N / sum(w).
    weights = np.asarray(case["weights"])
    assert res.loglik * weights.size / weights.sum() == pytest.approx(
        case["loglik"], abs=TOL_LOGLIK
    )
    design = res.item_design
    assert design is not None
    np.testing.assert_allclose(design["estimate"], case["beta"], atol=TOL_PARAM)
    assert _latent(res, "mean") == pytest.approx(case["mean"], abs=TOL_PARAM)
    if name == "rasch":
        assert _latent(res, "var") == pytest.approx(case["variance"], abs=TOL_PARAM)
    else:
        slopes = res.parameters.loc[res.parameters["param"] == "a", "estimate"]
        np.testing.assert_allclose(slopes, case["slopes"], atol=TOL_PARAM)


@pytest.mark.parametrize("name", CASES)
def test_sandwich_has_the_same_estimates(name: str) -> None:
    """The weighted sandwich changes only the standard errors; they are finite and positive."""
    plain, robust = _fit(name), _fit(name, "sandwich")
    assert robust.item_design is not None and plain.item_design is not None
    np.testing.assert_array_equal(robust.item_design["estimate"], plain.item_design["estimate"])
    assert np.all(robust.item_design["se"] > 0)
    assert robust._sum_weights == pytest.approx(float(np.sum(_raw()["cases"][name]["weights"])))
