"""V67: item design (LLTM) against TAM (VALIDATION.md V67, DESIGN.md §39, #184).

Reference values come from ``validation/r/v67_item_design_reference.R``: a Rasch LLTM (12 items,
three features with an intercept, latent variance free; ``tam.mml(A = )``) and a 2PL whose
intercepts follow a two-feature design (``tam.mml.2pl(A = , irtmodel = "2PL")``), 81 nodes on
[-8, 8]. Estimates, slopes, the latent variance and the log-likelihood are compared with TAM.

TAM's ``se.xsi`` are not the inverse observed information (they are smaller than even
:math:`1/\\sqrt{I_{kk}}`), so the standard errors are checked against a central-difference
Hessian of the marginal log-likelihood in the design parameterization instead.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from flexpyirt import BAEM, FitResult, Model, Quadrature, Rasch, TwoPL, fit
from flexpyirt._compile import compile_problem, prepare
from flexpyirt._core import marginal_loglik
from flexpyirt.item_design import _design_matrix
from tests._reference import check_reference_meta

# Reference comparison: nightly and release-PR CI only (CONTRIBUTING.md, "Tests").
pytestmark = pytest.mark.slow

REFERENCE = Path(__file__).parent / "reference" / "v67_item_design.json"
QUAD = Quadrature.equispaced(81, bounds=(-8, 8))
TOL_PARAM = 1e-6
TOL_LOGLIK = 1e-6
TOL_SE_REL = 1e-4


@cache
def _raw() -> dict[str, Any]:
    raw = dict(json.loads(REFERENCE.read_text()))
    check_reference_meta(raw["meta"], require_grid_check=True)
    return raw


def _spec(name: str) -> tuple[Model, pd.DataFrame]:
    case = _raw()["cases"][name]
    design = pd.DataFrame(
        np.asarray(case["design"], dtype=float), index=case["items"], columns=case["features"]
    )
    item_model = Rasch() if name == "rasch" else TwoPL()
    data = pd.DataFrame(np.asarray(case["responses"], dtype=float), columns=case["items"])
    return Model.uniform(item_model, items=case["items"]).with_item_design(design), data


@cache
def _fit(name: str) -> FitResult:
    spec, data = _spec(name)
    return fit(spec, data, quadrature=QUAD, method=BAEM(tol=1e-10, max_iter=50000))


@pytest.mark.parametrize("name", ["rasch", "2pl"])
def test_estimates_match_tam(name: str) -> None:
    case = _raw()["cases"][name]
    res = _fit(name)
    assert res.converged
    assert res.loglik == pytest.approx(case["loglik"], abs=TOL_LOGLIK)
    design = res.item_design
    assert design is not None
    np.testing.assert_allclose(design["estimate"], case["beta"], atol=TOL_PARAM)
    if name == "rasch":
        assert float(res.latent["var"].iloc[0]) == pytest.approx(case["variance"], abs=TOL_PARAM)
    else:
        slopes = res.parameters.loc[res.parameters["param"] == "a", "estimate"].to_numpy()
        np.testing.assert_allclose(slopes, case["slopes"], atol=TOL_PARAM)


@pytest.mark.parametrize("name", ["rasch", "2pl"])
def test_standard_errors_equal_finite_difference_hessian(name: str) -> None:
    spec, data = _spec(name)
    res = _fit(name)
    prep = prepare(spec, data, group=None, item_names=None, table=None)
    comp = compile_problem(spec, prep.y, prep.group, prep.table, QUAD)
    design, _, _, _ = _design_matrix(spec, prep.table, int(comp.eta0.shape[0]))
    assert res.item_design is not None
    eta = np.concatenate([res._eta, res.item_design["estimate"].to_numpy()])

    def loglik(e: np.ndarray) -> float:
        return float(marginal_loglik(comp.problem, jnp.asarray(design @ e)))

    n = eta.shape[0]
    hess = np.zeros((n, n))
    step = 1e-4
    for i in range(n):
        for j in range(i, n):

            def at(u: float, v: float, i: int = i, j: int = j) -> float:
                e = eta.copy()
                e[i] += u
                e[j] += v
                return loglik(e)

            value = (at(step, step) - at(step, -step) - at(-step, step) + at(-step, -step)) / (
                4 * step * step
            )
            hess[i, j] = hess[j, i] = value
    want = np.sqrt(np.diag(np.linalg.inv(-hess)))
    k = len(res.item_design)
    np.testing.assert_allclose(res.item_design["se"], want[-k:], rtol=TOL_SE_REL)
    assert res.vcov is not None
    np.testing.assert_allclose(np.sqrt(np.diag(res.vcov)), want[:-k], rtol=TOL_SE_REL)
