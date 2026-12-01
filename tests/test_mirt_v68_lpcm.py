"""V68: LPCM and designs on several parameters against TAM (VALIDATION.md V68, DESIGN.md §39).

Reference values come from ``validation/r/v68_lpcm_reference.R`` (#184), 81 nodes on [-8, 8]:

- ``pcm``: a linear partial credit model, 10 PCM items with 4 categories whose category intercepts
  are a location in two item features plus two common steps, latent variance free
  (``tam.mml(A = )``);
- ``gpcm``: 8 GPCM items with 3 categories, free slopes and designed intercepts
  (``tam.mml.2pl(A = , irtmodel = "GPCM")``);
- ``multi``: a 2PL whose intercepts follow a design and whose slopes are shared within two groups,
  written as one design on both ``a`` and ``d`` (``tam.mml.2pl(irtmodel = "2PL.groups")``).

Estimates, slopes, the latent variance and the log-likelihood are compared with TAM. As in V67,
TAM's ``se.xsi`` are not the inverse observed information, so the standard errors are checked
against a central-difference Hessian of the marginal log-likelihood in the design
parameterization.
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

from flexpyirt import BAEM, GPCM, PCM, FitResult, Model, Quadrature, TwoPL, fit
from flexpyirt._compile import compile_problem, prepare
from flexpyirt._core import marginal_loglik
from flexpyirt.item_design import _design_matrix
from flexpyirt.items import ItemModel
from tests._reference import check_reference_meta

# Reference comparison: nightly and release-PR CI only (CONTRIBUTING.md, "Tests").
pytestmark = pytest.mark.slow

REFERENCE = Path(__file__).parent / "reference" / "v68_lpcm.json"
QUAD = Quadrature.equispaced(81, bounds=(-8, 8))
CASES = ["pcm", "gpcm", "multi"]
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
    rows = case["design"]
    design = pd.DataFrame(
        [row["values"] for row in rows],
        index=pd.MultiIndex.from_tuples([(row["item"], row["param"]) for row in rows]),
        columns=case["features"],
    )
    models: dict[str, ItemModel] = {
        "pcm": PCM(n_categories=case["n_categories"]),
        "gpcm": GPCM(n_categories=case["n_categories"]),
        "multi": TwoPL(),
    }
    item_model = models[name]
    data = pd.DataFrame(np.asarray(case["responses"], dtype=float), columns=case["items"])
    return Model.uniform(item_model, items=case["items"]).with_item_design(design), data


@cache
def _fit(name: str) -> FitResult:
    spec, data = _spec(name)
    return fit(spec, data, quadrature=QUAD, method=BAEM(tol=1e-10, max_iter=50000))


@pytest.mark.parametrize("name", CASES)
def test_estimates_match_tam(name: str) -> None:
    case = _raw()["cases"][name]
    res = _fit(name)
    assert res.converged
    assert res.loglik == pytest.approx(case["loglik"], abs=TOL_LOGLIK)
    design = res.item_design
    assert design is not None
    np.testing.assert_allclose(design["estimate"], case["beta"], atol=TOL_PARAM)
    if name == "pcm":
        assert float(res.latent["var"].iloc[0]) == pytest.approx(case["variance"], abs=TOL_PARAM)
    if name == "gpcm":
        slopes = res.parameters.loc[res.parameters["param"] == "a", "estimate"].to_numpy()
        np.testing.assert_allclose(slopes, case["slopes"], atol=TOL_PARAM)
    # Every structured parameter is a derived row equal to q' beta.
    params = res.parameters.set_index(["item", "param"])
    for row in case["design"]:
        key = (row["item"], row["param"])
        assert not params.loc[key, "free"]
        assert params.loc[key, "estimate"] == pytest.approx(
            float(np.dot(row["values"], design["estimate"])), abs=1e-12
        )


@pytest.mark.parametrize("name", CASES)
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
    if n > k:
        assert res.vcov is not None
        np.testing.assert_allclose(np.sqrt(np.diag(res.vcov)), want[:-k], rtol=TOL_SE_REL)


def test_json_round_trip() -> None:
    res = _fit("pcm")
    loaded = FitResult.from_json(res.to_json())
    pd.testing.assert_frame_equal(loaded.parameters, res.parameters, check_exact=True)
    assert loaded.item_design is not None and res.item_design is not None
    pd.testing.assert_frame_equal(loaded.item_design, res.item_design, check_exact=True)
