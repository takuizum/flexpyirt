"""V65: general Wald tests against mirt ``wald()`` and profile intervals against ``PLCI.mirt()``.

Reference values come from ``validation/r/v65_wald_plci_reference.R`` (DESIGN.md §37, #182):
LSAT7 2PL (three Wald tests and PLCI), a simulated 3PL (PLCI for slopes and intercepts) and LSAT7
Rasch with a free variance (PLCI), 81 points on [-8, 8].

Where mirt's profile search is unreliable the end points are checked through the likelihood
instead: every flexpyirt end point must give the chi-square cut-off on a refit with the parameter
fixed. mirt's PLCI fails on the 3PL guessing parameter, does not converge on one slope (t07.a,
upper), and stops early on t04, whose guessing parameter is on its bound: on both ends of the slope
(a refit at mirt's upper end point is 0.59 deviance units from the maximum, not 3.84) and, since
mirt 1.49, on the lower end of the intercept (0.890; mirt 1.48.5 and flexpyirt give -0.072).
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
import scipy.stats

from flexpyirt import BAEM, FitResult, Model, Quadrature, Rasch, ThreePL, TwoPL, fit
from flexpyirt.items import ItemModel
from tests._reference import check_reference_meta

# mirt reference comparison: nightly and release-PR CI only (CONTRIBUTING.md, "Tests").
pytestmark = pytest.mark.slow

REFERENCE = Path(__file__).parent / "reference" / "v65_wald_plci.json"
QUAD = Quadrature.equispaced(81, bounds=(-8, 8))
_ITEM_MODELS: dict[str, ItemModel] = {"2PL": TwoPL(), "3PL": ThreePL(), "Rasch": Rasch()}
TOL_WALD_REL = 1e-6
TOL_PLCI = {"lsat7": 1e-4, "rasch": 1e-4, "3pl": 1e-2}
EXCLUDED = {  # mirt stops early (see the module docstring)
    ("3pl", "t04.a", "lower"),
    ("3pl", "t04.a", "upper"),
    ("3pl", "t04.d", "lower"),
}
TOL_CUT_OFF = 2e-3


@cache
def _raw() -> dict[str, Any]:
    raw = dict(json.loads(REFERENCE.read_text()))
    check_reference_meta(raw["meta"], require_grid_check=True)
    return raw


def _case(name: str) -> dict[str, Any]:
    return dict(_raw()["cases"][name])


def _data(name: str) -> pd.DataFrame:
    case = _case(name)
    return pd.DataFrame(np.asarray(case["responses"], dtype=float), columns=case["items"])


def _spec(name: str) -> Model:
    case = _case(name)
    return Model.uniform(_ITEM_MODELS[case["itemtype"]], items=case["items"])


@cache
def _fit(name: str) -> FitResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit(_spec(name), _data(name), quadrature=QUAD, method=BAEM(tol=1e-9, max_iter=50000))


def _label(item: str, name: str) -> str:
    if item == "GROUP":
        return {"COV_11": "latent.var", "MEAN_1": "latent.mean"}[name]
    return f"{item}.{ {'a1': 'a'}.get(name, name) }"


@cache
def _profile(name: str) -> pd.DataFrame:
    plci = _case(name)["plci"]
    labels = [_label(i, n) for i, n in zip(plci["item"], plci["name"], strict=True)]
    if name == "3pl":
        labels += [f"{i}.g" for i in _case(name)["items"]]
    return _fit(name).profile_ci(_data(name), params=labels).set_index("parameter")


@pytest.mark.parametrize("index", [0, 1, 2])
def test_wald_matches_mirt(index: int) -> None:
    case = _case("lsat7")
    want = case["wald"][index]
    res = _fit("lsat7")
    estimated = case["estimated"]
    order = [_label(i, n) for i, n in zip(estimated["item"], estimated["name"], strict=True)]
    columns = [res.free_parameter_names.index(o) for o in order]
    mirt_l = np.atleast_2d(np.asarray(want["L"], dtype=float))
    matrix = np.zeros((mirt_l.shape[0], len(res.free_parameter_names)))
    matrix[:, columns] = mirt_l
    out = res.wald(matrix, rhs=want["C"] or None)
    assert out["W"].iloc[0] == pytest.approx(want["W"], rel=TOL_WALD_REL)
    assert out["df"].iloc[0] == want["df"]


@pytest.mark.parametrize("name", ["lsat7", "rasch", "3pl"])
def test_profile_intervals_match_plci(name: str) -> None:
    plci = _case(name)["plci"]
    got = _profile(name)
    for item, par, lower, upper, lower_ok, upper_ok in zip(
        plci["item"],
        plci["name"],
        plci["lower"],
        plci["upper"],
        plci["lower_converged"],
        plci["upper_converged"],
        strict=True,
    ):
        label = _label(item, par)
        if lower_ok and (name, label, "lower") not in EXCLUDED:
            assert got.loc[label, "lower"] == pytest.approx(lower, abs=TOL_PLCI[name]), label
        if upper_ok and (name, label, "upper") not in EXCLUDED:
            assert got.loc[label, "upper"] == pytest.approx(upper, abs=TOL_PLCI[name]), label


def test_3pl_end_points_are_at_the_cut_off() -> None:
    """Every finite, interior 3PL end point gives the cut-off on a refit with it fixed."""
    res = _fit("3pl")
    got = _profile("3pl")
    critical = scipy.stats.chi2.ppf(0.95, 1)
    checked = 0
    for label in ("t04.a", "t04.d", "t07.a", "t07.d", "t01.g"):
        item, param = label.split(".")
        for end, flag in (("lower", "lower_at_bound"), ("upper", "upper_at_bound")):
            value = float(got[end].to_dict()[label])
            if not np.isfinite(value) or bool(got.loc[label, flag]):
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                refit = fit(
                    _spec("3pl").fix(item=item, **{param: value}),
                    _data("3pl"),
                    quadrature=QUAD,
                    method=BAEM(tol=1e-10, max_iter=50000),
                    se=None,
                )
            assert 2 * (res.loglik - refit.loglik) == pytest.approx(critical, abs=TOL_CUT_OFF)
            checked += 1
    assert checked >= 8
