"""MH-RM with multiple groups against R mirt (VALIDATION.md V90, DESIGN.md §42).

Reference ``tests/reference/v90_mhrm_multigroup.json`` comes from
``validation/r/v90_mhrm_multigroup_reference.R``: a two-group confirmatory 2PL with two correlated
factors (every item equal across groups, the focal group's means, variances and covariance free),
fitted by mirt's ``multipleGroup(method = "MHRM")`` with three seeds and by mirt's EM on a 41-point
grid per dimension (``SE.type = "Oakes"``). flexpyirt's MH-RM estimates are compared with the EM
maximum within a Monte Carlo tolerance (as V74) and with the spread of mirt's own MH-RM runs; its
Louis SEs with the Oakes SEs (mirt's MH-RM SEs are not used; VALIDATION.md, V74).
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

from flexpyirt import MHRM, FitResult, Model, Normal, TwoPL, fit
from tests._reference import check_reference_meta

pytestmark = pytest.mark.slow

REFERENCE_FILE = Path(__file__).parent / "reference" / "v90_mhrm_multigroup.json"
# Monte Carlo error of the MH-RM estimate (as V74): 0.06 or one SE of the EM estimate, whichever
# is larger. Measured 2026-12-02: the focal var_1 (SE 0.133) is 0.035-0.086 low over three seeds,
# mirt's own MH-RM seeds 0.02-0.12 off; at the EM maximum the sampler-averaged complete-data score
# moves var_1 by only 0.0016 (one Newton step), so this is Monte Carlo error, not a bias.
TOL_EST = 0.06
# Louis SEs are taken at the MH-RM estimate, so they inherit its Monte Carlo error (the focal
# var_1's SE is 12% low where its estimate is 0.07 low); at the EM maximum the Louis SEs agree
# with Oakes within 2.4% (tests/test_mhrm.py).
TOL_SE_REL = 0.2


@cache
def _reference() -> dict[str, Any]:
    raw: dict[str, Any] = json.loads(REFERENCE_FILE.read_text())
    check_reference_meta(raw["meta"], require_grid_check=True)
    return raw


@cache
def _fit(seed: int) -> FitResult:
    ref = _reference()
    counts = np.asarray(ref["counts"], dtype=int)
    items = ref["items"]
    data = pd.DataFrame(np.asarray(ref["patterns"], dtype=float), columns=items)
    data = data.loc[data.index.repeat(counts)].reset_index(drop=True)
    groups = np.repeat(np.asarray(ref["group"]), counts)
    model = (
        Model.uniform(TwoPL(), items=items)
        .with_factors({"F1": items[:5], "F2": items[4:]})
        .with_groups({"ref": Normal(), "foc": Normal.free()})
        .equal_across_groups(items=items)
    )
    return fit(model, data, group=groups, method=MHRM(), key=jax.random.key(seed))


def _ours(res: FitResult) -> dict[str, tuple[float, float]]:
    """Free parameters in mirt's names: item slopes/intercepts and the focal group's moments."""
    p = res.parameters
    out: dict[str, tuple[float, float]] = {}
    for item, param, est, se in zip(
        p.loc[p["group"] == "ref", "item"],
        p.loc[p["group"] == "ref", "param"],
        p.loc[p["group"] == "ref", "estimate"],
        p.loc[p["group"] == "ref", "se"],
        strict=True,
    ):
        if item != "__latent__" and bool(np.isfinite(se)):
            out[f"{item}.{param}"] = (float(est), float(se))
    lat = p[(p["group"] == "foc") & (p["item"] == "__latent__")].set_index("param")
    for m in (1, 2):
        out[f"MEAN_{m}"] = (
            float(lat.at[f"mean_{m}", "estimate"]),
            float(lat.at[f"mean_{m}", "se"]),
        )
        out[f"COV_{m}{m}"] = (
            float(lat.at[f"var_{m}", "estimate"]),
            float(lat.at[f"var_{m}", "se"]),
        )
    cov = float(lat.at["cor_12", "estimate"]) * np.sqrt(
        float(lat.at["var_1", "estimate"]) * float(lat.at["var_2", "estimate"])
    )
    out["COV_21"] = (cov, float("nan"))
    return out


def _mirt(coef: dict[str, Any]) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    for item, values in coef["ref"].items():
        if item == "GroupPars":
            continue
        for name in ("a1", "a2", "d"):
            se = values.get(f"{name}_se")
            if se is not None:
                out[f"{item}.{name}"] = (float(values[name]), float(se))
    group = coef["foc"]["GroupPars"]
    for name in ("MEAN_1", "MEAN_2", "COV_11", "COV_22", "COV_21"):
        se = group.get(f"{name}_se")
        out[name] = (float(group[name]), float("nan") if se is None else float(se))
    return out


def _mirt_estimates(coef: dict[str, Any]) -> dict[str, float]:
    """Estimates only (mirt's MH-RM runs do not report every SE)."""
    out = {
        f"{item}.{name}": float(values[name])
        for item, values in coef["ref"].items()
        if item != "GroupPars"
        for name in ("a1", "a2", "d")
        if name in values
    }
    group = coef["foc"]["GroupPars"]
    for name in ("MEAN_1", "MEAN_2", "COV_11", "COV_22", "COV_21"):
        out[name] = float(group[name])
    return out


@pytest.mark.parametrize("seed", [0, 1])
def test_mhrm_two_groups_against_mirt_em(seed: int) -> None:
    res = _fit(seed)
    assert res.converged and res.se_method == "louis"
    ours = _ours(res)
    em = _mirt(_reference()["em"]["coef"])
    assert set(ours) == set(em)
    for name, (est, se) in ours.items():
        se_em = em[name][1] if np.isfinite(em[name][1]) else 0.0
        assert est == pytest.approx(em[name][0], abs=max(TOL_EST, se_em)), name
        if np.isfinite(se) and np.isfinite(em[name][1]):
            assert se == pytest.approx(em[name][1], rel=TOL_SE_REL), name
    # The log-likelihood on the product grid at the MH-RM estimate is below the EM maximum.
    loglik_em = _reference()["em"]["loglik"]
    # Each estimate is off by a few tenths of an SE: about 0.05 per parameter (test_mhrm.py).
    assert loglik_em - max(0.5, 0.05 * res.n_params) < res.loglik <= loglik_em + 1e-6


def test_mhrm_two_groups_within_mirt_mhrm_spread() -> None:
    """flexpyirt's estimates are as close to the EM maximum as mirt's own MH-RM runs are."""
    em = _mirt(_reference()["em"]["coef"])
    mirt_runs = [_mirt_estimates(run["coef"]) for run in _reference()["mhrm"]]
    assert all(run["converged"] for run in _reference()["mhrm"])
    mirt_err = max(abs(run[k] - em[k][0]) for run in mirt_runs for k in em)
    ours_err = max(abs(_ours(_fit(s))[k][0] - em[k][0]) for s in (0, 1) for k in em)
    assert ours_err <= max(1.5 * mirt_err, TOL_EST)
