"""Exploratory MIRT with 3PL, 4PL and nominal items against R mirt (VALIDATION.md V88).

Reference ``tests/reference/v88_exploratory_items.json`` comes from
``validation/r/v88_exploratory_items_reference.R``: ``mirt(data, 2, itemtype = )`` on the same
31-point product grid per dimension on [-6, 6], ``TOL = 1e-8``, ``SE.type = "Oakes"``, with
mirt's echelon identification on the last item (flexpyirt's default anchor), as V75. mirt's
asymptotes are converted to the natural scale in the script (DESIGN.md §41.3).

Rotated loadings are compared with ``summary(rotate = )``; for nominal items both sides multiply
the slopes by :math:`\\sqrt{(K-1)\\,1.702}\\,\\max_k\\mathrm{ak}_k/(K-1)` before standardizing
(mirt's ``Lambdas()``, DESIGN.md §41.6). Rotated slopes and EAPs are compared for 3PL and 4PL
only: for nominal items mirt's ``coef(rotate = )`` and ``fscores()`` use a model rebuilt from
those loadings (as for GPCM; issue #20, item 26).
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

from flexpyirt import BAEM, BetaPrior, FitResult, FourPL, Model, Nominal, Quadrature, ThreePL, fit
from tests._reference import check_reference_meta

# mirt reference comparison: nightly and release-PR CI only (CONTRIBUTING.md, "Tests").
pytestmark = pytest.mark.slow

REFERENCE_FILE = Path(__file__).parent / "reference" / "v88_exploratory_items.json"
# mirt's EM does not reach the maximum for the exploratory 4PL (it stops after 55 cycles at a log
# posterior 0.018 below flexpyirt's; with optimizer = "NR" it warns that the log-likelihood may
# still be increasing; checked 2026-12-02), so the 4PL is compared on the log posterior and
# rotation-invariant quantities only (test_4pl_reaches_at_least_mirts_maximum).
CASES = ["3pl_2d", "nominal_2d"]
TOL_4PL_LOGPOST = 0.1
TOL_4PL_ASYMPTOTE = 0.05
TOL_PARAM = 1e-4
TOL_LOGLIK_REL = 1e-6
TOL_SE_REL = 1e-3
TOL_ROTATED = 1e-4
TOL_PROMAX = 1e-3
TOL_EAP = 1e-4

ROTATIONS: dict[str, dict[str, Any]] = {
    "oblimin": {"rotation": "oblimin"},
    "geominQ": {"rotation": "geomin"},
    "varimax": {"rotation": "varimax"},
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
    return {"3PL": ThreePL(), "4PL": FourPL(), "nominal": Nominal(n_cat)}[case["meta"]["itemtype"]]


@cache
def _fit(key: str) -> FitResult:
    case = _case(key)
    data = pd.DataFrame(np.asarray(case["patterns"], dtype=float), columns=case["items"])
    data = data.loc[data.index.repeat(np.asarray(case["counts"], dtype=int))]
    spec = Model.uniform(_item_model(case), items=case["items"]).with_exploratory_factors(2)
    for param, (a, b) in (case["meta"].get("beta_priors") or {}).items():
        spec = spec.prior(param=param, dist=BetaPrior(a, b))
    lo, hi = case["meta"]["theta_lim"]
    quadrature = Quadrature.equispaced(case["meta"]["quadpts"], bounds=(lo, hi))
    method = BAEM(tol=1e-8, max_iter=50_000, squarem=True)
    return fit(spec, data, method=method, quadrature=quadrature)


def _as_list(value: Any) -> list[Any]:
    """jsonlite writes a vector of length one as a scalar."""
    return value if isinstance(value, list) else [value]


def _mirt_signs(case: dict[str, Any]) -> np.ndarray:
    """Reflections of mirt's unrotated factors relative to flexpyirt's (positive column sums)."""
    slopes = np.array([[case["params"][i][f"a{m + 1}"] for m in range(2)] for i in case["items"]])
    return np.where(slopes.sum(axis=0) < 0.0, -1.0, 1.0)


def _row_signs(key: str) -> np.ndarray:
    """mirt reflects a nominal item's loadings by the sign of its first slope (K > 2)."""
    res = _fit(key)
    if _case(key)["meta"]["itemtype"] != "nominal":
        return np.ones(len(res._model.item_names))
    return np.sign(res.items["a1"].to_numpy(dtype=float))


@pytest.mark.parametrize("key", CASES)
def test_unrotated_fit_matches_mirt(key: str) -> None:
    case = _case(key)
    res = _fit(key)
    assert res.converged
    sign = _mirt_signs(case)
    params = res.parameters.set_index(["item", "param"])
    fixed = set(
        zip(
            _as_list(case["fixed_zero"]["item"]),
            _as_list(case["fixed_zero"]["param"]),
            strict=True,
        )
    )
    n_compared = 0
    for item in case["items"]:
        for name, value in case["params"][item].items():
            if name.endswith("_se"):
                continue
            row = params.loc[(item, name)]
            if (item, name) in fixed:
                assert not bool(row["free"]) and float(row["estimate"]) == 0.0, (item, name)
                continue
            is_slope = name.startswith("a") and name[1:].isdigit()
            flip = sign[int(name[1:]) - 1] if is_slope else 1.0
            assert float(row["estimate"]) == pytest.approx(flip * value, abs=TOL_PARAM), (
                item,
                name,
            )
            se_ref = case["params"][item].get(f"{name}_se")
            if se_ref is not None:
                assert float(row["se"]) == pytest.approx(se_ref, rel=TOL_SE_REL), (item, name)
            n_compared += 1
    assert n_compared == int(params["free"].sum())
    assert res.loglik == pytest.approx(case["loglik"], rel=TOL_LOGLIK_REL)


@pytest.mark.parametrize("key", CASES)
def test_unrotated_loadings_match_mirt(key: str) -> None:
    case = _case(key)
    lo = _fit(key).loadings(rotation="none")
    ref = np.asarray(case["rotated"]["none"]["loadings"])
    got = lo.pattern.to_numpy() * _row_signs(key)[:, None]
    got = got * np.sign(np.sum(got * ref, axis=0))
    np.testing.assert_allclose(got, ref, atol=TOL_ROTATED)
    np.testing.assert_allclose(
        lo.communality.to_numpy(), case["rotated"]["none"]["h2"], atol=TOL_ROTATED
    )


@pytest.mark.parametrize("key", CASES)
@pytest.mark.parametrize("mirt_rotation", list(ROTATIONS))
def test_rotations_match_mirt(key: str, mirt_rotation: str) -> None:
    case = _case(key)
    ref = case["rotated"][mirt_rotation]
    kwargs = dict(ROTATIONS[mirt_rotation])
    rotation = kwargs.pop("rotation")
    res = _fit(key)
    lo = res.loadings(rotation=rotation, **kwargs)
    tol = TOL_PROMAX if mirt_rotation == "promax" else TOL_ROTATED
    pattern = lo.pattern.to_numpy() * _row_signs(key)[:, None]
    # mirt reflects nominal rows (by the sign of a1) before it reflects each column so that its
    # largest absolute loading is positive; redo the column reflection after the row signs.
    top = pattern[np.argmax(np.abs(pattern), axis=0), np.arange(pattern.shape[1])]
    column = np.where(top < 0.0, -1.0, 1.0)
    pattern = pattern * column
    phi = lo.phi.to_numpy() * np.outer(column, column)
    np.testing.assert_allclose(pattern, np.asarray(ref["loadings"]), atol=tol)
    np.testing.assert_allclose(phi, np.asarray(ref["phi"]), atol=tol)
    np.testing.assert_allclose(lo.communality.to_numpy(), np.asarray(ref["h2"]), atol=TOL_ROTATED)
    if "slopes" not in ref:
        return  # nominal: mirt's coef(rotate = ) / fscores() use a rebuilt model (docstring)
    rotated = res.rotate(rotation, se=False, **kwargs)
    assert rotated.loglik == res.loglik
    slopes = rotated.items[["a1", "a2"]].to_numpy(dtype=float)
    np.testing.assert_allclose(slopes, np.asarray(ref["slopes"]), atol=10 * tol)
    patterns = pd.DataFrame(np.asarray(case["eap_patterns"], dtype=float), columns=case["items"])
    scores = rotated.score(patterns, method="EAP")
    eap = scores[["theta_F1", "theta_F2"]].to_numpy()
    np.testing.assert_allclose(
        eap, np.asarray(ref["eap"]), atol=2 * tol if mirt_rotation == "promax" else TOL_EAP
    )


def test_4pl_reaches_at_least_mirts_maximum() -> None:
    from flexpyirt import _core
    from flexpyirt._compile import compile_problem

    case = _case("4pl_2d")
    res = _fit("4pl_2d")
    assert res.converged
    sign = _mirt_signs(case)
    table = res.parameters.copy()
    for k, (item, param) in enumerate(zip(table["item"], table["param"], strict=True)):
        value = case["params"].get(item, {}).get(param)
        if value is None:
            continue
        flip = sign[int(param[1:]) - 1] if param.startswith("a") and param[1:].isdigit() else 1.0
        table.loc[k, "value"] = flip * value
    free = table[table["free"].astype(bool)]
    eta_mirt = np.zeros(len(res._eta))
    eta_mirt[free["free_id"].to_numpy()] = free["value"].to_numpy(dtype=float)
    counts = np.asarray(case["counts"], dtype=int)
    y = np.repeat(np.asarray(case["patterns"], dtype=int), counts, axis=0)
    problem = compile_problem(
        res._model, y, np.zeros(len(y), dtype=int), res.parameters, res._quadrature
    ).problem
    loglik_mirt = float(_core.marginal_loglik(problem, jnp.asarray(eta_mirt)))
    # mirt's estimates reproduce its own log-likelihood: the parameters are mapped correctly.
    assert loglik_mirt == pytest.approx(case["loglik"], abs=1e-6)
    logpost_mirt = float(_core.log_posterior(problem, jnp.asarray(eta_mirt)))
    assert logpost_mirt - 1e-6 <= res.log_posterior <= logpost_mirt + TOL_4PL_LOGPOST
    # Asymptotes and intercepts are close. The slopes are not: the posterior is flat along them
    # (A A^T differs by up to 25% where slopes reach 3) and mirt stopped short of the maximum.
    estimates = res.parameters.set_index(["item", "param"])["estimate"].astype(float)
    for item in case["items"]:
        for name in ("g", "u", "d"):
            got = float(estimates.loc[(item, name)])
            assert got == pytest.approx(case["params"][item][name], abs=TOL_4PL_ASYMPTOTE)
