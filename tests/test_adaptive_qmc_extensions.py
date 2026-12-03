"""Adaptive QMC beyond the first stage (DESIGN.md §41.11, VALIDATION.md V89).

Two-factor models fitted with ``Quadrature.adaptive_qmc()`` against the same models on a fine
Gauss-Hermite product grid (BA-EM) and against R mirt's EM on a fine grid
(``tests/reference/v89_adaptive_qmc.json`` from ``validation/r/v89_adaptive_qmc_reference.R``):
multiple groups with free latent moments, priors, parameters shared across items, weights and
clusters (sandwich SEs), several starts, and the scoring methods MAP, ML, WLE and PV.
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

from flexpyirt import (
    BAEM,
    GRM,
    BetaPrior,
    FitResult,
    LogNormalPrior,
    Model,
    Normal,
    NormalPrior,
    Quadrature,
    ThreePL,
    TwoPL,
    fit,
)
from flexpyirt.errors import SpecificationError
from flexpyirt.result import ScoreMethod
from tests._reference import check_reference_meta

REFERENCE_FILE = Path(__file__).parent / "reference" / "v89_adaptive_qmc.json"
ITEMS = [f"i{j:02d}" for j in range(10)]
GRID = Quadrature.gauss_hermite(41)
ADAPTIVE = Quadrature.adaptive_qmc()
# Two factors on 2048 adaptive points: estimates against a 41^2 grid (V78b used 2e-2).
TOL_EST = 1e-2
TOL_SE_REL = 3e-2  # measured: 2.4% on V89b (a slope with a prior), the rest below 2%
TOL_LOGLIK = 0.3
TOL_SCORE = 1e-5  # MAP / ML / WLE need no quadrature: the same maximizer from a nearby start


def _simulate(
    n: int, mean: Any, cov: Any, slopes: np.ndarray, d: np.ndarray, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    theta = rng.multivariate_normal(mean, cov, n)
    prob = 1.0 / (1.0 + np.exp(-(theta @ slopes.T + d)))
    y: np.ndarray = (rng.random(prob.shape) < prob).astype(int)
    return y


def _structure() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(5)
    slopes = np.zeros((len(ITEMS), 2))
    slopes[:5, 0] = rng.uniform(1, 2, 5)
    slopes[5:, 1] = rng.uniform(1, 2, 5)
    slopes[4, 1] = 0.6
    return slopes, rng.normal(0, 0.8, len(ITEMS))


@cache
def _two_groups() -> tuple[pd.DataFrame, np.ndarray]:
    slopes, d = _structure()
    y = np.vstack(
        [
            _simulate(1200, [0, 0], [[1, 0.3], [0.3, 1]], slopes, d, 1),
            _simulate(1000, [0.4, -0.2], [[1.3, 0.5], [0.5, 0.8]], slopes, d, 2),
        ]
    )
    return pd.DataFrame(y, columns=ITEMS), np.array(["ref"] * 1200 + ["foc"] * 1000)


def _two_group_model() -> Model:
    return (
        Model.uniform(TwoPL(), items=ITEMS)
        .with_factors({"F1": ITEMS[:5], "F2": ITEMS[4:]})
        .with_groups({"ref": Normal(), "foc": Normal.free()})
        .equal_across_groups(items=ITEMS)
    )


@cache
def _pair(name: str) -> tuple[FitResult, FitResult]:
    """The same model and data fitted on the grid and with adaptive QMC."""
    data, groups = _two_groups()
    kwargs: dict[str, Any] = {}
    if name == "groups":
        model = _two_group_model()
        kwargs["group"] = groups
    elif name == "shared":
        model = (
            Model.uniform(TwoPL(), items=ITEMS)
            .with_factors({"F1": ITEMS[:5], "F2": ITEMS[5:]}, correlated=True)
            .equal_across_items(items=ITEMS[:5], params=["a1"])
            .equal_across_items(items=ITEMS[5:], params=["a2"])
        )
    elif name == "weights":
        model = Model.uniform(TwoPL(), items=ITEMS).with_factors(
            {"F1": ITEMS[:5], "F2": ITEMS[4:]}, correlated=True
        )
        rng = np.random.default_rng(9)
        kwargs["weights"] = rng.uniform(0.5, 2.0, len(data))
        kwargs["cluster"] = np.arange(len(data)) // 20
        kwargs["se"] = "sandwich"
    elif name == "threepl":
        model = Model.uniform(ThreePL(), items=ITEMS).with_factors(
            {"F1": ITEMS[:5], "F2": ITEMS[5:]}
        )
        model = model.prior(param="g", dist=BetaPrior(2, 8))
    else:
        raise AssertionError(name)
    grid = fit(model, data, method=BAEM(tol=1e-8), quadrature=GRID, **kwargs)
    adaptive = fit(model, data, method=BAEM(tol=1e-6), quadrature=ADAPTIVE, **kwargs)
    return grid, adaptive


def _compare(
    grid: FitResult, adaptive: FitResult, tol_est: float = TOL_EST, tol_se: float = TOL_SE_REL
) -> None:
    assert adaptive.converged
    free = grid.parameters["free"].to_numpy(dtype=bool)
    est_g = grid.parameters["estimate"].to_numpy(dtype=float)[free]
    est_a = adaptive.parameters["estimate"].to_numpy(dtype=float)[free]
    se_g = grid.parameters["se"].to_numpy(dtype=float)[free]
    # Within 0.1 SE or tol_est: the 3PL's weakly determined slopes move by up to 0.011 (0.05 SE).
    assert np.all(np.abs(est_a - est_g) <= np.maximum(tol_est, 0.1 * se_g))
    se_a = adaptive.parameters["se"].to_numpy(dtype=float)[free]
    np.testing.assert_allclose(se_a, se_g, rtol=tol_se)
    assert adaptive.loglik == pytest.approx(grid.loglik, abs=TOL_LOGLIK)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["groups", "shared", "weights", "threepl"])
def test_adaptive_matches_the_grid(name: str) -> None:
    grid, adaptive = _pair(name)
    # 3PL: one slope's SE is 3.5% off (measured 2026-12-02); the asymptote makes it sensitive.
    _compare(grid, adaptive, tol_se=4e-2 if name == "threepl" else TOL_SE_REL)
    if name == "threepl":
        assert adaptive.log_posterior == pytest.approx(grid.log_posterior, abs=TOL_LOGLIK)


@pytest.mark.slow
@pytest.mark.parametrize("method", ["EAP", "MAP", "ML", "WLE"])
def test_scores_match_the_grid(method: ScoreMethod) -> None:
    grid, adaptive = _pair("groups")
    data, groups = _two_groups()
    rows = [0, 1, 2, 3, 1500, 1501, 1502]
    got = adaptive.score(data.iloc[rows], group=groups[rows], method=method)
    want = grid.score(data.iloc[rows], group=groups[rows], method=method)
    # EAP carries the quadrature error of both fits; the others the estimation differences only.
    tol = 2e-2 if method == "EAP" else 5e-2
    np.testing.assert_allclose(got.to_numpy(), want.to_numpy(), atol=tol)


@pytest.mark.slow
@pytest.mark.parametrize("method", ["MAP", "ML", "WLE"])
def test_point_scores_equal_the_grid_scorers_at_the_same_estimates(method: ScoreMethod) -> None:
    """MAP, ML and WLE need no quadrature: same parameters, same scores."""
    from dataclasses import replace

    grid, _ = _pair("groups")
    data, groups = _two_groups()
    rows = [0, 1, 2, 3, 1500, 1501, 1502]
    same = replace(grid, _quadrature=ADAPTIVE)
    got = same.score(data.iloc[rows], group=groups[rows], method=method)
    want = grid.score(data.iloc[rows], group=groups[rows], method=method)
    np.testing.assert_allclose(got.to_numpy(), want.to_numpy(), atol=TOL_SCORE)


@pytest.mark.slow
def test_plausible_values_follow_the_adaptive_posterior() -> None:
    _, adaptive = _pair("groups")
    data, groups = _two_groups()
    rows = [0, 1500]
    pv = adaptive.score(
        data.iloc[rows], group=groups[rows], method="PV", key=jax.random.key(0), n_draws=4000
    )
    eap = adaptive.score(data.iloc[rows], group=groups[rows])
    for factor in ("F1", "F2"):
        draws = pv.filter(regex=f"_{factor}$").to_numpy()
        np.testing.assert_allclose(draws.mean(axis=1), eap[f"theta_{factor}"], atol=0.05)
        np.testing.assert_allclose(draws.std(axis=1), eap[f"se_{factor}"], rtol=0.05)
    again = adaptive.score(
        data.iloc[rows], group=groups[rows], method="PV", key=jax.random.key(0), n_draws=4000
    )
    pd.testing.assert_frame_equal(pv, again)


@pytest.mark.slow
def test_several_starts_reach_the_same_maximum() -> None:
    data, groups = _two_groups()
    model = _two_group_model()
    one = _pair("groups")[1]
    many = fit(
        model,
        data,
        group=groups,
        method=BAEM(tol=1e-6),
        quadrature=ADAPTIVE,
        n_starts=3,
        key=jax.random.key(1),
    )
    starts = many.starts
    assert starts is not None and len(starts) == 3 and int(starts["best"].sum()) == 1
    assert many.loglik == pytest.approx(one.loglik, abs=1e-3)
    np.testing.assert_allclose(many._eta, one._eta, atol=1e-3)


def test_unsupported_options_raise() -> None:
    data, _ = _two_groups()
    model = Model.uniform(TwoPL(), items=ITEMS).with_factors({"F1": ITEMS[:5], "F2": ITEMS[5:]})
    with pytest.raises(SpecificationError, match="se="):
        fit(model, data, quadrature=Quadrature.adaptive_qmc(128), se="louis")


# ---- V89: against mirt EM on a fine grid --------------------------------------------------------


@cache
def _reference() -> dict[str, Any]:
    raw: dict[str, Any] = json.loads(REFERENCE_FILE.read_text())
    check_reference_meta(raw["meta"])
    for case in raw["cases"].values():
        check_reference_meta(case["meta"], require_grid_check=True)
    return raw


def _data(case: dict[str, Any]) -> tuple[pd.DataFrame, np.ndarray | None]:
    counts = np.asarray(case["counts"], dtype=int)
    data = pd.DataFrame(np.asarray(case["patterns"], dtype=float), columns=case["items"])
    data = data.loc[data.index.repeat(counts)].reset_index(drop=True)
    groups = None
    if case.get("group") is not None:
        groups = np.repeat(np.asarray(case["group"]), counts)
    return data, groups


@cache
def _mirt_fit(key: str) -> FitResult:
    case = _reference()["cases"][key]
    data, groups = _data(case)
    items = case["items"]
    if key == "multigroup":
        model = (
            Model.uniform(TwoPL(), items=items)
            .with_factors({"F1": items[:5], "F2": items[4:]})
            .with_groups({"ref": Normal(), "foc": Normal.free()})
            .equal_across_groups(items=items)
        )
    else:
        model = (
            Model.uniform(GRM(3), items=items)
            .with_factors({"F1": items[:5], "F2": items[5:]}, correlated=True)
            .prior(param="a1", dist=LogNormalPrior(0.2, 0.5), items=items[:5])
            .prior(param="a2", dist=LogNormalPrior(0.2, 0.5), items=items[5:])
            .prior(param="d1", dist=NormalPrior(1.0, 2.0))
            .prior(param="d2", dist=NormalPrior(-1.0, 2.0))
        )
    return fit(model, data, group=groups, method=BAEM(tol=1e-6), quadrature=ADAPTIVE)


def _mirt_latent(case: dict[str, Any], group: str | None) -> dict[str, float]:
    lat = case["latent"] if group is None else case["latent"][group]
    out = {"mean_1": lat["MEAN_1"], "mean_2": lat["MEAN_2"], "var_1": lat["COV_11"]}
    out["var_2"] = lat["COV_22"]
    out["cor_12"] = lat["COV_21"] / np.sqrt(lat["COV_11"] * lat["COV_22"])
    return out


@pytest.mark.slow
@pytest.mark.parametrize("key", ["multigroup", "priors"])
def test_adaptive_matches_mirt_fine_grid(key: str) -> None:
    case = _reference()["cases"][key]
    res = _mirt_fit(key)
    assert res.converged
    params = res.parameters
    items = params[params["item"].isin(case["items"])].drop_duplicates(["item", "param"])
    items = items.set_index(["item", "param"])
    n = 0
    for item, values in case["params"].items():
        for name, value in values.items():
            if name.endswith("_se") or (item, name) not in items.index:
                continue
            row = items.loc[(item, name)]
            if not bool(row["free"]):
                continue
            assert float(row["estimate"]) == pytest.approx(value, abs=TOL_EST), (item, name)
            assert float(row["se"]) == pytest.approx(values[f"{name}_se"], rel=TOL_SE_REL)
            n += 1
    assert n > 0
    latent = params[params["item"] == "__latent__"]
    groups = ["foc"] if key == "multigroup" else [None]
    for g in groups:
        want = _mirt_latent(case, g)
        sub = latent if g is None else latent[latent["group"] == g]
        for name, value in want.items():
            got = float(sub.loc[sub["param"] == name, "estimate"].iloc[0])
            assert got == pytest.approx(value, abs=TOL_EST), (g, name)
    assert res.loglik == pytest.approx(case["loglik"], abs=TOL_LOGLIK)


def test_default_proposal_scale_widens_for_free_latent_variances() -> None:
    """1.2 with a fixed latent distribution; 1.5 when a variance or correlation is free (§41.11)."""
    from flexpyirt._adaptive import resolve_quadrature
    from flexpyirt._compile import prepare

    data, groups = _two_groups()
    fixed = Model.uniform(TwoPL(), items=ITEMS).with_factors(
        {"F1": ITEMS[:5], "F2": ITEMS[5:]}, correlated=False
    )
    for model, group, scale in [(fixed, None, 1.2), (_two_group_model(), groups, 1.5)]:
        table = prepare(model, data, group=group, item_names=None, table=None).table
        assert resolve_quadrature(ADAPTIVE, model, table).proposal_scale == scale
    explicit = Quadrature.adaptive_qmc(proposal_scale=1.3)
    assert resolve_quadrature(explicit, fixed, table).proposal_scale == 1.3
