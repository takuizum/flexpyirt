"""Exploratory MIRT specification, identification and starting values (DESIGN.md §41.2–§41.4)."""

from __future__ import annotations

import json
from functools import cache

import numpy as np
import pandas as pd
import pytest

from flexpyirt import BAEM, GPCM, GRM, FitResult, Model, Normal, Rasch, ThreePL, TwoPL, fit
from flexpyirt._compile import build_table, exploratory_slope_starts
from flexpyirt.errors import FlexpyirtWarning, SpecificationError

ITEMS = [f"i{j}" for j in range(8)]


def _model(n_factors: int = 2, **kwargs: object) -> Model:
    return Model.uniform(TwoPL(), items=ITEMS).with_exploratory_factors(n_factors, **kwargs)


@cache
def _two_factor_data(n: int = 1000, seed: int = 3) -> tuple[pd.DataFrame, np.ndarray]:
    """Simulated 2PL responses with two correlated clusters and small cross-loadings."""
    rng = np.random.default_rng(seed)
    slopes = np.zeros((len(ITEMS), 2))
    slopes[:4, 0] = rng.uniform(1.2, 2.0, 4)
    slopes[4:, 1] = rng.uniform(1.2, 2.0, 4)
    slopes[:, 0] += 0.3
    d = rng.normal(0.0, 0.8, len(ITEMS))
    theta = rng.standard_normal((n, 2))
    prob = 1.0 / (1.0 + np.exp(-(theta @ slopes.T + d)))
    y = (rng.random(prob.shape) < prob).astype(int)
    return pd.DataFrame(y, columns=ITEMS), slopes


# ---- specification -------------------------------------------------------------------------


def test_echelon_pattern_default_anchors() -> None:
    model = _model(3)
    assert model.exploratory
    assert model.factor_names == ("F1", "F2", "F3")
    # As mirt: the last item loads on F1 only, the one before it on F1 and F2.
    assert model.anchor_items == ("i7", "i6")
    assert model.factors is not None
    assert model.factors[0][1] == tuple(ITEMS)
    assert model.factors[1][1] == tuple(ITEMS[:7])
    assert model.factors[2][1] == tuple(ITEMS[:6])
    assert not model.correlated_factors
    assert model.item_factors("i7") == (0,)
    assert model.item_factors("i6") == (0, 1)
    assert model.item_factors("i5") == (0, 1, 2)


def test_user_anchors() -> None:
    model = _model(3, anchors=["i5", "i2"])
    assert model.anchor_items == ("i5", "i2")
    assert model.item_factors("i5") == (0,)
    assert model.item_factors("i2") == (0, 1)
    assert model.item_factors("i0") == (0, 1, 2)


def test_echelon_zeros_are_the_only_fixed_slopes() -> None:
    data, _ = _two_factor_data()
    table = build_table(_model(2), data.to_numpy())
    slopes = table[table["param"].isin(["a1", "a2"])]
    fixed = slopes[~slopes["free"].astype(bool)]
    assert list(zip(fixed["item"], fixed["param"], strict=True)) == [("i7", "a2")]
    assert float(fixed["value"].iloc[0]) == 0.0


@pytest.mark.parametrize("item_model", [GRM(4), GPCM(3)])
def test_polytomous_items_accepted(item_model: object) -> None:
    model = Model.uniform(item_model, items=ITEMS).with_exploratory_factors(2)  # type: ignore[arg-type]
    assert model.exploratory


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda: _model(1), "2 to 5 factors"),
        (lambda: _model(6), "2 to 5 factors"),
        (lambda: _model(True), "integer"),  # type: ignore[arg-type]
        (lambda: Model.uniform(TwoPL(), items=ITEMS[:3]).with_exploratory_factors(3), "at least 4"),
        (lambda: _model(3, anchors=["i1"]), "2 distinct items"),
        (lambda: _model(3, anchors=["i1", "i1"]), "2 distinct items"),
        (lambda: _model(2, anchors="i1"), "single string"),
        (lambda: _model(2, anchors=["nope"]), "Unknown items"),
        (
            lambda: Model.uniform(Rasch(), items=ITEMS).with_exploratory_factors(2),
            "2PL, GRM and GPCM",
        ),
        (
            lambda: Model.uniform(ThreePL(), items=ITEMS).with_exploratory_factors(2),
            "2PL, GRM and GPCM",
        ),
        (
            lambda: _model(2).with_groups({"a": Normal(), "b": Normal()}),
            "multiple groups",
        ),
        (lambda: _model(2).fix(item="i3", a1=1.0), "cannot be fixed"),
        (
            lambda: _model(2).equal_across_items(items=["i1", "i2"], params=["a1"]),
            "constrained equal",
        ),
        (lambda: _model(2).with_factors({"x": ["i0"], "y": None}), "exploratory"),
        (
            lambda: (
                Model.uniform(TwoPL(), items=ITEMS)
                .with_factors({"x": ITEMS[:4], "y": ITEMS[4:]})
                .with_exploratory_factors(2)
            ),
            "already has a factor structure",
        ),
        (
            lambda: (
                Model.uniform(TwoPL(), items=ITEMS)
                .with_latent(Normal.free())
                .with_exploratory_factors(2)
            ),
            "N\\(0, I\\)",
        ),
    ],
)
def test_invalid_specifications(build: object, match: str) -> None:
    with pytest.raises(SpecificationError, match=match):
        build()  # type: ignore[operator]


def test_intercepts_and_priors_allowed() -> None:
    model = _model(2).fix(item="i3", d=0.5)
    assert model.exploratory


# ---- starting values -----------------------------------------------------------------------


def test_starting_slopes_echelon_and_close_to_truth() -> None:
    data, slopes = _two_factor_data(n=3000)
    start = exploratory_slope_starts(_model(2), data.to_numpy())
    assert start is not None
    assert start[7, 1] == 0.0
    assert start[7, 0] > 0.0
    assert start[:, 1].sum() > 0.0
    # Rotation-invariant comparison with the generating slopes: the normal-ogive conversion is
    # approximate, so only the structure of A A^T is checked, not its scale.
    upper = np.triu_indices(len(ITEMS))
    implied, true = (start @ start.T)[upper], (slopes @ slopes.T)[upper]
    assert np.corrcoef(implied, true)[0, 1] > 0.9


def test_starting_slopes_user_anchors() -> None:
    data, _ = _two_factor_data()
    model = Model.uniform(TwoPL(), items=ITEMS).with_exploratory_factors(3, anchors=["i6", "i3"])
    start = exploratory_slope_starts(model, data.to_numpy())
    assert start is not None
    assert start[6, 1] == start[6, 2] == 0.0
    assert start[3, 2] == 0.0
    assert start[6, 0] > 0.0
    assert start[3, 1] > 0.0


def test_fallback_when_efa_fails() -> None:
    # Three factors for four items leave the EFA with negative degrees of freedom.
    data, _ = _two_factor_data()
    model = Model.uniform(TwoPL(), items=ITEMS[:4]).with_exploratory_factors(3)
    y = data[ITEMS[:4]].to_numpy()
    assert exploratory_slope_starts(model, y) is None
    with pytest.warns(FlexpyirtWarning, match="confirmatory default starts"):
        table = build_table(model, y)
    assert np.all(np.isfinite(table["value"].to_numpy(dtype=float)))


# ---- fitting and JSON ----------------------------------------------------------------------


@cache
def _fit(anchors: tuple[str, ...] | None = None) -> FitResult:
    data, _ = _two_factor_data()
    model = _model(2, anchors=anchors)
    return fit(model, data, method=BAEM(tol=1e-7))


@pytest.mark.slow
def test_anchor_choice_does_not_change_the_fit() -> None:
    default = _fit()
    other = _fit(("i2",))
    assert default.converged and other.converged
    assert other.loglik == pytest.approx(default.loglik, abs=1e-5)

    def slope_matrix(res: FitResult) -> np.ndarray:
        return res.items[["a1", "a2"]].to_numpy(dtype=float)

    a, b = slope_matrix(default), slope_matrix(other)
    np.testing.assert_allclose(a @ a.T, b @ b.T, atol=2e-3)
    np.testing.assert_allclose(
        default.items["d"].to_numpy(dtype=float), other.items["d"].to_numpy(dtype=float), atol=1e-3
    )


@pytest.mark.slow
def test_json_round_trip() -> None:
    res = _fit()
    payload = json.loads(res.to_json())
    assert payload["model"]["exploratory"] is True
    loaded = FitResult.from_json(res.to_json())
    assert loaded._model.exploratory
    assert loaded._model.anchor_items == ("i7",)
    assert loaded.loglik == res.loglik

    payload["model"]["factors"][1]["items"] = ITEMS
    with pytest.raises(SpecificationError, match="echelon"):
        FitResult.from_json(json.dumps(payload))
