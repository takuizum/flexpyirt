"""Unit tests for item designs (LLTM; DESIGN.md §39, #184). TAM comparison: V67."""

from __future__ import annotations

from functools import cache

import numpy as np
import pandas as pd
import pytest

from flexpyirt import BAEM, FitResult, Model, Normal, Rasch, TwoPL, fit
from flexpyirt.errors import IdentificationError, SpecificationError

ITEMS = [f"i{j}" for j in range(8)]


@cache
def _data() -> pd.DataFrame:
    rng = np.random.default_rng(184)
    q = np.column_stack([np.ones(8), np.tile([0, 1], 4)])
    d = q @ np.array([0.2, -0.7])
    theta = rng.normal(0, 1.0, 1000)
    p = 1 / (1 + np.exp(-(theta[:, None] + d)))
    return pd.DataFrame((rng.random(p.shape) < p).astype(float), columns=ITEMS)


def _design() -> pd.DataFrame:
    return pd.DataFrame({"intercept": np.ones(8), "hard": np.tile([0.0, 1.0], 4)}, index=ITEMS)


@cache
def _fit() -> FitResult:
    spec = Model.uniform(Rasch(), items=ITEMS).with_item_design(_design())
    return fit(spec, _data(), method=BAEM(tol=1e-9))


def test_identity_design_is_the_unstructured_model() -> None:
    plain = fit(Model.uniform(Rasch(), items=ITEMS), _data(), method=BAEM(tol=1e-9))
    eye = pd.DataFrame(np.eye(8), index=ITEMS, columns=[f"b{j}" for j in range(8)])
    structured = fit(
        Model.uniform(Rasch(), items=ITEMS).with_item_design(eye), _data(), method=BAEM(tol=1e-9)
    )
    assert structured.loglik == pytest.approx(plain.loglik, abs=1e-8)
    d_plain = plain.parameters.loc[plain.parameters["param"] == "d"]
    design = structured.item_design
    assert design is not None
    np.testing.assert_allclose(design["estimate"], d_plain["estimate"], atol=1e-6)
    np.testing.assert_allclose(design["se"], d_plain["se"], rtol=1e-6)


def test_result_tables() -> None:
    res = _fit()
    design = res.item_design
    assert design is not None
    assert list(design["feature"]) == ["intercept", "hard"]
    assert design["estimate"].to_numpy()[1] == pytest.approx(-0.7, abs=0.15)
    d_rows = res.parameters[res.parameters["param"] == "d"]
    assert not d_rows["free"].any()
    np.testing.assert_allclose(
        d_rows["estimate"], _design().to_numpy() @ design["estimate"].to_numpy(), rtol=1e-12
    )
    assert np.all(d_rows["se"] > 0)
    assert res.n_params == 2 + 1  # beta + latent variance
    assert res.history["loglik"].diff().dropna().ge(-1e-8).all()  # monotone EM
    scores = res.score(_data())
    assert scores.shape == (len(_data()), 2)


def test_two_pl_slope_design() -> None:
    spec = Model.uniform(TwoPL(), items=ITEMS).with_item_design(
        pd.DataFrame({"a": np.ones(8)}, index=ITEMS), param="a"
    )
    res = fit(spec, _data(), method=BAEM(tol=1e-8))
    design = res.item_design
    assert design is not None and np.isfinite(design["se"].to_numpy()[0])
    a_rows = res.parameters[res.parameters["param"] == "a"]
    np.testing.assert_allclose(a_rows["estimate"], design["estimate"].to_numpy()[0])


def test_errors() -> None:
    base = Model.uniform(Rasch(), items=ITEMS)
    with pytest.raises(SpecificationError, match="unknown items"):
        base.with_item_design(pd.DataFrame({"x": [1.0]}, index=["nope"]))
    with pytest.raises(SpecificationError, match="no parameter"):
        base.with_item_design(_design(), param="g")
    with pytest.raises(SpecificationError, match="DataFrame"):
        base.with_item_design(np.ones((8, 2)))  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="single-group"):
        base.with_groups(a=Normal.standard(), b=Normal.free()).with_item_design(_design())
    collinear = _design().assign(twice=lambda f: 2 * f["hard"])
    with pytest.raises(IdentificationError, match="full column rank"):
        fit(base.with_item_design(collinear), _data())
    with pytest.raises(SpecificationError, match="item design"):
        fit(base.with_item_design(_design()), _data(), se="sandwich")
    with pytest.raises(SpecificationError, match="item design"):
        _fit().to_json()


def test_not_combined_with_latent_regression() -> None:
    with pytest.raises(SpecificationError, match="latent regression"):
        Model.uniform(Rasch(), items=ITEMS).with_latent_regression(["x"]).with_item_design(
            _design()
        )
