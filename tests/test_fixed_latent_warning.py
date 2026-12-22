"""FixedLatentWarning: fixed items while the reference group's moments stay fixed (DESIGN §52)."""

from __future__ import annotations

import warnings
from typing import Any

import jax
import numpy as np
import pandas as pd
import pytest

import flexpyirt as fp
from flexpyirt.errors import FixedLatentWarning

ITEMS = [f"i{j}" for j in range(8)]


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    theta = rng.normal(size=600)
    p = 1.0 / (1.0 + np.exp(-theta[:, None]))
    return pd.DataFrame((rng.random((600, 8)) < p).astype(int), columns=ITEMS)


def _anchored(item_model: fp.items.ItemModel | None = None) -> fp.Model:
    item_model = fp.TwoPL() if item_model is None else item_model
    values = {"d": 0.0} if isinstance(item_model, fp.Rasch) else {"a": 1.0, "d": 0.0}
    return fp.Model.uniform(item_model, items=ITEMS).fix(item="i0", **values)


def _two_factor() -> fp.Model:
    spec = fp.Model.uniform(fp.TwoPL(), items=ITEMS).with_factors({"x": ITEMS[:4], "y": ITEMS[4:]})
    return spec.fix(item="i0", a1=1.0, d=0.0)


def _messages(spec: fp.Model, data: pd.DataFrame, **kwargs: Any) -> list[warnings.WarningMessage]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fp.fit(spec, data, se=None, progress=False, **kwargs)
    return [w for w in caught if issubclass(w.category, FixedLatentWarning)]


@pytest.mark.parametrize(
    ("item_model", "held"), [(fp.TwoPL(), "mean=0, var=1."), (fp.Rasch(), "mean=0.")]
)
def test_warns_at_the_caller(item_model: fp.items.ItemModel, held: str, data: pd.DataFrame) -> None:
    [w] = _messages(_anchored(item_model), data)
    assert held in str(w.message)
    assert "with_latent(Normal.free())" in str(w.message)
    assert w.filename == __file__


@pytest.mark.parametrize(
    "spec",
    [
        _anchored().with_latent(fp.Normal.free()),
        _anchored().with_latent(fp.EmpiricalHistogram()),
        fp.Model.uniform(fp.TwoPL(), items=ITEMS),
        fp.Model.uniform(fp.TwoPL(), items=ITEMS).fix(item="i0", d=0.0),
    ],
    ids=["free", "histogram", "nothing_fixed", "intercept_only"],
)
def test_no_warning(spec: fp.Model, data: pd.DataFrame) -> None:
    quad = fp.Quadrature.equispaced(31)
    assert not _messages(spec, data, quadrature=quad)


@pytest.mark.slow
def test_multidimensional_names_the_factor_and_the_table(data: pd.DataFrame) -> None:
    spec = _two_factor()
    [w] = _messages(spec, data)
    assert "mean_1=0, var_1=1." in str(w.message)
    assert "parameter_table()" in str(w.message)

    table = spec.parameter_table(data)
    table.loc[table["param"].isin(["mean_1", "var_1"]), "free"] = True
    assert not _messages(spec, data, table=table)


@pytest.mark.slow
def test_mhrm_warns_at_the_caller(data: pd.DataFrame) -> None:
    [w] = _messages(_two_factor(), data, method=fp.MHRM(), key=jax.random.key(0))
    assert w.filename == __file__
