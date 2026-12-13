"""Item names and response column labels must be ``str`` (#285, DESIGN.md §15.51)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from flexpyirt import Model, TwoPL, fit
from flexpyirt._compile import coerce_responses
from flexpyirt.errors import SpecificationError


def _responses(n_items: int = 3, n_persons: int = 500) -> np.ndarray:
    """2PL responses (a = 1.2, d = 0), so that the fit below converges."""
    rng = np.random.default_rng(285)
    theta = rng.normal(size=(n_persons, 1))
    prob = 1.0 / (1.0 + np.exp(-1.2 * theta))
    return (rng.random((n_persons, n_items)) < prob).astype(int)


NON_STR_COLUMNS = [
    pytest.param([33, 4, 5], id="int"),
    pytest.param([1, "x", 2], id="mixed"),
    pytest.param([1, "1", 2], id="int-and-str-same-digits"),
    pytest.param(pd.MultiIndex.from_tuples([("a", 1), ("a", 2), ("b", 1)]), id="multiindex"),
]


@pytest.mark.parametrize("columns", NON_STR_COLUMNS)
def test_model_rejects_non_str_item_names(columns: Any) -> None:
    with pytest.raises(SpecificationError, match=r"Item names must be str.*\((int|tuple)\)"):
        Model.uniform(TwoPL(), items=columns)


def test_from_items_rejects_non_str_keys() -> None:
    with pytest.raises(SpecificationError, match=r"Item names must be str; got .*1 \(int\)"):
        Model.from_items({1: TwoPL(), "b": TwoPL()})  # type: ignore[dict-item]


def test_direct_construction_rejects_non_str_names() -> None:
    with pytest.raises(SpecificationError, match="Item names must be str"):
        Model(items=((1, TwoPL()),))  # type: ignore[arg-type]


@pytest.mark.parametrize("columns", NON_STR_COLUMNS)
def test_response_frame_rejects_non_str_columns(columns: Any) -> None:
    df = pd.DataFrame(_responses(), columns=columns)
    model = Model.uniform(TwoPL(), items=["a", "b", "c"])  # column labels are checked first
    with pytest.raises(SpecificationError, match=r"labels must be str.*rename\(columns=str\)"):
        coerce_responses(df, model)


def test_item_names_argument_rejects_non_str() -> None:
    model = Model.uniform(TwoPL(), items=["a", "b", "c"])
    with pytest.raises(SpecificationError, match=r"item_names must be str; .* 1 \(int\)"):
        coerce_responses(_responses(), model, item_names=[1, 2, 3])  # type: ignore[list-item]


def test_from_bank_rejects_non_str_item_labels() -> None:
    model = Model.uniform(TwoPL(), items=["1", "2"])
    bank = pd.DataFrame({"item": [1, 2], "a": [1.0, 1.2], "d": [0.0, 0.3]})
    with pytest.raises(SpecificationError, match=r"'item' column must be str.*astype"):
        model.fix_from(bank)


def test_numpy_str_labels_are_accepted() -> None:
    names = np.array(["a", "b", "c"])
    model = Model.uniform(TwoPL(), items=names)
    assert model.item_names == ("a", "b", "c")
    assert all(type(n) is str for n in model.item_names)
    df = pd.DataFrame(_responses(), columns=names)
    assert coerce_responses(df, model).shape == (500, 3)


def test_fit_after_converting_int_columns() -> None:
    df = pd.DataFrame(_responses(), columns=[33, 4, 5]).rename(columns=str)
    model = Model.uniform(TwoPL(), items=df.columns)
    result = fit(model, df, se=None)
    assert tuple(result.items["item"]) == ("33", "4", "5")
