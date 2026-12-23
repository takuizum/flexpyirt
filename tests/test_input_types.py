"""Mixed types and missing values at every input (#366, DESIGN.md §15.58)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import jax
import numpy as np
import pandas as pd
import polars as pl
import pytest

from flexpyirt import Model, TwoPL, fit, polychoric
from flexpyirt._compile import (
    coerce_clusters,
    coerce_covariates,
    coerce_responses,
    coerce_weights,
)
from flexpyirt.errors import SpecificationError
from flexpyirt.experimental.gibbs import _prepare_covariates, _prepare_factors, _prepare_responses
from flexpyirt.screening import stack_screening_tables
from flexpyirt.simulate import simulate_responses

ITEMS = ["q1", "q2", "q3"]
MODEL = Model.uniform(TwoPL(), items=ITEMS)
NAN = float("nan")

# Every way to write 1, 0, 1, missing.
READABLE: list[Any] = [
    pytest.param([1, 0, 1, NAN], id="nan"),
    pytest.param([1, 0, 1, None], id="none"),
    pytest.param([1, 0, 1, pd.NA], id="na"),
    pytest.param([1, 0, 1, pd.NaT], id="nat"),
    pytest.param(["1", "0", "1", None], id="str"),
    pytest.param([1, "0", True, None], id="mixed"),
    pytest.param([np.int64(1), 0.0, np.True_, np.nan], id="numpy-scalars"),
]
# A cell that is neither a number nor missing, in row 2.
UNREADABLE: list[Any] = [
    pytest.param("x", id="word"),
    pytest.param("nan", id="nan-str"),
    pytest.param("NA", id="na-str"),
    pytest.param("", id="empty"),
    pytest.param("inf", id="inf-str"),
    pytest.param([1], id="list"),
    pytest.param(1j, id="complex"),
]


def _cells(values: list[Any]) -> pd.Series:
    out = np.empty(len(values), dtype=object)
    for i, value in enumerate(values):
        out[i] = value
    return pd.Series(out)


def _frame(values: list[Any]) -> pd.DataFrame:
    return pd.DataFrame({"q1": [0, 1, 0, 1], "q2": _cells(values), "q3": [1, 1, 0, 0]})


# ---- responses -----------------------------------------------------------------------------------

RESPONSES: list[Any] = [
    pytest.param(lambda d: coerce_responses(d, MODEL)[:, 1], id="fit"),
    pytest.param(lambda d: np.nan_to_num(_prepare_responses(d)[0][:, 1], nan=-1), id="gibbs"),
]


@pytest.mark.parametrize("values", READABLE)
@pytest.mark.parametrize("read", RESPONSES)
def test_responses_read_numbers_and_missing(read: Callable[[Any], Any], values: list[Any]) -> None:
    frame = _frame(values)
    for data in (frame, frame.to_numpy(dtype=object), frame.to_numpy(dtype=object).tolist()):
        np.testing.assert_array_equal(read(data), [1, 0, 1, -1])


@pytest.mark.parametrize("dtype", ["Int64", "boolean", "Float64", "category"])
@pytest.mark.parametrize("read", RESPONSES)
def test_responses_extension_dtypes(read: Callable[[Any], Any], dtype: str) -> None:
    column = _cells([True, False, True, None]).astype(cast(Any, dtype))
    np.testing.assert_array_equal(read(_frame([0] * 4).assign(q2=column)), [1, 0, 1, -1])


def test_responses_string_dtype_polars_and_masked() -> None:
    expected = [1, 0, 1, -1]
    text = _frame([0] * 4).assign(q2=pd.Series(["1", "0", "1", None], dtype="string"))
    np.testing.assert_array_equal(coerce_responses(text, MODEL)[:, 1], expected)
    frame = pl.DataFrame({"q1": [0, 1, 0, 1], "q2": [1, 0, 1, None], "q3": [1, 1, 0, 0]})
    np.testing.assert_array_equal(coerce_responses(frame, MODEL)[:, 1], expected)
    masked = np.ma.masked_equal([[0, 1, 1], [1, 0, 1], [0, 1, 0], [1, 9, 0]], 9)
    np.testing.assert_array_equal(coerce_responses(masked, MODEL)[:, 1], expected)


@pytest.mark.parametrize("cell", UNREADABLE)
@pytest.mark.parametrize("read", RESPONSES)
def test_unreadable_response_names_item_row_and_type(
    read: Callable[[Any], Any], cell: object
) -> None:
    with pytest.raises(SpecificationError) as error:
        read(_frame([1, None, cell, cell]))
    text = str(error.value)
    assert text.startswith("Item 'q2' must be numeric, but row 2 (counting from 0) is ")
    assert f"{cell!r} ({type(cell).__name__}) (and 1 more such values)" in text


def test_out_of_range_response_gives_the_row() -> None:
    with pytest.raises(SpecificationError, match=r"found \[2\.0\], first in row 3"):
        coerce_responses(_frame([None, 1, "0", "2"]), MODEL)


def test_ragged_rows_are_an_error() -> None:
    with pytest.raises(SpecificationError, match="2-D"):
        coerce_responses([[0, 1, 0], [1, 0]], MODEL)


def test_string_responses_give_the_same_fit() -> None:
    model = Model.uniform(TwoPL(), items=[*ITEMS, "q4", "q5"])
    data = pd.DataFrame(np.random.default_rng(1).integers(0, 2, (200, 5)), columns=model.item_names)
    mixed = data.astype(object)
    mixed.iloc[::2] = mixed.iloc[::2].astype(str)
    expected = fit(model, data, se=None, progress=False)
    assert fit(model, mixed, se=None, progress=False).loglik == expected.loglik


def test_polychoric_values_and_names() -> None:
    data = pd.DataFrame(np.random.default_rng(1).integers(0, 3, (200, 2)), columns=["a", "b"])
    mixed = data.astype(object)
    mixed.iloc[::2] = mixed.iloc[::2].astype(str)
    pd.testing.assert_frame_equal(polychoric(mixed).correlation, polychoric(data).correlation)
    with pytest.raises(SpecificationError, match=r"item name '1': 1 \(int\), '1' \(str\)"):
        polychoric(data.set_axis([1, "1"], axis=1))
    mixed.iloc[4, 1] = "x"
    with pytest.raises(SpecificationError, match=r"Item 'b' must be numeric, but row 4"):
        polychoric(mixed)


# ---- weights and covariates ----------------------------------------------------------------------

REGRESSION = MODEL.with_latent_regression(["age"])


def _covariate(values: Any, container: Callable[[Any], Any] = pd.DataFrame) -> np.ndarray:
    out = coerce_covariates(container({"age": values}), REGRESSION, len(values))
    assert out is not None
    return out[:, 0]


NUMBERS: list[Any] = [
    pytest.param(lambda v: coerce_weights(v, len(v)), id="weights"),
    pytest.param(_covariate, id="covariates"),
    pytest.param(lambda v: _covariate(v, dict), id="mapping"),
]


@pytest.mark.parametrize("read", NUMBERS)
def test_numbers_read_and_missing_is_an_error(read: Callable[[Any], Any]) -> None:
    np.testing.assert_array_equal(read(_cells([1, "0.5", True, 2.0])), [1.0, 0.5, 1.0, 2.0])
    for missing in (None, NAN, pd.NA):
        with pytest.raises(SpecificationError, match="finite"):
            read(_cells([1, missing, 2]))
    with pytest.raises(SpecificationError, match=r"must be numeric, but row 1 .* 'nan' \(str\)"):
        read(_cells([1, "nan", 2]))


def test_covariate_columns_match_by_name() -> None:
    model = MODEL.with_latent_regression([1, "x"])  # type: ignore[list-item]
    want = [[1.0, 5.0], [2.0, 6.0]]
    frame = pd.DataFrame({"x": [5, 6], 1: [1, 2], None: ["a", "b"]})
    np.testing.assert_array_equal(coerce_covariates(frame, model, 2), want)
    np.testing.assert_array_equal(
        coerce_covariates(pl.DataFrame({"x": [5, 6], "1": [1, 2]}), model, 2), want
    )
    with pytest.raises(SpecificationError, match=r"covariate name '1': 1 \(int\), '1' \(str\)"):
        coerce_covariates(frame.assign(**{"1": [3, 4]}), model, 2)


# ---- labels --------------------------------------------------------------------------------------


def test_clusters_code_and_collide() -> None:
    for labels in ([7, 3, 7], ["b", "a", "b"], np.array([7, 3, 7]), pd.Series(["b", 1, "b"])):
        coded = coerce_clusters(labels, 3)
        assert coded is not None
        assert coded[0].dtype == np.int32
        assert (coded[0].tolist(), coded[1]) == ([0, 1, 0], 2)
    with pytest.raises(SpecificationError, match=r"cluster name '1': 1 \(int\), '1' \(str\)"):
        coerce_clusters([1, "1", 2], 3)
    for equal in (1.0, True):
        with pytest.raises(SpecificationError, match=r"cluster= .*equal but of different types"):
            coerce_clusters([1, equal, 2], 3)
    for missing in (None, NAN, pd.NA):
        with pytest.raises(SpecificationError, match="missing labels"):
            coerce_clusters(["a", missing, "b"], 3)


NAMED = Model.uniform(TwoPL(), items=["1", "2", "3", "4", "5"])
BAD_NAMES: list[Any] = [
    pytest.param(lambda a, b: NAMED.with_latent_regression([a, b]), id="covariate-names"),
    pytest.param(
        lambda a, b: NAMED.with_copula(testlets={a: ["1", "2"], b: ["3", "4"]}), id="testlet-names"
    ),
    pytest.param(
        lambda a, b: NAMED.with_factors({a: ["1", "2", "3"], b: ["3", "4", "5"]}), id="factors"
    ),
    pytest.param(
        lambda a, b: NAMED.with_bifactor(specific={a: ["1", "2"], b: ["3", "4"]}), id="bifactor"
    ),
    pytest.param(
        lambda a, b: NAMED.with_two_tier(primary={a: ["1"], b: ["2"]}, specific={"s": ["1", "2"]}),
        id="two-tier",
    ),
    pytest.param(lambda a, b: NAMED.equal_across_items(items=[a, b], params=["a"]), id="items"),
    pytest.param(
        lambda a, b: NAMED.with_item_design(pd.DataFrame({"f": [1, 2]}, index=[a, b])),
        id="design-index",
    ),
    pytest.param(
        lambda a, b: NAMED.with_item_design(pd.DataFrame([[1, 2]], index=["1"], columns=[a, b])),
        id="design-columns",
    ),
    pytest.param(
        lambda a, b: simulate_responses(
            NAMED.with_copula(testlets={"1": ["1", "2"]}),
            n_obs=10,
            key=jax.random.key(0),
            dependence={a: 1.0, b: 1.0},
        ),
        id="dependence",
    ),
    pytest.param(lambda a, b: stack_screening_tables({a: None, b: None}), id="administrations"),  # type: ignore[dict-item]
    pytest.param(
        lambda a, b: _prepare_responses(pd.DataFrame([[0, 1]], columns=[a, b])), id="gibbs-items"
    ),
    pytest.param(
        lambda a, b: _prepare_factors({a: ["1"], b: ["2"]}, ("1", "2"), False), id="gibbs-factors"
    ),
    pytest.param(
        lambda a, b: _prepare_covariates(pd.DataFrame({"x": [1, 2]}, index=[a, b]), ("1",), False),
        id="gibbs-item-covariates",
    ),
]


@pytest.mark.parametrize("use", BAD_NAMES)
def test_names_collide_or_are_missing(use: Callable[[Any, Any], Any]) -> None:
    with pytest.raises(SpecificationError, match=r"name '1': 1 \(int\), '1' \(str\)"):
        use(1, "1")
    with pytest.raises(SpecificationError, match="missing labels"):
        use("1", None)
