"""Group labels that would silently share one group name (#290, DESIGN.md §15.57)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import numpy as np
import pandas as pd
import polars as pl
import pytest

from flexpyirt import Model, Normal, TwoPL, fit, simulate_responses
from flexpyirt._compile import coerce_groups
from flexpyirt.errors import SpecificationError
from flexpyirt.experimental.gibbs import _prepare_groups

COLLISION = r"group name '1': 1 \(int\), '1' \(str\)"


def _model(*names: Any) -> Model:
    latents = {name: Normal.free() for name in names[1:]}
    model = Model.uniform(TwoPL(), items=["a", "b", "c", "d"])
    return model.with_groups({names[0]: Normal.standard()} | latents).equal_across_groups(
        items=None
    )


def _groups(group: Any, *names: str) -> list[str]:
    """Name of the group each row is assigned to."""
    codes, order = coerce_groups(group, _model(*names), len(group), require_all=False)
    assert codes.dtype == np.int32
    return [order[c] for c in codes]


def _object(values: list[Any]) -> np.ndarray:
    return np.array(values, dtype=object)


CONTAINERS: list[Any] = [
    pytest.param(list, id="list"),
    pytest.param(tuple, id="tuple"),
    pytest.param(_object, id="numpy-object"),
    pytest.param(lambda v: pd.Series(v, dtype=object), id="pandas-object"),
    pytest.param(lambda v: pd.Categorical(v), id="pandas-categorical"),
    pytest.param(lambda v: pd.Series(v, dtype="category"), id="pandas-category-series"),
    pytest.param(lambda v: pl.Series(v, dtype=pl.Object), id="polars-object"),
]


@pytest.mark.parametrize("container", CONTAINERS)
def test_int_and_str_with_the_same_digits_collide(container: Callable[[list[Any]], Any]) -> None:
    with pytest.raises(SpecificationError, match=rf"^group= has different labels.*{COLLISION}"):
        _groups(container([1, "1", 2]), "1", "2")


@pytest.mark.parametrize(
    ("labels", "message"),
    [
        ([True, "True", "2"], r"True \(bool\), 'True' \(str\)"),
        ([1.0, "1.0", "2"], r"1\.0 \(float\), '1\.0' \(str\)"),
        ([np.int64(1), "1", 2], r"\(int64\), '1' \(str\)"),
        ([b"1", "1", "2"], r"b'1' \(bytes\), '1' \(str\)"),
    ],
)
def test_other_types_collide_with_str(labels: list[Any], message: str) -> None:
    with pytest.raises(SpecificationError, match=message):
        _groups(labels, "1", "2", "1.0", "True")


@pytest.mark.parametrize(
    "group",
    [
        pytest.param([1, 1, 2], id="list"),
        pytest.param(np.array([1, 1, 2]), id="numpy-int"),
        pytest.param([1, np.int64(1), np.int32(2)], id="int-and-numpy-int"),
        pytest.param(_object([1, np.int64(1), np.uint8(2)]), id="object-int-and-numpy-int"),
        pytest.param(["1", np.str_("1"), 2], id="str-and-numpy-str"),
        pytest.param([b"1", b"1", b"2"], id="bytes"),
        pytest.param(pd.Series([1, 1, 2]), id="pandas-int"),
        pytest.param(pd.Series([1, 1, 2], dtype="Int64"), id="pandas-nullable-int"),
        pytest.param(pd.Series(["1", "1", "2"], dtype="string"), id="pandas-string"),
        pytest.param(pd.Categorical([1, 1, 2]), id="pandas-categorical"),
        pytest.param(pl.Series([1, 1, 2]), id="polars-int"),
        pytest.param(pl.Series(["1", "1", "2"]), id="polars-str"),
        pytest.param(pl.Series(["1", "1", "2"], dtype=pl.Categorical), id="polars-categorical"),
    ],
)
def test_labels_of_one_group_are_accepted(group: Any) -> None:
    assert _groups(group, "1", "2") == ["1", "1", "2"]


@pytest.mark.parametrize("container", [list, _object])
def test_numerically_equal_labels_are_never_merged(
    container: Callable[[list[Any]], Any],
) -> None:
    """``1 == 1.0 == True``, but their names differ: two groups, or an undeclared one."""
    for other in (1.0, True):
        labels = container([1, other, 2])
        assert _groups(labels, "1", "2", str(other)) == ["1", str(other), "2"]
        with pytest.raises(SpecificationError, match=rf"not declared.*'{other}'"):
            _groups(labels, "1", "2")


@pytest.mark.parametrize(
    "group",
    [
        pytest.param([1, None, 2], id="list-none"),
        pytest.param(["1", float("nan"), "2"], id="list-nan"),
        pytest.param(np.array([1.0, np.nan, 2.0]), id="numpy-nan"),
        pytest.param(pd.Series([1, None, 2], dtype="Int64"), id="pandas-nullable-int"),
        pytest.param(pd.Series(["1", None, "2"], dtype="string"), id="pandas-string"),
        pytest.param(pd.Categorical([1, None, 2]), id="pandas-categorical"),
        pytest.param(pl.Series([1, None, 2]), id="polars-int"),
        pytest.param(pl.Series(["1", None, "2"]), id="polars-str"),
    ],
)
def test_missing_labels_are_rejected(group: Any) -> None:
    """Even when a group is called like the text of the missing value."""
    with pytest.raises(SpecificationError, match="group= has missing labels"):
        _groups(group, "1", "2", "1.0", "2.0", "nan", "None", "<NA>")


def test_text_that_looks_missing_is_a_label() -> None:
    assert _groups(["nan", "None", "nan"], "nan", "None") == ["nan", "None", "nan"]


def test_unhashable_and_misshapen_labels() -> None:
    labels = _object([1, 2, 3])
    labels[1] = [2]
    with pytest.raises(SpecificationError, match="not hashable"):
        _groups(labels, "1", "2")
    with pytest.raises(SpecificationError, match="one label per row"):
        _groups(pd.DataFrame({"g": [1, 1, 2]}), "1", "2")


def _responses(n_persons: int = 600) -> np.ndarray:
    """2PL responses (a = 1.2, d = 0)."""
    rng = np.random.default_rng(290)
    prob = 1.0 / (1.0 + np.exp(-1.2 * rng.normal(size=(n_persons, 1))))
    return (rng.random((n_persons, 4)) < prob).astype(int)


def test_fit_and_score() -> None:
    y = _responses()
    model = _model("1", "2")
    mixed = [1] * 200 + ["1"] * 200 + [2] * 200
    with pytest.raises(SpecificationError, match=COLLISION):
        fit(model, y, group=mixed, se=None)
    with pytest.raises(SpecificationError, match=COLLISION):
        model.parameter_table(y, group=mixed)
    integers = [1] * 400 + [2] * 200
    result = fit(model, y, group=integers, se=None, progress=False)
    as_str = fit(model, y, group=[str(g) for g in integers], se=None, progress=False)
    assert result.loglik == as_str.loglik
    with pytest.raises(SpecificationError, match=COLLISION):
        result.score(y, group=mixed)


def test_with_groups_keys() -> None:
    assert [name for name, _ in _model(1, 2).resolved_groups()] == ["1", "2"]
    with pytest.raises(SpecificationError, match=rf"with_groups\(\) has different.*{COLLISION}"):
        _model(1, "1", 2)


def test_simulate_responses() -> None:
    model = _model("1", "2")
    source = fit(model, _responses(), group=[1] * 400 + [2] * 200, se=None, progress=False)
    key = jax.random.key(0)
    with pytest.raises(SpecificationError, match=COLLISION):
        simulate_responses(source, theta=np.zeros(3), group=[1, "1", 2], key=key)
    with pytest.raises(SpecificationError, match=rf"^n_obs has different.*{COLLISION}"):
        simulate_responses(source, n_obs={1: 3, "1": 4}, key=key)  # type: ignore[dict-item]
    data = simulate_responses(source, n_obs={1: 3, 2: 4}, key=key)  # type: ignore[dict-item]
    assert data.group is not None
    assert data.group.tolist() == ["1"] * 3 + ["2"] * 4
    given = simulate_responses(source, theta=np.zeros(3), group=[1, 2, 1], key=key)
    assert given.group is not None
    assert given.group.tolist() == ["1", "2", "1"]


def test_experimental_gibbs_groups() -> None:
    """The Gibbs samplers keep the original labels as group names, with the same checks."""
    int_and_str: Any = [1, "1", 2, 2]
    int_and_numpy_int: Any = [2, 2, np.int64(1), 1]
    int_and_bool: Any = [1, True, 2, 2]
    str_and_nan: Any = ["x", float("nan"), "y", "y"]
    with pytest.raises(SpecificationError, match=COLLISION):
        _prepare_groups(int_and_str, 4, None)
    with pytest.raises(SpecificationError, match="equal but of different types"):
        _prepare_groups(int_and_bool, 4, None)
    with pytest.raises(SpecificationError, match="missing labels"):
        _prepare_groups(str_and_nan, 4, None)
    codes, names = _prepare_groups(int_and_numpy_int, 4, None)
    assert codes.tolist() == [0, 0, 1, 1]
    assert names == (2, 1)
    codes, names = _prepare_groups(np.array(["b", "b", "a", "a"]), 4, "a")
    assert codes.tolist() == [1, 1, 0, 0]
    assert names == ("a", "b")
