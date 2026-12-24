"""Settings the parameter table cannot express name the rows and say what to do (DESIGN.md §5.1)."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

from flexpyirt import (
    EmpiricalHistogram,
    InverseWishartPrior,
    Model,
    Normal,
    NormalPrior,
    TwoPL,
)
from flexpyirt._compile import prepare
from flexpyirt.errors import FlexpyirtWarning, IdentificationError, SpecificationError

ITEMS = [f"i{j}" for j in range(6)]
GROUP = np.repeat(["g1", "g2", "g3"], 60)
DATA = pd.DataFrame(np.random.default_rng(1).integers(0, 2, (180, 6)), columns=ITEMS)
FREE, FIXED = Normal.free(), Normal.standard()


def _model(g1: Any, g2: Any, g3: Any) -> Model:
    return (
        Model.uniform(TwoPL(), items=ITEMS)
        .with_groups(g1=g1, g2=g2, g3=g3)
        .equal_across_groups(items=ITEMS)
    )


def _latent(t: pd.DataFrame, param: str, *groups: str) -> pd.Series:
    return (t["item"] == "__latent__") & (t["param"] == param) & t["group"].isin(groups)


def _share(t: pd.DataFrame, rows: pd.Series) -> None:
    t.loc[rows, "free_id"] = int(t.loc[rows & t["free"], "free_id"].iloc[0])


def _check(model: Model, edit: Callable[[pd.DataFrame], None]) -> pd.DataFrame:
    table = model.parameter_table(DATA, group=GROUP)
    edit(table)
    return prepare(model, DATA, group=GROUP, item_names=None, table=table).table


def _message(
    model: Model,
    edit: Callable[[pd.DataFrame], None],
    error: type[Exception] = SpecificationError,
) -> str:
    with pytest.raises(error) as info:
        _check(model, edit)
    return str(info.value)


REFERENCE_LAST = _model(FREE, FREE, FIXED)


def test_different_parameters_name_their_rows() -> None:
    def edit(t: pd.DataFrame) -> None:
        # A later id than the number of parameters: the message keeps the user's number.
        t.loc[_latent(t, "mean", "g1") | _latent(t, "var", "g2"), "free_id"] = 777

    message = _message(REFERENCE_LAST, edit)
    assert "free_id 777" in message
    assert "(group='g1', item='__latent__', param='mean')" in message
    assert "(group='g2', item='__latent__', param='var')" in message


def test_latent_and_item_parameters_name_their_rows() -> None:
    def edit(t: pd.DataFrame) -> None:
        _share(t, _latent(t, "mean", "g2") | (t["param"] == "d"))

    message = _message(REFERENCE_LAST, edit)
    assert "shared by item and latent-distribution" in message
    assert "(group='g2', item='__latent__', param='mean')" in message  # though 18 item rows share
    assert "(group='g1', item='i0', param='d')" in message and "more" in message


def test_conflicting_bounds_and_priors_show_each_value() -> None:
    def bounds(t: pd.DataFrame) -> None:
        _share(t, _latent(t, "mean", "g1", "g2"))
        t.loc[_latent(t, "mean", "g1"), "upper"] = 3.0

    message = _message(REFERENCE_LAST, bounds)
    assert "[-inf, 3] at (group='g1'" in message and "[-inf, inf] at (group='g2'" in message

    prior = InverseWishartPrior.from_mode(1.0, weight=5.0)
    model = REFERENCE_LAST.latent_prior(covariance=prior, groups=["g1"])
    message = _message(model, lambda t: _share(t, _latent(t, "var", "g1", "g2")))
    assert f"{prior!r} at (group='g1'" in message and "None at (group='g2'" in message
    assert "latent_prior() must name all of these groups" in message


def test_a_fixed_row_with_the_id_of_free_rows_warns() -> None:
    model = _model(FIXED, FREE, FREE)

    def edit(t: pd.DataFrame) -> None:
        _share(t, _latent(t, "mean", "g1", "g2"))

    with pytest.warns(FlexpyirtWarning, match="is fixed at 0, so its free_id") as record:
        table = _check(model, edit)
    message = str(record[0].message)
    assert "(group='g1', item='__latent__', param='mean')" in message
    assert "(group='g2', item='__latent__', param='mean')" in message
    assert not table.loc[_latent(table, "mean", "g1"), "free"].any()

    def silenced(t: pd.DataFrame) -> None:
        edit(t)
        t.loc[_latent(t, "mean", "g1"), "free_id"] = -1

    def all_fixed(t: pd.DataFrame) -> None:
        edit(t)
        t.loc[_latent(t, "mean", "g2"), ["free", "value"]] = [False, 0.0]

    def one_row_fixed(t: pd.DataFrame) -> None:
        t.loc[_latent(t, "var", "g2"), "free"] = False  # keeps a number nobody else has

    for quiet in (silenced, all_fixed, one_row_fixed):
        with warnings.catch_warnings():
            warnings.simplefilter("error", FlexpyirtWarning)
            _check(model, quiet)


@pytest.mark.parametrize(
    ("column", "value", "match"),
    [
        ("free_id", 1.5, "free_id must be an integer, got 1.5"),
        ("free_id", np.inf, "free_id must be an integer, got inf"),
        ("free_id", "mean_a", "Column 'free_id' must hold numbers, got 'mean_a'"),
        ("value", "x", "Column 'value' must hold numbers, got 'x'"),
        ("free", "False", "Column 'free' must be True or False, got 'False'"),
        ("free", np.nan, "Column 'free' must be True or False, got nan"),
    ],
)
def test_bad_entries_name_the_row(column: str, value: Any, match: str) -> None:
    def edit(t: pd.DataFrame) -> None:
        t[column] = t[column].astype(object)
        t.loc[_latent(t, "mean", "g1"), column] = value

    message = _message(REFERENCE_LAST, edit)
    assert match in message and "(group='g1', item='__latent__', param='mean')" in message


def test_numbers_read_from_a_file_are_accepted() -> None:
    def edit(t: pd.DataFrame) -> None:
        t["free"] = t["free"].astype(int)
        t["free_id"] = t["free_id"].astype(float)
        t.loc[_latent(t, "mean", "g1"), "free_id"] = np.nan  # a new number

    want = _check(REFERENCE_LAST, lambda t: None)
    got = _check(REFERENCE_LAST, edit)
    assert got["free"].dtype == bool and got["free_id"].dtype == want["free_id"].dtype
    assert got["free_id"].nunique() == want["free_id"].nunique()


def test_no_reference_group() -> None:
    def edit(t: pd.DataFrame) -> None:
        _share(t, _latent(t, "mean", "g1", "g2", "g3"))

    message = _message(_model(FREE, FREE, FREE), edit, IdentificationError)
    assert "free in all of these groups, ['g1', 'g2', 'g3']" in message
    assert "Normal.standard()" in message and "make items equal" not in message
    # Without equal items the advice is to add them.
    model = Model.uniform(TwoPL(), items=ITEMS).with_groups(g1=FREE, g2=FREE, g3=FIXED)
    assert "make items equal" in _message(model, lambda t: None, IdentificationError)


def test_no_reference_group_with_two_factors() -> None:
    model = (
        Model.uniform(TwoPL(), items=ITEMS)
        .with_factors({"f1": ITEMS[:3], "f2": ITEMS[3:]})
        .with_groups(g1=FREE, g2=FREE, g3=FREE)
        .equal_across_groups(items=ITEMS)
    )
    message = _message(model, lambda t: None, IdentificationError)
    assert "factor 'f1'" in message and "['g1', 'g2', 'g3']" in message


def test_rows_of_another_latent_distribution() -> None:
    def add(t: pd.DataFrame) -> None:
        t.loc[len(t)] = {**t.iloc[0].to_dict(), "item": "__latent__", "param": "mean"}

    histogram = EmpiricalHistogram()
    message = _message(_model(histogram, histogram, histogram), add)
    assert "EmpiricalHistogram has no parameters in the table" in message

    def rename(t: pd.DataFrame) -> None:
        t.loc[_latent(t, "var", "g1"), "param"] = "sd"

    assert "Normal parameters ['mean', 'var']" in _message(REFERENCE_LAST, rename)


def test_shared_prior_is_accepted() -> None:
    model = REFERENCE_LAST.latent_prior(mean=NormalPrior(0.0, 1.0))
    table = _check(model, lambda t: _share(t, _latent(t, "mean", "g1", "g2")))
    assert table.loc[_latent(table, "mean", "g1", "g2"), "free_id"].nunique() == 1
