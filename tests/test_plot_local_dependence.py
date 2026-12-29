"""Smoke tests of ``plot_local_dependence`` on the Agg back end (DESIGN.md §21.10, V108).

The statistics are validated against mirt elsewhere (``tests/test_mirt_m7_local_dependence.py``);
here the drawn matrices must equal the tables of the result objects.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pytest

from flexpyirt import (
    FitResult,
    JSIResult,
    LocalDependenceResult,
    Model,
    Normal,
    TwoPL,
    fit,
)
from flexpyirt.errors import SpecificationError

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from flexpyirt import plotting

ITEMS = ["i1", "i2", "i3", "i4", "i5"]
GROUPS = np.tile(["ref", "focal"], 150)


@cache
def _data() -> pd.DataFrame:
    """Five items; i1 and i2 share a second trait."""
    rng = np.random.default_rng(31)
    theta = rng.standard_normal(300)[:, None]
    shared = rng.standard_normal(300)[:, None] * np.asarray([2.0, 2.0, 0.0, 0.0, 0.0])
    p = 1.0 / (1.0 + np.exp(-(1.2 * theta + shared)))
    return pd.DataFrame((rng.random(p.shape) < p).astype(float), columns=ITEMS)


@cache
def _fixed(two_groups: bool = False) -> FitResult:
    spec = Model.uniform(TwoPL(), items=ITEMS)
    if two_groups:
        spec = spec.with_groups(ref=Normal(), focal=Normal())
    labels = GROUPS if two_groups else None
    table = spec.parameter_table(_data(), group=labels)
    table.loc[table["param"] == "a", "value"] = 1.2
    table.loc[table["param"] == "d", "value"] = 0.0
    table["free"] = False
    return fit(spec, _data(), group=labels, table=table, se=None)


@cache
def _ld(two_groups: bool = False) -> LocalDependenceResult:
    return _fixed(two_groups).local_dependence(_data(), group=GROUPS if two_groups else None)


def _jsi() -> JSIResult:
    """A result with an item without a free slope (column i5 is NaN)."""
    matrix = np.arange(25, dtype=float).reshape(5, 5) / 10.0 - 1.0
    np.fill_diagonal(matrix, np.nan)
    matrix[:, 4] = np.nan
    i, j = np.triu_indices(5, k=1)
    pairs = pd.DataFrame(
        {
            "item_i": [ITEMS[k] for k in i],
            "item_j": [ITEMS[k] for k in j],
            "jsi_ij": matrix[j, i],
            "jsi_ji": matrix[i, j],
        }
    )
    pairs["folded"] = pairs["jsi_ij"] + pairs["jsi_ji"]
    frame = pd.DataFrame(matrix, index=pd.Index(ITEMS, name="removed"), columns=ITEMS)
    return JSIResult(frame, pairs, "refit", pd.Series(True, index=ITEMS))


def _drawn(axes: Any) -> np.ndarray:
    (image,) = axes.images
    return np.ma.filled(image.get_array().astype(float), np.nan)


@pytest.mark.parametrize("statistic", [None, "q3_star", "q3", "cramer_v"])
def test_pairs_are_drawn_symmetrically(statistic: Any) -> None:
    result = _ld()
    fig = plotting.plot_local_dependence(result, statistic=statistic)
    panel = fig.axes[0]
    matrix = _drawn(panel)
    assert np.isnan(np.diag(matrix)).all()
    np.testing.assert_array_equal(matrix, matrix.T)
    want = result.pairs[statistic or "q3_star"].to_numpy()
    np.testing.assert_array_equal(matrix[np.triu_indices(5, k=1)], want)
    assert panel.images[0].get_clim() == (-np.abs(want).max(), np.abs(want).max())
    assert [t.get_text() for t in panel.get_xticklabels()] == ITEMS
    if statistic is None:
        assert fig.axes[1].get_ylabel() == "Q3*"
        assert np.nanargmax(matrix) == 1  # the pair (i1, i2)
    plt.close("all")


def test_one_panel_per_group_on_one_scale() -> None:
    result = _ld(two_groups=True)
    fig = plotting.plot_local_dependence(result)
    panels = [axes for axes in fig.axes if axes.images]
    assert [p.get_title() for p in panels] == ["ref", "focal"]
    limit = result.pairs["q3_star"].abs().max()
    for panel, g in zip(panels, ["ref", "focal"], strict=True):
        assert panel.images[0].get_clim() == (-limit, limit)
        rows = result.pairs[result.pairs["group"] == g]
        np.testing.assert_array_equal(_drawn(panel)[np.triu_indices(5, k=1)], rows["q3_star"])
    _, given = plt.subplots()
    assert plotting.plot_local_dependence(result, group="focal", ax=given) is given.figure
    assert given.get_title() == "focal"
    with pytest.raises(SpecificationError, match="single group"):
        plotting.plot_local_dependence(result, ax=given)
    with pytest.raises(SpecificationError, match="Unknown group"):
        plotting.plot_local_dependence(result, group="other")
    plt.close("all")


def test_jackknife_slope_index() -> None:
    result = _jsi()
    panel = plotting.plot_local_dependence(result, annotate=True).axes[0]
    np.testing.assert_array_equal(_drawn(panel), result.matrix.to_numpy())
    assert panel.get_ylabel() == "removed item"
    assert len(panel.texts) == int(result.matrix.notna().to_numpy().sum())
    folded = _drawn(plotting.plot_local_dependence(result, statistic="folded").axes[0])
    np.testing.assert_array_equal(folded[np.triu_indices(5, k=1)], result.pairs["folded"])
    np.testing.assert_array_equal(folded, folded.T)
    plt.close("all")


def test_no_values_at_all() -> None:
    ld = _ld()
    empty = LocalDependenceResult(ld.pairs.assign(q3_star=np.nan), ld.q3, float("nan"))
    panel = plotting.plot_local_dependence(empty, annotate=True).axes[0]
    assert np.isnan(_drawn(panel)).all()
    assert not panel.texts
    plt.close("all")


def test_errors() -> None:
    with pytest.raises(SpecificationError, match="statistic='jsi'"):
        plotting.plot_local_dependence(_ld(), statistic="jsi")
    with pytest.raises(SpecificationError, match="statistic='q3'"):
        plotting.plot_local_dependence(_jsi(), statistic="q3")
    with pytest.raises(SpecificationError, match="no groups"):
        plotting.plot_local_dependence(_jsi(), group="ref")
    with pytest.raises(SpecificationError, match="multiple-group"):
        plotting.plot_local_dependence(_ld(), group="ref")
    with pytest.raises(SpecificationError, match="local_dependence"):
        plotting.plot_local_dependence(_fixed())  # type: ignore[arg-type]
