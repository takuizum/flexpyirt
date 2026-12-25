"""Expected-score differences between groups and their figure (DESIGN.md §21.9, V108).

The differences are checked by hand here, and against mirt's ``probtrace()`` and ``DRF()`` in
``tests/test_mirt_v48_plots.py`` and ``tests/test_mirt_m5_dif_screen.py``. The figure is
smoke-tested on the Agg back end.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pytest

from flexpyirt import (
    GRM,
    DIFScreenResult,
    FitResult,
    Model,
    Normal,
    Quadrature,
    TwoPL,
    dif_effect_sizes,
    expected_score_difference,
    fit,
    latent_density,
)
from flexpyirt.errors import SpecificationError

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from flexpyirt import plotting

THETA = np.linspace(-3.0, 3.0, 13)
GROUPS = ["ref", "low", "high"]
A = {"i1": 1.2, "i2": 0.8, "i3": 1.5}
D = {"i1": 0.5, "i2": -0.3, "i3": 0.0}
G_A, G_D = 1.3, [1.0, -0.2, -1.4]
SHIFT = {("low", "i1"): -0.6, ("high", "i1"): 0.3, ("high", "i3"): 0.8}
"""Differences of the intercepts from the reference group."""


def _logistic(x: Any) -> Any:
    return 1.0 / (1.0 + np.exp(-x))


@cache
def _data() -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(21)
    data = pd.DataFrame(
        {
            **{i: rng.integers(0, 2, 150).astype(float) for i in A},
            "g1": np.arange(150) % 4 * 1.0,
        }
    )
    return data, np.tile(GROUPS, 50)


@cache
def _fixed(dif: bool = True) -> FitResult:
    """Three groups with every parameter fixed; DIF in i1 and i3 when ``dif``."""
    data, labels = _data()
    spec = Model.from_items({**{i: TwoPL() for i in A}, "g1": GRM(n_categories=4)}).with_groups(
        ref=Normal(), low=Normal(mean=-0.5, var=0.8), high=Normal(mean=0.6, var=1.2)
    )
    table = spec.parameter_table(data, group=labels)
    values = []
    for g, item, param, value in zip(
        table["group"], table["item"], table["param"], table["value"], strict=True
    ):
        if item == "g1":
            values.append(G_A if param == "a" else G_D[int(param[1:]) - 1])
        elif item in A:
            shift = SHIFT.get((g, item), 0.0) if dif else 0.0
            values.append(A[item] if param == "a" else D[item] + shift)
        else:
            values.append(value)
    table["value"] = np.asarray(values, dtype=float)
    table["free"] = False
    quad = Quadrature.equispaced(41, bounds=(-6.0, 6.0))
    return fit(spec, data, group=labels, table=table, quadrature=quad, se=None)


def _screen(flagged: list[str]) -> DIFScreenResult:
    empty = pd.DataFrame()
    anchors = [i for i in [*A, "g1"] if i not in flagged]
    return DIFScreenResult(empty, flagged, anchors, empty, _fixed(), "all_others", "wald", 1, True)


# --- numbers ---------------------------------------------------------------------------------


def test_differences_by_hand() -> None:
    out = expected_score_difference(_fixed(), THETA)
    assert list(out.columns) == [
        "group",
        "level",
        "item",
        "theta",
        "reference",
        "focal",
        "difference",
    ]
    assert list(dict.fromkeys(out["group"])) == ["low", "high"]
    for g in ("low", "high"):
        rows = out[out["group"] == g]
        assert list(dict.fromkeys(rows["item"])) == ["i1", "i2", "i3", "g1", "test"]
        for i in A:
            got = rows[rows["item"] == i]
            np.testing.assert_array_equal(got["theta"], THETA)
            reference = _logistic(A[i] * THETA + D[i])
            focal = _logistic(A[i] * THETA + D[i] + SHIFT.get((g, i), 0.0))
            np.testing.assert_allclose(got["reference"], reference, rtol=0, atol=1e-13)
            np.testing.assert_allclose(got["focal"], focal, rtol=0, atol=1e-13)
            np.testing.assert_allclose(got["difference"], focal - reference, rtol=0, atol=1e-13)
        graded = rows[rows["item"] == "g1"]
        want = _logistic(G_A * THETA[:, None] + np.asarray(G_D)).sum(axis=1)
        np.testing.assert_allclose(graded["reference"], want, rtol=0, atol=1e-13)
        np.testing.assert_array_equal(graded["difference"], 0.0)
        items = rows[rows["level"] == "item"]
        total = items["difference"].to_numpy().reshape(4, -1).sum(axis=0)
        test = rows[rows["level"] == "test"]
        assert set(test["item"]) == {"test"}
        np.testing.assert_allclose(test["difference"], total, rtol=0, atol=1e-13)


def test_choice_of_items_and_focal_groups() -> None:
    res = _fixed()
    out = expected_score_difference(res, 0.5, items="i3", focal="high")
    assert out["item"].tolist() == ["i3", "test"]
    assert out["difference"].nunique() == 1
    screened = expected_score_difference(_screen(["i1"]), THETA)
    pd.testing.assert_frame_equal(screened, expected_score_difference(res, THETA))


@pytest.mark.parametrize("density", ["focal", "reference"])
def test_weighted_differences_are_the_effect_sizes(density: Any) -> None:
    res = _fixed()
    nodes = np.linspace(-6.0, 6.0, 41)
    out = expected_score_difference(res, nodes)
    for row in dif_effect_sizes(res, density=density).itertuples():
        g = str(row.group) if density == "focal" else "ref"
        f = latent_density(res, nodes, group=g)["density"]
        w = (f / f.sum()).to_numpy()
        diff = out[(out["group"] == row.group) & (out["item"] == row.item)]["difference"].to_numpy()
        assert np.sum(w * diff) == pytest.approx(row.signed_difference, abs=1e-13)
        assert np.sum(w * np.abs(diff)) == pytest.approx(row.unsigned_difference, abs=1e-13)


def test_errors() -> None:
    res = _fixed()
    data, _ = _data()
    calls: list[Any] = [
        lambda r, **kw: expected_score_difference(r, THETA, **kw),
        plotting.plot_dif_effects,
    ]
    for call in calls:
        with pytest.raises(SpecificationError, match="reference group"):
            call(res, focal="ref")
        with pytest.raises(SpecificationError, match="Unknown focal"):
            call(res, focal=["other"])
        with pytest.raises(SpecificationError, match="Unknown items"):
            call(res, items=["zz"])
        with pytest.raises(SpecificationError, match="needs a FitResult or DIFScreenResult"):
            call(object())
    spec = Model.uniform(TwoPL(), items=list(A))
    table = spec.parameter_table(data[list(A)])
    table["free"] = False
    single = fit(spec, data[list(A)], table=table, se=None)
    with pytest.raises(SpecificationError, match="multiple-group"):
        expected_score_difference(single, THETA)


# --- the figure ------------------------------------------------------------------------------


def _panels(fig: Any) -> list[Any]:
    """The panels of the curves (the twin axes of the shading have no title)."""
    return [axes for axes in fig.axes if axes.get_title()]


def test_plot_draws_the_items_that_differ() -> None:
    res = _fixed()
    fig = plotting.plot_dif_effects(res)
    panels = _panels(fig)
    assert [p.get_title() for p in panels] == ["i1", "i3"]
    assert panels[0].get_ylim() == panels[1].get_ylim()
    effects = dif_effect_sizes(res).set_index(["group", "item"])
    for panel in panels:
        _, *curves = panel.lines  # the zero line comes first
        for g, line in zip(["low", "high"], curves, strict=True):
            rows = expected_score_difference(
                res, line.get_xdata(), items=panel.get_title(), focal=g
            )
            rows = rows[rows["level"] == "item"]
            np.testing.assert_array_equal(line.get_ydata(), rows["difference"])
            signed = effects.loc[(g, panel.get_title()), "signed_difference"]
            assert line.get_label().startswith(f"{g}: signed {signed:.2f}, unsigned ")
    shading = [axes for axes in fig.axes if not axes.get_title()]
    assert [len(axes.collections) for axes in shading] == [2, 2]
    assert all(s.get_zorder() < p.get_zorder() for s, p in zip(shading, panels, strict=True))
    # Only the groups drawn count for the default items.
    assert [p.get_title() for p in _panels(plotting.plot_dif_effects(res, focal="low"))] == ["i1"]
    plt.close("all")


def test_plot_of_the_test_and_of_a_screening() -> None:
    res = _fixed()
    (panel,) = _panels(plotting.plot_dif_effects(res, level="test", density="reference"))
    rows = expected_score_difference(res, panel.lines[1].get_xdata(), focal="low")
    np.testing.assert_array_equal(
        panel.lines[1].get_ydata(), rows[rows["level"] == "test"]["difference"]
    )
    _, given = plt.subplots()
    assert plotting.plot_dif_effects(_screen(["i3"]), ax=given) is given.figure
    assert given.get_title() == "i3"
    assert [p.get_title() for p in _panels(plotting.plot_dif_effects(res, ["g1"]))] == ["g1"]
    plt.close("all")


def test_plot_errors() -> None:
    res = _fixed()
    _, given = plt.subplots()
    with pytest.raises(SpecificationError, match="single item"):
        plotting.plot_dif_effects(res, ax=given)
    with pytest.raises(SpecificationError, match="level='all'"):
        plotting.plot_dif_effects(res, level="all")  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="density='both'"):
        plotting.plot_dif_effects(res, density="both")  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="flagged no items"):
        plotting.plot_dif_effects(_screen([]))
    with pytest.raises(SpecificationError, match="equal parameters"):
        plotting.plot_dif_effects(_fixed(dif=False))
    plt.close("all")
