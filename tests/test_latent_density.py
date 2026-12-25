"""The estimated latent density and its figure (DESIGN.md §21.11, VALIDATION.md V108).

The parametric densities are checked against SciPy, against their own moments by adaptive
quadrature and, for a Davidian curve, against mirt's prior weights in
``tests/test_mirt_m5_davidian.py``. The figure is smoke-tested on the Agg back end.
"""

from __future__ import annotations

import warnings
from functools import cache
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from flexpyirt import (
    BAEM,
    DavidianCurve,
    EmpiricalHistogram,
    FitResult,
    Model,
    Normal,
    NormalMixture,
    Quadrature,
    TwoPL,
    fit,
    latent_density,
)
from flexpyirt.errors import ConvergenceWarning, SpecificationError

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from flexpyirt import plotting

ITEMS = [f"i{j}" for j in range(1, 6)]
SLOPES = [1.2, 0.8, 1.6, 1.0, 1.4]
INTERCEPTS = [0.5, -0.3, 0.0, 1.1, -0.8]
QUAD = Quadrature.equispaced(41, bounds=(-6.0, 6.0))
GROUPS = np.repeat(["ref", "focal"], 200)
SHAPES: dict[str, dict[str, float]] = {
    "davidian": {"phi_1": 0.4, "phi_2": -0.3, "phi_3": 0.5},
    "mixture": {"rmean_2": 2.5, "rvar_2": 0.4, "logit_2": -0.6},
    "normal": {},
}


@cache
def _data() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    theta = rng.standard_normal(400)[:, None]
    p = 1.0 / (1.0 + np.exp(-(theta * np.asarray(SLOPES) + np.asarray(INTERCEPTS))))
    return pd.DataFrame((rng.random(p.shape) < p).astype(float), columns=ITEMS)


def _family(name: str) -> Any:
    return {"normal": Normal(), "davidian": DavidianCurve(3), "mixture": NormalMixture(2)}[name]


@cache
def _fixed(name: str, two_groups: bool = False) -> FitResult:
    """Every parameter fixed; the second group has another mean, variance and shape."""
    spec = Model.uniform(TwoPL(), items=ITEMS)
    family = _family(name)
    spec = spec.with_groups(ref=family, focal=family) if two_groups else spec.with_latent(family)
    labels = GROUPS if two_groups else None
    table = spec.parameter_table(_data(), group=labels)
    values = []
    for g, item, param, value in zip(
        table["group"], table["item"], table["param"], table["value"], strict=True
    ):
        if item in ITEMS:
            source = SLOPES if param == "a" else INTERCEPTS
            values.append(source[ITEMS.index(item)])
        elif param == "mean":
            values.append(0.7 if g == "focal" else 0.2)
        elif param == "var":
            values.append(1.6 if g == "focal" else 0.9)
        else:
            values.append(SHAPES[name].get(param, value) * (0.5 if g == "focal" else 1.0))
    table["value"] = np.asarray(values, dtype=float)
    table["free"] = False
    return fit(spec, _data(), group=labels, table=table, quadrature=QUAD, se=None)


@cache
def _histogram() -> FitResult:
    spec = Model.uniform(TwoPL(), items=ITEMS).with_latent(EmpiricalHistogram())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return fit(spec, _data(), quadrature=QUAD, se=None, method=BAEM(max_iter=25))


# --- numbers ---------------------------------------------------------------------------------


def test_normal_and_mixture_match_scipy() -> None:
    theta = np.linspace(-5.0, 5.0, 21)
    out = latent_density(_fixed("normal"), theta)
    assert list(out.columns) == ["group", "theta", "density"]
    np.testing.assert_allclose(
        out["density"], stats.norm.pdf(theta, 0.2, np.sqrt(0.9)), rtol=0, atol=1e-12
    )
    res = _fixed("mixture")
    row = res.latent.iloc[0]
    want = sum(
        row[f"pi_{c}"] * stats.norm.pdf(theta, row[f"mean_{c}"], np.sqrt(row[f"var_{c}"]))
        for c in (1, 2)
    )
    np.testing.assert_allclose(latent_density(res, theta)["density"], want, rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", ["normal", "davidian", "mixture"])
@pytest.mark.parametrize("group", ["ref", "focal"])
def test_parametric_density_has_the_moments_of_latent(name: str, group: str) -> None:
    res = _fixed(name, two_groups=True)
    row = res.latent.set_index("group").loc[group]

    def moment(power: int) -> float:
        def integrand(t: float) -> float:
            return float(t**power * latent_density(res, t, group=group)["density"].iloc[0])

        return float(integrate.quad(integrand, -14.0, 14.0, epsabs=1e-11, limit=200)[0])

    mean = moment(1)
    assert moment(0) == pytest.approx(1.0, abs=1e-8)
    assert mean == pytest.approx(row["mean"], abs=1e-8)
    assert moment(2) - mean**2 == pytest.approx(row["var"], abs=1e-8)


def test_davidian_is_not_normal_and_reduces_to_it_at_zero_angles() -> None:
    theta = np.linspace(-4.0, 4.0, 17)
    normal = stats.norm.pdf(theta, 0.2, np.sqrt(0.9))
    res = _fixed("davidian")
    assert np.max(np.abs(latent_density(res, theta)["density"] - normal)) > 0.05
    spec = Model.uniform(TwoPL(), items=ITEMS).with_latent(DavidianCurve(2, mean=0.2, var=0.9))
    table = spec.parameter_table(_data())
    table["free"] = False
    table.loc[table["param"].str.startswith("phi_"), "value"] = 0.0
    flat = fit(spec, _data(), table=table, quadrature=QUAD, se=None)
    np.testing.assert_allclose(latent_density(flat, theta)["density"], normal, rtol=0, atol=1e-12)


def test_histogram_steps() -> None:
    res = _histogram()
    weights = res.latent_weights
    assert weights is not None
    nodes, h = QUAD.nodes(), 12.0 / 40
    at_nodes = latent_density(res)
    np.testing.assert_array_equal(at_nodes["theta"], nodes)
    np.testing.assert_allclose(h * at_nodes["density"], weights["weight"], rtol=0, atol=1e-12)
    assert h * at_nodes["density"].sum() == pytest.approx(1.0, abs=1e-12)
    # Constant within a bin and 0 outside the grid.
    for shift in (-0.49 * h, 0.49 * h):
        np.testing.assert_array_equal(
            latent_density(res, nodes + shift)["density"], at_nodes["density"]
        )
    assert latent_density(res, [-6.2, 6.2])["density"].tolist() == [0.0, 0.0]


def test_groups_and_default_nodes() -> None:
    res = _fixed("normal", two_groups=True)
    out = latent_density(res)
    assert list(dict.fromkeys(out["group"])) == ["ref", "focal"]
    np.testing.assert_array_equal(out["theta"], np.tile(QUAD.nodes(), 2))
    focal = latent_density(res, group="focal")
    pd.testing.assert_frame_equal(focal, out[out["group"] == "focal"].reset_index(drop=True))


def test_errors() -> None:
    res = _fixed("normal", two_groups=True)
    with pytest.raises(SpecificationError, match="Unknown group"):
        latent_density(res, group="other")
    with pytest.raises(SpecificationError, match="multiple-group"):
        latent_density(_fixed("normal"), group="ref")
    with pytest.raises(SpecificationError, match="finite"):
        latent_density(res, [0.0, np.nan])
    two = Model.uniform(TwoPL(), items=ITEMS).with_factors({"F1": ITEMS[:3], "F2": ITEMS[3:]})
    table = two.parameter_table(_data())
    table["free"] = False
    factors = fit(two, _data(), table=table, se=None)
    with pytest.raises(SpecificationError, match="unidimensional"):
        latent_density(factors)
    with pytest.raises(SpecificationError, match="unidimensional"):
        plotting.plot_latent_density(factors)
    regression = Model.uniform(TwoPL(), items=ITEMS).with_latent_regression(["x"])
    covariates = pd.DataFrame({"x": np.linspace(-1.0, 1.0, 400)})
    table = regression.parameter_table(_data())
    table["free"] = False
    regressed = fit(regression, _data(), table=table, covariates=covariates, se=None)
    with pytest.raises(SpecificationError, match="latent regression"):
        latent_density(regressed)


# --- the figure ------------------------------------------------------------------------------


def test_plot_draws_the_density() -> None:
    res = _fixed("davidian", two_groups=True)
    axes = plotting.plot_latent_density(res)
    assert [line.get_label() for line in axes.lines] == ["ref", "focal"]
    assert axes.get_legend() is not None
    for line, group in zip(axes.lines, ["ref", "focal"], strict=True):
        want = latent_density(res, line.get_xdata(), group=group)["density"]
        np.testing.assert_array_equal(line.get_ydata(), want)
    _, given = plt.subplots()
    single = plotting.plot_latent_density(res, group="focal", theta=[-1.0, 0.0, 1.0], ax=given)
    assert single is given
    assert len(given.lines) == 1
    assert given.get_legend() is None
    plt.close("all")


def test_plot_normal_reference_has_the_same_moments() -> None:
    res = _fixed("mixture")
    axes = plotting.plot_latent_density(res, normal_reference=True)
    curve, reference = axes.lines
    assert [curve.get_label(), reference.get_label()] == ["estimated", "normal"]
    assert reference.get_linestyle() == "--"
    np.testing.assert_allclose(
        np.asarray(reference.get_ydata(), dtype=float),
        stats.norm.pdf(reference.get_xdata(), 0.2, np.sqrt(0.9)),
        rtol=0,
        atol=1e-12,
    )
    plt.close("all")


def test_plot_histogram_as_steps() -> None:
    res = _histogram()
    axes = plotting.plot_latent_density(res, normal_reference=True)
    (steps,) = axes.patches
    data: Any = steps.get_data()  # type: ignore[attr-defined]
    np.testing.assert_array_equal(data.values, latent_density(res)["density"])
    assert data.edges.size == QUAD.n_points + 1
    assert np.sum(data.values * np.diff(data.edges)) == pytest.approx(1.0, abs=1e-12)
    part = plotting.plot_latent_density(res, theta=[-1.0, 1.0])
    edges = part.patches[0].get_data().edges  # type: ignore[attr-defined]
    assert edges[0] <= -1.0 < edges[1]
    assert edges[-2] <= 1.0 < edges[-1]
    with pytest.raises(SpecificationError, match="outside the grid"):
        plotting.plot_latent_density(res, theta=[8.0, 9.0])
    plt.close("all")
