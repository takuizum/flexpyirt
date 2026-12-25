"""Common items whose covariance matrix is unusable in a link (DESIGN.md §47.26, #397)."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import replace
from functools import cache, partial
from typing import Any

import numpy as np
import pandas as pd
import pytest

from flexpyirt import FitResult, Model, ThreePL, TwoPL, fit, link, link_multiple
from flexpyirt.errors import FlexpyirtWarning, HeywoodWarning
from flexpyirt.priors import LogitNormalPrior

ITEMS = [f"i{j}" for j in range(12)]


def _responses(seed: int, a: np.ndarray, d: np.ndarray, n: int, g: float = 0.0) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    p = g + (1.0 - g) / (1.0 + np.exp(-(np.outer(r.normal(size=n), a) + d)))
    return pd.DataFrame((r.random(p.shape) < p).astype(int), columns=ITEMS)


@cache
def _calibration(seed: int) -> FitResult:
    """A 2PL calibration of the issue; ``i0`` is very difficult and diverges for some seeds."""
    rng = np.random.default_rng(1)
    a, d = rng.uniform(0.8, 1.8, 12), rng.normal(0.0, 0.8, 12)
    a[0], d[0] = 3.0, -9.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", HeywoodWarning)
        return fit(Model.uniform(TwoPL(), items=ITEMS), _responses(seed, a, d, 500), progress=False)


def _messages(call: Callable[[], Any]) -> tuple[Any, list[str]]:
    """The result of ``call`` and its warnings about unusable covariance matrices."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
    found = [w for w in caught if "unusable" in str(w.message)]
    assert all(w.category is FlexpyirtWarning and w.filename == __file__ for w in found)
    return result, [str(w.message) for w in found]


def _with_item_block(res: FitResult, item: str, change: Callable[[np.ndarray], Any]) -> FitResult:
    """``res`` with the covariance block of ``item`` changed."""
    rows = res.parameters[res.parameters["item"] == item]
    ids = rows["free_id"].to_numpy(dtype=int)
    assert res.vcov is not None
    vcov = np.array(res.vcov)
    vcov[np.ix_(ids, ids)] = change(vcov[np.ix_(ids, ids)])
    return replace(res, vcov=vcov)


@pytest.mark.parametrize("seed", [8, 17])
@pytest.mark.parametrize("method", ["haebara", "stocking_lord"])
def test_a_diverged_calibration_warns(seed: int, method: Any) -> None:
    """The issue's data. Rounding decides whether only ``i0`` or the whole ``vcov`` is unusable."""
    res, found = _messages(lambda: link(_calibration(seed), _calibration(2), method=method))
    assert not res.A_se < 1.0  # huge or NaN
    assert len(found) == 1
    assert "source: ['i0']" in found[0] or "covariance matrix of source is" in found[0]


@pytest.mark.parametrize("method", ["haebara", "stocking_lord"])
@pytest.mark.parametrize("symmetric", [False, True])
def test_link_names_the_item(method: Any, symmetric: bool) -> None:
    bad, target = _with_item_block(_calibration(3), "i4", lambda v: 1e6 * v), _calibration(2)
    relink = partial(link, bad, target, method=method, symmetric=symmetric)
    res, found = _messages(partial(relink, items=ITEMS[1:]))
    assert res.A_se > 1.0  # what the user would otherwise see without a word
    assert len(found) == 1
    assert "source: ['i4']" in found[0]
    assert "target" not in found[0]

    res, found = _messages(partial(relink, items=[i for i in ITEMS[1:] if i != "i4"]))
    assert res.A_se < 0.2
    assert not found


def test_a_fit_without_finite_variances_is_named_as_a_whole() -> None:
    good, target = _calibration(3), _calibration(2)
    assert good.vcov is not None
    bad = replace(good, vcov=np.full_like(np.asarray(good.vcov), np.nan))
    items = ITEMS[1:]
    _, found = _messages(lambda: link(bad, target, items=items))
    assert len(found) == 1 and "covariance matrix of source is" in found[0]
    assert "i4" not in found[0]
    _, found = _messages(lambda: link_multiple({"a": target, "b": bad}, items=items))
    assert len(found) == 1 and "covariance matrix of form 'b' is" in found[0]


def test_link_without_a_strict_minimum_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    """The solver converged, no item is to blame, and there are still no standard errors."""
    monkeypatch.setattr(
        "flexpyirt.linking._linking_vcov", lambda *_, **__: (np.full((2, 2), np.nan), False)
    )
    res, found = _messages(lambda: link(_calibration(3), _calibration(2), items=ITEMS[1:]))
    assert res.converged and np.isnan(res.A_se)
    assert len(found) == 1 and "cannot be computed" in found[0]


@pytest.mark.parametrize("change", [lambda v: v * np.nan, lambda v: -v])
def test_link_names_nan_and_negative_variances(change: Callable[[np.ndarray], Any]) -> None:
    good, target = _calibration(3), _calibration(2)
    items = ITEMS[1:]
    assert not _messages(lambda: link(good, target, items=items))[1]
    bad = _with_item_block(good, "i4", change)
    _, found = _messages(lambda: link(bad, target, items=items))
    assert len(found) == 1 and "source: ['i4']" in found[0]
    _, found = _messages(lambda: link(target, bad, items=items))
    assert len(found) == 1 and "target: ['i4']" in found[0]


def test_an_item_with_weight_zero_is_not_checked() -> None:
    bad = _with_item_block(_calibration(3), "i4", lambda v: -v)
    target = _calibration(2)
    relink = partial(link, bad, target, method="haebara", items=ITEMS[1:])
    for weight, n_warnings in ((1.0, 1), (0.0, 0)):
        _, found = _messages(partial(relink, item_weights={"i4": weight}))
        assert len(found) == n_warnings


@pytest.mark.parametrize(
    "method", ["haebara", "stocking_lord", "mean_mean", "mean_geometric_mean", "joint_haebara"]
)
def test_link_multiple_names_the_item(method: Any) -> None:
    bad = _with_item_block(_calibration(3), "i4", lambda v: 1e6 * v)
    forms = {"old": _calibration(2), "new": bad}
    _, found = _messages(lambda: link_multiple(forms, method=method, items=ITEMS[1:]))
    assert len(found) == 1
    assert "form 'new': ['i4']" in found[0]
    items = [i for i in ITEMS[1:] if i != "i4"]
    assert not _messages(lambda: link_multiple(forms, method=method, items=items))[1]


@pytest.mark.parametrize("method", ["likelihood", "independent_likelihood"])
def test_likelihood_links_give_the_item_no_weight(method: Any) -> None:
    bad = _with_item_block(_calibration(3), "i4", lambda v: 1e6 * v)
    forms = {"old": _calibration(2), "new": bad}
    items = [i for i in ITEMS[1:] if i != "i4"]
    full, found = _messages(lambda: link_multiple(forms, method=method, items=ITEMS[1:]))
    without, _ = _messages(lambda: link_multiple(forms, method=method, items=items))
    assert not found
    a, b = full.links["new"], without.links["new"]
    assert a.A_se < 0.2
    assert abs(a.A - b.A) < 0.1 * b.A_se


def test_multidimensional_links_name_the_item() -> None:
    rng = np.random.default_rng(4)
    factors = {"F1": ITEMS[:6], "F2": ITEMS[6:]}
    model = Model.uniform(TwoPL(), items=ITEMS).with_factors(factors)
    a = rng.uniform(0.9, 1.6, 12)
    d = rng.normal(0.0, 0.7, 12)

    def calibrate(seed: int) -> FitResult:
        r = np.random.default_rng(seed)
        theta = np.repeat(r.normal(size=(600, 2)), 6, axis=1)
        p = 1.0 / (1.0 + np.exp(-(theta * a + d)))
        data = pd.DataFrame((r.random(p.shape) < p).astype(int), columns=ITEMS)
        return fit(model, data, progress=False)

    good, target = calibrate(1), calibrate(2)
    bad = _with_item_block(good, "i7", lambda v: 1e6 * v)
    assert not _messages(lambda: link(good, target))[1]
    _, found = _messages(lambda: link(bad, target))
    assert len(found) == 1 and "source: ['i7']" in found[0]
    _, found = _messages(lambda: link_multiple({"a": target, "b": bad}))
    assert len(found) == 1 and "form 'b': ['i7']" in found[0]


@pytest.mark.parametrize("method", ["mean_mean", "mean_geometric_mean"])
def test_a_standard_error_above_the_constant_warns(method: Any) -> None:
    """A slope without information ruins A although the item's curve is determined."""
    good = _calibration(3)

    def flat(v: np.ndarray) -> np.ndarray:
        return np.diag([1e8, v[1, 1]])

    # A slope of 400 puts every node far from the item's location: its curve does not vary.
    parameters = good.parameters.copy()
    rows = parameters["item"] == "i4"
    parameters.loc[rows & (parameters["param"] == "a"), "estimate"] = 400.0
    parameters.loc[rows & (parameters["param"] == "d"), "estimate"] = -1e5
    bad = _with_item_block(replace(good, parameters=parameters), "i4", flat)
    forms = {"old": _calibration(2), "new": bad}
    res, found = _messages(lambda: link_multiple(forms, method=method, items=ITEMS[1:]))
    link_new = res.links["new"]
    assert link_new.A_se > link_new.A
    assert len(found) == 1
    assert "standard error of A exceeds A" in found[0]
    assert "form 'new': ['i4']" in found[0]


def test_an_imprecise_slope_does_not_warn() -> None:
    """A slope's standard error above the slope is imprecision, not failure."""
    good = _calibration(3)
    rows = good.parameters.query("item == 'i4' and param == 'a'")
    a = float(rows["estimate"].to_numpy(dtype=float)[0])

    def imprecise(v: np.ndarray) -> np.ndarray:
        return np.diag([(1.1 * a) ** 2, v[1, 1]])

    bad = _with_item_block(good, "i4", imprecise)
    forms = {"old": _calibration(2), "new": bad}
    assert not _messages(lambda: link_multiple(forms, method="mean_mean", items=ITEMS[1:]))[1]


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(5))
def test_imprecise_items_do_not_warn(seed: int) -> None:
    """3PL items from 300 persons, with the usual prior on the asymptotes."""
    rng = np.random.default_rng(100 + seed)
    a, d = rng.uniform(0.7, 2.0, 12), rng.normal(0.0, 1.2, 12)
    model = Model.uniform(ThreePL(), items=ITEMS).prior(param="g", dist=LogitNormalPrior(-1.4, 0.5))
    fits = [
        fit(model, _responses(10 * seed + k, a, d, 300, g=0.2), progress=False) for k in range(2)
    ]
    for res in fits:
        assert res.items["a"].max() < 20
    assert not _messages(lambda: link(*fits))[1]
