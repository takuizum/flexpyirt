"""Common items that make a link unusable (DESIGN.md §47.26, #397, #403)."""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Callable
from dataclasses import replace
from functools import cache, partial
from typing import Any, cast

import jax
import numpy as np
import pandas as pd
import pytest

from flexpyirt import (
    GRM,
    FitResult,
    Model,
    Quadrature,
    ThreePL,
    TwoPL,
    _precision,
    fit,
    link,
    link_multiple,
    screen_common_items,
)
from flexpyirt.errors import (
    ConvergenceWarning,
    FlexpyirtWarning,
    PrecisionWarning,
    ScreeningWarning,
    SpecificationError,
)
from flexpyirt.linking import _extract_item_table, _fitted_grid, _step_items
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
        # HeywoodWarning, and on some platforms an information matrix that is not positive definite.
        warnings.simplefilter("ignore", FlexpyirtWarning)
        return fit(Model.uniform(TwoPL(), items=ITEMS), _responses(seed, a, d, 500), progress=False)


def _messages(call: Callable[[], Any]) -> tuple[Any, list[str]]:
    """The result of ``call`` and its warnings that something is unusable."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
    found = [w for w in caught if w.category is not ConvergenceWarning]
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
def test_a_standard_error_above_the_constant_warns(
    method: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slope without information ruins A although the item's curve is determined."""
    # The rule for steps (#403) would name this item too.
    monkeypatch.setattr("flexpyirt.linking._step_items", lambda *_: [])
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


def _with_parameters(res: FitResult, item: str, **values: float) -> FitResult:
    """``res`` with other estimates for ``item``."""
    parameters, eta = res.parameters.copy(), np.array(res._eta)
    for name, value in values.items():
        rows = (parameters["item"] == item) & (parameters["param"] == name)
        parameters.loc[rows, "estimate"] = value
        eta[parameters.loc[rows, "free_id"].to_numpy(dtype=int)] = value
    return replace(res, parameters=parameters, _eta=eta)


def _diverged(item: str = "i4", a: float = 1e15, b: float = 1.4, se: float = 1e7) -> FitResult:
    """A calibration with an extreme slope whose standard error is small beside it (#403)."""
    fitted = _with_parameters(_calibration(3), item, a=a, d=-a * b)
    return _with_item_block(fitted, item, lambda v: np.diag([se**2, (b * se) ** 2]))


def _steps(res: FitResult) -> list[str]:
    est, fid = _extract_item_table(res, "all")
    return _step_items(res, est, fid, list(res._model.item_names), _fitted_grid(res, "all", 0))


@pytest.mark.parametrize("b", [0.0, 1.4, 1.5, -5.9, 40.0])
def test_a_step_between_the_nodes_is_found(b: float) -> None:
    """On a node, between two nodes and outside the grid; the rule does not use ``vcov``."""
    good = replace(_calibration(3), vcov=None)
    for a in (1e3, 1e6, 1e15, 1e200):
        assert _steps(_with_parameters(good, "i4", a=a, d=-a * b)) == ["i4"]
        assert _steps(_with_parameters(good, "i4", a=-a, d=a * b)) == ["i4"]


def test_the_step_rule_follows_the_grid() -> None:
    """The steepness that counts depends on the distance between the nodes, not on a limit."""
    data = _responses(3, np.full(12, 1.2), np.zeros(12), 300)
    model = Model.uniform(TwoPL(), items=ITEMS)
    steep = {"i4": (60.0, 0.0)}
    for n_points, expected in ((13, ["i4"]), (121, [])):
        res = fit(model, data, quadrature=Quadrature.equispaced(n_points), se=None, progress=False)
        a, b = steep["i4"]
        assert _steps(_with_parameters(res, "i4", a=a, d=-a * b)) == expected


@pytest.mark.parametrize("a", [0.0, 1e-8, 0.01, 1.0, 5.0, 20.0])
@pytest.mark.parametrize("b", [0.0, 0.1, 3.0])
def test_ordinary_slopes_are_no_steps(a: float, b: float) -> None:
    assert not _steps(_with_parameters(_calibration(3), "i4", a=a, d=-a * b))


def test_a_polytomous_step_is_found() -> None:
    """All boundaries of a graded item must be steps."""
    rng = np.random.default_rng(5)
    theta = rng.normal(size=(400, 1))
    noise = rng.logistic(size=(400, 12))
    y = (1.2 * theta + noise > -1.0).astype(int) + (1.2 * theta + noise > 1.0).astype(int)
    model = Model.uniform(GRM(n_categories=3), items=ITEMS)
    res = fit(model, pd.DataFrame(y, columns=ITEMS), progress=False, se=None)
    assert not _steps(res)
    assert _steps(_with_parameters(res, "i4", a=1e9, d1=1.1e9, d2=-1.1e9)) == ["i4"]


@pytest.mark.parametrize("method", ["mean_mean", "mean_geometric_mean"])
def test_an_extreme_slope_with_a_small_standard_error_warns(method: Any) -> None:
    """Case 1 of #403: neither the item's covariance nor the SE of A shows the divergence."""
    forms = {"old": _calibration(2), "new": _diverged()}
    res, found = _messages(lambda: link_multiple(forms, method=method, items=ITEMS[1:]))
    link_new = res.links["new"]
    assert link_new.A > 5.0 and link_new.A_se < link_new.A
    assert len(found) == 1
    assert "form 'new': ['i4']" in found[0] and "constants" in found[0]
    items = [i for i in ITEMS[1:] if i != "i4"]
    res, found = _messages(lambda: link_multiple(forms, method=method, items=items))
    assert 0.7 < res.links["new"].A < 1.4
    assert not found


def test_an_extreme_slope_in_the_base_form_or_without_vcov_warns() -> None:
    forms = {"old": replace(_diverged(), vcov=None), "new": _calibration(2)}
    _, found = _messages(lambda: link_multiple(forms, method="mean_mean", items=ITEMS[1:]))
    assert len(found) == 1 and "form 'old': ['i4']" in found[0]


def test_curve_methods_do_not_warn_about_a_step_that_does_no_harm() -> None:
    """They compare the curves, which the data fix at the nodes, not the slopes."""
    bad = _diverged(a=200.0, se=1.0)
    assert _steps(bad) == ["i4"]
    forms = {"old": _calibration(2), "new": bad}
    res, found = _messages(lambda: link_multiple(forms, method="haebara", items=ITEMS[1:]))
    assert res.converged and res.links["new"].A_se < 0.2
    assert not found


@pytest.mark.parametrize("method", ["haebara", "stocking_lord"])
@pytest.mark.parametrize("multiple", [False, True])
def test_a_link_that_does_not_converge_names_the_items(method: Any, multiple: bool) -> None:
    """Case 2 of #403: the diverged item, and one whose slope has an SE above the slope."""
    rows = _calibration(3).parameters.query("item == 'i7' and param == 'a'")
    a = float(rows["estimate"].to_numpy(dtype=float)[0])
    steep = _diverged(a=1e3, se=1.0)
    wide = _with_item_block(steep, "i7", lambda v: np.diag([(1.1 * a) ** 2, v[1, 1]]))
    target, items = _calibration(2), ITEMS[1:]

    def run(source: FitResult) -> Any:
        if multiple:
            forms = {"old": target, "source": source}
            return link_multiple(forms, method=method, items=items, max_iter=1)
        return link(source, target, method=method, items=items, max_iter=1)

    res, found = _messages(lambda: run(wide))
    assert not res.converged
    assert len(found) == 1 and "did not converge" in found[0]
    diverged, _, imprecise = found[0].partition("standard error above the slope")
    assert "['i4']" in diverged and "['i7']" in imprecise
    # Ordinary items are not blamed.
    res, found = _messages(lambda: run(_calibration(3)))
    assert not res.converged and not found


@pytest.mark.parametrize("method", ["haebara", "stocking_lord"])
def test_a_link_without_standard_errors_names_the_step(method: Any) -> None:
    """The start is so far off that the criterion is flat there: "converged", but no errors."""
    res, found = _messages(lambda: link(_diverged(), _calibration(2), method=method))
    assert res.converged and res.vcov is None and res.A > 1e6
    assert len(found) == 1 and "source: ['i4']" in found[0]


def _screen(source: FitResult, **options: Any) -> tuple[Any, list[warnings.WarningMessage]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = screen_common_items(
            source, _calibration(2), items=ITEMS[1:], progress=False, **options
        )
    return res, [w for w in caught if str(w.message).startswith("screen_common_items(), ")]


def test_screening_gives_each_link_warning_once() -> None:
    """At the user's call, with the steps; the item stays in the anchor set until step 2."""
    bad = _with_item_block(_calibration(3), "i4", lambda v: 1e6 * v)
    for item, shift in (("i7", 4.0), ("i9", 2.5)):
        d = float(bad.parameters.query(f"item == {item!r} and param == 'd'")["estimate"].iloc[0])
        bad = _with_parameters(bad, item, d=d + shift)
    res, found = _screen(bad, statistic="displacement", threshold=1.0)
    assert res.removed_items == ("i7", "i9")
    assert len(found) == 1
    assert found[0].filename == __file__ and found[0].category is FlexpyirtWarning
    text = str(found[0].message)
    assert "steps 0, 1, 2: " in text and "source: ['i4']" in text
    assert "final link" not in text


def test_screening_says_when_the_final_link_is_free_of_the_warning() -> None:
    bad = _with_item_block(_calibration(3), "i4", lambda v: 1e6 * v)
    d = float(bad.parameters.query("item == 'i4' and param == 'd'")["estimate"].iloc[0])
    res, found = _screen(
        _with_parameters(bad, "i4", d=d + 4.0), statistic="displacement", threshold=1.0
    )
    assert res.removed_items == ("i4",)
    assert len(found) == 1
    assert "step 0: " in str(found[0].message)
    assert "The final link does not give this warning." in str(found[0].message)


def test_screening_gives_one_convergence_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("flexpyirt.screening.link", partial(link, max_iter=1))
    source = _calibration(3)
    d = float(source.parameters.query("item == 'i7' and param == 'd'")["estimate"].iloc[0])
    res, found = _screen(
        _with_parameters(source, "i7", d=d + 4.0), statistic="displacement", threshold=1.0
    )
    assert len(res.history) > 1 and not res.history["converged"].any()
    assert [w.category for w in found] == [ConvergenceWarning]
    assert found[0].filename == __file__


def test_screening_relays_the_warnings_before_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(*_: Any, **__: Any) -> Any:
        warnings.warn("unusable", FlexpyirtWarning, stacklevel=2)
        raise SpecificationError("no link")

    monkeypatch.setattr("flexpyirt.screening.link", failing)
    with (
        pytest.warns(FlexpyirtWarning, match="step 0: unusable") as caught,
        pytest.raises(SpecificationError, match="no link"),
    ):
        screen_common_items(_calibration(3), _calibration(2), progress=False)
    assert caught[0].filename == __file__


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
    # The 3PL slopes are imprecise, but none is a step (#403).
    assert not any(_steps(res) for res in fits)


# ---- where the warnings point (#412) -------------------------------------------------------


@cache
def _two_factor_fits() -> tuple[FitResult, FitResult]:
    """A two-factor fit, and the same one marked as rotated."""
    factors = {"F1": ITEMS[:6], "F2": ITEMS[6:]}
    model = Model.uniform(TwoPL(), items=ITEMS).with_factors(factors)
    data = _responses(3, np.full(12, 1.2), np.zeros(12), 300)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FlexpyirtWarning)
        res = fit(model, data, progress=False)
    return res, replace(res, _rotation=cast(Any, object()))


def _shifted_two_factor() -> FitResult:
    return _with_parameters(_two_factor_fits()[0], "i7", d=2.0)


def _bad_item() -> FitResult:
    return _with_item_block(_calibration(3), "i4", lambda v: 1e6 * v)


def _shifted_item() -> FitResult:
    """A calibration in which the screening flags ``i7``."""
    source = _calibration(3)
    d = float(source.parameters.query("item == 'i7' and param == 'd'")["estimate"].iloc[0])
    return _with_parameters(source, "i7", d=d + 4.0)


def _no_strict_minimum(*_: Any, **__: Any) -> tuple[np.ndarray, bool]:
    return np.full((2, 12), np.nan), False


_Case = tuple[Callable[..., Any], Callable[[], tuple[Any, ...]], dict[str, Any], type[Warning], str]
_SCREEN = {"items": ITEMS[1:], "progress": False, "statistic": "displacement", "threshold": 1.0}
_LOCATION_CASES: dict[str, _Case] = {
    "link: not converged": (
        link,
        lambda: (_calibration(3), _calibration(2)),
        {"items": ITEMS[1:], "max_iter": 1},
        ConvergenceWarning,
        "did not converge",
    ),
    "link: rotated": (
        link,
        lambda: _two_factor_fits()[::-1],
        {},
        FlexpyirtWarning,
        "rotated exploratory",
    ),
    "link: unusable item": (
        link,
        lambda: (_bad_item(), _calibration(2)),
        {"items": ITEMS[1:]},
        FlexpyirtWarning,
        "is unusable",
    ),
    "link_multiple: not converged": (
        link_multiple,
        lambda: ({"a": _calibration(2), "b": _calibration(3)},),
        {"items": ITEMS[1:], "max_iter": 1},
        ConvergenceWarning,
        "did not converge",
    ),
    "link_multiple: no strict minimum": (
        link_multiple,
        lambda: ({"a": _calibration(2), "b": _calibration(3)},),
        {"items": ITEMS[1:], "method": "joint_haebara"},
        FlexpyirtWarning,
        "strict local minimum",
    ),
    "link_multiple: unusable item": (
        link_multiple,
        lambda: ({"a": _calibration(2), "b": _bad_item()},),
        {"items": ITEMS[1:]},
        FlexpyirtWarning,
        "is unusable",
    ),
    "link_multiple, 2 factors: not converged": (
        link_multiple,
        lambda: ({"a": _two_factor_fits()[0], "b": _shifted_two_factor()},),
        {"max_iter": 1},
        ConvergenceWarning,
        "did not converge",
    ),
    "link_multiple, 2 factors: rotated": (
        link_multiple,
        lambda: (dict(zip("ab", _two_factor_fits(), strict=True)),),
        {},
        FlexpyirtWarning,
        "rotated exploratory",
    ),
    "link_multiple, 2 factors: unusable item": (
        link_multiple,
        lambda: (
            {
                "a": _two_factor_fits()[0],
                "b": _with_item_block(_two_factor_fits()[0], "i7", lambda v: 1e6 * v),
            },
        ),
        {},
        FlexpyirtWarning,
        "is unusable",
    ),
    "screen_common_items: max_iter": (
        screen_common_items,
        lambda: (_shifted_item(), _calibration(2)),
        {**_SCREEN, "max_iter": 0},
        ScreeningWarning,
        "stopped after max_iter",
    ),
    "screen_common_items: min_items": (
        screen_common_items,
        lambda: (_shifted_item(), _calibration(2)),
        {**_SCREEN, "min_items": 11},
        ScreeningWarning,
        "fewer than min_items",
    ),
    "screen_common_items: from link": (
        screen_common_items,
        lambda: (_bad_item(), _calibration(2)),
        {**_SCREEN, "purify": False},
        FlexpyirtWarning,
        "step 0: ",
    ),
}


@pytest.mark.parametrize("decorated", [True, False], ids=["decorated", "undecorated"])
@pytest.mark.parametrize("name", _LOCATION_CASES)
def test_warnings_point_at_the_call(
    name: str, decorated: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With and without the frame that ``full_precision`` puts around the function."""
    function, make_args, options, category, text = _LOCATION_CASES[name]
    if "strict minimum" in name:
        monkeypatch.setattr("flexpyirt.linking._joint_linking_jacobian", _no_strict_minimum)
    args = make_args()
    call = function if decorated else inspect.unwrap(function)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        line = cast(Any, inspect.currentframe()).f_lineno + 1
        call(*args, **options)
    assert any(w.category is category and text in str(w.message) for w in caught)
    assert [(w.filename, w.lineno) for w in caught] == [(__file__, line)] * len(caught)


@pytest.mark.parametrize("function", [link, link_multiple, screen_common_items])
def test_the_precision_warning_points_at_the_call(
    function: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_precision, "_warned", set())
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    forms = (_calibration(3), _calibration(2))
    args = (dict(zip("ab", forms, strict=True)),) if function is link_multiple else forms
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        line = cast(Any, inspect.currentframe()).f_lineno + 1
        function(*args, items=ITEMS[1:])
    found = [w for w in caught if w.category is PrecisionWarning]
    assert [(w.filename, w.lineno) for w in found] == [(__file__, line)]
