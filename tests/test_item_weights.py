"""Common-item weights of the Haebara links (``item_weights=``; DESIGN.md §47.10; V98h, V107).

Reference values: ``validation/r/v98h_item_weights_reference.R`` ->
``tests/reference/sirt/v98h_item_weights.json`` for two forms (the criterion written in base R, and
``sirt::linking.haebara`` with a large weight on the source study), and the weighted runs of
``tests/reference/sirt/v107_joint_haebara.json`` for several forms. sirt scales the weights of
every item to sum to 1 over its forms; the scaled weights are passed here.
"""

from __future__ import annotations

import json
from functools import cache
from typing import Any

import numpy as np
import pytest

from flexpyirt import FitResult, Model, TwoPL, link, link_multiple
from flexpyirt.errors import SpecificationError
from tests._reference import SIRT_REFERENCE_DIR, check_reference_meta
from tests.test_m5_linking import _make_fixed_fit
from tests.test_m6_linking_multidim import _KNOWN, _TARGET, _fixed_fit, _source_params
from tests.test_robust_linking import _fitted_forms, _grid, _link_fixed

CASES = ("v98_2pl", "v98_3pl", "v98_graded")
LOSSES = ("squared", "power_p1", "power_p0.5", "pseudo_huber")


@cache
def _reference(name: str = "v98h_item_weights") -> dict[str, Any]:
    raw = dict(json.loads((SIRT_REFERENCE_DIR / f"{name}.json").read_text()))
    check_reference_meta(raw["meta"])
    return raw


def _loss_kwargs(result: dict[str, Any]) -> dict[str, Any]:
    return {"loss": result["loss"], **dict(result["loss_parameters"] or {})}


# ---- Two forms -----------------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("direction", ["nonsym", "sym"])
@pytest.mark.parametrize("loss", LOSSES)
@pytest.mark.parametrize("name", CASES)
def test_link_matches_r_reference(name: str, loss: str, direction: str) -> None:
    case = _reference()["cases"][name]
    result = case["results"][f"{loss}_{direction}"]
    got = _link_fixed(
        name,
        symmetric=result["symmetric"],
        item_weights=case["item_weights"],
        **_loss_kwargs(result),
    )
    assert got.converged
    assert got.item_weights == case["item_weights"]
    np.testing.assert_allclose([got.A, got.B], [result["A"], result["B"]], atol=1e-8)
    assert got.criterion == pytest.approx(result["criterion"], rel=1e-10)


@pytest.mark.slow
@pytest.mark.parametrize("loss", ["squared", "power_p1", "power_p0.5"])
def test_link_matches_sirt(loss: str) -> None:
    """sirt with weight 1e4 / omega_j on the source study, which leaves a gap of order 1e-5."""
    case = _reference()["cases"]["v98_2pl"]
    kwargs = _loss_kwargs(case["results"][f"{loss}_nonsym"])
    got = _link_fixed("v98_2pl", item_weights=case["item_weights"], **kwargs)
    want = _reference()["sirt"][loss]
    np.testing.assert_allclose([got.A, got.B], [want["A"], want["B"]], atol=1e-4)


@pytest.mark.parametrize("loss", ["squared", "power"])
def test_link_weights_of_one_zero_and_another_scale(loss: str) -> None:
    items = [f"i{j:02d}" for j in range(1, 21)]
    kwargs: dict[str, Any] = {"loss": loss}
    plain = _link_fixed("v98_2pl", **kwargs)
    ones = _link_fixed("v98_2pl", item_weights=dict.fromkeys(items[:4], 1), **kwargs)
    assert plain.item_weights == {} and ones.item_weights == dict.fromkeys(items, 1.0)
    np.testing.assert_allclose([ones.A, ones.B], [plain.A, plain.B], atol=1e-10)
    assert ones.criterion == pytest.approx(plain.criterion, rel=1e-12)
    assert "weighted items" in ones.summary() and "weighted items" not in plain.summary()

    # Weight 0 leaves an item out, but its transformed parameters stay in the table.
    zero = _link_fixed("v98_2pl", item_weights=dict.fromkeys(items[:3], 0.0), **kwargs)
    dropped = _link_fixed("v98_2pl", items=items[3:], **kwargs)
    np.testing.assert_allclose([zero.A, zero.B], [dropped.A, dropped.B], atol=1e-9)
    assert zero.common_items == plain.common_items

    big = _link_fixed("v98_2pl", item_weights=dict.fromkeys(items, 1e6), **kwargs)
    assert big.converged
    np.testing.assert_allclose([big.A, big.B], [plain.A, plain.B], atol=1e-10)
    assert big.criterion == pytest.approx(1e6 * plain.criterion, rel=1e-10)


@pytest.mark.slow
@pytest.mark.parametrize(
    "options",
    [{}, {"loss": "power"}, {"loss": "pseudo_huber", "huber_scale": 0.05}],
    ids=["squared", "power", "pseudo_huber"],
)
def test_link_standard_errors(options: dict[str, Any]) -> None:
    """The derivatives against central differences of a criterion written in NumPy."""
    source, target = _fitted_forms()
    items = list(source._model.item_names)
    omega = np.random.default_rng(3).uniform(0.2, 2.0, len(items))
    nodes, weights = _grid()
    got = link(
        source,
        target,
        method="haebara",
        nodes=nodes,
        weights=weights,
        tol=1e-12,
        item_weights=dict(zip(items, omega, strict=True)),
        **options,
    )
    assert got.vcov is not None

    def rho(d: np.ndarray) -> np.ndarray:
        if options.get("loss") == "power":
            return np.asarray(np.sqrt(d**2 + 1e-3))
        if options.get("loss") == "pseudo_huber":
            return np.asarray(2 * 0.05**2 * (np.sqrt(1 + (d / 0.05) ** 2) - 1))
        return d**2

    def table(res: FitResult) -> np.ndarray:
        wide = res.parameters.pivot(index="item", columns="param", values="estimate")
        return wide.loc[items, ["a", "d"]].to_numpy(dtype=float)

    def criterion(ab: np.ndarray, src: np.ndarray, tgt: np.ndarray) -> Any:
        p_t = 1 / (1 + np.exp(-(nodes[:, None] * tgt[:, 0] + tgt[:, 1])))
        moved = (nodes[:, None] - ab[1]) / ab[0]
        p_s = 1 / (1 + np.exp(-(moved * src[:, 0] + src[:, 1])))
        return 2 * np.sum(weights[:, None] * omega * rho(p_t - p_s))

    def gradient(ab: np.ndarray, src: np.ndarray, tgt: np.ndarray) -> np.ndarray:
        h = 1e-4
        steps = h * np.eye(2)
        return np.array(
            [
                (
                    8 * (criterion(ab + e, src, tgt) - criterion(ab - e, src, tgt))
                    - (criterion(ab + 2 * e, src, tgt) - criterion(ab - 2 * e, src, tgt))
                )
                / (12 * h)
                for e in steps
            ]
        )

    params = [table(source), table(target)]
    ab = np.array([got.A, got.B])
    assert got.criterion == pytest.approx(criterion(ab, *params), rel=1e-10)
    np.testing.assert_allclose(gradient(ab, *params), 0.0, atol=1e-9)

    h = 1e-4
    hessian = np.stack(
        [(gradient(ab + e, *params) - gradient(ab - e, *params)) / (2 * h) for e in h * np.eye(2)]
    )
    vcov = np.zeros((2, 2))
    for side, res in enumerate((source, target)):
        assert res.vcov is not None
        jac = np.zeros((2, 2 * len(items)))
        free = res.parameters.query("item in @items").reset_index(drop=True)
        for k, (item, param) in enumerate(zip(free["item"], free["param"], strict=True)):
            cell = items.index(str(item)), ["a", "d"].index(str(param))
            ends = []
            for sign in (1.0, -1.0):
                moved = [p.copy() for p in params]
                moved[side][cell] += sign * h
                ends.append(gradient(ab, *moved))
            jac[:, k] = -np.linalg.solve(hessian, (ends[0] - ends[1]) / (2 * h))
        cov = np.asarray(res.vcov)[: 2 * len(items), : 2 * len(items)]
        vcov += jac @ cov @ jac.T
    np.testing.assert_allclose(got.vcov, vcov, rtol=1e-5, atol=1e-10)


@pytest.mark.slow
def test_link_with_two_factors() -> None:
    a_true, beta_true = _KNOWN["oblique"]
    target = _fixed_fit(_TARGET, cor=0.3, seed=1)
    params = _source_params(a_true, beta_true)
    drifted = next(iter(params))
    params[drifted][-1] += 0.5
    source = _fixed_fit(params, cor=0.1, seed=2)
    options: dict[str, Any] = {"method": "haebara", "transformation": "oblique"}
    plain = link(source, target, **options)
    assert np.max(np.abs(plain.A - a_true)) > 1e-3
    got = link(source, target, item_weights={drifted: 0.0}, **options)
    np.testing.assert_allclose(got.A, a_true, atol=1e-8)
    np.testing.assert_allclose(got.B, beta_true, atol=1e-8)
    half = link(source, target, item_weights={drifted: 0.5}, **options)
    double = link(
        source, target, item_weights={i: 1.0 if i == drifted else 2.0 for i in params}, **options
    )
    np.testing.assert_allclose(half.A, double.A, atol=1e-8)
    assert double.criterion == pytest.approx(2 * half.criterion, rel=1e-8)


@pytest.mark.slow
@pytest.mark.parametrize(
    "loss",
    [
        {"loss": "power", "power": 1.0, "smoothing": 1e-3},
        {"loss": "pseudo_huber", "huber_scale": 0.03},
    ],
)
def test_robust_link_with_two_factors(loss: dict[str, Any]) -> None:
    """The robust loss and the weights both act on a link of two factors."""
    a_true, beta_true = _KNOWN["oblique"]
    target = _fixed_fit(_TARGET, cor=0.3, seed=1)
    params = _source_params(a_true, beta_true)
    drifted = next(iter(params))
    params[drifted][-1] += 0.5
    source = _fixed_fit(params, cor=0.1, seed=2)
    options: dict[str, Any] = {"method": "haebara", "transformation": "oblique"}

    def error(result: Any) -> float:
        return float(max(np.max(np.abs(result.A - a_true)), np.max(np.abs(result.B - beta_true))))

    light = {drifted: 0.25}
    squared, squared_light = (
        link(source, target, item_weights=w, **options) for w in (None, light)
    )
    robust, robust_light = (
        link(source, target, item_weights=w, **options, **loss) for w in (None, light)
    )
    assert robust_light.converged
    # Each of the two reduces the error that the other leaves.
    assert error(robust_light) < 0.5 * min(error(robust), error(squared_light))
    assert max(error(robust), error(squared_light)) < error(squared)
    without = link(source, target, item_weights={drifted: 0.0}, **options, **loss)
    np.testing.assert_allclose(without.A, a_true, atol=1e-8)
    np.testing.assert_allclose(without.B, beta_true, atol=1e-8)
    scaled = {name: 0.75 if name == drifted else 3.0 for name in params}
    triple = link(source, target, item_weights=scaled, **options, **loss)
    np.testing.assert_allclose(triple.A, robust_light.A, atol=1e-8)
    assert triple.criterion == pytest.approx(3 * robust_light.criterion, rel=1e-8)


# ---- Several forms -------------------------------------------------------------------------------


@cache
def _forms() -> dict[str, FitResult]:
    """The forms of V107 with every parameter fixed."""
    out = {}
    for seed, form in enumerate(_reference("v107_joint_haebara")["forms"]):
        rows = [r for r in _reference("v107_joint_haebara")["parameters"] if r["form"] == form]
        params = {r["item"]: np.array([r["a"], -r["a"] * r["b"]]) for r in rows}
        model = Model.from_items({item: TwoPL() for item in params})
        out[form] = _make_fixed_fit(model, params, seed=seed)
    return out


def _joint(**kwargs: Any) -> Any:
    ref = _reference("v107_joint_haebara")
    return link_multiple(
        _forms(),
        method="joint_haebara",
        nodes=np.asarray(ref["nodes"]),
        weights=np.asarray(ref["weights"]),
        **kwargs,
    )


def _scaled_weights(run: dict[str, Any]) -> dict[str, dict[str, float]]:
    ref = _reference("v107_joint_haebara")
    out: dict[str, dict[str, float]] = {form: {} for form in ref["forms"]}
    for row, weight in zip(ref["parameters"], run["weights_used"], strict=True):
        out[row["form"]][row["item"]] = float(weight)
    return out


@pytest.mark.slow
@pytest.mark.parametrize("name", list(_reference("v107_joint_haebara")["runs"]))
def test_link_multiple_matches_sirt(name: str) -> None:
    run = _reference("v107_joint_haebara")["runs"][name]
    given = _scaled_weights(run)
    options: dict[str, Any] = {}
    if run["dist"] != "L2":
        options = {"loss": "power", "power": run["power"], "smoothing": run["smoothing"]}
    got = _joint(item_weights=given, **options)
    assert got.converged
    np.testing.assert_allclose(got.constants["A"], run["A"], atol=1e-8)
    np.testing.assert_allclose(got.constants["B"], run["B"], atol=1e-8)
    # sirt sums one of the two category curves.
    assert got.criterion == pytest.approx(2 * run["criterion"], rel=1e-10)
    assert got.item_weights == given
    assert all(linked.item_weights == given[form] for form, linked in got.links.items())
    assert "weighted items" in got.summary()


@pytest.mark.slow
def test_link_multiple_weight_forms_and_zero() -> None:
    items = _reference("v107_joint_haebara")["items"]
    plain = _joint()
    by_item = _joint(item_weights={items[0]: 3.0})
    by_form = _joint(item_weights={form: {items[0]: 3.0} for form in _forms()})
    np.testing.assert_array_equal(by_item.constants["A"], by_form.constants["A"])
    assert abs(by_item.constants["A"][1] - plain.constants["A"][1]) > 1e-6
    same = _joint(item_weights={item: 4.0 for item in items})
    np.testing.assert_allclose(same.constants["B"], plain.constants["B"], atol=1e-9)
    assert same.criterion == pytest.approx(4 * plain.criterion, rel=1e-10)

    # Weight 0 in one form is the same as a form without that item.
    forms = _forms()
    first = next(iter(forms))
    kept = [i for i in forms[first]._model.item_names if i != items[0]]
    table = forms[first].parameters.pivot(index="item", columns="param", values="estimate")
    shorter = _make_fixed_fit(
        Model.from_items({i: TwoPL() for i in kept}),
        {i: table.loc[i, ["a", "d"]].to_numpy(dtype=float) for i in kept},
        seed=9,
    )
    ref = _reference("v107_joint_haebara")
    without = link_multiple(
        {**forms, first: shorter},
        method="joint_haebara",
        nodes=np.asarray(ref["nodes"]),
        weights=np.asarray(ref["weights"]),
    )
    zero = _joint(item_weights={first: {items[0]: 0.0}})
    np.testing.assert_allclose(zero.constants["A"], without.constants["A"], atol=1e-9)
    np.testing.assert_allclose(zero.constants["B"], without.constants["B"], atol=1e-9)


# ---- Errors --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("given", "match"),
    [
        ([1.0, 2.0], "must be a mapping"),
        ({"nope": 1.0}, "not common items"),
        ({"i01": -1.0}, "non-negative"),
        ({"i01": float("nan")}, "non-negative"),
        ({"i01": True}, "non-negative"),
        ({"i01": "1"}, "non-negative"),
        ({f"i{j:02d}": 0.0 for j in range(1, 21)}, "positive weight"),
    ],
)
def test_link_checks_the_weights(given: Any, match: str) -> None:
    with pytest.raises(SpecificationError, match=match):
        _link_fixed("v98_2pl", item_weights=given)


def test_weights_need_a_haebara_method() -> None:
    forms = _forms()
    with pytest.raises(SpecificationError, match="needs method='haebara'"):
        link(forms["f2"], forms["f1"], item_weights={"i01": 2.0})
    with pytest.raises(SpecificationError, match="needs method='joint_haebara'"):
        link_multiple(forms, item_weights={"i01": 2.0})


def test_link_multiple_checks_the_weights() -> None:
    items = _reference("v107_joint_haebara")["items"]
    present = {form: list(res._model.item_names) for form, res in _forms().items()}
    absent = next(item for item in items if item not in present["f1"])
    everywhere = next(item for item in items if all(item in own for own in present.values()))
    bad: list[tuple[Any, str]] = [
        (2.0, "must be a mapping"),
        ({"f1": {everywhere: 1.0}, everywhere: 1.0}, "mixes"),
        ({"f9": {everywhere: 1.0}}, "unknown forms"),
        ({"f1": {absent: 1.0}}, "not common items"),
        ({everywhere: 0.0}, "fewer than two forms"),
        ({f: {everywhere: 0.0} for f in ("f1", "f2", "f3")}, "fewer than two forms"),
    ]
    for given, match in bad:
        with pytest.raises(SpecificationError, match=match):
            _joint(item_weights=given)


def test_weights_can_disconnect_the_forms() -> None:
    a, d = np.full(4, 1.0), np.linspace(-1.0, 1.0, 4)
    forms = {
        name: _make_fixed_fit(
            Model.from_items({f"i{j}": TwoPL() for j in range(4)}),
            {f"i{j}": np.array([a[j], d[j]]) for j in range(4)},
            seed=k,
        )
        for k, name in enumerate(("f1", "f2", "f3", "f4"))
    }
    given = {
        name: {f"i{j}": float((j < 2) == (name in ("f1", "f2"))) for j in range(4)}
        for name in forms
    }
    with pytest.raises(SpecificationError, match="not connected"):
        link_multiple(forms, method="joint_haebara", item_weights=given)
