"""Unit tests for item designs (LLTM; DESIGN.md §39, #184). TAM comparison: V67."""

from __future__ import annotations

import json
from functools import cache

import numpy as np
import pandas as pd
import pytest

from flexpyirt import BAEM, GPCM, GRM, PCM, FitResult, Model, Normal, Rasch, TwoPL, fit
from flexpyirt.errors import IdentificationError, SpecificationError

ITEMS = [f"i{j}" for j in range(8)]


@cache
def _data() -> pd.DataFrame:
    rng = np.random.default_rng(184)
    q = np.column_stack([np.ones(8), np.tile([0, 1], 4)])
    d = q @ np.array([0.2, -0.7])
    theta = rng.normal(0, 1.0, 1000)
    p = 1 / (1 + np.exp(-(theta[:, None] + d)))
    return pd.DataFrame((rng.random(p.shape) < p).astype(float), columns=ITEMS)


def _design() -> pd.DataFrame:
    return pd.DataFrame({"intercept": np.ones(8), "hard": np.tile([0.0, 1.0], 4)}, index=ITEMS)


@cache
def _fit() -> FitResult:
    spec = Model.uniform(Rasch(), items=ITEMS).with_item_design(_design())
    return fit(spec, _data(), method=BAEM(tol=1e-9))


def test_identity_design_is_the_unstructured_model() -> None:
    plain = fit(Model.uniform(Rasch(), items=ITEMS), _data(), method=BAEM(tol=1e-9))
    eye = pd.DataFrame(np.eye(8), index=ITEMS, columns=[f"b{j}" for j in range(8)])
    structured = fit(
        Model.uniform(Rasch(), items=ITEMS).with_item_design(eye), _data(), method=BAEM(tol=1e-9)
    )
    assert structured.loglik == pytest.approx(plain.loglik, abs=1e-8)
    d_plain = plain.parameters.loc[plain.parameters["param"] == "d"]
    design = structured.item_design
    assert design is not None
    np.testing.assert_allclose(design["estimate"], d_plain["estimate"], atol=1e-6)
    np.testing.assert_allclose(design["se"], d_plain["se"], rtol=1e-6)


def test_result_tables() -> None:
    res = _fit()
    design = res.item_design
    assert design is not None
    assert list(design["feature"]) == ["intercept", "hard"]
    assert design["estimate"].to_numpy()[1] == pytest.approx(-0.7, abs=0.15)
    d_rows = res.parameters[res.parameters["param"] == "d"]
    assert not d_rows["free"].any()
    np.testing.assert_allclose(
        d_rows["estimate"], _design().to_numpy() @ design["estimate"].to_numpy(), rtol=1e-12
    )
    assert np.all(d_rows["se"] > 0)
    assert res.n_params == 2 + 1  # beta + latent variance
    assert res.history["loglik"].diff().dropna().ge(-1e-8).all()  # monotone EM
    scores = res.score(_data())
    assert scores.shape == (len(_data()), 2)


def test_two_pl_slope_design() -> None:
    spec = Model.uniform(TwoPL(), items=ITEMS).with_item_design(
        pd.DataFrame({"a": np.ones(8)}, index=ITEMS), param="a"
    )
    res = fit(spec, _data(), method=BAEM(tol=1e-8))
    design = res.item_design
    assert design is not None and np.isfinite(design["se"].to_numpy()[0])
    a_rows = res.parameters[res.parameters["param"] == "a"]
    np.testing.assert_allclose(a_rows["estimate"], design["estimate"].to_numpy()[0])


def test_errors() -> None:
    base = Model.uniform(Rasch(), items=ITEMS)
    with pytest.raises(SpecificationError, match="unknown items"):
        base.with_item_design(pd.DataFrame({"x": [1.0]}, index=["nope"]))
    with pytest.raises(SpecificationError, match="no parameter"):
        base.with_item_design(_design(), param="g")
    with pytest.raises(SpecificationError, match="DataFrame"):
        base.with_item_design(np.ones((8, 2)))  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="single-group"):
        base.with_groups(a=Normal.standard(), b=Normal.free()).with_item_design(_design())
    collinear = _design().assign(twice=lambda f: 2 * f["hard"])
    with pytest.raises(IdentificationError, match="full column rank"):
        fit(base.with_item_design(collinear), _data())
    with pytest.raises(SpecificationError, match="item design"):
        fit(base.with_item_design(_design()), _data(), se="sandwich")
    with pytest.raises(SpecificationError, match="param= is only"):
        base.with_item_design(_multi_design(), param="d")
    with pytest.raises(SpecificationError, match="listed twice"):
        base.with_item_design(pd.concat([_design(), _design()]))


def test_not_combined_with_latent_regression() -> None:
    with pytest.raises(SpecificationError, match="latent regression"):
        Model.uniform(Rasch(), items=ITEMS).with_latent_regression(["x"]).with_item_design(
            _design()
        )


def _multi_design() -> pd.DataFrame:
    index = pd.MultiIndex.from_tuples([(i, "d") for i in ITEMS])
    return pd.DataFrame(_design().to_numpy(), index=index, columns=_design().columns)


def _assert_same_fit(loaded: FitResult, res: FitResult) -> None:
    pd.testing.assert_frame_equal(loaded.parameters, res.parameters, check_exact=True)
    pd.testing.assert_frame_equal(loaded.items, res.items, check_exact=True)
    assert loaded.item_design is not None and res.item_design is not None
    pd.testing.assert_frame_equal(loaded.item_design, res.item_design, check_exact=True)
    assert loaded._model == res._model
    assert (loaded.loglik, loaded.n_params, loaded.aic) == (res.loglik, res.n_params, res.aic)
    if res.vcov is None:
        assert loaded.vcov is None and loaded._design_vcov is None
    else:
        np.testing.assert_array_equal(loaded.vcov, res.vcov)
        np.testing.assert_array_equal(loaded._design_vcov, res._design_vcov)
    pd.testing.assert_frame_equal(loaded.score(_data()), res.score(_data()), check_exact=True)


def test_json_round_trip() -> None:
    res = _fit()
    payload = json.loads(res.to_json())
    assert payload["schema_version"] >= 15
    assert payload["model"]["design_features"] == ["intercept", "hard"]
    assert payload["model"]["item_design"][1] == {"item": "i1", "param": "d", "values": [1.0, 1.0]}
    assert set(payload["item_design"]) == {"estimate", "se", "vcov"}
    _assert_same_fit(FitResult.from_json(res.to_json()), res)
    no_se = fit(Model.uniform(Rasch(), items=ITEMS).with_item_design(_design()), _data(), se=None)
    assert json.loads(no_se.to_json())["item_design"]["vcov"] is None
    _assert_same_fit(FitResult.from_json(no_se.to_json()), no_se)
    # A plain fit writes the (empty) model keys but no top-level item_design.
    plain = json.loads(fit(Model.uniform(Rasch(), items=ITEMS), _data(), se=None).to_json())
    assert plain["model"]["item_design"] == [] and "item_design" not in plain


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda p: p.pop("item_design"), "Missing required key 'item_design'"),
        (lambda p: p["item_design"]["estimate"].pop(), "must have 2 entries"),
        (lambda p: p["item_design"].update(estimate=[0.0, 0.0]), "item design value"),
        (lambda p: p["item_design"]["se"].__setitem__(0, -1.0), "non-negative"),
        (lambda p: p["item_design"].update(vcov=None), "exactly when vcov is null"),
        (lambda p: p["item_design"]["vcov"][0].__setitem__(0, 9.0), "leading block"),
        (lambda p: p["model"].update(design_features=[]), "both be empty"),
        (lambda p: p["model"]["item_design"][0].update(param="zz"), "no parameter"),
        (lambda p: p["parameters"][1].update(free=True), "item design|free_id"),
        (lambda p: p.update(schema_version=13), "item_design|design_features"),
    ],
)
def test_json_checks(mutate: object, match: str) -> None:
    payload = json.loads(_fit().to_json())
    mutate(payload)  # type: ignore[operator]
    with pytest.raises(SpecificationError, match=match):
        FitResult.from_json(json.dumps(payload))


def test_json_rejects_design_keys_without_design() -> None:
    payload = json.loads(fit(Model.uniform(Rasch(), items=ITEMS), _data(), se=None).to_json())
    payload["item_design"] = {"estimate": [], "se": [], "vcov": None}
    with pytest.raises(SpecificationError, match="Unexpected key 'item_design'"):
        FitResult.from_json(json.dumps(payload))


def test_multi_index_design_is_the_plain_design() -> None:
    spec = Model.uniform(Rasch(), items=ITEMS)
    assert spec.with_item_design(_multi_design()) == spec.with_item_design(_design())
    assert spec.with_item_design(_design()).design_params == ("d",)


@cache
def _graded_data() -> pd.DataFrame:
    rng = np.random.default_rng(1842)
    theta = rng.normal(0, 1.0, 1500)
    slopes = np.array([1.2, 0.9, 1.5, 1.1, 1.3, 0.8])
    d = np.array([1.0, -0.8])  # common intercepts
    z = slopes[None, :, None] * theta[:, None, None] + d[None, None, :]
    y = (rng.random((theta.size, 6, 1)) < 1 / (1 + np.exp(-z))).sum(axis=2)
    return pd.DataFrame(y.astype(float), columns=[f"g{j}" for j in range(6)])


@pytest.mark.parametrize("params", [("d1",), ("a", "d1")])
def test_graded_equality_design_is_equal_across_items(params: tuple[str, ...]) -> None:
    """A design of indicator columns equals ``equal_across_items`` (GRM thresholds; §39)."""
    data = _graded_data()
    items = list(data.columns)
    base = Model.uniform(GRM(n_categories=3), items=items)
    shared = fit(base.equal_across_items(items=items, params=list(params)), data)
    keys = [(item, param) for param in params for item in items]
    design = pd.DataFrame(
        [[float(param == p) for p in params] for _, param in keys],
        index=pd.MultiIndex.from_tuples(keys),
        columns=list(params),
    )
    structured = fit(base.with_item_design(design), data)
    assert structured.loglik == pytest.approx(shared.loglik, abs=1e-7)
    assert structured.n_params == shared.n_params
    coef = structured.item_design
    assert coef is not None
    first = shared.parameters.set_index(["item", "param"])
    for k, param in enumerate(params):
        assert coef["estimate"].iloc[k] == pytest.approx(
            first.loc[("g0", param), "estimate"], abs=1e-5
        )
        assert coef["se"].iloc[k] == pytest.approx(first.loc[("g0", param), "se"], rel=1e-4)
    pd.testing.assert_frame_equal(
        structured.score(data), shared.score(data), check_exact=False, atol=1e-5
    )


def test_polytomous_identity_design_is_the_unstructured_model() -> None:
    """``Q = I`` on every threshold of PCM items reproduces the unstructured PCM fit."""
    data = _graded_data()
    items = list(data.columns)
    base = Model.uniform(PCM(n_categories=3), items=items)
    keys = [(item, f"d{k}") for item in items for k in (1, 2)]
    eye = pd.DataFrame(
        np.eye(len(keys)),
        index=pd.MultiIndex.from_tuples(keys),
        columns=[f"{i}_{p}" for i, p in keys],
    )
    plain = fit(base, data, method=BAEM(tol=1e-9))
    structured = fit(base.with_item_design(eye), data, method=BAEM(tol=1e-9))
    assert structured.loglik == pytest.approx(plain.loglik, abs=1e-8)
    coef = structured.item_design
    assert coef is not None
    want = plain.parameters.set_index(["item", "param"]).loc[keys]
    np.testing.assert_allclose(coef["estimate"], want["estimate"], atol=1e-6)
    np.testing.assert_allclose(coef["se"], want["se"], rtol=1e-5)


def test_gpcm_design_round_trips_through_json() -> None:
    data = _graded_data()
    items = list(data.columns)
    keys = [(item, f"d{k}") for item in items for k in (1, 2)]
    design = pd.DataFrame(
        [[float(k[-1]), float(k == "d2")] for _, k in keys],
        index=pd.MultiIndex.from_tuples(keys),
        columns=["location", "step2"],
    )
    res = fit(Model.uniform(GPCM(n_categories=3), items=items).with_item_design(design), data)
    assert res.converged
    loaded = FitResult.from_json(res.to_json())
    pd.testing.assert_frame_equal(loaded.parameters, res.parameters, check_exact=True)
    pd.testing.assert_frame_equal(loaded.items, res.items, check_exact=True)
    assert loaded._model.design_params == ("d1", "d2")
