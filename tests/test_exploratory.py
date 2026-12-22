"""Exploratory MIRT specification, identification and starting values (DESIGN.md §41.2–§41.4)."""

from __future__ import annotations

import json
import warnings
from dataclasses import replace
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
import pytest

from flexpyirt import (
    BAEM,
    GPCM,
    GRM,
    PCM,
    FitResult,
    FourPL,
    Model,
    Nominal,
    Normal,
    Rasch,
    ThreePL,
    TwoPL,
    fit,
    item_parameter_covariance,
    link,
    link_chain,
    link_multiple,
    project,
)
from flexpyirt._compile import build_table, exploratory_slope_starts
from flexpyirt.errors import FlexpyirtWarning, SpecificationError

ITEMS = [f"i{j}" for j in range(8)]


def _model(n_factors: int = 2, anchors: Any = None) -> Model:
    return Model.uniform(TwoPL(), items=ITEMS).with_exploratory_factors(n_factors, anchors=anchors)


@cache
def _two_factor_data(n: int = 1000, seed: int = 3) -> tuple[pd.DataFrame, np.ndarray]:
    """Simulated 2PL responses with two correlated clusters and small cross-loadings."""
    rng = np.random.default_rng(seed)
    slopes = np.zeros((len(ITEMS), 2))
    slopes[:4, 0] = rng.uniform(1.2, 2.0, 4)
    slopes[4:, 1] = rng.uniform(1.2, 2.0, 4)
    slopes[:, 0] += 0.3
    d = rng.normal(0.0, 0.8, len(ITEMS))
    theta = rng.standard_normal((n, 2))
    prob = 1.0 / (1.0 + np.exp(-(theta @ slopes.T + d)))
    y = (rng.random(prob.shape) < prob).astype(int)
    return pd.DataFrame(y, columns=ITEMS), slopes


# ---- specification -------------------------------------------------------------------------


def test_echelon_pattern_default_anchors() -> None:
    model = _model(3)
    assert model.exploratory
    assert model.factor_names == ("F1", "F2", "F3")
    # As mirt: the last item loads on F1 only, the one before it on F1 and F2.
    assert model.anchor_items == ("i7", "i6")
    assert model.factors is not None
    assert model.factors[0][1] == tuple(ITEMS)
    assert model.factors[1][1] == tuple(ITEMS[:7])
    assert model.factors[2][1] == tuple(ITEMS[:6])
    assert not model.correlated_factors
    assert model.item_factors("i7") == (0,)
    assert model.item_factors("i6") == (0, 1)
    assert model.item_factors("i5") == (0, 1, 2)


def test_user_anchors() -> None:
    model = _model(3, anchors=["i5", "i2"])
    assert model.anchor_items == ("i5", "i2")
    assert model.item_factors("i5") == (0,)
    assert model.item_factors("i2") == (0, 1)
    assert model.item_factors("i0") == (0, 1, 2)


def test_echelon_zeros_are_the_only_fixed_slopes() -> None:
    data, _ = _two_factor_data()
    table = build_table(_model(2), data.to_numpy())
    slopes = table[table["param"].isin(["a1", "a2"])]
    fixed = slopes[~slopes["free"].astype(bool)]
    assert list(zip(fixed["item"], fixed["param"], strict=True)) == [("i7", "a2")]
    assert float(fixed["value"].iloc[0]) == 0.0


@pytest.mark.parametrize("item_model", [GRM(4), GPCM(3), ThreePL(), FourPL(), Nominal(4)])
def test_item_models_accepted(item_model: object) -> None:
    model = Model.uniform(item_model, items=ITEMS).with_exploratory_factors(2)  # type: ignore[arg-type]
    assert model.exploratory


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda: _model(1), "2 to 9 factors"),
        (lambda: _model(10), "2 to 9 factors"),
        (lambda: _model(True), "integer"),
        (lambda: Model.uniform(TwoPL(), items=ITEMS[:3]).with_exploratory_factors(3), "at least 4"),
        (lambda: _model(3, anchors=["i1"]), "2 distinct items"),
        (lambda: _model(3, anchors=["i1", "i1"]), "2 distinct items"),
        (lambda: _model(2, anchors="i1"), "single string"),
        (lambda: _model(2, anchors=["nope"]), "Unknown items"),
        (
            lambda: Model.uniform(Rasch(), items=ITEMS).with_exploratory_factors(2),
            "2PL, 3PL, 4PL, GRM, GPCM and nominal",
        ),
        (
            lambda: Model.uniform(PCM(3), items=ITEMS).with_exploratory_factors(2),
            "2PL, 3PL, 4PL, GRM, GPCM and nominal",
        ),
        (
            lambda: _model(2).with_groups({"a": Normal(), "b": Normal()}),
            "multiple groups",
        ),
        (lambda: _model(2).fix(item="i3", a1=1.0), "cannot be fixed"),
        (
            lambda: _model(2).equal_across_items(items=["i1", "i2"], params=["a1"]),
            "constrained equal",
        ),
        (lambda: _model(2).with_factors({"x": ["i0"], "y": None}), "exploratory"),
        (
            lambda: (
                Model.uniform(TwoPL(), items=ITEMS)
                .with_factors({"x": ITEMS[:4], "y": ITEMS[4:]})
                .with_exploratory_factors(2)
            ),
            "already has a factor structure",
        ),
        (
            lambda: (
                Model.uniform(TwoPL(), items=ITEMS)
                .with_latent(Normal.free())
                .with_exploratory_factors(2)
            ),
            "N\\(0, I\\)",
        ),
    ],
)
def test_invalid_specifications(build: object, match: str) -> None:
    with pytest.raises(SpecificationError, match=match):
        build()  # type: ignore[operator]


def test_intercepts_and_priors_allowed() -> None:
    model = _model(2).fix(item="i3", d=0.5)
    assert model.exploratory


# ---- starting values -----------------------------------------------------------------------


def test_starting_slopes_echelon_and_close_to_truth() -> None:
    data, slopes = _two_factor_data(n=3000)
    start = exploratory_slope_starts(_model(2), data.to_numpy())
    assert start is not None
    assert start[7, 1] == 0.0
    assert start[7, 0] > 0.0
    assert start[:, 1].sum() > 0.0
    # Rotation-invariant comparison with the generating slopes: the normal-ogive conversion is
    # approximate, so only the structure of A A^T is checked, not its scale.
    upper = np.triu_indices(len(ITEMS))
    implied, true = (start @ start.T)[upper], (slopes @ slopes.T)[upper]
    assert np.corrcoef(implied, true)[0, 1] > 0.9


def test_starting_slopes_user_anchors() -> None:
    data, _ = _two_factor_data()
    model = Model.uniform(TwoPL(), items=ITEMS).with_exploratory_factors(3, anchors=["i6", "i3"])
    start = exploratory_slope_starts(model, data.to_numpy())
    assert start is not None
    assert start[6, 1] == start[6, 2] == 0.0
    assert start[3, 2] == 0.0
    assert start[6, 0] > 0.0
    assert start[3, 1] > 0.0


def test_fallback_when_efa_fails() -> None:
    # Three factors for four items leave the EFA with negative degrees of freedom.
    data, _ = _two_factor_data()
    model = Model.uniform(TwoPL(), items=ITEMS[:4]).with_exploratory_factors(3)
    y = data[ITEMS[:4]].to_numpy()
    assert exploratory_slope_starts(model, y) is None
    with pytest.warns(FlexpyirtWarning, match="confirmatory default starts"):
        table = build_table(model, y)
    assert np.all(np.isfinite(table["value"].to_numpy(dtype=float)))


# ---- fitting and JSON ----------------------------------------------------------------------


@cache
@cache
def _fit(anchors: tuple[str, ...] | None = None) -> FitResult:
    data, _ = _two_factor_data()
    model = _model(2, anchors=anchors)
    return fit(model, data, method=BAEM(tol=1e-7))


@pytest.mark.slow
def test_anchor_choice_does_not_change_the_fit() -> None:
    default = _fit()
    other = _fit(("i2",))
    assert default.converged and other.converged
    assert other.loglik == pytest.approx(default.loglik, abs=1e-5)

    def slope_matrix(res: FitResult) -> np.ndarray:
        return res.items[["a1", "a2"]].to_numpy(dtype=float)

    a, b = slope_matrix(default), slope_matrix(other)
    np.testing.assert_allclose(a @ a.T, b @ b.T, atol=2e-3)
    np.testing.assert_allclose(
        default.items["d"].to_numpy(dtype=float), other.items["d"].to_numpy(dtype=float), atol=1e-3
    )


@pytest.mark.slow
def test_json_round_trip() -> None:
    res = _fit()
    payload = json.loads(res.to_json())
    assert payload["model"]["exploratory"] is True
    loaded = FitResult.from_json(res.to_json())
    assert loaded._model.exploratory
    assert loaded._model.anchor_items == ("i7",)
    assert loaded.loglik == res.loglik

    payload["model"]["factors"][1]["items"] = ITEMS
    with pytest.raises(SpecificationError, match="echelon"):
        FitResult.from_json(json.dumps(payload))


# ---- reflection, loadings and rotated results (DESIGN.md §41.2, §41.6, §41.7) ---------------


def test_reflection_makes_column_sums_positive() -> None:
    from flexpyirt.fit import _reflect_exploratory, _slope_matrix

    data, _ = _two_factor_data()
    model = _model(2)
    table = build_table(model, data.to_numpy())
    table["free_id"] = -1
    free = table["free"].to_numpy(dtype=bool)
    table.loc[free, "free_id"] = np.arange(int(free.sum()))
    eta = table.loc[free, "value"].to_numpy(dtype=float)
    slopes = table.loc[free, "param"].to_numpy() == "a2"
    flipped = np.where(slopes, -eta, eta)
    assert _slope_matrix(flipped, table, model)[:, 1].sum() < 0
    out = _reflect_exploratory(flipped, table, model)
    np.testing.assert_array_equal(out, eta)


@pytest.mark.slow
def test_loadings_identities() -> None:
    res = _fit()
    none = res.loadings(rotation="none")
    a = res.items[["a1", "a2"]].to_numpy(dtype=float) / 1.702
    expected = a / np.sqrt(1.0 + (a**2).sum(axis=1, keepdims=True))
    np.testing.assert_allclose(none.pattern.to_numpy(), expected, atol=1e-12)
    assert none.rotation is None
    for rotation in ("oblimin", "varimax", "geomin", "promax"):
        lo = res.loadings(rotation=rotation)
        np.testing.assert_allclose(lo.communality.to_numpy(), none.communality.to_numpy())
        np.testing.assert_allclose(
            lo.structure.to_numpy(), lo.pattern.to_numpy() @ lo.phi.to_numpy(), atol=1e-12
        )
        # Communality from the rotated pattern and Phi: h2 = diag(L Phi L^T).
        h2 = np.einsum("jm,mk,jk->j", lo.pattern, lo.phi, lo.pattern)
        np.testing.assert_allclose(h2, none.communality.to_numpy(), atol=1e-10)
    summary = res.summary(rotation="varimax")
    assert "Standardized loadings (rotation: varimax)" in summary
    assert "Anchor items:   i7 (exploratory)" in summary


@pytest.mark.slow
def test_rotated_result_is_the_same_model() -> None:
    res = _fit()
    data, _ = _two_factor_data()
    rotated = res.rotate("oblimin")
    assert rotated.loglik == res.loglik
    assert rotated.n_params == res.n_params
    assert rotated.aic == res.aic
    lo = res.loadings(rotation="oblimin")
    # Same likelihood at the rotated parameters (recomputed on the data).
    eap = res.score(data.iloc[:20], method="EAP")[["theta_F1", "theta_F2"]].to_numpy()
    eap_rot = rotated.score(data.iloc[:20], method="EAP")[["theta_F1", "theta_F2"]].to_numpy()
    np.testing.assert_allclose(eap_rot, eap @ lo.rotation.rotation_matrix, atol=1e-8)  # type: ignore[union-attr]
    assert rotated.latent["cor_12"].iloc[0] == pytest.approx(lo.phi.iloc[0, 1])
    assert "Rotation:       oblimin (oblique)" in rotated.summary()
    for call in (
        lambda: rotated.to_json(),
        lambda: rotated.lagrange(data, free=["i0.a1"]),
        lambda: rotated.rotate("varimax"),
        lambda: rotated.loadings(),
        lambda: project(rotated, data),
    ):
        with pytest.raises(SpecificationError, match="rotated"):
            call()


@pytest.mark.slow
@pytest.mark.parametrize("rotation", ["varimax", "oblimin"])
def test_fit_statistics_of_a_rotated_result(rotation: str) -> None:
    """S-X2 and M2 count the slopes, which the rotated table fixes (DESIGN.md §41.7, #351)."""
    res = _fit()
    data, _ = _two_factor_data()
    rotated = res.rotate(rotation, se=False)
    s_x2 = res.item_fit(data, progress=False)
    assert (s_x2["df"] > 0).all()
    pd.testing.assert_frame_equal(rotated.item_fit(data, progress=False), s_x2)
    m2 = res.m2(data, progress=False)
    n_items = len(ITEMS)
    assert m2["df"].iloc[0] == n_items * (n_items + 1) // 2 - res.n_params
    pd.testing.assert_frame_equal(rotated.m2(data, progress=False), m2)
    # These use no parameter count; rotated axes on the same grid differ by quadrature error only.
    ld, ld_rotated = (r.local_dependence(data).pairs for r in (res, rotated))
    pd.testing.assert_frame_equal(ld_rotated, ld, atol=1e-3, rtol=1e-3)


@pytest.mark.slow
def test_fit_statistics_do_not_depend_on_the_anchors() -> None:
    """M2 is the same for every identification; S-X2 except for the anchors' df (§41.7)."""
    data, _ = _two_factor_data()
    res, other = _fit(), _fit(("i2",))
    m2, m2_other = (r.m2(data, progress=False) for r in (res, other))
    pd.testing.assert_frame_equal(m2, m2_other, atol=1e-3, rtol=1e-3)
    fit_a, fit_b = (r.item_fit(data, progress=False) for r in (res, other))
    np.testing.assert_allclose(fit_a["s_x2"], fit_b["s_x2"], rtol=1e-2)
    # The anchor (i7 by default) has one slope fixed at 0, so one free parameter less.
    np.testing.assert_array_equal(
        fit_a["df"] - (fit_a["item"] == "i7"), fit_b["df"] - (fit_b["item"] == "i2")
    )


@pytest.mark.slow
def test_rotated_fit_gives_no_link_standard_errors() -> None:
    """Its vcov leaves out the slopes, so the delta method would understate the errors (#348)."""
    res = _fit()
    copy = replace(res)
    rotated = res.rotate("oblimin", se=False)
    rotated_copy = replace(rotated)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FlexpyirtWarning)
        plain = link(res, copy, transformation="oblique")
    assert plain.vcov is not None
    assert np.all(np.asarray(plain.A_se) > 0.0)

    # The constants stay: the identity here, and T^T from the unrotated to the rotated axes.
    with pytest.warns(FlexpyirtWarning, match="here source, target"):
        both = link(rotated, rotated_copy, transformation="oblique")
    np.testing.assert_allclose(both.A, np.eye(2), atol=1e-8)
    with pytest.warns(FlexpyirtWarning, match="here target"):
        onto = link(copy, rotated, transformation="oblique")
    rotation = res.loadings(rotation="oblimin").rotation
    assert rotation is not None
    np.testing.assert_allclose(onto.A, rotation.rotation_matrix.T, atol=1e-6)
    chain = link_chain([plain, onto])
    for lk in (both, onto, onto.inverse(), chain):
        assert lk.vcov is None
        assert np.all(np.isnan(lk.A_se))
        assert np.all(np.isnan(lk.B_se))

    with pytest.warns(FlexpyirtWarning, match="here form 'b'"):
        multiple = link_multiple({"a": res, "b": rotated}, transformation="oblique")
    assert multiple.vcov is None
    assert np.all(np.isnan(multiple.links["b"].A_se))
    assert np.all(np.isnan(multiple.between("a", "b").A_se))

    # Without a covariance there is nothing to leave out, so no warning.
    bare = replace(rotated, vcov=None)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FlexpyirtWarning)
        assert link(bare, replace(bare), transformation="oblique").vcov is None


@pytest.mark.slow
def test_item_parameter_covariance_refuses_rotated_slopes() -> None:
    res = _fit()
    rotated = res.rotate("varimax", se=False)
    assert item_parameter_covariance(res, "a1", "d")["x_var"].gt(0.0).all()
    for x, y in (("a1", "d"), ("d", "a2")):
        with pytest.raises(SpecificationError, match="rotated"):
            item_parameter_covariance(rotated, x, y)


@pytest.mark.slow
def test_lagrange_refuses_the_echelon_zeros() -> None:
    data, _ = _two_factor_data()
    with pytest.raises(SpecificationError, match="echelon zeros"):
        _fit().lagrange(data, free=["i7.a2"])


def test_rotation_needs_an_exploratory_fit() -> None:
    data, _ = _two_factor_data()
    conf = fit(
        Model.uniform(TwoPL(), items=ITEMS).with_factors({"x": ITEMS[:4], "y": ITEMS[4:]}),
        data,
        method=BAEM(tol=1e-3),
        se=None,
    )
    with pytest.raises(SpecificationError, match="exploratory"):
        conf.loadings()
    with pytest.raises(SpecificationError, match="exploratory"):
        conf.rotate()
    with pytest.raises(SpecificationError, match="exploratory"):
        conf.summary(rotation="oblimin")


@pytest.mark.slow
@pytest.mark.parametrize("rotation", ["oblimin", "varimax", "geomin", "promax"])
def test_rotated_standard_errors_match_finite_differences(rotation: str) -> None:
    """Implicit differentiation against central differences of the whole rotation."""
    from flexpyirt import rotate
    from flexpyirt._exploratory import standardized_loadings

    res = _fit()
    lo = res.loadings(rotation=rotation, se=True)
    assert lo.pattern_se is not None
    params = res.parameters
    slope_rows = params[params["param"].isin(["a1", "a2"]) & params["free"]]
    ids = slope_rows["free_id"].to_numpy(dtype=int)
    eta = np.asarray(res._eta, dtype=float)
    cols = {name: j for j, name in enumerate(ITEMS)}
    pos = [
        (cols[i], int(p[1:]) - 1)
        for i, p in zip(slope_rows["item"], slope_rows["param"], strict=True)
    ]
    t_hat = lo.rotation.rotation_matrix  # type: ignore[union-attr]

    def rotated(e: np.ndarray) -> np.ndarray:
        slopes = np.zeros((len(ITEMS), 2))
        for (j, m), k in zip(pos, ids, strict=True):
            slopes[j, m] = e[k]
        out = rotate(standardized_loadings(slopes), method=rotation, tol=1e-12)  # type: ignore[arg-type]
        # Follow the same solution: align each column with the estimate's.
        lam = out.loadings.to_numpy()
        sign = np.sign((lam * lo.pattern.to_numpy()).sum(axis=0))
        phi = out.phi.to_numpy() * np.outer(sign, sign)
        return np.concatenate([(lam * sign).ravel(), phi[np.triu_indices(2, 1)]])

    h = 1e-5
    jac = np.zeros((rotated(eta).shape[0], eta.shape[0]))
    for k in ids:
        step = np.zeros_like(eta)
        step[k] = h
        jac[:, k] = (rotated(eta + step) - rotated(eta - step)) / (2 * h)
    assert res.vcov is not None
    se = np.sqrt(np.diag(jac @ res.vcov @ jac.T))
    np.testing.assert_allclose(lo.pattern_se.to_numpy().ravel(), se[:16], rtol=1e-4, atol=1e-7)
    if lo.phi_se is not None:
        assert lo.phi_se.iloc[0, 1] == pytest.approx(se[16], rel=1e-4)
    del t_hat


@pytest.mark.slow
def test_rotated_standard_errors_do_not_depend_on_the_anchors() -> None:
    a = _fit().loadings(rotation="oblimin", se=True)
    b = _fit(("i2",)).loadings(rotation="oblimin", se=True)
    assert a.pattern_se is not None and b.pattern_se is not None
    # The rotated factors may come out in another order (rotation does not fix the order).
    order = np.argmax(np.abs(a.pattern.to_numpy().T @ b.pattern.to_numpy()), axis=1)
    assert sorted(order) == [0, 1]
    np.testing.assert_allclose(a.pattern.to_numpy(), b.pattern.to_numpy()[:, order], atol=2e-4)
    np.testing.assert_allclose(
        a.pattern_se.to_numpy(), b.pattern_se.to_numpy()[:, order], rtol=2e-2
    )


@pytest.mark.slow
def test_compare_fits_warns_for_exploratory_factor_counts() -> None:
    from flexpyirt import compare_fits

    data, _ = _two_factor_data()
    one = fit(Model.uniform(TwoPL(), items=ITEMS), data, method=BAEM(tol=1e-6))
    two = _fit()
    three = fit(_model(3), data, method=BAEM(tol=1e-4), se=None)
    rotated = two.rotate("varimax", se=False)
    for pair in ((one, two), (two, three), (one, rotated)):
        with pytest.warns(FlexpyirtWarning, match="not chi-square"):
            table = compare_fits(*pair)
        assert table["df"].iloc[1] == pair[1].n_params - pair[0].n_params


@cache
def _nominal_fit() -> FitResult:
    """Exploratory nominal fit (K = 3) where one item's interior score exceeds K - 1."""
    rng = np.random.default_rng(11)
    n_items, n = 8, 1500
    slopes = np.zeros((n_items, 2))
    slopes[:5, 0] = rng.uniform(0.8, 1.4, 5)
    slopes[3:, 1] = rng.uniform(0.8, 1.4, 5)
    ak = np.tile([0.0, 1.0, 2.0], (n_items, 1))
    ak[0, 1] = 2.8  # interior score above K - 1 = 2: mirt's Lambdas() rescales by 2.8 / 2
    ak[5, 1] = 0.6
    d = np.column_stack([np.zeros(n_items), rng.normal(0.3, 0.5, (n_items, 2)).cumsum(axis=1)])
    theta = rng.standard_normal((n, 2))
    eta = (theta @ slopes.T)[:, :, None] * ak[None] + d[None]
    prob = np.exp(eta - eta.max(axis=2, keepdims=True))
    prob /= prob.sum(axis=2, keepdims=True)
    y = (rng.random((n, n_items, 1)) > prob.cumsum(axis=2)).sum(axis=2)
    data = pd.DataFrame(y, columns=ITEMS)
    model = Model.uniform(Nominal(3), items=ITEMS).with_exploratory_factors(2)
    return fit(model, data, method=BAEM(tol=1e-8, max_iter=20_000, squarem=True))


@pytest.mark.slow
def test_nominal_slope_scale_follows_the_largest_score() -> None:
    """mirt's Lambdas(): sqrt((K - 1) 1.702) max(ak) / (K - 1) for nominal items (DESIGN §41.6)."""
    from flexpyirt._exploratory import slope_matrix, slope_scales, standardized_loadings

    res = _nominal_fit()
    assert res.converged
    ak1 = res.items["ak1"].to_numpy(dtype=float)
    assert ak1[0] > 2.0
    expected = np.sqrt(2 * 1.702) * np.maximum(ak1, 2.0) / 2.0
    np.testing.assert_allclose(slope_scales(res), expected, rtol=1e-12)
    lam = standardized_loadings(slope_matrix(res), scales=expected)
    lo = res.loadings(rotation="none")
    np.testing.assert_allclose(lo.pattern.to_numpy(), lam, atol=1e-12)


@pytest.mark.slow
def test_nominal_rotated_standard_errors_match_finite_differences() -> None:
    """The delta method differentiates the nominal scale through ak (DESIGN §41.7)."""
    from flexpyirt import rotate
    from flexpyirt._exploratory import nominal_scale, standardized_loadings

    res = _nominal_fit()
    lo = res.loadings(rotation="oblimin", se=True)
    assert lo.pattern_se is not None and res.vcov is not None
    params = res.parameters
    free = params[params["free"].astype(bool) & (params["item"].isin(ITEMS))]
    eta = np.asarray(res._eta, dtype=float)
    cols = {name: j for j, name in enumerate(ITEMS)}

    def rotated(e: np.ndarray) -> np.ndarray:
        slopes = np.zeros((len(ITEMS), 2))
        ak1 = np.full(len(ITEMS), 1.0)
        for item, param, k in zip(free["item"], free["param"], free["free_id"], strict=True):
            if param in ("a1", "a2"):
                slopes[cols[item], int(param[1:]) - 1] = e[k]
            elif param == "ak1":
                ak1[cols[item]] = e[k]
        scales = np.array([nominal_scale(3, np.array([v])) for v in ak1])
        out = rotate(standardized_loadings(slopes, scales=scales), method="oblimin", tol=1e-12)
        lam = out.loadings.to_numpy()
        sign = np.sign((lam * lo.pattern.to_numpy()).sum(axis=0))
        flat: np.ndarray = (lam * sign).ravel()
        return flat

    h = 1e-5
    ids = free["free_id"].to_numpy(dtype=int)
    jac = np.zeros((2 * len(ITEMS), eta.shape[0]))
    for k in ids:
        step = np.zeros_like(eta)
        step[k] = h
        jac[:, k] = (rotated(eta + step) - rotated(eta - step)) / (2 * h)
    se = np.sqrt(np.diag(jac @ res.vcov @ jac.T))
    np.testing.assert_allclose(lo.pattern_se.to_numpy().ravel(), se, rtol=1e-4, atol=1e-7)
