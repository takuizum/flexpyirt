"""Standard errors of equated scores, chain links and inverse links (DESIGN.md §35, #180).

The equateIRT comparison is ``tests/test_r_equating_se.py`` (V63). Here the delta-method SEs are
checked against central differences of the whole pipeline (fits -> link -> equating), which
does not use the implicit-function derivatives, and the API's rules are tested.
"""

from __future__ import annotations

import dataclasses
import warnings
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
import pytest

from flexpyirt import (
    BAEM,
    FitResult,
    LinkResult,
    Model,
    Quadrature,
    TwoPL,
    fit,
    irt_equate,
    link,
    link_chain,
    scale_table,
)
from flexpyirt.errors import SpecificationError
from flexpyirt.linking import delta_vcov

QUAD = Quadrature.equispaced(31, bounds=(-5, 5))
NODES = np.linspace(-4, 4, 15)
WEIGHTS = np.exp(-0.5 * NODES**2) / np.sum(np.exp(-0.5 * NODES**2))


def _simulate(
    items: list[str], a: np.ndarray, d: np.ndarray, seed: int, shift: float
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    theta = rng.normal(shift, 1.0, 800)
    p = 1 / (1 + np.exp(-(np.outer(theta, a) + d)))
    return pd.DataFrame((rng.random(p.shape) < p).astype(float), columns=items)


@cache
def _fits() -> tuple[FitResult, FitResult, FitResult]:
    """Three forms of 6 items; consecutive forms share 3 items."""
    rng = np.random.default_rng(180)
    a = rng.lognormal(0, 0.25, 12)
    d = rng.normal(0, 1, 12)
    names = [f"i{k}" for k in range(12)]
    out = []
    for f, start in enumerate((0, 3, 6)):
        cols = list(range(start, start + 6))
        data = _simulate([names[c] for c in cols], a[cols], d[cols], 10 + f, 0.3 * f)
        spec = Model.uniform(TwoPL(), items=data.columns)
        out.append(fit(spec, data, quadrature=QUAD, method=BAEM(tol=1e-9)))
    return out[0], out[1], out[2]


def _shifted(res: FitResult, k: int, step: float) -> FitResult:
    """``res`` with free parameter ``k`` moved by ``step`` (estimates and ``_eta``)."""
    eta = np.asarray(res._eta, dtype=float).copy()
    eta[k] += step
    params = res.parameters.copy()
    rows = params["free_id"] == k
    params.loc[rows, "estimate"] = params.loc[rows, "estimate"] + step
    return dataclasses.replace(res, _eta=eta, parameters=params)


def _numeric_se(fn, fits: list[FitResult], step: float = 1e-5) -> np.ndarray:  # type: ignore[no-untyped-def]
    """SEs of ``fn(*fits)`` from central differences over every free parameter of every fit."""
    var = 0.0
    for idx, res in enumerate(fits):
        cols = []
        for k in range(res._eta.shape[0]):
            plus = list(fits)
            minus = list(fits)
            plus[idx] = _shifted(res, k, step)
            minus[idx] = _shifted(res, k, -step)
            cols.append((fn(*plus) - fn(*minus)) / (2 * step))
        grad = np.column_stack(cols)
        assert res.vcov is not None
        var = var + np.einsum("si,ij,sj->s", grad, res.vcov, grad)
    return np.sqrt(np.asarray(var))


def _link(src: FitResult, tgt: FitResult) -> LinkResult:
    return link(src, tgt, method="haebara", nodes=NODES, weights=WEIGHTS, tol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("method", ["true_score", "observed_score"])
def test_equated_se_equals_central_differences_through_the_link(method: str) -> None:
    f1, f2, _ = _fits()
    kwargs: dict[str, Any] = {"method": method}
    if method == "observed_score":
        kwargs |= {"population": "synthetic", "synthetic_weight": 0.5}

    def equated(new: FitResult, old: FitResult) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lk = _link(new, old)
        table = irt_equate(new, old, link=lk, **kwargs).table
        return table["equated"].to_numpy()

    got = irt_equate(f1, f2, link=_link(f1, f2), se=True, **kwargs).table
    want = _numeric_se(equated, [f1, f2])
    inner = slice(1, -1)  # the end points are fixed by the boundary rules
    np.testing.assert_allclose(got["equated_se"].to_numpy()[inner], want[inner], rtol=1e-4)


@pytest.mark.slow
def test_chain_se_equals_central_differences() -> None:
    f1, f2, f3 = _fits()

    def constants(a: FitResult, b: FitResult, c: FitResult) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            chain = link_chain([_link(a, b), _link(b, c)])
        return np.array([chain.A, chain.B])

    chain = link_chain([_link(f1, f2), _link(f2, f3)])
    want = _numeric_se(constants, [f1, f2, f3])
    np.testing.assert_allclose([chain.A_se, chain.B_se], want, rtol=1e-4)


def test_chain_composes_the_constants() -> None:
    f1, f2, f3 = _fits()
    l12, l23 = _link(f1, f2), _link(f2, f3)
    chain = link_chain([l12, l23])
    assert pytest.approx(l23.A * l12.A, rel=1e-14) == chain.A
    assert pytest.approx(l23.A * l12.B + l23.B, rel=1e-14) == chain.B
    theta = np.linspace(-2, 2, 5)
    np.testing.assert_allclose(
        chain.transform_theta(theta), l23.transform_theta(l12.transform_theta(theta)), rtol=1e-13
    )
    assert chain.vcov is not None and np.all(np.linalg.eigvalsh(chain.vcov) > 0)
    assert "chain of 2 links" in chain.summary()
    # A middle form enters both links: its covariance makes the chain differ from adding the
    # two links' variances as if they were independent.
    independent = (l23.A * l12.A_se) ** 2 + (l12.A * l23.A_se) ** 2
    assert chain.A_se**2 != pytest.approx(independent, rel=1e-3)


def test_inverse_link() -> None:
    f1, f2, _ = _fits()
    l12 = _link(f1, f2)
    inv = l12.inverse()
    assert pytest.approx(1 / l12.A, rel=1e-14) == inv.A
    assert pytest.approx(-l12.B / l12.A, rel=1e-14) == inv.B
    back = inv.inverse()
    assert pytest.approx(l12.A, rel=1e-14) == back.A and pytest.approx(l12.B, abs=1e-14) == back.B
    assert back.vcov is not None and l12.vcov is not None
    np.testing.assert_allclose(back.vcov, l12.vcov, rtol=1e-12, atol=1e-16)
    assert set(inv.items["item"]) == set(f2._model.item_names)
    theta = np.array([-1.0, 0.5])
    np.testing.assert_allclose(inv.transform_theta(l12.transform_theta(theta)), theta)
    # Equating in the other direction uses the inverse link.
    table = irt_equate(f2, f1, link=inv, se=True).table
    assert np.all(np.isfinite(table["equated_se"]))


def test_concurrent_calibration_keeps_the_correlations() -> None:
    f1, _, _ = _fits()
    items = list(f1._model.item_names)
    table = irt_equate(f1, f1, new_items=items[:3], old_items=items[3:], se=True).table
    assert np.all(np.isfinite(table["equated_se"]))
    assert table["equated_se"].iloc[1:-1].gt(0).all()


def test_delta_vcov_adds_derivatives_on_one_fit() -> None:
    f1, _, _ = _fits()
    assert f1.vcov is not None
    one = np.ones((1, 2))
    joint = delta_vcov([(f1, np.array([0, 1]), one), (f1, np.array([1, 2]), one)], 1)
    grad = np.zeros(f1._eta.shape[0])
    grad[[0, 2]] = 1.0
    grad[1] = 2.0
    assert joint is not None
    assert joint[0, 0] == pytest.approx(grad @ f1.vcov @ grad, rel=1e-12)
    no_vcov = dataclasses.replace(f1, vcov=None)
    assert delta_vcov([(no_vcov, np.array([0]), np.ones((1, 1)))], 1) is None


def test_errors() -> None:
    f1, f2, f3 = _fits()
    l12, l23 = _link(f1, f2), _link(f2, f3)
    with pytest.raises(SpecificationError, match="at least two"):
        link_chain([l12])
    with pytest.raises(SpecificationError, match="do not connect"):
        link_chain([l23, l12])
    hand_made = dataclasses.replace(l12, _sensitivity=(), _fits=None)
    with pytest.raises(SpecificationError, match="not a result of link"):
        link_chain([hand_made, l23])
    with pytest.raises(SpecificationError, match="link's derivatives"):
        irt_equate(f1, f2, link=hand_made, se=True)
    no_se = dataclasses.replace(f2, vcov=None)
    with pytest.raises(SpecificationError, match="covariance matrices"):
        irt_equate(f2, no_se, new_items=None, se=True)
    with pytest.raises(SpecificationError, match="se must be a bool"):
        irt_equate(f1, f2, link=l12, se="yes")  # type: ignore[arg-type]


# ---- scale_table(..., link=, se=True) ------------------------------------------------------


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
@pytest.mark.parametrize("method", ["true_score", "EAPsum"])
def test_scale_table_conversion_se_equals_central_differences(method: str) -> None:
    f1, f2, _ = _fits()

    def theta(new: FitResult, old: FitResult) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lk = _link(new, old)
        table = scale_table(new, slope=10.0, intercept=50.0, method=method, link=lk)  # type: ignore[arg-type]
        return table["theta"].to_numpy()

    got = scale_table(
        f1,
        slope=10.0,
        intercept=50.0,
        method=method,
        link=_link(f1, f2),
        se=True,  # type: ignore[arg-type]
    )
    want = _numeric_se(theta, [f1, f2])
    inner = slice(1, -1) if method == "true_score" else slice(None)
    np.testing.assert_allclose(got["theta_conversion_se"].to_numpy()[inner], want[inner], rtol=1e-4)
    np.testing.assert_allclose(
        got["scale_score_conversion_se"], 10.0 * got["theta_conversion_se"], rtol=1e-14
    )


def test_scale_table_with_a_link() -> None:
    f1, f2, _ = _fits()
    lk = _link(f1, f2)
    table = scale_table(f1, slope=1.0, intercept=0.0, link=lk, se=True)
    # True-score theta on the old scale is the one irt_equate solves for.
    eq = irt_equate(f1, f2, link=lk).table
    inner = np.isfinite(table["theta"])
    np.testing.assert_allclose(table["theta"][inner], eq["theta"][inner], rtol=1e-12)
    assert np.all(np.isnan(table["theta_conversion_se"][~inner]))
    assert np.all(table["theta_conversion_se"][inner] > 0)
    # Without a link, theta is on the fit's own scale and only its parameters enter.
    own = scale_table(f1, slope=1.0, intercept=0.0, se=True)
    np.testing.assert_allclose(table["theta"][inner], lk.A * own["theta"][inner] + lk.B, rtol=1e-10)
    assert "theta_conversion_se" not in scale_table(f1, slope=1.0, intercept=0.0).columns


def test_scale_table_errors() -> None:
    f1, f2, _ = _fits()
    lk = _link(f1, f2)
    with pytest.raises(SpecificationError, match="does not contain"):
        scale_table(f2, slope=1.0, intercept=0.0, link=lk)
    with pytest.raises(SpecificationError, match="se must be a bool"):
        scale_table(f1, slope=1.0, intercept=0.0, se=1)  # type: ignore[arg-type]
    hand_made = dataclasses.replace(lk, _sensitivity=(), _fits=None)
    with pytest.raises(SpecificationError, match="link's derivatives"):
        scale_table(f1, slope=1.0, intercept=0.0, link=hand_made, se=True)
    with pytest.raises(SpecificationError, match="covariance matrices"):
        scale_table(dataclasses.replace(f1, vcov=None), slope=1.0, intercept=0.0, se=True)
