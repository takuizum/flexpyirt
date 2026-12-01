"""Simultaneous linking of several forms, ``link_multiple()`` (DESIGN.md §35, #180).

The equateMultiple comparison is ``tests/test_r_link_multiple.py`` (V70). Here the delta-method
standard errors are checked against central differences of the whole pipeline (perturbed fits ->
``link_multiple()``), constants are recovered exactly from forms whose parameters are exact
transformations of one another, and the API's rules are tested.
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import get_args

import numpy as np
import pytest

from flexpyirt import FitResult, MultipleLinkResult, irt_equate, link_multiple
from flexpyirt.errors import SpecificationError
from flexpyirt.linking import MultipleLinkMethod
from tests.test_equating_se import NODES, WEIGHTS, _fits, _numeric_se

METHODS: tuple[MultipleLinkMethod, ...] = get_args(MultipleLinkMethod)


def _multiple(
    fits: list[FitResult], method: MultipleLinkMethod, base: int = 0
) -> MultipleLinkResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return link_multiple(
            fits, base=base, method=method, nodes=NODES, weights=WEIGHTS, tol=1e-12
        )


def _with_params(res: FitResult, values: dict[str, tuple[float, float]]) -> FitResult:
    """``res`` with the slope and intercept of the given items replaced."""
    eta = np.asarray(res._eta, dtype=float).copy()
    params = res.parameters.copy()
    for item, (a, d) in values.items():
        for param, value in (("a", a), ("d", d)):
            rows = (params["item"] == item) & (params["param"] == param)
            eta[int(params.loc[rows, "free_id"].iloc[0])] = value
            params.loc[rows, "estimate"] = value
    return dataclasses.replace(res, _eta=eta, parameters=params)


def _exact_forms(constants: list[tuple[float, float]]) -> list[FitResult]:
    """The three forms with parameters that are exact transformations of common base values."""
    rng = np.random.default_rng(7)
    slopes = rng.uniform(0.8, 2.0, 12)
    difficulties = rng.normal(0, 1, 12)
    out = []
    for res, (a_t, b_t) in zip(_fits(), constants, strict=True):
        values = {}
        for item in res._model.item_names:
            k = int(item[1:])
            a = slopes[k] * a_t  # slope on the form's scale
            b = (difficulties[k] - b_t) / a_t
            values[item] = (a, -a * b)
        out.append(_with_params(res, values))
    return out


@pytest.mark.slow
@pytest.mark.parametrize("method", METHODS)
def test_exact_recovery(method: MultipleLinkMethod) -> None:
    constants = [(1.0, 0.0), (0.8, 0.3), (1.3, -0.4)]
    got = _multiple(_exact_forms(constants), method)
    np.testing.assert_allclose(got.constants["A"], [c[0] for c in constants], rtol=1e-9)
    np.testing.assert_allclose(got.constants["B"], [c[1] for c in constants], atol=1e-9)
    assert got.converged
    if method in ("haebara", "stocking_lord"):
        assert got.criterion < 1e-18


@pytest.mark.slow
@pytest.mark.parametrize("method", METHODS)
def test_se_equals_central_differences(method: MultipleLinkMethod) -> None:
    fits = list(_fits())

    def constants(*forms: FitResult) -> np.ndarray:
        got = _multiple(list(forms), method)
        return np.concatenate([got.constants["A"].to_numpy()[1:], got.constants["B"][1:]])

    got = _multiple(fits, method)
    want = _numeric_se(constants, fits)
    assert got.vcov is not None
    np.testing.assert_allclose(np.sqrt(np.diag(got.vcov)), want, rtol=1e-4)

    # between() keeps the correlation of the two links it combines.
    def between(*forms: FitResult) -> np.ndarray:
        lk = _multiple(list(forms), method).between("form2", "form3")
        return np.array([lk.A, lk.B])

    lk = got.between("form2", "form3")
    np.testing.assert_allclose([lk.A_se, lk.B_se], _numeric_se(between, fits), rtol=1e-4)


@pytest.mark.slow
def test_links_and_between() -> None:
    fits = list(_fits())
    got = _multiple(fits, "haebara", base=1)
    assert got.base == "form2"
    assert set(got.links) == {"form1", "form3"}
    row = got.constants.set_index("form").loc["form2"]
    assert (row["A"], row["B"], row["A_se"], row["B_se"]) == (1.0, 0.0, 0.0, 0.0)
    l1, l3 = got.links["form1"], got.links["form3"]
    assert l1.common_items == ("i3", "i4", "i5")
    assert l1._fits is not None and l1._fits[1] is fits[1]
    between = got.between("form1", "form3")
    assert pytest.approx(l1.A / l3.A, rel=1e-13) == between.A
    assert pytest.approx((l1.B - l3.B) / l3.A, rel=1e-12) == between.B
    assert got.between("form1", "form2") is l1
    assert pytest.approx(1 / l3.A, rel=1e-14) == got.between("form2", "form3").A
    assert got.vcov is not None
    assert l1.vcov is not None
    np.testing.assert_allclose(l1.vcov, got.vcov[np.ix_([0, 2], [0, 2])])
    assert "simultaneous, 3 forms" in str(l1)
    assert "form3" in got.summary() and "MultipleLinkResult" in str(got)
    assert "<table" in got._repr_html_()
    # The links work with irt_equate, including standard errors.
    table = irt_equate(fits[0], fits[1], link=l1, se=True).table
    assert np.all(np.isfinite(table["equated_se"].iloc[1:-1]))


@pytest.mark.slow
def test_default_quadrature_and_names() -> None:
    f1, f2, f3 = _fits()
    got = link_multiple({"a": f1, "b": f2, "c": f3}, base="b")
    assert got.forms == ("a", "b", "c") and got.base == "b"
    assert got.converged and got.vcov is not None


@pytest.mark.slow
def test_errors() -> None:
    f1, f2, f3 = _fits()
    with pytest.raises(SpecificationError, match="at least two forms"):
        link_multiple([f1])
    with pytest.raises(SpecificationError, match="Unknown base"):
        link_multiple([f1, f2], base="x")
    with pytest.raises(SpecificationError, match="not a form index"):
        link_multiple([f1, f2], base=2)
    with pytest.raises(SpecificationError, match="Unknown method"):
        link_multiple([f1, f2], method="mean_sigma")  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="No item is in two forms"):
        link_multiple([f1, f3])
    with pytest.raises(SpecificationError, match="not connected"):
        link_multiple([f1, f2, f3], items=["i3"])
    with pytest.raises(SpecificationError, match="repeats a form"):
        link_multiple([f1, f1])
    with pytest.raises(SpecificationError, match="at least two forms: "):
        link_multiple([f1, f2], items=["i0"])
    with pytest.raises(SpecificationError, match="weights= needs nodes="):
        link_multiple([f1, f2], weights=WEIGHTS)
    with pytest.raises(SpecificationError, match="one entry"):
        link_multiple([f1, f2], groups=[None])
    multi = link_multiple([f1, f2], nodes=NODES)
    with pytest.raises(SpecificationError, match="different forms"):
        multi.between("form1", "form1")
    with pytest.raises(SpecificationError, match="Unknown target"):
        multi.between("form1", "x")
    no_se = dataclasses.replace(f2, vcov=None)
    got = link_multiple([f1, no_se], nodes=NODES)
    assert got.vcov is None and np.isnan(got.links["form2"].A_se)
