"""Unit tests for general Wald tests and profile-likelihood intervals (DESIGN.md §37, #182).

The mirt comparison is ``tests/test_mirt_v65_wald_plci.py`` (V65).
"""

from __future__ import annotations

import warnings
from functools import cache

import numpy as np
import pandas as pd
import pytest
import scipy.stats

from flexpyirt import BAEM, FitResult, Model, Normal, Quadrature, Rasch, TwoPL, fit
from flexpyirt.errors import FlexpyirtWarning, SpecificationError

ITEMS = [f"i{j}" for j in range(6)]
QUAD = Quadrature.equispaced(41, bounds=(-6, 6))


@cache
def _data() -> pd.DataFrame:
    rng = np.random.default_rng(182)
    a = rng.lognormal(0, 0.25, len(ITEMS))
    d = rng.normal(size=len(ITEMS))
    theta = rng.normal(size=600)
    p = 1 / (1 + np.exp(-(np.outer(theta, a) + d)))
    return pd.DataFrame((rng.random(p.shape) < p).astype(float), columns=ITEMS)


@cache
def _fit() -> FitResult:
    return fit(Model.uniform(TwoPL(), items=ITEMS), _data(), quadrature=QUAD, method=BAEM(tol=1e-9))


def test_free_parameter_names() -> None:
    names = _fit().free_parameter_names
    assert names[:4] == ["i0.a", "i0.d", "i1.a", "i1.d"]
    assert len(names) == _fit()._eta.shape[0]


def test_wald_forms_agree() -> None:
    res = _fit()
    eta, vcov = res._eta, res.vcov
    assert vcov is not None
    row = np.zeros(len(eta))
    row[[0, 2]] = [1.0, -1.0]
    want = (row @ eta) ** 2 / (row @ vcov @ row)
    by_name = res.wald({"i0.a": 1, "i1.a": -1})
    by_matrix = res.wald(row[None, :])
    by_callable = res.wald(lambda p: p["i0.a"] - p["i1.a"])
    for out in (by_name, by_matrix, by_callable):
        assert out["W"].iloc[0] == pytest.approx(want, rel=1e-10)
        assert out["df"].iloc[0] == 1
        assert out["p"].iloc[0] == pytest.approx(scipy.stats.chi2.sf(want, 1), rel=1e-10)


def test_wald_joint_and_rhs() -> None:
    res = _fit()
    joint = res.wald([{"i0.a": 1, "i1.a": -1}, {"i0.a": 1, "i2.a": -1}])
    assert joint["df"].iloc[0] == 2
    shifted = res.wald({"i0.d": 1}, rhs=float(res._eta[1]))
    assert shifted["W"].iloc[0] == pytest.approx(0.0, abs=1e-20)


def test_nonlinear_wald_is_the_delta_method() -> None:
    res = _fit()
    eta, vcov = res._eta, res.vcov
    assert vcov is not None
    ratio = eta[0] / eta[2]
    grad = np.zeros(len(eta))
    grad[0] = 1 / eta[2]
    grad[2] = -eta[0] / eta[2] ** 2
    want = (ratio - 1.0) ** 2 / (grad @ vcov @ grad)
    out = res.wald(lambda p: p["i0.a"] / p["i1.a"], rhs=1.0)
    assert out["W"].iloc[0] == pytest.approx(want, rel=1e-10)


def test_wald_errors() -> None:
    res = _fit()
    with pytest.raises(SpecificationError, match="Unknown free parameter"):
        res.wald({"nope.a": 1})
    with pytest.raises(SpecificationError, match="columns"):
        res.wald(np.ones((1, 3)))
    with pytest.raises(SpecificationError, match="linearly dependent"):
        res.wald([{"i0.a": 1}, {"i0.a": 2}])
    with pytest.raises(SpecificationError, match="rhs"):
        res.wald({"i0.a": 1}, rhs=[1.0, 2.0])
    with pytest.raises(SpecificationError, match="covariance"):
        fit(Model.uniform(TwoPL(), items=ITEMS), _data(), se=None).wald({"i0.a": 1})


@pytest.mark.slow
def test_profile_end_points_are_at_the_cut_off() -> None:
    """At each end point a refit with the parameter fixed gives exactly the chi-square cut-off."""
    res = _fit()
    ci = res.profile_ci(_data(), params=["i0.a", "i3.d"]).set_index("parameter")
    critical = scipy.stats.chi2.ppf(0.95, 1)
    for label, fixed_param in (("i0.a", ("i0", "a")), ("i3.d", ("i3", "d"))):
        for end in ("lower", "upper"):
            value = float(ci[end].to_dict()[label])
            item, param = fixed_param
            refit = fit(
                Model.uniform(TwoPL(), items=ITEMS).fix(item=item, **{param: value}),
                _data(),
                quadrature=QUAD,
                method=BAEM(tol=1e-10),
                se=None,
            )
            dev = 2 * (res.loglik - refit.loglik)
            assert dev == pytest.approx(critical, abs=2e-4)
        est = float(ci["estimate"].to_dict()[label])
        assert float(ci["lower"].to_dict()[label]) < est < float(ci["upper"].to_dict()[label])


@pytest.mark.slow
def test_profile_respects_bounds() -> None:
    # Little variation in theta: the profile of the Rasch variance reaches its bound 0.
    rng = np.random.default_rng(7)
    theta = rng.normal(0, 0.05, 150)
    d = np.linspace(-1, 1, 5)
    p = 1 / (1 + np.exp(-(theta[:, None] + d)))
    data = pd.DataFrame(
        (rng.random(p.shape) < p).astype(float), columns=[f"r{j}" for j in range(5)]
    )
    res = fit(Model.uniform(Rasch(), items=data.columns).with_latent(Normal(free_var=True)), data)
    ci = res.profile_ci(data, params=["latent.var"]).iloc[0]
    assert bool(ci["lower_at_bound"]) and ci["lower"] == 0.0
    assert ci["upper"] > ci["estimate"]


def test_profile_errors() -> None:
    res = _fit()
    with pytest.raises(SpecificationError, match="Unknown free parameters"):
        res.profile_ci(_data(), params=["nope.a"])
    with pytest.raises(SpecificationError, match="level"):
        res.profile_ci(_data(), level=1.0)
    with pytest.raises(SpecificationError, match="rows"):
        res.profile_ci(_data().iloc[:100], params=["i0.a"])


# ---- sampling weights and clusters (DESIGN.md §37.8) -------------------------------------


@cache
def _weights() -> np.ndarray:
    return np.random.default_rng(37).uniform(0.4, 2.0, len(_data()))


def _weighted_fit(scale: float) -> FitResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FlexpyirtWarning)
        return fit(
            Model.uniform(TwoPL(), items=ITEMS),
            _data(),
            weights=scale * _weights(),
            quadrature=QUAD,
            method=BAEM(tol=1e-9),
        )


@pytest.mark.slow
def test_weighted_profile_is_scaled_and_scale_free() -> None:
    """End points at delta * chi2 (Rao-Scott), unchanged when all weights are multiplied."""
    res = _weighted_fit(1.0)
    ci = res.profile_ci(_data(), params=["i0.a"], weights=_weights()).iloc[0]
    delta = float(ci["design_effect"])
    assert 0.5 < delta < 2.0
    critical = scipy.stats.chi2.ppf(0.95, 1)
    for end in ("lower", "upper"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FlexpyirtWarning)
            refit = fit(
                Model.uniform(TwoPL(), items=ITEMS).fix(item="i0", a=float(ci[end])),
                _data(),
                weights=_weights(),
                quadrature=QUAD,
                method=BAEM(tol=1e-10),
                se=None,
            )
        assert 2 * (res.loglik - refit.loglik) == pytest.approx(delta * critical, abs=2e-4)
    # Close to the Wald interval with the design-based (sandwich) SE.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FlexpyirtWarning)
        sandwich = fit(
            Model.uniform(TwoPL(), items=ITEMS), _data(), weights=_weights(), se="sandwich",
            quadrature=QUAD, method=BAEM(tol=1e-9),
        )  # fmt: skip
    rows = sandwich.parameters
    se = float(rows.loc[(rows["item"] == "i0") & (rows["param"] == "a"), "se"].iloc[0])
    half = 1.959964 * se
    assert (ci["upper"] - ci["lower"]) == pytest.approx(2 * half, rel=0.1)
    scaled = _weighted_fit(3.0).profile_ci(_data(), params=["i0.a"], weights=3.0 * _weights())
    np.testing.assert_allclose(
        scaled[["lower", "upper"]].to_numpy()[0], [ci["lower"], ci["upper"]], atol=1e-5
    )


def test_weighted_profile_errors() -> None:
    res = _weighted_fit(1.0)
    with pytest.raises(SpecificationError, match="pass the same weights"):
        res.profile_ci(_data(), params=["i0.a"])
    with pytest.raises(SpecificationError, match="fit's weights"):
        res.profile_ci(_data(), params=["i0.a"], weights=2 * _weights())
    with pytest.raises(SpecificationError, match="has none"):
        _fit().profile_ci(_data(), params=["i0.a"], weights=_weights())
