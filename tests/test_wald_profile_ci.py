"""Unit tests for general Wald tests and profile-likelihood intervals (DESIGN.md §37, #182).

The mirt comparison is ``tests/test_mirt_v65_wald_plci.py`` (V65).
"""

from __future__ import annotations

import math
import sys
import warnings
from functools import cache
from typing import Any, NamedTuple

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
import scipy.stats

from flexpyirt import (
    BAEM,
    FitResult,
    LogNormalPrior,
    Model,
    Normal,
    NormalPrior,
    Quadrature,
    Rasch,
    TwoPL,
    fit,
    inference,
)
from flexpyirt._compile import TABLE_COLUMNS, compile_problem
from flexpyirt.errors import ConvergenceWarning, FlexpyirtWarning, SpecificationError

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


# --- priors and convergence of the refits (#286, #289) -----------------------------------------

_PATTERNS = ((0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0))
_PRIOR_SD = 1.0 / math.sqrt(2.0 * math.pi)
"""A normal prior with this SD has the log density ``-pi * v**2`` (its constant is 0)."""


def _two_items(slope: float = 1.0) -> tuple[Model, pd.DataFrame]:
    """Two items with fixed slopes and free intercepts; each response pattern three times."""
    data = pd.DataFrame(np.repeat(np.array(_PATTERNS), 3, axis=0), columns=["i", "j"])
    model = Model.uniform(TwoPL(), items=["i", "j"]).fix(item="i", a=slope).fix(item="j", a=slope)
    return model, data


def test_profile_includes_the_prior_of_the_profiled_parameter() -> None:
    """The interval of a parameter with a prior is the posterior's, not the likelihood's (#286).

    End points ``+-0.679053`` and ``+-1.384804`` are the audit's R calculations (mirt and TAM
    probability kernels) for the prior and the no-prior control.
    """
    model, data = _two_items()
    method = BAEM(tol=1e-10)
    plain = fit(model, data, method=method).profile_ci(data, params=["i.d"]).iloc[0]
    assert plain["lower"] == pytest.approx(-1.384804, abs=2e-6)
    assert plain["upper"] == pytest.approx(1.384804, abs=2e-6)

    with_prior = model.prior(param="d", dist=NormalPrior(0.0, _PRIOR_SD), items=["i"])
    res = fit(with_prior, data, method=method)
    ci = res.profile_ci(data, params=["i.d"]).iloc[0]
    assert ci["lower"] == pytest.approx(-0.679053, abs=2e-6)
    assert ci["upper"] == pytest.approx(0.679053, abs=2e-6)
    # The Wald interval from the SE (the inverse negative posterior Hessian) is close to it.
    rows = res.parameters
    se = float(rows.loc[(rows["item"] == "i") & (rows["param"] == "d"), "se"].iloc[0])
    assert ci["upper"] == pytest.approx(1.959964 * se, rel=2e-2)
    # The posterior deviance at an end point is the cut-off.
    critical = scipy.stats.chi2.ppf(0.95, 1)
    for end in ("lower", "upper"):
        value = float(ci[end])
        refit = fit(model.fix(item="i", d=value), data, method=method, se=None)
        log_posterior = refit.loglik - math.pi * value**2
        assert 2 * (res.log_posterior - log_posterior) == pytest.approx(critical, abs=1e-5)


@pytest.mark.parametrize("profiled", ["shared_intercept", "slope"])
def test_profile_counts_a_prior_once_in_the_parameters_own_scale(profiled: str) -> None:
    """A prior on a shared parameter is added once; a log-normal prior is on the slope itself."""
    rng = np.random.default_rng(286)
    items = ["i", "j", "k"]
    theta = rng.normal(size=300)
    p = 1 / (1 + np.exp(-(1.2 * theta[:, None] + np.array([0.3, 0.3, -0.5]))))
    data = pd.DataFrame((rng.random(p.shape) < p).astype(float), columns=items)
    base = Model.uniform(TwoPL(), items=items)
    if profiled == "shared_intercept":
        prior: NormalPrior | LogNormalPrior = NormalPrior(-0.5, 0.2)
        model = base.equal_across_items(items=["i", "j"], params=["d"]).prior(
            param="d", dist=prior, items=["i", "j"]
        )
        label = "i.d"

        def restricted(value: float) -> Model:
            return base.fix(item="i", d=value).fix(item="j", d=value)
    else:
        prior = LogNormalPrior(0.0, 0.3)
        model = base.prior(param="a", dist=prior, items=["k"])
        label = "k.a"

        def restricted(value: float) -> Model:
            return base.fix(item="k", a=value)

    method = BAEM(tol=1e-9, max_iter=20000)
    res = fit(model, data, quadrature=QUAD, method=method)
    ci = res.profile_ci(data, params=[label]).iloc[0]
    assert ci["lower"] < ci["estimate"] < ci["upper"]
    critical = scipy.stats.chi2.ppf(0.95, 1)
    for end in ("lower", "upper"):
        value = float(ci[end])
        refit = fit(restricted(value), data, quadrature=QUAD, method=method, se=None)
        log_posterior = refit.loglik + float(prior.log_pdf(value))
        assert 2 * (res.log_posterior - log_posterior) == pytest.approx(critical, abs=2e-5)


def test_profile_refits_run_to_convergence() -> None:
    """A fit stopped by a small ``max_iter`` still gets converged refits (#289).

    With slopes 3, zero starts and ``max_iter=1`` the fit is at its maximum by symmetry, but a
    refit with ``i.d`` fixed needs many iterations. ``+-2.350978`` is the audit's R value.
    """
    model, data = _two_items(slope=3.0)
    res = fit(model, data, method=BAEM(tol=1e-10, max_iter=1))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ci = res.profile_ci(data, params=["i.d"]).iloc[0]
    assert ci["lower"] == pytest.approx(-2.350978, abs=2e-6)
    assert ci["upper"] == pytest.approx(2.350978, abs=2e-6)


def test_profile_end_is_nan_when_a_refit_does_not_converge(monkeypatch: pytest.MonkeyPatch) -> None:
    """A refit that is still short of its maximum gives a NaN end and a warning (#289)."""
    monkeypatch.setattr(inference, "_PROFILE_MAX_ITER", 1)
    monkeypatch.setattr(inference, "_PROFILE_RESTARTS", 1)
    model, data = _two_items(slope=3.0)
    res = fit(model, data, method=BAEM(tol=1e-10, max_iter=1))
    with pytest.warns(ConvergenceWarning) as caught:
        ci = res.profile_ci(data, params=["i.d"]).iloc[0]
    assert np.isnan(ci["lower"]) and np.isnan(ci["upper"])
    assert not ci["lower_at_bound"] and not ci["upper_at_bound"]
    messages = [str(w.message) for w in caught]
    assert any("i.d fixed did not converge" in m and "lower end" in m for m in messages)
    assert any("i.d fixed did not converge" in m and "upper end" in m for m in messages)


def test_profile_is_nan_when_the_maximum_does_not_converge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a converged maximum there is nothing to profile from (#289)."""
    monkeypatch.setattr(inference, "_PROFILE_MAX_ITER", 1)
    monkeypatch.setattr(inference, "_PROFILE_RESTARTS", 1)
    data = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        res = fit(
            Model.uniform(TwoPL(), items=ITEMS), data, quadrature=QUAD, method=BAEM(max_iter=1)
        )
    with pytest.warns(ConvergenceWarning, match="refit of the maximum"):
        ci = res.profile_ci(data, params=["i0.a", "i3.d"])
    assert list(ci["parameter"]) == ["i0.a", "i3.d"]
    assert ci[["lower", "upper"]].isna().all().all()


# --- which refits are accepted (#296) -----------------------------------------------------------


class _FakeRun(NamedTuple):
    """The fields of an EM result that ``_converged_em`` reads."""

    eta: np.ndarray
    log_posterior: float
    converged: bool
    log_posterior_history: np.ndarray
    n_iter: int


def _fake_runs(
    monkeypatch: pytest.MonkeyPatch, log_posteriors: list[float], scores: list[float], **fields: Any
) -> list[int]:
    """Make ``_converged_em`` see these runs in turn, with these projected scores."""
    calls: list[int] = []

    def run_em(problem: Any, start: Any, method: Any) -> tuple[_FakeRun, int]:
        value = log_posteriors[len(calls)]
        calls.append(len(calls))
        run = _FakeRun(
            eta=fields.get("eta", np.zeros(2)),
            log_posterior=value,
            converged=fields.get("converged", False),
            log_posterior_history=fields.get("history", np.array([value - 1.0, value])),
            n_iter=2,
        )
        return run, 0

    # ``flexpyirt.fit`` the attribute is the function; the module is in ``sys.modules``.
    monkeypatch.setattr(sys.modules["flexpyirt.fit"], "_run_em", run_em)
    monkeypatch.setattr(inference, "_projected_score", lambda problem, eta: scores[len(calls) - 1])
    return calls


class _FakeProblem:
    counts = np.ones(3)


def _accept(monkeypatch: pytest.MonkeyPatch, *args: Any, **fields: Any) -> tuple[bool, int]:
    calls = _fake_runs(monkeypatch, *args, **fields)
    try:
        inference._converged_em(_FakeProblem(), np.zeros(2), BAEM())  # type: ignore[arg-type]
    except inference._UnconvergedError:
        return False, len(calls)
    return True, len(calls)


def test_refit_with_a_stationary_converged_run_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _accept(monkeypatch, [10.0], [0.0], converged=True) == (True, 1)


def test_refit_that_only_stopped_rising_is_not_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    """A log posterior that stays at 10 with a score that is not 0 is not a maximum."""
    assert _accept(monkeypatch, [10.0] * 5, [1e-3] * 5) == (False, 5)
    # Meeting ``tol`` is not enough either: the run is continued, then refused.
    assert _accept(monkeypatch, [10.0] * 5, [1e-3] * 5, converged=True) == (False, 5)


def test_refit_is_accepted_once_a_continuation_is_stationary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EM creeping to a bound never meets ``tol``; a continuation at a stationary point does."""
    assert _accept(monkeypatch, [10.0, 10.5, 10.6], [1e-3, 1e-3, 1e-7]) == (True, 3)
    # A first run that did not meet ``tol`` is continued even if its score is small.
    assert _accept(monkeypatch, [10.0, 10.0], [0.0, 0.0]) == (True, 2)


def test_refit_whose_log_posterior_falls_is_not_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _accept(monkeypatch, [10.0, 9.0], [1e-3, 0.0]) == (False, 2)
    falling = np.array([10.0, 9.0])
    assert _accept(monkeypatch, [9.0], [0.0], converged=True, history=falling) == (False, 1)
    # Rounding alone is allowed.
    wobble = np.array([10.0, 10.0 - 1e-14])
    assert _accept(monkeypatch, [10.0], [0.0], converged=True, history=wobble) == (True, 1)


def test_refit_with_non_finite_values_is_not_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _accept(monkeypatch, [np.nan], [0.0], converged=True) == (False, 1)
    bad_eta = np.array([0.0, np.inf])
    assert _accept(monkeypatch, [10.0], [0.0], converged=True, eta=bad_eta) == (False, 1)
    assert _accept(monkeypatch, [10.0] * 5, [np.inf] * 5, converged=True)[0] is False


def test_projected_score_is_zero_at_a_maximum_on_a_bound() -> None:
    """Interior parameters need a zero score; one on a bound needs the score to point outside."""
    rng = np.random.default_rng(7)
    theta = rng.normal(0, 0.05, 150)
    p = 1 / (1 + np.exp(-(theta[:, None] + np.linspace(-1, 1, 5))))
    data = pd.DataFrame(
        (rng.random(p.shape) < p).astype(float), columns=[f"r{j}" for j in range(5)]
    )
    model = Model.uniform(Rasch(), items=data.columns).with_latent(Normal(free_var=True))
    res = fit(model, data, method=BAEM(tol=1e-9, max_iter=20000), se=None)
    table = res.parameters[list(TABLE_COLUMNS)].copy()
    table["value"] = res.parameters["estimate"].to_numpy()
    prep = inference.prepare_design(
        res, "test", data, group=None, item_names=None, table=table, weights=None, cluster=None
    )
    problem = compile_problem(model, prep.y, prep.group, prep.table, res._quadrature).problem
    eta = np.asarray(res._eta, dtype=float)
    variance = list(res.free_parameter_names).index("latent.var")
    assert eta[variance] < 0.01  # the maximum is at variance 0
    at_bound = eta.copy()
    at_bound[variance] = 1e-9  # next to the bound: the score is not finite at exactly 0
    # At the estimates the intercepts are stationary; moving one of them is not.
    moved = at_bound.copy()
    moved[(variance + 1) % eta.shape[0]] += 0.05
    assert inference._projected_score(problem, jnp.asarray(moved)) > 1e-3
    # The variance's score is negative (the likelihood rises towards 0), which a point on
    # the bound is allowed to have and a point inside is not.
    inside = at_bound.copy()
    inside[variance] = 0.05
    assert inference._projected_score(problem, jnp.asarray(inside)) > 1e-5
    assert inference._projected_score(problem, jnp.asarray(at_bound)) < 1e-5
    exactly = at_bound.copy()
    exactly[variance] = 0.0
    assert inference._projected_score(problem, jnp.asarray(exactly)) == math.inf
    assert inference._projected_score(problem, jnp.asarray(at_bound - 1.0)) == math.inf
