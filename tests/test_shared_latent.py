"""Latent-distribution parameters shared across groups (one ``free_id``; DESIGN.md §4.4).

The reference is an independent NumPy / SciPy grid log-likelihood (:func:`_reference_loglik`).
"""

from __future__ import annotations

from typing import Any

import jax
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.optimize import minimize

from flexpyirt import (
    BAEM,
    DavidianCurve,
    FitResult,
    InverseWishartPrior,
    Model,
    Normal,
    NormalMixture,
    NormalPrior,
    Quadrature,
    TwoPL,
    fit,
)
from flexpyirt._compile import compile_problem, prepare
from flexpyirt._core import CompiledProblem, marginal_loglik

ITEMS = [f"i{j}" for j in range(6)]
SIZES = {"r": 300, "x": 150, "y": 250, "z": 120}
TIGHT = BAEM(tol=1e-9, max_iter=5000)


def _data(n_factors: int = 1, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.9, 1.9, len(ITEMS))
    d = rng.normal(0.0, 0.8, len(ITEMS))
    moments = {"r": (0.0, 1.0), "x": (0.5, 1.5), "y": (-0.5, 0.8), "z": (0.3, 1.2)}
    group = np.repeat(list(SIZES), list(SIZES.values()))
    common = rng.normal(size=(group.size, 1))
    z = np.sqrt(0.4) * common + np.sqrt(0.6) * rng.normal(size=(group.size, n_factors))
    if n_factors == 1:
        z = common
    mean, sd = np.array([moments[g] for g in group]).T
    theta = mean[:, None] + sd[:, None] * z
    column = np.arange(len(ITEMS)) * n_factors // len(ITEMS)
    p = 1.0 / (1.0 + np.exp(-(theta[:, column] * a + d)))
    return pd.DataFrame((rng.random(p.shape) < p).astype(int), columns=ITEMS), group


def _model(latent: Any = None) -> Model:
    free = Normal.free() if latent is None else latent
    ref = Normal.standard() if latent is None else type(latent)(2)
    return (
        Model.uniform(TwoPL(), items=ITEMS)
        .with_groups(r=ref, x=free, y=free, z=free)
        .equal_across_groups(items=ITEMS)
    )


def _shared(
    model: Model, df: pd.DataFrame, group: np.ndarray, shared: dict[str, list[str]]
) -> pd.DataFrame:
    """The default table with the latent rows ``param`` of the listed groups given one id."""
    table = model.parameter_table(df, group=group)
    for param, groups in shared.items():
        rows = (
            (table["item"] == "__latent__")
            & (table["param"] == param)
            & table["group"].isin(groups)
        )
        assert table.loc[rows, "free"].all() and rows.sum() == len(groups)
        table.loc[rows, "free_id"] = int(table.loc[rows, "free_id"].iloc[0])
    return table


def _latent(res: FitResult, param: str) -> dict[str, float]:
    t = res.parameters
    t = t[(t["item"] == "__latent__") & (t["param"] == param)]
    return dict(zip(t["group"], t["estimate"].astype(float), strict=True))


def _reference_loglik(
    a: np.ndarray,
    d: np.ndarray,
    moments: dict[str, tuple[float, float]],
    y: np.ndarray,
    g: np.ndarray,
) -> float:
    if min(v for _, v in moments.values()) <= 0:
        return -np.inf
    x = np.linspace(-6.0, 6.0, 61)
    z = np.outer(x, a) + d
    loglik = y @ -np.logaddexp(0, -z).T + (1 - y) @ -np.logaddexp(0, z).T
    total = 0.0
    for name, (m, v) in moments.items():
        w = stats.norm.pdf(x, m, np.sqrt(v))
        rows = loglik[g == name]
        shift = rows.max(axis=1)
        total += np.sum(shift + np.log(np.exp(rows - shift[:, None]) @ (w / w.sum())))
    return float(total)


@pytest.mark.parametrize(
    "shared",
    [{"var": ["x", "y"]}, {"mean": ["x", "z"], "var": ["x", "y"]}],
    ids=["var", "chain"],
)
def test_estimates_equal_the_direct_maximum(shared: dict[str, list[str]]) -> None:
    df, group = _data()
    model = _model()
    res = fit(model, df, group=group, table=_shared(model, df, group, shared), method=TIGHT)
    assert res.converged
    assert np.diff(res.history["loglik"]).min() > -1e-9
    mean, var = _latent(res, "mean"), _latent(res, "var")
    for param, groups in shared.items():
        assert len({_latent(res, param)[g] for g in groups}) == 1
    names = [("mean", g) for g in "xyz"] + [("var", g) for g in "xyz"]
    lead = {(p, g): (p, shared.get(p, [g])[0] if g in shared.get(p, []) else g) for p, g in names}
    free = list(dict.fromkeys(lead.values()))
    y = df.to_numpy()

    def negative(eta: np.ndarray) -> float:
        value = dict(zip(free, eta[12:], strict=True))
        moments = {g: (value[lead["mean", g]], value[lead["var", g]]) for g in "xyz"}
        return -_reference_loglik(eta[:6], eta[6:12], {"r": (0.0, 1.0), **moments}, y, group)

    items = res.items[res.items["group"] == "r"]
    got = np.r_[items["a"], items["d"], [(mean if p == "mean" else var)[g] for p, g in free]]
    assert res.loglik == pytest.approx(-negative(got), abs=1e-8)
    start = np.r_[np.ones(6), np.zeros(6), [0.0 if p == "mean" else 1.0 for p, _ in free]]
    best = minimize(negative, start, method="BFGS", options={"gtol": 1e-4})
    np.testing.assert_allclose(got, best.x, atol=5e-4)
    assert -best.fun <= res.loglik + 1e-7


@pytest.mark.parametrize(
    "options",
    [{"squarem": True}, {"anderson": True}, {"m_step_scale": "unconstrained"}],
    ids=["squarem", "anderson", "unconstrained"],
)
def test_other_algorithms_and_standard_errors(options: dict[str, Any]) -> None:
    df, group = _data()
    model = _model()
    table = _shared(model, df, group, {"var": ["x", "y"]})
    plain = fit(model, df, group=group, table=table, method=TIGHT)
    other = fit(
        model,
        df,
        group=group,
        table=table,
        method=BAEM(tol=1e-9, max_iter=5000, **options),
        se="hessian",
    )
    np.testing.assert_allclose(
        other.parameters["estimate"], plain.parameters["estimate"], atol=1e-6
    )
    np.testing.assert_allclose(other.parameters["se"], plain.parameters["se"], rtol=1e-4)


def _compile(
    model: Model,
    df: pd.DataFrame,
    group: np.ndarray,
    table: pd.DataFrame | None,
    quad: Quadrature,
) -> CompiledProblem:
    prep = prepare(model, df, group=group, item_names=None, table=table)
    return compile_problem(model, prep.y, prep.group, prep.table, quad).problem


def _check_stationary(
    model: Model,
    df: pd.DataFrame,
    group: np.ndarray,
    table: pd.DataFrame,
    quad: Quadrature,
    *,
    squarem: bool = False,
) -> FitResult:
    """EM is monotone and the gradient of the marginal log-likelihood is 0 at its end."""
    res = fit(
        model,
        df,
        group=group,
        table=table,
        quadrature=quad,
        method=BAEM(tol=1e-7, max_iter=2000, squarem=squarem),
        se=None,
    )
    assert np.diff(res.history["loglik"]).min() > -1e-8
    prob = _compile(model, df, group, table, quad)
    free = res.parameters[res.parameters["free"]].drop_duplicates("free_id").sort_values("free_id")
    eta = free["estimate"].to_numpy(dtype=float)
    grad = np.asarray(jax.grad(lambda e: marginal_loglik(prob, e))(eta))
    assert np.abs(grad).max() < 1e-3
    return res


def test_correlated_factors() -> None:
    df, group = _data(2)
    model = (
        Model.uniform(TwoPL(), items=ITEMS)
        .with_factors({"F": ITEMS[:3], "G": ITEMS[3:]})
        .with_groups(r=Normal.standard(), x=Normal.free(), y=Normal.free(), z=Normal.free())
        .equal_across_groups(items=ITEMS)
    )
    table = _shared(model, df, group, {"cor_12": ["r", "x", "y", "z"], "var_1": ["x", "y"]})
    res = _check_stationary(model, df, group, table, Quadrature.equispaced(n_points=15))
    assert len(set(_latent(res, "cor_12").values())) == 1


@pytest.mark.slow
@pytest.mark.parametrize(
    ("latent", "shape"),
    [
        (DavidianCurve(2, free_mean=True, free_var=True), ["phi_1", "phi_2"]),
        (NormalMixture(2, free_mean=True, free_var=True), ["rmean_2", "rvar_2", "logit_2"]),
    ],
    ids=["davidian", "mixture"],
)
def test_other_latent_distributions(latent: Any, shape: list[str]) -> None:
    df, group = _data()
    model = _model(latent)
    table = _shared(model, df, group, {p: ["x", "y", "z"] for p in shape} | {"var": ["x", "y"]})
    # The data are normal, so the mixture's shape drifts along a flat ridge and the parameter
    # change never reaches the tolerance; the gradient does.
    _check_stationary(model, df, group, table, Quadrature.equispaced(), squarem=True)


def test_unshared_models_have_no_joint_block() -> None:
    df, group = _data()
    model = _model()
    quad = Quadrature.equispaced()
    assert _compile(model, df, group, None, quad).latent.shared_groups is None
    table = _shared(model, df, group, {"var": ["x", "z"]})
    latent = _compile(model, df, group, table, quad).latent
    assert latent.shared_groups is not None and latent.shared_slots is not None
    assert np.asarray(latent.shared_groups).tolist() == [1, 3]
    assert latent.shared_slots.shape == (3,)  # two means and one variance


def test_priors_on_the_other_parameters_of_groups_that_share_one() -> None:
    """x and y share ``var``; the priors on the means and on the variance of z all count (§53)."""
    df, group = _data()
    mean_prior, var_prior = NormalPrior(0.2, 0.1), InverseWishartPrior.from_mode(1.0, weight=60.0)
    model = _model().latent_prior(mean=mean_prior).latent_prior(covariance=var_prior, groups=["z"])
    table = _shared(model, df, group, {"var": ["x", "y"]})
    res = fit(model, df, group=group, table=table, method=TIGHT)
    assert res.converged
    assert np.diff(res.history["log_posterior"]).min() > -1e-9
    y = df.to_numpy()

    def negative(eta: np.ndarray) -> float:
        mx, my, mz, vxy, vz = eta[12:]
        if min(vxy, vz) <= 0:
            return np.inf
        moments = {"r": (0.0, 1.0), "x": (mx, vxy), "y": (my, vxy), "z": (mz, vz)}
        prior = stats.norm.logpdf([mx, my, mz], mean_prior.mean, mean_prior.sd).sum()
        prior += stats.invwishart.logpdf(vz, var_prior.df, var_prior.scale)
        return -(_reference_loglik(eta[:6], eta[6:12], moments, y, group) + float(prior))

    items = res.items[res.items["group"] == "r"]
    mean, var = _latent(res, "mean"), _latent(res, "var")
    assert var["x"] == var["y"]
    got = np.r_[items["a"], items["d"], [mean[g] for g in "xyz"], var["x"], var["z"]].astype(float)
    assert res.log_posterior == pytest.approx(-negative(got), abs=1e-8)
    start = np.r_[np.ones(6), np.zeros(6), np.zeros(3), 1.0, 1.0]
    best = minimize(negative, start, method="BFGS", options={"gtol": 1e-5})
    np.testing.assert_allclose(got, best.x, atol=5e-4)


def test_prior_of_a_shared_parameter_counts_once() -> None:
    """x and z share ``mean``, x and y share ``var``; each shared value has one prior (§53)."""
    df, group = _data()
    mean_prior, var_prior = NormalPrior(0.2, 0.1), InverseWishartPrior.from_mode(1.0, weight=60.0)
    model = _model().latent_prior(mean=mean_prior, covariance=var_prior)
    table = _shared(model, df, group, {"mean": ["x", "z"], "var": ["x", "y"]})
    res = fit(model, df, group=group, table=table, method=TIGHT)
    assert res.converged
    assert np.diff(res.history["log_posterior"]).min() > -1e-9
    y = df.to_numpy()

    def negative(eta: np.ndarray) -> float:
        mxz, my, vxy, vz = eta[12:]
        if min(vxy, vz) <= 0:
            return np.inf
        moments = {"r": (0.0, 1.0), "x": (mxz, vxy), "y": (my, vxy), "z": (mxz, vz)}
        prior = stats.norm.logpdf([mxz, my], mean_prior.mean, mean_prior.sd).sum()
        prior += sum(stats.invwishart.logpdf(v, var_prior.df, var_prior.scale) for v in (vxy, vz))
        return -(_reference_loglik(eta[:6], eta[6:12], moments, y, group) + float(prior))

    items = res.items[res.items["group"] == "r"]
    mean, var = _latent(res, "mean"), _latent(res, "var")
    assert mean["x"] == mean["z"] and var["x"] == var["y"]
    got = np.r_[items["a"], items["d"], mean["x"], mean["y"], var["x"], var["z"]].astype(float)
    assert res.log_posterior == pytest.approx(-negative(got), abs=1e-8)
    start = np.r_[np.ones(6), np.zeros(6), 0.0, 0.0, 1.0, 1.0]
    best = minimize(negative, start, method="BFGS", options={"gtol": 1e-5})
    np.testing.assert_allclose(got, best.x, atol=5e-4)
    # Standard errors: the inverse of the numerical Hessian of the reference.
    n, h = got.size, 1e-3 * np.eye(got.size)
    hessian = np.empty((n, n))
    for i in range(n):
        for j in range(i, n):
            corners = [
                s * t * negative(got + s * h[i] + t * h[j]) for s in (1, -1) for t in (1, -1)
            ]
            hessian[i, j] = hessian[j, i] = sum(corners) / 4e-6
    want = np.sqrt(np.diag(np.linalg.inv(hessian)))
    params = res.parameters.set_index(["group", "item", "param"])["se"].astype(float)
    keys = [("x", "mean"), ("y", "mean"), ("x", "var"), ("z", "var")]
    se = [params[g, "__latent__", name] for g, name in keys]
    np.testing.assert_allclose(se, want[12:], rtol=1e-3)
    loaded = FitResult.from_json(res.to_json())
    pd.testing.assert_frame_equal(loaded.parameters, res.parameters)
