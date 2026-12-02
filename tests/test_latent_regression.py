"""Unit tests for latent regression (DESIGN.md §34, #179).

The mirt comparison is ``tests/test_mirt_v62_latent_regression.py`` (V62).
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from flexpyirt import (
    BAEM,
    EmpiricalHistogram,
    FitResult,
    Model,
    Normal,
    Quadrature,
    Rasch,
    TwoPL,
    fit,
    irt_equate,
    simulate_responses,
)
from flexpyirt._compile import compile_problem, compress_patterns, prepare
from flexpyirt._core import (
    _regression_log_weights,
    information_hessian,
    information_oakes,
    marginal_loglik,
)
from flexpyirt.errors import IdentificationError, SpecificationError

ITEMS = [f"i{j}" for j in range(8)]
QUAD = Quadrature.equispaced(41, bounds=(-6, 6))


@cache
def _data() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(179)
    n = 400
    x1 = rng.normal(size=n)
    x2 = rng.binomial(1, 0.5, n).astype(float)
    theta = 0.6 * x1 - 0.8 * x2 + rng.normal(size=n)
    a = np.exp(rng.normal(0, 0.25, len(ITEMS)))
    d = rng.normal(size=len(ITEMS))
    prob = 1 / (1 + np.exp(-(np.outer(theta, a) + d)))
    y = (rng.random(prob.shape) < prob).astype(float)
    y[rng.random(y.shape) < 0.05] = np.nan
    return pd.DataFrame(y, columns=ITEMS), pd.DataFrame({"x1": x1, "x2": x2})


def _spec() -> Model:
    return Model.uniform(TwoPL(), items=ITEMS).with_latent_regression(["x1", "x2"])


@cache
def _fit() -> FitResult:
    y, cov = _data()
    return fit(_spec(), y, covariates=cov, quadrature=QUAD, method=BAEM(tol=1e-8))


def test_parameter_table_has_coefficient_rows() -> None:
    y, _ = _data()
    table = _spec().parameter_table(y)
    lat = table[table["item"] == "__latent__"].set_index("param")
    assert list(lat.index) == ["mean", "var", "beta_x1", "beta_x2"]
    assert not lat.loc["mean", "free"] and not lat.loc["var", "free"]
    assert lat.loc["beta_x1", "free"] and lat.loc["beta_x2", "free"]
    assert lat.loc["beta_x1", "value"] == 0.0


def test_fit_recovers_coefficients_and_reports_them() -> None:
    res = _fit()
    assert res.converged
    lat = res.latent.iloc[0]
    assert lat["beta_x1"] == pytest.approx(0.6, abs=0.15)
    assert lat["beta_x2"] == pytest.approx(-0.8, abs=0.2)
    assert np.isfinite(lat["beta_x1_se"]) and lat["beta_x1_se"] > 0
    assert lat["mean"] == 0.0 and lat["var"] == 1.0


def test_em_is_monotone() -> None:
    history = _fit().history["loglik"].to_numpy()
    assert np.all(np.diff(history) >= -1e-8)


def test_zero_coefficients_give_the_model_without_covariates() -> None:
    y, cov = _data()
    prep = prepare(_spec(), y, group=None, item_names=None, table=None, covariates=cov)
    comp = compile_problem(
        _spec(), prep.y, prep.group, prep.table, QUAD, covariates=prep.covariates
    )
    plain = Model.uniform(TwoPL(), items=ITEMS)
    prep0 = prepare(plain, y, group=None, item_names=None, table=None)
    comp0 = compile_problem(plain, prep0.y, prep0.group, prep0.table, QUAD)
    eta = np.asarray(_fit()._eta).copy()
    n_items = 2 * len(ITEMS)
    eta[n_items:] = 0.0  # beta = 0
    ll = float(marginal_loglik(comp.problem, jnp.asarray(eta)))
    ll0 = float(marginal_loglik(comp0.problem, jnp.asarray(eta[:n_items])))
    assert ll == pytest.approx(ll0, rel=1e-12, abs=1e-9)


def test_regression_weights_are_each_patterns_normal_prior() -> None:
    y, cov = _data()
    prep = prepare(_spec(), y, group=None, item_names=None, table=None, covariates=cov)
    comp = compile_problem(
        _spec(), prep.y, prep.group, prep.table, QUAD, covariates=prep.covariates
    )
    eta = jnp.asarray(_fit()._eta)
    logw = np.asarray(_regression_log_weights(comp.problem, eta))
    x = np.asarray(comp.problem.covariates)
    beta = np.asarray(_fit()._eta)[-2:]
    nodes = QUAD.nodes()
    for p in (0, 5, 17):
        dens = np.exp(-0.5 * (nodes - x[p] @ beta) ** 2)
        np.testing.assert_allclose(np.exp(logw[p]), dens / dens.sum(), rtol=1e-12, atol=1e-15)


@pytest.mark.slow
def test_oakes_equals_hessian_and_finite_differences() -> None:
    y, cov = _data()
    prep = prepare(_spec(), y, group=None, item_names=None, table=None, covariates=cov)
    comp = compile_problem(
        _spec(), prep.y, prep.group, prep.table, QUAD, covariates=prep.covariates
    )
    eta = jnp.asarray(_fit()._eta)
    oakes = np.asarray(information_oakes(comp.problem, eta))
    hess = np.asarray(information_hessian(comp.problem, eta))
    np.testing.assert_allclose(oakes, hess, rtol=1e-6, atol=1e-6)
    # Central differences of the gradient of the log-likelihood, coefficient rows only.
    grad = jax.jit(jax.grad(lambda e: marginal_loglik(comp.problem, e)))
    step = 1e-5
    for k in (eta.shape[0] - 2, eta.shape[0] - 1):
        unit = jnp.zeros_like(eta).at[k].set(step)
        column = (np.asarray(grad(eta + unit)) - np.asarray(grad(eta - unit))) / (2 * step)
        np.testing.assert_allclose(-column, hess[:, k], rtol=1e-5, atol=1e-4)


def test_patterns_merge_only_with_equal_covariates() -> None:
    y = np.array([[0, 1], [0, 1], [0, 1], [1, 1]])
    group = np.zeros(4, dtype=np.int32)
    x = np.array([[0.5], [0.5], [1.0], [0.5]])
    patterns, _, counts, inverse = compress_patterns(y, group, None, x)
    assert patterns.shape[0] == 3
    assert inverse[0] == inverse[1] != inverse[2]
    assert sorted(counts.tolist()) == [1.0, 1.0, 2.0]


def test_scores_use_each_persons_prior() -> None:
    y, cov = _data()
    res = _fit()
    eap = res.score(y, covariates=cov)
    shifted = cov.assign(x1=cov["x1"] + 1.0)
    eap_shifted = res.score(y, covariates=shifted)
    beta1 = float(res.latent["beta_x1"].iloc[0])
    # A higher prior mean raises every EAP (beta_x1 > 0).
    assert beta1 > 0 and (eap_shifted["theta"] > eap["theta"]).all()
    map_ = res.score(y, covariates=cov, method="MAP")
    assert np.max(np.abs(map_["theta"] - eap["theta"])) < 0.2
    pv = res.score(y, covariates=cov, method="PV", key=jax.random.key(0), n_draws=20)
    assert pv.shape == (len(y), 20)
    # Plausible values reproduce the regression on x2 (conditioning removes the attenuation of
    # an unconditional posterior draw).
    slope = np.polyfit(cov["x2"], pv.mean(axis=1), 1)[0]
    assert slope == pytest.approx(float(res.latent["beta_x2"].iloc[0]), abs=0.15)


def test_rasch_estimates_the_residual_variance() -> None:
    y, cov = _data()
    spec = Model.uniform(Rasch(), items=ITEMS).with_latent_regression(["x1"])
    res = fit(spec, y, covariates=cov, quadrature=QUAD)
    lat = res.latent.iloc[0]
    assert np.isfinite(lat["var_se"]) and lat["var"] > 0


def test_json_round_trip(tmp_path: Path) -> None:
    res = _fit()
    path = tmp_path / "lr.json"
    res.to_json(path)
    back = FitResult.from_json(path)
    assert back._model.latent_regression == ("x1", "x2")
    pd.testing.assert_frame_equal(back.parameters, res.parameters)
    y, cov = _data()
    pd.testing.assert_frame_equal(back.score(y, covariates=cov), res.score(y, covariates=cov))


@pytest.mark.parametrize(
    ("builder", "message"),
    [
        (
            lambda m: m.with_groups(
                a=EmpiricalHistogram(), b=EmpiricalHistogram()
            ).with_latent_regression(["x1"]),
            "every group",
        ),
        (lambda m: m.with_latent(EmpiricalHistogram()).with_latent_regression(["x1"]), "Normal"),
        (
            lambda m: m.with_bifactor(
                specific={"s1": ITEMS[:4], "s2": ITEMS[4:]}
            ).with_latent_regression(["x1"]),
            "2 or 3 factors",
        ),
        (lambda m: m.with_latent_regression(["x1", "x1"]), "Duplicated"),
        (lambda m: m.with_latent_regression([]), "at least one"),
    ],
)
def test_unsupported_specifications(builder, message: str) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(SpecificationError, match=message):
        builder(Model.uniform(TwoPL(), items=ITEMS))


def test_covariate_errors() -> None:
    y, cov = _data()
    with pytest.raises(SpecificationError, match="pass covariates="):
        fit(_spec(), y)
    with pytest.raises(SpecificationError, match="no latent regression"):
        fit(Model.uniform(TwoPL(), items=ITEMS), y, covariates=cov)
    with pytest.raises(SpecificationError, match="missing the columns"):
        fit(_spec(), y, covariates=cov[["x1"]])
    with pytest.raises(SpecificationError, match="finite"):
        fit(_spec(), y, covariates=cov.assign(x1=np.where(cov.index == 3, np.nan, cov["x1"])))
    with pytest.raises(IdentificationError, match="constant"):
        fit(_spec(), y, covariates=cov.assign(x2=1.0))


def test_array_covariates_in_declared_order() -> None:
    y, cov = _data()
    res = fit(
        _spec(), y, covariates=cov[["x1", "x2"]].to_numpy(), quadrature=QUAD, method=BAEM(tol=1e-8)
    )
    np.testing.assert_allclose(res._eta, _fit()._eta, rtol=1e-6, atol=1e-6)


def test_functions_without_support_raise() -> None:
    from flexpyirt import project, reliability, score_distribution, summed_score_table

    y, cov = _data()
    res = _fit()
    for call in (
        lambda: reliability(res),
        lambda: summed_score_table(res),
        lambda: score_distribution(res),
        lambda: irt_equate(res, res, method="observed_score"),
    ):
        with pytest.raises(SpecificationError, match="latent"):
            call()
    with pytest.raises(SpecificationError, match="pass covariates="):
        res.item_fit(y.fillna(0))
    with pytest.raises(SpecificationError, match="complete data"):
        res.m2(y, covariates=cov)
    with pytest.raises(SpecificationError, match="needs a multidimensional"):
        project(res, y)


# --- Multiple groups (DESIGN.md §34.11) ------------------------------------------------------


@cache
def _group_data() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    y, cov = _data()
    group = np.where(np.arange(len(y)) % 2 == 0, "A", "B")
    return y, group, cov


def _group_spec(focal: Normal) -> Model:
    return (
        Model.uniform(TwoPL(), items=ITEMS)
        .with_groups(A=Normal.standard(), B=focal)
        .equal_across_groups(items=None)
        .with_latent_regression(["x1", "x2"])
    )


def test_groups_share_the_coefficients_by_default() -> None:
    y, group, _ = _group_data()
    table = _group_spec(Normal.free()).parameter_table(y, group=group)
    lat = table[table["item"] == "__latent__"]
    beta = lat[lat["param"].str.startswith("beta_")]
    assert beta.groupby("param")["free_id"].nunique().eq(1).all()
    assert len(beta) == 4
    means = lat[lat["param"] == "mean"].set_index("group")["free_id"]
    assert means["A"] == -1 and means["B"] >= 0


def test_two_groups_equal_one_group_with_a_dummy() -> None:
    # With B's variance fixed at 1, the two-group model with shared coefficients is the
    # single-group model with the dummy of B as a covariate (its coefficient is B's mean).
    y, group, cov = _group_data()
    method = BAEM(tol=1e-10, max_iter=5000)
    res = fit(
        _group_spec(Normal(free_mean=True)),
        y,
        group=group,
        covariates=cov,
        quadrature=QUAD,
        method=method,
        se=None,
    )
    dummy = cov.assign(gB=(group == "B").astype(float))
    single = fit(
        Model.uniform(TwoPL(), items=ITEMS).with_latent_regression(["gB", "x1", "x2"]),
        y,
        covariates=dummy,
        quadrature=QUAD,
        method=method,
        se=None,
    )
    assert res.loglik == pytest.approx(single.loglik, rel=1e-10)
    lat = res.latent.set_index("group")
    one = single.latent.iloc[0]
    assert lat.loc["B", "mean"] == pytest.approx(one["beta_gB"], abs=1e-6)
    for cov_name in ("x1", "x2"):
        assert lat.loc["A", f"beta_{cov_name}"] == pytest.approx(one[f"beta_{cov_name}"], abs=1e-6)
    np.testing.assert_allclose(
        res.items.loc[res.items["group"] == "A", ["a", "d"]].to_numpy(),
        single.items[["a", "d"]].to_numpy(),
        atol=1e-6,
    )
    eap = res.score(y, group=group, covariates=cov)
    np.testing.assert_allclose(eap, single.score(y, covariates=dummy), atol=1e-7)


@pytest.mark.slow
def test_groups_oakes_equals_hessian() -> None:
    y, group, cov = _group_data()
    spec = _group_spec(Normal.free())
    prep = prepare(spec, y, group=group, item_names=None, table=None, covariates=cov)
    comp = compile_problem(spec, prep.y, prep.group, prep.table, QUAD, covariates=prep.covariates)
    res = fit(spec, y, group=group, covariates=cov, quadrature=QUAD, method=BAEM(tol=1e-8))
    eta = jnp.asarray(res._eta)
    oakes = np.asarray(information_oakes(comp.problem, eta))
    hess = np.asarray(information_hessian(comp.problem, eta))
    np.testing.assert_allclose(oakes, hess, rtol=1e-6, atol=1e-6)
    assert np.all(np.diff(res.history["loglik"].to_numpy()) >= -1e-8)


def test_group_specific_coefficients_from_the_table() -> None:
    y, group, cov = _group_data()
    spec = _group_spec(Normal(free_mean=True))
    table = spec.parameter_table(y, group=group)
    b_beta = (table["group"] == "B") & table["param"].str.startswith("beta_")
    table.loc[b_beta, "free_id"] = -1
    res = fit(spec, y, group=group, covariates=cov, table=table, quadrature=QUAD, se=None)
    lat = res.latent.set_index("group")
    assert lat.loc["A", "beta_x1"] != pytest.approx(lat.loc["B", "beta_x1"], abs=1e-6)


def test_groups_identification_and_family_errors() -> None:
    y, group, cov = _group_data()
    # A covariate that is constant within each group duplicates B's free mean.
    within = cov.assign(x2=(group == "B").astype(float))
    with pytest.raises(IdentificationError, match="not identified"):
        fit(_group_spec(Normal.free()), y, group=group, covariates=within)
    # With B's mean fixed, the same covariate is identified.
    prep = prepare(
        _group_spec(Normal(free_var=True)),
        y,
        group=group,
        item_names=None,
        table=None,
        covariates=within,
    )
    assert prep.covariates is not None


# --- Several factors (DESIGN.md §34.12) -------------------------------------------------------

QUAD_2D = Quadrature.equispaced(15, bounds=(-5, 5))
FACTORS = {"F1": ITEMS[:4], "F2": ITEMS[4:]}


@cache
def _data_2d() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(1792)
    n = 500
    x = np.column_stack([rng.normal(size=n), rng.binomial(1, 0.5, n).astype(float)])
    beta = np.array([[0.5, -0.4], [0.3, 0.6]])  # (C, D)
    chol = np.linalg.cholesky(np.array([[1.0, 0.4], [0.4, 1.0]]))
    theta = x @ beta + rng.normal(size=(n, 2)) @ chol.T
    a = np.zeros((len(ITEMS), 2))
    a[:4, 0], a[4:, 1] = 1.4, 1.2
    d = rng.normal(size=len(ITEMS))
    prob = 1 / (1 + np.exp(-(theta @ a.T + d)))
    y = (rng.random(prob.shape) < prob).astype(float)
    return pd.DataFrame(y, columns=ITEMS), pd.DataFrame(x, columns=["x1", "x2"])


def _spec_2d() -> Model:
    return (
        Model.uniform(TwoPL(), items=ITEMS)
        .with_factors(FACTORS, correlated=True)
        .with_latent_regression(["x1", "x2"])
    )


@cache
def _fit_2d() -> FitResult:
    y, cov = _data_2d()
    return fit(_spec_2d(), y, covariates=cov, quadrature=QUAD_2D, method=BAEM(tol=1e-8), se=None)


def _problem_2d() -> tuple[Any, pd.DataFrame]:
    y, cov = _data_2d()
    prep = prepare(_spec_2d(), y, group=None, item_names=None, table=None, covariates=cov)
    comp = compile_problem(
        _spec_2d(), prep.y, prep.group, prep.table, QUAD_2D, covariates=prep.covariates
    )
    return comp.problem, prep.table


def test_factors_parameter_table() -> None:
    _, table = _problem_2d()
    lat = table[table["item"] == "__latent__"]
    assert lat["param"].tolist() == [
        "mean_1", "mean_2", "var_1", "var_2", "cor_12",
        "beta_x1_1", "beta_x2_1", "beta_x1_2", "beta_x2_2",
    ]  # fmt: skip
    assert lat["free"].tolist() == [False] * 4 + [True] * 5


@pytest.mark.slow
def test_factors_weights_are_each_patterns_bivariate_normal() -> None:
    prob, _ = _problem_2d()
    res = _fit_2d()
    eta = jnp.asarray(res._eta)
    logw = np.asarray(_regression_log_weights(prob, eta))
    lat = res.latent.iloc[0]
    b_t = np.array([[lat["beta_x1_1"], lat["beta_x2_1"]], [lat["beta_x1_2"], lat["beta_x2_2"]]])
    rho = lat["cor_12"]
    prec = np.linalg.inv(np.array([[1.0, rho], [rho, 1.0]]))
    nodes = np.asarray(prob.nodes)
    x = np.asarray(prob.covariates)
    for p in (0, 7, 31):
        dev = nodes - b_t @ x[p]
        dens = np.exp(-0.5 * np.einsum("qd,de,qe->q", dev, prec, dev))
        np.testing.assert_allclose(np.exp(logw[p]), dens / dens.sum(), rtol=1e-10, atol=1e-15)


@pytest.mark.slow
def test_factors_recover_coefficients_and_em_is_monotone() -> None:
    res = _fit_2d()
    assert res.converged
    assert np.all(np.diff(res.history["loglik"].to_numpy()) > -1e-8)
    lat = res.latent.iloc[0]
    truth = {"beta_x1_1": 0.5, "beta_x2_1": 0.3, "beta_x1_2": -0.4, "beta_x2_2": 0.6}
    for name, value in truth.items():
        assert lat[name] == pytest.approx(value, abs=0.25)


@pytest.mark.slow
def test_factors_zero_coefficients_give_the_model_without_covariates() -> None:
    prob, _ = _problem_2d()
    y, _ = _data_2d()
    plain = Model.uniform(TwoPL(), items=ITEMS).with_factors(FACTORS, correlated=True)
    prep0 = prepare(plain, y, group=None, item_names=None, table=None)
    prob0 = compile_problem(plain, prep0.y, prep0.group, prep0.table, QUAD_2D).problem
    eta = np.asarray(_fit_2d()._eta).copy()
    eta[-4:] = 0.0
    ll = float(marginal_loglik(prob, jnp.asarray(eta)))
    ll0 = float(marginal_loglik(prob0, jnp.asarray(eta[:-4])))
    assert ll == pytest.approx(ll0, rel=1e-12, abs=1e-9)


@pytest.mark.slow
def test_factors_oakes_equals_hessian() -> None:
    prob, _ = _problem_2d()
    eta = jnp.asarray(_fit_2d()._eta)
    oakes = np.asarray(information_oakes(prob, eta))
    hess = np.asarray(information_hessian(prob, eta))
    np.testing.assert_allclose(oakes, hess, rtol=1e-6, atol=1e-6)


@pytest.mark.slow
def test_factors_scores_use_each_persons_prior() -> None:
    y, cov = _data_2d()
    res = _fit_2d()
    eap = res.score(y, covariates=cov)
    map_ = res.score(y, covariates=cov, method="MAP")
    assert (
        np.max(
            np.abs(
                map_[["theta_F1", "theta_F2"]].to_numpy() - eap[["theta_F1", "theta_F2"]].to_numpy()
            )
        )
        < 0.3
    )
    lat = res.latent.iloc[0]
    shifted = res.score(y, covariates=cov.assign(x1=cov["x1"] + 1.0))
    # Moving x1 by 1 moves each factor's EAP in the direction of its coefficient.
    assert lat["beta_x1_1"] > 0 and (shifted["theta_F1"] > eap["theta_F1"]).all()
    assert lat["beta_x1_2"] < 0 and (shifted["theta_F2"] < eap["theta_F2"]).all()
    pv = res.score(y, covariates=cov, method="PV", key=jax.random.key(1), n_draws=10)
    assert pv.shape[0] == len(y)
    from flexpyirt import project

    with pytest.raises(SpecificationError, match="no single set"):
        project(res, y)


@pytest.mark.slow
def test_factors_coefficient_left_out_by_the_table() -> None:
    y, cov = _data_2d()
    _, table = _problem_2d()
    table = table.copy()
    row = (table["item"] == "__latent__") & (table["param"] == "beta_x2_1")
    table.loc[row, ["free", "value", "free_id"]] = [False, 0.0, -1]
    res = fit(_spec_2d(), y, covariates=cov, table=table, quadrature=QUAD_2D, se=None)
    lat = res.latent.iloc[0]
    assert lat["beta_x2_1"] == 0.0 and lat["beta_x2_2"] != 0.0


def test_factors_identification_and_unsupported() -> None:
    y, cov = _data_2d()
    group = np.where(np.arange(len(y)) % 2 == 0, "A", "B")
    spec = (
        Model.uniform(TwoPL(), items=ITEMS)
        .with_factors(FACTORS, correlated=True)
        .with_groups(A=Normal.standard(), B=Normal.free())
        .equal_across_groups(items=None)
        .with_latent_regression(["x1"])
    )
    within = cov.assign(x1=(group == "B").astype(float))
    with pytest.raises(IdentificationError, match="not identified"):
        prepare(spec, y, group=group, item_names=None, table=None, covariates=within)
    with pytest.raises(SpecificationError, match="product quadrature"):
        fit(_spec_2d(), y, covariates=cov, quadrature=Quadrature.qmc(256))


# --- Cross-product and sandwich SEs (DESIGN.md §34.13; R comparison V86) -----------------------


@pytest.mark.slow
def test_pattern_scores_sum_to_the_gradient_and_match_one_pattern_problems() -> None:
    from flexpyirt._core import take_patterns
    from flexpyirt._robust_se import score_cross_product, score_sum

    y, cov = _group_data()[0], _group_data()[2]
    group = _group_data()[1]
    spec = _group_spec(Normal(free_mean=True))
    prep = prepare(spec, y, group=group, item_names=None, table=None, covariates=cov)
    prob = compile_problem(
        spec, prep.y, prep.group, prep.table, QUAD, covariates=prep.covariates
    ).problem
    n_free = int(prep.table["free_id"].max()) + 1
    eta = (
        jnp.asarray(np.random.default_rng(3).normal(0.0, 0.1, n_free))
        .at[: 2 * len(ITEMS)]
        .add(jnp.tile(jnp.array([1.0, 0.0]), len(ITEMS)))
    )
    grad = jax.grad(lambda e: marginal_loglik(prob, e))(eta)
    np.testing.assert_allclose(score_sum(prob, eta), grad, rtol=1e-10, atol=1e-10)
    cross = np.zeros((n_free, n_free))
    counts = np.asarray(prob.counts)
    for p in range(5):
        one = take_patterns(prob, jnp.asarray([p]), jnp.asarray([1.0]))
        s = np.asarray(jax.grad(lambda e, one=one: marginal_loglik(one, e))(eta))
        cross += counts[p] * np.outer(s, s)
    first = take_patterns(prob, jnp.arange(5), jnp.asarray(counts[:5]))
    np.testing.assert_allclose(score_cross_product(first, eta), cross, rtol=1e-10, atol=1e-10)


@pytest.mark.slow
def test_sandwich_and_crossprod_run_with_weights_and_clusters() -> None:
    y, cov = _data()
    rng = np.random.default_rng(5)
    w = rng.uniform(0.5, 2.0, len(y))
    cluster = rng.integers(0, 20, len(y))
    res = fit(
        _spec(), y, covariates=cov, weights=w, cluster=cluster, se="sandwich", quadrature=QUAD
    )
    free = res.parameters[res.parameters["free"]]
    assert np.all(np.isfinite(free["se"])) and np.all(free["se"] > 0)


# --- Statistics after the fit (DESIGN.md §34.14; R / mirt comparison V87) -----------------------


def test_population_weights_are_the_mixture_of_the_persons_priors() -> None:
    from flexpyirt._core import population_log_weights

    y, cov = _data()
    prep = prepare(_spec(), y, group=None, item_names=None, table=None, covariates=cov)
    prob = compile_problem(
        _spec(), prep.y, prep.group, prep.table, QUAD, covariates=prep.covariates
    ).problem
    eta = jnp.asarray(_fit()._eta)
    w = np.exp(np.asarray(_regression_log_weights(prob, eta)))
    c = np.asarray(prob.counts)
    expected = (c[:, None] * w).sum(axis=0) / c.sum()
    got = np.exp(np.asarray(population_log_weights(prob, eta)))[0]
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-15)


def test_simulation_draws_from_each_persons_prior() -> None:
    from flexpyirt.simulate import _normal_draws

    _, cov = _data()
    res = _fit()
    key = jax.random.key(7)
    sim = simulate_responses(res, covariates=cov, key=key)
    lat = res.latent.iloc[0]
    shift = cov["x1"].to_numpy() * lat["beta_x1"] + cov["x2"].to_numpy() * lat["beta_x2"]
    k_theta, _ = jax.random.split(key)
    z = _normal_draws({"mean": 0.0, "var": 1.0}, 1, jax.random.split(k_theta, 1)[0], len(cov))
    np.testing.assert_allclose(sim.theta, shift + z[:, 0], rtol=0, atol=1e-12)
    assert sim.responses.shape == (len(cov), len(ITEMS))
    with pytest.raises(SpecificationError, match="covariates="):
        simulate_responses(res, n_obs=10, key=key)


@cache
def _fit_zero_beta() -> tuple[FitResult, FitResult, pd.DataFrame]:
    """A latent-regression fit with the coefficients fixed at 0 and the same fit without them."""
    y, _ = _data()
    y = y.fillna(0.0)
    _, cov = _data()
    table = prepare(_spec(), y, group=None, item_names=None, table=None, covariates=cov).table
    table = table.copy()
    beta = table["param"].astype(str).str.startswith("beta_")
    table.loc[beta, ["free", "value", "free_id"]] = [False, 0.0, -1]
    with_cov = fit(_spec(), y, covariates=cov, table=table, quadrature=QUAD, method=BAEM(tol=1e-9))
    plain = fit(Model.uniform(TwoPL(), items=ITEMS), y, quadrature=QUAD, method=BAEM(tol=1e-9))
    return with_cov, plain, y


@pytest.mark.slow
def test_statistics_with_zero_coefficients_equal_the_plain_model() -> None:
    with_cov, plain, y = _fit_zero_beta()
    _, cov = _data()
    np.testing.assert_allclose(with_cov._eta, plain._eta, atol=1e-6)
    pairs = [
        (with_cov.item_fit(y, covariates=cov), plain.item_fit(y), ["s_x2", "df"]),
        (with_cov.person_fit(y, covariates=cov), plain.person_fit(y), ["lz", "infit", "outfit"]),
        (with_cov.m2(y, covariates=cov), plain.m2(y), ["m2", "df"]),
        (
            with_cov.score(y, covariates=cov, method="EAPsum"),
            plain.score(y, method="EAPsum"),
            ["theta", "se"],
        ),
        (
            with_cov.local_dependence(y, covariates=cov).pairs,
            plain.local_dependence(y).pairs,
            ["x2", "g2"],
        ),
    ]
    for got, want, columns in pairs:
        for column in columns:
            np.testing.assert_allclose(got[column], want[column], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        with_cov.jsi(y, covariates=cov).matrix, plain.jsi(y).matrix, rtol=1e-4, atol=1e-4
    )


@pytest.mark.slow
def test_m2_gamma_is_the_average_of_the_persons_covariances() -> None:
    from flexpyirt import _m2

    data, cov = _data()
    y = data.fillna(0.0).to_numpy().astype(np.int64)
    res = _fit()
    prep = prepare(_spec(), y, group=None, item_names=ITEMS, table=None, covariates=cov)
    prob = compile_problem(
        _spec(), prep.y, prep.group, prep.table, QUAD, covariates=prep.covariates
    ).problem
    eta = jnp.asarray(res._eta)
    m1, m2 = (np.asarray(a) for a in _m2.conditional_moments(prob, eta, 0))
    margins = np.asarray(_m2.model_margins(prob, eta, 0))
    w_bar = np.exp(np.asarray(population_log_weights_np(prob, eta)))
    gamma = _m2._xi(m1, m2, w_bar, margins) - _m2._between_person_covariance(
        prob, eta, m1, 0, margins
    )
    # Direct average over a few single-person problems weighted by their counts.
    w = np.exp(np.asarray(_regression_log_weights(prob, eta)))
    c = np.asarray(prob.counts)
    direct = np.zeros_like(gamma)
    for p in np.flatnonzero(c > 0):
        pi_p = np.concatenate(
            [w[p] @ m1.T, w[p] @ (m1[_m2._pairs(len(ITEMS))[0]] * m1[_m2._pairs(len(ITEMS))[1]]).T]
        )
        direct += c[p] * _m2._xi(m1, m2, w[p], pi_p)
    direct /= c.sum()
    np.testing.assert_allclose(gamma, direct, rtol=1e-9, atol=1e-12)


def population_log_weights_np(prob: Any, eta: Any) -> Any:
    from flexpyirt._core import population_log_weights

    return population_log_weights(prob, eta)[0]
