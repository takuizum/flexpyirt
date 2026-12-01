"""Unit tests for latent regression (DESIGN.md §34, #179).

The mirt comparison is ``tests/test_mirt_v62_latent_regression.py`` (V62).
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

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
            lambda m: m.with_factors({"f": ITEMS[:4], "g": ITEMS[4:]}).with_latent_regression(
                ["x1"]
            ),
            "unidimensional",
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
    with pytest.raises(SpecificationError, match="se='sandwich'"):
        fit(_spec(), y, covariates=cov, se="sandwich")


def test_array_covariates_in_declared_order() -> None:
    y, cov = _data()
    res = fit(
        _spec(), y, covariates=cov[["x1", "x2"]].to_numpy(), quadrature=QUAD, method=BAEM(tol=1e-8)
    )
    np.testing.assert_allclose(res._eta, _fit()._eta, rtol=1e-6, atol=1e-6)


def test_functions_without_support_raise() -> None:
    y, cov = _data()
    res = _fit()
    with pytest.raises(SpecificationError, match="EAPsum"):
        res.score(y, covariates=cov, method="EAPsum")
    with pytest.raises(SpecificationError, match="latent-regression"):
        res.item_fit(y)
    with pytest.raises(SpecificationError, match="latent-regression"):
        irt_equate(res, res)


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
