r"""Priors on a group's latent mean and variance (``Model.latent_prior``; DESIGN.md §53).

The reference is an independent NumPy / SciPy implementation of the grid log posterior (no JAX, no
flexpyirt): :func:`_reference_log_posterior`.
"""

from __future__ import annotations

import json
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.optimize import minimize

from flexpyirt import (
    BAEM,
    MHRM,
    SOMALA,
    BetaPrior,
    DavidianCurve,
    EmpiricalHistogram,
    FitResult,
    InverseWishartPrior,
    LogNormalPrior,
    Model,
    Normal,
    NormalMixture,
    NormalPrior,
    Quadrature,
    Rasch,
    TwoPL,
    dif_screen,
    fit,
)
from flexpyirt.errors import FlexpyirtWarning, SpecificationError
from flexpyirt.priors import encode_prior, eval_log_prior

ITEMS = [f"i{j}" for j in range(6)]
TIGHT = BAEM(tol=1e-9, max_iter=5000)
MEAN = NormalPrior(0.2, 0.5)
COV = InverseWishartPrior.from_mode(1.0, weight=8.0)


def _data(sizes: tuple[int, ...] = (300, 40), seed: int = 3) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.8, 1.8, len(ITEMS))
    d = rng.normal(0.0, 0.8, len(ITEMS))
    means, sds = (0.0, 0.9, -0.6), (1.0, 1.5, 0.7)
    theta = np.concatenate([rng.normal(means[g], sds[g], n) for g, n in enumerate(sizes)])
    p = 1.0 / (1.0 + np.exp(-(np.outer(theta, a) + d)))
    y = (rng.random(p.shape) < p).astype(int)
    return pd.DataFrame(y, columns=ITEMS), np.repeat(["r", "x", "z"][: len(sizes)], sizes)


def _model(**priors: Any) -> Model:
    model = (
        Model.uniform(TwoPL(), items=ITEMS)
        .with_groups(r=Normal.standard(), x=Normal.free())
        .equal_across_groups(items=ITEMS)
    )
    return model.latent_prior(**priors) if priors else model


def _reference_log_posterior(
    eta: np.ndarray,
    y: np.ndarray,
    group: np.ndarray,
    mean: NormalPrior | None,
    cov: InverseWishartPrior | None,
) -> float:
    """Grid log posterior of the two-group 2PL; ``eta`` = slopes, intercepts, mean, var."""
    n_items = y.shape[1]
    a, d, mu, var = eta[:n_items], eta[n_items:-2], eta[-2], eta[-1]
    if var <= 0:
        return -np.inf
    x = np.linspace(-6.0, 6.0, 61)
    z = np.outer(x, a) + d
    loglik = y @ -np.logaddexp(0, -z).T + (1 - y) @ -np.logaddexp(0, z).T
    total = 0.0
    for g, (m, v) in enumerate(((0.0, 1.0), (mu, var))):
        w = stats.norm.pdf(x, m, np.sqrt(v))
        rows = loglik[group == g]
        shift = rows.max(axis=1)
        total += np.sum(shift + np.log(np.exp(rows - shift[:, None]) @ (w / w.sum())))
    if mean is not None:
        total += stats.norm.logpdf(mu, mean.mean, mean.sd)
    if cov is not None:
        total += stats.invwishart.logpdf(var, cov.df, cov.scale)
    return float(total)


def _eta(res: FitResult) -> np.ndarray:
    """Estimates in the order of :func:`_reference_log_posterior`."""
    t = res.parameters.set_index(["group", "item", "param"])["estimate"]
    return np.array(
        [t["r", i, p] for p in ("a", "d") for i in ITEMS]
        + [t["x", "__latent__", p] for p in ("mean", "var")]
    )


# ---- the prior -------------------------------------------------------------------------------


@pytest.mark.parametrize(("df", "scale"), [(0.5, 0.3), (3.0, 5.0), (40.0, 12.0)])
def test_density_matches_scipy(df: float, scale: float) -> None:
    prior = InverseWishartPrior(df, scale)
    x = np.array([0.05, 0.7, 1.0, 3.0, 20.0])
    want = np.array([stats.invwishart.logpdf(v, df, scale) for v in x])
    np.testing.assert_allclose(np.asarray(prior.log_pdf(x)), want, rtol=1e-12)
    kind, p1, p2 = encode_prior(prior)
    np.testing.assert_allclose(
        np.asarray(
            eval_log_prior(jnp.asarray(x), jnp.asarray(kind), jnp.asarray(p1), jnp.asarray(p2))
        ),
        want,
        rtol=1e-12,
    )
    assert np.all(np.isneginf(np.asarray(prior.log_pdf(np.array([0.0, -1.0])))))


def test_unused_kind_has_zero_value_and_derivatives() -> None:
    def other(x: jax.Array) -> jax.Array:
        return eval_log_prior(x, jnp.asarray(0), jnp.asarray(0.0), jnp.asarray(1.0))

    for x in (-1.0, 0.0, 2.0):
        assert float(other(jnp.asarray(x))) == 0.0
        assert float(jax.grad(other)(jnp.asarray(x))) == 0.0
        assert float(jax.grad(jax.grad(other))(jnp.asarray(x))) == 0.0


def test_from_mode() -> None:
    prior = InverseWishartPrior.from_mode(1.7, weight=6.0)
    assert prior.df == 4.0
    assert prior.scale == pytest.approx(6.0 * 1.7)
    grad = jax.grad(lambda v: prior.log_pdf(v))
    assert float(grad(1.7)) == pytest.approx(0.0, abs=1e-12)
    assert float(grad(1.6)) > 0 > float(grad(1.8))
    # Complete data with a known mean: the mode is a weighted mean of V and the mean square.
    theta = np.random.default_rng(0).normal(0.0, 2.0, 25)
    want = (6.0 * 1.7 + np.sum(theta**2)) / (6.0 + 25)

    def log_post(v: jax.Array) -> jax.Array:
        return prior.log_pdf(v) - 12.5 * jnp.log(v) - np.sum(theta**2) / (2 * v)

    assert float(jax.grad(log_post)(want)) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    "build",
    [
        lambda: InverseWishartPrior(0.0, 1.0),
        lambda: InverseWishartPrior(3.0, -1.0),
        lambda: InverseWishartPrior(3.0, np.nan),
        lambda: InverseWishartPrior(3.0, np.eye(2)),  # type: ignore[arg-type]
        lambda: InverseWishartPrior.from_mode(1.0, weight=2.0),
        lambda: InverseWishartPrior.from_mode(0.0, weight=5.0),
    ],
)
def test_invalid_prior(build: Any) -> None:
    with pytest.raises(SpecificationError):
        build()


# ---- estimates -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mean", "cov"), [(MEAN, None), (None, COV), (MEAN, COV)], ids=["mean", "covariance", "both"]
)
def test_map_equals_direct_maximum(
    mean: NormalPrior | None, cov: InverseWishartPrior | None
) -> None:
    df, group = _data()
    res = fit(_model(mean=mean, covariance=cov), df, group=group, method=TIGHT)
    assert res.converged
    y, code = df.to_numpy(), (group == "x").astype(int)
    got = _eta(res)

    def objective(eta: np.ndarray) -> float:
        return -_reference_log_posterior(eta, y, code, mean, cov)

    assert res.log_posterior == pytest.approx(-objective(got), abs=1e-8)
    prior = sum(float(p.log_pdf(v)) for p, v in ((mean, got[-2]), (cov, got[-1])) if p is not None)
    assert res.log_posterior - res.loglik == pytest.approx(prior, abs=1e-9)
    # A direct maximization from a different point ends at the estimates.
    start = np.r_[np.ones(6), np.zeros(6), 0.0, 1.0]
    best = minimize(objective, start, method="BFGS", options={"gtol": 1e-5})
    np.testing.assert_allclose(got, best.x, atol=2e-4)
    assert -best.fun <= res.log_posterior + 1e-7


def test_prior_centred_at_the_mle_leaves_it_unchanged() -> None:
    """Both prior gradients vanish at the maximum-likelihood estimate, however strong they are."""
    df, group = _data()
    ml = fit(_model(), df, group=group, method=TIGHT)
    mu, var = _eta(ml)[-2:]
    res = fit(
        _model(
            mean=NormalPrior(mu, 0.1), covariance=InverseWishartPrior.from_mode(var, weight=200.0)
        ),
        df,
        group=group,
        method=TIGHT,
    )
    np.testing.assert_allclose(_eta(res), _eta(ml), atol=1e-6)
    assert res.loglik == pytest.approx(ml.loglik, abs=1e-8)
    assert (res.latent["var_se"].iloc[1]) < 0.5 * ml.latent["var_se"].iloc[1]


@pytest.mark.parametrize(
    "method",
    [
        BAEM(tol=1e-9, max_iter=5000, squarem=True),
        BAEM(tol=1e-9, max_iter=5000, anderson=True),
        BAEM(tol=1e-9, max_iter=5000, m_step_scale="unconstrained"),
    ],
    ids=["squarem", "anderson", "unconstrained"],
)
def test_accelerations_reach_the_same_mode(method: BAEM) -> None:
    df, group = _data()
    model = _model(mean=MEAN, covariance=COV)
    plain = fit(model, df, group=group, method=TIGHT, se=None)
    other = fit(model, df, group=group, method=method, se=None)
    np.testing.assert_allclose(_eta(other), _eta(plain), atol=1e-6)
    assert np.diff(plain.history["log_posterior"]).min() > -1e-9


def test_standard_errors_include_the_prior() -> None:
    df, group = _data()
    model = _model(mean=MEAN, covariance=COV)
    oakes = fit(model, df, group=group, method=TIGHT)
    hessian = fit(model, df, group=group, method=TIGHT, se="hessian")
    np.testing.assert_allclose(oakes.parameters["se"], hessian.parameters["se"], rtol=1e-6)
    # The inverse of a finite-difference Hessian of the reference log posterior.
    y, code, x0 = df.to_numpy(), (group == "x").astype(int), _eta(oakes)
    n, h = x0.size, 1e-3
    step = h * np.eye(n)

    def f(eta: np.ndarray) -> float:
        return _reference_log_posterior(eta, y, code, MEAN, COV)

    hess = np.array(
        [
            [
                (
                    f(x0 + step[i] + step[j])
                    - f(x0 + step[i] - step[j])
                    - f(x0 - step[i] + step[j])
                    + f(x0 - step[i] - step[j])
                )
                / (4 * h * h)
                for j in range(n)
            ]
            for i in range(n)
        ]
    )
    want = np.sqrt(np.diag(np.linalg.inv(-hess)))[-2:]
    got = oakes.latent.iloc[1][["mean_se", "var_se"]].to_numpy(dtype=float)
    np.testing.assert_allclose(got, want, rtol=1e-3)
    sandwich = fit(model, df, group=group, method=TIGHT, se="sandwich")
    assert np.isfinite(sandwich.latent["var_se"].iloc[1])


def test_groups_and_later_calls() -> None:
    df, group = _data((200, 60, 60))
    base = (
        Model.uniform(TwoPL(), items=ITEMS)
        .with_groups(r=Normal.standard(), x=Normal.free(), z=Normal.free())
        .equal_across_groups(items=ITEMS)
    )
    other = NormalPrior(1.0, 0.3)
    model = base.latent_prior(mean=MEAN, covariance=COV).latent_prior(mean=other, groups=["z"])
    table = model.parameter_table(df, group=group).set_index(["group", "item", "param"])["prior"]
    assert table["x", "__latent__", "mean"] == MEAN
    assert table["z", "__latent__", "mean"] == other
    assert table["z", "__latent__", "var"] == COV
    res = fit(model, df, group=group, method=TIGHT, se=None)
    lat = res.latent.set_index("group")
    # The fixed reference group has no prior term.
    want = sum(
        float(p.log_pdf(float(lat[c][g])))
        for g, p, c in (
            ("x", MEAN, "mean"),
            ("x", COV, "var"),
            ("z", other, "mean"),
            ("z", COV, "var"),
        )
    )
    assert res.log_posterior - res.loglik == pytest.approx(want, abs=1e-9)


def test_table_edit_equals_builder() -> None:
    df, group = _data()
    built = fit(_model(mean=MEAN, covariance=COV), df, group=group, se=None)
    table = _model().parameter_table(df, group=group)
    for param, prior in (("mean", MEAN), ("var", COV)):
        row = table.index[
            (table["group"] == "x") & (table["item"] == "__latent__") & (table["param"] == param)
        ][0]
        table.at[row, "prior"] = prior  # type: ignore[assignment]
    edited = fit(_model(), df, group=group, table=table, se=None)
    np.testing.assert_allclose(_eta(edited), _eta(built), rtol=1e-12)


def test_single_group_rasch() -> None:
    df, _ = _data((80,))
    model = Model.uniform(Rasch(), items=ITEMS)
    ml = fit(model, df, method=TIGHT, se=None).latent["var"].iloc[0]
    prior = InverseWishartPrior.from_mode(4.0, weight=60.0)
    res = fit(model.latent_prior(covariance=prior), df, method=TIGHT, se=None)
    assert ml < res.latent["var"].iloc[0] < 4.0


@pytest.mark.slow
def test_multidimensional_means() -> None:
    rng = np.random.default_rng(5)
    items = [f"m{j}" for j in range(10)]
    group = np.repeat(["r", "x"], [600, 150])
    corr = np.array([[1.0, 0.4], [0.4, 1.0]])
    theta = rng.multivariate_normal(np.zeros(2), corr, 750)
    theta[600:] += (0.6, 0.3)
    z = np.repeat(theta, 5, axis=1) * rng.uniform(1.0, 1.8, 10) + rng.normal(0.0, 0.7, 10)
    y = (rng.random(z.shape) < 1.0 / (1.0 + np.exp(-z))).astype(int)
    df = pd.DataFrame(y, columns=items)
    base = (
        Model.uniform(TwoPL(), items=items)
        .with_factors({"F": items[:5], "G": items[5:]})
        .with_groups(r=Normal.standard(), x=Normal.free())
        .equal_across_groups(items=items)
    )
    quad = Quadrature.equispaced(n_points=15)
    first, second = NormalPrior(0.0, 0.2), NormalPrior(1.0, 0.2)
    model = base.latent_prior(mean={"F": first, "G": second})
    method = BAEM(tol=1e-7, max_iter=3000)
    ml = fit(base, df, group=group, quadrature=quad, method=method, se=None)
    res = fit(model, df, group=group, quadrature=quad, method=method)
    hessian = fit(model, df, group=group, quadrature=quad, method=method, se="hessian")
    assert res.converged
    assert res.parameters.loc[res.parameters["free"], "se"].notna().all()
    np.testing.assert_allclose(res.parameters["se"], hessian.parameters["se"], rtol=1e-4)

    def means(r: FitResult) -> np.ndarray:
        t = r.parameters.set_index(["group", "item", "param"])["estimate"]
        return np.array([t["x", "__latent__", f"mean_{m}"] for m in (1, 2)])

    m = means(res)
    assert res.log_posterior - res.loglik == pytest.approx(
        float(first.log_pdf(m[0])) + float(second.log_pdf(m[1])), abs=1e-9
    )
    assert abs(m[0]) < abs(means(ml)[0])
    assert np.diff(res.history["log_posterior"]).min() > -1e-9
    with pytest.raises(SpecificationError, match="unidimensional models only"):
        base.latent_prior(covariance=COV)
    with pytest.raises(SpecificationError, match="unidimensional models only"):
        _model(covariance=COV).with_factors({"F": ITEMS[:3], "G": ITEMS[3:]})
    with pytest.raises(SpecificationError, match="unknown factors"):
        base.latent_prior(mean={"H": first})


# ---- results ---------------------------------------------------------------------------------


def test_result_reports_map_and_round_trips() -> None:
    df, group = _data()
    res = fit(_model(mean=MEAN, covariance=COV), df, group=group)
    assert "MAP" in res.summary()
    with pytest.warns(FlexpyirtWarning, match="prior"):
        _ = res.aic
    back = FitResult.from_json(res.to_json())
    assert back._model == res._model
    assert list(back.parameters["prior"]) == list(res.parameters["prior"])
    old = json.loads(fit(_model(), df, group=group, se=None).to_json())
    old["schema_version"] = 21
    del old["model"]["latent_priors"]
    assert FitResult.from_json(json.dumps(old))._model == _model()


@pytest.mark.slow
def test_profile_interval_uses_the_prior() -> None:
    df, group = _data()
    res = fit(_model(mean=MEAN, covariance=COV), df, group=group, method=TIGHT)
    y, code, eta = df.to_numpy(), (group == "x").astype(int), _eta(res)
    name = next(n for n in res.free_parameter_names if n.endswith("var"))
    ci = res.profile_ci(df, group=group, params=[name])
    upper = float(ci["upper"].iloc[0])

    def profile(value: float) -> float:
        def objective(rest: np.ndarray) -> float:
            return -_reference_log_posterior(np.r_[rest, value], y, code, MEAN, COV)

        return -float(minimize(objective, eta[:-1], method="BFGS").fun)

    drop = 2.0 * (res.log_posterior - profile(upper))
    assert drop == pytest.approx(stats.chi2.ppf(0.95, 1), abs=2e-2)


# ---- errors ----------------------------------------------------------------------------------


def test_builder_errors() -> None:
    with pytest.raises(SpecificationError, match="needs mean="):
        _model().latent_prior()
    with pytest.raises(SpecificationError, match="must be a NormalPrior"):
        _model().latent_prior(mean=LogNormalPrior(0, 1))  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="must be an InverseWishartPrior"):
        _model().latent_prior(covariance=LogNormalPrior(0, 1))  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="unknown groups"):
        _model().latent_prior(mean=MEAN, groups=["y"])
    with pytest.raises(SpecificationError, match="not a str"):
        _model().latent_prior(mean=MEAN, groups="x")
    with pytest.raises(SpecificationError, match="no groups"):
        _model().latent_prior(mean=MEAN, groups=[])
    with pytest.raises(SpecificationError, match="unknown factors"):
        _model().latent_prior(mean={"F": MEAN})
    with pytest.raises(SpecificationError, match=r"latent_prior\(\)"):
        _model().prior(param="var", dist=BetaPrior(2, 2))
    with pytest.raises(SpecificationError, match="Unsupported prior"):
        _model().prior(param="a", dist=COV)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "latent",
    [EmpiricalHistogram(), DavidianCurve(2), NormalMixture(2)],
    ids=lambda d: type(d).__name__,
)
def test_other_latent_distributions(latent: Any) -> None:
    with pytest.raises(SpecificationError, match="other than Normal"):
        Model.uniform(TwoPL(), items=ITEMS).with_latent(latent).latent_prior(covariance=COV)


def test_models_out_of_scope() -> None:
    base = Model.uniform(TwoPL(), items=ITEMS)
    with pytest.raises(SpecificationError, match="latent regression"):
        base.with_latent_regression(["x"]).latent_prior(covariance=COV)
    with pytest.raises(SpecificationError, match="bifactor"):
        base.with_bifactor(specific={"s": ITEMS[:3]}).latent_prior(mean=MEAN)
    with pytest.raises(SpecificationError, match="exploratory"):
        base.with_exploratory_factors(2).latent_prior(mean=MEAN)
    df, group = _data()
    with pytest.raises(SpecificationError, match="priors"):
        dif_screen(_model(mean=MEAN), df, group=group)
    factors = (
        base.with_factors({"F": ITEMS[:3], "G": ITEMS[3:]})
        .with_groups(r=Normal.standard(), x=Normal.free())
        .equal_across_groups(items=ITEMS)
        .latent_prior(mean=MEAN)
    )
    for method in (MHRM(), SOMALA()):
        with pytest.raises(SpecificationError, match="prior"):
            fit(factors, df, group=group, method=method, key=jax.random.key(0))
    with pytest.raises(SpecificationError, match="Adaptive QMC"):
        fit(factors, df, group=group, quadrature=Quadrature.adaptive_qmc(256))


def test_table_errors() -> None:
    df, group = _data((100, 40, 40))
    model = (
        Model.uniform(TwoPL(), items=ITEMS)
        .with_groups(r=Normal.standard(), x=Normal.free(), z=Normal.free())
        .equal_across_groups(items=ITEMS)
    )
    table = model.parameter_table(df, group=group)
    is_var = (table["item"] == "__latent__") & (table["param"] == "var") & table["free"]
    is_mean = (table["item"] == "__latent__") & (table["param"] == "mean") & table["free"]
    rows = table.index[is_var]

    def edited(index: Any, prior: Any) -> pd.DataFrame:
        t = table.copy()
        for i in index:
            t.at[i, "prior"] = prior
        return t

    with pytest.raises(SpecificationError, match="latent variance must be"):
        fit(model, df, group=group, table=edited(rows, LogNormalPrior(0, 1)))
    with pytest.raises(SpecificationError, match="latent mean must be"):
        fit(model, df, group=group, table=edited(table.index[is_mean], COV))
    with pytest.raises(SpecificationError, match="Invalid prior"):
        fit(model, df, group=group, table=edited(table.index[table["param"] == "a"], COV))
    # Groups that share the variance have one prior on it.
    shared = edited(rows[:1], COV)
    shared.loc[rows, "free_id"] = int(shared.loc[rows[0], "free_id"])
    with pytest.raises(SpecificationError, match="conflicting priors"):
        fit(model, df, group=group, table=shared)
