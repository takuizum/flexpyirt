"""Robust Haebara linking, ``link(..., loss=)`` (DESIGN.md §47; VALIDATION.md V98).

Reference values come from ``validation/r/v98_robust_haebara_reference.R`` ->
``tests/reference/sirt/v98_robust_haebara.json``: the criterion of DESIGN.md §47.2 written from its
formula in base R and minimised with ``optim`` / ``nlminb`` (2PL, 3PL and graded common items,
some of which drifted), and ``sirt::linking.haebara`` with a weight on the source study.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from functools import cache
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from flexpyirt import (
    BAEM,
    GRM,
    FitResult,
    Model,
    ThreePL,
    TwoPL,
    fit,
    irt_equate,
    link,
    link_chain,
    screen_common_items,
)
from flexpyirt._linking import (
    LinkingFamily,
    LinkingProblem,
    LinkLoss,
    linking_criterion,
    linking_jacobians,
    linking_loss,
    linking_vcov,
    solve_linking,
)
from flexpyirt.errors import SpecificationError
from flexpyirt.linking import _check_loss
from tests._reference import SIRT_REFERENCE_DIR, check_reference_meta
from tests.test_m5_linking import _make_fixed_fit

REFERENCE_FILE = SIRT_REFERENCE_DIR / "v98_robust_haebara.json"

# Both programs minimise the same criterion on the same grid from the same squared solution: the
# constants agree to the R reference's own optimisation accuracy (central-difference polish).
TOL_AB = 1e-8
TOL_CRIT_REL = 1e-10
# sirt estimates the common items jointly; the weight 1e4 on the source study leaves a gap of
# order 1e-5 to the pairwise link (DESIGN.md §47.8 (c)).
TOL_SIRT = 1e-4

_solve = jax.jit(solve_linking, static_argnames=("method", "symmetric", "loss"))
_jacobians = jax.jit(linking_jacobians, static_argnames=("method", "symmetric", "loss"))
_vcov = jax.jit(linking_vcov, static_argnames=("method", "symmetric", "loss"))


@cache
def _reference() -> dict[str, Any]:
    raw = dict(json.loads(REFERENCE_FILE.read_text()))
    check_reference_meta(raw["meta"])
    return raw


def _grid() -> tuple[np.ndarray, np.ndarray]:
    ref = _reference()
    return np.asarray(ref["nodes"], dtype=float), np.asarray(ref["weights"], dtype=float)


def _item_model(case: dict[str, Any]) -> Any:
    return {"2PL": TwoPL(), "3PL": ThreePL(), "graded": GRM(n_categories=4)}[case["model"]]


def _params(case: dict[str, Any], side: str) -> dict[str, np.ndarray]:
    n_params = len(_item_model(case).kernel.param_names)
    return {
        item: np.asarray(values, dtype=float)[:n_params]
        for item, values in zip(case["items"], case[side], strict=True)
    }


@cache
def _fixed_fits(name: str) -> tuple[FitResult, FitResult]:
    """``(source, target)`` fits with every parameter fixed at the reference's values."""
    case = _reference()["cases"][name]
    model = Model.from_items({item: _item_model(case) for item in case["items"]})
    source = _make_fixed_fit(model, _params(case, "source"), seed=2)
    target = _make_fixed_fit(model, _params(case, "target"), seed=1)
    return source, target


def _loss_kwargs(result: dict[str, Any]) -> dict[str, Any]:
    if result["loss"] == "squared":
        return {}
    return {"loss": result["loss"], **result["loss_parameters"]}


def _link_fixed(name: str, *, symmetric: bool = False, **kwargs: Any) -> Any:
    source, target = _fixed_fits(name)
    nodes, weights = _grid()
    return link(
        source,
        target,
        method="haebara",
        symmetric=symmetric,
        nodes=nodes,
        weights=weights,
        **kwargs,
    )


def _problem(name: str) -> tuple[LinkingProblem, jax.Array, jax.Array]:
    """Kernel problem of a 2PL / 3PL / graded case with every common parameter free."""
    case = _reference()["cases"][name]
    kernel = _item_model(case).kernel
    src = np.stack(list(_params(case, "source").values()))
    tgt = np.stack(list(_params(case, "target").values()))
    index = np.arange(src.size, dtype=np.int32).reshape(src.shape)
    family = LinkingFamily(
        kernel=kernel,
        src_params=jnp.asarray(src, dtype=float),
        tgt_params=jnp.asarray(tgt, dtype=float),
        src_free_index=jnp.asarray(index),
        tgt_free_index=jnp.asarray(index),
    )
    nodes, weights = _grid()
    prob = LinkingProblem(
        families=(family,),
        tgt_nodes=jnp.asarray(nodes, dtype=float),
        tgt_weights=jnp.asarray(weights, dtype=float),
        src_nodes=jnp.asarray(nodes, dtype=float),
        src_weights=jnp.asarray(weights, dtype=float),
    )
    return prob, jnp.asarray(src.ravel(), dtype=float), jnp.asarray(tgt.ravel(), dtype=float)


def _loss_vector(loss: str, params: dict[str, float]) -> jax.Array | None:
    if loss == "power":
        return jnp.asarray([params["power"], params["smoothing"]], dtype=float)
    if loss == "pseudo_huber":
        return jnp.asarray([params["huber_scale"], 0.0], dtype=float)
    return None


# ---- The loss and its reductions ----------------------------------------------------------------


def test_linking_loss_matches_formulas() -> None:
    d = np.linspace(-0.6, 0.6, 25)
    dj = jnp.asarray(d)
    np.testing.assert_allclose(linking_loss(dj, "squared", None), d**2, rtol=0, atol=0)
    for power, eps in ((1.0, 1e-3), (0.5, 1e-4), (2.0, 1e-2)):
        got = linking_loss(dj, "power", jnp.asarray([power, eps]))
        np.testing.assert_allclose(got, (d**2 + eps) ** (power / 2), rtol=1e-14)
    for delta in (0.01, 0.05, 1.0):
        got = linking_loss(dj, "pseudo_huber", jnp.asarray([delta, 0.0]))
        want = 2 * delta**2 * (np.sqrt(1 + (d / delta) ** 2) - 1)
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-16)
        # 2 delta times the power loss with p = 1, eps = delta^2, minus a constant (§47.7).
        power_one = (d**2 + delta**2) ** 0.5
        np.testing.assert_allclose(
            got, 2 * delta * power_one - 2 * delta**2, rtol=1e-10, atol=1e-15
        )
    # No cancellation for a large scale: the squared loss in the limit.
    big = linking_loss(dj, "pseudo_huber", jnp.asarray([1e8, 0.0]))
    np.testing.assert_allclose(big, d**2, rtol=1e-14)


@pytest.mark.parametrize("symmetric", [False, True])
def test_robust_losses_reduce_to_squared(symmetric: bool) -> None:
    squared = _link_fixed("v98_2pl", symmetric=symmetric)
    power_two = _link_fixed("v98_2pl", symmetric=symmetric, loss="power", power=2.0)
    huber_big = _link_fixed("v98_2pl", symmetric=symmetric, loss="pseudo_huber", huber_scale=1e3)
    for robust in (power_two, huber_big):
        assert robust.converged
        assert abs(robust.A - squared.A) < 1e-8
        assert abs(robust.B - squared.B) < 1e-8


def test_pseudo_huber_is_power_one_with_squared_scale() -> None:
    delta = 0.05
    huber = _link_fixed("v98_2pl", loss="pseudo_huber", huber_scale=delta)
    power = _link_fixed("v98_2pl", loss="power", power=1.0, smoothing=delta**2)
    assert abs(huber.A - power.A) < 1e-9
    assert abs(huber.B - power.B) < 1e-9


def _label_loss(label: str) -> tuple[LinkLoss, dict[str, float]]:
    """Loss of a criterion label of the R script (``power_p1_eps1e-3``, ``pseudo_huber_0.05``)."""
    if label == "squared":
        return "squared", {}
    if label.startswith("power_p"):
        power, smoothing = label.removeprefix("power_p").split("_eps")
        return "power", {"power": float(power), "smoothing": float(smoothing)}
    return "pseudo_huber", {"huber_scale": float(label.removeprefix("pseudo_huber_"))}


@pytest.mark.slow
def test_criterion_at_fixed_constants_matches_r() -> None:
    for name, case in _reference()["cases"].items():
        prob, eta_s, eta_t = _problem(name)
        for point in case["at_fixed"]:
            ab = jnp.asarray([point["A"], point["B"]], dtype=float)
            for label, want in point["symmetric_criteria"].items():
                loss, params = _label_loss(label)
                got = float(
                    linking_criterion(
                        ab,
                        eta_s,
                        eta_t,
                        prob,
                        method="haebara",
                        symmetric=True,
                        loss=loss,
                        loss_params=_loss_vector(loss, params),
                    )
                )
                assert got == pytest.approx(want, rel=1e-12), (name, label)


# ---- Options, errors and the result --------------------------------------------------------------


def test_robust_loss_needs_haebara() -> None:
    source, target = _fixed_fits("v98_2pl")
    with pytest.raises(SpecificationError, match="method='haebara'"):
        link(source, target, loss="power")
    with pytest.raises(SpecificationError, match="method='haebara'"):
        link(source, target, method="stocking_lord", loss="pseudo_huber")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"loss": "huber"}, "Unknown loss"),
        ({"loss": "power", "power": 0.0}, "power must be in"),
        ({"loss": "power", "power": 2.5}, "power must be in"),
        ({"loss": "power", "smoothing": 0.0}, "smoothing must be positive"),
        ({"loss": "pseudo_huber", "huber_scale": -1.0}, "huber_scale must be positive"),
        ({"loss": "power", "huber_scale": 0.2}, "used only by loss='pseudo_huber'"),
        ({"loss": "pseudo_huber", "power": 0.5}, "used only by loss='power'"),
        ({"smoothing": 1e-4}, "used only by loss='power'"),
        ({"loss": "power", "power": math.nan}, "finite number"),
        ({"loss": "power", "smoothing": True}, "finite number"),
    ],
)
def test_loss_arguments_are_checked(kwargs: dict[str, Any], match: str) -> None:
    source, target = _fixed_fits("v98_2pl")
    with pytest.raises(SpecificationError, match=match):
        link(source, target, method="haebara", **kwargs)


def test_robust_loss_is_unidimensional_only() -> None:
    values = {"power": 1.0, "smoothing": 1e-3, "huber_scale": 0.03}
    with pytest.raises(SpecificationError, match="unidimensional"):
        _check_loss("power", method="haebara", n_factors=2, values=values)
    assert _check_loss("squared", method="stocking_lord", n_factors=2, values=values) == {}


def test_result_records_the_loss() -> None:
    squared = _link_fixed("v98_2pl")
    assert squared.loss == "squared"
    assert squared.loss_parameters == {}
    robust = _link_fixed("v98_2pl", loss="power", power=0.5, smoothing=1e-4)
    assert robust.loss == "power"
    assert robust.loss_parameters == {"power": 0.5, "smoothing": 1e-4}
    assert "power loss (power=0.5, smoothing=0.0001)" in str(robust)
    assert "power loss" in robust.summary()
    assert "power loss" in robust._repr_html_()
    huber = _link_fixed("v98_2pl", loss="pseudo_huber")
    assert huber.loss_parameters == {"huber_scale": 0.03}
    chain = link_chain([robust, robust.inverse()])
    assert chain.loss == "power"
    assert pytest.approx(1.0, abs=1e-12) == chain.A


def test_squared_default_is_unchanged() -> None:
    explicit = _link_fixed("v98_graded", loss="squared")
    default = _link_fixed("v98_graded")
    assert explicit.A == default.A
    assert explicit.B == default.B
    assert explicit.criterion == default.criterion


# ---- Standard errors on fitted forms -------------------------------------------------------------


def _simulate_form(
    a: np.ndarray, d: np.ndarray, *, n_obs: int, mean: float, sd: float, seed: int
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    theta = rng.normal(mean, sd, n_obs)
    prob = 1.0 / (1.0 + np.exp(-(theta[:, None] * a[None, :] + d[None, :])))
    responses = (rng.random(prob.shape) < prob).astype(int)
    return pd.DataFrame(responses, columns=[f"i{j:02d}" for j in range(a.size)])


@cache
def _fitted_forms() -> tuple[FitResult, FitResult]:
    """Two 2PL forms on scales related by A = 1.2, B = 0.4, with two drifted items."""
    rng = np.random.default_rng(98)
    n_items = 12
    a = np.exp(rng.normal(0.0, 0.3, n_items))
    b = rng.normal(0.0, 1.0, n_items)
    b_src = (b - 0.4) / 1.2
    b_src[:2] += np.array([0.8, -0.8])
    a_src = 1.2 * a
    target = _simulate_form(a, -a * b, n_obs=2000, mean=0.0, sd=1.0, seed=1)
    source = _simulate_form(a_src, -a_src * b_src, n_obs=2000, mean=0.0, sd=1.0, seed=2)
    model = Model.from_items({name: TwoPL() for name in target.columns})
    method = BAEM(tol=1e-8)
    return fit(model, source, method=method), fit(model, target, method=method)


@pytest.mark.slow
def test_standard_errors_flow_to_inverse_and_equating() -> None:
    source, target = _fitted_forms()
    robust = link(source, target, method="haebara", loss="power")
    huber = link(source, target, method="haebara", loss="pseudo_huber", huber_scale=1e-3**0.5)
    assert robust.converged
    assert robust.vcov is not None
    assert np.isfinite(robust.A_se) and robust.A_se > 0
    assert np.isfinite(robust.B_se) and robust.B_se > 0
    # The same estimator: the same standard errors (DESIGN.md §47.7).
    assert huber.vcov is not None
    np.testing.assert_allclose(huber.vcov, robust.vcov, rtol=1e-6)
    inverse = robust.inverse()
    assert inverse.A_se == pytest.approx(robust.A_se / robust.A**2, rel=1e-6)
    table = irt_equate(source, target, link=robust, se=True).table
    assert np.all(np.isfinite(table["equated_se"].to_numpy()[1:-1]))


# ---- Comparisons with the references (nightly) ---------------------------------------------------


def _reference_ids() -> list[tuple[str, str]]:
    return [(name, key) for name, case in _reference()["cases"].items() for key in case["results"]]


@pytest.mark.slow
@pytest.mark.parametrize(("name", "key"), _reference_ids(), ids=lambda x: str(x))
def test_matches_r_reference(name: str, key: str) -> None:
    result = _reference()["cases"][name]["results"][key]
    linked = _link_fixed(name, symmetric=result["symmetric"], **_loss_kwargs(result))
    assert linked.converged
    assert pytest.approx(result["A"], abs=TOL_AB) == linked.A
    assert pytest.approx(result["B"], abs=TOL_AB) == linked.B
    assert linked.criterion == pytest.approx(result["criterion"], rel=TOL_CRIT_REL)


@pytest.mark.slow
@pytest.mark.parametrize(
    "label", ["L2", "power_p1_eps1e-3", "power_p1_eps1e-4", "power_p0.5_eps1e-3"]
)
def test_matches_sirt_with_weighted_source(label: str) -> None:
    run = _reference()["sirt"][label]
    kwargs: dict[str, Any] = {}
    if run["dist"] == "Lp":
        kwargs = {"loss": "power", "power": run["power"], "smoothing": run["smoothing"]}
    linked = _link_fixed("v98_2pl", **kwargs)
    assert pytest.approx(run["A"], abs=TOL_SIRT) == linked.A
    assert pytest.approx(run["B"], abs=TOL_SIRT) == linked.B


@pytest.mark.slow
@pytest.mark.parametrize(
    ("loss", "params"),
    [
        ("squared", {}),
        ("power", {"power": 1.0, "smoothing": 1e-2}),
        ("power", {"power": 1.0, "smoothing": 1e-3}),
        ("power", {"power": 0.5, "smoothing": 1e-3}),
        ("pseudo_huber", {"huber_scale": 0.03}),
        ("pseudo_huber", {"huber_scale": 0.05}),
    ],
)
def test_standard_errors_against_finite_differences_and_monte_carlo(
    loss: LinkLoss, params: dict[str, float]
) -> None:
    """Delta-method Jacobians and covariance of the smoothed estimator (DESIGN.md §47.6)."""
    prob, eta_s, eta_t = _problem("v98_2pl")
    loss_params = _loss_vector(loss, params)
    kw: dict[str, Any] = {"method": "haebara", "symmetric": False, "loss": loss}
    start = _solve(prob, eta_s, eta_t, jnp.asarray([1.0, 0.0]), method="haebara", symmetric=False)
    ab, _, _, _, converged = _solve(prob, eta_s, eta_t, start[0], loss_params=loss_params, **kw)
    assert bool(converged)
    j_s, j_t, is_pd = _jacobians(ab, eta_s, eta_t, prob, loss_params=loss_params, **kw)
    assert bool(is_pd)
    step = 1e-6

    def solve_at(es: jax.Array, et: jax.Array) -> jax.Array:
        out = _solve(prob, es, et, ab, loss_params=loss_params, tol=1e-13, **kw)
        solution: jax.Array = out[0]
        return solution

    for jac, side in ((j_s, 0), (j_t, 1)):
        columns = []
        for k in range(eta_s.size):
            e = jnp.zeros(eta_s.size).at[k].set(step)
            plus = solve_at(eta_s + e, eta_t) if side == 0 else solve_at(eta_s, eta_t + e)
            minus = solve_at(eta_s - e, eta_t) if side == 0 else solve_at(eta_s, eta_t - e)
            columns.append((plus - minus) / (2 * step))
        numeric = np.stack(columns, axis=1)
        np.testing.assert_allclose(jac, numeric, atol=1e-6 * float(np.max(np.abs(numeric))))

    sd = 0.03
    cov = sd**2 * jnp.eye(eta_s.size)
    vcov, valid = _vcov(ab, eta_s, eta_t, cov, cov, prob, loss_params=loss_params, **kw)
    assert bool(valid)
    rng = np.random.default_rng(1)
    n_draws = 2000
    draws_s = eta_s + sd * rng.standard_normal((n_draws, eta_s.size))
    draws_t = eta_t + sd * rng.standard_normal((n_draws, eta_t.size))
    links = np.asarray(jax.vmap(solve_at)(jnp.asarray(draws_s), jnp.asarray(draws_t)))
    se_mc = links.std(axis=0, ddof=1)
    se_delta = np.sqrt(np.diag(np.asarray(vcov)))
    # The Monte Carlo SE of an SE is about 1.6% here; the delta method is first order, and the
    # smaller the smoothing the further the estimator is from linear in the item parameters.
    np.testing.assert_allclose(se_mc, se_delta, rtol=0.06)


@pytest.mark.slow
def test_robust_links_recover_constants_under_drift() -> None:
    """Beyond agreement (DESIGN.md §47.8 (e)): drifting anchors move the squared link more."""
    prob, _, _ = _problem("v98_2pl")
    kernel = prob.families[0].kernel
    n_items, n_reps = 20, 200
    rng = np.random.default_rng(7)
    index = jnp.asarray(np.arange(2 * n_items, dtype=np.int32).reshape(n_items, 2))
    stages = [jnp.asarray([1.0, s]) for s in np.geomspace(1e-1, 1e-3, 5)]

    def one(src: jax.Array, tgt: jax.Array) -> jax.Array:
        family = LinkingFamily(kernel, src, tgt, index, index)
        problem = LinkingProblem(
            (family,), prob.tgt_nodes, prob.tgt_weights, prob.src_nodes, prob.src_weights
        )
        ab, *_ = solve_linking(
            problem,
            src.ravel(),
            tgt.ravel(),
            jnp.asarray([1.0, 0.0]),
            method="haebara",
            symmetric=False,
        )
        squared = ab
        for stage in stages:
            ab, *_ = solve_linking(
                problem,
                src.ravel(),
                tgt.ravel(),
                ab,
                method="haebara",
                symmetric=False,
                loss="power",
                loss_params=stage,
            )
        return jnp.stack([squared, ab])

    srcs, tgts = [], []
    for _ in range(n_reps):
        a_t = np.exp(rng.normal(0, 0.3, n_items))
        b_t = rng.normal(0, 1, n_items)
        a_s = 1.2 * a_t * np.exp(rng.normal(0, 0.05, n_items))
        b_s = (b_t - 0.4) / 1.2 + rng.normal(0, 0.05, n_items)
        b_s[:4] += rng.choice([-1.0, 1.0], 4) * rng.uniform(0.5, 1.0, 4)
        srcs.append(np.stack([a_s, -a_s * b_s], 1))
        tgts.append(np.stack([a_t, -a_t * b_t], 1))
    out = np.asarray(
        jax.jit(jax.vmap(one))(jnp.asarray(np.stack(srcs)), jnp.asarray(np.stack(tgts)))
    )
    rmse = np.sqrt(np.mean((out - np.array([1.2, 0.4])) ** 2, axis=0))  # (method, constant)
    assert np.all(rmse[1] < 0.6 * rmse[0]), rmse


@pytest.mark.slow
def test_robust_links_and_screening_under_one_sided_drift() -> None:
    """V98e with the public functions: 6 of 20 common items became harder (DESIGN.md §47.8 (e)).

    The full comparison is ``validation/simulation/robust_linking/drift.py``; here 5 replications
    of the condition in which the order of the methods is clearest.
    """
    n_items, n_drift, n_reps = 20, 6, 5
    items = [f"i{j:02d}" for j in range(n_items)]
    model = Model.uniform(TwoPL(), items=items)
    rng = np.random.default_rng(2026)
    data = pd.DataFrame(rng.integers(0, 2, (200, n_items)), columns=items)
    template = fit(model, data, se=None, method=BAEM(max_iter=200), progress=False)

    def form(a: np.ndarray, b: np.ndarray) -> FitResult:
        eta, table = np.array(template._eta), template.parameters.copy()
        for j, item in enumerate(items):
            for param, value in (("a", a[j]), ("d", -a[j] * b[j])):
                row = (table["item"] == item) & (table["param"] == param)
                eta[int(table.loc[row, "free_id"].iloc[0])] = value
                table.loc[row, "estimate"] = value
        return replace(template, _eta=eta, parameters=table)

    errors: dict[str, list[float]] = {}
    for _ in range(n_reps):
        a, b = np.exp(rng.normal(0, 0.3, n_items)), rng.normal(0, 1, n_items)
        z = rng.normal(0, 0.05, (4, n_items))
        b_src = (b - 0.4) / 1.2 + z[1]
        b_src[:n_drift] += rng.uniform(0.5, 1.0, n_drift)
        source, target = form(1.2 * a * np.exp(z[0]), b_src), form(a * np.exp(z[2]), b + z[3])
        links = {
            "squared": link(source, target, method="haebara"),
            "0.03": link(source, target, method="haebara", loss="pseudo_huber"),
            "0.01": link(source, target, method="haebara", loss="pseudo_huber", huber_scale=0.01),
        }
        for statistic in ("robust_z", "displacement"):
            links[statistic] = screen_common_items(
                source, target, method="haebara", statistic=statistic, progress=False
            ).link
        for name, result in links.items():
            errors.setdefault(name, []).append((result.A - 1.2) ** 2 + (result.B - 0.4) ** 2)
    rmse = {name: math.sqrt(float(np.mean(values))) for name, values in errors.items()}
    assert rmse["displacement"] < 0.6 * rmse["0.01"] < 0.6 * rmse["0.03"], rmse
    assert rmse["0.03"] < 0.6 * rmse["squared"], rmse
    # Robust z takes the majority's median as the reference: with 30% of the items moved the same
    # way it does not flag them all.
    assert rmse["robust_z"] > rmse["0.03"], rmse
