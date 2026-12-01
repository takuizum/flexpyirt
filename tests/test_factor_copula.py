"""Factor copula item model (DESIGN.md §40.8). FactorCopula comparison: V69."""

from __future__ import annotations

import json
from functools import cache

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.special import ndtri

from flexpyirt import BAEM, FitResult, Model, TwoPL, fit
from flexpyirt.errors import SpecificationError
from flexpyirt.factor_copula import FactorCopula, FactorCopulaKernel, LinkCopula, conditional_cdf
from flexpyirt.items import check_item_model
from tests._reference import REFERENCE_DIR, check_reference_meta

LINKS: list[tuple[LinkCopula, list[float]]] = [
    ("normal", [-0.999, -0.4, 0.1, 0.7, 0.999]),
    ("frank", [1e-4, 0.5, 5.0, 50.0]),
    ("gumbel", [1.0, 1.5, 4.0, 50.0]),
    ("survival_gumbel", [1.0, 1.5, 4.0, 50.0]),
]
CASES = [(link, delta) for link, deltas in LINKS for delta in deltas]
IDS = [f"{link}-{delta:g}" for link, delta in CASES]
TAU = [-1.0, 0.2, 1.5]


def _copula(link: str, u: np.ndarray, v: np.ndarray, delta: float) -> np.ndarray:
    """Bivariate copula values from the textbook formulas (Nelsen, 2006; Joe, 2014)."""
    if link == "frank":
        return np.asarray(
            -np.log1p(np.expm1(-delta * u) * np.expm1(-delta * v) / np.expm1(-delta)) / delta
        )

    def gumbel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.asarray(np.exp(-(((-np.log(a)) ** delta + (-np.log(b)) ** delta) ** (1 / delta))))

    if link == "gumbel":
        return gumbel(u, v)
    return np.asarray(u + v - 1 + gumbel(1 - u, 1 - v))


@pytest.mark.parametrize(
    ("link", "delta"),
    [("frank", 0.01), ("frank", 4.0), ("gumbel", 1.0), ("gumbel", 2.5), ("survival_gumbel", 2.5)],
)
def test_conditional_is_the_derivative_of_the_copula(link: LinkCopula, delta: float) -> None:
    u = np.array([0.05, 0.3, 0.7, 0.95])
    v = np.array([0.02, 0.4, 0.9])
    step = 1e-6
    upper = _copula(link, u[None, :], v[:, None] + step, delta)
    lower = _copula(link, u[None, :], v[:, None] - step, delta)
    got = conditional_cdf(link, jnp.asarray(u), jnp.asarray(v), jnp.asarray(delta))
    np.testing.assert_allclose(got, (upper - lower) / (2 * step), atol=1e-8)


@pytest.mark.parametrize(("link", "delta"), CASES, ids=IDS)
def test_probabilities_sum_to_one_and_keep_the_margins(link: LinkCopula, delta: float) -> None:
    r""":math:`\int C_{1|2}(a\mid v)\,\mathrm dv=a`: the thresholds are the marginal quantiles."""
    kernel = FactorCopulaKernel(4, link)
    params = jnp.asarray([delta, *TAU])
    theta = np.linspace(-9.0, 9.0, 4001)
    weights = stats.norm.pdf(theta)
    weights /= weights.sum()
    log_prob = np.asarray(kernel.log_prob(jnp.asarray(theta)[:, None], params))
    assert np.all(np.isfinite(log_prob))
    np.testing.assert_allclose(np.exp(log_prob).sum(axis=1), 1.0, atol=1e-11)
    margins = np.diff(stats.norm.cdf([-np.inf, *TAU, np.inf]))
    np.testing.assert_allclose(np.exp(log_prob).T @ weights, margins, atol=1e-10)
    jacobian = jax.jacfwd(lambda p: kernel.log_prob(jnp.asarray(theta)[::100, None], p))(params)
    assert np.all(np.isfinite(jacobian))


def test_normal_link_is_the_normal_ogive_graded_model() -> None:
    rho = 0.6
    theta = np.linspace(-6.0, 6.0, 61)
    kernel = FactorCopulaKernel(4, "normal")
    got = np.exp(np.asarray(kernel.log_prob(jnp.asarray(theta)[:, None], jnp.asarray([rho, *TAU]))))
    cumulative = stats.norm.cdf((np.array(TAU) - rho * theta[:, None]) / np.sqrt(1 - rho**2))
    want = np.diff(np.column_stack([np.zeros(61), cumulative, np.ones(61)]), axis=1)
    np.testing.assert_allclose(got, want, atol=1e-13)
    # A larger theta moves mass to the higher categories.
    assert np.all(np.diff(got @ np.arange(4)) > 0)


@pytest.mark.parametrize("link", ["frank", "gumbel", "survival_gumbel"])
def test_independence_at_the_lower_bound(link: LinkCopula) -> None:
    delta = 1e-4 if link == "frank" else 1.0
    kernel = FactorCopulaKernel(3, link)
    theta = jnp.linspace(-4.0, 4.0, 9)[:, None]
    got = np.exp(np.asarray(kernel.log_prob(theta, jnp.asarray([delta, -0.5, 0.8]))))
    margins = np.diff(stats.norm.cdf([-np.inf, -0.5, 0.8, np.inf]))
    np.testing.assert_allclose(got, np.tile(margins, (9, 1)), atol=1e-4)


def test_tail_dependence_of_the_gumbel_links() -> None:
    """Gumbel ties the top category to theta more closely than the bottom one; survival reverses."""
    theta = jnp.asarray([[-2.5], [2.5]])
    params = jnp.asarray([3.0, -1.0, 1.0])
    upper = np.exp(np.asarray(FactorCopulaKernel(3, "gumbel").log_prob(theta, params)))
    lower = np.exp(np.asarray(FactorCopulaKernel(3, "survival_gumbel").log_prob(theta, params)))
    assert upper[1, 2] > upper[0, 0]
    assert lower[0, 0] > lower[1, 2]
    np.testing.assert_allclose(upper[1, 2], lower[0, 0], rtol=1e-10)


@pytest.mark.parametrize("delta", [1.0, 1.5, 4.0, 10.0, 50.0])
def test_gumbel_conditional_keeps_small_probabilities(delta: float) -> None:
    """Both tails on the log scale against 1000-digit arithmetic, far below 1e-10."""
    from decimal import Decimal, getcontext

    from flexpyirt.factor_copula import _gumbel_log_conditional
    from flexpyirt.items import _log1mexp

    getcontext().prec = 1000
    pairs = [
        ("0.5", "0.5"),
        ("0.9999", "1e-3"),
        ("0.84", "0.0228"),
        ("1e-6", "0.999"),
        ("0.9986", "3e-5"),
        ("0.3", "0.999999"),
    ]
    d = Decimal(delta)
    for u_text, v_text in pairs:
        u, v = Decimal(u_text), Decimal(v_text)
        x, y = -u.ln(), -v.ln()
        total = (d * x.ln()).exp() + (d * y.ln()).exp()
        log_lower = -(total.ln() / d).exp() + (1 / d - 1) * total.ln() + (d - 1) * y.ln() + y
        log_upper = (1 - log_lower.exp()).ln()
        got = _gumbel_log_conditional(
            jnp.asarray(float(u.ln())), jnp.asarray(float(v.ln())), jnp.asarray(delta)
        )
        np.testing.assert_allclose(got, float(log_lower), rtol=1e-11, atol=1e-290)
        if float(log_upper) > -600.0:  # below that the value is at the 1e-300 floor
            np.testing.assert_allclose(_log1mexp(got), float(log_upper), rtol=1e-10)


def test_small_category_probabilities_of_the_gumbel_links() -> None:
    """Cells that the textbook formula floors (true log-probability -35.96, not -1381.55)."""
    theta = jnp.asarray([[-2.0]])
    got = FactorCopulaKernel(4, "gumbel").log_prob(theta, jnp.asarray([50.0, -1.0, 0.2, 1.5]))
    np.testing.assert_allclose(got[0], [-2.4e-16, -35.96, -96.73, -200.05], rtol=2e-4, atol=1e-12)
    mirrored = FactorCopulaKernel(4, "survival_gumbel").log_prob(
        -theta, jnp.asarray([50.0, -1.5, -0.2, 1.0])
    )
    np.testing.assert_allclose(mirrored[0][::-1], got[0], rtol=1e-9, atol=1e-12)


def test_disordered_thresholds_give_nan() -> None:
    kernel = FactorCopulaKernel(3, "frank")
    theta = jnp.linspace(-2.0, 2.0, 5)[:, None]
    assert bool(jnp.all(jnp.isnan(kernel.log_prob(theta, jnp.asarray([2.0, 0.5, -0.5])))))


def test_contract_and_specification_errors() -> None:
    for link, _ in LINKS:
        model = FactorCopula(4, link)
        check_item_model("item", model)
        kernel = model.kernel
        assert kernel.param_names == ("delta", "tau1", "tau2", "tau3")
        assert kernel.slope_params == ("delta",)
        assert kernel.intercept_params == ("tau1", "tau2", "tau3")
        lower, upper = model.bounds()
        rng = np.random.default_rng(0)
        item = rng.integers(0, 4, 300).astype(float)
        start = model.start_values(item, item + rng.normal(size=300))
        assert lower[0] < start[0] < upper[0]
        assert np.all(np.diff(start[1:]) > 0)
        # A reverse-keyed item, an uninformative one and a category nobody chose.
        for other in (-item, np.zeros(300), np.where(item == 2, 3.0, item)):
            again = model.start_values(other, item + rng.normal(size=300))
            assert lower[0] < again[0] < upper[0]
            assert np.all(np.diff(again[1:]) > 0)
    with pytest.raises(SpecificationError, match="at least 2 categories"):
        FactorCopula(1)
    with pytest.raises(SpecificationError, match="Unknown link"):
        FactorCopula(3, "clayton")  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="one factor"):
        FactorCopula(2).kernel.with_factors(2)


@cache
def _reference() -> dict[str, object]:
    ref: dict[str, object] = json.loads((REFERENCE_DIR / "v69_factor_copula.json").read_text())
    return ref


R_LINKS: dict[str, LinkCopula] = {
    "bvn": "normal",
    "frk": "frank",
    "gum": "gumbel",
    "rgum": "survival_gumbel",
}


def _case(name: str) -> tuple[Model, pd.DataFrame, dict[str, object]]:
    ref = _reference()
    cases = ref["cases"]
    responses = ref["responses"]
    assert isinstance(cases, dict) and isinstance(responses, dict)
    case = cases[name]
    y = np.asarray(responses[case["data"]], dtype=float)
    items = [f"i{j}" for j in range(y.shape[1])]
    n_categories = int(y.max()) + 1
    spec = Model.from_items(
        {
            item: FactorCopula(n_categories, R_LINKS[copula])
            for item, copula in zip(items, case["copulas"], strict=True)
        }
    )
    return spec, pd.DataFrame(y, columns=items), case


@cache
def _joint_fit(name: str) -> FitResult:
    spec, data, _ = _case(name)
    return fit(spec, data, method=BAEM(tol=1e-9, max_iter=5000))


@pytest.mark.slow
@pytest.mark.parametrize(
    "name",
    ["k4_bvn", "k4_frk", "k4_gum", "k4_rgum", "k4_mixed", "k2_bvn", "k2_frk", "k2_gum", "k2_rgum"],
)
def test_two_stage_fit_matches_factorcopula(name: str) -> None:
    """V69: ``mle1factor()`` with the cutpoints fixed at the sample proportions, same grid."""
    meta = _reference()["meta"]
    assert isinstance(meta, dict)
    check_reference_meta(meta)
    spec, data, case = _case(name)
    cutpoints = np.asarray(case["cutpoints"], dtype=float).reshape(-1, data.shape[1])
    table = spec.parameter_table(data)
    for j, item in enumerate(data.columns):
        for k in range(cutpoints.shape[0]):
            row = (table["item"] == item) & (table["param"] == f"tau{k + 1}")
            table.loc[row, ["value", "free", "free_id"]] = [
                float(ndtri(cutpoints[k, j])),
                False,
                -1,
            ]
    free = table["free"].to_numpy()
    table.loc[free, "free_id"] = np.arange(int(free.sum()))
    res = fit(spec, data, table=table, method=BAEM(tol=1e-10, max_iter=5000))
    assert res.converged
    # nlm() stops a little before the maximum: flexpyirt is never below it.
    assert -1e-9 < res.loglik - float(case["loglik"]) < 1e-6  # type: ignore[arg-type]
    delta = res.parameters.loc[res.parameters["param"] == "delta", "estimate"]
    np.testing.assert_allclose(delta, np.asarray(case["cpar"], dtype=float), atol=2e-4)
    joint = _joint_fit(name)
    assert joint.converged
    assert joint.loglik >= res.loglik - 1e-8


@pytest.mark.slow
def test_joint_fit_standard_errors_scores_and_json() -> None:
    res = _joint_fit("k4_mixed")
    spec, data, _ = _case("k4_mixed")
    hessian = fit(spec, data, method=BAEM(tol=1e-9, max_iter=5000), se="hessian")
    np.testing.assert_allclose(res.parameters["se"], hessian.parameters["se"], rtol=1e-5)
    assert np.all(res.parameters.loc[res.parameters["free"], "se"] > 0)
    scores = res.score(data, method="EAP")
    assert np.all(np.isfinite(scores[["theta", "se"]].to_numpy()))
    # The latent variable orders people as a logistic model's does.
    logistic = fit(Model.uniform(TwoPL(), items=data.columns), (data >= 2).astype(float))
    assert (
        np.corrcoef(scores["theta"], logistic.score((data >= 2).astype(float))["theta"])[0, 1] > 0.9
    )
    loaded = FitResult.from_json(res.to_json())
    pd.testing.assert_frame_equal(loaded.parameters, res.parameters)
    np.testing.assert_allclose(loaded.loglik, res.loglik)
