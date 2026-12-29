"""Factor copula item model (DESIGN.md §40.8). FactorCopula comparison: V72."""

from __future__ import annotations

import json
from functools import cache
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.special import ndtri

from flexpyirt import BAEM, FitResult, Model, TwoPL, fit, simulate_responses
from flexpyirt.copulas import Frank
from flexpyirt.errors import HeywoodWarning, SpecificationError
from flexpyirt.factor_copula import FactorCopula, FactorCopulaKernel, LinkCopula, conditional_cdf
from flexpyirt.items import check_item_model
from tests._reference import FACTORCOPULA_REFERENCE_DIR, REFERENCE_DIR, check_reference_meta

LINKS: list[tuple[LinkCopula, list[float]]] = [
    ("normal", [-0.999, -0.4, 0.1, 0.7, 0.999]),
    ("t", [-0.999, -0.4, 0.1, 0.7, 0.999]),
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


@pytest.mark.parametrize("nu", [1.0, 2.0, 3.5, 9.0])
@pytest.mark.parametrize("rho", [-0.8, 0.0, 0.5])
def test_t_conditional_is_the_textbook_formula(nu: float, rho: float) -> None:
    """:math:`T_{\\nu+1}((y-\\rho x)/\\sqrt{(\\nu+x^2)(1-\\rho^2)/(\\nu+1)})` in SciPy's terms."""
    u = np.array([1e-6, 0.05, 0.3, 0.5, 0.7, 0.95, 1 - 1e-6])
    v = np.array([1e-6, 0.02, 0.4, 0.5, 0.9, 1 - 1e-6])
    y = stats.t.ppf(u, nu)[None, :]
    x = stats.t.ppf(v, nu)[:, None]
    want = stats.t.cdf((y - rho * x) / np.sqrt((nu + x**2) * (1 - rho**2) / (nu + 1)), nu + 1)
    got = conditional_cdf("t", jnp.asarray(u), jnp.asarray(v), jnp.asarray(rho), nu)
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-14)


def test_t_conditional_integrates_to_the_copula_density() -> None:
    """:math:`\\partial C_{1|2}(u\\mid v)/\\partial u` is the density of the bivariate t copula."""
    nu, rho, step = 4.0, 0.6, 1e-4
    u = np.array([0.1, 0.5, 0.9])
    v = np.array([0.2, 0.7])
    dist = stats.multivariate_t([0.0, 0.0], [[1.0, rho], [rho, 1.0]], df=nu)
    uu, vv = np.meshgrid(u, v)
    x, y = stats.t.ppf(vv, nu), stats.t.ppf(uu, nu)
    density = dist.pdf(np.stack([y, x], axis=-1)) / (stats.t.pdf(x, nu) * stats.t.pdf(y, nu))
    upper = conditional_cdf("t", jnp.asarray(u + step), jnp.asarray(v), jnp.asarray(rho), nu)
    lower = conditional_cdf("t", jnp.asarray(u - step), jnp.asarray(v), jnp.asarray(rho), nu)
    np.testing.assert_allclose((upper - lower) / (2 * step), density, rtol=1e-6)


def test_t_link_tends_to_the_normal_link_for_large_nu() -> None:
    theta = jnp.linspace(-4.0, 4.0, 9)[:, None]
    params = jnp.asarray([0.6, -1.0, 0.2, 1.5])
    normal = FactorCopulaKernel(4, "normal").log_prob(theta, params)
    heavy = FactorCopulaKernel(4, "t", nu=1e8).log_prob(theta, params)
    np.testing.assert_allclose(heavy, normal, atol=1e-5)


@pytest.mark.parametrize("n_factors", [1, 2])
def test_t_link_derivatives_are_finite_at_the_symmetric_point(n_factors: int) -> None:
    """:math:`z=0` (a threshold at 0 and a node at 0) is where ``betainc`` alone gives NaN."""
    kernel = FactorCopulaKernel(3, "t", n_factors, 3.0)
    theta = jnp.asarray([[0.0] * n_factors, [0.5] * n_factors, [-2.0] * n_factors])
    params = jnp.asarray([*[0.4] * n_factors, 0.0, 1.0])

    def total(p: jnp.ndarray) -> jnp.ndarray:
        return jnp.sum(kernel.log_prob(theta, p)[:, :2])

    assert np.all(np.isfinite(jax.grad(total)(params)))
    assert np.all(np.isfinite(jax.hessian(total)(params)))
    step = 1e-4
    for i in range(len(params)):
        shift = jnp.zeros_like(params).at[i].set(step)
        numeric = (total(params + shift) - total(params - shift)) / (2 * step)
        np.testing.assert_allclose(jax.grad(total)(params)[i], numeric, rtol=1e-6, atol=1e-7)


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
    with pytest.raises(SpecificationError, match="one or two factors"):
        FactorCopula(2).kernel.with_factors(3)
    with pytest.raises(SpecificationError, match="nu must be"):
        FactorCopula(3, "t", nu=0.0)
    two = FactorCopula(4, "frank").kernel.with_factors(2)
    assert two.param_names == ("a1", "a2", "tau1", "tau2", "tau3")
    assert two.slope_params == ("a1", "a2")
    assert two.intercept_params == ("tau1", "tau2", "tau3")


@cache
def _reference() -> dict[str, object]:
    ref: dict[str, object] = json.loads((REFERENCE_DIR / "v72_factor_copula.json").read_text())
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
    """V72: ``mle1factor()`` with the cutpoints fixed at the sample proportions, same grid."""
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


# ---- two factors (Krupskii & Joe, 2013) --------------------------------------------------------

_NODES = np.linspace(-6.0, 6.0, 41)
_WEIGHTS = stats.norm.pdf(_NODES) / stats.norm.pdf(_NODES).sum()
_GRID = np.array([(a, b) for a in _NODES for b in _NODES])
_GRID_WEIGHTS = np.array([wa * wb for wa in _WEIGHTS for wb in _WEIGHTS])
TWO_FACTOR_CASES = [
    ("normal", (0.6, 0.5)),
    ("normal", (-0.4, 0.7)),
    ("t", (0.5, -0.6)),
    ("frank", (3.0, 2.0)),
    ("gumbel", (1.8, 1.4)),
    ("survival_gumbel", (2.2, 1.6)),
]


@pytest.mark.parametrize(("link", "deltas"), TWO_FACTOR_CASES)
def test_two_factor_probabilities_sum_to_one_and_keep_the_margins(
    link: LinkCopula, deltas: tuple[float, float]
) -> None:
    kernel = FactorCopulaKernel(4, link, 2, 4.0)
    log_prob = np.asarray(kernel.log_prob(jnp.asarray(_GRID), jnp.asarray([*deltas, *TAU])))
    assert np.all(np.isfinite(log_prob))
    np.testing.assert_allclose(np.exp(log_prob).sum(axis=1), 1.0, atol=1e-11)
    margins = np.diff(stats.norm.cdf([-np.inf, *TAU, np.inf]))
    np.testing.assert_allclose(np.exp(log_prob).T @ _GRID_WEIGHTS, margins, atol=1e-6)


def test_two_factor_normal_link_is_an_ordered_probit_model() -> None:
    """:math:`\\tau=\\rho_1\\theta_1+\\sqrt{1-\\rho_1^2}(\\rho_2\\theta_2+\\sqrt{1-\\rho_2^2}\\varepsilon)`."""
    rho1, rho2 = 0.6, -0.5
    kernel = FactorCopulaKernel(4, "normal", 2)
    got = np.exp(np.asarray(kernel.log_prob(jnp.asarray(_GRID), jnp.asarray([rho1, rho2, *TAU]))))
    load1 = rho1
    load2 = np.sqrt(1 - rho1**2) * rho2
    scale = np.sqrt(1 - load1**2 - load2**2)
    mean = load1 * _GRID[:, 0] + load2 * _GRID[:, 1]
    cumulative = stats.norm.cdf((np.array(TAU) - mean[:, None]) / scale)
    want = np.diff(np.column_stack([np.zeros(len(mean)), cumulative, np.ones(len(mean))]), axis=1)
    np.testing.assert_allclose(got, want, atol=1e-12)


def test_two_factor_normal_link_is_finite_for_strong_dependence() -> None:
    """A first-stage probability below 1e-308: the normal quantile is carried, not recomputed."""
    kernel = FactorCopulaKernel(4, "normal", 2)
    params = jnp.asarray([0.987, -0.876, *TAU])
    log_prob = kernel.log_prob(jnp.asarray(_GRID), params)
    assert np.all(np.isfinite(np.asarray(log_prob)))
    assert np.all(
        np.isfinite(
            np.asarray(jax.jacfwd(lambda p: kernel.log_prob(jnp.asarray(_GRID), p))(params))
        )
    )


@pytest.mark.parametrize("link", ["normal", "frank", "gumbel", "survival_gumbel"])
def test_two_factors_with_an_independent_second_stage_are_one_factor(link: LinkCopula) -> None:
    delta2 = 1e-4 if link == "frank" else (1.0 if "gumbel" in link else 0.0)
    delta1 = {"normal": 0.6, "t": 0.6, "frank": 3.0, "gumbel": 2.0, "survival_gumbel": 2.0}[link]
    one = FactorCopulaKernel(3, link, 1, 4.0)
    two = FactorCopulaKernel(3, link, 2, 4.0)
    nodes = jnp.asarray(_NODES[::4])
    got = two.log_prob(
        jnp.stack([nodes, nodes[::-1]], axis=1), jnp.asarray([delta1, delta2, -0.5, 0.8])
    )
    want = one.log_prob(nodes[:, None], jnp.asarray([delta1, -0.5, 0.8]))
    np.testing.assert_allclose(got, want, atol=1e-3 if link == "frank" else 1e-12)


@pytest.mark.parametrize("link", ["normal", "t", "gumbel"])
def test_two_factor_gradient_matches_finite_differences(link: LinkCopula) -> None:
    kernel = FactorCopulaKernel(3, link, 2, 3.0)
    deltas = {"normal": (0.5, 0.4), "t": (0.5, 0.4), "gumbel": (1.7, 1.3)}[link]
    theta = jnp.asarray(_GRID[::97])
    params = jnp.asarray([*deltas, -0.4, 0.9])

    def total(p: jnp.ndarray) -> jnp.ndarray:
        return jnp.sum(kernel.log_prob(theta, p) * jnp.arange(1, 4))

    grad = jax.grad(total)(params)
    for i in range(4):
        shift = jnp.zeros(4).at[i].set(1e-6)
        numeric = (total(params + shift) - total(params - shift)) / 2e-6
        np.testing.assert_allclose(grad[i], numeric, rtol=1e-5, atol=1e-7)


# ---- V96: two factors and the t link against FactorCopula --------------------------------------


@cache
def _reference_v96() -> dict[str, Any]:
    path = FACTORCOPULA_REFERENCE_DIR / "v96_factor_copula_two_factors.json"
    ref: dict[str, Any] = json.loads(path.read_text())
    return ref


def _v96_link(copula: str) -> tuple[LinkCopula, float]:
    if copula.startswith("bvt"):
        return "t", float(copula[3:])
    return R_LINKS[copula], 5.0


def _v96_case(name: str) -> tuple[Model, pd.DataFrame, dict[str, Any]]:
    ref = _reference_v96()
    case = ref["cases"][name]
    y = np.asarray(ref["responses"][case["data"]], dtype=float)
    items = [f"i{j}" for j in range(y.shape[1])]
    n_categories = int(y.max()) + 1
    spec = Model.from_items(
        {
            item: FactorCopula(n_categories, *(_v96_link(copula)[:1]), nu=_v96_link(copula)[1])
            for item, copula in zip(items, case["copulas"], strict=True)
        }
    )
    if case["n_factors"] == 2:
        spec = spec.with_factors({"f1": items, "f2": items}, correlated=False)
    return spec, pd.DataFrame(y, columns=items), case


V96_CASES = [
    "f1_k4_bvt1",
    "f1_k4_bvt3",
    "f1_k4_bvt5",
    "f1_k4_bvt9",
    "f1_k2_bvt3",
    "f1_k2_bvt9",
    "f2_k4_bvn",
    "f2_k4_bvt3",
    "f2_k4_frk",
    "f2_k4_gum",
    "f2_k4_rgum",
    "f2_k2_bvn",
    "f2_k2_gum",
]
# "f2_k2_bvt3" is left out: FactorCopula's optimum has a correlation of exactly 1 (a boundary the
# logistic link of ``nlm()`` reaches and the bound of 0.999 here does not).
V96_MAX_ITER = 3000
V96_TOL = 1e-10
# Measured (VALIDATION.md V96); the survival Gumbel likelihood is flat towards delta = 1.
V96_LOGLIK_ABOVE = {"f2_k4_rgum": 2e-3}
V96_DELTA_ATOL = {"f2_k4_rgum": 2e-2}


@pytest.mark.slow
@pytest.mark.parametrize("name", V96_CASES)
def test_two_factors_and_t_link_match_factorcopula(name: str) -> None:
    """V96: ``mle1factor()`` / ``mle2factor()``, cutpoints fixed at the sample proportions."""
    meta = _reference_v96()["meta"]
    check_reference_meta(meta)
    spec, data, case = _v96_case(name)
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
    # Start at FactorCopula's estimates. The two-factor likelihood has several maxima for data of
    # this size (the stages are not exchangeable, a weak second factor is weakly identified), so
    # a start of our own may end elsewhere; the check is that the two programs have the same
    # likelihood and the same stationary point.
    names = ("delta",) if case["n_factors"] == 1 else ("a1", "a2")
    for param, key in zip(names, ("cpar1", "cpar2"), strict=False):
        for j, item in enumerate(data.columns):
            row = (table["item"] == item) & (table["param"] == param)
            lower, upper = table.loc[row, ["lower", "upper"]].iloc[0]
            table.loc[row, "value"] = float(np.clip(case[key][j], lower + 1e-6, upper - 1e-6))
    free = table["free"].to_numpy()
    table.loc[free, "free_id"] = np.arange(int(free.sum()))
    res = fit(spec, data, table=table, method=BAEM(tol=V96_TOL, max_iter=V96_MAX_ITER))
    assert res.converged
    # nlm() stops a little before the maximum: flexpyirt is never below it.
    diff = res.loglik - float(case["loglik"])
    assert -1e-6 < diff < V96_LOGLIK_ABOVE.get(name, 1e-5)
    for param, key in zip(names, ("cpar1", "cpar2"), strict=False):
        got = res.parameters.loc[res.parameters["param"] == param, "estimate"]
        np.testing.assert_allclose(
            got, np.asarray(case[key], dtype=float), atol=V96_DELTA_ATOL.get(name, 1e-3)
        )


@pytest.mark.slow
def test_two_factor_fit_scores_and_json() -> None:
    """A two-factor ``t`` fit scores people on both factors and survives a JSON round trip."""
    spec, data, _ = _v96_case("f2_k2_gum")
    items = list(data.columns)
    spec = Model.from_items({item: FactorCopula(2, "t", nu=4.0) for item in items}).with_factors(
        {"f1": items, "f2": items}, correlated=False
    )
    res = fit(spec, data, method=BAEM(tol=1e-6, max_iter=400))
    scores = res.score(data, method="EAP")
    assert np.all(np.isfinite(scores.select_dtypes("number").to_numpy()))
    loaded = FitResult.from_json(res.to_json())
    pd.testing.assert_frame_equal(loaded.parameters, res.parameters)
    # The scores use the stored nu: a different one would give different probabilities.
    np.testing.assert_allclose(
        loaded.score(data, method="EAP").select_dtypes("number"), scores.select_dtypes("number")
    )


# ---- starting values with two factors (DESIGN.md §40.8, #425) ----------------------------------


def _simulated_two_factor(
    link: LinkCopula, a1: list[float], a2: list[float], seed: int = 1
) -> tuple[Model, pd.DataFrame]:
    items = [f"i{j}" for j in range(len(a1))]
    spec = Model.uniform(FactorCopula(4, link), items=items).with_factors(
        {"f1": items, "f2": items}, correlated=False
    )
    bank = pd.DataFrame({"item": items, "a1": a1, "a2": a2, "tau1": -0.9, "tau2": 0.0, "tau3": 0.9})
    data = simulate_responses(spec, parameters=bank, n_obs=600, key=jax.random.key(seed))
    return spec, data.responses


@pytest.mark.parametrize("link", ["normal", "t", "frank", "gumbel", "survival_gumbel"])
def test_two_factor_starting_values(link: LinkCopula) -> None:
    """Both parameters start at the Kendall's tau of a normal link with rho = r / sqrt(2)."""
    ref = _reference_v96()
    y = np.asarray(ref["responses"]["k4"], dtype=float)
    items = [f"i{j}" for j in range(y.shape[1])]
    data = pd.DataFrame(y, columns=items)
    spec = Model.uniform(FactorCopula(4, link), items=items).with_factors(
        {"f1": items, "f2": items}, correlated=False
    )
    table = spec.parameter_table(data)
    rest = y.sum(axis=1, keepdims=True) - y
    rho = np.array([np.corrcoef(y[:, j], rest[:, j])[0, 1] for j in range(len(items))]) / np.sqrt(2)
    tau = 2.0 / np.pi * np.arcsin(rho)
    for param in ("a1", "a2"):
        rows = table[table["param"] == param]
        value = rows["value"].to_numpy(dtype=float)
        if link in ("normal", "t"):
            np.testing.assert_allclose(value, rho, rtol=1e-12)
        elif link == "frank":
            got = [float(Frank().kendall_tau(jnp.asarray(v))) for v in value]
            np.testing.assert_allclose(got, tau, rtol=1e-8)
        else:
            np.testing.assert_allclose(1.0 - 1.0 / value, tau, rtol=1e-12)
        assert np.all((rows["lower"] < rows["value"]) & (rows["value"] < rows["upper"]))


@pytest.mark.parametrize("link", ["normal", "t"])
def test_two_factor_starts_of_strongly_related_items_are_not_zero(link: LinkCopula) -> None:
    """Item-rest correlations above 0.64 used to give 0 for every item, which ``fit()`` refuses."""
    spec, data = _simulated_two_factor(
        link, [0.92, 0.9, 0.93, 0.91, 0.9, 0.92], [0.3, 0.5, 0.3, 0.5, 0.3, 0.5]
    )
    table = spec.parameter_table(data)
    values = table.loc[table["param"].isin(["a1", "a2"]), "value"]
    assert values.between(0.45, 0.64).all()


@pytest.mark.slow
def test_two_factor_default_start_reaches_the_better_maximum() -> None:
    """The former start (25.5 for every parameter) ends in an inferior solution at a bound."""
    spec, data = _simulated_two_factor(
        "survival_gumbel", [1.8, 1.5, 1.9, 1.4, 1.7, 1.6], [1.1, 1.8, 1.1, 1.8, 1.1, 1.8]
    )
    table = spec.parameter_table(data)
    table.loc[table["param"].isin(["a1", "a2"]), "value"] = 25.5
    with pytest.warns(HeywoodWarning):
        former = fit(spec, data, table=table, se=None)
    res = fit(spec, data, se=None)
    assert res.converged
    assert res.loglik > former.loglik + 2.0
