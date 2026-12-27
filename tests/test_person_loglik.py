"""Per-person log marginal likelihood and the criteria of one fit (DESIGN.md §54, V109, #400).

``FitResult.person_loglik()`` is compared with a quadrature written in NumPy from the estimates
in the result tables, its sum with ``FitResult.loglik``, and the kernel ``_core.pattern_loglik``
with exact integrals (``scipy.integrate.quad``) as the number of quadrature points grows. The
comparison of the criteria with mirt is in ``tests/test_mirt_v54_compare_fits.py``.
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import replace
from functools import cache

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy import integrate, special, stats

from flexpyirt import (
    BAEM,
    GRM,
    EmpiricalHistogram,
    FitResult,
    Model,
    Normal,
    NormalPrior,
    Quadrature,
    TwoPL,
    compare_fits,
    fit,
)
from flexpyirt._compile import coerce_groups, coerce_responses, compile_problem
from flexpyirt._core import CompiledProblem, marginal_loglik, pattern_loglik
from flexpyirt.errors import FlexpyirtWarning, SpecificationError

ITEMS = [f"i{j}" for j in range(6)]
N_OBS = 300
QUAD = Quadrature.equispaced(31, bounds=(-6, 6))
METHOD = BAEM(tol=1e-5)
TOL_NUMPY = 1e-10
"""Per-person value against the NumPy quadrature (absolute; measured below 1e-12)."""
TOL_SUM = 1e-9
"""Sum of the vector against ``loglik`` (absolute; measured below 1e-11)."""


@cache
def _sim() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Dichotomous responses with missing values, a covariate and a two-level group."""
    rng = np.random.default_rng(400)
    x = rng.normal(size=N_OBS)
    group = np.repeat(["ref", "focal"], N_OBS // 2)
    theta = 0.5 * x + 0.4 * (group == "focal") + rng.normal(size=N_OBS)
    a = rng.uniform(0.8, 2.0, len(ITEMS))
    d = rng.normal(size=len(ITEMS))
    y = (rng.uniform(size=(N_OBS, len(ITEMS))) < special.expit(np.outer(theta, a) + d)).astype(
        float
    )
    y[rng.uniform(size=y.shape) < 0.1] = np.nan
    y[0] = np.nan  # a row that is all missing
    return pd.DataFrame(y, columns=ITEMS), x, group


def _spec() -> Model:
    return Model.uniform(TwoPL(), items=ITEMS)


@cache
def _fit_2pl() -> FitResult:
    return fit(_spec(), _sim()[0], quadrature=QUAD, method=METHOD, se=None)


@cache
def _fit_groups() -> FitResult:
    data, _, group = _sim()
    spec = (
        _spec()
        .with_groups(ref=Normal.standard(), focal=Normal.free())
        .equal_across_groups(items=ITEMS)
    )
    return fit(spec, data, group=group, quadrature=QUAD, method=METHOD, se=None)


@cache
def _fit_eh() -> FitResult:
    spec = _spec().with_latent(EmpiricalHistogram())
    return fit(spec, _sim()[0], quadrature=QUAD, method=BAEM(tol=1e-4), se=None)


@cache
def _fit_regression() -> FitResult:
    data, x, _ = _sim()
    spec = _spec().with_latent_regression(["x"])
    return fit(
        spec, data, covariates=pd.DataFrame({"x": x}), quadrature=QUAD, method=METHOD, se=None
    )


@cache
def _weights() -> np.ndarray:
    return np.random.default_rng(7).uniform(0.2, 3.0, N_OBS)


@cache
def _fit_weighted() -> FitResult:
    return fit(_spec(), _sim()[0], weights=_weights(), quadrature=QUAD, method=METHOD, se=None)


def _nodes() -> np.ndarray:
    return np.linspace(-6.0, 6.0, 31)


def _normal_weights(mean: np.ndarray, var: float) -> np.ndarray:
    """``(N, Q)`` normal densities normalized on the grid, one row per person's mean."""
    dens = stats.norm.pdf(_nodes()[None, :], loc=np.asarray(mean)[:, None], scale=np.sqrt(var))
    out: np.ndarray = dens / dens.sum(axis=1, keepdims=True)
    return out


def _numpy_person_loglik(
    y: np.ndarray, a: np.ndarray, d: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    r""":math:`\log\sum_qw_{iq}\prod_jP_j(y_{ij}\mid\theta_q)` for 2PL items, missing left out."""
    prob = special.expit(np.outer(_nodes(), a) + d)  # (Q, J)
    out = np.empty(y.shape[0])
    for i, row in enumerate(y):
        seen = ~np.isnan(row)
        like = np.prod(np.where(row[seen] == 1.0, prob[:, seen], 1.0 - prob[:, seen]), axis=1)
        out[i] = np.log(np.sum(weights[i] * like))
    return out


def _slopes_intercepts(res: FitResult, group: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    items = res.items if group is None else res.items[res.items["group"] == group]
    return items["a"].to_numpy(dtype=float), items["d"].to_numpy(dtype=float)


# ---- the vector against NumPy, and its sum against loglik ----------------------------------------


def test_single_group_with_missing_matches_numpy_and_sums_to_loglik() -> None:
    data, _, _ = _sim()
    res = _fit_2pl()
    values = res.person_loglik(data)
    assert values.shape == (N_OBS,)
    assert values.dtype == np.float64
    weights = _normal_weights(np.zeros(N_OBS), 1.0)
    expected = _numpy_person_loglik(data.to_numpy(), *_slopes_intercepts(res), weights)
    np.testing.assert_allclose(values, expected, rtol=0, atol=TOL_NUMPY)
    assert values.sum() == pytest.approx(res.loglik, abs=TOL_SUM)


def test_row_that_is_all_missing_gives_zero() -> None:
    data, _, _ = _sim()
    assert data.iloc[0].isna().all()
    assert _fit_2pl().person_loglik(data)[0] == pytest.approx(0.0, abs=1e-13)


def test_rows_keep_their_order() -> None:
    data, _, _ = _sim()
    res = _fit_2pl()
    order = np.random.default_rng(3).permutation(N_OBS)
    np.testing.assert_array_equal(
        res.person_loglik(data.iloc[order]), res.person_loglik(data)[order]
    )
    # A subset of the respondents, as an array with item names (another batch of patterns).
    np.testing.assert_allclose(
        res.person_loglik(data.to_numpy()[:5], item_names=ITEMS),
        res.person_loglik(data)[:5],
        rtol=0,
        atol=1e-13,
    )


def test_multiple_groups_integrate_over_the_own_group() -> None:
    data, _, group = _sim()
    res = _fit_groups()
    values = res.person_loglik(data, group=group)
    latent = res.latent
    names = latent["group"].tolist()
    means = dict(zip(names, latent["mean"].to_numpy(dtype=float).tolist(), strict=True))
    variances = dict(zip(names, latent["var"].to_numpy(dtype=float).tolist(), strict=True))
    focal = group == "focal"
    expected = np.empty(N_OBS)
    for name, rows in (("ref", ~focal), ("focal", focal)):
        weights = _normal_weights(np.full(int(rows.sum()), means[name]), variances[name])
        expected[rows] = _numpy_person_loglik(
            data.to_numpy()[rows], *_slopes_intercepts(res, name), weights
        )
    np.testing.assert_allclose(values, expected, rtol=0, atol=TOL_NUMPY)
    assert values.sum() == pytest.approx(res.loglik, abs=TOL_SUM)
    # The group matters: the focal distribution differs from the reference one.
    swapped = res.person_loglik(data, group=np.where(focal, "ref", "focal"))
    assert np.max(np.abs(swapped - values)) > 1e-3


def test_empirical_histogram_uses_the_estimated_weights() -> None:
    data, _, _ = _sim()
    res = _fit_eh()
    values = res.person_loglik(data)
    table = res.latent_weights
    assert table is not None
    np.testing.assert_allclose(table["node"].to_numpy(), _nodes())
    weights = np.tile(table["weight"].to_numpy(), (N_OBS, 1))
    expected = _numpy_person_loglik(data.to_numpy(), *_slopes_intercepts(res), weights)
    np.testing.assert_allclose(values, expected, rtol=0, atol=TOL_NUMPY)
    assert values.sum() == pytest.approx(res.loglik, abs=TOL_SUM)


def test_latent_regression_uses_each_persons_prior() -> None:
    data, x, _ = _sim()
    res = _fit_regression()
    covariates = pd.DataFrame({"x": x})
    values = res.person_loglik(data, covariates=covariates)
    latent = res.latent.iloc[0]
    weights = _normal_weights(
        float(latent["mean"]) + float(latent["beta_x"]) * x, float(latent["var"])
    )
    expected = _numpy_person_loglik(data.to_numpy(), *_slopes_intercepts(res), weights)
    np.testing.assert_allclose(values, expected, rtol=0, atol=TOL_NUMPY)
    assert values.sum() == pytest.approx(res.loglik, abs=TOL_SUM)
    with pytest.raises(SpecificationError):
        res.person_loglik(data)


def test_sampling_weights_weight_the_sum_not_the_vector() -> None:
    data, _, _ = _sim()
    res = _fit_weighted()
    values = res.person_loglik(data)
    expected = _numpy_person_loglik(
        data.to_numpy(), *_slopes_intercepts(res), _normal_weights(np.zeros(N_OBS), 1.0)
    )
    np.testing.assert_allclose(values, expected, rtol=0, atol=TOL_NUMPY)
    assert float(np.sum(_weights() * values)) == pytest.approx(res.loglik, abs=TOL_SUM)
    assert abs(values.sum() - res.loglik) > 1.0


@cache
def _graded() -> tuple[pd.DataFrame, FitResult]:
    rng = np.random.default_rng(11)
    theta = rng.normal(size=N_OBS)
    cuts = np.array([-0.8, 0.0, 0.9])
    latent = 1.3 * theta[:, None] + rng.logistic(size=(N_OBS, 4))
    y = (latent[:, :, None] > cuts[None, None, :]).sum(axis=2).astype(float)
    y[rng.uniform(size=y.shape) < 0.05] = np.nan
    data = pd.DataFrame(y, columns=[f"g{j}" for j in range(4)])
    spec = Model.uniform(GRM(n_categories=4), items=list(data.columns))
    return data, fit(spec, data, quadrature=QUAD, method=METHOD, se=None)


def test_graded_items_sum_to_loglik() -> None:
    data, res = _graded()
    assert res.person_loglik(data).sum() == pytest.approx(res.loglik, abs=TOL_SUM)


@cache
def _two_factor() -> tuple[pd.DataFrame, FitResult]:
    rng = np.random.default_rng(12)
    theta = rng.normal(size=(N_OBS, 2))
    load = np.zeros((6, 2))
    load[:3, 0] = 1.2
    load[3:, 1] = 1.2
    y = (rng.uniform(size=(N_OBS, 6)) < special.expit(theta @ load.T)).astype(float)
    data = pd.DataFrame(y, columns=ITEMS)
    spec = _spec().with_factors({"f1": ITEMS[:3], "f2": ITEMS[3:]})
    quad = Quadrature.equispaced(15, bounds=(-5, 5))
    return data, fit(spec, data, quadrature=quad, method=METHOD, se=None)


def test_two_factors_sum_to_loglik() -> None:
    data, res = _two_factor()
    assert res.person_loglik(data).sum() == pytest.approx(res.loglik, abs=TOL_SUM)


def test_map_fit_gives_the_likelihood_without_the_prior_and_no_warning() -> None:
    data, _, _ = _sim()
    spec = _spec().prior(param="a", dist=NormalPrior(1.0, 0.5))
    res = fit(spec, data, quadrature=QUAD, method=METHOD, se=None)
    assert res.log_posterior != pytest.approx(res.loglik, abs=1e-3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        values = res.person_loglik(data)
    assert values.sum() == pytest.approx(res.loglik, abs=TOL_SUM)


def test_adaptive_qmc_is_refused() -> None:
    data, _, _ = _sim()
    res = replace(_fit_2pl(), _quadrature=Quadrature.adaptive_qmc(256))
    with pytest.raises(SpecificationError, match="adaptive_qmc"):
        res.person_loglik(data)


# ---- the kernel ----------------------------------------------------------------------------------


def _problem(res: FitResult, data: pd.DataFrame) -> tuple[CompiledProblem, np.ndarray, int]:
    y = coerce_responses(data, res._model, item_names=None)
    codes, _ = coerce_groups(None, res._model, y.shape[0], require_all=False)
    compiled = compile_problem(res._model, y, codes, res.parameters, res._quadrature)
    return compiled.problem, compiled.inverse, compiled.n_patterns


def test_kernel_counts_sum_is_the_marginal_loglik() -> None:
    res = _fit_2pl()
    prob, _, _ = _problem(res, _sim()[0])
    eta = jnp.asarray(res._eta)
    per_pattern = pattern_loglik(prob, eta)
    assert per_pattern.shape == prob.counts.shape
    assert float(jnp.sum(prob.counts * per_pattern)) == float(marginal_loglik(prob, eta))


def test_marginal_loglik_converges_with_the_number_of_quadrature_points() -> None:
    r"""1-D 2PL: the grid sum tends to :math:`\int L(\theta)\phi(\theta)d\theta` on [-6, 6]."""
    data, _, _ = _sim()
    res = _fit_2pl()
    prob, inverse, _ = _problem(res, data)
    eta = jnp.asarray(res._eta)
    a, d = _slopes_intercepts(res)
    y = data.to_numpy()

    def exact(row: np.ndarray) -> float:
        seen = ~np.isnan(row)

        def integrand(theta: float) -> float:
            p = special.expit(a[seen] * theta + d[seen])
            return float(np.prod(np.where(row[seen] == 1.0, p, 1.0 - p)) * stats.norm.pdf(theta))

        value, _ = integrate.quad(integrand, -6.0, 6.0, epsabs=1e-14, epsrel=1e-13, limit=200)
        return float(np.log(value / (stats.norm.cdf(6.0) - stats.norm.cdf(-6.0))))

    by_pattern = {row.tobytes(): row for row in y}
    exact_of = {key: exact(row) for key, row in by_pattern.items()}
    target = float(np.sum([exact_of[row.tobytes()] for row in y]))
    kernel = jax.jit(pattern_loglik)
    errors = []
    for n_points in (5, 9, 17, 33, 65, 129):
        nodes = jnp.linspace(-6.0, 6.0, n_points)
        per_pattern = np.asarray(kernel(prob, eta, nodes=nodes, node_log_base=jnp.zeros(n_points)))
        errors.append(abs(float(per_pattern[inverse].sum()) - target))
    # Each refinement is closer until rounding is reached, and the finest grids are at the limit.
    for coarse, fine in itertools.pairwise(errors):
        assert fine < coarse or fine < 1e-8
    assert errors[0] > 1e-2
    assert errors[-1] < 1e-8
    assert errors[-2] < 1e-8


def test_kernel_on_another_grid_equals_the_problem_compiled_on_it() -> None:
    data, _, _ = _sim()
    res = _fit_2pl()
    prob, _, n_patterns = _problem(res, data)
    eta = jnp.asarray(res._eta)
    other, _, _ = _problem(replace(res, _quadrature=Quadrature.gauss_hermite(21)), data)
    moved = pattern_loglik(prob, eta, nodes=other.nodes, node_log_base=other.node_log_base)
    np.testing.assert_allclose(
        np.asarray(moved)[:n_patterns],
        np.asarray(pattern_loglik(other, eta))[:n_patterns],
        rtol=0,
        atol=1e-13,
    )
    # The two grids approximate the same integrals.
    np.testing.assert_allclose(
        np.asarray(moved)[:n_patterns],
        np.asarray(pattern_loglik(prob, eta))[:n_patterns],
        rtol=0,
        atol=2e-3,
    )


def test_kernel_maps_over_parameter_vectors() -> None:
    res = _fit_groups()
    data, _, group = _sim()
    y = coerce_responses(data, res._model, item_names=None)
    codes, _ = coerce_groups(group, res._model, y.shape[0], require_all=False)
    prob = compile_problem(res._model, y, codes, res.parameters, res._quadrature).problem
    rng = np.random.default_rng(5)
    etas = jnp.asarray(res._eta + 0.05 * rng.normal(size=(4, res._eta.shape[0])))
    nodes = jnp.linspace(-5.0, 5.0, 25)
    base = jnp.zeros(25)

    def one(eta: jax.Array) -> jax.Array:
        return pattern_loglik(prob, eta, nodes=nodes, node_log_base=base)

    mapped = jax.jit(jax.vmap(one))(etas)
    assert mapped.shape == (4, prob.counts.shape[0])
    for s in range(4):
        np.testing.assert_allclose(mapped[s], one(etas[s]), rtol=0, atol=1e-12)


def test_kernel_refuses_half_a_grid_and_grids_it_cannot_move() -> None:
    res = _fit_2pl()
    prob, _, _ = _problem(res, _sim()[0])
    eta = jnp.asarray(res._eta)
    with pytest.raises(ValueError, match="both"):
        pattern_loglik(prob, eta, nodes=jnp.linspace(-4.0, 4.0, 9))
    eh = _fit_eh()
    y = coerce_responses(_sim()[0], eh._model, item_names=None)
    codes, _ = coerce_groups(None, eh._model, y.shape[0], require_all=False)
    eh_prob = compile_problem(
        eh._model, y, codes, eh.parameters, eh._quadrature, eh_weights=eh._eh_weights
    ).problem
    with pytest.raises(ValueError, match="empirical-histogram"):
        pattern_loglik(
            eh_prob,
            jnp.asarray(eh._eta),
            nodes=jnp.linspace(-4.0, 4.0, 9),
            node_log_base=jnp.zeros(9),
        )


# ---- the criteria of one fit ---------------------------------------------------------------------


def test_criteria_are_the_formulas_and_the_row_of_compare_fits() -> None:
    res = _fit_2pl()
    k, n, m2 = res.n_params, res.n_obs, -2.0 * res.loglik
    assert k == 2 * len(ITEMS)
    assert res.aic == m2 + 2.0 * k
    assert res.bic == m2 + k * float(np.log(n))
    assert res.sabic == pytest.approx(m2 + k * np.log((n + 2.0) / 24.0), rel=1e-15)
    assert res.hq == pytest.approx(m2 + 2.0 * k * np.log(np.log(n)), rel=1e-15)
    row = compare_fits(res, _fit_eh()).iloc[0]
    for name in ("aic", "sabic", "hq", "bic"):
        assert getattr(res, name) == row[name]


def test_criteria_of_a_weighted_fit_use_the_sum_of_the_weights() -> None:
    res = _fit_weighted()
    total = float(_weights().sum())
    k, m2 = res.n_params, -2.0 * res.loglik
    assert res.bic == pytest.approx(m2 + k * np.log(total), rel=1e-15)
    assert res.sabic == pytest.approx(m2 + k * np.log((total + 2.0) / 24.0), rel=1e-15)
    assert res.hq == pytest.approx(m2 + 2.0 * k * np.log(np.log(total)), rel=1e-15)


def test_empirical_histogram_weights_count_as_parameters() -> None:
    res = _fit_eh()
    # 31 weights, minus the sum and the standardized mean and variance (DESIGN.md §4.8).
    assert res.n_params == 2 * len(ITEMS) + 31 - 3
    assert res.sabic == pytest.approx(
        -2.0 * res.loglik + res.n_params * np.log((N_OBS + 2.0) / 24.0), rel=1e-15
    )


@pytest.mark.parametrize("name", ["aic", "bic", "sabic", "hq"])
def test_criteria_warn_under_map(name: str) -> None:
    spec = _spec().prior(param="a", dist=NormalPrior(1.0, 0.5))
    res = fit(spec, _sim()[0], quadrature=QUAD, method=METHOD, se=None)
    with pytest.warns(FlexpyirtWarning, match=f"{name.upper()} uses the marginal"):
        getattr(res, name)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        getattr(_fit_2pl(), name)
