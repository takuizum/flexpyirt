"""Consensus of hierarchical item populations: the algebra (DESIGN.md §49.7–§49.9; V101 d–f)."""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pytest
from scipy import optimize, stats

from flexpyirt.errors import SpecificationError
from flexpyirt.experimental import ExperimentalWarning
from flexpyirt.experimental.gibbs import GibbsPriors, GibbsResult
from flexpyirt.experimental.population import (
    _combine_gaussian,
    coefficient_prior,
    consensus_population,
    gaussian_summary,
    item_coordinates,
    link_items,
    link_population,
    log_cholesky_mean,
    population_from_items,
)


def _bank(seed: int, n_items: int = 30) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.column_stack([np.ones(n_items), rng.normal(size=(n_items, 2))])
    coef = np.array([[0.1, -0.2], [0.25, 0.6], [-0.15, -0.4]])
    cov = np.array([[0.09, 0.03], [0.03, 0.36]])
    xi = x @ coef + rng.multivariate_normal([0.0, 0.0], cov, n_items)
    return x, xi


# --- (d) link of the population ----------------------------------------------------------------


@pytest.mark.parametrize(("scale", "shift"), [(1.0, 0.0), (1.3, -0.4), (0.7, 0.9)])
def test_link_population_equals_the_regression_of_linked_items(scale: float, shift: float) -> None:
    x, xi = _bank(1)
    coef, *_ = np.linalg.lstsq(x, xi, rcond=None)
    resid_cov = np.cov((xi - x @ coef).T)
    linked = link_items(xi, scale=scale, shift=shift)
    coef_linked, *_ = np.linalg.lstsq(x, linked, rcond=None)
    resid_linked = np.cov((linked - x @ coef_linked).T)
    new_coef, new_cov = link_population(coef, resid_cov, scale=scale, shift=shift)
    np.testing.assert_allclose(new_coef, coef_linked, atol=1e-12)
    np.testing.assert_allclose(new_cov, resid_linked, atol=1e-12)


def test_link_items_matches_the_slope_intercept_link() -> None:
    rng = np.random.default_rng(2)
    a = np.exp(rng.normal(0, 0.3, 10))
    d = rng.normal(size=10)
    scale, shift = 1.4, -0.3
    # theta* = A theta + B: a* = a / A, d* = d - a B / A.
    expected = item_coordinates(a / scale, d - a * shift / scale)
    np.testing.assert_allclose(
        link_items(item_coordinates(a, d), scale=scale, shift=shift), expected
    )


def test_link_then_inverse_returns_the_input_and_per_draw_links() -> None:
    rng = np.random.default_rng(3)
    coef = rng.normal(size=(4, 50, 3, 2))
    cov = stats.wishart(df=5, scale=np.eye(2)).rvs(size=200, random_state=rng).reshape(4, 50, 2, 2)
    scale = np.exp(rng.normal(0, 0.2, (4, 50)))
    shift = rng.normal(size=(4, 50))
    c1, s1 = link_population(coef, cov, scale=scale, shift=shift)
    c2, s2 = link_population(c1, s1, scale=1.0 / scale, shift=-shift / scale)
    np.testing.assert_allclose(c2, coef, atol=1e-12)
    np.testing.assert_allclose(s2, cov, atol=1e-12)
    # A per-draw link equals the scalar link applied draw by draw.
    one, one_cov = link_population(coef[1, 7], cov[1, 7], scale=scale[1, 7], shift=shift[1, 7])
    np.testing.assert_allclose(c1[1, 7], one)
    np.testing.assert_allclose(s1[1, 7], one_cov)


def test_coefficient_prior_is_the_linked_hyperprior() -> None:
    rng = np.random.default_rng(4)
    p, sd, scale, shift = 3, 1.5, 1.3, -0.4
    draws = rng.normal(0, sd, (400_000, p, 2))
    linked, _ = link_population(
        draws, np.broadcast_to(np.eye(2), (400_000, 2, 2)), scale=scale, shift=shift
    )
    vec = np.concatenate([linked[..., 0], linked[..., 1]], axis=-1)
    mean, precision = coefficient_prior(p, coefficient_sd=sd, scale=scale, shift=shift)
    np.testing.assert_allclose(vec.mean(axis=0), mean, atol=0.02)
    np.testing.assert_allclose(np.cov(vec.T), np.linalg.inv(precision), atol=0.03)
    plain_mean, plain_precision = coefficient_prior(p, coefficient_sd=sd)
    np.testing.assert_array_equal(plain_mean, 0.0)
    np.testing.assert_allclose(plain_precision, np.eye(2 * p) / sd**2)


# --- (e) log-Cholesky Fréchet mean -------------------------------------------------------------


def _log_cholesky_distance2(s1: np.ndarray, s2: np.ndarray) -> float:
    l1, l2 = np.linalg.cholesky(s1), np.linalg.cholesky(s2)
    lower = np.tril(np.ones_like(l1, dtype=bool), -1)
    return float(
        np.sum((l1[lower] - l2[lower]) ** 2)
        + np.sum((np.log(np.diag(l1)) - np.log(np.diag(l2))) ** 2)
    )


@pytest.mark.parametrize("k", [2, 3])
def test_log_cholesky_mean_minimises_the_frechet_functional(k: int) -> None:
    rng = np.random.default_rng(5 + k)
    mats = stats.wishart(df=k + 4, scale=np.eye(k) / (k + 4)).rvs(size=5, random_state=rng)
    weights = rng.uniform(1, 10, 5)
    w = weights / weights.sum()
    lower = np.tril_indices(k, -1)

    def from_params(params: np.ndarray) -> np.ndarray:
        chol = np.zeros((k, k))
        chol[lower] = params[: len(lower[0])]
        chol[np.diag_indices(k)] = np.exp(params[len(lower[0]) :])
        return chol @ chol.T

    def functional(params: np.ndarray) -> float:
        cand = from_params(params)
        return float(
            sum(wm * _log_cholesky_distance2(cand, m) for wm, m in zip(w, mats, strict=True))
        )

    found = optimize.minimize(
        functional, np.zeros(k * (k + 1) // 2), method="BFGS", options={"gtol": 1e-12}
    )
    np.testing.assert_allclose(log_cholesky_mean(mats, weights), from_params(found.x), atol=1e-8)


def test_log_cholesky_mean_special_cases() -> None:
    m = np.array([[0.5, 0.1], [0.1, 0.8]])
    np.testing.assert_allclose(log_cholesky_mean(np.stack([m, m, m])), m, atol=1e-14)
    diag = np.stack([np.diag([1.0, 4.0]), np.diag([4.0, 9.0])])
    # Commuting diagonal matrices: the weighted geometric mean of the diagonals.
    expected = np.diag([1.0**0.25 * 4.0**0.75, 4.0**0.25 * 9.0**0.75])
    np.testing.assert_allclose(log_cholesky_mean(diag, [1.0, 3.0]), expected, atol=1e-14)
    with pytest.raises(SpecificationError):
        log_cholesky_mean(np.stack([m, -m]))
    with pytest.raises(SpecificationError):
        log_cholesky_mean(np.stack([m, m]), [1.0, -1.0])


# --- (f) Gaussian combination ------------------------------------------------------------------


def test_combine_gaussian_recovers_the_pooled_conjugate_posterior() -> None:
    """Normal means with known covariance: product of period posteriors over the prior."""
    rng = np.random.default_rng(8)
    k, n_periods = 2, 4
    noise = np.array([[1.0, 0.3], [0.3, 0.5]])
    noise_inv = np.linalg.inv(noise)
    true = np.array([0.4, -1.1])
    sizes = rng.integers(5, 40, n_periods)
    data = [rng.multivariate_normal(true, noise, n) for n in sizes]
    period_prior_means = rng.normal(size=(n_periods, k))
    period_prior_precs = np.stack([np.diag(rng.uniform(0.2, 2.0, k)) for _ in range(n_periods)])
    kept_mean, kept_prec = np.array([0.1, 0.2]), np.diag([0.5, 0.3])
    means, precs = [], []
    for y, pm, pp in zip(data, period_prior_means, period_prior_precs, strict=True):
        prec = pp + len(y) * noise_inv
        precs.append(prec)
        means.append(np.linalg.solve(prec, pp @ pm + noise_inv @ y.sum(axis=0)))
    mean, prec = _combine_gaussian(
        np.array(means)[:, None],
        np.array(precs)[:, None],
        period_prior_means,
        period_prior_precs,
        prior_mean=kept_mean,
        prior_precision=kept_prec,
    )
    pooled_prec = kept_prec + sizes.sum() * noise_inv
    pooled_mean = np.linalg.solve(
        pooled_prec, kept_prec @ kept_mean + noise_inv @ np.concatenate(data).sum(axis=0)
    )
    np.testing.assert_allclose(prec[0], pooled_prec, rtol=1e-12)
    np.testing.assert_allclose(mean[0], pooled_mean, rtol=1e-12)


def test_combine_gaussian_fixed_prior_and_absent_items() -> None:
    rng = np.random.default_rng(9)
    n_periods, n_items, k = 3, 4, 2
    means = rng.normal(size=(n_periods, n_items, k))
    precs = np.einsum("mjab,mjcb->mjac", *(2 * [rng.normal(size=(n_periods, n_items, k, k))]))
    precs += 5 * np.eye(k)
    omega = np.diag([0.5, 0.25])
    m = np.array([0.0, 0.3])
    present = np.array([[1, 1, 0, 1], [1, 0, 1, 1], [1, 1, 1, 0]], dtype=bool)
    # Absent cells hold NaN, as in stage 2's ConsensusResult.period_mean / period_cov.
    mean, prec = _combine_gaussian(
        np.where(present[..., None], means, np.nan),
        np.where(present[..., None, None], precs, np.nan),
        np.broadcast_to(m, (n_periods, k)),
        np.broadcast_to(omega, (n_periods, k, k)),
        prior_mean=m,
        prior_precision=omega,
        present=present,
    )
    for j in range(n_items):
        here = present[:, j]
        expected_prec = precs[here, j].sum(axis=0) - (here.sum() - 1) * omega
        expected_rhs = (
            np.einsum("mab,mb->a", precs[here, j], means[here, j]) - (here.sum() - 1) * omega @ m
        )
        np.testing.assert_allclose(prec[j], expected_prec, rtol=1e-12)
        np.testing.assert_allclose(
            mean[j], np.linalg.solve(expected_prec, expected_rhs), rtol=1e-12
        )


def test_combine_gaussian_rejects_an_indefinite_result() -> None:
    eye = np.eye(2)
    with pytest.raises(SpecificationError, match="positive definite"):
        _combine_gaussian(
            np.zeros((2, 1, 2)),
            np.broadcast_to(eye, (2, 1, 2, 2)),
            np.zeros((2, 2)),
            np.broadcast_to(3 * eye, (2, 2, 2)),
            prior_mean=np.zeros(2),
            prior_precision=eye,
        )


def test_gaussian_summary() -> None:
    rng = np.random.default_rng(10)
    cov = np.array([[1.0, 0.4], [0.4, 0.5]])
    draws = rng.multivariate_normal([1.0, -2.0], cov, (200_000, 3))
    mean, precision = gaussian_summary(draws)
    assert mean.shape == (3, 2) and precision.shape == (3, 2, 2)
    np.testing.assert_allclose(mean, np.broadcast_to([1.0, -2.0], (3, 2)), atol=0.01)
    np.testing.assert_allclose(precision, np.broadcast_to(np.linalg.inv(cov), (3, 2, 2)), rtol=0.02)
    with pytest.raises(SpecificationError, match="at least"):
        gaussian_summary(draws[:19])


def test_population_from_items_with_exactly_known_items() -> None:
    """Very precise item likelihoods: B and Sigma follow the conjugate model given the items."""
    x, xi = _bank(11, n_items=200)
    precision = np.broadcast_to(1e8 * np.eye(2), (200, 2, 2))
    shift = np.einsum("jkl,jl->jk", precision, xi)
    coef, cov = population_from_items(
        shift,
        precision,
        x,
        coefficient_sd=10.0,
        covariance_df=4.0,
        covariance_scale=np.diag([0.25, 1.0]),
        n_iter=3000,
        seed=1,
    )
    ols, *_ = np.linalg.lstsq(x, xi, rcond=None)
    resid = xi - x @ ols
    se = (
        np.sqrt(np.diag(np.cov(resid.T)))[None, :]
        * np.sqrt(np.diag(np.linalg.inv(x.T @ x)))[:, None]
    )
    np.testing.assert_array_less(np.abs(coef.mean(axis=0) - ols), 0.1 * se + 1e-3)
    np.testing.assert_allclose(coef.std(axis=0), se, rtol=0.1)
    expected = (resid.T @ resid + np.diag([0.25, 1.0])) / (200 + 4.0 - 3.0)
    np.testing.assert_allclose(cov.mean(axis=0), expected, rtol=0.1, atol=0.01)
    again, _ = population_from_items(
        shift,
        precision,
        x,
        coefficient_sd=10.0,
        covariance_df=4.0,
        covariance_scale=np.diag([0.25, 1.0]),
        n_iter=3000,
        seed=1,
    )
    np.testing.assert_array_equal(again, coef)
    with pytest.raises(SpecificationError, match="positive definite"):
        population_from_items(
            shift,
            -precision,
            x,
            coefficient_sd=10.0,
            covariance_df=4.0,
            covariance_scale=np.diag([0.25, 1.0]),
        )


def test_population_from_items_rejects_bad_iteration_counts() -> None:
    x, xi = _bank(11, n_items=20)
    precision = np.broadcast_to(1e4 * np.eye(2), (20, 2, 2))
    shift = np.einsum("jkl,jl->jk", precision, xi)
    scale = np.eye(2)
    with pytest.raises(SpecificationError, match="n_burn"):
        population_from_items(
            shift,
            precision,
            x,
            coefficient_sd=10.0,
            covariance_df=4.0,
            covariance_scale=scale,
            n_iter=100,
            n_burn=-5,
        )
    with pytest.raises(SpecificationError, match="n_iter"):
        population_from_items(
            shift,
            precision,
            x,
            coefficient_sd=10.0,
            covariance_df=4.0,
            covariance_scale=scale,
            n_iter=0,
        )


# --- consensus_population: argument checks on synthetic periods ---------------------------------


def _synthetic_period(
    seed: int,
    item_names: list[str],
    x: np.ndarray,
    covariate_names: tuple[str, ...],
    *,
    link: str = "probit",
    n_chains: int = 2,
    n_draws: int = 100,
) -> GibbsResult:
    """A hierarchical ``GibbsResult`` with draws scattered around a fixed bank (no sampling)."""
    rng = np.random.default_rng(seed)
    n_items, n_features = x.shape
    coef = np.zeros((n_features, 2))
    coef[:, 0] = np.linspace(0.1, -0.1, n_features)
    coef[:, 1] = np.linspace(-0.2, 0.3, n_features)
    xi_true = x @ coef + rng.normal(scale=[0.3, 0.6], size=(n_items, 2))
    xi = xi_true + 0.05 * rng.normal(size=(n_chains, n_draws, n_items, 2))
    a = np.exp(xi[..., 0])
    coefficients = coef + 0.02 * rng.normal(size=(n_chains, n_draws, n_features, 2))
    base = np.array([[0.09, 0.02], [0.02, 0.36]])
    item_covariance = base * np.exp(0.05 * rng.normal(size=(n_chains, n_draws, 1, 1)))
    return GibbsResult(
        item_names=tuple(item_names),
        a=a,
        d=-a * xi[..., 1],
        theta_mean=np.zeros(10),
        theta_sd=np.ones(10),
        theta=None,
        scale_acceptance=np.ones(n_chains),
        item_acceptance=np.ones(n_chains),
        priors=GibbsPriors(),
        settings={"link": "logit" if link == "logistic" else link},
        covariate_names=covariate_names,
        covariates=x,
        coefficients=coefficients,
        item_covariance=item_covariance,
    )


def _two_periods(order: list[int] | None = None, *, intercept: bool = True) -> list[GibbsResult]:
    rng = np.random.default_rng(5)
    x_all = np.column_stack([np.ones(12), rng.normal(size=12)])
    names: tuple[str, ...] = ("(intercept)", "x1")
    if not intercept:
        x_all, names = x_all[:, 1:], ("x1",)
    if order is not None:
        x_all, names = x_all[:, order], tuple(names[k] for k in order)
    items = [f"i{j}" for j in range(12)]
    periods = []
    for m, rows in enumerate([range(0, 8), range(4, 12)]):
        period = _synthetic_period(10 + m, [items[j] for j in rows], x_all[list(rows)], names)
        if order is not None:
            # The same draws as with the natural order, with the covariate columns permuted.
            natural = _synthetic_period(
                10 + m, [items[j] for j in rows], x_all[list(rows)][:, np.argsort(order)], names
            )
            assert natural.coefficients is not None
            period = dataclasses.replace(
                natural,
                covariate_names=names,
                covariates=x_all[list(rows)],
                coefficients=natural.coefficients[..., order, :],
            )
        periods.append(period)
    return periods


def test_consensus_population_intercept_in_any_column() -> None:
    """The link moves the level through X c = 1, wherever the column of ones sits."""
    scales, shifts = [1.0, 1.3], [0.0, -0.4]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        first = consensus_population(
            _two_periods(), scales=scales, shifts=shifts, population="periods"
        )
        last = consensus_population(
            _two_periods([1, 0]), scales=scales, shifts=shifts, population="periods"
        )
    np.testing.assert_allclose(last.coefficients, first.coefficients[[1, 0]], rtol=1e-10)
    np.testing.assert_allclose(last.item_mean, first.item_mean, rtol=1e-10)
    np.testing.assert_allclose(last.item_precision, first.item_precision, rtol=1e-10)


def test_consensus_population_argument_checks() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        # The choice of population is checked before any period is processed.
        with pytest.raises(SpecificationError, match="population"):
            consensus_population([], population="pooled")  # type: ignore[arg-type]
        periods = _two_periods()
        mixed = [periods[0], dataclasses.replace(periods[1], settings={"link": "logit"})]
        with pytest.raises(SpecificationError, match="same sampler"):
            consensus_population(mixed, population="periods")
        no_constant = _two_periods(intercept=False)
        with pytest.raises(SpecificationError, match="constant"):
            consensus_population(no_constant, scales=[1.0, 1.3], population="periods")
        # Identity links need no constant.
        consensus_population(no_constant, population="periods")
