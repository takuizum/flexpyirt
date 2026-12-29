"""Consensus of hierarchical item populations: algebra and links (DESIGN.md §49.7–§49.14)."""

from __future__ import annotations

import dataclasses
import warnings
from functools import cache
from typing import Any

import numpy as np
import pytest
from scipy import optimize, stats

from flexpyirt.errors import SpecificationError
from flexpyirt.experimental import ExperimentalWarning, PeriodLinks, link_periods
from flexpyirt.experimental.consensus import _covariance_difference, _target_uncertainty
from flexpyirt.experimental.gibbs import GibbsPriors, GibbsResult
from flexpyirt.experimental.population import (
    ConsensusPopulation,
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


# --- links with uncertainty (DESIGN.md §49.14): exact joint posterior of a Gaussian model --------


def _linked_gaussian_periods(
    seed: int = 0, n_draws: int = 1000
) -> tuple[dict[str, GibbsResult], dict[str, np.ndarray]]:
    r"""Three periods whose posteriors are Gaussian in :math:`(\log a,b)`, and the joint posterior.

    Every period observes its items on its own scale with independent noise and an error common to
    all its items (the sampling error of a scale fixed by the period's own persons). Its draws have
    exactly the mean and covariance of its posterior under its population. The target is the
    posterior of all periods' data with free links (flat prior), found by Gauss–Newton on the
    joint likelihood; it uses no link, no draw and none of the package's code.
    """
    rng = np.random.default_rng(seed)
    n_anchors, n_unique = 10, 6
    n_items = n_anchors + 3 * n_unique
    x = np.column_stack([np.ones(n_items), rng.normal(size=n_items)])
    coef = np.array([[0.2, -0.1], [0.15, 0.5]])
    sigma = np.array([[0.06, 0.02], [0.02, 0.3]])
    xi = x @ coef + rng.multivariate_normal([0.0, 0.0], sigma, n_items)
    scales, shifts = [1.0, 1.2, 0.8], [0.0, 0.4, -0.3]
    results, own_data = {}, []
    for m in range(3):
        items = [
            *range(n_anchors),
            *range(n_anchors + m * n_unique, n_anchors + (m + 1) * n_unique),
        ]
        n = len(items)
        a_link, b_link = scales[m], shifts[m]
        own = np.stack([xi[items, 0] + np.log(a_link), (xi[items, 1] - b_link) / a_link], axis=-1)
        # Coordinates ordered (item, log a / b).
        noise = np.kron(np.eye(n), np.diag([0.07**2, 0.07**2]))
        noise += np.kron(np.ones((n, n)), np.diag([0.02**2, 0.035**2]))
        observed = own.reshape(-1) + np.linalg.cholesky(noise) @ rng.normal(size=2 * n)
        own_coef = coef.copy()
        own_coef[0] += [np.log(a_link), 0.0]
        own_coef[:, 1] /= a_link
        own_coef[0, 1] -= b_link / a_link
        own_sigma = sigma / np.array([[1.0, a_link], [a_link, a_link**2]])
        prior = np.kron(np.eye(n), np.linalg.inv(own_sigma))
        cov = np.linalg.inv(np.linalg.inv(noise) + prior)
        mean = cov @ (np.linalg.solve(noise, observed) + prior @ (x[items] @ own_coef).reshape(-1))
        z = rng.normal(size=(n_draws, 2 * n))
        z -= z.mean(axis=0)
        z = z @ np.linalg.inv(np.linalg.cholesky(np.cov(z.T))).T
        draws = (mean + z @ np.linalg.cholesky(cov).T).reshape(4, -1, n, 2)
        a = np.exp(draws[..., 0])
        shape = draws.shape[:2]
        results[f"p{m}"] = GibbsResult(
            item_names=tuple(f"i{j}" for j in items),
            a=a,
            d=-a * draws[..., 1],
            theta_mean=np.zeros(3),
            theta_sd=np.ones(3),
            theta=None,
            scale_acceptance=np.ones(4),
            item_acceptance=np.ones(4),
            priors=GibbsPriors(),
            settings={"model": "2pl", "link": "logit"},
            covariate_names=("(intercept)", "x1"),
            covariates=x[items],
            coefficients=own_coef + 1e-4 * rng.normal(size=(*shape, 2, 2)),
            item_covariance=np.broadcast_to(own_sigma, (*shape, 2, 2)).copy(),
        )
        own_data.append((items, observed, np.linalg.inv(noise)))

    # Joint mode and curvature over (xi, log A_1, B_1, log A_2, B_2, vec B by coordinate).
    n_xi = 2 * n_items
    par = np.concatenate([xi.reshape(-1), np.zeros(4), coef.T.reshape(-1)])
    par[n_xi : n_xi + 4] = [np.log(1.2), 0.4, np.log(0.8), -0.3]
    omega = np.linalg.inv(sigma)
    for _ in range(20):
        info = np.zeros((par.size, par.size))
        score = np.zeros(par.size)
        for m, (items, observed, weight) in enumerate(own_data):
            log_a, b = (0.0, 0.0) if m == 0 else par[n_xi + 2 * m - 2 : n_xi + 2 * m]
            cur = par[:n_xi].reshape(-1, 2)[items]
            fitted = np.stack([cur[:, 0] + log_a, (cur[:, 1] - b) * np.exp(-log_a)], axis=-1)
            jac = np.zeros((fitted.size, par.size))
            for r, j in enumerate(items):
                jac[2 * r, 2 * j] = 1.0
                jac[2 * r + 1, 2 * j + 1] = np.exp(-log_a)
                if m > 0:
                    jac[2 * r, n_xi + 2 * m - 2] = 1.0
                    jac[2 * r + 1, n_xi + 2 * m - 2] = -fitted[r, 1]
                    jac[2 * r + 1, n_xi + 2 * m - 1] = -np.exp(-log_a)
            info += jac.T @ weight @ jac
            score += jac.T @ weight @ (observed - fitted.reshape(-1))
        for j in range(n_items):
            jac = np.zeros((2, par.size))
            jac[[0, 1], [2 * j, 2 * j + 1]] = 1.0
            jac[0, n_xi + 4 : n_xi + 6] = -x[j]
            jac[1, n_xi + 6 : n_xi + 8] = -x[j]
            info += jac.T @ omega @ jac
            score -= jac.T @ omega @ (jac @ par)
        info[-4:, -4:] += np.eye(4) / 4.0
        score[-4:] -= par[-4:] / 4.0
        par = par + np.linalg.solve(info, score)
    sd = np.sqrt(np.diag(np.linalg.inv(info)))
    return results, {
        "item_mean": par[:n_xi].reshape(-1, 2),
        "item_sd": sd[:n_xi].reshape(-1, 2),
        "coef_mean": par[-4:].reshape(2, 2).T,
        "coef_sd": sd[-4:].reshape(2, 2).T,
    }


def test_target_uncertainty_is_exact_for_shift_links() -> None:
    r"""Shift-only links, exchangeable anchors: the variance of the joint posterior (§49.14)."""
    n_anchors, n_unique, n_periods, noise, common = 12, 6, 3, 0.005, 0.001
    n, n_items = n_anchors + n_unique, n_anchors + n_periods * n_unique
    cov = noise * np.eye(n) + common
    columns = [
        [*range(n_anchors), *range(n_anchors + m * n_unique, n_anchors + (m + 1) * n_unique)]
        for m in range(n_periods)
    ]
    # Joint posterior of the items and the shifts of periods 1, 2 (flat priors).
    info = np.zeros((n_items + 2, n_items + 2))
    for m, items in enumerate(columns):
        design = np.zeros((n, n_items + 2))
        design[range(n), items] = 1.0
        if m > 0:
            design[:, n_items + m - 1] = -1.0
        info += design.T @ np.linalg.solve(cov, design)
    exact = np.diag(np.linalg.inv(info))[:n_items]
    # The link of a draw is minus the mean of its anchors; draws of the reference with exactly
    # the covariance ``cov``.
    z = np.random.default_rng(0).normal(size=(200, n))
    z -= z.mean(axis=0)
    z = z @ np.linalg.inv(np.linalg.cholesky(np.cov(z.T))).T @ np.linalg.cholesky(cov).T
    link = -z[:, :n_anchors].mean(axis=1)
    linked_var = np.var(z + link[:, None], axis=0, ddof=1)
    precision = np.zeros((n_periods, n_items))
    for m, items in enumerate(columns):
        precision[m, items] = 1.0 / linked_var
    combined = 1.0 / precision.sum(axis=0)
    own, own_linked = np.zeros((2, 200, n_items, 1))
    own[:, columns[0], 0], own_linked[:, columns[0], 0] = z, z + link[:, None]
    shifts = np.broadcast_to(-link[None, :, None, None], (n_periods, 200, n_items, 1))
    total, linked = _target_uncertainty(
        (combined * precision)[..., None, None], shifts, 0, own, own_linked
    )
    corrected = combined + _covariance_difference(total, linked)[:, 0, 0]
    np.testing.assert_allclose(corrected, exact, rtol=1e-10)
    # Left out, as stage 2 does: the reference unlinked, the others linked.
    precision[0, columns[0]] = 1.0 / (noise + common)
    ignored = np.sqrt(1.0 / precision.sum(axis=0) / exact)
    np.testing.assert_allclose(ignored[[0, -1]], [0.750, 0.890], atol=5e-4)


@cache
def _exact_case() -> tuple[dict[str, GibbsResult], PeriodLinks, dict[str, np.ndarray]]:
    results, target = _linked_gaussian_periods()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        links = link_periods(results, purification_fraction=0.0)
    return results, links, target


def _with_links(results: dict[str, GibbsResult], links: PeriodLinks) -> ConsensusPopulation:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        return consensus_population(results, links=links)


def _identity(constants: dict[Any, np.ndarray]) -> dict[Any, np.ndarray]:
    return {k: np.tile([1.0, 0.0], (len(v), 1)) for k, v in constants.items()}


def test_links_carry_their_uncertainty_as_the_exact_joint_posterior() -> None:
    """Item and coefficient SDs with ``links=`` against the joint posterior with free links."""
    results, links, target = _exact_case()
    out = _with_links(results, links)
    order = [out.item_names.index(f"i{j}") for j in range(28)]
    ratio = out.item_sd[order] / target["item_sd"]
    assert np.all((ratio > 0.93) & (ratio < 1.10)), ratio
    z = (out.item_mean[order] - target["item_mean"]) / target["item_sd"]
    assert np.abs(z).max() < 0.8, z
    sd = np.sqrt(np.diag(np.linalg.inv(out.coefficient_precision))).reshape(2, 2).T
    # Above 1: the consensus does not know Sigma, the target does.
    assert np.all((sd / target["coef_sd"] > 0.9) & (sd / target["coef_sd"] < 1.2)), sd
    # Without the uncertainty of the reference's means the anchors are overconfident.
    ignored = dataclasses.replace(links, reference_constants=_identity(links.reference_constants))
    without = _with_links(results, ignored).item_sd[order] / target["item_sd"]
    assert np.all(without[:10, 1] < 0.8), without[:10]


def test_links_without_uncertainty_equal_fixed_constants() -> None:
    results, links, _ = _exact_case()
    fixed = dataclasses.replace(
        links,
        constants={k: np.tile(v.mean(axis=0), (len(v), 1)) for k, v in links.constants.items()},
        reference_constants=_identity(links.reference_constants),
    )
    means = {**{k: v.mean(axis=0) for k, v in links.constants.items()}, "p0": np.array([1.0, 0.0])}
    out = _with_links(results, fixed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        plain = consensus_population(
            results,
            scales=[means[k][0] for k in results],
            shifts=[means[k][1] for k in results],
        )
    for name in ("item_mean", "item_precision", "coefficients", "coefficient_precision"):
        np.testing.assert_allclose(getattr(out, name), getattr(plain, name), rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(out.item_covariance, plain.item_covariance, rtol=1e-10)


def test_links_argument_checks() -> None:
    results, links, _ = _exact_case()
    bad: list[tuple[Any, dict[str, Any], str]] = [
        (results, {"links": links, "scales": [1.0] * 3}, "not both"),
        (list(results.values()), {"links": links}, "mapping"),
        (results, {"links": links.constants}, "link_periods"),
        ({**results, "p9": results["p0"]}, {"links": links}, "periods"),
        (
            results,
            {
                "links": dataclasses.replace(
                    links, draw_index={k: v[:-1] for k, v in links.draw_index.items()}
                )
            },
            "do not match",
        ),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        for periods, kwargs, match in bad:
            with pytest.raises(SpecificationError, match=match):
                consensus_population(periods, **kwargs)
