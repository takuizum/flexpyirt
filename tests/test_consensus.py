r"""Consensus calibration, stage 2 (DESIGN.md §47.11–§47.19; VALIDATION.md V102).

No reference implementation exists. (a) The combination algebra against NumPy and a conjugate
linear–Gaussian model; (b) the per-draw links against :func:`flexpyirt.link` on fits fixed at single
draws, exact recovery of known constants, the probit criterion against NumPy, and the screening;
(c) and (d), marked slow, against one pooled multiple-group Gibbs fit and under anchor drift.
"""

from __future__ import annotations

import dataclasses
import warnings
from functools import cache
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from flexpyirt import Model, TwoPL, link
from flexpyirt._linking import LinkingFamily, LinkingProblem, linking_criterion
from flexpyirt.errors import (
    ConvergenceWarning,
    IdentificationError,
    NotPositiveDefiniteWarning,
    SpecificationError,
)
from flexpyirt.experimental import (
    ConsensusResult,
    ExperimentalWarning,
    GibbsPriors,
    GibbsResult,
    _consensus,
    consensus_calibration,
    gibbs_logistic_2pl,
    link_periods,
)
from flexpyirt.experimental.consensus import mean_sigma_purification
from flexpyirt.items import DichotomousKernel
from tests.test_m5_linking import _make_fixed_fit

# --- helpers -----------------------------------------------------------------------------------


def _fake_result(
    names: list[str],
    draws: np.ndarray,
    *,
    link_fn: str = "logit",
    priors: GibbsPriors | None = None,
) -> GibbsResult:
    """A ``GibbsResult`` holding given (n_chains, n_draws, n_items, 2) draws of ``(a, d)``."""
    n_chains = draws.shape[0]
    return GibbsResult(
        item_names=tuple(names),
        a=np.ascontiguousarray(draws[..., 0]),
        d=np.ascontiguousarray(draws[..., 1]),
        theta_mean=np.zeros(3),
        theta_sd=np.ones(3),
        theta=None,
        scale_acceptance=np.zeros(n_chains),
        item_acceptance=np.zeros(n_chains),
        priors=GibbsPriors() if priors is None else priors,
        settings={"model": "2pl", "link": link_fn},
    )


def _gaussian_draws(
    rng: np.random.Generator, mean: np.ndarray, sd: float, shape: tuple[int, int]
) -> np.ndarray:
    """Independent normal draws around ``mean`` (J, 2): shape (C, T, J, 2)."""
    return mean + sd * rng.standard_normal((*shape, *mean.shape))


def _to_source_scale(params: np.ndarray, a_const: float, b_const: float) -> np.ndarray:
    r"""Reference-scale :math:`(a, d)` on a scale with :math:`\theta_{\mathrm{ref}}=A\theta+B`."""
    slope = params[..., 0] * a_const
    return np.stack([slope, params[..., 1] + params[..., 0] * b_const], axis=-1)


def _bank(n_items: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.uniform(0.8, 2.0, n_items), rng.normal(0.0, 1.0, n_items)])


def _quiet(**kwargs: Any) -> ConsensusResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        return consensus_calibration(**kwargs)


# --- (a) the combination algebra ---------------------------------------------------------------


def _random_spd(rng: np.random.Generator, size: tuple[int, ...], dim: int, scale: float) -> Any:
    raw = rng.standard_normal((*size, dim, dim))
    return scale * (raw @ np.swapaxes(raw, -1, -2) + dim * np.eye(dim))


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_combine_gaussian_matches_numpy_loop(dim: int) -> None:
    rng = np.random.default_rng(dim)
    n_periods, n_items = 4, 7
    means = rng.standard_normal((n_periods, n_items, dim))
    priors = _random_spd(rng, (n_periods, n_items), dim, 0.1)
    precisions = priors + _random_spd(rng, (n_periods, n_items), dim, 1.0)
    prior_means = rng.standard_normal((n_periods, n_items, dim))
    consensus_mean = rng.standard_normal((n_items, dim))
    consensus_precision = _random_spd(rng, (n_items,), dim, 0.1)
    present = rng.random((n_periods, n_items)) < 0.6
    present[0] = True
    means[~present] = np.nan  # absent entries must be ignored, NaN included
    precisions[~present] = np.nan

    mean, precision, ok = _consensus.combine_gaussian(
        *(
            jnp.asarray(x)
            for x in (
                means,
                precisions,
                prior_means,
                priors,
                consensus_mean,
                consensus_precision,
                present,
            )
        )
    )
    assert np.all(np.asarray(ok))
    for j in range(n_items):
        lam = consensus_precision[j].copy()
        shift = consensus_precision[j] @ consensus_mean[j]
        for m in range(n_periods):
            if present[m, j]:
                lam += precisions[m, j] - priors[m, j]
                shift += precisions[m, j] @ means[m, j] - priors[m, j] @ prior_means[m, j]
        np.testing.assert_allclose(np.asarray(precision)[j], lam, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            np.asarray(mean)[j], np.linalg.solve(lam, shift), rtol=1e-10, atol=1e-12
        )


def test_combine_gaussian_committee_machine_reduction() -> None:
    """One prior everywhere: :math:`\\Lambda_c=\\sum_m\\Lambda_m-(M-1)\\Omega` (Tresp, 2000)."""
    rng = np.random.default_rng(1)
    n_periods, n_items = 3, 5
    omega = np.diag([1.0, 0.25])
    prior_mean = np.array([1.0, 0.0])
    precisions = omega + _random_spd(rng, (n_periods, n_items), 2, 1.0)
    means = rng.standard_normal((n_periods, n_items, 2))
    full = np.ones((n_periods, n_items), dtype=bool)
    mean, precision, _ = _consensus.combine_gaussian(
        jnp.asarray(means),
        jnp.asarray(precisions),
        jnp.asarray(np.broadcast_to(prior_mean, (n_periods, n_items, 2))),
        jnp.asarray(np.broadcast_to(omega, (n_periods, n_items, 2, 2))),
        jnp.asarray(np.broadcast_to(prior_mean, (n_items, 2))),
        jnp.asarray(np.broadcast_to(omega, (n_items, 2, 2))),
        jnp.asarray(full),
    )
    expected = precisions.sum(axis=0) - (n_periods - 1) * omega
    np.testing.assert_allclose(np.asarray(precision), expected, rtol=1e-12)
    shift = np.einsum("mjpq,mjq->jp", precisions, means) - (n_periods - 1) * omega @ prior_mean
    np.testing.assert_allclose(
        np.asarray(mean), np.linalg.solve(expected, shift[..., None])[..., 0], rtol=1e-10
    )


def test_combine_gaussian_is_exact_for_conjugate_gaussian_model() -> None:
    r"""Linear regression with known noise: the combination is the full-data posterior.

    Each period has its own Gaussian prior; the per-period posteriors are exact, so the product of
    the likelihoods times the consensus prior is the posterior of all the data under that prior.
    """
    rng = np.random.default_rng(2)
    dim, n_periods = 2, 3
    beta = np.array([1.2, -0.4])
    designs = [rng.standard_normal((n, dim)) for n in (30, 50, 20)]
    ys = [x @ beta + rng.standard_normal(x.shape[0]) for x in designs]
    prior_means = rng.standard_normal((n_periods, dim))
    prior_precisions = _random_spd(rng, (n_periods,), dim, 0.2)
    means, precisions = [], []
    for x, y, m0, om in zip(designs, ys, prior_means, prior_precisions, strict=True):
        lam = om + x.T @ x
        precisions.append(lam)
        means.append(np.linalg.solve(lam, om @ m0 + x.T @ y))
    star_mean, star_precision = np.array([0.5, 0.5]), np.eye(dim) * 0.3
    mean, precision, ok = _consensus.combine_gaussian(
        jnp.asarray(np.array(means)[:, None]),
        jnp.asarray(np.array(precisions)[:, None]),
        jnp.asarray(prior_means[:, None]),
        jnp.asarray(prior_precisions[:, None]),
        jnp.asarray(star_mean[None]),
        jnp.asarray(star_precision[None]),
        jnp.ones((n_periods, 1), dtype=bool),
    )
    x_all, y_all = np.vstack(designs), np.concatenate(ys)
    lam_all = star_precision + x_all.T @ x_all
    np.testing.assert_allclose(np.asarray(precision)[0], lam_all, rtol=1e-12)
    np.testing.assert_allclose(
        np.asarray(mean)[0],
        np.linalg.solve(lam_all, star_precision @ star_mean + x_all.T @ y_all),
        rtol=1e-10,
    )
    assert bool(np.asarray(ok)[0])


def test_combine_gaussian_falls_back_to_prior_when_not_positive_definite() -> None:
    omega = np.diag([1.0, 0.25])
    # Slope precisions 0.5 + 0.1 + 0.1 - 3 * 1 + 1 < 0: not positive definite.
    precisions = np.array([[np.diag([0.5, 2.0])], [np.diag([0.1, 2.0])], [np.diag([0.1, 2.0])]])
    means = np.zeros((3, 1, 2))
    mean, precision, ok = _consensus.combine_gaussian(
        jnp.asarray(means),
        jnp.asarray(precisions),
        jnp.zeros((3, 1, 2)),
        jnp.asarray(np.broadcast_to(omega, (3, 1, 2, 2))),
        jnp.asarray([[1.0, 0.0]]),
        jnp.asarray(omega[None]),
        jnp.ones((3, 1), dtype=bool),
    )
    assert not bool(np.asarray(ok)[0])
    np.testing.assert_array_equal(np.asarray(mean)[0], [1.0, 0.0])
    np.testing.assert_array_equal(np.asarray(precision)[0], omega)


# --- (b) per-draw links ------------------------------------------------------------------------


def _default_grid() -> tuple[np.ndarray, np.ndarray]:
    nodes = np.linspace(-6.0, 6.0, 61)
    weights = stats.norm.pdf(nodes)
    return nodes, weights / weights.sum()


@cache
def _two_periods(seed: int = 3) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Reference and second-period draws of 12 shared items, period 2 on another scale."""
    rng = np.random.default_rng(seed)
    names = [f"item{j}" for j in range(12)]
    bank = _bank(12, seed)
    ref = _gaussian_draws(rng, bank, 0.08, (2, 60))
    other = _gaussian_draws(rng, _to_source_scale(bank, 1.3, 0.4), 0.08, (2, 60))
    return names, bank, ref, other


@pytest.mark.parametrize(
    ("loss", "kwargs"),
    [("squared", {}), ("pseudo_huber", {"huber_scale": 0.03}), ("power", {"smoothing": 1e-3})],
)
def test_per_draw_links_match_link_on_fixed_fits(loss: str, kwargs: dict[str, Any]) -> None:
    names, _, ref, other = _two_periods()
    result = _quiet(
        results={"p1": _fake_result(names, ref), "p2": _fake_result(names, other)},
        n_link_draws=3,
        target_uncertainty=False,  # needs more than 3 draws; the links are what is tested
        loss=loss,
        rhat_threshold=10.0,
        purification_fraction=0.0,
        **kwargs,
    )
    nodes, weights = _default_grid()
    model = Model.from_items({name: TwoPL() for name in names})
    ref_mean = ref.mean(axis=(0, 1))
    target = _make_fixed_fit(model, dict(zip(names, ref_mean, strict=True)), seed=1)
    flat = other.reshape(-1, 12, 2)
    positions = np.round(np.linspace(0, flat.shape[0] - 1, 3)).astype(int)
    for s, position in enumerate(positions):
        source = _make_fixed_fit(model, dict(zip(names, flat[position], strict=True)), seed=2)
        ref_link = link(
            source,
            target,
            method="haebara",
            nodes=nodes,
            weights=weights,
            loss=loss,  # type: ignore[arg-type]
            **kwargs,
        )
        np.testing.assert_allclose(
            result.links["p2"][s], [ref_link.A, ref_link.B], rtol=0, atol=1e-8
        )
        linked = result.linked_draws["p2"][s]
        np.testing.assert_allclose(
            linked[:, 0], flat[position, :, 0] / ref_link.A, rtol=1e-12, atol=1e-8
        )
    assert result.link_converged["p2"].all()


@pytest.mark.parametrize("loss", ["squared", "pseudo_huber"])
@pytest.mark.parametrize("link_fn", ["logit", "probit"])
def test_per_draw_links_recover_exact_constants(link_fn: str, loss: str) -> None:
    """Draws that are exact images of the reference's means link back exactly, both losses."""
    rng = np.random.default_rng(4)
    names = [f"item{j}" for j in range(10)]
    ref = _gaussian_draws(rng, _bank(10, 4), 0.1, (2, 40))
    ref_mean = ref.mean(axis=(0, 1))
    constants = np.column_stack([rng.uniform(0.7, 1.5, 6), rng.normal(0.0, 0.5, 6)])
    other = np.stack([_to_source_scale(ref_mean, a, b) for a, b in constants])[None]
    result = _quiet(
        results={
            "p1": _fake_result(names, ref, link_fn=link_fn),
            "p2": _fake_result(names, other, link_fn=link_fn),
        },
        n_link_draws=None,
        loss=loss,
        rhat_threshold=1e6,
        purification_fraction=0.0,
    )
    np.testing.assert_allclose(result.links["p2"], constants, atol=1e-8)
    np.testing.assert_allclose(
        result.linked_draws["p2"], np.broadcast_to(ref_mean, (6, 10, 2)), atol=1e-8
    )


def test_probit_criterion_matches_numpy() -> None:
    rng = np.random.default_rng(5)
    target, source = _bank(6, 5), _bank(6, 6)
    nodes, weights = _default_grid()
    problem = LinkingProblem(
        families=(
            LinkingFamily(
                kernel=_consensus.ProbitKernel(),
                src_params=jnp.asarray(source),
                tgt_params=jnp.asarray(target),
                src_free_index=jnp.full((6, 2), -1, dtype=jnp.int32),
                tgt_free_index=jnp.full((6, 2), -1, dtype=jnp.int32),
            ),
        ),
        tgt_nodes=jnp.asarray(nodes),
        tgt_weights=jnp.asarray(weights),
        src_nodes=jnp.asarray(nodes),
        src_weights=jnp.asarray(weights),
    )
    for a_const, b_const in rng.uniform([0.6, -1.0], [1.6, 1.0], (4, 2)):
        value = linking_criterion(
            jnp.asarray([a_const, b_const]),
            jnp.zeros(0),
            jnp.zeros(0),
            problem,
            method="haebara",
            symmetric=False,
            loss="pseudo_huber",
            loss_params=jnp.asarray([0.03, 0.0]),
        )
        moved = (nodes - b_const) / a_const
        p_tgt = stats.norm.cdf(nodes[:, None] * target[:, 0] + target[:, 1])
        p_src = stats.norm.cdf(moved[:, None] * source[:, 0] + source[:, 1])
        diff = p_tgt - p_src
        rho = 2 * 0.03**2 * (np.sqrt(1 + (diff / 0.03) ** 2) - 1)
        expected = float(np.sum(weights[:, None] * 2 * rho))  # both categories, same |diff|
        np.testing.assert_allclose(float(value), expected, rtol=1e-12)


def test_transform_draws_matches_transform_kernel_params() -> None:
    from flexpyirt._linking import transform_kernel_params

    rng = np.random.default_rng(6)
    draws = np.column_stack([rng.uniform(0.5, 2, 5), rng.normal(size=5)])[None]
    constants = np.array([[1.3, -0.4]])
    out = np.asarray(_consensus.transform_draws(jnp.asarray(draws), jnp.asarray(constants)))
    for j in range(5):
        expected = transform_kernel_params(
            DichotomousKernel(), jnp.asarray(draws[0, j]), jnp.asarray(1.3), jnp.asarray(-0.4)
        )
        np.testing.assert_allclose(out[0, j], np.asarray(expected), rtol=1e-14)


# --- screening ---------------------------------------------------------------------------------


def test_purification_drops_drifted_anchors() -> None:
    rng = np.random.default_rng(7)
    target = rng.normal(0, 1, 20)
    source = (target - 0.3) / 1.2 + rng.normal(0, 0.02, 20)
    source[[3, 11]] += 1.0  # drifted
    kept, residual = mean_sigma_purification(source, target, fraction=0.1, max_iterations=5)
    assert kept.sum() == 18
    assert not kept[3] and not kept[11]
    assert residual[3] > 0.5 and residual[11] > 0.5


def test_purification_keeps_fixed_size_and_skips_small_sets() -> None:
    rng = np.random.default_rng(8)
    target = rng.normal(0, 1, 25)
    source = target + rng.normal(0, 0.05, 25)
    kept, _ = mean_sigma_purification(source, target, fraction=0.1, max_iterations=5)
    assert kept.sum() == 23  # floor(2.5) excluded, never more
    kept, _ = mean_sigma_purification(source[:9], target[:9], fraction=0.1, max_iterations=5)
    assert kept.all()
    kept, _ = mean_sigma_purification(source, target, fraction=0.0, max_iterations=5)
    assert kept.all()


def test_screening_drops_unconverged_and_drifted_anchors() -> None:
    rng = np.random.default_rng(9)
    names = [f"item{j}" for j in range(12)]
    bank = _bank(12, 9)
    ref = _gaussian_draws(rng, bank, 0.05, (4, 100))
    shifted = _to_source_scale(bank, 1.1, 0.2)
    shifted[5, 1] += 1.5  # item5 drifted in period 2
    other = _gaussian_draws(rng, shifted, 0.05, (4, 100))
    other[0, :, 2, 1] += 1.0  # item2: one chain apart, R-hat far above 1.05
    with pytest.warns(ConvergenceWarning, match="R-hat above 1.05.*'p2': item2$"):
        result = _quiet(
            results={"p1": _fake_result(names, ref), "p2": _fake_result(names, other)},
            n_link_draws=20,
        )
    assert result.rhat[1, names.index("item2")].max() > 1.05
    assert np.nanmax(np.delete(result.rhat, names.index("item2"), axis=1)) < 1.05
    table = result.screening.set_index("item")
    assert table.loc["item2", "reason"] == "rhat"
    assert table.loc["item5", "reason"] == "purification"
    assert table["used"].sum() == 10  # 11 pass R-hat, floor(1.1) = 1 purged
    assert result.anchors["p2"] == tuple(table.index[table["used"]])
    assert "item2" not in result.anchors["p2"] and "item5" not in result.anchors["p2"]
    assert result.present[:, names.index("item2")].all()  # still combined


# --- the pipeline ------------------------------------------------------------------------------


def test_reference_only_item_keeps_its_own_posterior() -> None:
    rng = np.random.default_rng(10)
    bank = _bank(8, 10)
    names_ref = [f"item{j}" for j in range(8)]
    names_new = [f"item{j}" for j in range(2, 8)] + ["new1", "new2"]
    ref = _gaussian_draws(rng, bank, 0.1, (2, 200))
    new_bank = np.vstack([_to_source_scale(bank[2:], 0.9, -0.3), [[1.0, 0.5], [1.4, -0.2]]])
    other = _gaussian_draws(rng, new_bank, 0.1, (2, 200))
    result = _quiet(
        results={"2024": _fake_result(names_ref, ref), "2025": _fake_result(names_new, other)},
    )
    assert result.item_names == (*names_ref, "new1", "new2")
    flat = ref.reshape(-1, 8, 2)
    for j in (0, 1):
        np.testing.assert_allclose(result.mean[j], flat[:, j].mean(axis=0), rtol=1e-10)
        np.testing.assert_allclose(result.cov[j], np.cov(flat[:, j].T), rtol=1e-8)
    assert result.present.sum(axis=0).tolist() == [1, 1, 2, 2, 2, 2, 2, 2, 1, 1]
    assert np.all(np.isnan(result.period_mean[0, -2:]))
    summary = result.summary()
    assert summary.shape == (20, 6)
    assert summary.loc[("a", "new1"), "n_periods"] == 1
    # Period 2's prior is mapped by its mean link (DESIGN.md §47.17).
    a_bar, b_bar = result.links["2025"].mean(axis=0)
    transform = np.array([[1 / a_bar, 0.0], [-b_bar / a_bar, 1.0]])
    np.testing.assert_allclose(result.prior_mean[1], transform @ [1.0, 0.0], rtol=1e-12)
    inverse = np.linalg.inv(transform)
    np.testing.assert_allclose(
        result.prior_precision[1], inverse.T @ np.diag([1.0, 0.25]) @ inverse, rtol=1e-12
    )


def test_fallback_warns_and_returns_prior() -> None:
    rng = np.random.default_rng(11)
    names = [f"item{j}" for j in range(6)]
    bank = _bank(6, 11)
    ref = _gaussian_draws(rng, bank, 0.1, (2, 100))
    other = _gaussian_draws(rng, bank, 0.1, (2, 100))
    # item0 in both periods: posteriors wider than the slope prior N(1, 1) -> not PD.
    ref[..., 0, 0] = 1.0 + 3.0 * rng.standard_normal(ref.shape[:2])
    other[..., 0, 0] = 1.0 + 3.0 * rng.standard_normal(other.shape[:2])
    with pytest.warns(NotPositiveDefiniteWarning, match="item0"):
        result = _quiet(
            results={"p1": _fake_result(names, ref), "p2": _fake_result(names, other)},
            anchors=names[1:],
        )
    assert result.fallback.tolist() == [True] + [False] * 5
    np.testing.assert_array_equal(result.mean[0], [1.0, 0.0])
    np.testing.assert_allclose(result.cov[0], np.diag([1.0, 4.0]))


def test_warns_experimental_and_validates() -> None:
    names, _, ref, other = _two_periods()
    good = {"p1": _fake_result(names, ref), "p2": _fake_result(names, other)}
    with pytest.warns(ExperimentalWarning):
        consensus_calibration(good, n_link_draws=4)
    bad_cases: list[tuple[dict[str, Any], type[Exception], str]] = [
        ({"results": {"p1": good["p1"]}}, SpecificationError, "at least two"),
        (
            {"results": {**good, "p3": _fake_result(names, other, link_fn="probit")}},
            SpecificationError,
            "same link",
        ),
        ({"results": good, "reference": "p9"}, SpecificationError, "reference"),
        ({"results": good, "anchors": ["item0"]}, IdentificationError, "1 anchor"),
        ({"results": good, "n_link_draws": 2}, SpecificationError, "n_link_draws"),
        ({"results": good, "purification_fraction": 1.0}, SpecificationError, "purification"),
        ({"results": good, "rhat_threshold": 1.0}, SpecificationError, "rhat_threshold"),
        ({"results": good, "huber_scale": 0.1, "loss": "squared"}, SpecificationError, "huber"),
        ({"results": good, "weights": [1.0, 2.0]}, SpecificationError, "nodes"),
        ({"results": {"p1": good["p1"], "p2": "x"}}, SpecificationError, "GibbsResult"),
    ]
    for kwargs, error, match in bad_cases:
        with pytest.raises(error, match=match):
            _quiet(**kwargs)
    three_pl = _fake_result(names, ref)
    three_pl.settings["model"] = "3pl"
    with pytest.raises(SpecificationError, match="2PL"):
        _quiet(results={"p1": three_pl, "p2": good["p2"]})
    rasch = _fake_result(names, ref)
    rasch.settings["model"] = "rasch"
    with pytest.raises(SpecificationError, match="same model"):
        _quiet(results={"p1": rasch, "p2": good["p2"]})
    hierarchical = dataclasses.replace(_fake_result(names, ref), coefficients=np.zeros((4, 1, 2)))
    with pytest.raises(SpecificationError, match="consensus_population"):
        _quiet(results={"p1": hierarchical, "p2": good["p2"]})


def test_link_periods_matches_consensus_calibration() -> None:
    names, _, ref, other = _two_periods()
    results = {"p1": _fake_result(names, ref), "p2": _fake_result(names, other)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        links = link_periods(results, n_link_draws=20)
    consensus = _quiet(results=results, n_link_draws=20)
    np.testing.assert_array_equal(links.constants["p2"], consensus.links["p2"])
    assert links.anchors == consensus.anchors
    # The reference's own links scatter around the identity, one per linked draw.
    own = links.reference_constants["p2"]
    assert own.shape == (20, 2) and links.draw_index["p1"].shape == (20,)
    np.testing.assert_allclose(own.mean(axis=0), [1.0, 0.0], atol=0.05)
    row = links.summary().loc[["p2"]]
    np.testing.assert_allclose(row["A"].to_numpy(dtype=float), links.constants["p2"][:, 0].mean())
    assert row["target_sd_B"].to_numpy(dtype=float)[0] > 0.0


def test_target_uncertainty_matches_the_joint_posterior() -> None:
    r"""Item SDs against the joint posterior with free links (DESIGN.md §47.21).

    Three periods observe :math:`(a_j,d_j)` on their own scales with independent errors and errors
    common to all items (a shift and a stretch of the period's scale); the draws have exactly the
    moments of each period's posterior. The target is found by Gauss–Newton on the joint
    likelihood with free links and one prior, without any link or draw.
    """
    rng = np.random.default_rng(4)
    n_anchors, n_unique = 10, 5
    n_items = n_anchors + 3 * n_unique
    bank = np.column_stack([rng.uniform(0.8, 1.8, n_items), rng.normal(size=n_items)])
    constants = [(1.0, 0.0), (1.2, 0.4), (0.8, -0.3)]
    priors = GibbsPriors()
    prior_mean = np.array([priors.slope_mean, priors.intercept_mean])
    prior_precision = np.diag([priors.slope_sd**-2, priors.intercept_sd**-2])
    results, data = {}, []
    for m, (a_const, b_const) in enumerate(constants):
        items = [
            *range(n_anchors),
            *range(n_anchors + m * n_unique, n_anchors + (m + 1) * n_unique),
        ]
        n = len(items)
        own = _to_source_scale(bank[items], a_const, b_const)
        # The scale error theta -> (1 + e1) theta + e2 moves (a, d) by (a e1, a e2).
        common = np.stack([np.outer(own[:, 0], [1.0, 0.0]), np.outer(own[:, 0], [0.0, 1.0])], -1)
        common = common.reshape(2 * n, 2)
        noise = 0.07**2 * np.eye(2 * n) + common @ np.diag([0.02**2, 0.035**2]) @ common.T
        observed = own.reshape(-1) + np.linalg.cholesky(noise) @ rng.normal(size=2 * n)
        weight, prior = np.linalg.inv(noise), np.kron(np.eye(n), prior_precision)
        cov = np.linalg.inv(weight + prior)
        mean = cov @ (weight @ observed + prior @ np.tile(prior_mean, n))
        z = rng.normal(size=(1000, 2 * n))
        z -= z.mean(axis=0)
        z = z @ np.linalg.inv(np.linalg.cholesky(np.cov(z.T))).T
        draws = (mean + z @ np.linalg.cholesky(cov).T).reshape(4, 250, n, 2)
        results[f"p{m}"] = _fake_result([f"i{j}" for j in items], draws)
        data.append((items, observed, weight))

    par = np.concatenate([bank.reshape(-1), np.ravel(constants[1:])])
    for _ in range(20):
        info = np.zeros((par.size, par.size))
        score = np.zeros(par.size)
        for m, (items, observed, weight) in enumerate(data):
            start = 2 * n_items + 2 * (m - 1)
            a_const, b_const = (1.0, 0.0) if m == 0 else par[start : start + 2]
            cur = par[: 2 * n_items].reshape(-1, 2)[items]
            jac = np.zeros((2 * len(items), par.size))
            for r, j in enumerate(items):
                jac[2 * r, 2 * j] = a_const
                jac[2 * r + 1, [2 * j, 2 * j + 1]] = b_const, 1.0
                if m > 0:
                    jac[2 * r, start] = cur[r, 0]
                    jac[2 * r + 1, start + 1] = cur[r, 0]
            residual = observed - _to_source_scale(cur, a_const, b_const).reshape(-1)
            info += jac.T @ weight @ jac
            score += jac.T @ weight @ residual
        prior = np.kron(np.eye(n_items), prior_precision)
        info[: 2 * n_items, : 2 * n_items] += prior
        score[: 2 * n_items] += prior @ (np.tile(prior_mean, n_items) - par[: 2 * n_items])
        par = par + np.linalg.solve(info, score)
    target_mean = par[: 2 * n_items].reshape(-1, 2)
    target_sd = np.sqrt(np.diag(np.linalg.inv(info))[: 2 * n_items]).reshape(-1, 2)

    ratios = {}
    for flag in (True, False):
        out = _quiet(
            results=results, n_link_draws=1000, purification_fraction=0.0, target_uncertainty=flag
        )
        order = [out.item_names.index(f"i{j}") for j in range(n_items)]
        sd = np.sqrt(np.diagonal(out.cov, axis1=1, axis2=2))[order]
        ratios[flag] = sd / target_sd
        assert np.abs((out.mean[order] - target_mean) / target_sd).max() < 0.8
    assert np.all((ratios[True] > 0.9) & (ratios[True] < 1.12)), ratios[True]
    assert np.median(ratios[False][:n_anchors, 1]) < 0.8, ratios[False][:n_anchors]


def test_unconverged_links_warn() -> None:
    names, _, ref, other = _two_periods()
    with pytest.warns(ConvergenceWarning, match="did not converge"):
        _quiet(
            results={"p1": _fake_result(names, ref), "p2": _fake_result(names, other)},
            n_link_draws=4,
            max_iter=1,
            loss="squared",
        )


def test_multiple_group_periods_use_the_items_of_the_reference_group() -> None:
    """The items are common to the groups, so the groups change nothing (DESIGN.md §47.22)."""
    names, _, ref, other = _two_periods()
    one = {"p1": _fake_result(names, ref), "p2": _fake_result(names, other)}
    several = {
        label: dataclasses.replace(
            result,
            group_names=("a", "b"),
            group_mean=np.full((2, 60, 2), 0.5),
            group_sd=np.full((2, 60, 2), 1.3),
        )
        for label, result in one.items()
    }
    expected, out = (_quiet(results=r, n_link_draws=30) for r in (one, several))
    np.testing.assert_array_equal(out.mean, expected.mean)
    np.testing.assert_array_equal(out.cov, expected.cov)
    np.testing.assert_array_equal(out.links["p2"], expected.links["p2"])
    with pytest.warns(ExperimentalWarning):
        links = link_periods(several, n_link_draws=30)
    np.testing.assert_array_equal(links.constants["p2"], expected.links["p2"])


# --- (c), (d): simulations against a pooled fit and under drift (slow) -------------------------
# The design of studies/consensus_calibration.py (DESIGN.md §47.19, §47.20): 12 anchors in every
# period, 6 unique items per period, 1,000 persons per period, populations N(0, 1), N(0.4, 1.2^2),
# N(-0.3, 0.8^2); the true links of periods 2 and 3 are (1.2, 0.4) and (0.8, -0.3). Every Gibbs fit
# must have converged (largest R-hat below 1.05), or the comparison means nothing.

_SETTINGS: dict[str, Any] = {"n_chains": 4, "n_warmup": 500, "n_draws": 500}


def _fit_periods(frames: list[pd.DataFrame], seed: int) -> dict[str, GibbsResult]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        fits = {
            f"p{m + 1}": gibbs_logistic_2pl(frame, key=jax.random.key(1000 * seed + m), **_SETTINGS)
            for m, frame in enumerate(frames)
        }
    for label, fit in fits.items():
        assert fit.summary()["rhat"].max() < 1.05, label
    return fits


@pytest.mark.slow
def test_robust_screened_link_recovers_scale_under_drift() -> None:
    """V102d: 3 of 12 anchors of period 2 drift by +-1 in difficulty (study replication 1)."""
    from studies.consensus_calibration import simulate

    seed = 101
    drift = {1: 1.0, 3: -1.0, 5: 1.0}
    frames, bank, names = simulate(seed, 1000, 12, 6, drift)
    fits = _fit_periods(frames, seed)
    robust = _quiet(results=fits)
    squared = _quiet(results=fits, loss="squared", purification_fraction=0.0)
    truth = np.array([1.2, 0.4])
    error_robust = np.abs(robust.links["p2"].mean(axis=0) - truth)
    error_squared = np.abs(squared.links["p2"].mean(axis=0) - truth)
    assert error_robust[0] < 0.1 and error_robust[0] < error_squared[0], (
        error_robust,
        error_squared,
    )
    unique = [names.index(f"U1_{j}") for j in range(6)]
    rmse_robust = np.sqrt(np.mean((robust.mean[unique, 0] - bank[unique, 0]) ** 2))
    rmse_squared = np.sqrt(np.mean((squared.mean[unique, 0] - bank[unique, 0]) ** 2))
    assert rmse_robust < rmse_squared, (rmse_robust, rmse_squared)


@pytest.mark.slow
def test_multiple_group_periods_against_the_pooled_fit() -> None:
    """V102f: two periods of two groups against one fit of the four groups (DESIGN.md §47.22)."""
    rng = np.random.default_rng(12)
    n_anchors, n_unique, n_persons = 12, 6, 800
    n_items = n_anchors + 2 * n_unique
    bank = np.column_stack([rng.uniform(0.8, 2.0, n_items), rng.normal(0.0, 1.0, n_items)])
    names = [f"i{j}" for j in range(n_items)]
    # Period 2's reference group is N(0.4, 1.2^2) on period 1's scale: the link is (1.2, 0.4).
    populations = {"p1": [(0.0, 1.0), (0.5, 0.9)], "p2": [(0.4, 1.2), (-0.2, 1.0)]}
    fits, frames, labels = {}, [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        for m, (label, groups) in enumerate(populations.items()):
            start = n_anchors + m * n_unique
            items = [*range(n_anchors), *range(start, start + n_unique)]
            theta = np.concatenate([rng.normal(mu, sd, n_persons) for mu, sd in groups])
            prob = 1.0 / (1.0 + np.exp(-(theta[:, None] * bank[items, 0] + bank[items, 1])))
            frame = pd.DataFrame(
                (rng.random(prob.shape) < prob).astype(float), columns=[names[j] for j in items]
            )
            group = np.repeat(["r", "f"], n_persons)
            fits[label] = gibbs_logistic_2pl(
                frame, key=jax.random.key(m), group=group, reference_group="r", **_SETTINGS
            )
            frames.append(frame)
            labels += [f"{label}{g}" for g in group]
        pooled = gibbs_logistic_2pl(
            pd.concat(frames, ignore_index=True)[names],
            key=jax.random.key(5),
            group=np.array(labels),
            reference_group="p1r",
            **_SETTINGS,
        )
    for fit in (*fits.values(), pooled):
        assert fit.summary()["rhat"].max() < 1.05
    out = _quiet(results=fits)
    draws = np.stack([pooled.a, pooled.d], axis=-1).reshape(-1, n_items, 2)
    order = [out.item_names.index(name) for name in names]
    z = (out.mean[order] - draws.mean(axis=0)) / draws.std(axis=0)
    ratio = np.sqrt(np.diagonal(out.cov, axis1=1, axis2=2))[order] / draws.std(axis=0)
    assert np.abs(z).max() < 0.7, z
    for rows in (slice(0, n_anchors), slice(n_anchors, None)):
        assert np.all(np.abs(np.median(ratio[rows], axis=0) - 1.0) < 0.15), ratio[rows]
    np.testing.assert_allclose(out.links["p2"].mean(axis=0), [1.2, 0.4], atol=0.15)
