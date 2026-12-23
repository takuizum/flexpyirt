r"""Consensus calibration of separately calibrated periods (experimental; DESIGN.md §47.11–§47.20).

Stage 2 of the method of Jewsbury, Nydick, Liao & Chen (2026): posterior draws of each period's
2PL item parameters are linked draw by draw onto a reference period with a robust Haebara link,
summarised as Gaussians in :math:`(a, d)`, and combined with each period's prior counted once.

.. warning::
   Experimental: the API may change without a deprecation period. Calling
   :func:`consensus_calibration` emits :class:`~flexpyirt.experimental.ExperimentalWarning`.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from flexpyirt._linking import LinkLoss
from flexpyirt._names import names_of
from flexpyirt._precision import check_precision, full_precision
from flexpyirt.errors import (
    ConvergenceWarning,
    IdentificationError,
    NotPositiveDefiniteWarning,
    SpecificationError,
)
from flexpyirt.experimental import _consensus
from flexpyirt.experimental._warnings import ExperimentalWarning
from flexpyirt.experimental.diagnostics import rhat
from flexpyirt.experimental.gibbs import GibbsPriors, GibbsResult
from flexpyirt.items import DichotomousKernel
from flexpyirt.linking import _check_loss, _continuation_stages

__all__ = ["ConsensusResult", "consensus_calibration"]

_PARAMETERS = ("a", "d")


@dataclass(frozen=True)
class ConsensusResult:
    r"""Consensus of separately calibrated periods on the reference period's scale.

    All item parameters are the slope–intercept pair :math:`(a, d)` (DESIGN.md §47.16).

    Attributes
    ----------
    item_names : tuple of str
        Every item of every period: the reference's items first, then new items in order of
        appearance.
    period_names : tuple
        Period labels in the order given.
    reference : hashable
        Label of the reference period.
    mean : numpy.ndarray, shape (n_items, 2)
        Consensus posterior means of :math:`(a_j, d_j)`.
    cov, precision : numpy.ndarray, shape (n_items, 2, 2)
        Consensus posterior covariance and precision :math:`\Lambda_{cj}`.
    fallback : numpy.ndarray, shape (n_items,), bool
        Items whose combined precision was not positive definite; they hold the consensus prior.
    present : numpy.ndarray, shape (n_periods, n_items), bool
        Whether a period calibrated an item.
    period_mean : numpy.ndarray, shape (n_periods, n_items, 2)
        Each period's posterior mean on the reference scale (NaN where absent).
    period_cov : numpy.ndarray, shape (n_periods, n_items, 2, 2)
        Each period's posterior covariance on the reference scale (NaN where absent).
    prior_mean : numpy.ndarray, shape (n_periods, 2)
        Each period's prior mean :math:`\tilde{\mathbf m}_m` mapped by its mean link.
    prior_precision : numpy.ndarray, shape (n_periods, 2, 2)
        Each period's prior precision :math:`\tilde\Omega_m` mapped by its mean link; the
        reference's row is the consensus prior.
    links : dict
        Period → array (n_link_draws, 2) of the per-draw constants :math:`(A_s, B_s)`, for the
        non-reference periods.
    link_converged : dict
        Period → bool array (n_link_draws,).
    linked_draws : dict
        Period → array (n_link_draws, n_items_of_period, 2) of the linked draws, columns in the
        period's own item order; for the reference, all its draws (unlinked).
    period_items : dict
        Period → tuple of its item names (the order of ``linked_draws``).
    anchors : dict
        Period → tuple of the anchors used in its link (after screening).
    screening : pandas.DataFrame
        One row per non-reference period and candidate anchor: ``rhat_a``, ``rhat_d`` (the larger
        of the period's and the reference's), ``residual`` (of the last mean–sigma purification
        step; NaN if dropped for :math:`\hat R`), ``used`` and ``reason`` (``""``, ``"rhat"`` or
        ``"purification"``).
    rhat : numpy.ndarray, shape (n_periods, n_items, 2)
        Rank-normalised split :math:`\hat R` of :math:`a_j` and :math:`d_j` in each period
        (NaN where absent); items above ``rhat_threshold`` raise a ``ConvergenceWarning``.
    settings : dict
        The arguments of :func:`consensus_calibration`.
    """

    item_names: tuple[str, ...]
    period_names: tuple[Hashable, ...]
    reference: Hashable
    mean: NDArray[np.float64]
    cov: NDArray[np.float64]
    precision: NDArray[np.float64]
    fallback: NDArray[np.bool_]
    present: NDArray[np.bool_]
    period_mean: NDArray[np.float64]
    period_cov: NDArray[np.float64]
    prior_mean: NDArray[np.float64]
    prior_precision: NDArray[np.float64]
    links: dict[Hashable, NDArray[np.float64]]
    link_converged: dict[Hashable, NDArray[np.bool_]]
    linked_draws: dict[Hashable, NDArray[np.float64]]
    period_items: dict[Hashable, tuple[str, ...]]
    anchors: dict[Hashable, tuple[str, ...]]
    screening: pd.DataFrame
    rhat: NDArray[np.float64]
    settings: dict[str, object] = field(default_factory=dict)

    def summary(self) -> pd.DataFrame:
        """Consensus posterior summary of the item parameters.

        Returns
        -------
        pandas.DataFrame
            Index (``parameter``, ``item``) with ``parameter`` in ``a``, ``d``; columns ``mean``,
            ``sd``, ``q2.5`` and ``q97.5`` (of the Gaussian consensus), ``n_periods`` and
            ``fallback``.
        """
        z = float(stats.norm.ppf(0.975))
        rows = []
        n_periods = self.present.sum(axis=0)
        for p, name in enumerate(_PARAMETERS):
            sd = np.sqrt(self.cov[:, p, p])
            for j, item in enumerate(self.item_names):
                rows.append(
                    {
                        "parameter": name,
                        "item": item,
                        "mean": float(self.mean[j, p]),
                        "sd": float(sd[j]),
                        "q2.5": float(self.mean[j, p] - z * sd[j]),
                        "q97.5": float(self.mean[j, p] + z * sd[j]),
                        "n_periods": int(n_periods[j]),
                        "fallback": bool(self.fallback[j]),
                    }
                )
        return pd.DataFrame(rows).set_index(["parameter", "item"])


def _check_result(label: Hashable, result: Any) -> str:
    """Validate one period's result and return its link function."""
    if not isinstance(result, GibbsResult):
        raise SpecificationError(
            f"Period {label!r}: expected a GibbsResult, got {type(result).__name__}."
        )
    model = result.settings.get("model")
    if model != "2pl" or result.factor_names is not None or result.a.ndim != 3:
        raise SpecificationError(
            f"Period {label!r}: consensus_calibration() covers the one-factor 2PL of "
            f"gibbs_logistic_2pl and gibbs_probit_2pl only (DESIGN.md §47.18); got model={model!r}"
            + ("" if result.factor_names is None else " with factors")
            + "."
        )
    if result.group_names is not None:
        raise SpecificationError(
            f"Period {label!r}: multiple-group Gibbs results are not covered (DESIGN.md §47.18)."
        )
    if result.coefficients is not None:
        raise SpecificationError(
            f"Period {label!r}: a fit with item_covariates= has a hierarchical item prior, not "
            "the fixed prior that consensus_calibration() removes once per period; use "
            "flexpyirt.experimental.population.consensus_population (DESIGN.md §49)."
        )
    link_fn = result.settings.get("link")
    if link_fn not in ("logit", "probit"):
        raise SpecificationError(f"Period {label!r}: unknown link function {link_fn!r}.")
    return str(link_fn)


def _check_positive_int(name: str, value: Any, *, allow_zero: bool = False) -> int:
    low = 0 if allow_zero else 1
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < low:
        kind = "non-negative" if allow_zero else "positive"
        raise SpecificationError(f"{name} must be a {kind} integer, got {value!r}.")
    return int(value)


def _grid(nodes: Any, weights: Any) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the linking nodes and normalised weights (DESIGN.md §47.14)."""
    if nodes is None:
        if weights is not None:
            raise SpecificationError("weights= needs nodes=.")
        grid = np.linspace(-6.0, 6.0, 61)
        dens = stats.norm.pdf(grid)
        return grid, dens / dens.sum()
    grid = np.asarray(nodes, dtype=float)
    if grid.ndim != 1 or grid.size < 2 or not np.all(np.isfinite(grid)):
        raise SpecificationError("nodes must be a finite 1-D array of at least 2 values.")
    if weights is None:
        return grid, np.full(grid.size, 1.0 / grid.size)
    w = np.asarray(weights, dtype=float)
    if w.shape != grid.shape:
        raise SpecificationError(f"weights shape {w.shape} must match nodes shape {grid.shape}.")
    if not np.all(np.isfinite(w)) or np.any(w < 0.0) or float(w.sum()) <= 0.0:
        raise SpecificationError("weights must be finite and non-negative with a positive sum.")
    return grid, w / w.sum()


def _thin_indices(n_total: int, n_link_draws: int | None) -> NDArray[np.int64]:
    """Evenly spaced positions in the concatenated chains (DESIGN.md §47.13)."""
    if n_link_draws is None or n_link_draws >= n_total:
        return np.arange(n_total)
    return np.round(np.linspace(0.0, n_total - 1.0, n_link_draws)).astype(np.int64)


def mean_sigma_purification(
    source_difficulty: ArrayLike,
    target_difficulty: ArrayLike,
    *,
    fraction: float,
    max_iterations: int,
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    r"""Screen anchors by iterative mean–sigma purification (DESIGN.md §47.15).

    With the kept set :math:`K` (initially all :math:`n` anchors), the mean–sigma constants
    (Marco, 1977)

    .. math::
        A=\frac{\mathrm{sd}(b^{\mathrm{tgt}}_K)}{\mathrm{sd}(b^{\mathrm{src}}_K)},\qquad
        B=\overline{b^{\mathrm{tgt}}_K}-A\,\overline{b^{\mathrm{src}}_K}

    give residuals :math:`r_j=|Ab^{\mathrm{src}}_j+B-b^{\mathrm{tgt}}_j|` for every anchor; the next
    :math:`K` is the :math:`n-\lfloor fn\rfloor` anchors with the smallest residuals, until
    :math:`K` does not change or after ``max_iterations`` (iterative in the sense of Candell &
    Drasgow, 1988; the screening of Jewsbury et al., 2026, with :math:`f=0.1` and 5 iterations).

    Parameters
    ----------
    source_difficulty, target_difficulty : array_like, shape (n,)
        Difficulties :math:`b_j=-d_j/a_j` of the anchors on the two scales.
    fraction : float
        :math:`f\in[0,1)`.
    max_iterations : int
        Iteration cap.

    Returns
    -------
    kept : numpy.ndarray, shape (n,), bool
    residual : numpy.ndarray, shape (n,)
        Residuals of the last mean–sigma step.
    """
    src = np.asarray(source_difficulty, dtype=float)
    tgt = np.asarray(target_difficulty, dtype=float)
    n = src.size
    n_drop = math.floor(fraction * n)
    kept = np.ones(n, dtype=bool)
    residual = np.zeros(n)
    for _ in range(max_iterations if n_drop > 0 else 1):
        sd_src = float(np.std(src[kept]))
        a_const = float(np.std(tgt[kept])) / sd_src if sd_src > 0.0 else 1.0
        b_const = float(np.mean(tgt[kept]) - a_const * np.mean(src[kept]))
        residual = np.abs(a_const * src + b_const - tgt)
        if n_drop == 0:
            break
        new = np.zeros(n, dtype=bool)
        new[np.argsort(residual, kind="stable")[: n - n_drop]] = True
        if np.array_equal(new, kept):
            break
        kept = new
    return kept, residual


def _moments(draws: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Mean ``(J, 2)`` and sample covariance ``(J, 2, 2)`` of draws ``(S, J, 2)``."""
    mean = draws.mean(axis=0)
    centred = draws - mean
    cov = np.einsum("sjp,sjq->jpq", centred, centred) / (draws.shape[0] - 1)
    return mean, cov


def _prior(priors: GibbsPriors) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Prior mean and precision of :math:`(a, d)` of the 2PL samplers (DESIGN.md §43.3)."""
    mean = np.array([priors.slope_mean, priors.intercept_mean], dtype=float)
    precision = np.diag([priors.slope_sd**-2, priors.intercept_sd**-2])
    return mean, precision


@full_precision
def consensus_calibration(
    results: Mapping[Any, GibbsResult],
    *,
    reference: Hashable | None = None,
    anchors: Iterable[str] | None = None,
    n_link_draws: int | None = 200,
    loss: LinkLoss = "pseudo_huber",
    power: float = 1.0,
    smoothing: float = 1e-3,
    huber_scale: float = 0.03,
    nodes: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    rhat_threshold: float = 1.05,
    purification_fraction: float = 0.1,
    purification_iterations: int = 5,
    tol: float = 1e-10,
    max_iter: int = 200,
) -> ConsensusResult:
    r"""Combine separately calibrated periods into one consensus calibration (experimental).

    Stage 2 of Bayesian consensus calibration (Jewsbury, Nydick, Liao & Chen, 2026; DESIGN.md
    §47.11–§47.19), for 2PL posterior draws of :func:`gibbs_logistic_2pl` or
    :func:`gibbs_probit_2pl`, one per period:

    1. **Screening** of each non-reference period's anchors (the items it shares with the
       reference): drop anchors whose :math:`\hat R` of :math:`a_j` or :math:`d_j` exceeds
       ``rhat_threshold`` in either period, then iterative mean–sigma purification on the
       posterior-mean difficulties, excluding the top ``purification_fraction`` of residuals
       (:func:`mean_sigma_purification`).
    2. **Per-draw links.** For ``n_link_draws`` evenly spaced draws, a Haebara link
       :math:`\theta^*=A_s\theta+B_s` of the draw's anchors onto the reference's posterior-mean
       anchors with a robust ``loss`` (default pseudo-Huber, as :func:`flexpyirt.link`), on 61
       nodes on :math:`[-6, 6]` weighted by :math:`N(0,1)`; every item of the draw is
       transformed, :math:`a^*=a/A_s`, :math:`d^*=d-aB_s/A_s`.
    3. **Gaussian summaries** :math:`(\mu_{mj},\Lambda_{mj})` of the linked :math:`(a_j,d_j)`
       draws of each period, and each period's prior :math:`N(\mathbf m_m,\Omega_m^{-1})`
       mapped by its mean link to :math:`(\tilde{\mathbf m}_m,\tilde\Omega_m)`.
    4. **Combination** with each prior counted once (Tresp, 2000):

       .. math::
           \Lambda_{cj}=\sum_{m\in P_j}\Lambda_{mj}-\sum_{m\in P_j}\tilde\Omega_m+\Omega^*,\quad
           \mu_{cj}=\Lambda_{cj}^{-1}\Big(\sum_{m\in P_j}\Lambda_{mj}\mu_{mj}
           -\sum_{m\in P_j}\tilde\Omega_m\tilde{\mathbf m}_m+\Omega^*\mathbf m^*\Big),

       with the reference's prior as :math:`(\mathbf m^*,\Omega^*)`. An item whose
       :math:`\Lambda_{cj}` is not positive definite falls back to that prior.

    Parameters
    ----------
    results : mapping of hashable to GibbsResult
        Period label → posterior draws, in time order. One-factor, one-group 2PL results, all
        with the same link function; items are matched by name.
    reference : hashable, optional
        Label of the reference period, whose scale the consensus uses; defaults to the first.
    anchors : iterable of str, optional
        Restrict the anchors of every period to these names; defaults to every item a period
        shares with the reference.
    n_link_draws : int or None, default 200
        Draws per non-reference period to link (evenly spaced over the concatenated chains);
        ``None`` links all.
    loss : {"pseudo_huber", "power", "squared"}, default "pseudo_huber"
        Loss of the Haebara criterion (DESIGN.md §47.2).
    power, smoothing, huber_scale : float
        Parameters of the loss, as in :func:`flexpyirt.link`.
    nodes, weights : array_like, optional
        Reference-scale nodes and weights of the link; by default 61 equally spaced nodes on
        :math:`[-6, 6]` weighted by the standard normal density. ``nodes`` without ``weights``
        uses uniform weights.
    rhat_threshold : float, default 1.05
        Anchors above it (in either period) are not used for the link.
    purification_fraction : float, default 0.1
        Fraction :math:`f\in[0, 1)` of anchors with the largest mean–sigma residuals excluded;
        0 turns the purification off.
    purification_iterations : int, default 5
        Iteration cap of the purification.
    tol : float, default 1e-10
        Gradient tolerance of each link.
    max_iter : int, default 200
        Newton iterations per link (per stage for a robust loss).

    Returns
    -------
    ConsensusResult

    Raises
    ------
    SpecificationError
        Fewer than two periods; a result that is not a one-factor, one-group 2PL
        ``GibbsResult``; mixed link functions; an unknown ``reference``; invalid arguments.
    IdentificationError
        A period with fewer than two anchors after screening.

    Warns
    -----
    ExperimentalWarning
        Always.
    ConvergenceWarning
        When some per-draw links did not converge (they are kept), or some items have
        :math:`\hat R` above ``rhat_threshold`` in their period (they are still combined).
    NotPositiveDefiniteWarning
        When some items fell back to the prior.
    """
    warnings.warn(
        "consensus_calibration is experimental; its API may change without notice",
        ExperimentalWarning,
        stacklevel=2,
    )
    check_precision()
    if not isinstance(results, Mapping) or len(results) < 2:
        raise SpecificationError("results must be a mapping of at least two periods.")
    period_names = tuple(results)
    link_fns = {_check_result(label, res) for label, res in results.items()}
    if len(link_fns) != 1:
        raise SpecificationError(
            f"All periods must use the same link function; got {sorted(link_fns)}."
        )
    kernel: DichotomousKernel = (
        DichotomousKernel() if link_fns == {"logit"} else _consensus.ProbitKernel()
    )
    if reference is None:
        reference = period_names[0]
    if reference not in results:
        raise SpecificationError(f"Unknown reference period {reference!r}.")
    if n_link_draws is not None:
        n_link_draws = _check_positive_int("n_link_draws", n_link_draws)
        if n_link_draws < 3:
            raise SpecificationError(f"n_link_draws must be at least 3, got {n_link_draws}.")
    purification_iterations = _check_positive_int(
        "purification_iterations", purification_iterations
    )
    max_iter = _check_positive_int("max_iter", max_iter)
    for name, value in (
        ("rhat_threshold", rhat_threshold),
        ("purification_fraction", purification_fraction),
        ("tol", tol),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise SpecificationError(f"{name} must be a finite number, got {value!r}.")
    if rhat_threshold <= 1.0:
        raise SpecificationError(f"rhat_threshold must exceed 1, got {rhat_threshold!r}.")
    if not 0.0 <= purification_fraction < 1.0:
        raise SpecificationError(
            f"purification_fraction must be in [0, 1), got {purification_fraction!r}."
        )
    if tol <= 0.0:
        raise SpecificationError(f"tol must be positive, got {tol!r}.")
    loss_parameters = _check_loss(
        loss,
        method="haebara",
        n_factors=1,
        values={"power": power, "smoothing": smoothing, "huber_scale": huber_scale},
    )
    anchor_filter = None if anchors is None else set(names_of(anchors, what="anchors", noun="item"))
    grid, grid_weights = _grid(nodes, weights)

    ref = results[reference]
    ref_items = tuple(ref.item_names)
    ref_index = {name: j for j, name in enumerate(ref_items)}
    ref_draws = np.stack([ref.a, ref.d], axis=-1)  # (C, T, J, 2)
    ref_mean = ref_draws.mean(axis=(0, 1))
    consensus_prior_mean, consensus_prior_precision = _prior(ref.priors)

    item_names: list[str] = list(ref_items)
    for label in period_names:
        item_names += [name for name in results[label].item_names if name not in item_names]
    item_index = {name: j for j, name in enumerate(item_names)}
    n_items, n_periods = len(item_names), len(period_names)

    period_mean = np.full((n_periods, n_items, 2), np.nan)
    period_cov = np.full((n_periods, n_items, 2, 2), np.nan)
    present = np.zeros((n_periods, n_items), dtype=bool)
    prior_mean = np.zeros((n_periods, 2))
    prior_precision = np.zeros((n_periods, 2, 2))
    links: dict[Hashable, NDArray[np.float64]] = {}
    link_converged: dict[Hashable, NDArray[np.bool_]] = {}
    linked_draws: dict[Hashable, NDArray[np.float64]] = {}
    period_items: dict[Hashable, tuple[str, ...]] = {}
    used_anchors: dict[Hashable, tuple[str, ...]] = {}
    screening_rows: list[dict[str, object]] = []
    # Rank-normalised split R-hat of every item's a and d in every period (DESIGN.md §47.15).
    item_rhat = np.full((n_periods, n_items, 2), np.nan)
    for m, label in enumerate(period_names):
        res = results[label]
        for j, name in enumerate(res.item_names):
            item_rhat[m, item_index[name]] = rhat(res.a[:, :, j]), rhat(res.d[:, :, j])
    ref_row = period_names.index(reference)
    stages = [None] if loss == "squared" else [None, *_continuation_stages(loss, loss_parameters)]
    nodes_j = jnp.asarray(grid, dtype=float)
    weights_j = jnp.asarray(grid_weights, dtype=float)
    n_not_converged: dict[Hashable, int] = {}

    for m, label in enumerate(period_names):
        res = results[label]
        names = tuple(res.item_names)
        period_items[label] = names
        cols = [item_index[name] for name in names]
        present[m, cols] = True
        draws = np.stack([res.a, res.d], axis=-1).reshape(-1, len(names), 2)
        if label == reference:
            linked = draws
            prior_mean[m], prior_precision[m] = consensus_prior_mean, consensus_prior_precision
        else:
            candidates = [
                name
                for name in names
                if name in ref_index and (anchor_filter is None or name in anchor_filter)
            ]
            own = {name: j for j, name in enumerate(names)}
            rhats = {
                name: tuple(
                    np.fmax(item_rhat[m, item_index[name]], item_rhat[ref_row, item_index[name]])
                )
                for name in candidates
            }
            passing = [name for name in candidates if max(rhats[name]) <= rhat_threshold]
            period_mean_ad = draws.mean(axis=0)
            src_b = np.array(
                [-period_mean_ad[own[n], 1] / period_mean_ad[own[n], 0] for n in passing]
            )
            tgt_b = np.array(
                [-ref_mean[ref_index[n], 1] / ref_mean[ref_index[n], 0] for n in passing]
            )
            if len(passing) >= 2:
                kept_mask, residual = mean_sigma_purification(
                    src_b,
                    tgt_b,
                    fraction=float(purification_fraction),
                    max_iterations=purification_iterations,
                )
            else:
                kept_mask, residual = (
                    np.ones(len(passing), dtype=bool),
                    np.full(len(passing), np.nan),
                )
            kept = [name for name, keep in zip(passing, kept_mask, strict=True) if keep]
            res_map = dict(zip(passing, residual, strict=True))
            for name in candidates:
                reason = "rhat" if name not in res_map else ("" if name in kept else "purification")
                screening_rows.append(
                    {
                        "period": label,
                        "item": name,
                        "rhat_a": rhats[name][0],
                        "rhat_d": rhats[name][1],
                        "residual": float(res_map.get(name, np.nan)),
                        "used": reason == "",
                        "reason": reason,
                    }
                )
            if len(kept) < 2:
                raise IdentificationError(
                    f"Period {label!r} has {len(kept)} anchor(s) with the reference after "
                    f"screening ({len(candidates)} candidates); at least 2 are needed."
                )
            used_anchors[label] = tuple(kept)
            thinned = draws[_thin_indices(draws.shape[0], n_link_draws)]
            anchor_cols = [own[name] for name in kept]
            source = jnp.asarray(thinned[:, anchor_cols, :], dtype=float)
            target = jnp.asarray(ref_mean[[ref_index[name] for name in kept]], dtype=float)
            constants = jax.vmap(_consensus.mean_mean_start, in_axes=(0, None))(source, target)
            converged = jnp.zeros(source.shape[0], dtype=bool)
            for stage_params in stages:
                constants, _, converged = _consensus.link_draws(
                    kernel,
                    source,
                    target,
                    nodes_j,
                    weights_j,
                    constants,
                    stage_params,
                    loss=loss if stage_params is not None else "squared",
                    tol=jnp.asarray(tol, dtype=float),
                    max_iter=jnp.asarray(max_iter, dtype=jnp.int32),
                )
            constants_np = np.asarray(constants, dtype=float)
            converged_np = np.asarray(converged, dtype=bool)
            links[label] = constants_np
            link_converged[label] = converged_np
            n_not_converged[label] = int((~converged_np).sum())
            linked = np.asarray(
                _consensus.transform_draws(jnp.asarray(thinned, dtype=float), constants),
                dtype=float,
            )
            a_bar, b_bar = constants_np.mean(axis=0)
            transform = np.array([[1.0 / a_bar, 0.0], [-b_bar / a_bar, 1.0]])
            m0, omega0 = _prior(res.priors)
            inverse = np.linalg.inv(transform)
            prior_mean[m] = transform @ m0
            prior_precision[m] = inverse.T @ omega0 @ inverse
        linked_draws[label] = linked
        mean, cov = _moments(linked)
        period_mean[m, cols] = mean
        period_cov[m, cols] = cov

    unconverged = {
        label: [
            n
            for n in results[label].item_names
            if item_rhat[m, item_index[n]].max() > rhat_threshold
        ]
        for m, label in enumerate(period_names)
    }
    unconverged = {label: names for label, names in unconverged.items() if names}
    if unconverged:
        warnings.warn(
            f"Items with R-hat above {rhat_threshold} (their posterior summaries are unreliable; "
            "as anchors they are not used for links): "
            + "; ".join(f"{label!r}: {', '.join(names)}" for label, names in unconverged.items()),
            ConvergenceWarning,
            stacklevel=2,
        )
    bad = {label: n for label, n in n_not_converged.items() if n > 0}
    if bad:
        warnings.warn(
            "Some per-draw links did not converge and were kept: "
            + ", ".join(f"{label!r}: {n}" for label, n in bad.items()),
            ConvergenceWarning,
            stacklevel=2,
        )

    safe_cov = np.where(present[..., None, None], period_cov, np.eye(2))
    precisions = np.linalg.inv(safe_cov)
    mean_c, precision_c, positive_definite = _consensus.combine_gaussian(
        jnp.asarray(np.where(present[..., None], period_mean, 0.0), dtype=float),
        jnp.asarray(precisions, dtype=float),
        jnp.asarray(np.broadcast_to(prior_mean[:, None, :], (n_periods, n_items, 2)), dtype=float),
        jnp.asarray(
            np.broadcast_to(prior_precision[:, None], (n_periods, n_items, 2, 2)), dtype=float
        ),
        jnp.asarray(np.broadcast_to(consensus_prior_mean, (n_items, 2)), dtype=float),
        jnp.asarray(np.broadcast_to(consensus_prior_precision, (n_items, 2, 2)), dtype=float),
        jnp.asarray(present),
    )
    precision_np = np.asarray(precision_c, dtype=float)
    fallback = ~np.asarray(positive_definite, dtype=bool)
    if fallback.any():
        warnings.warn(
            f"The combined precision of {int(fallback.sum())} item(s) was not positive definite; "
            "they fall back to the consensus prior: "
            + ", ".join(name for name, f in zip(item_names, fallback, strict=True) if f),
            NotPositiveDefiniteWarning,
            stacklevel=2,
        )
    screening = pd.DataFrame(
        screening_rows,
        columns=["period", "item", "rhat_a", "rhat_d", "residual", "used", "reason"],
    )
    return ConsensusResult(
        item_names=tuple(item_names),
        period_names=period_names,
        reference=reference,
        mean=np.asarray(mean_c, dtype=float),
        cov=np.linalg.inv(precision_np),
        precision=precision_np,
        fallback=fallback,
        present=present,
        period_mean=period_mean,
        period_cov=period_cov,
        prior_mean=prior_mean,
        prior_precision=prior_precision,
        links=links,
        link_converged=link_converged,
        linked_draws=linked_draws,
        period_items=period_items,
        anchors=used_anchors,
        screening=screening,
        rhat=item_rhat,
        settings={
            "reference": reference,
            "anchors": None if anchor_filter is None else sorted(anchor_filter),
            "n_link_draws": n_link_draws,
            "loss": loss,
            "loss_parameters": loss_parameters,
            "nodes": grid,
            "weights": grid_weights,
            "rhat_threshold": rhat_threshold,
            "purification_fraction": purification_fraction,
            "purification_iterations": purification_iterations,
            "link_function": next(iter(link_fns)),
        },
    )
