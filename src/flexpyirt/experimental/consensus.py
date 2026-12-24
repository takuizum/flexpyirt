r"""Consensus calibration of separately calibrated periods (experimental; DESIGN.md §47.11–§47.20).

Stage 2 of the method of Jewsbury, Nydick, Liao & Chen (2026): posterior draws of each period's
2PL or graded item parameters are linked draw by draw onto a reference period with a robust Haebara
link, summarised as Gaussians in :math:`(a, d)`, and combined with each period's prior counted once.

.. warning::
   Experimental: the API may change without a deprecation period. Calling
   :func:`consensus_calibration` emits :class:`~flexpyirt.experimental.ExperimentalWarning`.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Hashable, Iterable, Mapping, Sequence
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
from flexpyirt.items import DichotomousKernel, ItemKernel
from flexpyirt.linking import _check_loss, _continuation_stages

__all__ = ["ConsensusResult", "PeriodLinks", "consensus_calibration", "link_periods"]


@dataclass(frozen=True)
class ConsensusResult:
    r"""Consensus of separately calibrated periods on the reference period's scale.

    All item parameters are the slope–intercept pair :math:`(a, d)` (DESIGN.md §47.16). For
    graded periods they are :math:`(a, d_1, \dots, d_{K-1})`: the last axes have length
    :math:`P=\max_jK_j` instead of 2, with NaN beyond an item's last threshold (DESIGN.md §47.23).
    For Rasch periods they are :math:`d_j` alone: the last axes have length 1 (DESIGN.md §47.24).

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
        Each period's posterior covariance on the reference scale (NaN where absent); with
        ``target_uncertainty=True`` the reference's is without the error of its own scale.
    prior_mean : numpy.ndarray, shape (n_periods, 2)
        Each period's prior mean :math:`\tilde{\mathbf m}_m` mapped by its mean link.
    prior_precision : numpy.ndarray, shape (n_periods, 2, 2)
        Each period's prior precision :math:`\tilde\Omega_m` mapped by its mean link; the
        reference's row is the consensus prior. For graded periods it is that of an item with
        :math:`P` parameters; the prior of an item with fewer categories is the margin of its
        own parameters.
    links : dict
        Period → array (n_link_draws, 2) of the per-draw constants :math:`(A_s, B_s)`, for the
        non-reference periods; :math:`A_s=1` for Rasch periods.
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
        One row per non-reference period and candidate anchor: ``rhat_a`` (NaN for Rasch
        periods), ``rhat_d`` (the larger
        of the period's and the reference's), ``residual`` (of the last mean–sigma purification
        step; NaN if dropped for :math:`\hat R`), ``used`` and ``reason`` (``""``, ``"rhat"`` or
        ``"purification"``).
    rhat : numpy.ndarray, shape (n_periods, n_items, 2)
        Rank-normalised split :math:`\hat R` of :math:`a_j` and :math:`d_j` in each period
        (NaN where absent); items above ``rhat_threshold`` raise a ``ConvergenceWarning``.
    settings : dict
        The arguments of :func:`consensus_calibration`.
    n_categories : tuple of int or None
        Number of categories :math:`K_j` per item for graded periods; ``None`` for the 2PL.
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
    n_categories: tuple[int, ...] | None = None

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """``("a", "d")``; ``("d",)`` for Rasch and ``("a", "d1", ...)`` for graded periods."""
        if self.mean.shape[1] == 1:
            return ("d",)
        if self.n_categories is None:
            return ("a", "d")
        return ("a", *(f"d{k}" for k in range(1, max(self.n_categories))))

    def summary(self) -> pd.DataFrame:
        """Consensus posterior summary of the item parameters.

        Returns
        -------
        pandas.DataFrame
            Index (``parameter``, ``item``) with ``parameter`` in :attr:`parameter_names`;
            columns ``mean``, ``sd``, ``q2.5`` and ``q97.5`` (of the Gaussian consensus),
            ``n_periods`` and ``fallback``.
        """
        z = float(stats.norm.ppf(0.975))
        rows = []
        n_periods = self.present.sum(axis=0)
        for p, name in enumerate(self.parameter_names):
            sd = np.sqrt(self.cov[:, p, p])
            for j, item in enumerate(self.item_names):
                if self.n_categories is not None and p >= self.n_categories[j]:
                    continue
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


@dataclass(frozen=True)
class PeriodLinks:
    r"""Per-draw links of separately calibrated periods onto a reference period.

    The result of :func:`link_periods` and the ``links=`` argument of
    :func:`~flexpyirt.experimental.population.consensus_population` (DESIGN.md §49.14).

    Attributes
    ----------
    period_names : tuple
        Period labels in the order given.
    reference : hashable
        Label of the reference period.
    constants : dict
        Non-reference period → array (n_link_draws, 2) of :math:`(A_s, B_s)`,
        :math:`\theta^*=A_s\theta+B_s`: the link of each draw onto the reference's posterior means.
    reference_constants : dict
        Non-reference period → array (n_link_draws, 2) of the links of the *reference's own* draws
        onto its posterior means, on the anchors of that period (with ``link_through``, of the
        period that it is linked onto). Their spread is the uncertainty
        of the target of that period's links.
    converged : dict
        Non-reference period → bool array (n_link_draws,).
    draw_index : dict
        Period (the reference included) → positions of the linked draws in the concatenated chains.
    anchors : dict
        Non-reference period → anchors used in its links (after screening).
    screening : pandas.DataFrame
        One row per non-reference period and candidate anchor, as ``ConsensusResult.screening``.
    rhat : dict
        Period → item → rank-normalised split :math:`\hat R` of :math:`(a_j, d_j)`.
    settings : dict
        The arguments of :func:`link_periods`.
    """

    period_names: tuple[Hashable, ...]
    reference: Hashable
    constants: dict[Hashable, NDArray[np.float64]]
    reference_constants: dict[Hashable, NDArray[np.float64]]
    converged: dict[Hashable, NDArray[np.bool_]]
    draw_index: dict[Hashable, NDArray[np.int64]]
    anchors: dict[Hashable, tuple[str, ...]]
    screening: pd.DataFrame
    rhat: dict[Hashable, dict[str, tuple[float, ...]]]
    settings: dict[str, object] = field(default_factory=dict)

    def summary(self) -> pd.DataFrame:
        """Mean and SD of each period's per-draw constants.

        Returns
        -------
        pandas.DataFrame
            Indexed by non-reference period: ``A``, ``sd_A``, ``B``, ``sd_B`` (spread over the
            period's draws), ``target_sd_A``, ``target_sd_B`` (spread of the reference's own
            links), ``n_anchors`` and ``n_not_converged``.
        """
        rows = {}
        for label, constants in self.constants.items():
            mean, sd = constants.mean(axis=0), constants.std(axis=0, ddof=1)
            target = self.reference_constants[label].std(axis=0, ddof=1)
            rows[label] = {
                "A": float(mean[0]),
                "sd_A": float(sd[0]),
                "B": float(mean[1]),
                "sd_B": float(sd[1]),
                "target_sd_A": float(target[0]),
                "target_sd_B": float(target[1]),
                "n_anchors": len(self.anchors[label]),
                "n_not_converged": int((~self.converged[label]).sum()),
            }
        return pd.DataFrame.from_dict(rows, orient="index").rename_axis("period")


def _target_uncertainty(
    weights: NDArray[np.float64],
    shifts: NDArray[np.float64],
    reference: int,
    reference_draws: NDArray[np.float64],
    reference_linked: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Errors of a linear consensus that come from the reference's draws (DESIGN.md §49.14).

    A consensus :math:`\hat{\boldsymbol\xi}_j=\sum_m\mathbf W_{mj}\hat{\boldsymbol\xi}_{mj}+c_j`
    of periods linked onto the reference's posterior means moves with the error of those means.
    For draw :math:`s` of the reference,

    .. math::
        \mathbf u_{sj}=\sum_{m\ne r}\mathbf W_{mj}\,\boldsymbol\delta_{msj}
        +\mathbf W_{rj}\boldsymbol\xi_{rsj},\qquad
        \mathbf u^{\mathrm L}_{sj}=\mathbf W_{rj}\boldsymbol\xi^{\mathrm L}_{rsj},

    with :math:`\boldsymbol\delta_{msj}` the change of the consensus when the link of draw
    :math:`s` onto the means (on period :math:`m`'s anchors) is undone, :math:`\boldsymbol\xi_{rs}`
    the draw and :math:`\boldsymbol\xi^{\mathrm L}_{rs}` the draw after its link. The combination
    counts :math:`\operatorname{Cov}(\mathbf u^{\mathrm L})`; the difference
    :math:`\operatorname{Cov}(\mathbf u)-\operatorname{Cov}(\mathbf u^{\mathrm L})` is missing.

    Parameters
    ----------
    weights : numpy.ndarray, shape (M, J, k, k)
        :math:`\mathbf W_{mj}`, zero where period :math:`m` does not have item :math:`j`.
    shifts : numpy.ndarray, shape (M, S, J, k)
        :math:`\boldsymbol\delta_{msj}` (the reference's row is ignored).
    reference : int
        :math:`r`.
    reference_draws, reference_linked : numpy.ndarray, shape (S, J, k)
        :math:`\boldsymbol\xi_{rs}` and :math:`\boldsymbol\xi^{\mathrm L}_{rs}`; any finite
        value for items the reference does not have.

    Returns
    -------
    total, linked : numpy.ndarray, shape (S, J, k)
        :math:`\mathbf u` and :math:`\mathbf u^{\mathrm L}`, centred over the draws.
    """
    others = [m for m in range(weights.shape[0]) if m != reference]
    total = np.einsum("mjkl,msjl->sjk", weights[others], shifts[others])
    total = total + np.einsum("jkl,sjl->sjk", weights[reference], reference_draws)
    linked = np.einsum("jkl,sjl->sjk", weights[reference], reference_linked)
    return total - total.mean(axis=0), linked - linked.mean(axis=0)


def _covariance_difference(
    total: NDArray[np.float64], linked: NDArray[np.float64]
) -> NDArray[np.float64]:
    """``Cov(total) - Cov(linked)`` over the first axis, for centred draws (S, ..., k)."""
    n = total.shape[0]
    difference: NDArray[np.float64] = (
        np.einsum("s...k,s...l->...kl", total, total)
        - np.einsum("s...k,s...l->...kl", linked, linked)
    ) / (n - 1)
    return difference


def _check_result(
    label: Hashable, result: Any, *, hierarchical: bool | None = False, two_pl_only: bool = True
) -> tuple[str, str]:
    """Validate one period's result and return its model and link function.

    ``two_pl_only=False`` admits the Rasch and the probit graded model next to the 2PL.

    ``hierarchical`` requires a fit with (``True``) or without (``False``) ``item_covariates=``.
    """
    if not isinstance(result, GibbsResult):
        raise SpecificationError(
            f"Period {label!r}: expected a GibbsResult, got {type(result).__name__}."
        )
    model = result.settings.get("model")
    covered = ("2pl",) if two_pl_only else ("2pl", "rasch", "graded")
    if model not in covered or result.factor_names is not None or result.a.ndim != 3:
        raise SpecificationError(
            f"Period {label!r}: only the one-factor 2PL of gibbs_logistic_2pl and "
            "gibbs_probit_2pl"
            + (
                " is"
                if two_pl_only
                else ", the Rasch model of gibbs_logistic_rasch and the graded model of "
                "gibbs_probit_graded are"
            )
            + f" covered (DESIGN.md §47.18, §47.23, §47.24); got model={model!r}"
            + ("" if result.factor_names is None else " with factors")
            + "."
        )
    if result.group_names is not None:
        raise SpecificationError(
            f"Period {label!r}: multiple-group Gibbs results are not covered (DESIGN.md §47.18)."
        )
    if hierarchical is False and result.coefficients is not None:
        raise SpecificationError(
            f"Period {label!r}: a fit with item_covariates= has a hierarchical item prior, not "
            "the fixed prior that consensus_calibration() removes once per period; use "
            "flexpyirt.experimental.population.consensus_population (DESIGN.md §49)."
        )
    link_fn = result.settings.get("link")
    if link_fn not in ("logit", "probit"):
        raise SpecificationError(f"Period {label!r}: unknown link function {link_fn!r}.")
    return str(model), str(link_fn)


def _parameter_draws(result: GibbsResult) -> NDArray[np.float64]:
    """Draws (C, T, J, P) of the item parameters.

    :math:`(a, d)`; :math:`(a, d_1, ...)` for the graded model, NaN beyond an item's last
    threshold; :math:`d` alone for the Rasch model.
    """
    if result.settings.get("model") == "rasch":
        return result.d[..., None]
    d = result.d if result.d.ndim == 4 else result.d[..., None]
    return np.concatenate([result.a[..., None], d], axis=-1)


def _item_sizes(result: GibbsResult) -> tuple[int, ...]:
    """Return the number of parameters of each item: 2, its categories (graded) or 1 (Rasch)."""
    if result.settings.get("model") == "rasch":
        return (1,) * len(result.item_names)
    if result.n_categories is None:
        return (2,) * len(result.item_names)
    return tuple(int(k) for k in result.n_categories)


def _by_size(sizes: Sequence[int]) -> list[tuple[int, NDArray[np.int64]]]:
    """Positions of the items of each parameter count, in increasing order of the count."""
    array = np.asarray(sizes)
    return [(int(k), np.flatnonzero(array == k)) for k in np.unique(array)]


def _check_positive_int(name: str, value: Any, *, allow_zero: bool = False) -> int:
    low = 0 if allow_zero else 1
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < low:
        kind = "non-negative" if allow_zero else "positive"
        raise SpecificationError(f"{name} must be a {kind} integer, got {value!r}.")
    return int(value)


def _grid(
    nodes: Any, weights: Any, *, sd: float = 1.0
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the linking nodes and normalised weights (DESIGN.md §47.14); default N(0, sd^2)."""
    if nodes is None:
        if weights is not None:
            raise SpecificationError("weights= needs nodes=.")
        grid = np.linspace(-6.0, 6.0, 61)
        dens = stats.norm.pdf(grid)
        return sd * grid, dens / dens.sum()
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
    scale: bool = True,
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
    For graded items :math:`b_{jk}=-d_{jk}/a_j`: the constants use every threshold of the kept
    items (Cohen & Kim, 1998), and :math:`r_j` is the root mean square of the item's residuals.

    Parameters
    ----------
    source_difficulty, target_difficulty : array_like, shape (n,) or (n, k)
        Difficulties :math:`b_j=-d_j/a_j` of the anchors on the two scales; with several
        thresholds per item one per column, NaN beyond an item's last one.
    fraction : float
        :math:`f\in[0,1)`.
    max_iterations : int
        Iteration cap.
    scale : bool, default True
        ``False`` fixes :math:`A=1`, the mean link of Rasch periods (DESIGN.md §47.24).

    Returns
    -------
    kept : numpy.ndarray, shape (n,), bool
    residual : numpy.ndarray, shape (n,)
        Residuals of the last mean–sigma step.
    """
    src = np.asarray(source_difficulty, dtype=float)
    tgt = np.asarray(target_difficulty, dtype=float)
    n = src.shape[0]
    n_drop = math.floor(fraction * n)
    kept = np.ones(n, dtype=bool)
    residual = np.zeros(n)
    for _ in range(max_iterations if n_drop > 0 else 1):
        sd_src = float(np.nanstd(src[kept]))
        a_const = float(np.nanstd(tgt[kept])) / sd_src if scale and sd_src > 0.0 else 1.0
        b_const = float(np.nanmean(tgt[kept]) - a_const * np.nanmean(src[kept]))
        residual = np.abs(a_const * src + b_const - tgt)
        if residual.ndim == 2:
            residual = np.sqrt(np.nanmean(residual**2, axis=1))
        if n_drop == 0:
            break
        new = np.zeros(n, dtype=bool)
        new[np.argsort(residual, kind="stable")[: n - n_drop]] = True
        if np.array_equal(new, kept):
            break
        kept = new
    return kept, residual


def _moments(draws: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Mean ``(J, P)`` and sample covariance ``(J, P, P)`` of draws ``(S, J, P)``."""
    mean = draws.mean(axis=0)
    centred = draws - mean
    cov = np.einsum("sjp,sjq->jpq", centred, centred) / (draws.shape[0] - 1)
    return mean, cov


def _linked(draws: NDArray[np.float64], constants: NDArray[np.float64]) -> NDArray[np.float64]:
    """Draws (S, J, P) under one link (A, B) per draw; for the Rasch model (P = 1) ``A = 1``."""
    if draws.shape[-1] == 1:
        shifted: NDArray[np.float64] = draws - constants[:, 1, None, None]
        return shifted
    return np.asarray(
        _consensus.transform_draws(
            jnp.asarray(draws, dtype=float), jnp.asarray(constants, dtype=float)
        ),
        dtype=float,
    )


def _prior(priors: GibbsPriors, size: int = 2) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Prior mean and precision of :math:`(a, d)`, :math:`(a, d_1, ...)` or, with size 1, d.

    The truncations of the samplers' priors (:math:`a>0`, ordered thresholds) are kept by every
    link, so they are one common factor and are left out (DESIGN.md §47.17, §47.23).
    """
    if size == 1:
        return np.array([float(priors.intercept_mean)]), np.array([[priors.intercept_sd**-2]])
    n = size - 1
    mean = np.array([priors.slope_mean, *[priors.intercept_mean] * n], dtype=float)
    precision = np.diag([priors.slope_sd**-2, *[priors.intercept_sd**-2] * n])
    return mean, precision


def _leading_prior(precision: NDArray[np.float64], size: int) -> NDArray[np.float64]:
    """Precision (..., k, k) of the margin of the first k parameters of (..., P, P)."""
    if size == precision.shape[-1]:
        return precision
    margin: NDArray[np.float64] = np.linalg.inv(np.linalg.inv(precision)[..., :size, :size])
    return margin


def _common_sizes(results: Mapping[Any, GibbsResult]) -> dict[str, int]:
    """Return the number of parameters of every item, one for all its periods (§47.23)."""
    sizes: dict[str, int] = {}
    differing: list[str] = []
    for result in results.values():
        for name, size in zip(result.item_names, _item_sizes(result), strict=True):
            if sizes.setdefault(name, size) != size and name not in differing:
                differing.append(name)
    if differing:
        raise SpecificationError(
            "Items with different numbers of categories between periods: "
            f"{', '.join(differing)}. Pass n_categories= to gibbs_probit_graded() where the "
            "highest category was not observed."
        )
    return sizes


def _link_order(
    period_names: tuple[Hashable, ...],
    reference: Hashable,
    link_through: Mapping[Any, Hashable] | None,
) -> tuple[dict[Hashable, Hashable], list[Hashable]]:
    """Target of every non-reference period, and an order that links targets first (§47.25)."""
    through = {} if link_through is None else dict(link_through)
    for label, target in through.items():
        if label not in period_names or target not in period_names:
            raise SpecificationError(
                f"link_through: unknown period in {label!r}: {target!r}; the periods are "
                f"{list(period_names)}."
            )
        if label == reference:
            raise SpecificationError("link_through: the reference period is not linked.")
    targets = {label: through.get(label, reference) for label in period_names if label != reference}
    order: list[Hashable] = []
    waiting = list(targets)
    while waiting:
        ready = [label for label in waiting if targets[label] in (reference, *order)]
        if not ready:
            raise SpecificationError(
                f"link_through: the periods {waiting} are linked in a circle and never reach "
                f"the reference {reference!r}."
            )
        order += ready
        waiting = [label for label in waiting if label not in ready]
    return targets, order


def _link_periods(
    results: Mapping[Any, GibbsResult],
    *,
    hierarchical: bool | None,
    two_pl_only: bool,
    self_link: bool,
    reference: Hashable | None,
    link_through: Mapping[Any, Hashable] | None,
    anchors: Iterable[str] | None,
    n_link_draws: int | None,
    loss: LinkLoss,
    power: float,
    smoothing: float,
    huber_scale: float,
    nodes: ArrayLike | None,
    weights: ArrayLike | None,
    rhat_threshold: float,
    purification_fraction: float,
    purification_iterations: int,
    tol: float,
    max_iter: int,
    stacklevel: int,
) -> PeriodLinks:
    """Validate the periods, screen their anchors and link their draws (DESIGN.md §47.12–§47.15).

    ``hierarchical`` is the kind of fit required (``None``: either), ``two_pl_only`` rejects
    Rasch and graded periods. ``self_link``
    adds the links of the reference's own draws (DESIGN.md §49.14).
    """
    if not isinstance(results, Mapping) or len(results) < 2:
        raise SpecificationError("results must be a mapping of at least two periods.")
    period_names = tuple(results)
    checked = {
        label: _check_result(label, res, hierarchical=hierarchical, two_pl_only=two_pl_only)
        for label, res in results.items()
    }
    models = {model for model, _ in checked.values()}
    link_fns = {link_fn for _, link_fn in checked.values()}
    if len(link_fns) != 1:
        raise SpecificationError(
            f"All periods must use the same link function; got {sorted(link_fns)}."
        )
    if len(models) != 1:
        raise SpecificationError(
            f"All periods must use the same model; got {sorted(models)} (gibbs_probit_graded "
            "also fits items with two categories)."
        )
    item_size = _common_sizes(results)
    rasch = models == {"rasch"}

    def kernel_of(size: int) -> ItemKernel:
        if models == {"graded"}:
            return _consensus.GradedProbitKernel(size)
        return DichotomousKernel() if link_fns == {"logit"} else _consensus.ProbitKernel()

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
    targets, order = _link_order(period_names, reference, link_through)
    anchor_filter = None if anchors is None else set(names_of(anchors, what="anchors", noun="item"))
    ref = results[reference]
    # The reference period's population: N(0, 1), or N(0, tau^2) at tau's posterior mean.
    grid, grid_weights = _grid(
        nodes, weights, sd=float(np.mean(ref.latent_sd)) if ref.latent_sd is not None else 1.0
    )

    ref_draws = _parameter_draws(ref)  # (C, T, J, P)
    ref_mean = ref_draws.mean(axis=(0, 1))

    # Rank-normalised split R-hat of every item's a and d in every period (DESIGN.md §47.15).
    item_rhat: dict[Hashable, dict[str, tuple[float, ...]]] = {}
    for label, res in results.items():
        res_draws = _parameter_draws(res)
        item_rhat[label] = {
            name: tuple(rhat(res_draws[:, :, j, p]) for p in range(item_size[name]))
            for j, name in enumerate(res.item_names)
        }
    stages = [None] if loss == "squared" else [None, *_continuation_stages(loss, loss_parameters)]
    nodes_j = jnp.asarray(grid, dtype=float)
    weights_j = jnp.asarray(grid_weights, dtype=float)

    def solve(
        source: NDArray[np.float64], target: NDArray[np.float64], names: list[str]
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """Link draws (S, J, P) of the anchors ``names`` onto their target means (J, P)."""
        converged = jnp.zeros(source.shape[0], dtype=bool)
        if rasch:
            shift = jnp.asarray(source[..., 0].mean(axis=1) - target.mean(), dtype=float)
            for stage_params in stages:
                shift, _, converged = _consensus.shift_draws(
                    jnp.asarray(source[..., 0], dtype=float),
                    jnp.asarray(target[:, 0], dtype=float),
                    nodes_j,
                    weights_j,
                    shift,
                    stage_params,
                    loss=loss if stage_params is not None else "squared",
                    tol=jnp.asarray(tol, dtype=float),
                    max_iter=jnp.asarray(max_iter, dtype=jnp.int32),
                )
            shifts = np.asarray(shift, dtype=float)
            return (
                np.stack([np.ones_like(shifts), shifts], axis=-1),
                np.asarray(converged, dtype=bool),
            )
        blocks = _by_size([item_size[name] for name in names])
        kernels = tuple(kernel_of(k) for k, _ in blocks)
        sources = tuple(jnp.asarray(source[:, at, :k], dtype=float) for k, at in blocks)
        targets = tuple(jnp.asarray(target[at, :k], dtype=float) for k, at in blocks)
        constants = jax.vmap(_consensus.mean_mean_start, in_axes=(0, None))(sources, targets)
        for stage_params in stages:
            constants, _, converged = _consensus.link_draws(
                kernels,
                sources,
                targets,
                nodes_j,
                weights_j,
                constants,
                stage_params,
                loss=loss if stage_params is not None else "squared",
                tol=jnp.asarray(tol, dtype=float),
                max_iter=jnp.asarray(max_iter, dtype=jnp.int32),
            )
        return np.asarray(constants, dtype=float), np.asarray(converged, dtype=bool)

    links: dict[Hashable, NDArray[np.float64]] = {}
    link_converged: dict[Hashable, NDArray[np.bool_]] = {}
    draw_index: dict[Hashable, NDArray[np.int64]] = {}
    used_anchors: dict[Hashable, tuple[str, ...]] = {}
    reference_links: dict[Hashable, NDArray[np.float64]] = {}
    screening_rows: list[dict[str, object]] = []
    n_not_converged: dict[Hashable, int] = {}
    ref_flat = ref_draws.reshape(-1, *ref_draws.shape[2:])
    draw_index[reference] = _thin_indices(ref_flat.shape[0], n_link_draws if self_link else None)
    # Draws and means on the reference scale of the periods that others are linked onto.
    on_reference_scale = {reference: (ref_flat[draw_index[reference]], ref_mean)}
    for label in order:
        res = results[label]
        target_label = targets[label]
        target_draws, target_mean = on_reference_scale[target_label]
        target_index = {name: j for j, name in enumerate(results[target_label].item_names)}
        names = tuple(res.item_names)
        draws = _parameter_draws(res)
        draws = draws.reshape(-1, *draws.shape[2:])
        draw_index[label] = _thin_indices(draws.shape[0], n_link_draws)
        candidates = [
            name
            for name in names
            if name in target_index and (anchor_filter is None or name in anchor_filter)
        ]
        own = {name: j for j, name in enumerate(names)}
        rhats = {
            name: tuple(
                float(np.fmax(x, y))
                for x, y in zip(item_rhat[label][name], item_rhat[target_label][name], strict=True)
            )
            for name in candidates
        }
        passing = [name for name in candidates if max(rhats[name]) <= rhat_threshold]
        n_thresholds = max((item_size[name] for name in passing), default=2) - 1
        period_mean_ad = draws.mean(axis=0)
        src_b, tgt_b = (
            -mean[at] if rasch else -mean[at, 1 : 1 + n_thresholds] / mean[at, :1]
            for mean, at in (
                (period_mean_ad, [own[n] for n in passing]),
                (target_mean, [target_index[n] for n in passing]),
            )
        )
        if len(passing) >= 2:
            kept_mask, residual = mean_sigma_purification(
                src_b,
                tgt_b,
                fraction=float(purification_fraction),
                max_iterations=purification_iterations,
                scale=not rasch,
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
                    "rhat_a": np.nan if rasch else rhats[name][0],
                    "rhat_d": max(rhats[name] if rasch else rhats[name][1:]),
                    "residual": float(res_map.get(name, np.nan)),
                    "used": reason == "",
                    "reason": reason,
                }
            )
        if len(kept) < 2:
            raise IdentificationError(
                f"Period {label!r} has {len(kept)} anchor(s) with "
                + ("the reference" if target_label == reference else f"period {target_label!r}")
                + f" after screening ({len(candidates)} candidates); at least 2 are needed. "
                "link_through= links a period through another one."
            )
        used_anchors[label] = tuple(kept)
        thinned = draws[draw_index[label]]
        kept_target = target_mean[[target_index[n] for n in kept]]
        links[label], link_converged[label] = solve(
            thinned[:, [own[n] for n in kept]], kept_target, kept
        )
        n_not_converged[label] = int((~link_converged[label]).sum())
        if label in targets.values():
            linked = _linked(thinned, links[label])
            on_reference_scale[label] = (linked, linked.mean(axis=0))
        if self_link:
            # The same anchors, so that both links are the same functional (DESIGN.md §49.14).
            same = [
                other
                for other in reference_links
                if targets[other] == target_label and used_anchors[other] == tuple(kept)
            ]
            if same:
                reference_links[label] = reference_links[same[0]]
            else:
                reference_links[label], converged = solve(
                    target_draws[:, [target_index[n] for n in kept]], kept_target, kept
                )
                n_not_converged[label] += int((~converged).sum())
    screening_rows.sort(key=lambda row: period_names.index(row["period"]))

    unconverged = {
        label: [n for n in results[label].item_names if max(item_rhat[label][n]) > rhat_threshold]
        for label in period_names
    }
    unconverged = {label: names for label, names in unconverged.items() if names}
    if unconverged:
        warnings.warn(
            f"Items with R-hat above {rhat_threshold} (their posterior summaries are unreliable; "
            "as anchors they are not used for links): "
            + "; ".join(f"{label!r}: {', '.join(names)}" for label, names in unconverged.items()),
            ConvergenceWarning,
            stacklevel=stacklevel,
        )
    bad = {label: n for label, n in n_not_converged.items() if n > 0}
    if bad:
        warnings.warn(
            "Some per-draw links did not converge and were kept: "
            + ", ".join(f"{label!r}: {n}" for label, n in bad.items()),
            ConvergenceWarning,
            stacklevel=stacklevel,
        )

    return PeriodLinks(
        period_names=period_names,
        reference=reference,
        constants=links,
        reference_constants=reference_links,
        converged=link_converged,
        draw_index=draw_index,
        anchors=used_anchors,
        screening=pd.DataFrame(
            screening_rows,
            columns=["period", "item", "rhat_a", "rhat_d", "residual", "used", "reason"],
        ),
        rhat=item_rhat,
        settings={
            "reference": reference,
            "link_through": None if link_through is None else dict(link_through),
            "anchors": None if anchor_filter is None else sorted(anchor_filter),
            "n_link_draws": n_link_draws,
            "loss": loss,
            "loss_parameters": loss_parameters,
            "nodes": grid,
            "weights": grid_weights,
            "rhat_threshold": rhat_threshold,
            "purification_fraction": purification_fraction,
            "purification_iterations": purification_iterations,
            "model": next(iter(models)),
            "link_function": next(iter(link_fns)),
        },
    )


@full_precision
def link_periods(
    results: Mapping[Any, GibbsResult],
    *,
    reference: Hashable | None = None,
    anchors: Iterable[str] | None = None,
    n_link_draws: int | None = 1000,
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
) -> PeriodLinks:
    r"""Link the posterior draws of separately calibrated periods onto one of them (experimental).

    The screening and the per-draw robust Haebara links of :func:`consensus_calibration`
    (DESIGN.md §47.13–§47.15), for 2PL fits with or without ``item_covariates=``, without the
    combination. In addition the reference's own draws are linked onto its posterior means with
    each period's anchors: the target of the links is an estimate, and this is its uncertainty.
    Pass the result to
    :func:`~flexpyirt.experimental.population.consensus_population` as ``links=``.

    Parameters
    ----------
    results : mapping of hashable to GibbsResult
        Period label → posterior draws; one-factor, one-group 2PL results, all with the same link
        function. Items are matched by name.
    n_link_draws : int or None, default 1000
        Draws per period to link, evenly spaced over the concatenated chains; ``None`` links all.
        :func:`~flexpyirt.experimental.population.consensus_population` summarises the linked
        draws only, hence more than the 200 of :func:`consensus_calibration`.
    reference, anchors, loss, power, smoothing, huber_scale, nodes, weights, rhat_threshold, \
    purification_fraction, purification_iterations, tol, max_iter
        As in :func:`consensus_calibration`.

    Returns
    -------
    PeriodLinks

    Raises
    ------
    SpecificationError, IdentificationError
        As :func:`consensus_calibration`.

    Warns
    -----
    ExperimentalWarning
        Always.
    ConvergenceWarning
        When some links did not converge, or some items have :math:`\hat R` above
        ``rhat_threshold``.
    """
    warnings.warn(
        "link_periods is experimental; its API may change without notice",
        ExperimentalWarning,
        stacklevel=2,
    )
    check_precision()
    return _link_periods(
        results,
        hierarchical=None,
        two_pl_only=True,
        self_link=True,
        reference=reference,
        link_through=None,
        anchors=anchors,
        n_link_draws=n_link_draws,
        loss=loss,
        power=power,
        smoothing=smoothing,
        huber_scale=huber_scale,
        nodes=nodes,
        weights=weights,
        rhat_threshold=rhat_threshold,
        purification_fraction=purification_fraction,
        purification_iterations=purification_iterations,
        tol=tol,
        max_iter=max_iter,
        stacklevel=3,
    )


@dataclass(frozen=True)
class _TargetError:
    """Error of the links onto one target period, for :func:`_combine_items` (§47.21, §47.25).

    ``period`` is the target's position. ``own`` and ``linked`` are its draws (S, J, P) with and
    without the scale error that the combination does not count, ``thinning`` (J, P, P) the
    covariance of all its draws less that of the thinned ones, and ``constants`` maps the position
    of every period linked onto it, directly or through others, to the links (S, 2) of the target's
    draws onto its means on the anchors of that branch.
    """

    period: int
    own: NDArray[np.float64]
    linked: NDArray[np.float64]
    thinning: NDArray[np.float64]
    constants: dict[int, NDArray[np.float64]]

    def block(self, at: NDArray[np.int64], size: int) -> _TargetError:
        """Return the first ``size`` parameters of the items ``at``."""
        return _TargetError(
            period=self.period,
            own=self.own[:, at, :size],
            linked=self.linked[:, at, :size],
            thinning=self.thinning[at, :size, :size],
            constants=self.constants,
        )


def _combine_items(
    period_mean: NDArray[np.float64],
    period_cov: NDArray[np.float64],
    present: NDArray[np.bool_],
    prior_mean: NDArray[np.float64],
    prior_precision: NDArray[np.float64],
    consensus_prior_mean: NDArray[np.float64],
    consensus_prior_precision: NDArray[np.float64],
    *,
    names: list[str],
    errors: Sequence[_TargetError],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Combine items with the same number of parameters (DESIGN.md §47.17, §47.21).

    Shapes: ``period_mean`` (M, J, k), ``period_cov`` (M, J, k, k), ``present`` (M, J), the
    periods' priors (M, k) and (M, k, k). Returns the consensus mean, covariance, precision and
    the items at the fallback prior.
    """
    n_periods, n_items, k = period_mean.shape
    safe_cov = np.where(present[..., None, None], period_cov, np.eye(k))
    precisions = np.linalg.inv(safe_cov)
    mean_c, precision_c, positive_definite = _consensus.combine_gaussian(
        jnp.asarray(np.where(present[..., None], period_mean, 0.0), dtype=float),
        jnp.asarray(precisions, dtype=float),
        jnp.asarray(np.broadcast_to(prior_mean[:, None, :], (n_periods, n_items, k)), dtype=float),
        jnp.asarray(
            np.broadcast_to(prior_precision[:, None], (n_periods, n_items, k, k)), dtype=float
        ),
        jnp.asarray(np.broadcast_to(consensus_prior_mean, (n_items, k)), dtype=float),
        jnp.asarray(np.broadcast_to(consensus_prior_precision, (n_items, k, k)), dtype=float),
        jnp.asarray(present),
    )
    mean = np.asarray(mean_c, dtype=float)
    precision = np.asarray(precision_c, dtype=float)
    fallback = ~np.asarray(positive_definite, dtype=bool)
    cov = np.linalg.inv(precision)
    if not errors:
        return mean, cov, precision, fallback
    # The error of a target's posterior means moves every item linked onto it together, so it is
    # not in the per-item summaries (DESIGN.md §47.21, §49.14). The targets' draws are independent.
    weights = np.einsum("jkl,mjln->mjkn", cov, np.where(present[..., None, None], precisions, 0.0))
    extra = np.zeros_like(cov)
    for error in errors:
        shifts = np.zeros((n_periods, *error.own.shape))
        for m, c in error.constants.items():
            inverse_links = np.stack([1.0 / c[:, 0], -c[:, 1] / c[:, 0]], axis=-1)
            repeated = np.broadcast_to(mean, (c.shape[0], n_items, k))
            shifts[m] = _linked(repeated, inverse_links) - mean
        extra += _covariance_difference(
            *_target_uncertainty(weights, shifts, error.period, error.own, error.linked)
        )
        own_weights = weights[error.period]
        extra += own_weights @ error.thinning @ np.swapaxes(own_weights, -1, -2)
    # Items at the fallback prior do not depend on the links.
    cov = cov + np.where(fallback[:, None, None], 0.0, extra)
    bad_items = np.flatnonzero(np.linalg.eigvalsh(cov)[:, 0] <= 0.0)
    if bad_items.size:
        raise SpecificationError(
            "The covariance with the uncertainty of the links is not positive definite for "
            f"{', '.join(names[j] for j in bad_items)}; link more draws (n_link_draws)."
        )
    return mean, cov, np.linalg.inv(cov), fallback


@full_precision
def consensus_calibration(
    results: Mapping[Any, GibbsResult],
    *,
    reference: Hashable | None = None,
    link_through: Mapping[Any, Hashable] | None = None,
    anchors: Iterable[str] | None = None,
    n_link_draws: int | None = 200,
    target_uncertainty: bool = True,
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
    §47.11–§47.23), for posterior draws of the 2PL (:func:`gibbs_logistic_2pl` or
    :func:`gibbs_probit_2pl`), the graded model (:func:`gibbs_probit_graded`) or the Rasch model
    (:func:`gibbs_logistic_rasch`), one per period. For the graded model :math:`d` below stands for
    the thresholds :math:`d_1>\dots>d_{K-1}`. Rasch periods have unit slopes, so their links are
    shifts, :math:`A_s=1` and :math:`d^*=d-B_s`, and :math:`d` is the only parameter:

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
    5. **Uncertainty of the links' target** (``target_uncertainty=True``): the reference's own
       draws are linked onto its posterior means with the same anchors. They enter step 4 without
       their scale error, which is added to the result once, for all items alike.

    Parameters
    ----------
    results : mapping of hashable to GibbsResult
        Period label → posterior draws, in time order. One-factor, one-group results, all of the
        same model and link function; items are matched by name, and a graded item needs the same
        number of categories in every period.
    reference : hashable, optional
        Label of the reference period, whose scale the consensus uses; defaults to the first.
    link_through : mapping of hashable to hashable, optional
        Period → the period it is linked onto instead of the reference, for periods with fewer
        than two anchors in the reference (DESIGN.md §47.25). ``{"2025": "2024"}`` links 2025 onto
        the linked posterior means of 2024. Chains may be longer; each ends at the reference.
    anchors : iterable of str, optional
        Restrict the anchors of every period to these names; defaults to every item a period
        shares with the period it is linked onto.
    n_link_draws : int or None, default 200
        Draws per non-reference period to link (evenly spaced over the concatenated chains);
        ``None`` links all.
    target_uncertainty : bool, default True
        Whether the posterior covariances include the error of the reference's posterior means,
        the target of every link, and of the other targets of ``link_through`` (DESIGN.md §47.21,
        §47.25). It is common to all linked items; ``False`` leaves it out as Jewsbury et al.
        (2026) do, and the SDs of the anchors are then 15–25% too small.
    loss : {"pseudo_huber", "power", "squared"}, default "pseudo_huber"
        Loss of the Haebara criterion (DESIGN.md §47.2).
    power, smoothing, huber_scale : float
        Parameters of the loss, as in :func:`flexpyirt.link`.
    nodes, weights : array_like, optional
        Reference-scale nodes and weights of the link; by default 61 equally spaced nodes on
        :math:`[-6, 6]` weighted by the standard normal density (for Rasch periods, both scaled
        by the posterior mean of the reference's latent SD). ``nodes`` without ``weights``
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
        Fewer than two periods; a result that is not a one-factor, one-group 2PL, Rasch or
        graded ``GibbsResult``; mixed models or link functions; an item with different numbers of
        categories; an unknown ``reference``; invalid arguments.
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
    period_links = _link_periods(
        results,
        hierarchical=False,
        two_pl_only=False,
        self_link=target_uncertainty,
        reference=reference,
        link_through=link_through,
        anchors=anchors,
        n_link_draws=n_link_draws,
        loss=loss,
        power=power,
        smoothing=smoothing,
        huber_scale=huber_scale,
        nodes=nodes,
        weights=weights,
        rhat_threshold=rhat_threshold,
        purification_fraction=purification_fraction,
        purification_iterations=purification_iterations,
        tol=tol,
        max_iter=max_iter,
        stacklevel=3,
    )
    period_names, reference = period_links.period_names, period_links.reference
    ref = results[reference]

    item_names: list[str] = list(ref.item_names)
    for label in period_names:
        item_names += [name for name in results[label].item_names if name not in item_names]
    item_index = {name: j for j, name in enumerate(item_names)}
    size_of = _common_sizes(results)
    sizes = [size_of[name] for name in item_names]
    n_items, n_periods, width = len(item_names), len(period_names), max(sizes)
    consensus_prior_mean, consensus_prior_precision = _prior(ref.priors, width)

    period_mean = np.full((n_periods, n_items, width), np.nan)
    period_cov = np.full((n_periods, n_items, width, width), np.nan)
    item_rhat = np.full((n_periods, n_items, width), np.nan)
    present = np.zeros((n_periods, n_items), dtype=bool)
    prior_mean = np.zeros((n_periods, width))
    prior_precision = np.zeros((n_periods, width, width))
    linked_draws: dict[Hashable, NDArray[np.float64]] = {}
    period_items: dict[Hashable, tuple[str, ...]] = {}
    targets, _ = _link_order(period_names, reference, link_through)
    self_constants = period_links.reference_constants

    def branches(target: Hashable) -> dict[int, NDArray[np.float64]]:
        """Self-links of ``target`` for every period whose path to the reference passes it."""
        out = {}
        for label in targets:
            step = label
            while step != reference and targets[step] != target:
                step = targets[step]
            if step != reference:
                out[period_names.index(label)] = self_constants[step]
        return out

    errors: list[_TargetError] = []
    for m, label in enumerate(period_names):
        res = results[label]
        names = tuple(res.item_names)
        period_items[label] = names
        cols = [item_index[name] for name in names]
        present[m, cols] = True
        for name in names:
            values = period_links.rhat[label][name]
            item_rhat[m, item_index[name], : len(values)] = values
        draws = _parameter_draws(res)
        draws = draws.reshape(-1, *draws.shape[2:])
        n_own = draws.shape[-1]  # may be below ``width`` where the period has fewer categories
        if label == reference and target_uncertainty:
            # Without the error of its own scale, which is added once below (DESIGN.md §47.21).
            own = draws[period_links.draw_index[label]]
            self_links = np.mean(
                [c for other, c in self_constants.items() if targets[other] == reference], axis=0
            )
            summarised = _linked(own, self_links)
            linked = draws
            reference_draws = np.zeros((2, own.shape[0], n_items, width))
            reference_draws[0][:, cols, :n_own] = own
            reference_draws[1][:, cols, :n_own] = summarised
            prior_mean[m], prior_precision[m] = consensus_prior_mean, consensus_prior_precision
        elif label == reference:
            linked = summarised = draws
            prior_mean[m], prior_precision[m] = consensus_prior_mean, consensus_prior_precision
        else:
            constants = period_links.constants[label]
            thinned = draws[period_links.draw_index[label]]
            linked = summarised = _linked(thinned, constants)
            a_bar, b_bar = constants.mean(axis=0)
            m0, omega0 = _prior(res.priors, width)
            if width == 1:  # Rasch: d* = d - B
                prior_mean[m], prior_precision[m] = m0 - b_bar, omega0
            else:
                transform = np.eye(width)
                transform[0, 0] = 1.0 / a_bar
                transform[1:, 0] = -b_bar / a_bar
                inverse = np.linalg.inv(transform)
                prior_mean[m] = transform @ m0
                prior_precision[m] = inverse.T @ omega0 @ inverse
        linked_draws[label] = linked
        mean, cov = _moments(summarised)
        if label == reference and target_uncertainty:
            # The target itself, and what thinning does to the covariance of the own draws.
            mean, full_cov = _moments(draws)
            thinning = np.zeros((n_items, width, width))
            thinning[cols, :n_own, :n_own] = full_cov - _moments(own)[1]
            errors.append(
                _TargetError(m, reference_draws[0], reference_draws[1], thinning, branches(label))
            )
        elif target_uncertainty and label in targets.values():
            # Its link has removed its own scale error; it is a target on other anchors.
            own = np.zeros((summarised.shape[0], n_items, width))
            own[:, cols, :n_own] = summarised
            nothing = np.zeros((n_items, width, width))
            errors.append(_TargetError(m, own, own, nothing, branches(label)))
        period_mean[m, cols, :n_own] = mean
        period_cov[m, cols, :n_own, :n_own] = cov

    # Items with the same number of parameters are combined together (DESIGN.md §47.23).
    mean_np = np.full((n_items, width), np.nan)
    cov_np = np.full((n_items, width, width), np.nan)
    precision_np = np.full((n_items, width, width), np.nan)
    fallback = np.zeros(n_items, dtype=bool)
    for k, at in _by_size(sizes):
        block = np.ix_(at, range(k), range(k))
        mean_np[at, :k], cov_np[block], precision_np[block], fallback[at] = _combine_items(
            period_mean[:, at, :k],
            period_cov[:, at, :k, :k],
            present[:, at],
            prior_mean[:, :k],
            _leading_prior(prior_precision, k),
            consensus_prior_mean[:k],
            consensus_prior_precision[:k, :k],
            names=[item_names[j] for j in at],
            errors=[error.block(at, k) for error in errors],
        )
    if fallback.any():
        warnings.warn(
            f"The combined precision of {int(fallback.sum())} item(s) was not positive definite; "
            "they fall back to the consensus prior: "
            + ", ".join(name for name, f in zip(item_names, fallback, strict=True) if f),
            NotPositiveDefiniteWarning,
            stacklevel=2,
        )
    return ConsensusResult(
        item_names=tuple(item_names),
        period_names=period_names,
        reference=reference,
        mean=mean_np,
        cov=cov_np,
        precision=precision_np,
        fallback=fallback,
        present=present,
        period_mean=period_mean,
        period_cov=period_cov,
        prior_mean=prior_mean,
        prior_precision=prior_precision,
        links=period_links.constants,
        link_converged=period_links.converged,
        linked_draws=linked_draws,
        period_items=period_items,
        anchors=period_links.anchors,
        screening=period_links.screening,
        rhat=item_rhat,
        settings={**period_links.settings, "target_uncertainty": target_uncertainty},
        n_categories=tuple(sizes) if ref.n_categories is not None else None,
    )
