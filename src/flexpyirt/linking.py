r"""Differentiable IRT scale linking (Result / Python shell layer, DESIGN.md §16.5).

Public entry point :func:`link` and result object :class:`LinkResult` for characteristic-curve
linking of two separately calibrated scales via common items (Haebara, 1980; Stocking & Lord,
1983; Kim & Lee, 2006; Kolen & Brennan, 2014), with delta-method standard errors from the implicit
function theorem via JAX automatic differentiation (Ogasawara, 2001). Confirmatory
multidimensional models are linked by :math:`\theta^*=\mathbf A\theta+\boldsymbol\beta` (Li &
Lissitz, 2000; Oshima, Davey & Lee, 2000; DESIGN.md §19).
"""

from __future__ import annotations

import html
import math
import re
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, overload

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import scipy.linalg
from jax import Array

from flexpyirt._compile import LATENT_ITEM
from flexpyirt._core import _latent_log_weights_group
from flexpyirt._linking import (
    LinkingFamily,
    LinkingProblem,
    LinkLoss,
    LinkMethod,
    LinkTransformation,
    MultidimMultipleLinkingProblem,
    MultipleLinkingProblem,
    MultipleLinkMethod,
    PairLinkMethod,
    compose_constants,
    inverse_constants,
    joint_linking_jacobian,
    joint_linking_start,
    likelihood_linking_criterion,
    likelihood_linking_jacobian,
    likelihood_linking_parameters,
    linking_jacobians,
    linking_vcov,
    moment_constants,
    multidim_linking_jacobians,
    multidim_linking_vcov,
    multidim_multiple_constants,
    multidim_multiple_linking_jacobian,
    multiple_item_params,
    multiple_linking_jacobian,
    precision_weighted_constants,
    precision_weighted_item_covariances,
    precision_weighted_mask,
    precision_weighted_n_locations,
    proportional_fit,
    solve_joint_linking,
    solve_likelihood_linking,
    solve_linking,
    solve_multidim_linking,
    solve_multidim_multiple_linking,
    solve_multiple_linking,
    transform_kernel_params,
    transform_multidim_kernel_params,
    unpack_transformation,
)
from flexpyirt._names import names_of
from flexpyirt._precision import check_precision, float_dtype, full_precision
from flexpyirt.errors import ConvergenceWarning, FlexpyirtWarning, SpecificationError
from flexpyirt.items import (
    DichotomousKernel,
    FourPLKernel,
    GPCMKernel,
    ItemKernel,
    NominalKernel,
    irt_names,
    irt_thresholds,
    is_builtin_item_model,
)
from flexpyirt.latent import davidian_param_names, latent_param_names, mixture_param_names
from flexpyirt.result import _HTML_STYLE, FitResult, _frame_to_html_table

__all__ = [
    "LinkLoss",
    "LinkMethod",
    "LinkResult",
    "LinkTransformation",
    "MultipleLinkMethod",
    "MultipleLinkResult",
    "PairLinkMethod",
    "link",
    "link_chain",
    "link_multiple",
]

_CRITERION_METHODS: tuple[str, ...] = ("haebara", "stocking_lord")
_LINK_METHODS: tuple[str, ...] = (*_CRITERION_METHODS, "precision_weighted")
_LINK_LOSSES: tuple[str, ...] = ("squared", "power", "pseudo_huber")
_LOSS_DEFAULTS: dict[str, float] = {"power": 1.0, "smoothing": 1e-3, "huber_scale": 0.03}
"""Defaults of the robust-loss arguments of :func:`link` (DESIGN.md §47.7)."""
_LOSS_ARGUMENTS: dict[str, tuple[str, ...]] = {
    "squared": (),
    "power": ("power", "smoothing"),
    "pseudo_huber": ("huber_scale",),
}
_N_CONTINUATION = 5
"""Stages of the robust loss after the squared solution, relaxed to tight (DESIGN.md §47.5)."""

Sensitivity = tuple[FitResult, np.ndarray, np.ndarray]
r"""``(fit, free_ids, J)`` with :math:`J=\partial\hat\kappa/\partial\eta[\text{free\_ids}]`.

:math:`\kappa=(A,B)` for a unidimensional link and :math:`(\operatorname{vec}\mathbf A
\text{ row-major},\boldsymbol\beta)` for :math:`D` factors, so ``J`` has shape
``(D*D + D, len(free_ids))``; ``eta`` is the fit's free-parameter vector (DESIGN.md §35). A link
has one entry per side; a chain one per side of each link, multiplied through the chain rule."""


def delta_vcov(contributions: Iterable[Sensitivity], n_rows: int) -> np.ndarray | None:
    r"""Delta-method covariance :math:`\sum_fG_fV_fG_f^\top` from derivatives on several fits.

    ``contributions`` are ``(fit, free_ids, M)`` with ``M`` of shape ``(n_rows, len(free_ids))``,
    the derivative of the ``n_rows`` quantities with respect to ``fit._eta[free_ids]``. Entries
    on the same :class:`FitResult` object are added into one gradient :math:`G_f`, so its joint
    covariance :math:`V_f` (``fit.vcov``) carries the correlations between them; distinct fits are
    independent calibrations (DESIGN.md §35). Returns ``None`` when a fit with nonzero
    derivatives has no ``vcov``, or when any fit is rotated: its ``vcov`` leaves out the slopes
    (DESIGN.md §41.7).
    """
    contributions = list(contributions)
    if any(fit_res._rotation is not None for fit_res, _, _ in contributions):
        return None
    gradients: dict[int, tuple[FitResult, np.ndarray]] = {}
    for fit_res, fids, deriv in contributions:
        fids = np.asarray(fids, dtype=np.int64)
        if fids.size == 0:
            continue
        key = id(fit_res)
        if key not in gradients:
            gradients[key] = (fit_res, np.zeros((n_rows, fit_res._eta.shape[0])))
        np.add.at(gradients[key][1].T, fids, np.asarray(deriv, dtype=np.float64).T)
    cov = np.zeros((n_rows, n_rows))
    for fit_res, grad in gradients.values():
        if not np.any(grad):
            continue
        if fit_res.vcov is None:
            return None
        cov += grad @ np.asarray(fit_res.vcov, dtype=np.float64) @ grad.T
    return 0.5 * (cov + cov.T)


def _warn_rotated(what: str, labels: Sequence[str], *, stacklevel: int) -> None:
    """Warn that ``what`` reports no standard errors because the fits ``labels`` are rotated."""
    warnings.warn(
        f"{what} reports no standard errors (NaN) because of rotated exploratory fits "
        f"(FitResult.rotate(); here {', '.join(labels)}): their covariance matrix leaves out the "
        "slopes. The linking constants are not affected; link the unrotated fits for standard "
        "errors on their axes.",
        FlexpyirtWarning,
        stacklevel=stacklevel + 1,
    )


@partial(jax.jit, static_argnames=("kernel",))
def _curve_jacobian(kernel: ItemKernel, params: Array, points: Array) -> Array:
    r"""``(J, Q, K, P)`` derivatives of the category probabilities at ``points``."""
    jacobian: Callable[[Array], Array] = jax.jacfwd(lambda p: jnp.exp(kernel.log_prob(points, p)))
    return jax.vmap(jacobian)(params)


Grid = tuple[np.ndarray, np.ndarray]
"""Points ``(Q,)`` or ``(Q, D)`` on a form's own scale, and their weights ``(Q,)``."""


def _unusable_items(
    res: FitResult,
    est: dict[str, np.ndarray],
    fid: dict[str, np.ndarray],
    items: Sequence[str],
    *,
    grids: Sequence[Grid],
) -> list[str]:
    r"""Items whose covariance the delta method cannot use (DESIGN.md §47.26, #397).

    With :math:`\mathbf V_j` the block of ``res.vcov`` of item :math:`j`, the variance of its
    category curve is :math:`\sigma^2_{jk}(\theta)=\nabla P_{jk}(\theta)^\top\mathbf V_j\nabla
    P_{jk}(\theta)`. The variance of a quantity in :math:`[0,1]` is at most 1/4, so the
    linearization has failed when :math:`\sum_qw_q\sigma^2_{jk}(\theta_q)>1/4` on one of the
    ``grids`` (the points where the link evaluates the curves, on the scale of ``res``), when a
    variance is negative beyond rounding, or when one is not finite.
    """
    if res.vcov is None:
        return []
    vcov = np.asarray(res.vcov, dtype=np.float64)
    rounding = math.sqrt(float(np.finfo(np.asarray(res.vcov).dtype).eps))
    lookup = dict(res._model.items)
    by_kernel: dict[ItemKernel, list[str]] = {}
    for name in items:
        by_kernel.setdefault(res._model.item_kernel(lookup[name]), []).append(name)
    bad: set[str] = set()
    for kernel, names in by_kernel.items():
        ids = np.stack([fid[name] for name in names]).astype(np.int64)
        free = ids >= 0
        blocks = vcov[ids[:, :, None], ids[:, None, :]]
        blocks = np.where(free[:, :, None] & free[:, None, :], blocks, 0.0)
        failed = ~np.all(np.isfinite(blocks), axis=(1, 2))
        blocks = np.where(failed[:, None, None], 0.0, blocks)
        params = np.stack([est[name] for name in names])
        for points, weights in grids:
            used = np.asarray(weights) > 0.0
            share = np.asarray(weights, dtype=np.float64)[used]
            jac = np.asarray(
                _curve_jacobian(
                    kernel,
                    jnp.asarray(params, dtype=float),
                    jnp.asarray(np.asarray(points)[used], dtype=float),
                ),
                dtype=np.float64,
            )
            variance = np.einsum("jqkp,jpr,jqkr->jqk", jac, blocks, jac)
            size = np.einsum("jqkp,jpr,jqkr->jqk", np.abs(jac), np.abs(blocks), np.abs(jac))
            mean = np.einsum("q,jqk->jk", share / share.sum(), variance)
            failed |= ~np.all(mean <= 0.25, axis=1)  # also True for NaN
            failed |= np.any(variance < -rounding * size, axis=(1, 2))
        bad.update(name for name, is_bad in zip(names, failed, strict=True) if is_bad)
    return [name for name in items if name in bad]


@partial(jax.jit, static_argnames=("kernel",))
def _log_curve_scores(kernel: ItemKernel, params: Array, points: Array) -> tuple[Array, Array]:
    r"""``(J, Q, K)`` probabilities and the ``(J, Q, K, P)`` derivatives of their logarithms."""

    def scores(p: Array) -> tuple[Array, Array]:
        return jnp.exp(kernel.log_prob(points, p)), jax.jacfwd(partial(kernel.log_prob, points))(p)

    return jax.vmap(scores)(params)


def _step_items(
    res: FitResult,
    est: dict[str, np.ndarray],
    fid: dict[str, np.ndarray],
    items: Sequence[str],
    grid: Grid,
) -> list[str]:
    r"""Items whose curve is a step at the resolution of ``grid`` (one factor; #403).

    ``grid`` is the fitted latent distribution of ``res``, on its own scale. With
    :math:`s_{qk}` the derivative of :math:`\log P_{jk}(\theta_q)`, the information of one
    respondent with a known ability is :math:`\sum_qw_q\sum_kP_{jk}s_{qk}s_{qk}^\top`. What it
    says about the slope is :math:`\|r\|^2`, where :math:`r` is the part of the slope's score that
    the scores of the intercepts do not explain. A curve that is steep between the nodes varies at
    one node at most, where the slope and the intercept only shift the same logit, so :math:`r`
    vanishes: every larger slope fits the same. The slope is not determined when
    :math:`\|r\|^2\le\epsilon\sigma^2`, with :math:`\epsilon` the machine epsilon and
    :math:`\sigma` the SD of the latent distribution, that is, when a respondent's information
    about :math:`\sigma a` is lost in rounding (that about an intercept is of order 1). The
    standard error in ``res.vcov`` is then rounding error, so this rule does not use it
    (DESIGN.md §47.26).
    """
    points, weights = (np.asarray(x, dtype=np.float64) for x in grid)
    points, weights = points[weights > 0.0], weights[weights > 0.0]
    share = weights / weights.sum()
    variance = float(share @ (points - share @ points) ** 2)
    rounding = float(np.finfo(float_dtype()).eps)
    lookup = dict(res._model.items)
    by_kernel: dict[ItemKernel, list[str]] = {}
    for name in items:
        if fid[name][0] >= 0:  # the slope comes first (ItemKernel)
            by_kernel.setdefault(res._model.item_kernel(lookup[name]), []).append(name)
    found: set[str] = set()
    for kernel, names in by_kernel.items():
        params = jnp.asarray(np.stack([est[name] for name in names]), dtype=float)
        nodes = jnp.asarray(points, dtype=float)[:, None]
        probs, scores = (
            np.asarray(x, dtype=np.float64) for x in _log_curve_scores(kernel, params, nodes)
        )
        intercepts = [kernel.param_names.index(p) for p in kernel.intercept_params]
        root = np.sqrt(weights[:, None] * probs)[..., None]
        rows = np.where(root > 0.0, root * scores, 0.0).reshape(len(names), -1, params.shape[1])
        for name, block in zip(names, rows, strict=True):
            slope, others = block[:, 0], block[:, intercepts]
            if not np.all(np.isfinite(block)):
                found.add(name)
                continue
            size = np.linalg.norm(others, axis=0)
            unit = others[:, size > 0.0] / size[size > 0.0]
            left = slope - unit @ np.linalg.lstsq(unit, slope, rcond=None)[0]
            if float(left @ left) <= rounding * variance:
                found.add(name)
    return [name for name in items if name in found]


def _no_finite_variance(res: FitResult, fid: dict[str, np.ndarray], items: Sequence[str]) -> bool:
    """Whether ``res.vcov`` has no finite variance for any free parameter of ``items``."""
    ids = np.concatenate([fid[name] for name in items]).astype(np.int64)
    ids = ids[ids >= 0]
    if res.vcov is None or ids.size == 0:
        return False
    return not bool(np.any(np.isfinite(np.diag(np.asarray(res.vcov))[ids])))


def _undetermined_slopes(
    res: FitResult, est: dict[str, np.ndarray], fid: dict[str, np.ndarray], items: Sequence[str]
) -> list[str]:
    """Items whose slope has a standard error above the slope itself (one factor)."""
    if res.vcov is None:
        return []
    variances = np.diag(np.asarray(res.vcov, dtype=np.float64))
    lookup = dict(res._model.items)
    found = []
    for name in items:
        params = res._model.item_kernel(lookup[name]).param_names
        if "a" not in params:
            continue
        k = params.index("a")
        if fid[name][k] >= 0 and variances[int(fid[name][k])] > est[name][k] ** 2:
            found.append(name)
    return found


@dataclass(frozen=True)
class _LinkSide:
    """One fit of a link, for :func:`_warn_unusable`: its common items and those with a problem.

    ``unusable``: see :func:`_unusable_items`; ``steps``: see :func:`_step_items`.
    """

    label: str
    res: FitResult
    est: dict[str, np.ndarray]
    fid: dict[str, np.ndarray]
    used: Sequence[str]
    unusable: Sequence[str]
    steps: Sequence[str]


def _named(sides: Sequence[_LinkSide], items: Sequence[Sequence[str]]) -> str:
    """``"form 'a': ['i1']; form 'b': ['i2']"`` for the sides that have ``items``."""
    return "; ".join(
        f"{s.label}: {list(names)}" for s, names in zip(sides, items, strict=True) if names
    )


def _warn_unusable(
    what: str,
    sides: Sequence[_LinkSide],
    *,
    have_vcov: bool,
    converged: bool,
    no_errors: bool,
    undetermined: bool,
    averages_slopes: bool,
    stacklevel: int,
) -> None:
    """Warn when the constants or errors of the link ``what`` cannot be trusted (#397, #403).

    ``have_vcov`` says that the fits have the covariance matrices that standard errors need.
    ``no_errors`` says that the solver converged and yet the link has no standard errors for a
    reason that no other warning has given. ``undetermined`` says that the standard error of a
    slope constant :math:`A>0` exceeds :math:`A` (one factor), so that the linearization of
    :math:`1/A` has failed. ``averages_slopes`` marks the moment methods, whose constants depend
    on the value of a slope that only the calibration's stopping point has set.
    """
    missing = [s.label for s in sides if have_vcov and _no_finite_variance(s.res, s.fid, s.used)]
    steps = [list(s.steps) for s in sides]
    # The common items whose slope the calibration leaves open, by either rule.
    imprecise = [_undetermined_slopes(s.res, s.est, s.fid, s.used) for s in sides]
    loose = [
        [name for name in s.used if name in wide or name in s.steps]
        for s, wide in zip(sides, imprecise, strict=True)
    ]
    ruined = averages_slopes and any(steps)
    unusable = [
        [name for name in s.unusable if not (ruined and name in s.steps)]
        if s.label not in missing
        else []
        for s in sides
    ]
    remedy = "Leave such items out with items=, calibrate them again with a prior or fixed "
    messages = []
    if missing:
        messages.append(
            f"The covariance matrix of {', '.join(missing)} is unusable in {what}: it is not "
            "finite, so the link has no standard errors. The information matrix of that "
            "calibration is not positive definite, often because an item has diverged. Calibrate "
            "again with a prior or fixed parameters; leaving items out of the link does not help."
        )
    if any(unusable):
        messages.append(
            f"The covariance matrix of some common items is unusable in {what} "
            f"({_named(sides, unusable)}): it is "
            "not finite, has a negative variance, or is so large that the delta method fails. The "
            "calibration of these items has probably diverged (see HeywoodWarning). Do not trust "
            "the standard errors of this link or of anything computed from it. Leave the items "
            "out with items=, or calibrate them again with a prior or fixed parameters."
        )
    if ruined:
        messages.append(
            f"The constants of {what} and their standard errors are unusable: the method averages "
            "slopes, and the calibration does not determine the slopes of these common items: "
            f"{_named(sides, loose if undetermined else steps)}. They have probably diverged (see "
            f"HeywoodWarning). {remedy}parameters, or use a method that compares curves."
        )
    if no_errors and not messages:
        where = f" ({_named(sides, steps)})" if any(steps) else ""
        messages.append(
            f"{what} converged, but its standard errors cannot be computed, so the solution is "
            "unusable: the criterion has no strict minimum there. A common item with an extreme "
            f"slope can cause this{where}; check the slopes of the common items and the linking "
            "constants."
        )
    if undetermined and not messages:
        hint = (
            f" The slopes of these common items are not determined: {_named(sides, loose)}."
            if any(loose)
            else ""
        )
        messages.append(
            f"The constants of {what} are unusable: the standard error of A exceeds A.{hint} "
            f"{remedy}parameters, or use a method that compares curves."
        )
    if not converged:
        # Not the items that the warning about the covariance matrix has named already.
        diverged, wide = (
            [
                [name for name in names if name not in bad and (is_step or name not in s.steps)]
                for s, names, bad in zip(sides, lists, unusable, strict=True)
            ]
            for is_step, lists in ((True, steps), (False, imprecise))
        )
        causes = []
        if any(diverged):
            causes.append(
                "The slopes of these common items have diverged, which is the probable cause: "
                f"{_named(sides, diverged)}."
            )
        if any(wide):
            causes.append(
                "The slopes of these common items have a standard error above the slope: "
                f"{_named(sides, wide)}."
            )
        if causes:
            messages.append(
                f"{what} did not converge, so it has no standard errors. {' '.join(causes)} "
                f"{remedy}parameters."
            )
    for message in messages:
        warnings.warn(message, FlexpyirtWarning, stacklevel=stacklevel + 1)


def _usable_constants(a_const: Any, b_const: Any) -> bool:
    """Whether ``(A, B)`` is finite and ``A`` invertible (positive for one factor)."""
    if not (np.all(np.isfinite(a_const)) and np.all(np.isfinite(b_const))):
        return False
    if np.ndim(a_const) == 0:
        return bool(a_const > 0.0)
    return bool(np.linalg.matrix_rank(np.asarray(a_const)) == np.shape(a_const)[0])


def _to_form_scale(points: np.ndarray, a_const: Any, b_const: Any) -> np.ndarray:
    r"""Take base-scale points back to a form's own scale, :math:`\theta=A^{-1}(\theta^*-B)`."""
    if np.ndim(a_const) == 0:
        return np.asarray((points - b_const) / a_const)
    shifted = (points - np.asarray(b_const)).T
    return np.asarray(np.linalg.solve(np.asarray(a_const), shifted).T)


def _to_base_scale(points: np.ndarray, a_const: Any, b_const: Any) -> np.ndarray:
    r"""Take a form's points to the base scale, :math:`\theta^*=A\theta+B`."""
    if np.ndim(a_const) == 0:
        return np.asarray(a_const * points + b_const)
    return np.asarray(points @ np.asarray(a_const).T + np.asarray(b_const))


_LINK_TRANSFORMATIONS: tuple[str, ...] = ("diagonal", "orthogonal", "oblique")
_PV_COL_RE = re.compile(r"^pv\d+$")

_solve_linking = jax.jit(solve_linking, static_argnames=("method", "symmetric", "loss"))
_linking_vcov = jax.jit(linking_vcov, static_argnames=("method", "symmetric", "loss"))
_linking_jacobians = jax.jit(linking_jacobians, static_argnames=("method", "symmetric", "loss"))
_solve_multidim_linking = jax.jit(
    solve_multidim_linking, static_argnames=("method", "symmetric", "transformation", "loss")
)
_multidim_linking_vcov = jax.jit(
    multidim_linking_vcov, static_argnames=("method", "symmetric", "transformation", "loss")
)
_precision_weighted_item_covariances = jax.jit(precision_weighted_item_covariances)
_multidim_linking_jacobians = jax.jit(
    multidim_linking_jacobians, static_argnames=("method", "symmetric", "transformation", "loss")
)


def _split_constants(
    kappa: np.ndarray, n_factors: int, vcov: np.ndarray | None
) -> tuple[Any, Any, Any, Any]:
    """Return ``(A, B, A_se, B_se)`` from ``kappa = (vec A, beta)`` and its covariance."""
    d = n_factors
    ses = (
        np.sqrt(np.clip(np.diag(vcov), 0.0, None))
        if vcov is not None
        else np.full(kappa.shape, np.nan)
    )
    if d == 1:
        return float(kappa[0]), float(kappa[1]), float(ses[0]), float(ses[1])
    return (
        kappa[: d * d].reshape(d, d),
        kappa[d * d :].copy(),
        ses[: d * d].reshape(d, d),
        ses[d * d :].copy(),
    )


def _resolve_group(res: FitResult, group: str | None, role: str) -> tuple[str, int]:
    """Return ``(group_name, group_index)`` for ``source`` or ``target``, validating selection."""
    groups = [g for g, _ in res._model.resolved_groups()]
    if res._model.is_multigroup:
        if group is None:
            raise SpecificationError(
                f"{role} is a multiple-group FitResult; pass {role}_group= to select one of "
                f"{groups}."
            )
        if not isinstance(group, str) or group not in groups:
            raise SpecificationError(f"Unknown {role}_group={group!r}; available groups: {groups}.")
        return group, groups.index(group)
    if group is not None:
        raise SpecificationError(
            f"{role}_group= is only valid when {role} is a multiple-group FitResult."
        )
    return groups[0], 0


def _resolve_common_items(
    source: FitResult,
    target: FitResult,
    items: Iterable[str] | Mapping[str, str] | None,
) -> list[tuple[str, str]]:
    """Return validated ``(source_item, target_item)`` pairs of common items."""
    src_names = set(source._model.item_names)
    tgt_names = set(target._model.item_names)

    if items is None:
        pairs = [(name, name) for name in source._model.item_names if name in tgt_names]
        if not pairs:
            raise SpecificationError(
                "No common items found between source and target; pass items= as a "
                "{source_item: target_item} mapping if item names differ."
            )
        return pairs

    if isinstance(items, str):
        raise SpecificationError(
            "items must be an iterable of item names or a {source: target} mapping, not a str."
        )

    if isinstance(items, Mapping):
        if not items:
            raise SpecificationError("link() needs at least one common item.")
        pairs = list(
            zip(
                names_of(items.keys(), what="items= (source)", noun="item"),
                names_of(items.values(), what="items= (target)", noun="item"),
                strict=True,
            )
        )
        bad_src = [s for s, _ in pairs if s not in src_names]
        if bad_src:
            raise SpecificationError(f"Unknown source items in items=: {bad_src}.")
        bad_tgt = [t for _, t in pairs if t not in tgt_names]
        if bad_tgt:
            raise SpecificationError(f"Unknown target items in items=: {bad_tgt}.")
        seen_tgt: set[str] = set()
        dup_tgt: list[str] = []
        for _, t in pairs:
            if t in seen_tgt and t not in dup_tgt:
                dup_tgt.append(t)
            seen_tgt.add(t)
        if dup_tgt:
            raise SpecificationError(f"Duplicate target items in items= mapping: {dup_tgt}.")
        return pairs

    chosen = list(dict.fromkeys(names_of(items, what="items=", noun="item")))
    if not chosen:
        raise SpecificationError("link() needs at least one common item.")
    bad_src = [i for i in chosen if i not in src_names]
    if bad_src:
        raise SpecificationError(f"Unknown source items in items=: {bad_src}.")
    bad_tgt = [i for i in chosen if i not in tgt_names]
    if bad_tgt:
        raise SpecificationError(f"Unknown target items in items=: {bad_tgt}.")
    return [(i, i) for i in chosen]


def _fitted_grid(res: FitResult, group_name: str, group_idx: int) -> tuple[np.ndarray, np.ndarray]:
    r"""Return ``(nodes, weights)`` of ``res``'s fitted latent distribution.

    For a model with :math:`D > 1` factors, ``nodes`` is the ``(Q, D)`` product grid and the
    weights are the fitted multivariate normal's (DESIGN.md §15.30, §19).

    The weights are those the EM integrates with (DESIGN.md §4.4, §15.44, §16.4, §16.7): the
    fitted histogram for ``EmpiricalHistogram``; otherwise
    :math:`w_q=\operatorname{softmax}_q(b_q+\log g(\theta_q;\hat{\boldsymbol\xi}))` with the
    fixed node base weights :math:`b_q` (0 on equispaced grids, nonzero for Gauss–Hermite) and
    the fitted latent density :math:`g` (``Normal``, the standardized ``DavidianCurve`` or
    ``NormalMixture``, whose components are each normalized on the grid).
    """
    model = res._model
    n_factors = model.n_factors
    if n_factors > 1:
        grid = res._quadrature.grid(n_factors).astype(np.float64)
        lat_md = res.parameters[
            (res.parameters["group"] == group_name) & (res.parameters["item"] == LATENT_ITEM)
        ].set_index("param")["estimate"]
        names_md = list(model.latent_parameter_names())
        logw_md = _latent_log_weights_group(
            jnp.asarray(grid, dtype=float),
            jnp.asarray(res._quadrature.base_log_weights(n_factors), dtype=float),
            jnp.asarray(lat_md.loc[names_md].to_numpy(dtype=np.float64)),
            (0, 0),
        )
        w_md = np.exp(np.asarray(logw_md, dtype=np.float64))
        return grid, w_md / float(np.sum(w_md))
    nodes = res._quadrature.nodes().astype(np.float64)
    if model.is_empirical_histogram:
        assert res._eh_weights is not None
        w = np.asarray(res._eh_weights[group_idx], dtype=np.float64)
    else:
        lat = res.parameters[
            (res.parameters["group"] == group_name) & (res.parameters["item"] == LATENT_ITEM)
        ].set_index("param")["estimate"]
        kind = (model.davidian_degree, model.mixture_components)
        if kind[0] > 0:
            names = davidian_param_names(kind[0])
        elif kind[1] > 0:
            names = mixture_param_names(kind[1])
        else:
            names = latent_param_names(1)
        params = jnp.asarray(lat.loc[list(names)].to_numpy(dtype=np.float64))
        base = jnp.asarray(res._quadrature.base_log_weights(1), dtype=float)
        logw = _latent_log_weights_group(
            jnp.asarray(nodes, dtype=float)[:, None], base, params, kind
        )
        w = np.exp(np.asarray(logw, dtype=np.float64))
    return nodes, w / float(np.sum(w))


def _coerce_1d_float(arr: Any, name: str) -> np.ndarray:
    """Validate and convert ``arr`` to a non-empty finite 1-D float64 NumPy array."""
    try:
        out = np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SpecificationError(f"{name} must be a 1-D numeric array.") from exc
    if out.ndim != 1 or out.size == 0:
        raise SpecificationError(f"{name} must be a non-empty 1-D array, got shape {out.shape}.")
    if not np.all(np.isfinite(out)):
        raise SpecificationError(f"{name} must contain only finite values.")
    return out


def _coerce_nodes(arr: Any, n_factors: int) -> np.ndarray:
    """Validate user ``nodes``: 1-D for one factor, ``(Q, D)`` for ``D > 1`` factors."""
    if n_factors == 1:
        return _coerce_1d_float(arr, "nodes")
    try:
        out = np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SpecificationError("nodes must be a 2-D numeric array.") from exc
    if out.ndim != 2 or out.shape[0] == 0 or out.shape[1] != n_factors:
        raise SpecificationError(
            f"nodes must have shape (Q, {n_factors}) for a {n_factors}-factor model, got "
            f"{out.shape}."
        )
    if not np.all(np.isfinite(out)):
        raise SpecificationError("nodes must contain only finite values.")
    return out


def _resolve_grids(
    source: FitResult,
    src_gname: str,
    src_gidx: int,
    target: FitResult,
    tgt_gname: str,
    tgt_gidx: int,
    nodes: Any,
    weights: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(tgt_nodes, tgt_weights, src_nodes, src_weights)`` normalized to sum to 1."""
    if nodes is None and weights is None:
        tgt_nodes, tgt_weights = _fitted_grid(target, tgt_gname, tgt_gidx)
        src_nodes, src_weights = _fitted_grid(source, src_gname, src_gidx)
        return tgt_nodes, tgt_weights, src_nodes, src_weights

    if nodes is not None:
        u_nodes = _coerce_nodes(nodes, target._model.n_factors)
        n_nodes = u_nodes.shape[0]
        if weights is None:
            u_weights = np.full((n_nodes,), 1.0 / n_nodes, dtype=np.float64)
        else:
            u_weights = _coerce_1d_float(weights, "weights")
            if u_weights.shape != (n_nodes,):
                raise SpecificationError(
                    f"weights shape {u_weights.shape} must match nodes shape {u_nodes.shape}."
                )
            if np.any(u_weights < 0.0) or float(np.sum(u_weights)) <= 0.0:
                raise SpecificationError("weights must be non-negative with a positive sum.")
            u_weights = u_weights / float(np.sum(u_weights))
        return u_nodes, u_weights, u_nodes, u_weights

    # nodes is None and weights is not None
    tgt_nodes, _ = _fitted_grid(target, tgt_gname, tgt_gidx)
    u_weights = _coerce_1d_float(weights, "weights")
    if u_weights.shape != (tgt_nodes.shape[0],):
        raise SpecificationError(
            f"weights length {u_weights.size} must match target's quadrature length "
            f"{tgt_nodes.shape[0]} when nodes= is omitted."
        )
    if np.any(u_weights < 0.0) or float(np.sum(u_weights)) <= 0.0:
        raise SpecificationError("weights must be non-negative with a positive sum.")
    u_weights = u_weights / float(np.sum(u_weights))
    return tgt_nodes, u_weights, tgt_nodes, u_weights


def _extract_item_table(
    res: FitResult, group_name: str
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return ``(estimates, free_ids)`` dicts keyed by item name for one group."""
    sub = res.parameters[
        (res.parameters["group"] == group_name) & (res.parameters["item"] != LATENT_ITEM)
    ]
    est_piv = sub.pivot(index="item", columns="param", values="estimate")
    fid_piv = sub.pivot(index="item", columns="param", values="free_id")
    est_map: dict[str, np.ndarray] = {}
    fid_map: dict[str, np.ndarray] = {}
    for name, item_model in res._model.items:
        pnames = list(res._model.item_kernel(item_model).param_names)
        est_map[name] = est_piv.loc[name, pnames].to_numpy(dtype=np.float64)
        fid_map[name] = fid_piv.loc[name, pnames].to_numpy(dtype=np.int32)
    return est_map, fid_map


def _mean_mean_start(
    pairs: list[tuple[str, str]],
    kernels: dict[str, ItemKernel],
    src_est: dict[str, np.ndarray],
    tgt_est: dict[str, np.ndarray],
) -> np.ndarray:
    r"""Mean/Mean starting values :math:`(A_0, B_0)` (Loyd & Hoover, 1980; Kolen & Brennan, 2014).

    .. math::
        A_0 = \frac{\sum_{j\in\mathcal{C}} |a_j^{\mathrm{src}}|}
                   {\sum_{j\in\mathcal{C}} |a_j^{\mathrm{tgt}}|},
        \qquad
        B_0 = \bar b^{\mathrm{tgt}} - A_0 \bar b^{\mathrm{src}},

    computed across all common items (falling back to ``(1.0, 0.0)`` when slopes vanish). These
    are starting values only: absolute slopes are summed, and :math:`\bar b` pools every display
    threshold of every common item (one per dichotomous item, :math:`K_j - 1` per polytomous
    item), so polytomous items weigh more than in per-item Mean/Mean averages. A nominal item has
    no display thresholds; it contributes the single location
    :math:`-d_{K-1} / ((K-1)\,a)` (the crossing point of its first and last category curves),
    which transforms as :math:`A\,b + B` like a threshold.
    """
    sum_s = sum(abs(float(src_est[s][0])) for s, _ in pairs)
    sum_t = sum(abs(float(tgt_est[t][0])) for _, t in pairs)
    a0 = sum_s / sum_t if (sum_s > 1e-8 and sum_t > 1e-8) else 1.0
    if not (math.isfinite(a0) and a0 > 0.0):
        a0 = 1.0

    b_src: list[float] = []
    b_tgt: list[float] = []
    for s, t in pairs:
        if abs(float(src_est[s][0])) > 1e-8 and abs(float(tgt_est[t][0])) > 1e-8:
            k = kernels[s]
            if isinstance(k, NominalKernel):
                top = float(k.n_categories - 1)
                bs = np.array([-float(src_est[s][-1]) / (top * float(src_est[s][0]))])
                bt = np.array([-float(tgt_est[t][-1]) / (top * float(tgt_est[t][0]))])
            else:
                bs = np.asarray(irt_thresholds(k, jnp.asarray(src_est[s])), dtype=float)
                bt = np.asarray(irt_thresholds(k, jnp.asarray(tgt_est[t])), dtype=float)
            if np.all(np.isfinite(bs)) and np.all(np.isfinite(bt)):
                b_src.extend(bs.tolist())
                b_tgt.extend(bt.tolist())
    b0 = float(np.mean(b_tgt) - a0 * np.mean(b_src)) if b_src else 0.0
    if not math.isfinite(b0):
        b0 = 0.0
    return np.array([a0, b0], dtype=np.float64)


def _intercept_multipliers(kernel: ItemKernel, params: np.ndarray) -> np.ndarray:
    r"""Multiplier :math:`m_k` of the linear predictor for each intercept (DESIGN.md §19).

    1 for dichotomous and graded intercepts, :math:`k` for GPCM/PCM and :math:`\mathrm{ak}_k`
    for the nominal model, aligned with ``kernel.intercept_params``.
    """
    n_intercepts = len(kernel.intercept_params)
    if isinstance(kernel, GPCMKernel):
        return np.arange(1, n_intercepts + 1, dtype=np.float64)
    if isinstance(kernel, NominalKernel):
        d = kernel.n_factors
        return np.concatenate([params[d : d + n_intercepts - 1], [float(n_intercepts)]])
    return np.ones(n_intercepts, dtype=np.float64)


def _multidim_start(
    pairs: list[tuple[str, str]],
    kernels: dict[str, ItemKernel],
    src_est: dict[str, np.ndarray],
    tgt_est: dict[str, np.ndarray],
    n_factors: int,
    transformation: LinkTransformation,
) -> np.ndarray:
    r"""Return starting transformation parameters for multidimensional linking (DESIGN.md §19).

    With :math:`X_s, X_t` the common items' slope matrices, :math:`\mathbf a_s=\mathbf A^\top
    \mathbf a_t` gives the least-squares :math:`\mathbf A_0=X_t^{+}X_s` (oblique; the direct
    estimate of Oshima, Davey & Lee, 2000), its polar factor the orthogonal start, and
    :math:`A_{m,0}=\sum_j|a^{\mathrm{src}}_{jm}|/\sum_j|a^{\mathrm{tgt}}_{jm}|` the diagonal
    start. :math:`\boldsymbol\beta_0` solves :math:`d^{\mathrm{tgt}}_{jk}-d^{\mathrm{src}}_{jk}
    =-m_k\,\mathbf a_j^{\mathrm{tgt}\top}\boldsymbol\beta` by least squares.
    """
    d = n_factors
    x_s = np.stack([src_est[s][:d] for s, _ in pairs])
    x_t = np.stack([tgt_est[t][:d] for _, t in pairs])
    sum_s, sum_t = np.abs(x_s).sum(axis=0), np.abs(x_t).sum(axis=0)
    scales = np.where((sum_s > 1e-8) & (sum_t > 1e-8), sum_s / np.maximum(sum_t, 1e-8), 1.0)

    rows: list[np.ndarray] = []
    rhs: list[float] = []
    for s, t in pairs:
        kernel = kernels[s]
        names = list(kernel.param_names)
        at = [names.index(p) for p in kernel.intercept_params]
        for idx, mult in zip(at, _intercept_multipliers(kernel, tgt_est[t]), strict=True):
            rows.append(-mult * tgt_est[t][:d])
            rhs.append(float(tgt_est[t][idx] - src_est[s][idx]))
    beta = np.linalg.lstsq(np.stack(rows), np.asarray(rhs), rcond=None)[0]
    if not np.all(np.isfinite(beta)):
        beta = np.zeros(d)

    if transformation == "diagonal":
        return np.concatenate([scales, beta])
    a_ls = np.linalg.lstsq(x_t, x_s, rcond=None)[0]
    usable = bool(np.all(np.isfinite(a_ls))) and float(np.linalg.det(a_ls)) > 1e-6
    if transformation == "oblique":
        return np.concatenate([(a_ls if usable else np.diag(scales)).reshape(-1), beta])
    angles = np.zeros(d * (d - 1) // 2)
    dilation = float(np.mean(scales))
    if usable:
        u, sing, vt = np.linalg.svd(a_ls)
        rot = u @ vt
        if float(np.linalg.det(rot)) > 0.0:
            log_rot = np.real(scipy.linalg.logm(rot))
            upper = np.triu_indices(d, k=1)
            candidate = -0.5 * (log_rot - log_rot.T)[upper]
            if np.all(np.isfinite(candidate)):
                angles = candidate
                dilation = float(np.mean(sing))
    return np.concatenate([[dilation], angles, beta])


def _transformed_items_table(
    source: FitResult,
    src_est: dict[str, np.ndarray],
    common_src: set[str],
    a_const: float | np.ndarray,
    b_const: float | np.ndarray,
) -> pd.DataFrame:
    """Transform all source items to the target scale, adding display IRT thresholds."""
    a_arr = jnp.asarray(a_const, dtype=float)
    b_arr = jnp.asarray(b_const, dtype=float)
    transform = transform_kernel_params if a_arr.ndim == 0 else transform_multidim_kernel_params

    param_cols = list(
        dict.fromkeys(
            p for _, m in source._model.items for p in source._model.item_kernel(m).param_names
        )
    )
    irt_cols = list(
        dict.fromkeys(
            p for _, m in source._model.items for p in irt_names(source._model.item_kernel(m))
        )
    )
    rows: list[dict[str, Any]] = []
    for name, item_model in source._model.items:
        kernel = source._model.item_kernel(item_model)
        xi_star = transform(kernel, jnp.asarray(src_est[name], dtype=float), a_arr, b_arr)
        b_star = irt_thresholds(kernel, xi_star)
        row: dict[str, Any] = {
            "item": name,
            "model": item_model.name,
            "common": name in common_src,
        }
        for col in param_cols:
            row[col] = math.nan
        for p, val in zip(kernel.param_names, np.asarray(xi_star, dtype=float), strict=True):
            row[p] = float(val)
        for col in irt_cols:
            row[col] = math.nan
        for p, val in zip(irt_names(kernel), np.asarray(b_star, dtype=float), strict=True):
            row[p] = float(val)
        rows.append(row)
    return pd.DataFrame(rows, columns=["item", "model", "common", *param_cols, *irt_cols])


def _common_families(
    pairs: list[tuple[str, str]],
    common_kernels: dict[str, ItemKernel],
    source: FitResult,
    src_est: dict[str, np.ndarray],
    src_fid: dict[str, np.ndarray],
    target: FitResult,
    tgt_est: dict[str, np.ndarray],
    tgt_fid: dict[str, np.ndarray],
) -> tuple[
    list[LinkingFamily], list[tuple[str, str]], list[int], list[int], np.ndarray, np.ndarray
]:
    """Group common items by kernel for the JAX core.

    Returns ``(families, ordered_pairs, src_fids, tgt_fids, eta_s, eta_t)``: ``ordered_pairs`` are
    the pairs in family order (the item order of the core's outputs), and ``eta_s``/``eta_t`` the
    common items' free parameters at the free ids ``src_fids``/``tgt_fids``.
    """
    src_fids = sorted({int(f) for s, _ in pairs for f in src_fid[s] if f >= 0})
    tgt_fids = sorted({int(f) for _, t in pairs for f in tgt_fid[t] if f >= 0})
    src_fid_pos = {fid: idx for idx, fid in enumerate(src_fids)}
    tgt_fid_pos = {fid: idx for idx, fid in enumerate(tgt_fids)}

    eta_s = (
        np.asarray(source._eta[src_fids], dtype=np.float64)
        if src_fids
        else np.zeros((0,), dtype=np.float64)
    )
    eta_t = (
        np.asarray(target._eta[tgt_fids], dtype=np.float64)
        if tgt_fids
        else np.zeros((0,), dtype=np.float64)
    )

    by_kernel: dict[ItemKernel, list[tuple[str, str]]] = {}
    for s_name, t_name in pairs:
        by_kernel.setdefault(common_kernels[s_name], []).append((s_name, t_name))

    families: list[LinkingFamily] = []
    for kernel, k_pairs in by_kernel.items():
        s_params = np.stack([src_est[s] for s, _ in k_pairs], axis=0)
        t_params = np.stack([tgt_est[t] for _, t in k_pairs], axis=0)
        s_idx = np.stack(
            [
                np.array([src_fid_pos.get(int(f), -1) for f in src_fid[s]], dtype=np.int32)
                for s, _ in k_pairs
            ],
            axis=0,
        )
        t_idx = np.stack(
            [
                np.array([tgt_fid_pos.get(int(f), -1) for f in tgt_fid[t]], dtype=np.int32)
                for _, t in k_pairs
            ],
            axis=0,
        )
        families.append(
            LinkingFamily(
                kernel=kernel,
                src_params=jnp.asarray(s_params, dtype=float),
                tgt_params=jnp.asarray(t_params, dtype=float),
                src_free_index=jnp.asarray(s_idx, dtype=jnp.int32),
                tgt_free_index=jnp.asarray(t_idx, dtype=jnp.int32),
            )
        )
    ordered_pairs = [pair for k_pairs in by_kernel.values() for pair in k_pairs]
    return families, ordered_pairs, src_fids, tgt_fids, eta_s, eta_t


@dataclass(frozen=True)
class LinkResult:
    r"""Result of :func:`flexpyirt.link` for linear transformation :math:`\theta^* = A\theta + B`.

    For models with :math:`D > 1` factors the transformation is
    :math:`\boldsymbol\theta^* = \mathbf A\boldsymbol\theta + \boldsymbol\beta` and the constants
    are arrays (DESIGN.md §19).

    Attributes
    ----------
    A : float or ndarray
        Slope linking constant (:math:`A > 0`); for :math:`D > 1` factors the ``(D, D)`` matrix
        :math:`\mathbf A`.
    B : float or ndarray
        Intercept linking constant; for :math:`D > 1` factors the ``(D,)`` vector
        :math:`\boldsymbol\beta`.
    A_se : float or ndarray
        Delta-method standard error of ``A`` (Ogasawara, 2001), or ``NaN`` if unavailable; same
        shape as ``A``. Entries of a diagonal :math:`\mathbf A` that are zero by construction have
        standard error 0.
    B_se : float or ndarray
        Delta-method standard error of ``B`` (Ogasawara, 2001), or ``NaN`` if unavailable; same
        shape as ``B``.
    vcov : ndarray or None
        ``(2, 2)`` asymptotic covariance matrix of ``(A, B)``; for :math:`D > 1` factors the
        ``(D*D + D, D*D + D)`` covariance of ``(A.ravel(), B)`` (row-major), of rank at most the
        number of free transformation parameters. ``None`` if unavailable (the optimizer did not
        converge, ``se=None`` on a side with free common-item parameters, all common parameters
        are fixed, or the criterion Hessian is not positive definite).
    criterion : float
        Minimized Haebara or Stocking–Lord criterion value at ``(A, B)``, with the robust loss
        when one was used (for a link from :func:`link_multiple`, the criterion over all forms;
        NaN for its moment methods, for ``"precision_weighted"`` and for :func:`link_chain`).
    method : {"haebara", "stocking_lord", "precision_weighted", "mean_mean", \
"mean_geometric_mean", "likelihood", "independent_likelihood", "joint_haebara"}
        Linking method used (the last five only from :func:`link_multiple`; for
        :func:`link_chain`, the first link's).
    symmetric : bool
        Whether the symmetric (two-direction) criterion was minimized.
    transformation : {"diagonal", "orthogonal", "oblique"}
        Family of :math:`\mathbf A` (always ``"diagonal"`` for unidimensional models, where the
        three coincide).
    loss : {"squared", "power", "pseudo_huber"}
        Loss of the ``"haebara"`` or ``"joint_haebara"`` criterion (``"squared"`` otherwise;
        DESIGN.md §47). For :func:`link_chain`, the first link's, like ``method`` and
        ``loss_parameters``.
    loss_parameters : dict
        Parameters of a robust loss: ``{"power": p, "smoothing": eps}`` or
        ``{"huber_scale": delta}`` (empty for ``"squared"``).
    item_weights : dict
        Weight of every common item in the criterion, by source item name (empty when no
        ``item_weights`` were given: 1 each). From :func:`link_multiple`, the form's own weights;
        for :func:`link_chain`, the first link's.
    converged : bool
        Whether the Newton optimizer met ``grad_norm <= tol``.
    n_iter : int
        Number of Newton iterations performed.
    grad_norm : float
        Infinity norm :math:`\|\nabla F(A, B)\|_\infty` at the returned ``(A, B)``.
    common_items : tuple of str
        Common item names (on the source scale) used in the linking criterion.
    item_constants : DataFrame or None
        For ``method="precision_weighted"`` only (``None`` otherwise): one row per location
        estimate of a common item (one row for a dichotomous item, :math:`K-1` for a graded or
        generalized partial credit item), with ``item``, ``location`` (the boundary or step
        :math:`k`, 1 for a dichotomous item), the item's slope ratio ``u`` and the location's
        ``v``, their delta-method standard errors ``u_se`` and ``v_se``, and their shares
        ``u_weight`` and ``v_weight`` of the precision weights. ``u``, ``u_se`` and
        ``u_weight`` describe the item and repeat on each of its rows; ``v_weight`` sums to 1
        over the rows and ``u_weight`` over the items. A location weight can be negative when
        an item's locations are strongly correlated (DESIGN.md §48, item 8).
    items : DataFrame
        All source items transformed onto the target scale (columns ``item``, ``model``,
        ``common``, internal slope–intercept parameters ``a``, ``d``/``d1..``, ``g``, ``u``, and
        display IRT thresholds ``b``/``b1..``; slopes ``a1..aD`` and no thresholds for
        :math:`D > 1` factors). Directly usable with :meth:`Model.fix_from`.
        For fixed-slope models (Rasch, PCM) the transformed slope is :math:`a^* = 1/A`, not 1:
        the items keep their response curves on the target scale, so ``fix_from`` fixes the slope
        at :math:`1/A` (they are unit-slope items again only when :math:`A = 1`).
    """

    A: Any
    B: Any
    A_se: Any
    B_se: Any
    vcov: np.ndarray | None
    criterion: float
    method: PairLinkMethod | MultipleLinkMethod
    symmetric: bool
    transformation: LinkTransformation
    converged: bool
    n_iter: int
    grad_norm: float
    common_items: tuple[str, ...]
    items: pd.DataFrame
    _source_group: str = field(repr=False)
    _target_group: str = field(repr=False)
    loss: LinkLoss = "squared"
    loss_parameters: dict[str, float] = field(default_factory=dict)
    item_weights: dict[str, float] = field(default_factory=dict)
    item_constants: pd.DataFrame | None = field(default=None, repr=False, compare=False)
    _factor_names: tuple[str, ...] = field(default=(), repr=False)
    _sensitivity: tuple[Sensitivity, ...] = field(default=(), repr=False, compare=False)
    """Derivatives of the constants with respect to the free parameters of the fits they come from
    (links with standard errors; empty otherwise). See :data:`Sensitivity`."""
    _fits: tuple[FitResult, FitResult] | None = field(default=None, repr=False, compare=False)
    """``(source, target)`` fits of the link (``None`` for a hand-made ``LinkResult``)."""
    _n_links: int = field(default=1, repr=False)
    """Number of links composed by :func:`link_chain` (1 for :func:`link`)."""
    _n_forms: int = field(default=0, repr=False)
    """Number of forms linked together by :func:`link_multiple` (0 for :func:`link`)."""

    @overload
    def transform_theta(self, theta: float) -> float: ...

    @overload
    def transform_theta(self, theta: pd.Series[Any]) -> pd.Series[Any]: ...

    @overload
    def transform_theta(self, theta: pd.DataFrame) -> pd.DataFrame: ...

    @overload
    def transform_theta(self, theta: np.ndarray | jax.Array) -> np.ndarray: ...

    def transform_theta(self, theta: Any) -> Any:
        r"""Transform ability estimates from the source scale to the target scale.

        Applies :math:`\theta^* = A\theta + B` to a ``theta`` column and to every plausible-value
        column ``pv1``, ``pv2``, ... (both are transformed when both are present), and
        :math:`\mathrm{SE}^* = A\,\mathrm{SE}` to an ``se`` column. :math:`(A, B)` are treated as
        known, so the transformed SEs exclude linking error (the sampling variability of
        :math:`(\hat A, \hat B)` summarized by :attr:`vcov`).

        For :math:`D > 1` factors, :math:`\boldsymbol\theta^* = \mathbf A\boldsymbol\theta +
        \boldsymbol\beta` is applied to the columns ``theta_<factor>`` (and to each draw
        ``pv<m>_<factor>``) of a score table, or to the last axis (length :math:`D`) of an array.
        Columns ``se_<factor>`` become :math:`A_m\,\mathrm{se}_m` when :math:`\mathbf A` is
        diagonal and ``NaN`` otherwise (the standard error of a rotated score needs the posterior
        covariance, which the score table does not carry). Scalars and Series are not accepted.

        Parameters
        ----------
        theta : float, ndarray, Series, or DataFrame
            Source-scale ability scores. Accepts:

            - a :class:`pandas.DataFrame` returned by :meth:`FitResult.score` (either columns
              ``theta`` and optional ``se``, or plausible-value columns ``pv1``, ``pv2``, ...);
            - a :class:`pandas.Series`;
            - a scalar float/int;
            - a NumPy / JAX array or array-like.

        Returns
        -------
        float, ndarray, Series, or DataFrame
            Transformed scores on the target scale (same container type as ``theta``).

        Raises
        ------
        SpecificationError
            If ``theta`` is a boolean or a DataFrame lacking ``theta`` / ``pv*`` columns.
        """
        if isinstance(theta, bool):
            raise SpecificationError("transform_theta() does not accept a boolean.")
        if self._factor_names:
            return self._transform_theta_multidim(theta)
        if isinstance(theta, pd.DataFrame):
            out = theta.copy()
            pv_cols = [c for c in out.columns if isinstance(c, str) and _PV_COL_RE.match(c)]
            if "theta" not in out.columns and not pv_cols:
                raise SpecificationError(
                    "DataFrame passed to transform_theta() must contain a 'theta' column or "
                    "plausible-value columns ('pv1', ...)."
                )
            if "theta" in out.columns:
                out["theta"] = self.A * out["theta"].astype(float) + self.B
                if "se" in out.columns:
                    out["se"] = self.A * out["se"].astype(float)
            for col in pv_cols:
                out[col] = self.A * out[col].astype(float) + self.B
            return out
        if isinstance(theta, pd.Series):
            return self.A * theta.astype(float) + self.B
        if isinstance(theta, (int, float, np.number)):
            return float(self.A * float(theta) + self.B)
        arr = np.asarray(theta, dtype=np.float64)
        return self.A * arr + self.B

    def _transform_theta_multidim(self, theta: Any) -> Any:
        """Apply ``A @ theta + B`` to a multidimensional score table or array."""
        a_mat = np.asarray(self.A, dtype=np.float64)
        beta = np.asarray(self.B, dtype=np.float64)
        names = self._factor_names
        n_factors = len(names)
        if isinstance(theta, pd.DataFrame):
            out = theta.copy()
            theta_cols = [f"theta_{f}" for f in names]
            pv_draws = sorted(
                {
                    int(c[2:].split("_", 1)[0])
                    for c in out.columns
                    if isinstance(c, str) and re.match(r"^pv\d+_", c)
                }
            )
            has_theta = all(c in out.columns for c in theta_cols)
            if not has_theta and not pv_draws:
                raise SpecificationError(
                    "DataFrame passed to transform_theta() must contain the columns "
                    f"{theta_cols} or plausible-value columns ('pv1_{names[0]}', ...)."
                )
            if has_theta:
                out[theta_cols] = out[theta_cols].to_numpy(dtype=np.float64) @ a_mat.T + beta
                se_cols = [f"se_{f}" for f in names]
                if all(c in out.columns for c in se_cols):
                    se = out[se_cols].to_numpy(dtype=np.float64)
                    is_diagonal = bool(np.all(a_mat == np.diag(np.diag(a_mat))))
                    out[se_cols] = se * np.diag(a_mat) if is_diagonal else np.full_like(se, np.nan)
            for m in pv_draws:
                cols = [f"pv{m}_{f}" for f in names]
                missing = [c for c in cols if c not in out.columns]
                if missing:
                    raise SpecificationError(f"Plausible-value columns {missing} are missing.")
                out[cols] = out[cols].to_numpy(dtype=np.float64) @ a_mat.T + beta
            return out
        if isinstance(theta, (pd.Series, int, float, np.number)):
            raise SpecificationError(
                f"transform_theta() of a {n_factors}-factor link needs a score table or an array "
                f"whose last axis has length {n_factors}."
            )
        arr = np.asarray(theta, dtype=np.float64)
        if arr.ndim == 0 or arr.shape[-1] != n_factors:
            raise SpecificationError(
                f"theta must have a last axis of length {n_factors}, got shape {arr.shape}."
            )
        return arr @ a_mat.T + beta

    @property
    def _dimension(self) -> int:
        """Number of factors :math:`D` of the link (1 for a unidimensional link)."""
        return len(self._factor_names) or 1

    def _kappa(self) -> np.ndarray:
        r"""Constants as one vector :math:`(\operatorname{vec}\mathbf A, \boldsymbol\beta)`."""
        return np.concatenate(
            [np.ravel(np.asarray(self.A, dtype=np.float64)), np.ravel(np.asarray(self.B))]
        ).astype(np.float64)

    def inverse(self) -> LinkResult:
        r"""Return the link in the opposite direction, from the target scale to the source scale.

        :math:`\theta=A^{-1}\theta^*-B/A`, so :math:`(A',B')=(1/A,\,-B/A)`, with delta-method
        standard errors from the same derivatives (DESIGN.md §35). For :math:`D>1` factors,
        :math:`(\mathbf A',\boldsymbol\beta')=(\mathbf A^{-1},-\mathbf A^{-1}\boldsymbol\beta)`.
        Unlike ``link(target, source)``, which minimizes the criterion in the other direction (a
        different estimate unless ``symmetric=True``), this is the exact inverse of this link.
        ``items`` are the target fit's items on the source scale. Links from :func:`link`,
        :func:`link_chain` or :func:`link_multiple` only.

        Returns
        -------
        LinkResult

        Raises
        ------
        SpecificationError
            For a ``LinkResult`` not made by :func:`link`, :func:`link_chain` or
            :func:`link_multiple`.
        """
        if self._fits is None:
            raise SpecificationError("inverse() needs a LinkResult made by link() or link_chain().")
        d = self._dimension
        kappa = jnp.asarray(self._kappa(), dtype=float)
        inv = np.asarray(inverse_constants(kappa, d), dtype=np.float64)
        deriv = np.asarray(jax.jacobian(lambda k: inverse_constants(k, d))(kappa), dtype=float)
        sensitivity = tuple((f, fids, deriv @ jac) for f, fids, jac in self._sensitivity)
        vcov = None
        if self.vcov is not None:
            vcov = deriv @ np.asarray(self.vcov) @ deriv.T
            vcov = 0.5 * (vcov + vcov.T)
        a_new, b_new, a_se, b_se = _split_constants(inv, d, vcov)
        source, target = self._fits
        tgt_est, _ = _extract_item_table(target, self._target_group)
        return replace(
            self,
            A=a_new,
            B=b_new,
            A_se=a_se,
            B_se=b_se,
            vcov=vcov,
            items=_transformed_items_table(target, tgt_est, set(), a_new, b_new),
            common_items=(),
            item_constants=None,
            _source_group=self._target_group,
            _target_group=self._source_group,
            _factor_names=target._model.factor_names if d > 1 else (),
            _sensitivity=sensitivity,
            _fits=(target, source),
        )

    def _constants_table(self) -> pd.DataFrame:
        if not self._factor_names:
            return pd.DataFrame(
                [
                    {"constant": "A", "estimate": self.A, "se": self.A_se},
                    {"constant": "B", "estimate": self.B, "se": self.B_se},
                ]
            )
        n_factors = len(self._factor_names)
        rows = [
            {
                "constant": f"A[{i + 1},{j + 1}]",
                "estimate": float(self.A[i, j]),
                "se": float(self.A_se[i, j]),
            }
            for i in range(n_factors)
            for j in range(n_factors)
        ]
        rows += [
            {"constant": f"B[{i + 1}]", "estimate": float(self.B[i]), "se": float(self.B_se[i])}
            for i in range(n_factors)
        ]
        return pd.DataFrame(rows)

    def _labels(self) -> tuple[str, str]:
        """Return ``(variant label, constants text)`` for the summaries."""
        sym = "symmetric" if self.symmetric else "non-symmetric"
        if self.loss != "squared":
            params = ", ".join(f"{k}={v:g}" for k, v in self.loss_parameters.items())
            sym = f"{sym}, {self.loss} loss ({params})"
        if self.item_weights:
            sym = f"{sym}, weighted items"
        if self._n_forms:
            sym = f"simultaneous, {self._n_forms} forms"
        if self._n_links > 1:
            sym = f"chain of {self._n_links} links"
        if not self._factor_names:
            return sym, f"A={self.A:.4f}, B={self.B:.4f}"
        a_text = np.array2string(np.asarray(self.A), precision=4, separator=", ")
        b_text = np.array2string(np.asarray(self.B), precision=4, separator=", ")
        return f"{sym}, {self.transformation}", f"A={a_text}, B={b_text}".replace("\n", "")

    def summary(self, *, digits: int = 4) -> str:
        """Return a readable plain-text summary of the linking result.

        Parameters
        ----------
        digits : int, default 4
            Number of decimal places for floating-point values.

        Returns
        -------
        str
        """
        if isinstance(digits, bool) or not isinstance(digits, int) or digits < 0:
            raise SpecificationError(f"digits must be a non-negative integer, got {digits!r}.")

        def _fmt(v: float) -> str:
            return f"{v:.{digits}f}"

        sym_label = self._labels()[0]
        status = "Converged" if self.converged else "NOT converged"
        const_str = self._constants_table().to_string(index=False, float_format=_fmt, na_rep="NaN")
        items_str = self.items.to_string(index=False, float_format=_fmt, na_rep="NaN")
        lines = [
            f"flexpyirt LinkResult ({self.method}, {sym_label})",
            f"  Common items:  {len(self.common_items)} / {len(self.items)} source items",
            f"  Criterion:     {self.criterion:.{max(digits, 6)}g}",
            f"  Convergence:   {status} ({self.n_iter} iterations, max|grad|={self.grad_norm:.2e})",
            "",
            "Linking constants (theta* = A * theta + B):",
            const_str,
            "",
        ]
        if self.item_constants is not None:
            lines += [
                "Common-item linking constants (precision weighted):",
                self.item_constants.to_string(index=False, float_format=_fmt, na_rep="NaN"),
                "",
            ]
        lines += ["Transformed source items (target scale):", items_str]
        return "\n".join(lines)

    def __str__(self) -> str:
        """Concise one-line summary."""
        sym, constants = self._labels()
        status = "converged" if self.converged else "NOT converged"
        return (
            f"LinkResult(method={self.method!r}, {sym}, {constants}, "
            f"criterion={self.criterion:.4g}, {status} in {self.n_iter} iters)"
        )

    def _repr_html_(self) -> str:
        """HTML summary for Jupyter notebooks."""
        sym = self._labels()[0]
        status = "Converged" if self.converged else "NOT converged"
        meta = [
            ("Method", f"{self.method} ({sym})"),
            ("Common items", f"{len(self.common_items)} / {len(self.items)} source items"),
            ("Criterion", f"{self.criterion:.6g}"),
            ("Convergence", f"{status} ({self.n_iter} iterations, max|grad|={self.grad_norm:.2e})"),
        ]
        meta_rows = "".join(
            f"<tr><th>{html.escape(k)}</th><td>{html.escape(v)}</td></tr>" for k, v in meta
        )
        const_html = _frame_to_html_table(self._constants_table(), digits=4)
        anchors_html = (
            ""
            if self.item_constants is None
            else "<h4>Common-item linking constants (precision weighted)</h4>"
            + _frame_to_html_table(self.item_constants, digits=4)
        )
        items_html = _frame_to_html_table(self.items, digits=4)
        return (
            f"{_HTML_STYLE}"
            '<div class="flexpyirt-result">'
            '<div class="flexpyirt-header">flexpyirt LinkResult</div>'
            f'<table class="flexpyirt-meta"><tbody>{meta_rows}</tbody></table>'
            "<h4>Linking constants (theta* = A * theta + B)</h4>"
            f"{const_html}"
            f"{anchors_html}"
            "<h4>Transformed source items (target scale)</h4>"
            f"{items_html}"
            "</div>"
        )


_ZERO_VARIANCE_RTOL = 1e-10
"""A variance at most this times its scale without covariance terms counts as zero."""


def _all_variances_zero(
    values: np.ndarray, variances: np.ndarray, scale: np.ndarray, label: str, names: list[str]
) -> bool:
    r"""Apply the zero-variance rule of DESIGN.md §48 (items 4 and 8) to one constant.

    A variance is zero when it is at most ``_ZERO_VARIANCE_RTOL`` times ``scale``, its value
    without the covariance terms (parameters fixed in both fits, or one constrained parameter on
    both sides of a multiple-group fit). Returns ``True`` when every variance is zero and the
    values agree (the estimates then get equal weights) and ``False`` when none is zero; a mix
    of zero and positive variances, disagreeing fixed values, or a negative or non-finite
    variance raise :class:`SpecificationError` (a zero variance would be an infinite weight).
    """
    zero = variances <= _ZERO_VARIANCE_RTOL * scale
    if not np.all(np.isfinite(variances)) or np.any((variances < 0.0) & ~zero):
        bad = [
            name
            for name, var, is_zero in zip(names, variances, zero, strict=True)
            if not (var >= 0.0 or is_zero)
        ]
        raise SpecificationError(
            f"The delta-method variance of {label} is negative or not finite for common items "
            f"{bad}; check the fits' covariance matrices (vcov)."
        )
    if not np.any(zero):
        return False
    if np.all(zero):
        if np.allclose(values, values[0], rtol=1e-10, atol=1e-12):
            return True
        raise SpecificationError(
            f"Every common item's {label} is fixed (zero variance), but the fixed values differ "
            f"({np.unique(np.round(values, 10)).tolist()}); precision-weighted linking cannot "
            "weight them."
        )
    raise SpecificationError(
        f"The {label} of common items "
        f"{list(dict.fromkeys(n for n, z in zip(names, zero, strict=True) if z))} is fixed in "
        "both fits (zero variance) while other common items have a free one; precision-weighted "
        "linking would give the fixed ones infinite weight. Link on items of one kind."
    )


def _precision_weights(
    item_values: np.ndarray,
    item_cov: np.ndarray,
    scale: np.ndarray,
    mask: np.ndarray,
    names: list[str],
) -> np.ndarray:
    r"""Return the ``(J, 1 + L)`` weights :math:`(w^u_j,\mathbf w_j)` (DESIGN.md §48, items 4, 8).

    :math:`w^u_j=\hat\sigma_{u_j}^{-2}` and :math:`\mathbf w_j=\hat\Sigma_j^{-1}\mathbf 1`
    with :math:`\hat\Sigma_j` the covariance of the item's location estimates (for one
    location, :math:`\hat\sigma_{v_j}^{-2}`); 0 in the padding.
    """
    weights = np.zeros_like(item_values)
    u_var = item_cov[:, 0, 0]
    if _all_variances_zero(item_values[:, 0], u_var, scale[:, 0], "slope ratio u", names):
        weights[:, 0] = 1.0
    else:
        weights[:, 0] = 1.0 / u_var
    loc = mask[:, 1:]
    rows, cols = np.nonzero(loc)
    v_var = item_cov[rows, cols + 1, cols + 1]
    if _all_variances_zero(
        item_values[rows, cols + 1],
        v_var,
        scale[rows, cols + 1],
        "location v",
        [names[r] for r in rows],
    ):
        weights[:, 1:] = loc
        return weights
    for j, name in enumerate(names):
        idx = 1 + np.flatnonzero(loc[j])
        block = item_cov[j][np.ix_(idx, idx)]
        try:
            factor = np.linalg.cholesky(block)
        except np.linalg.LinAlgError:
            raise SpecificationError(
                f"The covariance of common item {name!r}'s location estimates v is not positive "
                "definite (are its intercepts constrained equal?); precision-weighted linking "
                "cannot weight them."
            ) from None
        ones = np.ones(idx.size)
        weights[j, idx] = np.linalg.solve(factor.T, np.linalg.solve(factor, ones))
    return weights


def _link_precision_weighted(
    source: FitResult,
    target: FitResult,
    pairs: list[tuple[str, str]],
    common_kernels: dict[str, ItemKernel],
    src_gname: str,
    tgt_gname: str,
) -> LinkResult:
    """Precision-weighted linking (van der Linden & Barrett, 2016; DESIGN.md §48)."""
    unsupported = []
    for s, _ in pairs:
        try:
            precision_weighted_n_locations(common_kernels[s])
        except SpecificationError:
            unsupported.append(s)
    if unsupported:
        raise SpecificationError(
            "method='precision_weighted' is defined for dichotomous (2PL, 3PL, 4PL, Rasch), "
            f"graded (GRM) and generalized partial credit (GPCM, PCM) common items; common items "
            f"{unsupported} are of another kind."
        )
    src_est, src_fid = _extract_item_table(source, src_gname)
    tgt_est, tgt_fid = _extract_item_table(target, tgt_gname)
    families, ordered, src_fids, tgt_fids, eta_s, eta_t = _common_families(
        pairs, common_kernels, source, src_est, src_fid, target, tgt_est, tgt_fid
    )
    for label, res, fids in (("source", source, src_fids), ("target", target, tgt_fids)):
        if fids and res.vcov is None:
            raise SpecificationError(
                "method='precision_weighted' weights each common item by the precision of its "
                f"estimates, so it needs the {label} fit's covariance matrix; fit it with standard "
                "errors (se= not None)."
            )
    vcov_s = (
        np.asarray(source.vcov[np.ix_(src_fids, src_fids)], dtype=np.float64)
        if src_fids and source.vcov is not None
        else np.zeros((0, 0))
    )
    vcov_t = (
        np.asarray(target.vcov[np.ix_(tgt_fids, tgt_fids)], dtype=np.float64)
        if tgt_fids and target.vcov is not None
        else np.zeros((0, 0))
    )
    vcov_st = (
        jnp.asarray(source.vcov[np.ix_(src_fids, tgt_fids)], dtype=float)
        if source is target and src_fids and tgt_fids and source.vcov is not None
        else None
    )
    prob = LinkingProblem(
        families=tuple(families),
        tgt_nodes=jnp.zeros((1,), dtype=float),
        tgt_weights=jnp.ones((1,), dtype=float),
        src_nodes=jnp.zeros((1,), dtype=float),
        src_weights=jnp.ones((1,), dtype=float),
    )
    constants_j, cov_j, jac_s_j, jac_t_j, scale_j = _precision_weighted_item_covariances(
        jnp.asarray(eta_s, dtype=float),
        jnp.asarray(eta_t, dtype=float),
        jnp.asarray(vcov_s, dtype=float),
        jnp.asarray(vcov_t, dtype=float),
        prob,
        vcov_st,
    )
    item_values = np.asarray(constants_j, dtype=np.float64)
    item_cov = np.asarray(cov_j, dtype=np.float64)
    scale = np.asarray(scale_j, dtype=np.float64)
    mask = precision_weighted_mask(prob)
    names = [s for s, _ in ordered]
    weights = _precision_weights(item_values, item_cov, scale, mask, names)
    kappa_j, j_s_j, j_t_j = precision_weighted_constants(
        jnp.asarray(item_values, dtype=float),
        jnp.asarray(weights, dtype=float),
        jac_s_j,
        jac_t_j,
    )
    a_const, b_const = (float(x) for x in np.asarray(kappa_j, dtype=np.float64))
    if not (math.isfinite(a_const) and a_const > 0.0):
        raise SpecificationError(
            f"Precision-weighted linking gave A = {a_const:.4g} <= 0: the common items' slopes "
            "have opposite signs in the two fits (reflected scales)."
        )
    j_s = np.asarray(j_s_j, dtype=np.float64)
    j_t = np.asarray(j_t_j, dtype=np.float64)
    vcov_out = j_s @ vcov_s @ j_s.T + j_t @ vcov_t @ j_t.T
    if vcov_st is not None:
        cross = j_s @ np.asarray(vcov_st, dtype=np.float64) @ j_t.T
        vcov_out = vcov_out + cross + cross.T
    vcov_out = 0.5 * (vcov_out + vcov_out.T)
    ses = np.sqrt(np.clip(np.diag(vcov_out), 0.0, None))
    sensitivity: tuple[Sensitivity, ...] = (
        (source, np.asarray(src_fids, dtype=np.int64), j_s),
        (target, np.asarray(tgt_fids, dtype=np.int64), j_t),
    )
    u_share = weights[:, 0] / weights[:, 0].sum()
    v_share = weights[:, 1:] / weights[:, 1:].sum()
    item_se = np.sqrt(np.clip(np.diagonal(item_cov, axis1=1, axis2=2), 0.0, None))
    position = {s: k for k, s in enumerate(names)}
    common_src_names = tuple(s for s, _ in pairs)
    item_constants = pd.DataFrame(
        [
            {
                "item": s,
                "location": loc,
                "u": item_values[j, 0],
                "u_se": item_se[j, 0],
                "v": item_values[j, loc],
                "v_se": item_se[j, loc],
                "u_weight": u_share[j],
                "v_weight": v_share[j, loc - 1],
            }
            for s in common_src_names
            for j in (position[s],)
            for loc in range(1, int(mask[j].sum()))
        ]
    )
    return LinkResult(
        A=a_const,
        B=b_const,
        A_se=float(ses[0]),
        B_se=float(ses[1]),
        vcov=vcov_out,
        criterion=math.nan,
        method="precision_weighted",
        symmetric=False,
        transformation="diagonal",
        converged=True,
        n_iter=0,
        grad_norm=math.nan,
        common_items=common_src_names,
        items=_transformed_items_table(source, src_est, set(common_src_names), a_const, b_const),
        _source_group=src_gname,
        _target_group=tgt_gname,
        item_constants=item_constants,
        _sensitivity=sensitivity,
        _fits=(source, target),
    )


@full_precision
def link(
    source: FitResult,
    target: FitResult,
    *,
    items: Iterable[str] | Mapping[str, str] | None = None,
    method: PairLinkMethod = "stocking_lord",
    symmetric: bool = False,
    transformation: LinkTransformation = "diagonal",
    nodes: Any = None,
    weights: Any = None,
    source_group: str | None = None,
    target_group: str | None = None,
    tol: float = 1e-10,
    max_iter: int = 200,
    loss: LinkLoss = "squared",
    power: float = 1.0,
    smoothing: float = 1e-3,
    huber_scale: float = 0.03,
    item_weights: Mapping[str, float] | None = None,
) -> LinkResult:
    r"""Link a separately calibrated ``source`` scale onto ``target`` via common items.

    Estimates linear transformation constants :math:`(A, B)` with :math:`A > 0` such that
    :math:`\theta^* = A\theta + B` maps the ``source`` (new) scale onto the ``target`` (base)
    scale by minimizing a characteristic-curve criterion over common items (Kolen & Brennan, 2014;
    DESIGN.md §16.5):

    - ``method="stocking_lord"`` (Stocking & Lord, 1983; polytomous form Kim & Lee, 2006):
      weighted squared difference of common-item test characteristic curves
      :math:`\mathrm{TCC}(\theta) = \sum_{j\in\mathcal{C}}\sum_{k=0}^{K_j-1} k\,P_{jk}(\theta)`.
    - ``method="haebara"`` (Haebara, 1980; polytomous form Kim & Lee, 2006):
      weighted sum over common items and categories of squared category-curve differences
      :math:`[P_{jk}^{\mathrm{tgt}}(\theta) - P_{jk}^{\mathrm{src}}((\theta-B)/A)]^2`.
    - ``symmetric=True`` (Kim & Lee, 2006): adds the reverse-direction squared difference
      comparing source curves on the source scale against target curves at :math:`A\theta + B`.
    - ``loss="power"`` or ``"pseudo_huber"`` with ``method="haebara"`` (robust Haebara linking;
      DESIGN.md §47): each squared category-curve difference :math:`d^2` becomes
      :math:`\rho(d)`, so that a few common items whose parameters drifted move the link less:

      .. math::
          \rho_{\mathrm{power}}(d) = (d^2+\varepsilon)^{p/2},\qquad
          \rho_{\mathrm{pseudo\text{-}Huber}}(d) = 2\delta^2\Big(\sqrt{1+(d/\delta)^2}-1\Big).

      The power loss is the smooth form of :math:`|d|^p` (He, Cui & Osterlind, 2015, for
      :math:`p=1`; Robitzsch, 2020; sirt's ``linking.haebara`` with ``dist="Lp"``); the
      pseudo-Huber loss (Huber, 1964; Charbonnier et al., 1997) is the loss of Jewsbury et al.
      (2026) and tends to the squared loss as :math:`\delta\to\infty`. The robust criterion is
      minimized from the squared solution with the smoothing (:math:`\varepsilon` or
      :math:`\delta`) relaxed and tightened in stages; for :math:`p<1` the criterion is not convex
      and the result is the local minimum reached in this way. Standard errors are those of the
      smoothed estimator, by the same delta method.
    - ``method="precision_weighted"`` (van der Linden & Barrett, 2016; Barrett & van der Linden,
      2019; DESIGN.md §48): each common item gives its own constants
      :math:`\hat u_j=\hat a^{\mathrm{src}}_j/\hat a^{\mathrm{tgt}}_j` and
      :math:`\hat v_j=\hat b^{\mathrm{tgt}}_j-\hat u_j\hat b^{\mathrm{src}}_j`, and
      :math:`(A, B)` are their means weighted by the precisions :math:`\hat\sigma_{u_j}^{-2}`
      and :math:`\hat\sigma_{v_j}^{-2}` (first-order delta method on the fits' ``vcov``). A
      graded or generalized partial credit item gives one :math:`\hat v_{jk}` per category
      boundary or step, weighted within the item by :math:`\hat\Sigma_j^{-1}\mathbf 1`
      (generalized least squares over the item's correlated locations; DESIGN.md §48, item 8).
      It needs dichotomous (2PL, 3PL, 4PL, Rasch), graded (GRM) or generalized partial credit
      (GPCM, PCM) common items, a unidimensional model and the fits' covariance matrices; it
      compares no curves, so ``symmetric``, ``nodes`` and ``weights`` do not apply. The
      standard errors of :math:`(A, B)` use the full covariance of the common-item estimates
      with the weights held fixed (exact to first order); when the item estimates are
      uncorrelated they equal :math:`(\sum_j\hat\sigma_{u_j}^{-2})^{-1/2}`, the paper's
      Eq. 62. The per-item constants are in :attr:`LinkResult.item_constants`.

    Haebara sums over all :math:`K_j` categories, including both categories of a dichotomous
    item (the Kim & Lee, 2006 convention). For a dichotomous item this is
    :math:`2[P^{\mathrm{tgt}} - P^{\mathrm{src}}]^2`, twice Haebara's (1980) original term: the
    solution is unchanged when all common items are dichotomous, reported criterion values are
    doubled, and in mixed-format sets dichotomous items carry the Kim & Lee weight.

    Derivatives for Newton optimization and delta-method standard errors (Ogasawara, 2001) are
    computed by JAX automatic differentiation. The standard errors assume ``source`` and
    ``target`` are independent calibrations; when the same :class:`FitResult` is passed as both
    (two groups of one multiple-group fit), the cross-covariance block of its joint ``vcov`` is
    included so shared (equality-constrained) parameters are handled correctly. Two *distinct*
    ``FitResult`` objects fitted to overlapping data are treated as independent. Quadrature
    weights are held fixed, which is exact to first order under a correctly specified model
    (DESIGN.md §16.5). No standard errors are reported when the optimizer did not converge, or
    when a fit is a rotated exploratory one (:meth:`FitResult.rotate`), whose ``vcov`` leaves out
    the slopes (DESIGN.md §41.7).

    Validated against base-R references for 2PL, 3PL, GRM, GPCM and mixed 2PL + GPCM
    (VALIDATION.md V20) and for 4PL, nominal and mixed 2PL + nominal common items (V40); the
    parameter transforms and criteria for Rasch and PCM, which share those kernels, are covered
    by exact-recovery unit tests only. A nominal item is scored by its category index in the
    Stocking–Lord test characteristic curve, so its contribution depends on how the categories
    are coded; Haebara does not use scores.

    **Multidimensional models.** Two confirmatory models with the same number of factors
    (:meth:`Model.with_factors`; factors are matched by position) are linked by
    :math:`\boldsymbol\theta^* = \mathbf A\boldsymbol\theta + \boldsymbol\beta`, under which
    :math:`\mathbf a^* = \mathbf A^{-\top}\mathbf a` and :math:`d^* = d - \mathbf a^{*\top}
    \boldsymbol\beta` (Oshima, Davey & Lee, 2000; DESIGN.md §19). The criteria are the same sums
    over the product quadrature grid, with source curves evaluated at
    :math:`\mathbf A^{-1}(\boldsymbol\theta - \boldsymbol\beta)`. ``transformation`` selects the
    family of :math:`\mathbf A`. Validated against base R for two- and three-factor models
    (VALIDATION.md V40). A robust ``loss`` applies to them in the same way; no reference
    implementation exists for it, so it is checked against a recomputation of the criterion and
    its minimum, its reductions to one factor and numerical derivatives (VALIDATION.md V98).
    Bifactor and two-tier models are not supported.

    Parameters
    ----------
    source : FitResult
        Fitted unidimensional model on the source (new) scale.
    target : FitResult
        Fitted unidimensional model on the target (base) scale.
    items : iterable of str or mapping of str to str, optional
        Common items to link on. Default (``None``) uses all items sharing the same name in
        ``source`` and ``target``. Pass a ``{source_item: target_item}`` mapping when common items
        have different names in the two forms. Every common pair must share the same item kernel
        and number of categories.
    method : {"stocking_lord", "haebara", "precision_weighted"}, default "stocking_lord"
        Characteristic-curve linking criterion, or precision-weighted averaging of the
        common items' own constants.
    symmetric : bool, default False
        If ``True``, minimize the symmetric (two-direction) criterion (Kim & Lee, 2006).
    transformation : {"diagonal", "orthogonal", "oblique"}, default "diagonal"
        Family of the matrix :math:`\mathbf A` for models with :math:`D > 1` factors (it has no
        effect on unidimensional models, where the three coincide):

        - ``"diagonal"``: :math:`\mathbf A = \operatorname{diag}(A_1, \dots, A_D)`,
          :math:`A_m > 0`; each factor is rescaled and shifted separately. This is the
          transformation between two calibrations of the same confirmatory structure, and the
          only one that keeps zero slopes at zero.
        - ``"orthogonal"``: :math:`\mathbf A = k\,\mathbf R` with a dilation :math:`k > 0` and a
          rotation :math:`\mathbf R` (Li & Lissitz, 2000); reflections are excluded.
        - ``"oblique"``: any :math:`\mathbf A` with :math:`\det\mathbf A > 0` (Oshima, Davey &
          Lee, 2000).
    nodes : array-like, optional
        1-D quadrature nodes :math:`\theta_q` at which curves are compared (shape ``(Q, D)`` for
        :math:`D > 1` factors). Defaults to the target group's fitted quadrature grid (and the
        source group's grid for the reverse direction when ``symmetric=True``).
    weights : array-like, optional
        Non-negative quadrature weights :math:`w_q` matching ``nodes`` (normalized to sum to 1).
        Defaults to the fitted latent distribution weights when ``nodes`` is omitted, or uniform
        weights ``1 / len(nodes)`` when ``nodes`` is given without ``weights``.
    source_group : str, optional
        Group name when ``source`` is a multiple-group :class:`FitResult`.
    target_group : str, optional
        Group name when ``target`` is a multiple-group :class:`FitResult`.
    tol : float, default 1e-10
        Absolute (not rescaled) convergence tolerance on :math:`\|\nabla F(A, B)\|_\infty`; the
        criterion uses weights summing to 1 and grows with the number of common items, so the
        default suits typical anchor sets and may need loosening for very long ones.
    max_iter : int, default 200
        Maximum number of Newton iterations (per stage for a robust loss).
    loss : {"squared", "power", "pseudo_huber"}, default "squared"
        Loss of the category-curve differences. A robust loss needs ``method="haebara"``.
    power : float, default 1.0
        :math:`p\in(0, 2]` of ``loss="power"`` (sirt ``pow``).
    smoothing : float, default 1e-3
        :math:`\varepsilon>0` of ``loss="power"`` (sirt ``eps``), in units of a squared
        probability difference: differences well below :math:`\sqrt\varepsilon` are treated
        almost quadratically. The smaller it is, the closer the estimator is to the
        non-differentiable :math:`|d|^p` one and the less the delta-method standard errors
        describe it: they overstate the spread of the links, the more so the fewer the persons,
        and a bootstrap of both calibrations is then the safer choice.
    huber_scale : float, default 0.03
        :math:`\delta>0` of ``loss="pseudo_huber"``, a probability difference: differences well
        above it are penalized linearly. The pseudo-Huber loss with :math:`\delta` is
        :math:`2\delta` times the power loss with :math:`p=1, \varepsilon=\delta^2` plus a
        constant, so it gives the same link; the default is close to :math:`\sqrt{10^{-3}}`, the
        default ``smoothing``. In simulations with forms of equal size about 0.05 suited 300
        persons per form, 0.03 suited 1,000 and 0.015 suited 5,000 (see the user guide). Choose
        it before looking at the link: the standard errors take it as a known number.
    item_weights : mapping of str to float, optional
        Weights :math:`\omega_j\ge0` of the common items (by source item name) in the Haebara
        criterion, :math:`\sum_j\omega_j\sum_q w_q\sum_k\rho(\cdot)`; an item that is not named
        has weight 1, and 0 leaves an item out of the criterion. Needs ``method="haebara"``.
        Multiplying every weight by one number changes ``criterion`` but not the link (``tol`` and
        ``grad_norm`` refer to the criterion divided by its largest weight). The standard errors
        take the weights as known numbers.

    Returns
    -------
    LinkResult
        Estimated ``A``, ``B``, delta-method SEs (``A_se``, ``B_se``, ``vcov``), minimized
        ``criterion``, convergence diagnostics, transformed ``items`` table, and
        :meth:`LinkResult.transform_theta`.

    Raises
    ------
    SpecificationError
        If either input is not a :class:`FitResult`, the two models have different numbers of
        factors or use dimension reduction (bifactor, two-tier), a multiple-group fit is passed
        without selecting a group, no common items exist, common items have mismatched
        kernels/categories, an item uses a user-defined item model (DESIGN.md §20),
        options/nodes/weights are invalid, or a robust ``loss`` is combined with
        ``method="stocking_lord"`` or ``"precision_weighted"``, or given arguments of another
        loss, or ``item_weights`` are given for another method than ``"haebara"``, for unknown
        items, negative, not finite or all 0. For ``method="precision_weighted"`` also if a
        common item is
        not dichotomous, graded or GPCM, a fit with free common-item parameters has no
        ``vcov``, only some common items have fixed slope ratios (zero variance), or
        :math:`\hat A\le 0`.

    Warns
    -----
    FlexpyirtWarning
        If standard errors are left out because ``source`` or ``target`` is a rotated fit, or if
        the covariance matrix of a common item is unusable because its calibration has diverged
        (not finite, a negative variance, or a response probability with an average variance above
        1/4, which no probability can have; DESIGN.md §47.26). The warning names the items; the
        estimates and standard errors are returned as computed. Also if the whole covariance matrix
        of a fit is not finite, if the solver converged but the standard errors cannot be computed,
        or if the standard error of ``A`` exceeds ``A`` (one factor). Without convergence, the
        warning names the common items whose slope the calibration does not determine (one factor).
    ConvergenceWarning
        If ``max_iter`` is reached before the gradient tolerance.
    """
    check_precision()
    if not isinstance(source, FitResult):
        raise SpecificationError(f"source must be a FitResult, got {type(source).__name__}.")
    if not isinstance(target, FitResult):
        raise SpecificationError(f"target must be a FitResult, got {type(target).__name__}.")
    for label, res in (("source", source), ("target", target)):
        custom = [n for n, m in res._model.items if not is_builtin_item_model(m)]
        if custom:
            raise SpecificationError(
                f"link() needs the scale transformation of every item model; {label} items "
                f"{custom} use user-defined item models (DESIGN.md §20)."
            )
    if source._model.is_reduced or target._model.is_reduced:
        raise SpecificationError("link() does not support bifactor or two-tier models.")
    n_factors = source._model.n_factors
    if target._model.n_factors != n_factors:
        raise SpecificationError(
            f"source has {n_factors} factor(s) and target has {target._model.n_factors}; link() "
            "needs models with the same number of factors."
        )
    if transformation not in _LINK_TRANSFORMATIONS:
        raise SpecificationError(
            f"Unknown transformation={transformation!r}; use one of {_LINK_TRANSFORMATIONS}."
        )
    if method not in _LINK_METHODS:
        raise SpecificationError(f"Unknown method={method!r}; use one of {_LINK_METHODS}.")
    if not isinstance(symmetric, bool):
        raise SpecificationError(f"symmetric must be a bool, got {symmetric!r}.")
    if method == "precision_weighted":
        if n_factors > 1:
            raise SpecificationError(
                "method='precision_weighted' links unidimensional models only; use "
                "'haebara' or 'stocking_lord' for multidimensional models."
            )
        if symmetric:
            raise SpecificationError(
                "method='precision_weighted' has no symmetric form; pass symmetric=False."
            )
        if nodes is not None or weights is not None:
            raise SpecificationError(
                "method='precision_weighted' compares no curves, so nodes= and weights= do not "
                "apply."
            )
    if (
        isinstance(tol, bool)
        or not isinstance(tol, (int, float))
        or not (math.isfinite(tol) and tol > 0.0)
    ):
        raise SpecificationError(f"tol must be a positive finite number, got {tol!r}.")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise SpecificationError(f"max_iter must be a positive integer, got {max_iter!r}.")
    loss_parameters = _check_loss(
        loss,
        method=method,
        values={"power": power, "smoothing": smoothing, "huber_scale": huber_scale},
    )

    src_gname, src_gidx = _resolve_group(source, source_group, "source")
    tgt_gname, tgt_gidx = _resolve_group(target, target_group, "target")
    pairs = _resolve_common_items(source, target, items)
    omega: dict[str, float] = {}
    if item_weights is not None:
        if method != "haebara":
            raise SpecificationError(f"item_weights= needs method='haebara', not {method!r}.")
        given = _check_item_weights(item_weights, [s for s, _ in pairs], "item_weights=")
        omega = {s: given.get(s, 1.0) for s, _ in pairs}
        if max(omega.values()) <= 0.0:
            raise SpecificationError("item_weights= must leave an item with a positive weight.")
    # The criterion is minimized in units of its largest weight, so that ``tol`` does not depend
    # on the scale of the weights.
    weight_scale = max(omega.values(), default=1.0)

    src_lookup = dict(source._model.items)
    tgt_lookup = dict(target._model.items)
    common_kernels: dict[str, ItemKernel] = {}
    for s_name, t_name in pairs:
        sk = source._model.item_kernel(src_lookup[s_name])
        tk = target._model.item_kernel(tgt_lookup[t_name])
        if sk != tk:
            raise SpecificationError(
                f"Common item {s_name!r} (source: {src_lookup[s_name].name}, "
                f"n_categories={sk.n_categories}) and {t_name!r} (target: "
                f"{tgt_lookup[t_name].name}, n_categories={tk.n_categories}) do not "
                "share the same item kernel and category count."
            )
        common_kernels[s_name] = sk

    if method == "precision_weighted":
        return _link_precision_weighted(source, target, pairs, common_kernels, src_gname, tgt_gname)
    tgt_nodes, tgt_weights, src_nodes, src_weights = _resolve_grids(
        source, src_gname, src_gidx, target, tgt_gname, tgt_gidx, nodes, weights
    )
    src_est, src_fid = _extract_item_table(source, src_gname)
    tgt_est, tgt_fid = _extract_item_table(target, tgt_gname)

    families, ordered_pairs, src_fids, tgt_fids, eta_s, eta_t = _common_families(
        pairs, common_kernels, source, src_est, src_fid, target, tgt_est, tgt_fid
    )
    if omega:
        by_family = iter(ordered_pairs)
        families = [
            replace(
                fam,
                item_weights=jnp.asarray(
                    [omega[next(by_family)[0]] / weight_scale for _ in range(len(fam.src_params))],
                    dtype=float,
                ),
            )
            for fam in families
        ]

    prob = LinkingProblem(
        families=tuple(families),
        tgt_nodes=jnp.asarray(tgt_nodes, dtype=float),
        tgt_weights=jnp.asarray(tgt_weights, dtype=float),
        src_nodes=jnp.asarray(src_nodes, dtype=float),
        src_weights=jnp.asarray(src_weights, dtype=float),
    )
    eta_s_j = jnp.asarray(eta_s, dtype=float)
    eta_t_j = jnp.asarray(eta_t, dtype=float)
    a_const: Any
    b_const: Any
    loss_params_j = _loss_vector(loss, loss_parameters)
    solver: Callable[..., tuple[Array, Array, Array, Array, Array]]
    if n_factors == 1:
        start = _mean_mean_start(pairs, common_kernels, src_est, tgt_est)
        solver = partial(_solve_linking, method=method, symmetric=symmetric)
    else:
        start = _multidim_start(pairs, common_kernels, src_est, tgt_est, n_factors, transformation)
        solver = partial(
            _solve_multidim_linking,
            method=method,
            symmetric=symmetric,
            transformation=transformation,
        )
    solver = partial(solver, prob, eta_s_j, eta_t_j, tol=float(tol), max_iter=int(max_iter))
    ab_hat_j, crit_j, grad_norm_j, n_iter_j, conv_j = solver(jnp.asarray(start, dtype=float))
    if loss != "squared":
        # Continuation (DESIGN.md §47.5): from the squared solution, the robust loss with its
        # smoothing tightened geometrically to the requested value. The loss parameters are
        # traced, so every stage reuses one compiled solver.
        for stage_params in _continuation_stages(loss, loss_parameters):
            ab_hat_j, crit_j, grad_norm_j, n_iter_j, conv_j = solver(
                ab_hat_j, loss=loss, loss_params=stage_params
            )
    if n_factors == 1:
        ab_hat = np.asarray(ab_hat_j, dtype=float)
        a_const, b_const = float(ab_hat[0]), float(ab_hat[1])
    else:
        a_mat_j, beta_j, _ = unpack_transformation(ab_hat_j, n_factors, transformation)
        a_const = np.asarray(a_mat_j, dtype=float)
        b_const = np.asarray(beta_j, dtype=float)
    criterion = weight_scale * float(crit_j)
    grad_norm = float(grad_norm_j)
    n_iter = int(n_iter_j)
    converged = bool(conv_j)

    if not converged:
        loss_text = "" if loss == "squared" else f", loss={loss!r}"
        warnings.warn(
            f"link({method!r}, symmetric={symmetric}{loss_text}) did not converge in {n_iter} "
            "iterations "
            f"(max|grad| = {grad_norm:.3e} > tol = {tol:.3e}).",
            ConvergenceWarning,
            stacklevel=2,
        )

    # Delta-method standard errors (Ogasawara, 2001) when covariances are available. They are only
    # valid at a stationary point, so a non-converged solution reports no SEs.
    vcov_out: np.ndarray | None = None
    sensitivity: tuple[Sensitivity, ...] = ()
    a_se: Any = math.nan if n_factors == 1 else np.full((n_factors, n_factors), np.nan)
    b_se: Any = math.nan if n_factors == 1 else np.full((n_factors,), np.nan)
    has_free = bool(src_fids or tgt_fids)
    have_src_cov = (not src_fids) or (source.vcov is not None)
    have_tgt_cov = (not tgt_fids) or (target.vcov is not None)
    same_fit = source is target
    # A rotated fit's vcov has no slopes, so the delta method would understate the errors
    # (DESIGN.md §41.7).
    rotated = [
        label
        for label, res in (("source", source), ("target", target))
        if res._rotation is not None
    ]
    if rotated:
        if converged and have_src_cov and have_tgt_cov:
            _warn_rotated("link()", rotated, stacklevel=2)
    elif converged and has_free and have_src_cov and have_tgt_cov:
        vcov_s = (
            np.asarray(source.vcov[np.ix_(src_fids, src_fids)], dtype=np.float64)
            if src_fids and source.vcov is not None
            else np.zeros((0, 0), dtype=np.float64)
        )
        vcov_t = (
            np.asarray(target.vcov[np.ix_(tgt_fids, tgt_fids)], dtype=np.float64)
            if tgt_fids and target.vcov is not None
            else np.zeros((0, 0), dtype=np.float64)
        )
        # One calibration on both sides (e.g. two groups of a multiple-group fit): the two scales'
        # estimates are correlated (shared free_ids, common latent/anchor parameters), so the
        # joint covariance's cross block enters; independent fits have zero cross-covariance.
        vcov_st = (
            jnp.asarray(source.vcov[np.ix_(src_fids, tgt_fids)], dtype=float)
            if same_fit and src_fids and tgt_fids and source.vcov is not None
            else None
        )
        if n_factors == 1:
            cov_j, valid_j = _linking_vcov(
                ab_hat_j,
                eta_s_j,
                eta_t_j,
                jnp.asarray(vcov_s, dtype=float),
                jnp.asarray(vcov_t, dtype=float),
                prob,
                method=method,
                symmetric=symmetric,
                vcov_st=vcov_st,
                loss=loss,
                loss_params=loss_params_j,
            )
            if bool(valid_j):
                vcov_out = np.asarray(cov_j, dtype=float)
                a_se = math.sqrt(max(float(vcov_out[0, 0]), 0.0))
                b_se = math.sqrt(max(float(vcov_out[1, 1]), 0.0))
                j_s, j_t, _ = _linking_jacobians(
                    ab_hat_j,
                    eta_s_j,
                    eta_t_j,
                    prob,
                    method=method,
                    symmetric=symmetric,
                    loss=loss,
                    loss_params=loss_params_j,
                )
                sensitivity = (
                    (source, np.asarray(src_fids, dtype=np.int64), np.asarray(j_s, dtype=float)),
                    (target, np.asarray(tgt_fids, dtype=np.int64), np.asarray(j_t, dtype=float)),
                )
        else:
            cov_j, _, valid_j = _multidim_linking_vcov(
                ab_hat_j,
                eta_s_j,
                eta_t_j,
                jnp.asarray(vcov_s, dtype=float),
                jnp.asarray(vcov_t, dtype=float),
                prob,
                method=method,
                symmetric=symmetric,
                transformation=transformation,
                vcov_st=vcov_st,
                loss=loss,
                loss_params=loss_params_j,
            )
            if bool(valid_j):
                vcov_out = np.asarray(cov_j, dtype=float)
                ses = np.sqrt(np.clip(np.diag(vcov_out), 0.0, None))
                a_se = ses[: n_factors * n_factors].reshape(n_factors, n_factors)
                b_se = ses[n_factors * n_factors :]
                k_s, k_t, _ = _multidim_linking_jacobians(
                    ab_hat_j,
                    eta_s_j,
                    eta_t_j,
                    prob,
                    method=method,
                    symmetric=symmetric,
                    transformation=transformation,
                    loss=loss,
                    loss_params=loss_params_j,
                )
                sensitivity = (
                    (source, np.asarray(src_fids, dtype=np.int64), np.asarray(k_s, dtype=float)),
                    (target, np.asarray(tgt_fids, dtype=np.int64), np.asarray(k_t, dtype=float)),
                )

    if not rotated:
        # The curves are compared at the target's nodes, and for symmetric=True at the source's
        # too; each side is checked at those points on its own scale. Without convergence the
        # last iterate serves: it only has to put the points in the right region.
        src_grids: list[Grid] = [(src_nodes, src_weights)]
        tgt_grids: list[Grid] = [(tgt_nodes, tgt_weights)]
        if _usable_constants(a_const, b_const):
            src_grids = [(_to_form_scale(tgt_nodes, a_const, b_const), tgt_weights)]
            if symmetric:
                src_grids.append((src_nodes, src_weights))
                tgt_grids.append((_to_base_scale(src_nodes, a_const, b_const), src_weights))
        used = [(s, t) for s, t in pairs if omega.get(s, 1.0) > 0.0]
        src_used, tgt_used = [s for s, _ in used], [t for _, t in used]
        have_vcov = have_src_cov and have_tgt_cov
        src_bad, tgt_bad, src_steps, tgt_steps = [], [], [], []
        if have_vcov:
            src_bad = _unusable_items(source, src_est, src_fid, src_used, grids=src_grids)
            tgt_bad = _unusable_items(target, tgt_est, tgt_fid, tgt_used, grids=tgt_grids)
        if n_factors == 1 and (not converged or vcov_out is None):
            src_own = _fitted_grid(source, src_gname, src_gidx)
            tgt_own = _fitted_grid(target, tgt_gname, tgt_gidx)
            src_steps = _step_items(source, src_est, src_fid, src_used, src_own)
            tgt_steps = _step_items(target, tgt_est, tgt_fid, tgt_used, tgt_own)
        _warn_unusable(
            f"link({method!r})",
            [
                _LinkSide("source", source, src_est, src_fid, src_used, src_bad, src_steps),
                _LinkSide("target", target, tgt_est, tgt_fid, tgt_used, tgt_bad, tgt_steps),
            ],
            have_vcov=have_vcov,
            converged=converged,
            no_errors=have_vcov and converged and has_free and vcov_out is None,
            undetermined=n_factors == 1 and bool(np.any(np.asarray(a_se) > np.asarray(a_const))),
            averages_slopes=False,
            stacklevel=3,  # +1 for full_precision
        )

    common_src_names = tuple(s for s, _ in pairs)
    items_df = _transformed_items_table(source, src_est, set(common_src_names), a_const, b_const)

    return LinkResult(
        A=a_const,
        B=b_const,
        A_se=a_se,
        B_se=b_se,
        vcov=vcov_out,
        criterion=criterion,
        method=method,
        symmetric=symmetric,
        transformation=transformation if n_factors > 1 else "diagonal",
        converged=converged,
        n_iter=n_iter,
        grad_norm=grad_norm,
        common_items=common_src_names,
        items=items_df,
        _source_group=src_gname,
        _target_group=tgt_gname,
        loss=loss,
        loss_parameters=loss_parameters,
        item_weights=omega,
        _factor_names=source._model.factor_names if n_factors > 1 else (),
        _sensitivity=sensitivity,
        _fits=(source, target),
    )


def _check_item_weights(given: Any, common: Sequence[str], what: str) -> dict[str, float]:
    """Validate ``{common item: weight}`` (DESIGN.md §47.10)."""
    if not isinstance(given, Mapping):
        raise SpecificationError(f"{what} must be a mapping of item name to weight, got {given!r}.")
    names = names_of(given.keys(), what=what, noun="item")
    unknown = [name for name in names if name not in set(common)]
    if unknown:
        raise SpecificationError(f"{what} names items that are not common items: {unknown}.")
    out: dict[str, float] = {}
    for name, value in zip(names, given.values(), strict=True):
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not (math.isfinite(value) and value >= 0.0)
        ):
            raise SpecificationError(
                f"{what} needs finite non-negative weights; item {name!r} has {value!r}."
            )
        out[name] = float(value)
    return out


def _check_loss(
    loss: Any, *, method: str, values: dict[str, Any], n_factors: int = 1
) -> dict[str, float]:
    """Validate the robust-loss arguments of :func:`link` and return ``loss_parameters``.

    ``n_factors`` is accepted and not used: every loss applies to any number of factors
    (DESIGN.md §47.8 (f)).
    """
    if loss not in _LINK_LOSSES:
        raise SpecificationError(f"Unknown loss={loss!r}; use one of {_LINK_LOSSES}.")
    own = _LOSS_ARGUMENTS[loss]
    for name, value in values.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise SpecificationError(f"{name} must be a finite number, got {value!r}.")
        if name not in own and float(value) != _LOSS_DEFAULTS[name]:
            users = [k for k, v in _LOSS_ARGUMENTS.items() if name in v]
            raise SpecificationError(
                f"{name}={value!r} is used only by loss={users[0]!r}, not by loss={loss!r}."
            )
    if loss == "squared":
        return {}
    if method == "precision_weighted":
        raise SpecificationError(
            f"loss={loss!r} needs method='haebara': precision-weighted linking compares no "
            "curves, so there is no curve difference for a robust loss to act on."
        )
    if method != "haebara":
        raise SpecificationError(
            f"loss={loss!r} needs method='haebara': Stocking–Lord sums the items into the test "
            "characteristic curve before the loss, so a robust loss would not downweight "
            "items (DESIGN.md §47.4)."
        )
    if loss == "power":
        power, smoothing = float(values["power"]), float(values["smoothing"])
        if not 0.0 < power <= 2.0:
            raise SpecificationError(f"power must be in (0, 2], got {power!r}.")
        if smoothing <= 0.0:
            raise SpecificationError(f"smoothing must be positive, got {smoothing!r}.")
        return {"power": power, "smoothing": smoothing}
    huber_scale = float(values["huber_scale"])
    if huber_scale <= 0.0:
        raise SpecificationError(f"huber_scale must be positive, got {huber_scale!r}.")
    return {"huber_scale": huber_scale}


def _loss_vector(loss: str, loss_parameters: dict[str, float]) -> Array | None:
    """Return the traced ``(2,)`` loss parameters of :func:`flexpyirt._linking.linking_loss`."""
    if loss == "power":
        return jnp.asarray([loss_parameters["power"], loss_parameters["smoothing"]], dtype=float)
    if loss == "pseudo_huber":
        return jnp.asarray([loss_parameters["huber_scale"], 0.0], dtype=float)
    return None


def _continuation_stages(loss: str, loss_parameters: dict[str, float]) -> list[Array]:
    r"""Loss parameters of the continuation stages (DESIGN.md §47.5).

    :math:`\varepsilon_s` from :math:`\max(\varepsilon, 10^{-1})` down to :math:`\varepsilon`
    (``"power"``) or :math:`\delta_s` from :math:`\max(\delta, 1)` down to :math:`\delta`
    (``"pseudo_huber"``), geometrically in ``_N_CONTINUATION`` stages; repeated values are
    dropped, so the last stage is always the requested loss.
    """
    if loss == "power":
        target, start = loss_parameters["smoothing"], max(loss_parameters["smoothing"], 1e-1)
    else:
        target, start = loss_parameters["huber_scale"], max(loss_parameters["huber_scale"], 1.0)
    values = np.geomspace(start, target, _N_CONTINUATION) if start > target else [target]
    stages: list[Array] = []
    for value in values:
        params = dict(loss_parameters)
        params["smoothing" if loss == "power" else "huber_scale"] = float(value)
        vec = _loss_vector(loss, params)
        assert vec is not None
        stages.append(vec)
    return stages


def link_chain(links: Iterable[LinkResult]) -> LinkResult:
    r"""Compose consecutive links into one: the chain (indirect) linking of several forms.

    With links :math:`\theta_{k+1}=A_k\theta_k+B_k` from form :math:`k` to form :math:`k+1`
    (each the result of ``link(fit_k, fit_{k+1})``), the chain from the first form to the last is

    .. math::
        A=\prod_kA_k,\qquad B=A_K(\cdots(A_2B_1+B_2)\cdots)+B_K

    (Kolen & Brennan, 2014, §6.4; Battauz, 2013). For :math:`D>1` factors,
    :math:`\mathbf A=\mathbf A_K\cdots\mathbf A_1` and :math:`\boldsymbol\beta=\mathbf A_K(\cdots
    (\mathbf A_2\boldsymbol\beta_1+\boldsymbol\beta_2)\cdots)+\boldsymbol\beta_K`. Standard errors
    are by the delta method over the item parameters of every form: each link's constants depend
    on the common-item parameters of its two fits (Ogasawara, 2001), and a form in the middle of
    the chain enters two links, so the links are correlated through its covariance matrix. The
    derivatives are collected per fit and combined with each fit's ``vcov``; distinct fits are
    independent calibrations (DESIGN.md §35). This matches ``equateIRT::chainec()``.

    The result is a :class:`LinkResult` from the first link's source to the last link's target,
    usable wherever a link is (``irt_equate(first_fit, last_fit, link=chain)``,
    :meth:`LinkResult.transform_theta`). Its ``items`` are the first form's items on the last
    form's scale; ``criterion`` is NaN, ``converged`` is ``True`` only if every link converged,
    ``n_iter`` is the total and ``grad_norm`` the largest. A chain of multidimensional links keeps
    their ``transformation`` when they all share it and is ``"oblique"`` otherwise (a product of
    diagonal and orthogonal matrices is neither).

    Parameters
    ----------
    links : iterable of LinkResult
        Two or more links from :func:`link` (or :func:`link_chain`, :func:`link_multiple`,
        :meth:`LinkResult.inverse`) with the same number of factors, in order: the target fit and
        group of each link must be the source fit and group of the next.

    Returns
    -------
    LinkResult

    Raises
    ------
    SpecificationError
        Fewer than two links, a link that is not a result of :func:`link`, links with different
        numbers of factors, or links that do not connect.
    """
    chain = list(links)
    if len(chain) < 2:
        raise SpecificationError("link_chain() needs at least two links.")
    for k, lk in enumerate(chain):
        if not isinstance(lk, LinkResult):
            raise SpecificationError(f"links[{k}] must be a LinkResult, got {type(lk).__name__}.")
        if lk._fits is None:
            raise SpecificationError(f"links[{k}] is not a result of link().")
    d = chain[0]._dimension
    if any(lk._dimension != d for lk in chain):
        raise SpecificationError(
            "link_chain() needs links with the same number of factors, got "
            f"{[lk._dimension for lk in chain]}."
        )
    for k in range(len(chain) - 1):
        here, nxt = chain[k], chain[k + 1]
        assert here._fits is not None and nxt._fits is not None
        if here._fits[1] is not nxt._fits[0] or here._target_group != nxt._source_group:
            raise SpecificationError(
                f"links[{k}] and links[{k + 1}] do not connect: the target of a link must be the "
                "source of the next (the same FitResult and group)."
            )
    kappas = jnp.asarray(np.stack([lk._kappa() for lk in chain]), dtype=float)
    composed = np.asarray(compose_constants(kappas, d), dtype=float)
    deriv = np.asarray(jax.jacobian(lambda k: compose_constants(k, d))(kappas), dtype=float)
    n_rows = composed.shape[0]
    sensitivity: tuple[Sensitivity, ...] = ()
    vcov: np.ndarray | None = None
    if all(lk._sensitivity for lk in chain):
        sensitivity = tuple(
            (fit_res, fids, deriv[:, k, :] @ jac)
            for k, lk in enumerate(chain)
            for fit_res, fids, jac in lk._sensitivity
        )
        vcov = delta_vcov(sensitivity, n_rows)
        if vcov is None:
            sensitivity = ()
    a_const, b_const, a_se, b_se = _split_constants(composed, d, vcov)
    first, last = chain[0], chain[-1]
    assert first._fits is not None and last._fits is not None
    source = first._fits[0]
    src_est, _ = _extract_item_table(source, first._source_group)
    items_df = _transformed_items_table(source, src_est, set(first.common_items), a_const, b_const)
    kinds = {lk.transformation for lk in chain}
    transformation: LinkTransformation = kinds.pop() if len(kinds) == 1 else "oblique"
    return LinkResult(
        A=a_const,
        B=b_const,
        A_se=a_se,
        B_se=b_se,
        vcov=vcov,
        criterion=math.nan,
        method=first.method,
        symmetric=first.symmetric,
        transformation=transformation if d > 1 else "diagonal",
        converged=all(lk.converged for lk in chain),
        n_iter=sum(lk.n_iter for lk in chain),
        grad_norm=max(lk.grad_norm for lk in chain),
        common_items=first.common_items,
        items=items_df,
        _source_group=first._source_group,
        _target_group=last._target_group,
        loss=first.loss,
        loss_parameters=dict(first.loss_parameters),
        item_weights=dict(first.item_weights),
        _factor_names=first._factor_names,
        _sensitivity=sensitivity,
        _fits=(source, last._fits[1]),
        _n_links=sum(lk._n_links for lk in chain),
    )


# --------------------------------------------------------------------------------------------
# Simultaneous linking of several forms (DESIGN.md §35)
# --------------------------------------------------------------------------------------------

_MULTIPLE_LINK_METHODS: tuple[str, ...] = (
    "haebara",
    "stocking_lord",
    "mean_mean",
    "mean_geometric_mean",
    "likelihood",
    "independent_likelihood",
    "joint_haebara",
)
_LIKELIHOOD_LINK_METHODS: tuple[str, ...] = ("likelihood", "independent_likelihood")

_solve_multiple_linking = jax.jit(solve_multiple_linking, static_argnames=("method",))
_solve_likelihood_linking = jax.jit(solve_likelihood_linking)
_solve_joint_linking = jax.jit(solve_joint_linking, static_argnames=("loss",))
_joint_linking_jacobian = jax.jit(joint_linking_jacobian, static_argnames=("loss",))
_likelihood_linking_criterion = jax.jit(likelihood_linking_criterion)
_likelihood_linking_jacobian = jax.jit(likelihood_linking_jacobian)
_likelihood_parameters_jacobian = jax.jit(jax.jacfwd(likelihood_linking_parameters))
_multiple_linking_jacobian = jax.jit(multiple_linking_jacobian, static_argnames=("method",))
_solve_multidim_multiple_linking = jax.jit(
    solve_multidim_multiple_linking, static_argnames=("method",)
)
_multidim_multiple_linking_jacobian = jax.jit(
    multidim_multiple_linking_jacobian, static_argnames=("method",)
)


@dataclass(frozen=True)
class MultipleLinkResult:
    r"""Result of :func:`link_multiple`: every form linked onto the base form's scale at once.

    Attributes
    ----------
    forms : tuple of str
        Names of the forms, in input order.
    base : str
        Name of the base form (:math:`A=1`, :math:`B=0`; :math:`\mathbf A=\mathbf I`,
        :math:`\boldsymbol\beta=\mathbf 0` for :math:`D>1` factors).
    method : {"haebara", "stocking_lord", "mean_mean", "mean_geometric_mean", "likelihood", \
"independent_likelihood", "joint_haebara"}
        Linking method.
    links : dict of str to LinkResult
        For every form other than the base, the link :math:`\theta_{\text{base}}=A_t\theta_t+B_t`
        from that form onto the base form's scale, usable wherever a :class:`LinkResult` is
        (:func:`~flexpyirt.irt_equate`, :meth:`LinkResult.inverse`, :func:`link_chain`). Their
        derivatives cover every form's parameters, so links combined from one result keep their
        correlations (:meth:`between`).
    constants : DataFrame
        Columns ``form``, ``A``, ``A_se``, ``B``, ``B_se``, one row per form (the base form has
        ``A=1``, ``B=0`` and standard errors 0). For :math:`D>1` factors, columns ``form``,
        ``constant`` (``A[i,j]``, ``B[i]``), ``estimate``, ``se``, one row per constant.
    vcov : ndarray or None
        Covariance of :math:`(A_t)_{t\ne\text{base}}` followed by :math:`(B_t)_{t\ne\text{base}}`
        (forms in input order), or ``None`` without standard errors. For :math:`D>1` factors, the
        covariance of :math:`(\operatorname{vec}\mathbf A_t,\boldsymbol\beta_t)` (row-major)
        stacked over the non-base forms in input order.
    transformation : {"diagonal", "orthogonal", "oblique"}
        Family of the matrices :math:`\mathbf A_t` (``"diagonal"`` for one factor).
    criterion : float
        Minimized criterion (NaN for the moment methods).
    converged : bool
        Whether the optimizer converged (always ``True`` for the moment methods).
    n_iter : int
        Newton iterations (0 for the moment methods).
    grad_norm : float
        :math:`\|\nabla F\|_\infty` at the solution (NaN for the moment methods; for the
        likelihood-based methods, of the criterion divided by its largest weight, as ``tol``).
    common_items : tuple of str
        Items in at least two forms, used for linking.
    loss : {"squared", "power", "pseudo_huber"}
        Loss of the ``"joint_haebara"`` criterion (``"squared"`` for every other method).
    loss_parameters : dict
        Parameters of a robust loss, as in :class:`LinkResult` (empty for ``"squared"``).
    item_weights : dict
        For every form, the weights of its common items (empty when no ``item_weights`` were
        given: 1 each).
    """

    forms: tuple[str, ...]
    base: str
    method: MultipleLinkMethod
    links: dict[str, LinkResult]
    constants: pd.DataFrame
    vcov: np.ndarray | None
    criterion: float
    converged: bool
    n_iter: int
    grad_norm: float
    common_items: tuple[str, ...]
    transformation: LinkTransformation = "diagonal"
    loss: LinkLoss = "squared"
    loss_parameters: dict[str, float] = field(default_factory=dict)
    item_weights: dict[str, dict[str, float]] = field(default_factory=dict)

    def between(self, source: str, target: str) -> LinkResult:
        r"""Return the link from form ``source`` onto form ``target``'s scale.

        Composed from the links onto the base, :math:`\theta_{\text{target}}=
        A_{\text{target}}^{-1}(A_s\theta_s+B_s-B_{\text{target}})` (``link_chain([links[source],
        links[target].inverse()])``), with standard errors that keep the correlation of the two
        links (DESIGN.md §35).

        Parameters
        ----------
        source, target : str
            Names of two different forms.

        Returns
        -------
        LinkResult
        """
        for role, name in (("source", source), ("target", target)):
            if name not in self.forms:
                raise SpecificationError(
                    f"Unknown {role} form {name!r}; forms: {list(self.forms)}."
                )
        if source == target:
            raise SpecificationError("source and target must be different forms.")
        if target == self.base:
            return self.links[source]
        if source == self.base:
            return self.links[target].inverse()
        return link_chain([self.links[source], self.links[target].inverse()])

    def _loss_text(self) -> str:
        """Return the robust loss and the item weights for the summaries (empty without them)."""
        weighted = ", weighted items" if self.item_weights else ""
        if self.loss == "squared":
            return weighted
        params = ", ".join(f"{k}={v:g}" for k, v in self.loss_parameters.items())
        return f", {self.loss} loss ({params}){weighted}"

    def summary(self, *, digits: int = 4) -> str:
        """Return a readable plain-text summary.

        Parameters
        ----------
        digits : int, default 4
            Number of decimal places for floating-point values.

        Returns
        -------
        str
        """
        if isinstance(digits, bool) or not isinstance(digits, int) or digits < 0:
            raise SpecificationError(f"digits must be a non-negative integer, got {digits!r}.")

        def _fmt(v: float) -> str:
            return f"{v:.{digits}f}"

        status = "Converged" if self.converged else "NOT converged"
        return "\n".join(
            [
                f"flexpyirt MultipleLinkResult ({self.method}{self._loss_text()}, "
                f"{len(self.forms)} forms, base {self.base!r})",
                f"  Common items:  {len(self.common_items)}",
                f"  Criterion:     {self.criterion:.{max(digits, 6)}g}",
                f"  Convergence:   {status} ({self.n_iter} iterations, "
                f"max|grad|={self.grad_norm:.2e})",
                "",
                f"Linking constants (theta_base = A * theta_form + B; {self.transformation}):"
                if self.links and next(iter(self.links.values()))._factor_names
                else "Linking constants (theta_base = A * theta_form + B):",
                self.constants.to_string(index=False, float_format=_fmt, na_rep="NaN"),
            ]
        )

    def __str__(self) -> str:
        """Concise one-line summary."""
        status = "converged" if self.converged else "NOT converged"
        return (
            f"MultipleLinkResult(method={self.method!r}, forms={len(self.forms)}, "
            f"base={self.base!r}, {status})"
        )

    def _repr_html_(self) -> str:
        """HTML summary for Jupyter notebooks."""
        status = "Converged" if self.converged else "NOT converged"
        meta = [
            (
                "Method",
                f"{self.method}{self._loss_text()} ({len(self.forms)} forms, base {self.base})",
            ),
            ("Common items", str(len(self.common_items))),
            ("Criterion", f"{self.criterion:.6g}"),
            ("Convergence", f"{status} ({self.n_iter} iterations)"),
        ]
        meta_rows = "".join(
            f"<tr><th>{html.escape(k)}</th><td>{html.escape(v)}</td></tr>" for k, v in meta
        )
        return (
            f"{_HTML_STYLE}"
            '<div class="flexpyirt-result">'
            '<div class="flexpyirt-header">flexpyirt MultipleLinkResult</div>'
            f'<table class="flexpyirt-meta"><tbody>{meta_rows}</tbody></table>'
            "<h4>Linking constants (theta_base = A * theta_form + B)</h4>"
            f"{_frame_to_html_table(self.constants, digits=4)}"
            "</div>"
        )


def _resolve_forms(
    results: Sequence[FitResult] | Mapping[str, FitResult],
    groups: Sequence[str | None] | None,
) -> list[tuple[str, FitResult, str, int]]:
    """Return ``(name, fit, group_name, group_index)`` for every form."""
    if isinstance(results, Mapping):
        form_names = names_of(results, what="results", noun="form")
        named = list(zip(form_names, results.values(), strict=True))
    elif isinstance(results, (str, bytes)) or not isinstance(results, Sequence):
        raise SpecificationError(
            "results must be a list of FitResult or a {name: FitResult} mapping."
        )
    else:
        named = [(f"form{k + 1}", v) for k, v in enumerate(results)]
    if len(named) < 2:
        raise SpecificationError("link_multiple() needs at least two forms.")
    if groups is None:
        chosen: list[str | None] = [None] * len(named)
    else:
        if isinstance(groups, str) or len(groups) != len(named):
            raise SpecificationError(
                f"groups must be a list with one entry (a group name or None) per form "
                f"({len(named)})."
            )
        chosen = list(groups)
    forms: list[tuple[str, FitResult, str, int]] = []
    seen: set[tuple[int, str]] = set()
    for (name, res), group in zip(named, chosen, strict=True):
        if not isinstance(res, FitResult):
            raise SpecificationError(
                f"Form {name!r} must be a FitResult, got {type(res).__name__}."
            )
        if res._model.is_reduced:
            raise SpecificationError(
                f"Form {name!r}: link_multiple() does not support bifactor or two-tier models."
            )
        gname, gidx = _resolve_group(res, group, f"form {name!r}")
        if (id(res), gname) in seen:
            raise SpecificationError(f"Form {name!r} repeats a form (the same fit and group).")
        seen.add((id(res), gname))
        forms.append((name, res, gname, gidx))
    dims = {res._model.n_factors for _, res, _, _ in forms}
    if len(dims) > 1:
        raise SpecificationError(
            "link_multiple() needs forms with the same number of factors, got "
            f"{[res._model.n_factors for _, res, _, _ in forms]}."
        )
    return forms


def _multidim_multiple_start(
    fixed: np.ndarray,
    present: np.ndarray,
    base: int,
    n_factors: int,
    transformation: LinkTransformation,
) -> np.ndarray:
    r"""Return starting transformation parameters for simultaneous multidimensional linking.

    Alternating least squares on the slopes, :math:`\boldsymbol\alpha_j=\operatorname{mean}_t
    \mathbf A_t^{-\top}\mathbf a_{jt}` and :math:`\mathbf A_t^\top=\arg\min\sum_j\|\mathbf a_{jt}
    -\mathbf A_t^\top\boldsymbol\alpha_j\|^2` (:math:`\mathbf A_{\text{base}}=\mathbf I`), each
    :math:`\mathbf A_t` projected on the family (diagonal part; polar factor times the mean
    singular value); then :math:`\boldsymbol\beta_t` from the intercepts on the base scale,
    :math:`d_{jt}-(\mathbf A_t^{-\top}\mathbf a_{jt})^\top\boldsymbol\beta_t=\delta_j`, by
    alternating item means :math:`\delta_j` and least-squares fits of each form.
    """
    d = n_factors
    n_forms = present.shape[0]
    slopes = fixed[..., :d]
    intercepts = fixed[..., d]
    mask = present > 0
    a_mats = np.stack([np.eye(d) for _ in range(n_forms)])

    def project(a_mat: np.ndarray) -> np.ndarray:
        if transformation == "diagonal":
            return np.diag(np.clip(np.diag(a_mat), 1e-3, None))
        if transformation == "orthogonal":
            u, sing, vt = np.linalg.svd(a_mat)
            rot = u @ vt
            if np.linalg.det(rot) < 0:
                u[:, -1] = -u[:, -1]
                rot = u @ vt
            return float(np.mean(sing)) * rot
        if np.linalg.det(a_mat) <= 1e-6:
            return np.diag(np.clip(np.abs(np.diag(a_mat)), 1e-3, None))
        return a_mat

    for _ in range(200):
        base_slopes = np.einsum("tkl,til->tik", np.linalg.inv(a_mats).transpose(0, 2, 1), slopes)
        alpha = np.einsum("ti,tik->ik", mask, base_slopes) / mask.sum(axis=0)[:, None]
        new = a_mats.copy()
        for t in range(n_forms):
            if t == base:
                continue
            rows = mask[t]
            fitted = np.linalg.lstsq(alpha[rows], slopes[t, rows], rcond=None)[0]  # A_t^T
            new[t] = project(fitted.T)
        change = float(np.max(np.abs(new - a_mats)))
        a_mats = new
        if change < 1e-10:
            break

    base_slopes = np.einsum("tkl,til->tik", np.linalg.inv(a_mats).transpose(0, 2, 1), slopes)
    betas = np.zeros((n_forms, d))
    for _ in range(200):
        shifted = intercepts - np.einsum("tik,tk->ti", base_slopes, betas)
        delta = np.sum(mask * shifted, axis=0) / mask.sum(axis=0)
        new = betas.copy()
        for t in range(n_forms):
            if t == base:
                continue
            rows = mask[t]
            sol = np.linalg.lstsq(
                base_slopes[t, rows], intercepts[t, rows] - delta[rows], rcond=None
            )[0]
            new[t] = sol
        change = float(np.max(np.abs(new - betas)))
        betas = new
        if change < 1e-10:
            break

    parts: list[np.ndarray] = []
    for t in range(n_forms):
        if t == base:
            continue
        a_mat, beta = a_mats[t], betas[t]
        if transformation == "diagonal":
            parts.append(np.concatenate([np.diag(a_mat), beta]))
        elif transformation == "oblique":
            parts.append(np.concatenate([a_mat.reshape(-1), beta]))
        else:
            sing = np.linalg.svd(a_mat, compute_uv=False)
            rot = a_mat / float(np.mean(sing))
            log_rot = np.real(scipy.linalg.logm(rot))
            angles = -0.5 * (log_rot - log_rot.T)[np.triu_indices(d, k=1)]
            if not np.all(np.isfinite(angles)):
                angles = np.zeros(d * (d - 1) // 2)
            parts.append(np.concatenate([[float(np.mean(sing))], angles, beta]))
    out = np.concatenate(parts)
    return np.where(np.isfinite(out), out, 0.0)


def _multidim_constants_table(
    names: list[str], kappas: dict[int, np.ndarray], ses: dict[int, np.ndarray], n_factors: int
) -> pd.DataFrame:
    """Long table of every form's constants ``A[i,j]``, ``B[i]`` with standard errors."""
    d = n_factors
    rows: list[dict[str, Any]] = []
    for t, name in enumerate(names):
        kappa, se = kappas[t], ses[t]
        labels = [f"A[{i + 1},{j + 1}]" for i in range(d) for j in range(d)]
        labels += [f"B[{i + 1}]" for i in range(d)]
        rows += [
            {"form": name, "constant": label, "estimate": float(k), "se": float(e)}
            for label, k, e in zip(labels, kappa, se, strict=True)
        ]
    return pd.DataFrame(rows, columns=["form", "constant", "estimate", "se"])


def _warn_unusable_forms(
    forms: Sequence[tuple[str, FitResult, str, int]],
    used: Sequence[Sequence[str]],
    grids: Sequence[Grid],
    constants: Sequence[tuple[Any, Any]],
    *,
    converged: bool,
    no_errors: bool,
    undetermined: bool,
    averages_slopes: bool,
    stacklevel: int,
) -> None:
    """Warn about the common items that make a ``link_multiple()`` unusable.

    ``used`` holds the common items of each form, ``grids`` its nodes and weights on its own scale
    and ``constants`` its ``(A, B)`` (the last iterate if the solver did not converge). Every
    form's items are checked at the nodes of all forms, or at its own nodes if the constants are
    not usable. The other arguments: see :func:`_warn_unusable`.
    """
    if any(res._rotation is not None for _, res, _, _ in forms):
        return
    have_vcov = all(res.vcov is not None for _, res, _, _ in forms)
    usable = all(_usable_constants(*c) for c in constants)
    base_grids = [
        (_to_base_scale(points, *constants[t]), weights)
        for t, (points, weights) in enumerate(grids)
        if usable
    ]
    sides = []
    for t, (name, res, gname, gidx) in enumerate(forms):
        est, fid = _extract_item_table(res, gname)
        own = [(_to_form_scale(p, *constants[t]), w) for p, w in base_grids] or [grids[t]]
        bad = _unusable_items(res, est, fid, used[t], grids=own) if have_vcov else []
        steps = []
        if res._model.n_factors == 1:
            steps = _step_items(res, est, fid, used[t], _fitted_grid(res, gname, gidx))
        sides.append(_LinkSide(f"form {name!r}", res, est, fid, used[t], bad, steps))
    _warn_unusable(
        "link_multiple()",
        sides,
        have_vcov=have_vcov,
        converged=converged,
        no_errors=no_errors and have_vcov,
        undetermined=undetermined,
        averages_slopes=averages_slopes,
        stacklevel=stacklevel + 1,
    )


def _link_multiple_multidim(
    forms: list[tuple[str, FitResult, str, int]],
    *,
    base_idx: int,
    method: LinkMethod,
    transformation: LinkTransformation,
    common: list[str],
    item_forms: dict[str, list[int]],
    estimates: list[dict[str, np.ndarray]],
    fixed: np.ndarray,
    free_index: np.ndarray,
    present: np.ndarray,
    node_arr: np.ndarray,
    weight_arr: np.ndarray,
    eta: Array,
    fids_per_form: list[np.ndarray],
    tol: float,
    max_iter: int,
) -> MultipleLinkResult:
    """Simultaneous linking of :math:`D>1`-factor forms (DESIGN.md §35.16)."""
    n_forms = len(forms)
    d = node_arr.shape[2]
    width = d * d + d
    prob = MultidimMultipleLinkingProblem(
        fixed=jnp.asarray(fixed),
        free_index=jnp.asarray(free_index),
        present=jnp.asarray(present),
        nodes=jnp.asarray(node_arr),
        weights=jnp.asarray(weight_arr),
        base=base_idx,
        transformation=transformation,
    )
    # ``fixed`` holds every estimate (free ones included), so it is the starting point's data.
    c0 = _multidim_multiple_start(fixed, present, base_idx, d, transformation)
    c_j, crit_j, grad_j, iter_j, conv_j = _solve_multidim_multiple_linking(
        prob, eta, jnp.asarray(c0, dtype=float), method=method, tol=tol, max_iter=max_iter
    )
    criterion, grad_norm = float(crit_j), float(grad_j)
    n_iter, converged = int(iter_j), bool(conv_j)
    if not converged:
        warnings.warn(
            f"link_multiple({method!r}, transformation={transformation!r}) did not converge in "
            f"{n_iter} iterations (max|grad| = {grad_norm:.3e} > tol = {tol:.3e}).",
            ConvergenceWarning,
            stacklevel=3,
        )
    others = [t for t in range(n_forms) if t != base_idx]
    kappa_all = np.asarray(
        multidim_multiple_constants(c_j, n_forms, base_idx, d, transformation), dtype=np.float64
    )
    contributions: list[Sensitivity] = []
    vcov: np.ndarray | None = None
    if converged:
        jac_j, pd_j = _multidim_multiple_linking_jacobian(c_j, eta, prob, method=method)
        jac = np.asarray(jac_j, dtype=np.float64)
        if bool(pd_j) and np.all(np.isfinite(jac)):
            col = 0
            for t, (_, res, _, _) in enumerate(forms):
                size = fids_per_form[t].size
                contributions.append((res, fids_per_form[t], jac[:, col : col + size]))
                col += size
            vcov = delta_vcov(contributions, kappa_all.size)
            if vcov is None:
                contributions = []
                rotated = [name for name, res, _, _ in forms if res._rotation is not None]
                if rotated and all(res.vcov is not None for _, res, _, _ in forms):
                    _warn_rotated(
                        "link_multiple()", [f"form {name!r}" for name in rotated], stacklevel=3
                    )

    identity = np.concatenate([np.eye(d).reshape(-1), np.zeros(d)])
    kappas = {base_idx: identity}
    transformations: dict[int, tuple[Any, Any]] = {base_idx: (np.eye(d), np.zeros(d))}
    ses = {base_idx: np.zeros(width)}
    base_name, base_fit, base_group, _ = forms[base_idx]
    links: dict[str, LinkResult] = {}
    for k, t in enumerate(others):
        name, res, gname, _ = forms[t]
        rows = np.arange(k * width, (k + 1) * width)
        block = None if vcov is None else vcov[np.ix_(rows, rows)]
        a_mat, beta, a_se, b_se = _split_constants(kappa_all[rows], d, block)
        kappas[t] = kappa_all[rows]
        ses[t] = np.concatenate([np.ravel(a_se), np.ravel(b_se)])
        transformations[t] = (a_mat, beta)
        own_common = tuple(item for item in common if t in item_forms[item])
        links[name] = LinkResult(
            A=a_mat,
            B=beta,
            A_se=a_se,
            B_se=b_se,
            vcov=block,
            criterion=criterion,
            method=method,
            symmetric=False,
            transformation=transformation,
            converged=converged,
            n_iter=n_iter,
            grad_norm=grad_norm,
            common_items=own_common,
            items=_transformed_items_table(res, estimates[t], set(own_common), a_mat, beta),
            _source_group=gname,
            _target_group=base_group,
            _factor_names=res._model.factor_names,
            _sensitivity=tuple((f, fids, deriv[rows]) for f, fids, deriv in contributions),
            _fits=(res, base_fit),
            _n_forms=n_forms,
        )
    _warn_unusable_forms(
        forms,
        [[item for item in common if t in item_forms[item]] for t in range(n_forms)],
        [(node_arr[t], weight_arr[t]) for t in range(n_forms)],
        [transformations[t] for t in range(n_forms)],
        converged=converged,
        no_errors=converged and vcov is None,
        undetermined=False,
        averages_slopes=False,
        stacklevel=4,  # +1 for full_precision
    )
    names = [f[0] for f in forms]
    return MultipleLinkResult(
        forms=tuple(names),
        base=base_name,
        method=method,
        links=links,
        constants=_multidim_constants_table(names, kappas, ses, d),
        vcov=vcov,
        criterion=criterion,
        converged=converged,
        n_iter=n_iter,
        grad_norm=grad_norm,
        common_items=tuple(common),
        transformation=transformation,
    )


def _likelihood_precision(
    forms: Sequence[tuple[str, FitResult, str, int]],
    fids_per_form: Sequence[np.ndarray],
    eta: jax.Array,
    prob: MultipleLinkingProblem,
    present: np.ndarray,
    free_index: np.ndarray,
    *,
    independent: bool,
) -> np.ndarray:
    r"""Weight matrix :math:`\mathbf W` of the likelihood-based methods (DESIGN.md §35.18).

    The covariance of the common-item parameters :math:`\gamma=(a_{jt},b_{jt})` of every form is
    :math:`\mathbf V=\mathbf G\mathbf V_\eta\mathbf G^\top` (delta method, :math:`\mathbf G=
    \partial\gamma/\partial\eta^\top`), where :math:`\mathbf V_\eta` holds each fit's ``vcov``
    over its free common-item parameters (asymptotes included, so they are integrated out) and
    is zero between distinct fits; two forms that are groups of one fit keep their
    cross-covariance. :math:`\mathbf W=\mathbf V^{-1}`, or :math:`\operatorname{diag}
    (\mathbf V)^{-1}` when ``independent``.
    """
    for t, (name, res, _, _) in enumerate(forms):
        if res.vcov is None:
            raise SpecificationError(
                f"The likelihood-based methods of link_multiple() weight the item parameters "
                f"by their covariance matrix; form {name!r} has none (fit it with se=...)."
            )
        if np.any(free_index[t, present[t] > 0, :2] < 0):
            raise SpecificationError(
                f"The likelihood-based methods of link_multiple() need a free slope and a free "
                f"intercept for every common item; form {name!r} has common items with a fixed "
                "one (for example Rasch items). Use another method for these forms."
            )
    n_eta = int(eta.shape[0])
    cov_eta = np.zeros((n_eta, n_eta))
    starts = np.concatenate([[0], np.cumsum([f.size for f in fids_per_form])]).astype(int)
    for t, (_, res_t, _, _) in enumerate(forms):
        for s, (_, res_s, _, _) in enumerate(forms):
            if res_t is not res_s:
                continue
            assert res_t.vcov is not None
            cov_eta[starts[t] : starts[t + 1], starts[s] : starts[s + 1]] = np.asarray(
                res_t.vcov, dtype=np.float64
            )[np.ix_(fids_per_form[t], fids_per_form[s])]
    pairs = jnp.asarray(np.argwhere(present > 0), dtype=jnp.int32)
    jac = np.asarray(_likelihood_parameters_jacobian(eta, prob, pairs), dtype=np.float64)
    cov = jac @ cov_eta @ jac.T
    cov = 0.5 * (cov + cov.T)
    variances = np.diag(cov)
    if not (np.all(np.isfinite(cov)) and np.all(variances > 0.0)):
        raise SpecificationError(
            "The covariance matrices of the forms give a common-item parameter without a "
            "positive variance; the likelihood-based methods of link_multiple() cannot weight it."
        )
    if independent:
        return np.diag(1.0 / variances)
    # Positive definite to rounding: the correlation matrix's smallest eigenvalue, so that the
    # test does not depend on the units of slopes and difficulties.
    scale = 1.0 / np.sqrt(variances)
    eigenvalues = np.linalg.eigvalsh(cov * np.outer(scale, scale))
    if eigenvalues[0] <= 1e-12 * eigenvalues[-1]:
        raise SpecificationError(
            "The covariance matrix of the common-item parameters is not positive definite (for "
            "example with equality constraints between common items, or a covariance matrix "
            'that is not of full rank); method="likelihood" needs its inverse. '
            'method="independent_likelihood" uses the variances only.'
        )
    inv_chol = np.linalg.solve(np.linalg.cholesky(cov), np.eye(cov.shape[0]))
    return np.asarray(inv_chol.T @ inv_chol)


def _form_item_weights(
    given: Any, names: Sequence[str], common: Sequence[str], present: np.ndarray
) -> np.ndarray:
    """Return the ``(form, item)`` weights of ``link_multiple(item_weights=)``.

    ``given`` maps items to weights used in every form, or forms to such mappings; what it does not
    name has weight 1. Each item needs a positive weight in two forms, and the forms must stay
    connected through items with positive weights: the constants or the item's parameters are not
    identified otherwise.
    """
    if not isinstance(given, Mapping):
        raise SpecificationError(
            "item_weights= must be a mapping of item to weight, or of form to such a mapping, "
            f"got {given!r}."
        )
    nested = [isinstance(value, Mapping) for value in given.values()]
    if any(nested) and not all(nested):
        raise SpecificationError(
            "item_weights= mixes weights and mappings; give {item: weight} or "
            "{form: {item: weight}}."
        )
    out = present.copy()
    column = {item: j for j, item in enumerate(common)}
    if nested and all(nested):
        unknown = [form for form in given if form not in names]
        if unknown:
            raise SpecificationError(
                f"item_weights= names unknown forms: {unknown}; forms: {list(names)}."
            )
        for form, weights in given.items():
            t = list(names).index(form)
            own = [item for item in common if present[t, column[item]] > 0]
            for item, value in _check_item_weights(
                weights, own, f"item_weights= (form {form!r})"
            ).items():
                out[t, column[item]] = value
    else:
        for item, value in _check_item_weights(given, common, "item_weights=").items():
            out[:, column[item]] = value * present[:, column[item]]
    lonely = [item for item, j in column.items() if np.sum(out[:, j] > 0) < 2]
    if lonely:
        raise SpecificationError(
            f"Items {lonely} have a positive weight in fewer than two forms; leave them out with "
            "items=."
        )
    reached = np.zeros(len(names), dtype=bool)
    reached[0] = True
    for _ in names:
        reached |= np.any(out[:, np.any(out[reached] > 0, axis=0)] > 0, axis=1)
    if not np.all(reached):
        raise SpecificationError(
            "The forms are not connected through common items with positive item_weights=."
        )
    return out


@full_precision
def link_multiple(
    results: Sequence[FitResult] | Mapping[str, FitResult],
    *,
    base: int | str = 0,
    method: MultipleLinkMethod = "haebara",
    transformation: LinkTransformation = "diagonal",
    items: Iterable[str] | None = None,
    groups: Sequence[str | None] | None = None,
    nodes: Any = None,
    weights: Any = None,
    tol: float = 1e-10,
    max_iter: int = 200,
    loss: LinkLoss = "squared",
    power: float = 1.0,
    smoothing: float = 1e-3,
    huber_scale: float = 0.03,
    item_weights: Mapping[str, float] | Mapping[str, Mapping[str, float]] | None = None,
) -> MultipleLinkResult:
    r"""Link several separately calibrated forms onto one base scale at once.

    Estimates the constants :math:`(A_t,B_t)` of every form, :math:`\theta_{\text{base}}=
    A_t\theta_t+B_t`, from all common items together (multiple equating coefficients; Haberman,
    2009; Battauz, 2017), instead of one pair of forms at a time. Items are matched by name; an
    item in at least two forms is a common item. The forms must be connected through common items
    (any linkage plan, including cycles).

    - ``"haebara"`` and ``"stocking_lord"`` (Battauz, 2017): the common-item parameters of every
      form are put on the base scale and averaged into synthetic parameters
      :math:`a_j^*=\operatorname{mean}_t(a_{jt}/A_t)`, :math:`b_j^*=\operatorname{mean}_t
      (A_tb_{jt}+B_t)`; each form's item response curves (Haebara) or common-item test
      characteristic curve (Stocking–Lord) are compared with those of the synthetic parameters on
      its own scale, summed over forms, and minimized over all constants together (equateMultiple
      ``irf`` and ``trf``).
    - ``"mean_geometric_mean"`` (Haberman, 2009): least squares of
      :math:`\log a_{jt}=\log\alpha_j+\log A_t`, then of :math:`A_tb_{jt}=b_j-B_t`.
    - ``"mean_mean"`` (Battauz, 2017): :math:`a_{jt}=\alpha_jA_t` fitted so that the sums over
      every item and every form agree, then :math:`B_t` as above.
    - ``"likelihood"`` and ``"independent_likelihood"`` (Battauz, 2017; equateMultiple ``lik``
      and ``indlik``): the methods above give every common item the same weight; these weight
      the estimates by their precision. The common-item estimates :math:`\hat\gamma=(\hat a_{jt},
      \hat b_{jt})`, :math:`b_{jt}=-d_{jt}/a_{jt}`, are taken as normal around
      :math:`a_{jt}=A_t\alpha_j`, :math:`b_{jt}=(\beta_j-B_t)/A_t` with their own covariance
      matrix :math:`\mathbf V` (from each fit's ``vcov`` by the delta method); the item
      parameters :math:`(\alpha_j,\beta_j)` on the base scale are removed by generalized least
      squares, and the constants minimize the weighted residual sum of squares
      :math:`\mathbf r^\top\mathbf W\mathbf r`. ``"likelihood"`` uses
      :math:`\mathbf W=\mathbf V^{-1}` (the profile likelihood; the correlations between the
      estimates of one form are taken into account), ``"independent_likelihood"`` the variances
      only, :math:`\mathbf W=\operatorname{diag}(\mathbf V)^{-1}`. ``criterion`` is the minimized
      sum. Every form needs a ``vcov``, and every common item a free slope and a free intercept
      (not Rasch items with a fixed slope); ``"likelihood"`` needs :math:`\mathbf V` positive
      definite. Quadrature is not used.
    - ``"joint_haebara"`` (Robitzsch, 2020; sirt ``linking.haebara``): the item parameters
      :math:`(a_j,d_j)` of the common items on the base scale are estimated together with the
      constants instead of being averages, minimizing

      .. math::
          \sum_t\sum_qw_{tq}\sum_{j\in t}\sum_{k=0}^1\rho\big(P_{jk}(\theta_{tq};
          \hat a_{jt},\hat d_{jt})-P_{jk}(\theta_{tq};a_jA_t,\,d_j+a_jB_t)\big).

      With a robust ``loss`` an item that drifted in one form may disagree with the common
      parameters there and moves the constants little; an average is itself moved by it, so the
      other methods take no robust loss. Every item of every form counts once (sirt scales the
      weights of an item to sum to 1 over the forms that contain it). The robust criterion is
      minimized from the squared solution in stages, as in :func:`link`; for ``power`` below 1 it
      is not convex, and the result is the minimum reached in this way.

    Standard errors are by the delta method over the item parameters of every form (Ogasawara,
    2001; Battauz, 2017): the derivatives of all constants (by the implicit function theorem for
    the criterion methods, directly for the moment methods) are combined with each fit's ``vcov``
    (distinct fits are independent calibrations, DESIGN.md §35). For the likelihood-based
    methods the weight matrix is held fixed in these derivatives, which is exact to first order
    under the model (equateMultiple's ``obsinf = FALSE``; DESIGN.md §35.18). They are NaN, with a
    ``FlexpyirtWarning``, when a form is a rotated exploratory fit (:meth:`FitResult.rotate`),
    whose ``vcov`` leaves out the slopes. Validated against
    ``equateMultiple::multiec()`` (VALIDATION.md V70, V100), and for ``"joint_haebara"`` against
    ``sirt::linking.haebara()`` (V107).

    Common items must be dichotomous (2PL, Rasch, 3PL or 4PL; their asymptotes are not averaged
    but kept per form, as in equateMultiple). Other items of the forms may be of any built-in
    model; they are only transformed in each link's ``items``.

    **Multidimensional models.** Confirmatory models with the same number of factors :math:`D>1`
    (factors matched by position) are linked by :math:`\boldsymbol\theta_{\text{base}}=\mathbf A_t
    \boldsymbol\theta_t+\boldsymbol\beta_t` with :math:`\mathbf A_t` in the family
    ``transformation`` (as in :func:`link`), by ``"haebara"`` or ``"stocking_lord"`` only. The
    synthetic slopes average :math:`\mathbf A_t^{-\top}\mathbf a_{jt}`; the synthetic location
    averages the point of each item's hyperplane :math:`\mathbf a_{jt}^\top\boldsymbol\theta+d_{jt}
    =0` closest to the origin, :math:`-d_{jt}\mathbf a_{jt}/\|\mathbf a_{jt}\|^2`, mapped to the
    base scale (DESIGN.md §35.16). For one factor this is the unidimensional method above. No
    reference implementation exists; the method is checked by its reduction to one factor, exact
    recovery of known transformations, invariance to the base form and numerical derivatives of
    its standard errors (VALIDATION.md V94).

    Parameters
    ----------
    results : list of FitResult or mapping of str to FitResult
        The forms' fits (all with the same number of factors). With a list the forms are named
        ``form1``, ``form2``, … in order; with a mapping by its keys. A multiple-group fit may
        appear more than once with different ``groups``.
    base : int or str, default 0
        Base form: its position in ``results`` or its name.
    method : {"haebara", "stocking_lord", "mean_mean", "mean_geometric_mean", "likelihood", \
"independent_likelihood", "joint_haebara"}, default "haebara"
        Linking method (``"haebara"`` or ``"stocking_lord"`` for :math:`D>1` factors).
    transformation : {"diagonal", "orthogonal", "oblique"}, default "diagonal"
        Family of :math:`\mathbf A_t` for :math:`D>1` factors (see :func:`link`); no effect for
        one factor.
    items : iterable of str, optional
        Common items to use (each must be in at least two forms); default every item in at least
        two forms.
    groups : list of str or None, optional
        Group of each form in a multiple-group fit (``None`` for a single-group fit).
    nodes, weights : array-like, optional
        Quadrature on each form's own scale for ``"haebara"``, ``"stocking_lord"`` and
        ``"joint_haebara"`` (the same for every form; shape ``(Q, D)`` for :math:`D>1` factors;
        ``weights`` default uniform). Default:
        each form's fitted latent distribution. Not accepted by ``"likelihood"`` and
        ``"independent_likelihood"``, which compare no curves.
    tol : float, default 1e-10
        Tolerance on :math:`\|\nabla F\|_\infty` for the criterion and likelihood-based methods
        (for the latter, of the criterion divided by its largest weight).
    max_iter : int, default 200
        Maximum Newton iterations for the criterion and likelihood-based methods (per stage for a
        robust loss).
    loss : {"squared", "power", "pseudo_huber"}, default "squared"
        Loss of the category-curve differences, as in :func:`link`. A robust loss needs
        ``method="joint_haebara"``.
    power, smoothing, huber_scale : float
        Parameters of the robust losses, as in :func:`link`.
    item_weights : mapping, optional
        Weights :math:`\omega_{jt}\ge0` of the common items in ``method="joint_haebara"``:
        ``{item: weight}`` for the same weight in every form, or ``{form: {item: weight}}``;
        what is not named has weight 1. Every common item needs a positive weight in at least two
        forms (leave an item out with ``items``). ``sirt::linking.haebara`` scales the weights of
        an item to sum to 1 over its forms; here they are used as given. ``tol`` and
        ``grad_norm`` refer to the criterion divided by its largest weight.

    Returns
    -------
    MultipleLinkResult

    Raises
    ------
    SpecificationError
        Fewer than two forms, forms with different numbers of factors, a bifactor or two-tier
        model, a moment method for :math:`D>1` factors, an unknown base, method, transformation or
        group, a common item that is not dichotomous or has different item models in two forms,
        forms not connected through common items, or, for the likelihood-based methods, a form
        without ``vcov``, a common item with a fixed slope or intercept, or a covariance matrix
        of the common-item parameters that is not positive definite; a robust ``loss`` with
        another method than ``"joint_haebara"``, or arguments of another loss; ``item_weights``
        with another method than ``"joint_haebara"``, for unknown forms or items, negative or not
        finite, or that leave an item in fewer than two forms or the forms unconnected.

    Warns
    -----
    ConvergenceWarning
        If a criterion or likelihood-based method does not converge.
    FlexpyirtWarning
        If a form is a rotated exploratory fit, or the solution of ``"joint_haebara"`` is not a
        strict local minimum (possible for ``power`` below 1); the standard errors are NaN then.
        Also if the covariance matrix of a common item is unusable, the standard errors cannot be
        computed, or that of ``A`` exceeds ``A``, as in :func:`link` (not for the likelihood-based
        methods, which weight the items by their precision). For ``"mean_mean"`` and
        ``"mean_geometric_mean"``, which average slopes, also if the slope of a common item has
        diverged so far that its curve is a step between two quadrature points of the calibration.
    """
    check_precision()
    forms = _resolve_forms(results, groups)
    names = [f[0] for f in forms]
    n_forms = len(forms)
    if isinstance(base, bool) or not isinstance(base, (int, str)):
        raise SpecificationError(f"base must be a form index or name, got {base!r}.")
    if isinstance(base, str):
        if base not in names:
            raise SpecificationError(f"Unknown base form {base!r}; forms: {names}.")
        base_idx = names.index(base)
    else:
        if not 0 <= base < n_forms:
            raise SpecificationError(f"base={base} is not a form index (0 to {n_forms - 1}).")
        base_idx = base
    if method not in _MULTIPLE_LINK_METHODS:
        raise SpecificationError(f"Unknown method={method!r}; use one of {_MULTIPLE_LINK_METHODS}.")
    if method in _LIKELIHOOD_LINK_METHODS and (nodes is not None or weights is not None):
        raise SpecificationError(
            f"method={method!r} compares no curves, so nodes= and weights= do not apply."
        )
    loss_parameters = _check_loss(
        loss,
        method="haebara",
        n_factors=1,
        values={"power": power, "smoothing": smoothing, "huber_scale": huber_scale},
    )
    if loss != "squared" and method != "joint_haebara":
        raise SpecificationError(
            f"loss={loss!r} needs method='joint_haebara' in link_multiple(): the other methods "
            "compare every form with an average over forms, which a drifting item moves "
            "(DESIGN.md §47.10)."
        )
    if transformation not in _LINK_TRANSFORMATIONS:
        raise SpecificationError(
            f"Unknown transformation={transformation!r}; use one of {_LINK_TRANSFORMATIONS}."
        )
    n_factors = forms[0][1]._model.n_factors
    if n_factors > 1 and method not in _CRITERION_METHODS:
        raise SpecificationError(
            f"method={method!r} is unidimensional; link_multiple() of {n_factors}-factor forms "
            f"supports {_CRITERION_METHODS}."
        )
    if (
        isinstance(tol, bool)
        or not isinstance(tol, (int, float))
        or not (math.isfinite(tol) and tol > 0.0)
    ):
        raise SpecificationError(f"tol must be a positive finite number, got {tol!r}.")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise SpecificationError(f"max_iter must be a positive integer, got {max_iter!r}.")
    for name, res, _, _ in forms:
        custom = [n for n, m in res._model.items if not is_builtin_item_model(m)]
        if custom:
            raise SpecificationError(
                f"link_multiple() needs the scale transformation of every item model; form "
                f"{name!r} items {custom} use user-defined item models (DESIGN.md §20)."
            )

    # Common items: in at least two forms, with one dichotomous kernel.
    item_forms: dict[str, list[int]] = {}
    for t, (_, res, _, _) in enumerate(forms):
        for item in res._model.item_names:
            item_forms.setdefault(item, []).append(t)
    if items is None:
        common = [i for i, ts in item_forms.items() if len(ts) >= 2]
    else:
        if isinstance(items, str):
            raise SpecificationError("items must be an iterable of item names, not a str.")
        common = list(dict.fromkeys(names_of(items, what="items=", noun="item")))
        bad = [i for i in common if len(item_forms.get(i, [])) < 2]
        if bad:
            raise SpecificationError(f"items= must each be in at least two forms: {bad}.")
    if not common:
        raise SpecificationError("No item is in two forms; link_multiple() needs common items.")
    kernels: dict[str, ItemKernel] = {}
    for item in common:
        for t in item_forms[item]:
            name, res, _, _ = forms[t]
            kernel = res._model.item_kernel(dict(res._model.items)[item])
            if not isinstance(kernel, (DichotomousKernel, FourPLKernel)):
                raise SpecificationError(
                    f"Common item {item!r} of form {name!r} is not dichotomous; link_multiple() "
                    "supports 2PL, Rasch, 3PL and 4PL common items."
                )
            if kernels.setdefault(item, kernel) != kernel:
                raise SpecificationError(
                    f"Common item {item!r} has different item models in different forms."
                )
    parent = list(range(n_forms))

    def find(t: int) -> int:
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t

    for item in common:
        ts = item_forms[item]
        for t in ts[1:]:
            parent[find(t)] = find(ts[0])
    if len({find(t) for t in range(n_forms)}) > 1:
        raise SpecificationError(
            "The forms are not connected through common items; every form must be linked to the "
            "base form through a path of forms that share items."
        )

    omega = np.array(
        [[float(t in item_forms[item]) for item in common] for t in range(n_forms)], dtype=float
    )
    weight_scale = 1.0
    used_weights: dict[str, dict[str, float]] = {}
    if item_weights is not None:
        if method != "joint_haebara":
            raise SpecificationError(
                f"item_weights= needs method='joint_haebara' in link_multiple(), not {method!r}."
            )
        omega = _form_item_weights(item_weights, names, common, omega)
        weight_scale = float(np.max(omega))
        used_weights = {
            name: {
                item: float(omega[t, j]) for j, item in enumerate(common) if t in item_forms[item]
            }
            for t, name in enumerate(names)
        }

    # Parameters, free-parameter positions and quadrature of every form.
    n_items = len(common)
    width = n_factors + 3  # slopes, d, g, u
    present = np.zeros((n_forms, n_items))
    fixed = np.zeros((n_forms, n_items, width))
    fixed[..., :n_factors] = 1.0
    fixed[..., n_factors + 2] = 1.0
    free_index = np.full((n_forms, n_items, width), -1, dtype=np.int32)
    fids_per_form: list[np.ndarray] = []
    eta_parts: list[np.ndarray] = []
    offset = 0
    estimates: list[dict[str, np.ndarray]] = []
    for t, (_, res, gname, _) in enumerate(forms):
        est, fid = _extract_item_table(res, gname)
        estimates.append(est)
        mine = [j for j, item in enumerate(common) if t in item_forms[item]]
        fids = sorted({int(f) for j in mine for f in fid[common[j]] if f >= 0})
        position = {f: offset + k for k, f in enumerate(fids)}
        for j in mine:
            values, ids = est[common[j]], fid[common[j]]
            present[t, j] = 1.0
            fixed[t, j, : values.size] = values
            free_index[t, j, : ids.size] = [position.get(int(f), -1) for f in ids]
        fids_per_form.append(np.asarray(fids, dtype=np.int64))
        eta_parts.append(np.asarray(res._eta, dtype=np.float64)[fids])
        offset += len(fids)
    eta = jnp.asarray(np.concatenate(eta_parts), dtype=float)

    if nodes is None:
        if weights is not None:
            raise SpecificationError("weights= needs nodes= in link_multiple().")
        grids = [_fitted_grid(res, gname, gidx) for _, res, gname, gidx in forms]
    else:
        u_nodes = _coerce_nodes(nodes, n_factors)
        if weights is None:
            u_weights = np.full(u_nodes.shape[0], 1.0 / u_nodes.shape[0])
        else:
            u_weights = _coerce_1d_float(weights, "weights")
            if u_weights.shape[0] != u_nodes.shape[0]:
                raise SpecificationError(
                    f"weights shape {u_weights.shape} must match nodes ({u_nodes.shape[0]} points)."
                )
            if np.any(u_weights < 0.0) or float(np.sum(u_weights)) <= 0.0:
                raise SpecificationError("weights must be non-negative with a positive sum.")
            u_weights = u_weights / float(np.sum(u_weights))
        grids = [(u_nodes, u_weights)] * n_forms
    n_points = max(g[0].shape[0] for g in grids)
    node_arr = np.zeros((n_forms, n_points, n_factors))
    weight_arr = np.zeros((n_forms, n_points))
    for t, (g_nodes, g_weights) in enumerate(grids):
        node_arr[t, : g_nodes.shape[0]] = np.reshape(g_nodes, (g_nodes.shape[0], n_factors))
        weight_arr[t, : g_weights.shape[0]] = g_weights
    if n_factors > 1:
        return _link_multiple_multidim(
            forms,
            base_idx=base_idx,
            method=method,  # type: ignore[arg-type]
            transformation=transformation,
            common=common,
            item_forms=item_forms,
            estimates=estimates,
            fixed=fixed,
            free_index=free_index,
            present=present,
            node_arr=node_arr,
            weight_arr=weight_arr,
            eta=eta,
            fids_per_form=fids_per_form,
            tol=float(tol),
            max_iter=int(max_iter),
        )
    node_arr = node_arr[..., 0]
    prob = MultipleLinkingProblem(
        fixed=jnp.asarray(fixed),
        free_index=jnp.asarray(free_index),
        present=jnp.asarray(present),
        nodes=jnp.asarray(node_arr),
        weights=jnp.asarray(weight_arr),
        base=base_idx,
    )

    # Constants and their derivatives with respect to eta.
    criterion, grad_norm, n_iter, converged = math.nan, math.nan, 0, True
    jac: np.ndarray | None
    start = None
    if method == "mean_mean":
        slopes = np.abs(np.asarray(multiple_item_params(eta, prob))[..., 0])
        alpha, beta = proportional_fit(slopes, present, base_idx)
        start = np.concatenate([alpha, np.delete(beta, base_idx)])
    if method in ("mean_mean", "mean_geometric_mean"):

        def constants_of(e: Array) -> Array:
            return moment_constants(e, prob, present, method=method, start=start)

        c_hat = np.asarray(constants_of(eta), dtype=np.float64)
        jac = np.asarray(jax.jacrev(constants_of)(eta), dtype=np.float64)
    else:
        c0 = moment_constants(eta, prob, present, method="mean_geometric_mean")
        if method in _LIKELIHOOD_LINK_METHODS:
            precision = _likelihood_precision(
                forms,
                fids_per_form,
                eta,
                prob,
                present,
                free_index,
                independent=method == "independent_likelihood",
            )
            # The criterion is minimized in units of its largest weight, so that ``tol`` is on
            # the scale of the other criteria (squared differences of order one or less).
            pairs = jnp.asarray(np.argwhere(present > 0), dtype=jnp.int32)
            scale = float(np.max(np.diag(precision)))
            scaled = jnp.asarray(precision / scale, dtype=float)
            c_j, crit_j, grad_j, iter_j, conv_j = _solve_likelihood_linking(
                prob, eta, pairs, scaled, c0, tol=float(tol), max_iter=int(max_iter)
            )
            crit_j = _likelihood_linking_criterion(
                c_j, eta, prob, pairs, jnp.asarray(precision, dtype=float)
            )
        elif method == "joint_haebara":
            omega_j = jnp.asarray(omega / weight_scale, dtype=float)
            loss_params_j = _loss_vector(loss, loss_parameters)
            solver = partial(
                _solve_joint_linking, prob, eta, tol=float(tol), max_iter=int(max_iter)
            )
            c_j, crit_j, grad_j, iter_j, conv_j = solver(
                joint_linking_start(c0, eta, prob), omega_j
            )
            if loss != "squared":
                for stage in _continuation_stages(loss, loss_parameters):  # DESIGN.md §47.5
                    c_j, crit_j, grad_j, iter_j, conv_j = solver(
                        c_j, omega_j, loss=loss, loss_params=stage
                    )
        else:
            c_j, crit_j, grad_j, iter_j, conv_j = _solve_multiple_linking(
                prob, eta, c0, method=method, tol=float(tol), max_iter=int(max_iter)
            )
        # joint_haebara: the item parameters follow the constants.
        c_hat = np.asarray(c_j, dtype=np.float64)[: 2 * (n_forms - 1)]
        criterion, grad_norm = weight_scale * float(crit_j), float(grad_j)
        n_iter, converged = int(iter_j), bool(conv_j)
        jac = None
        if converged:
            if method in _LIKELIHOOD_LINK_METHODS:
                jac_j, pd_j = _likelihood_linking_jacobian(c_j, eta, prob, pairs, scaled)
            elif method == "joint_haebara":
                jac_j, pd_j = _joint_linking_jacobian(
                    c_j, eta, prob, omega_j, loss=loss, loss_params=loss_params_j
                )
                if not bool(pd_j):
                    warnings.warn(
                        "link_multiple('joint_haebara') stopped at a point that is not a strict "
                        "local minimum of the criterion, so there are no standard errors; use a "
                        "larger power or smoothing.",
                        FlexpyirtWarning,
                        stacklevel=2,
                    )
            else:
                jac_j, pd_j = _multiple_linking_jacobian(c_j, eta, prob, method=method)
            jac = np.asarray(jac_j, dtype=np.float64) if bool(pd_j) else None
        else:
            warnings.warn(
                f"link_multiple({method!r}) did not converge in {n_iter} iterations "
                f"(max|grad| = {grad_norm:.3e} > tol = {tol:.3e}).",
                ConvergenceWarning,
                stacklevel=2,
            )

    n_const = 2 * (n_forms - 1)
    contributions: list[Sensitivity] = []
    vcov: np.ndarray | None = None
    if jac is not None and np.all(np.isfinite(jac)):
        start_col = 0
        for t, (_, res, _, _) in enumerate(forms):
            width = fids_per_form[t].size
            contributions.append((res, fids_per_form[t], jac[:, start_col : start_col + width]))
            start_col += width
        vcov = delta_vcov(contributions, n_const)
        if vcov is None:
            contributions = []

    others = [t for t in range(n_forms) if t != base_idx]
    a_all = np.ones(n_forms)
    b_all = np.zeros(n_forms)
    a_all[others] = c_hat[: n_forms - 1]
    b_all[others] = c_hat[n_forms - 1 :]
    a_se = np.zeros(n_forms)
    b_se = np.zeros(n_forms)
    if vcov is None:
        a_se[others] = np.nan
        b_se[others] = np.nan
    else:
        ses = np.sqrt(np.clip(np.diag(vcov), 0.0, None))
        a_se[others] = ses[: n_forms - 1]
        b_se[others] = ses[n_forms - 1 :]

    if method not in _LIKELIHOOD_LINK_METHODS:
        # The likelihood-based methods weight items by their precision (DESIGN.md §47.26).
        _warn_unusable_forms(
            forms,
            [[item for j, item in enumerate(common) if omega[t, j] > 0.0] for t in range(n_forms)],
            [(node_arr[t], weight_arr[t]) for t in range(n_forms)],
            [(float(a_all[t]), float(b_all[t])) for t in range(n_forms)],
            converged=converged,
            # joint_haebara has its own warning for a point that is not a strict minimum.
            no_errors=converged and vcov is None and method != "joint_haebara",
            undetermined=bool(np.any(a_se > a_all)),
            averages_slopes=method in ("mean_mean", "mean_geometric_mean"),
            stacklevel=3,  # +1 for full_precision
        )

    base_name, base_fit, base_group, _ = forms[base_idx]
    links: dict[str, LinkResult] = {}
    for k, t in enumerate(others):
        name, res, gname, _ = forms[t]
        rows = [k, n_forms - 1 + k]
        own_common = tuple(item for item in common if t in item_forms[item])
        links[name] = LinkResult(
            A=float(a_all[t]),
            B=float(b_all[t]),
            A_se=float(a_se[t]),
            B_se=float(b_se[t]),
            vcov=None if vcov is None else vcov[np.ix_(rows, rows)],
            criterion=criterion,
            method=method,
            symmetric=False,
            transformation="diagonal",
            loss=loss,
            loss_parameters=loss_parameters,
            item_weights=used_weights.get(name, {}),
            converged=converged,
            n_iter=n_iter,
            grad_norm=grad_norm,
            common_items=own_common,
            items=_transformed_items_table(
                res, estimates[t], set(own_common), float(a_all[t]), float(b_all[t])
            ),
            _source_group=gname,
            _target_group=base_group,
            _sensitivity=tuple((f, fids, deriv[rows]) for f, fids, deriv in contributions),
            _fits=(res, base_fit),
            _n_forms=n_forms,
        )
    constants = pd.DataFrame({"form": names, "A": a_all, "A_se": a_se, "B": b_all, "B_se": b_se})
    return MultipleLinkResult(
        forms=tuple(names),
        base=base_name,
        method=method,
        links=links,
        constants=constants,
        vcov=vcov,
        criterion=criterion,
        converged=converged,
        n_iter=n_iter,
        grad_norm=grad_norm,
        common_items=tuple(common),
        loss=loss,
        loss_parameters=loss_parameters,
        item_weights=used_weights,
    )
