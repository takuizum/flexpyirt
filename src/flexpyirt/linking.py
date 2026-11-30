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
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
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
    LinkMethod,
    LinkTransformation,
    linking_jacobians,
    linking_vcov,
    multidim_linking_vcov,
    solve_linking,
    solve_multidim_linking,
    transform_kernel_params,
    transform_multidim_kernel_params,
    unpack_transformation,
)
from flexpyirt._precision import check_x64
from flexpyirt.errors import ConvergenceWarning, SpecificationError
from flexpyirt.items import (
    GPCMKernel,
    ItemKernel,
    NominalKernel,
    irt_names,
    irt_thresholds,
    is_builtin_item_model,
)
from flexpyirt.latent import davidian_param_names, latent_param_names, mixture_param_names
from flexpyirt.result import _HTML_STYLE, FitResult, _frame_to_html_table

__all__ = ["LinkMethod", "LinkResult", "LinkTransformation", "link", "link_chain"]

_LINK_METHODS: tuple[str, ...] = ("haebara", "stocking_lord")

Sensitivity = tuple[FitResult, np.ndarray, np.ndarray]
r"""``(fit, free_ids, J)`` with :math:`J=\partial(\hat A,\hat B)/\partial\eta[\text{free\_ids}]`.

``J`` has shape ``(2, len(free_ids))`` and ``eta`` is the fit's free-parameter vector (DESIGN.md
§35). A link has one entry per side; a chain one per side of each link, multiplied through the
chain rule."""


def delta_vcov(contributions: Iterable[Sensitivity], n_rows: int) -> np.ndarray | None:
    r"""Delta-method covariance :math:`\sum_fG_fV_fG_f^\top` from derivatives on several fits.

    ``contributions`` are ``(fit, free_ids, M)`` with ``M`` of shape ``(n_rows, len(free_ids))``,
    the derivative of the ``n_rows`` quantities with respect to ``fit._eta[free_ids]``. Entries
    on the same :class:`FitResult` object are added into one gradient :math:`G_f`, so its joint
    covariance :math:`V_f` (``fit.vcov``) carries the correlations between them; distinct fits are
    independent calibrations (DESIGN.md §35). Returns ``None`` when a fit with nonzero
    derivatives has no ``vcov``.
    """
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


_LINK_TRANSFORMATIONS: tuple[str, ...] = ("diagonal", "orthogonal", "oblique")
_PV_COL_RE = re.compile(r"^pv\d+$")

_solve_linking = jax.jit(solve_linking, static_argnames=("method", "symmetric"))
_linking_vcov = jax.jit(linking_vcov, static_argnames=("method", "symmetric"))
_linking_jacobians = jax.jit(linking_jacobians, static_argnames=("method", "symmetric"))
_solve_multidim_linking = jax.jit(
    solve_multidim_linking, static_argnames=("method", "symmetric", "transformation")
)
_multidim_linking_vcov = jax.jit(
    multidim_linking_vcov, static_argnames=("method", "symmetric", "transformation")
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
        pairs = [(str(k), str(v)) for k, v in items.items()]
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

    chosen = list(dict.fromkeys(str(i) for i in items))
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
            jnp.asarray(grid, dtype=jnp.float64),
            jnp.asarray(res._quadrature.base_log_weights(n_factors), dtype=jnp.float64),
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
        base = jnp.asarray(res._quadrature.base_log_weights(1), dtype=jnp.float64)
        logw = _latent_log_weights_group(
            jnp.asarray(nodes, dtype=jnp.float64)[:, None], base, params, kind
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
    a_arr = jnp.asarray(a_const, dtype=jnp.float64)
    b_arr = jnp.asarray(b_const, dtype=jnp.float64)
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
        xi_star = transform(kernel, jnp.asarray(src_est[name], dtype=jnp.float64), a_arr, b_arr)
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
        Minimized Haebara or Stocking–Lord criterion value at ``(A, B)``.
    method : {"haebara", "stocking_lord"}
        Linking criterion used.
    symmetric : bool
        Whether the symmetric (two-direction) criterion was minimized.
    transformation : {"diagonal", "orthogonal", "oblique"}
        Family of :math:`\mathbf A` (always ``"diagonal"`` for unidimensional models, where the
        three coincide).
    converged : bool
        Whether the Newton optimizer met ``grad_norm <= tol``.
    n_iter : int
        Number of Newton iterations performed.
    grad_norm : float
        Infinity norm :math:`\|\nabla F(A, B)\|_\infty` at the returned ``(A, B)``.
    common_items : tuple of str
        Common item names (on the source scale) used in the linking criterion.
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
    method: LinkMethod
    symmetric: bool
    transformation: LinkTransformation
    converged: bool
    n_iter: int
    grad_norm: float
    common_items: tuple[str, ...]
    items: pd.DataFrame
    _source_group: str = field(repr=False)
    _target_group: str = field(repr=False)
    _factor_names: tuple[str, ...] = field(default=(), repr=False)
    _sensitivity: tuple[Sensitivity, ...] = field(default=(), repr=False, compare=False)
    """Derivatives of ``(A, B)`` with respect to the free parameters of the fits they come from
    (unidimensional links with standard errors; empty otherwise). See :data:`Sensitivity`."""
    _fits: tuple[FitResult, FitResult] | None = field(default=None, repr=False, compare=False)
    """``(source, target)`` fits of the link (``None`` for a hand-made ``LinkResult``)."""
    _n_links: int = field(default=1, repr=False)
    """Number of links composed by :func:`link_chain` (1 for :func:`link`)."""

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

    def inverse(self) -> LinkResult:
        r"""Return the link in the opposite direction, from the target scale to the source scale.

        :math:`\theta=A^{-1}\theta^*-B/A`, so :math:`(A',B')=(1/A,\,-B/A)`, with delta-method
        standard errors from the same derivatives (DESIGN.md §35). Unlike ``link(target, source)``,
        which minimizes the criterion in the other direction (a different estimate unless
        ``symmetric=True``), this is the exact inverse of this link. ``items`` are the target fit's
        items on the source scale. Unidimensional links from :func:`link` or :func:`link_chain`
        only.

        Returns
        -------
        LinkResult

        Raises
        ------
        SpecificationError
            For a multidimensional link or a ``LinkResult`` not made by :func:`link`.
        """
        if self._factor_names:
            raise SpecificationError("inverse() supports unidimensional links only.")
        if self._fits is None:
            raise SpecificationError("inverse() needs a LinkResult made by link() or link_chain().")
        a, b = float(self.A), float(self.B)
        deriv = np.array([[-1.0 / a**2, 0.0], [b / a**2, -1.0 / a]])
        sensitivity = tuple((f, fids, deriv @ jac) for f, fids, jac in self._sensitivity)
        vcov = None if self.vcov is None else deriv @ np.asarray(self.vcov) @ deriv.T
        source, target = self._fits
        tgt_est, _ = _extract_item_table(target, self._target_group)
        return replace(
            self,
            A=1.0 / a,
            B=-b / a,
            A_se=math.sqrt(max(float(vcov[0, 0]), 0.0)) if vcov is not None else math.nan,
            B_se=math.sqrt(max(float(vcov[1, 1]), 0.0)) if vcov is not None else math.nan,
            vcov=vcov,
            items=_transformed_items_table(target, tgt_est, set(), 1.0 / a, -b / a),
            common_items=(),
            _source_group=self._target_group,
            _target_group=self._source_group,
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
            "Transformed source items (target scale):",
            items_str,
        ]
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
        items_html = _frame_to_html_table(self.items, digits=4)
        return (
            f"{_HTML_STYLE}"
            '<div class="flexpyirt-result">'
            '<div class="flexpyirt-header">flexpyirt LinkResult</div>'
            f'<table class="flexpyirt-meta"><tbody>{meta_rows}</tbody></table>'
            "<h4>Linking constants (theta* = A * theta + B)</h4>"
            f"{const_html}"
            "<h4>Transformed source items (target scale)</h4>"
            f"{items_html}"
            "</div>"
        )


def link(
    source: FitResult,
    target: FitResult,
    *,
    items: Iterable[str] | Mapping[str, str] | None = None,
    method: LinkMethod = "stocking_lord",
    symmetric: bool = False,
    transformation: LinkTransformation = "diagonal",
    nodes: Any = None,
    weights: Any = None,
    source_group: str | None = None,
    target_group: str | None = None,
    tol: float = 1e-10,
    max_iter: int = 200,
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
    (DESIGN.md §16.5). No standard errors are reported when the optimizer did not converge.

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
    (VALIDATION.md V40). Bifactor and two-tier models are not supported.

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
    method : {"stocking_lord", "haebara"}, default "stocking_lord"
        Characteristic-curve linking criterion.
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
        Maximum number of Newton iterations.

    Returns
    -------
    LinkResult
        Estimated ``A``, ``B``, delta-method SEs (``A_se``, ``B_se``, ``vcov``), minimized
        ``criterion``, convergence diagnostics, transformed ``items`` table, and
        :meth:`LinkResult.transform_theta`.

    Raises
    ------
    PrecisionError
        If JAX is not configured for 64-bit floating point.
    SpecificationError
        If either input is not a :class:`FitResult`, the two models have different numbers of
        factors or use dimension reduction (bifactor, two-tier), a multiple-group fit is passed
        without selecting a group, no common items exist, common items have mismatched
        kernels/categories, an item uses a user-defined item model (DESIGN.md §20), or
        options/nodes/weights are invalid.
    """
    check_x64()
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
    if (
        isinstance(tol, bool)
        or not isinstance(tol, (int, float))
        or not (math.isfinite(tol) and tol > 0.0)
    ):
        raise SpecificationError(f"tol must be a positive finite number, got {tol!r}.")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise SpecificationError(f"max_iter must be a positive integer, got {max_iter!r}.")

    src_gname, src_gidx = _resolve_group(source, source_group, "source")
    tgt_gname, tgt_gidx = _resolve_group(target, target_group, "target")
    pairs = _resolve_common_items(source, target, items)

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

    tgt_nodes, tgt_weights, src_nodes, src_weights = _resolve_grids(
        source, src_gname, src_gidx, target, tgt_gname, tgt_gidx, nodes, weights
    )
    src_est, src_fid = _extract_item_table(source, src_gname)
    tgt_est, tgt_fid = _extract_item_table(target, tgt_gname)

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
                src_params=jnp.asarray(s_params, dtype=jnp.float64),
                tgt_params=jnp.asarray(t_params, dtype=jnp.float64),
                src_free_index=jnp.asarray(s_idx, dtype=jnp.int32),
                tgt_free_index=jnp.asarray(t_idx, dtype=jnp.int32),
            )
        )

    prob = LinkingProblem(
        families=tuple(families),
        tgt_nodes=jnp.asarray(tgt_nodes, dtype=jnp.float64),
        tgt_weights=jnp.asarray(tgt_weights, dtype=jnp.float64),
        src_nodes=jnp.asarray(src_nodes, dtype=jnp.float64),
        src_weights=jnp.asarray(src_weights, dtype=jnp.float64),
    )
    eta_s_j = jnp.asarray(eta_s, dtype=jnp.float64)
    eta_t_j = jnp.asarray(eta_t, dtype=jnp.float64)
    a_const: Any
    b_const: Any
    if n_factors == 1:
        ab0 = jnp.asarray(
            _mean_mean_start(pairs, common_kernels, src_est, tgt_est), dtype=jnp.float64
        )
        ab_hat_j, crit_j, grad_norm_j, n_iter_j, conv_j = _solve_linking(
            prob,
            eta_s_j,
            eta_t_j,
            ab0,
            method=method,
            symmetric=symmetric,
            tol=float(tol),
            max_iter=int(max_iter),
        )
        ab_hat = np.asarray(ab_hat_j, dtype=float)
        a_const, b_const = float(ab_hat[0]), float(ab_hat[1])
    else:
        c0 = jnp.asarray(
            _multidim_start(pairs, common_kernels, src_est, tgt_est, n_factors, transformation),
            dtype=jnp.float64,
        )
        ab_hat_j, crit_j, grad_norm_j, n_iter_j, conv_j = _solve_multidim_linking(
            prob,
            eta_s_j,
            eta_t_j,
            c0,
            method=method,
            symmetric=symmetric,
            transformation=transformation,
            tol=float(tol),
            max_iter=int(max_iter),
        )
        a_mat_j, beta_j, _ = unpack_transformation(ab_hat_j, n_factors, transformation)
        a_const = np.asarray(a_mat_j, dtype=float)
        b_const = np.asarray(beta_j, dtype=float)
    criterion = float(crit_j)
    grad_norm = float(grad_norm_j)
    n_iter = int(n_iter_j)
    converged = bool(conv_j)

    if not converged:
        warnings.warn(
            f"link({method!r}, symmetric={symmetric}) did not converge in {n_iter} iterations "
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
    if converged and has_free and have_src_cov and have_tgt_cov:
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
            jnp.asarray(source.vcov[np.ix_(src_fids, tgt_fids)], dtype=jnp.float64)
            if same_fit and src_fids and tgt_fids and source.vcov is not None
            else None
        )
        if n_factors == 1:
            cov_j, valid_j = _linking_vcov(
                ab_hat_j,
                eta_s_j,
                eta_t_j,
                jnp.asarray(vcov_s, dtype=jnp.float64),
                jnp.asarray(vcov_t, dtype=jnp.float64),
                prob,
                method=method,
                symmetric=symmetric,
                vcov_st=vcov_st,
            )
            if bool(valid_j):
                vcov_out = np.asarray(cov_j, dtype=float)
                a_se = math.sqrt(max(float(vcov_out[0, 0]), 0.0))
                b_se = math.sqrt(max(float(vcov_out[1, 1]), 0.0))
                j_s, j_t, _ = _linking_jacobians(
                    ab_hat_j, eta_s_j, eta_t_j, prob, method=method, symmetric=symmetric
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
                jnp.asarray(vcov_s, dtype=jnp.float64),
                jnp.asarray(vcov_t, dtype=jnp.float64),
                prob,
                method=method,
                symmetric=symmetric,
                transformation=transformation,
                vcov_st=vcov_st,
            )
            if bool(valid_j):
                vcov_out = np.asarray(cov_j, dtype=float)
                ses = np.sqrt(np.clip(np.diag(vcov_out), 0.0, None))
                a_se = ses[: n_factors * n_factors].reshape(n_factors, n_factors)
                b_se = ses[n_factors * n_factors :]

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
        _factor_names=source._model.factor_names if n_factors > 1 else (),
        _sensitivity=sensitivity,
        _fits=(source, target),
    )


def _compose(ab: Array) -> Array:
    r"""Compose links :math:`\theta_{k+1}=A_k\theta_k+B_k` (rows of ``ab``) into one ``(A, B)``."""

    def step(carry: Array, row: Array) -> tuple[Array, None]:
        return jnp.stack([row[0] * carry[0], row[0] * carry[1] + row[1]]), None

    out, _ = jax.lax.scan(step, jnp.array([1.0, 0.0], dtype=ab.dtype), ab)
    return out


def link_chain(links: Iterable[LinkResult]) -> LinkResult:
    r"""Compose consecutive links into one: the chain (indirect) linking of several forms.

    With links :math:`\theta_{k+1}=A_k\theta_k+B_k` from form :math:`k` to form :math:`k+1`
    (each the result of ``link(fit_k, fit_{k+1})``), the chain from the first form to the last is

    .. math::
        A=\prod_kA_k,\qquad B=A_K(\cdots(A_2B_1+B_2)\cdots)+B_K

    (Kolen & Brennan, 2014, §6.4; Battauz, 2013). Standard errors are by the delta method over
    the item parameters of every form: each link's constants depend on the common-item
    parameters of its two fits (Ogasawara, 2001), and a form in the middle of the chain enters
    two links, so the links are correlated through its covariance matrix. The derivatives are
    collected per fit and combined with each fit's ``vcov``; distinct fits are independent
    calibrations (DESIGN.md §35). This matches ``equateIRT::chainec()``.

    The result is a :class:`LinkResult` from the first link's source to the last link's target,
    usable wherever a link is (``irt_equate(first_fit, last_fit, link=chain)``,
    :meth:`LinkResult.transform_theta`). Its ``items`` are the first form's items on the last
    form's scale; ``criterion`` is NaN, ``converged`` is ``True`` only if every link converged,
    ``n_iter`` is the total and ``grad_norm`` the largest.

    Parameters
    ----------
    links : iterable of LinkResult
        Two or more unidimensional links from :func:`link`, in order: the target fit and group of
        each link must be the source fit and group of the next.

    Returns
    -------
    LinkResult

    Raises
    ------
    SpecificationError
        Fewer than two links, a link that is not a unidimensional result of :func:`link`, or
        links that do not connect.
    """
    chain = list(links)
    if len(chain) < 2:
        raise SpecificationError("link_chain() needs at least two links.")
    for k, lk in enumerate(chain):
        if not isinstance(lk, LinkResult):
            raise SpecificationError(f"links[{k}] must be a LinkResult, got {type(lk).__name__}.")
        if lk._factor_names:
            raise SpecificationError("link_chain() supports unidimensional links only.")
        if lk._fits is None:
            raise SpecificationError(f"links[{k}] is not a result of link().")
    for k in range(len(chain) - 1):
        here, nxt = chain[k], chain[k + 1]
        assert here._fits is not None and nxt._fits is not None
        if here._fits[1] is not nxt._fits[0] or here._target_group != nxt._source_group:
            raise SpecificationError(
                f"links[{k}] and links[{k + 1}] do not connect: the target of a link must be the "
                "source of the next (the same FitResult and group)."
            )
    ab = jnp.asarray([[float(lk.A), float(lk.B)] for lk in chain], dtype=jnp.float64)
    composed = np.asarray(_compose(ab), dtype=float)
    deriv = np.asarray(jax.jacobian(_compose)(ab), dtype=float)  # (2, K, 2)
    sensitivity: tuple[Sensitivity, ...] = ()
    vcov: np.ndarray | None = None
    if all(lk._sensitivity for lk in chain):
        sensitivity = tuple(
            (fit_res, fids, deriv[:, k, :] @ jac)
            for k, lk in enumerate(chain)
            for fit_res, fids, jac in lk._sensitivity
        )
        vcov = delta_vcov(sensitivity, 2)
        if vcov is None:
            sensitivity = ()
    a_se = math.sqrt(max(float(vcov[0, 0]), 0.0)) if vcov is not None else math.nan
    b_se = math.sqrt(max(float(vcov[1, 1]), 0.0)) if vcov is not None else math.nan
    first, last = chain[0], chain[-1]
    assert first._fits is not None and last._fits is not None
    source = first._fits[0]
    src_est, _ = _extract_item_table(source, first._source_group)
    items_df = _transformed_items_table(
        source, src_est, set(first.common_items), composed[0], composed[1]
    )
    return LinkResult(
        A=float(composed[0]),
        B=float(composed[1]),
        A_se=a_se,
        B_se=b_se,
        vcov=vcov,
        criterion=math.nan,
        method=first.method,
        symmetric=first.symmetric,
        transformation="diagonal",
        converged=all(lk.converged for lk in chain),
        n_iter=sum(lk.n_iter for lk in chain),
        grad_norm=max(lk.grad_norm for lk in chain),
        common_items=first.common_items,
        items=items_df,
        _source_group=first._source_group,
        _target_group=last._target_group,
        _sensitivity=sensitivity,
        _fits=(source, last._fits[1]),
        _n_links=sum(lk._n_links for lk in chain),
    )
