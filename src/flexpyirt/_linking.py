"""Pure JAX core for differentiable IRT scale linking (DESIGN.md §16.5).

All functions here operate on static-shape pytrees (:class:`LinkingFamily`,
:class:`LinkingProblem`) and JAX arrays only; no strings, DataFrames, or Python-level validation.
Category characteristic curves come directly from each :class:`~flexpyirt.items.ItemKernel`, and
all derivatives (for Newton optimization and Ogasawara delta-method SEs) come from JAX automatic
differentiation.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from flexpyirt._core import _expand
from flexpyirt.errors import SpecificationError
from flexpyirt.items import (
    DichotomousKernel,
    FourPLKernel,
    GPCMKernel,
    GradedKernel,
    ItemKernel,
    NominalKernel,
)

__all__ = [
    "LinkLoss",
    "LinkMethod",
    "LinkTransformation",
    "LinkingFamily",
    "LinkingProblem",
    "MultidimMultipleLinkingProblem",
    "MultipleLinkMethod",
    "MultipleLinkingProblem",
    "PairLinkMethod",
    "compose_constants",
    "inverse_constants",
    "likelihood_linking_criterion",
    "likelihood_linking_jacobian",
    "likelihood_linking_parameters",
    "linking_constants",
    "linking_criterion",
    "linking_jacobians",
    "linking_loss",
    "linking_vcov",
    "moment_constants",
    "multidim_linking_criterion",
    "multidim_linking_jacobians",
    "multidim_linking_vcov",
    "multidim_multiple_constants",
    "multidim_multiple_linking_criterion",
    "multidim_multiple_linking_jacobian",
    "multidim_multiple_transformations",
    "multiple_constants",
    "multiple_item_params",
    "multiple_linking_criterion",
    "multiple_linking_jacobian",
    "n_transformation_params",
    "newton_minimize",
    "precision_weighted_constants",
    "precision_weighted_item_constants",
    "precision_weighted_item_covariances",
    "precision_weighted_mask",
    "precision_weighted_n_locations",
    "proportional_fit",
    "solve_likelihood_linking",
    "solve_linking",
    "solve_multidim_linking",
    "solve_multidim_multiple_linking",
    "solve_multiple_linking",
    "transform_kernel_params",
    "transform_multidim_kernel_params",
    "unpack_transformation",
]

LinkMethod = Literal["haebara", "stocking_lord"]
PairLinkMethod = Literal["haebara", "stocking_lord", "precision_weighted"]
LinkLoss = Literal["squared", "power", "pseudo_huber"]
LinkTransformation = Literal["diagonal", "orthogonal", "oblique"]
MultipleLinkMethod = Literal[
    "haebara",
    "stocking_lord",
    "mean_mean",
    "mean_geometric_mean",
    "likelihood",
    "independent_likelihood",
    "joint_haebara",
]

_N_HALVINGS = 40
"""Number of backtracking step sizes ``2^-k`` evaluated in parallel during 2-D Newton."""
_MAX_STEP = 1.0
"""Cap on the Euclidean norm of a single Newton step to prevent jumping to flat plateaus."""


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class LinkingFamily:
    r"""Common items sharing one unidimensional :class:`ItemKernel` (Core pytree).

    Attributes
    ----------
    kernel : ItemKernel
        Static unidimensional item kernel shared by all items in this family.
    src_params : Array, shape (J_f, P_f)
        Source-scale item parameter values (used directly for fixed entries).
    tgt_params : Array, shape (J_f, P_f)
        Target-scale item parameter values (used directly for fixed entries).
    src_free_index : Array, shape (J_f, P_f)
        Int32 index into the source common free-parameter vector ``eta_s`` (``-1`` if fixed).
    tgt_free_index : Array, shape (J_f, P_f)
        Int32 index into the target common free-parameter vector ``eta_t`` (``-1`` if fixed).
    item_weights : Array, shape (J_f,), optional
        Weights :math:`\omega_j\ge0` of the items in the Haebara criterion (``None``: 1 each).
    """

    kernel: ItemKernel = field(metadata={"static": True})
    src_params: Array
    tgt_params: Array
    src_free_index: Array
    tgt_free_index: Array
    item_weights: Array | None = None


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class LinkingProblem:
    r"""Static-shape pytree describing a two-scale characteristic-curve linking problem.

    Attributes
    ----------
    families : tuple of LinkingFamily
        Common items grouped by :class:`ItemKernel` (static length/kernels).
    tgt_nodes : Array, shape (Q_t,)
        Target-scale quadrature nodes :math:`\theta_q^{(t)}`. For multidimensional linking
        (DESIGN.md §19) both node arrays have shape ``(Q, D)``.
    tgt_weights : Array, shape (Q_t,)
        Target-scale quadrature weights :math:`w_q^{(t)}` (non-negative, summing to 1).
    src_nodes : Array, shape (Q_s,)
        Source-scale quadrature nodes :math:`\theta_q^{(s)}` (used when ``symmetric=True``).
    src_weights : Array, shape (Q_s,)
        Source-scale quadrature weights :math:`w_q^{(s)}` (used when ``symmetric=True``).
    """

    families: tuple[LinkingFamily, ...]
    tgt_nodes: Array
    tgt_weights: Array
    src_nodes: Array
    src_weights: Array


def transform_kernel_params(
    kernel: ItemKernel,
    params: Array,
    a_const: Array,
    b_const: Array,
) -> Array:
    r"""Transform unidimensional slope–intercept item parameters under :math:`\theta^*=A\theta+B`.

    Substituting :math:`\theta=(\theta^*-B)/A` (:math:`A>0`) leaves category response
    probabilities invariant, :math:`P(y=k\mid\theta^*;\xi^*)=P(y=k\mid\theta;\xi)` (Kolen &
    Brennan, 2014; DESIGN.md §16.5):

    - :class:`~flexpyirt.items.DichotomousKernel` (2PL/Rasch):
      :math:`a^*=a/A`, :math:`d^*=d-aB/A`.
    - :class:`~flexpyirt.items.FourPLKernel` (3PL/4PL):
      :math:`a^*=a/A`, :math:`d^*=d-aB/A`, asymptotes :math:`g^*=g`, :math:`u^*=u` unchanged.
    - :class:`~flexpyirt.items.GradedKernel` (GRM):
      :math:`a^*=a/A`, :math:`d_k^*=d_k-aB/A` for :math:`k=1,\dots,K-1` (preserving
      :math:`d_1>\dots>d_{K-1}`).
    - :class:`~flexpyirt.items.GPCMKernel` (GPCM/PCM):
      :math:`a^*=a/A`, :math:`d_k^*=d_k-k\,aB/A` for :math:`k=1,\dots,K-1` (with :math:`d_0=0`),
      preserving :math:`k\,a^*\theta^*+d_k^*=k\,a\theta+d_k` and step difficulties
      :math:`b_k^*=A\,b_k+B`.
    - :class:`~flexpyirt.items.NominalKernel` (nominal response model): :math:`a^*=a/A`, scoring
      coefficients :math:`\mathrm{ak}_k^*=\mathrm{ak}_k` unchanged (:math:`k=1,\dots,K-2`), and
      :math:`d_k^*=d_k-\mathrm{ak}_k\,aB/A` for :math:`k=1,\dots,K-1` (with
      :math:`\mathrm{ak}_{K-1}=K-1`, :math:`d_0=0`), preserving
      :math:`\mathrm{ak}_k a^*\theta^*+d_k^*=\mathrm{ak}_k a\theta+d_k`.

    Parameters
    ----------
    kernel : ItemKernel
        Unidimensional item kernel (``kernel.n_factors == 1``).
    params : Array, shape (P,)
        Item parameters on the source scale in ``kernel.param_names`` order.
    a_const, b_const : Array, scalar
        Linear transformation constants :math:`(A, B)` with :math:`A > 0`.

    Returns
    -------
    Array, shape (P,)
        Transformed item parameters on the target scale.
    """
    a_new = params[0] / a_const
    shift = a_new * b_const  # a * B / A
    if isinstance(kernel, DichotomousKernel):
        return jnp.array([a_new, params[1] - shift], dtype=params.dtype)
    if isinstance(kernel, FourPLKernel):
        return jnp.array([a_new, params[1] - shift, params[2], params[3]], dtype=params.dtype)
    if isinstance(kernel, GradedKernel):
        return jnp.concatenate([a_new[None], params[1:] - shift])
    if isinstance(kernel, GPCMKernel):
        ks = jnp.arange(1, kernel.n_categories, dtype=params.dtype)
        return jnp.concatenate([a_new[None], params[1:] - ks * shift])
    if isinstance(kernel, NominalKernel):
        n_free_scoring = kernel.n_categories - 2
        scoring = jnp.concatenate(
            [
                params[1 : 1 + n_free_scoring],
                jnp.array([float(kernel.n_categories - 1)], dtype=params.dtype),
            ]
        )
        return jnp.concatenate(
            [
                a_new[None],
                params[1 : 1 + n_free_scoring],
                params[1 + n_free_scoring :] - scoring * shift,
            ]
        )
    raise SpecificationError(
        f"Scale parameter transformation is not implemented for kernel {type(kernel).__name__}."
    )


def _family_probs(kernel: ItemKernel, xi: Array, nodes: Array) -> Array:
    """Return ``(J_f, Q, K_f)`` category probabilities for one family on ``(Q, D)`` ``nodes``."""
    return jax.vmap(lambda p: jnp.exp(kernel.log_prob(nodes, p)))(xi)


def linking_loss(diff: Array, loss: LinkLoss, loss_params: Array | None) -> Array:
    r"""Elementwise loss :math:`\rho(d)` of a category-curve difference (DESIGN.md §47.2).

    - ``"squared"``: :math:`\rho(d)=d^2` (Haebara, 1980).
    - ``"power"``: :math:`\rho(d)=(d^2+\varepsilon)^{p/2}`, the smooth form of :math:`|d|^p`
      (He, Cui & Osterlind, 2015; Robitzsch, 2020), with ``loss_params = [p, eps]``.
    - ``"pseudo_huber"``: :math:`\rho(d)=2\delta^2\big(\sqrt{1+(d/\delta)^2}-1\big)
      =2d^2/\big(\sqrt{1+(d/\delta)^2}+1\big)` (Huber, 1964; Charbonnier et al., 1997), with
      ``loss_params = [delta, 0]``. The second form has no cancellation, and
      :math:`\rho(d)\to d^2` as :math:`\delta\to\infty`.

    Parameters
    ----------
    diff : Array
        Differences :math:`d`.
    loss : {"squared", "power", "pseudo_huber"}
        Static loss selector.
    loss_params : Array, shape (2,), or None
        Traced loss parameters (ignored for ``"squared"``).

    Returns
    -------
    Array
        :math:`\rho(d)`, the shape of ``diff``.
    """
    if loss == "squared":
        return diff**2
    if loss_params is None:
        raise SpecificationError(f"loss={loss!r} needs loss parameters.")
    if loss == "power":
        power, smoothing = loss_params[0], loss_params[1]
        return (diff**2 + smoothing) ** (0.5 * power)
    if loss == "pseudo_huber":
        scale = loss_params[0]
        return 2.0 * diff**2 / (jnp.sqrt(1.0 + (diff / scale) ** 2) + 1.0)
    raise SpecificationError(f"Unknown loss={loss!r}.")


def _haebara_direction(
    families: tuple[LinkingFamily, ...],
    xi_fixed_list: tuple[Array, ...],
    xi_moved_list: tuple[Array, ...],
    nodes: Array,
    moved_nodes: Array,
    weights: Array,
    loss: LinkLoss = "squared",
    loss_params: Array | None = None,
) -> Array:
    r"""Single-direction Haebara category-curve criterion summed over families.

    .. math::
        \sum_{q=1}^{Q} w_q \sum_{j\in\mathcal{C}} \omega_j \sum_{k=0}^{K_j-1}
        \rho\Big(P_{jk}^{\text{fixed}}(\theta_q) - P_{jk}^{\text{moved}}(\tilde\theta_q)\Big),

    with :math:`\rho(d)=d^2` unless a robust ``loss`` is given (:func:`linking_loss`; DESIGN.md
    §47) and :math:`\omega_j=1` unless the families carry ``item_weights``.
    """
    total_q = jnp.zeros_like(weights)
    for fam, xi_fixed, xi_moved in zip(families, xi_fixed_list, xi_moved_list, strict=True):
        p_fixed = _family_probs(fam.kernel, xi_fixed, nodes)
        p_moved = _family_probs(fam.kernel, xi_moved, moved_nodes)
        rho = linking_loss(p_fixed - p_moved, loss, loss_params)  # (J_f, Q, K)
        if fam.item_weights is not None:
            rho = fam.item_weights[:, None, None] * rho
        total_q = total_q + jnp.sum(rho, axis=(0, 2))
    return jnp.sum(weights * total_q)


def _stocking_lord_direction(
    families: tuple[LinkingFamily, ...],
    xi_fixed_list: tuple[Array, ...],
    xi_moved_list: tuple[Array, ...],
    nodes: Array,
    moved_nodes: Array,
    weights: Array,
) -> Array:
    r"""Single-direction Stocking–Lord squared TCC difference summed over families.

    .. math::
        \sum_{q=1}^{Q} w_q \left(
            \sum_{j\in\mathcal{C}} E_j^{\text{fixed}}(\theta_q)
            - \sum_{j\in\mathcal{C}} E_j^{\text{moved}}(\tilde\theta_q)
        \right)^2,\qquad
        E_j(\theta) = \sum_{k=0}^{K_j-1} k\,P_{jk}(\theta).
    """
    tcc_fixed = jnp.zeros_like(weights)
    tcc_moved = jnp.zeros_like(weights)
    for fam, xi_fixed, xi_moved in zip(families, xi_fixed_list, xi_moved_list, strict=True):
        cats = jnp.arange(fam.kernel.n_categories, dtype=weights.dtype)
        p_fixed = _family_probs(fam.kernel, xi_fixed, nodes)
        p_moved = _family_probs(fam.kernel, xi_moved, moved_nodes)
        tcc_fixed = tcc_fixed + jnp.sum(p_fixed * cats[None, None, :], axis=(0, 2))
        tcc_moved = tcc_moved + jnp.sum(p_moved * cats[None, None, :], axis=(0, 2))
    return jnp.sum(weights * (tcc_fixed - tcc_moved) ** 2)


def linking_criterion(
    ab: Array,
    eta_s: Array,
    eta_t: Array,
    prob: LinkingProblem,
    *,
    method: LinkMethod,
    symmetric: bool,
    loss: LinkLoss = "squared",
    loss_params: Array | None = None,
) -> Array:
    r"""Evaluate the Haebara or Stocking–Lord linking criterion at :math:`(A, B)`.

    For linear scale transformation :math:`\theta^* = A\theta + B` (:math:`A > 0`), the
    transformed source curve at :math:`\theta^*` equals the source curve at
    :math:`(\theta^*-B)/A`, and the target curve transformed to the source scale at :math:`\theta`
    equals the target curve at :math:`A\theta+B`:

    - **Haebara** (Haebara, 1980; polytomous form Kim & Lee, 2006):

      .. math::
          H_{\mathrm{fwd}}(A, B) = \sum_{q=1}^{Q_t} w_q^{(t)} \sum_{j\in\mathcal{C}}
              \sum_{k=0}^{K_j-1}\Big(
                  P_{jk}^{\mathrm{tgt}}(\theta_q^{(t)})
                  - P_{jk}^{\mathrm{src}}\big((\theta_q^{(t)}-B)/A\big)
              \Big)^2.

    - **Stocking–Lord** (Stocking & Lord, 1983; polytomous form Kim & Lee, 2006):

      .. math::
          \mathrm{SL}_{\mathrm{fwd}}(A, B) = \sum_{q=1}^{Q_t} w_q^{(t)} \Big(
              \mathrm{TCC}^{\mathrm{tgt}}(\theta_q^{(t)})
              - \mathrm{TCC}^{\mathrm{src}}\big((\theta_q^{(t)}-B)/A\big)
          \Big)^2,

      where
      :math:`\mathrm{TCC}(\theta) = \sum_{j\in\mathcal{C}}\sum_{k=0}^{K_j-1} k\,P_{jk}(\theta)`.

    - **Symmetric variants** (``symmetric=True``; Kim & Lee, 2006): add the reverse-direction
      criterion evaluated on ``prob.src_nodes`` with weights ``prob.src_weights`` comparing source
      curves at :math:`\theta_q^{(s)}` against target curves at :math:`A\theta_q^{(s)} + B`.

    - **Robust Haebara** (``loss`` other than ``"squared"``; DESIGN.md §47): each squared
      category-curve difference becomes :math:`\rho(d)` of :func:`linking_loss`, in both
      directions. Only ``method="haebara"`` takes a robust loss.

    Returns ``NaN`` when :math:`A \le 0` (double-``where`` guarded so derivatives at :math:`A > 0`
    are finite and NaN-free).

    Parameters
    ----------
    ab : Array, shape (2,)
        Linking constants ``[A, B]``.
    eta_s, eta_t : Array
        Common-item free parameter vectors for source and target.
    prob : LinkingProblem
        Static-shape linking problem pytree.
    method : {"haebara", "stocking_lord"}
        Static criterion selector.
    symmetric : bool
        Static flag for the symmetric criterion.
    loss : {"squared", "power", "pseudo_huber"}, default "squared"
        Static loss of the Haebara criterion (:func:`linking_loss`).
    loss_params : Array, shape (2,), optional
        Traced loss parameters (``[p, eps]`` or ``[delta, 0]``).

    Returns
    -------
    Array, scalar
        Criterion value (non-negative when :math:`A > 0`, ``NaN`` otherwise).
    """
    if loss != "squared" and method != "haebara":
        raise SpecificationError(f"loss={loss!r} needs method='haebara'.")
    a_const, b_const = ab[0], ab[1]
    valid = a_const > 0.0
    safe_a = jnp.where(valid, a_const, 1.0)

    xi_s_list = tuple(_expand(eta_s, fam.src_params, fam.src_free_index) for fam in prob.families)
    xi_t_list = tuple(_expand(eta_t, fam.tgt_params, fam.tgt_free_index) for fam in prob.families)

    dir_fn: Callable[..., Array] = (
        functools.partial(_haebara_direction, loss=loss, loss_params=loss_params)
        if method == "haebara"
        else _stocking_lord_direction
    )

    fwd_nodes = (prob.tgt_nodes - b_const) / safe_a
    val = dir_fn(
        prob.families,
        xi_t_list,
        xi_s_list,
        prob.tgt_nodes[:, None],
        fwd_nodes[:, None],
        prob.tgt_weights,
    )
    if symmetric:
        bwd_nodes = safe_a * prob.src_nodes + b_const
        val = val + dir_fn(
            prob.families,
            xi_s_list,
            xi_t_list,
            prob.src_nodes[:, None],
            bwd_nodes[:, None],
            prob.src_weights,
        )
    return jnp.where(valid, val, jnp.nan)


def solve_linking(
    prob: LinkingProblem,
    eta_s: Array,
    eta_t: Array,
    ab0: Array,
    *,
    method: LinkMethod,
    symmetric: bool,
    tol: float | Array = 1e-10,
    max_iter: int | Array = 200,
    loss: LinkLoss = "squared",
    loss_params: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array]:
    r"""Minimize :func:`linking_criterion` over :math:`A > 0, B \in \mathbb{R}` via Newton.

    Uses ``jax.grad`` and ``jax.hessian`` inside ``lax.while_loop`` with shape-static arrays
    (mirroring :mod:`flexpyirt._newton` and :mod:`flexpyirt._scoring`; DESIGN.md §16.5):

    - If the :math:`2\times 2` Hessian is positive definite, takes the exact Newton step
      :math:`\delta = -H^{-1}g`; otherwise adds Levenberg–Marquardt damping
      :math:`(H + \lambda I)^{-1}g` (falling back to :math:`-g` if still not a finite descent
      direction). The step's Euclidean norm is capped at ``_MAX_STEP = 1`` so that a poor start
      cannot jump onto a flat plateau of the criterion (where curves no longer overlap).
    - Evaluates 40 step sizes :math:`2^{-k}` in parallel with ``vmap``, projecting any candidate
      with :math:`A \le 0` halfway to the boundary (:math:`A/2`), and takes the largest step that
      does not increase the criterion (monotone descent).
    - Near the optimum where objective decrease hits float64 rounding, accepts a full interior
      Newton polish step when it reduces :math:`\|g\|_\infty` by more than half within 1-ULP
      objective noise.

    Parameters
    ----------
    prob : LinkingProblem
        Static-shape linking problem pytree.
    eta_s, eta_t : Array
        Common-item free parameter vectors for source and target.
    ab0 : Array, shape (2,)
        Initial ``[A, B]`` with ``A > 0``.
    method : {"haebara", "stocking_lord"}
        Static criterion selector.
    symmetric : bool
        Static flag for the symmetric criterion.
    tol : float or Array, default 1e-10
        Absolute convergence tolerance on :math:`\|\nabla F(A, B)\|_\infty`. It is not rescaled:
        :math:`F` uses weights summing to 1 and grows with the number of common items and (for
        Stocking–Lord) the squared score range, so the default is near float64 resolution for
        typical tests; loosen it for very long anchor sets if the solver reports
        non-convergence with a tiny gradient. Non-convergence (including a step that no longer
        decreases :math:`F`) is reported as ``converged = False``.
    max_iter : int or Array, default 200
        Maximum number of Newton iterations.
    loss, loss_params
        Loss of the Haebara criterion and its traced parameters (:func:`linking_criterion`).

    Returns
    -------
    ab : Array, shape (2,)
        Estimated ``[A, B]``.
    criterion : Array, scalar
        Criterion value at ``ab``.
    grad_norm : Array, scalar
        :math:`\|\nabla F(A, B)\|_\infty` at ``ab``.
    n_iter : Array, scalar int32
        Number of Newton iterations taken.
    converged : Array, scalar bool
        Whether ``grad_norm <= tol`` with finite criterion and gradient.
    """
    dtype = ab0.dtype
    tol_arr = jnp.asarray(tol, dtype=dtype)
    max_iter_arr = jnp.asarray(max_iter, dtype=jnp.int32)
    steps = 0.5 ** jnp.arange(_N_HALVINGS, dtype=dtype)
    eye2 = jnp.eye(2, dtype=dtype)

    def obj(ab: Array) -> Array:
        return linking_criterion(
            ab,
            eta_s,
            eta_t,
            prob,
            method=method,
            symmetric=symmetric,
            loss=loss,
            loss_params=loss_params,
        )

    grad_fn = jax.grad(obj)
    hess_fn = jax.hessian(obj)

    v0 = obj(ab0)
    g0 = grad_fn(ab0)
    g0_inf = jnp.max(jnp.abs(g0))
    done0 = (~jnp.isfinite(v0)) | (~jnp.all(jnp.isfinite(g0))) | (g0_inf <= tol_arr)

    def cond(state: tuple[Array, Array, Array, Array, Array]) -> Array:
        _, _, _, it, done = state
        return (~done) & (it < max_iter_arr)

    def body(
        state: tuple[Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array]:
        x, v, g, it, _ = state
        g_inf = jnp.max(jnp.abs(g))
        h = hess_fn(x)
        h = 0.5 * (h + h.T)
        h_finite = jnp.all(jnp.isfinite(h))
        eigs = jnp.linalg.eigvalsh(jnp.where(h_finite, h, eye2))
        is_pd = h_finite & (eigs[0] > 1e-12)
        lam = jnp.where(is_pd, 0.0, jnp.maximum(0.0, -eigs[0]) + 1e-2)
        h_reg = jnp.where(h_finite, h + lam * eye2, eye2)
        d_newton = -jnp.linalg.solve(h_reg, g)
        is_descent = jnp.all(jnp.isfinite(d_newton)) & (jnp.dot(g, d_newton) < 0.0)
        neg_g = jnp.where(jnp.all(jnp.isfinite(g)), -g, jnp.zeros_like(g))
        direction = jnp.where(is_descent, d_newton, neg_g)
        dir_norm = jnp.linalg.norm(direction)
        direction = jnp.where(
            dir_norm > _MAX_STEP,
            direction * (_MAX_STEP / jnp.where(dir_norm > 0.0, dir_norm, 1.0)),
            direction,
        )

        raw = x[None, :] + steps[:, None] * direction[None, :]
        a_cand = jnp.where(raw[:, 0] <= 0.0, 0.5 * x[0], raw[:, 0])
        cands = raw.at[:, 0].set(a_cand)
        vals = jax.vmap(obj)(cands)
        inside = cands[:, 0] > 0.0
        ok = inside & jnp.isfinite(vals) & (vals <= v)
        any_ok = jnp.any(ok)
        best = cands[jnp.argmax(ok)]

        polish_x = cands[0]
        polish_val = vals[0]
        polish_g_inf = jnp.max(jnp.abs(grad_fn(polish_x)))
        polish_ok = (
            (~ok[0])
            & is_pd
            & inside[0]
            & jnp.isfinite(polish_val)
            & (polish_val <= v + 1e-14 * (1.0 + jnp.abs(v)))
            & (polish_g_inf < 0.5 * g_inf)
        )
        moved = polish_ok | any_ok
        x_next = jnp.where(polish_ok, polish_x, jnp.where(any_ok, best, x))
        actually_moved = moved & (jnp.max(jnp.abs(x_next - x)) > 0.0)
        v_next = obj(x_next)
        g_next = grad_fn(x_next)
        g_next_inf = jnp.max(jnp.abs(g_next))
        done = (
            (~jnp.isfinite(v_next))
            | (~jnp.all(jnp.isfinite(g_next)))
            | (g_next_inf <= tol_arr)
            | (~actually_moved)
        )
        return x_next, v_next, g_next, it + jnp.int32(1), done

    init = (ab0, v0, g0, jnp.int32(0), done0)
    x_fin, v_fin, g_fin, it_fin, _ = jax.lax.while_loop(cond, body, init)
    grad_norm = jnp.max(jnp.abs(g_fin))
    converged = jnp.isfinite(v_fin) & jnp.all(jnp.isfinite(g_fin)) & (grad_norm <= tol_arr)
    return x_fin, v_fin, grad_norm, it_fin, converged


def linking_jacobians(
    ab_hat: Array,
    eta_s: Array,
    eta_t: Array,
    prob: LinkingProblem,
    *,
    method: LinkMethod,
    symmetric: bool,
    loss: LinkLoss = "squared",
    loss_params: Array | None = None,
) -> tuple[Array, Array, Array]:
    r"""Jacobians of :math:`(\hat A,\hat B)` with respect to the common-item parameters.

    By the implicit function theorem at :math:`\nabla_cF(\hat c,\hat\eta_s,\hat\eta_t)=0`
    (Ogasawara, 2001),

    .. math::
        J_s=\frac{\partial\hat c}{\partial\eta_s^\top}=-H_{cc}^{-1}H_{c,\eta_s},\qquad
        J_t=\frac{\partial\hat c}{\partial\eta_t^\top}=-H_{cc}^{-1}H_{c,\eta_t},

    with :math:`H_{cc}` from ``jax.jacfwd`` and :math:`H_{c,\eta}` from ``jax.jacrev``.

    Returns
    -------
    j_s, j_t : Array, shapes (2, m_s), (2, m_t)
    is_pd : Array, scalar bool
        ``True`` iff :math:`H_{cc}` is finite and positive definite (otherwise the Jacobians use
        the identity in its place and are meaningless).
    """
    dtype = ab_hat.dtype
    eye2 = jnp.eye(2, dtype=dtype)

    def grad_c(ab: Array, es: Array, et: Array) -> Array:
        g: Array = jax.grad(
            lambda x: linking_criterion(
                x,
                es,
                et,
                prob,
                method=method,
                symmetric=symmetric,
                loss=loss,
                loss_params=loss_params,
            )
        )(ab)
        return g

    h_cc = jax.jacfwd(grad_c, argnums=0)(ab_hat, eta_s, eta_t)
    h_cc = 0.5 * (h_cc + h_cc.T)
    h_finite = jnp.all(jnp.isfinite(h_cc))
    eigs = jnp.linalg.eigvalsh(jnp.where(h_finite, h_cc, eye2))
    is_pd = h_finite & (eigs[0] > 1e-14)
    safe_h = jnp.where(is_pd, h_cc, eye2)

    h_cs = jax.jacrev(grad_c, argnums=1)(ab_hat, eta_s, eta_t)
    h_ct = jax.jacrev(grad_c, argnums=2)(ab_hat, eta_s, eta_t)
    j_s = -jnp.linalg.solve(safe_h, h_cs)
    j_t = -jnp.linalg.solve(safe_h, h_ct)
    return j_s, j_t, is_pd


def linking_vcov(
    ab_hat: Array,
    eta_s: Array,
    eta_t: Array,
    vcov_s: Array,
    vcov_t: Array,
    prob: LinkingProblem,
    *,
    method: LinkMethod,
    symmetric: bool,
    vcov_st: Array | None = None,
    loss: LinkLoss = "squared",
    loss_params: Array | None = None,
) -> tuple[Array, Array]:
    r"""Asymptotic covariance of :math:`(\hat A, \hat B)` by the delta method (Ogasawara, 2001).

    At the stationary point :math:`g(\hat c, \hat\eta_s, \hat\eta_t) = \nabla_c F = 0` with
    :math:`c = (A, B)`, the implicit function theorem gives the Jacobians

    .. math::
        J_s = \frac{\partial \hat c}{\partial \eta_s^\top} = -H_{cc}^{-1} H_{c,\eta_s},
        \qquad
        J_t = \frac{\partial \hat c}{\partial \eta_t^\top} = -H_{cc}^{-1} H_{c,\eta_t},

    where :math:`H_{cc} = \partial^2 F/\partial c\,\partial c^\top` (``jax.jacfwd``) and
    :math:`H_{c,\eta_s}, H_{c,\eta_t}` (``jax.jacrev``) are computed via JAX autodiff. With
    common-item free-parameter covariances :math:`\Sigma_s, \Sigma_t` and cross-covariance
    :math:`\Sigma_{st} = \operatorname{Cov}(\hat\eta_s, \hat\eta_t)`,

    .. math::
        \operatorname{Cov}(\hat A, \hat B) = J_s \Sigma_s J_s^\top + J_t \Sigma_t J_t^\top
            + J_s \Sigma_{st} J_t^\top + J_t \Sigma_{st}^\top J_s^\top,

    where :math:`\Sigma_{st} = 0` for two independently calibrated forms (the default) and is the
    corresponding block of the joint covariance when both scales come from one (multiple-group)
    calibration, so that shared free parameters (``free_id`` equality constraints) are counted
    consistently.

    The quadrature weights are held fixed. When they are estimates (fitted latent mean/variance or
    empirical-histogram weights) this is exact to first order under a correctly specified model:
    :math:`\partial g / \partial w_q` is a weighted sum of curve residuals times curve
    derivatives, the residuals vanish at the population solution, so :math:`H_{c,w} = 0` there.
    Under item parameter drift / DIF (non-zero population residuals) the weights' sampling
    variability is ignored.

    The result is meaningful only at a stationary point of the criterion; callers must not use it
    when the optimizer did not converge.

    Parameters
    ----------
    ab_hat : Array, shape (2,)
        Estimated linking constants ``[A, B]``.
    eta_s, eta_t : Array, shapes (m_s,), (m_t,)
        Common-item free parameters of source and target.
    vcov_s, vcov_t : Array, shapes (m_s, m_s), (m_t, m_t)
        Covariance matrices of ``eta_s`` and ``eta_t``.
    prob : LinkingProblem
        Static-shape linking problem pytree.
    method : {"haebara", "stocking_lord"}
        Static criterion selector.
    symmetric : bool
        Static flag for the symmetric criterion.
    vcov_st : Array, shape (m_s, m_t), optional
        Cross-covariance of ``eta_s`` and ``eta_t`` (``None`` means zero: independent forms).
    loss, loss_params
        Loss of the Haebara criterion and its traced parameters (:func:`linking_criterion`). For
        a robust loss these are the standard errors of the smoothed estimator (DESIGN.md §47.6).

    Returns
    -------
    vcov : Array, shape (2, 2)
        Asymptotic covariance matrix of ``(A, B)`` (NaN if :math:`H_{cc}` is not positive
        definite).
    valid : Array, scalar bool
        ``True`` iff :math:`H_{cc}` is finite and positive definite and ``vcov`` is finite.
    """
    j_s, j_t, is_pd = linking_jacobians(
        ab_hat,
        eta_s,
        eta_t,
        prob,
        method=method,
        symmetric=symmetric,
        loss=loss,
        loss_params=loss_params,
    )
    cov = j_s @ vcov_s @ j_s.T + j_t @ vcov_t @ j_t.T
    if vcov_st is not None:
        cross = j_s @ vcov_st @ j_t.T
        cov = cov + cross + cross.T
    cov = 0.5 * (cov + cov.T)
    valid = is_pd & jnp.all(jnp.isfinite(cov))
    return jnp.where(valid, cov, jnp.nan), valid


# ---- Multidimensional linking: theta* = A theta + beta (DESIGN.md §19) -------------------------


def n_transformation_params(n_factors: int, transformation: LinkTransformation) -> int:
    r"""Return the number of free transformation parameters :math:`p` (DESIGN.md §19).

    :math:`2D` (``"diagonal"``), :math:`1 + D(D-1)/2 + D` (``"orthogonal"``) or :math:`D^2 + D`
    (``"oblique"``).
    """
    if transformation == "diagonal":
        return 2 * n_factors
    if transformation == "orthogonal":
        return 1 + n_factors * (n_factors - 1) // 2 + n_factors
    return n_factors * n_factors + n_factors


def unpack_transformation(
    c: Array, n_factors: int, transformation: LinkTransformation
) -> tuple[Array, Array, Array]:
    r"""Return :math:`(\mathbf A, \boldsymbol\beta, \text{valid})` from the parameter vector ``c``.

    - ``"diagonal"``: :math:`c = (A_1, \dots, A_D, \beta_1, \dots, \beta_D)`,
      :math:`\mathbf A = \operatorname{diag}(A_m)`, valid iff every :math:`A_m > 0`.
    - ``"orthogonal"`` (Li & Lissitz, 2000): :math:`c = (k, \phi_{12}, \phi_{13}, \dots,
      \boldsymbol\beta)`, :math:`\mathbf A = k\,\exp(\mathbf S(\boldsymbol\phi))` with the
      skew-symmetric :math:`S_{ij} = -\phi_{ij}`, :math:`S_{ji} = \phi_{ij}` (:math:`i < j`,
      lexicographic), a dilation :math:`k > 0` times a rotation (:math:`\det = +1`); valid iff
      :math:`k > 0`.
    - ``"oblique"`` (Oshima, Davey & Lee, 2000): :math:`c = (\operatorname{vec}(\mathbf A)
      \text{ row-major}, \boldsymbol\beta)`, valid iff :math:`\det\mathbf A > 0`.

    Invalid ``c`` returns the identity matrix (double-``where`` guard), so derivatives at valid
    points never see NaN.
    """
    d = n_factors
    eye = jnp.eye(d, dtype=c.dtype)
    if transformation == "diagonal":
        scales = c[:d]
        valid = jnp.all(scales > 0.0)
        return jnp.where(valid, jnp.diag(scales), eye), c[d:], valid
    if transformation == "orthogonal":
        n_angles = d * (d - 1) // 2
        rows, cols = jnp.triu_indices(d, k=1)
        angles = c[1 : 1 + n_angles]
        skew = jnp.zeros((d, d), dtype=c.dtype).at[rows, cols].set(-angles)
        skew = skew.at[cols, rows].set(angles)
        valid = c[0] > 0.0
        dilation = jnp.where(valid, c[0], 1.0)
        return dilation * jax.scipy.linalg.expm(skew), c[1 + n_angles :], valid
    a_mat = c[: d * d].reshape(d, d)
    valid = jnp.linalg.det(a_mat) > 0.0
    return jnp.where(valid, a_mat, eye), c[d * d :], valid


def linking_constants(c: Array, n_factors: int, transformation: LinkTransformation) -> Array:
    r"""Return :math:`(\operatorname{vec}(\mathbf A)\text{ row-major}, \boldsymbol\beta)`."""
    a_mat, beta, _ = unpack_transformation(c, n_factors, transformation)
    return jnp.concatenate([a_mat.reshape(-1), beta])


def transform_multidim_kernel_params(
    kernel: ItemKernel, params: Array, a_mat: Array, beta: Array
) -> Array:
    r"""Transform item parameters under :math:`\theta^*=\mathbf A\theta+\boldsymbol\beta`.

    Substituting :math:`\boldsymbol\theta=\mathbf A^{-1}(\boldsymbol\theta^*-\boldsymbol\beta)`
    into the linear predictor :math:`\mathbf a^\top\boldsymbol\theta+d` leaves every category
    probability invariant with (Oshima, Davey & Lee, 2000; DESIGN.md §19)

    .. math::
        \mathbf a^* = \mathbf A^{-\top}\mathbf a, \qquad
        d_k^* = d_k - m_k\,\mathbf a^{*\top}\boldsymbol\beta,

    where the multiplier :math:`m_k` of the linear predictor in category :math:`k` is 1
    (dichotomous, 3PL/4PL, graded), :math:`k` (GPCM/PCM) or :math:`\mathrm{ak}_k` (nominal, with
    :math:`\mathrm{ak}_{K-1}=K-1`). Asymptotes :math:`g, u` and nominal scoring coefficients are
    unchanged.

    Parameters
    ----------
    kernel : ItemKernel
        Item kernel with ``kernel.n_factors == D``.
    params : Array, shape (P,)
        Source-scale item parameters in ``kernel.param_names`` order.
    a_mat : Array, shape (D, D)
        Nonsingular transformation matrix :math:`\mathbf A`.
    beta : Array, shape (D,)
        Translation :math:`\boldsymbol\beta`.

    Returns
    -------
    Array, shape (P,)
        Item parameters on the target scale.
    """
    d = kernel.n_factors
    slopes = jnp.linalg.solve(a_mat.T, params[:d])
    shift = slopes @ beta
    rest = params[d:]
    if isinstance(kernel, DichotomousKernel):
        return jnp.concatenate([slopes, rest - shift])
    if isinstance(kernel, FourPLKernel):
        return jnp.concatenate([slopes, rest[:1] - shift, rest[1:]])
    if isinstance(kernel, GradedKernel):
        return jnp.concatenate([slopes, rest - shift])
    if isinstance(kernel, GPCMKernel):
        ks = jnp.arange(1, kernel.n_categories, dtype=params.dtype)
        return jnp.concatenate([slopes, rest - ks * shift])
    if isinstance(kernel, NominalKernel):
        n_free_scoring = kernel.n_categories - 2
        scoring = jnp.concatenate(
            [
                rest[:n_free_scoring],
                jnp.array([float(kernel.n_categories - 1)], dtype=params.dtype),
            ]
        )
        return jnp.concatenate(
            [slopes, rest[:n_free_scoring], rest[n_free_scoring:] - scoring * shift]
        )
    raise SpecificationError(
        f"Scale parameter transformation is not implemented for kernel {type(kernel).__name__}."
    )


def multidim_linking_criterion(
    c: Array,
    eta_s: Array,
    eta_t: Array,
    prob: LinkingProblem,
    *,
    method: LinkMethod,
    symmetric: bool,
    transformation: LinkTransformation,
    loss: LinkLoss = "squared",
    loss_params: Array | None = None,
) -> Array:
    r"""Multidimensional Haebara or Stocking–Lord criterion (DESIGN.md §19).

    With :math:`\boldsymbol\theta^*=\mathbf A\boldsymbol\theta+\boldsymbol\beta` mapping the
    source scale onto the target scale and :math:`(\boldsymbol\theta_q^{(t)}, w_q^{(t)})` the
    target product grid (Oshima, Davey & Lee, 2000, test and item characteristic function
    methods; category form Kim & Lee, 2006):

    .. math::
        H_{\mathrm{fwd}} = \sum_q w_q^{(t)} \sum_{j\in\mathcal C}\sum_{k=0}^{K_j-1}\Big(
            P_{jk}^{\mathrm{tgt}}(\boldsymbol\theta_q^{(t)})
            - P_{jk}^{\mathrm{src}}\big(\mathbf A^{-1}(\boldsymbol\theta_q^{(t)}
              -\boldsymbol\beta)\big)\Big)^2,

    .. math::
        \mathrm{SL}_{\mathrm{fwd}} = \sum_q w_q^{(t)}\Big(
            \mathrm{TCC}^{\mathrm{tgt}}(\boldsymbol\theta_q^{(t)})
            - \mathrm{TCC}^{\mathrm{src}}\big(\mathbf A^{-1}(\boldsymbol\theta_q^{(t)}
              -\boldsymbol\beta)\big)\Big)^2,
        \qquad \mathrm{TCC}(\boldsymbol\theta)=\sum_{j\in\mathcal C}\sum_k k\,P_{jk}
        (\boldsymbol\theta).

    ``symmetric=True`` adds the reverse term on the source grid, comparing source curves at
    :math:`\boldsymbol\theta_q^{(s)}` with target curves at
    :math:`\mathbf A\boldsymbol\theta_q^{(s)}+\boldsymbol\beta`. With a robust ``loss`` each squared
    category-curve difference of the Haebara criterion becomes :math:`\rho(d)` of
    :func:`linking_loss`, in both directions (DESIGN.md §47.8 (f)). Returns ``NaN`` for an invalid
    ``c`` (see :func:`unpack_transformation`).

    Parameters
    ----------
    c : Array, shape (p,)
        Transformation parameters in the order of :func:`unpack_transformation`.
    eta_s, eta_t : Array
        Common-item free parameter vectors for source and target.
    prob : LinkingProblem
        Linking problem with ``(Q, D)`` node arrays.
    method : {"haebara", "stocking_lord"}
        Static criterion selector.
    symmetric : bool
        Static flag for the symmetric criterion.
    transformation : {"diagonal", "orthogonal", "oblique"}
        Static parameterization of :math:`\mathbf A`.
    loss, loss_params
        Loss of the Haebara criterion and its traced parameters, as in :func:`linking_criterion`.

    Returns
    -------
    Array, scalar
    """
    if loss != "squared" and method != "haebara":
        raise SpecificationError(f"loss={loss!r} needs method='haebara'.")
    n_factors = prob.tgt_nodes.shape[1]
    a_mat, beta, valid = unpack_transformation(c, n_factors, transformation)
    xi_s_list = tuple(_expand(eta_s, fam.src_params, fam.src_free_index) for fam in prob.families)
    xi_t_list = tuple(_expand(eta_t, fam.tgt_params, fam.tgt_free_index) for fam in prob.families)
    dir_fn: Callable[..., Array] = (
        functools.partial(_haebara_direction, loss=loss, loss_params=loss_params)
        if method == "haebara"
        else _stocking_lord_direction
    )

    fwd_nodes = jnp.linalg.solve(a_mat, (prob.tgt_nodes - beta[None, :]).T).T
    val = dir_fn(prob.families, xi_t_list, xi_s_list, prob.tgt_nodes, fwd_nodes, prob.tgt_weights)
    if symmetric:
        bwd_nodes = prob.src_nodes @ a_mat.T + beta[None, :]
        val = val + dir_fn(
            prob.families, xi_s_list, xi_t_list, prob.src_nodes, bwd_nodes, prob.src_weights
        )
    return jnp.where(valid, val, jnp.nan)


def solve_multidim_linking(
    prob: LinkingProblem,
    eta_s: Array,
    eta_t: Array,
    c0: Array,
    *,
    method: LinkMethod,
    symmetric: bool,
    transformation: LinkTransformation,
    tol: float | Array = 1e-10,
    max_iter: int | Array = 200,
    loss: LinkLoss = "squared",
    loss_params: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array]:
    r"""Minimize :func:`multidim_linking_criterion` over the transformation parameters ``c``.

    The same monotone Newton iteration as :func:`solve_linking` in :math:`p` dimensions: exact
    Newton step when the Hessian is positive definite, Levenberg–Marquardt damping otherwise,
    Euclidean step norm capped at ``_MAX_STEP``, 40 step sizes :math:`2^{-k}` evaluated in
    parallel, and a gradient-polish step at rounding level. Candidates outside the valid region
    (:math:`A_m \le 0`, :math:`k \le 0` or :math:`\det\mathbf A \le 0`) evaluate to ``NaN`` and
    are rejected by the step-size search, so the iterates stay in the connected component of the
    start (no reflections).

    Parameters
    ----------
    prob : LinkingProblem
        Linking problem with ``(Q, D)`` node arrays.
    eta_s, eta_t : Array
        Common-item free parameter vectors for source and target.
    c0 : Array, shape (p,)
        Valid starting transformation parameters.
    method, symmetric, transformation
        Static selectors as in :func:`multidim_linking_criterion`.
    tol : float or Array, default 1e-10
        Absolute tolerance on :math:`\|\nabla F(c)\|_\infty`.
    max_iter : int or Array, default 200
        Maximum number of Newton iterations.
    loss, loss_params
        Loss of the Haebara criterion and its traced parameters (:func:`linking_criterion`).

    Returns
    -------
    c : Array, shape (p,)
    criterion : Array, scalar
    grad_norm : Array, scalar
    n_iter : Array, scalar int32
    converged : Array, scalar bool
    """

    def criterion_at(c: Array) -> Array:
        return multidim_linking_criterion(
            c,
            eta_s,
            eta_t,
            prob,
            method=method,
            symmetric=symmetric,
            transformation=transformation,
            loss=loss,
            loss_params=loss_params,
        )

    return newton_minimize(criterion_at, c0, tol=tol, max_iter=max_iter)


def newton_minimize(
    criterion_at: Callable[[Array], Array],
    c0: Array,
    *,
    tol: float | Array = 1e-10,
    max_iter: int | Array = 200,
) -> tuple[Array, Array, Array, Array, Array]:
    r"""Minimize a smooth criterion of :math:`p` parameters by monotone Newton (DESIGN.md §19, §35).

    Exact Newton step when the Hessian (``jax.hessian``) is positive definite,
    Levenberg–Marquardt damping otherwise, Euclidean step norm capped at ``_MAX_STEP``, 40 step
    sizes :math:`2^{-k}` evaluated in parallel (the largest that does not increase the criterion
    is taken), and a gradient-polish step at rounding level. Candidates outside the valid region
    must evaluate to ``NaN``; the step-size search rejects them, so the iterates stay in the
    connected component of the start.

    Parameters
    ----------
    criterion_at : callable
        ``c -> scalar`` criterion (JAX-traceable).
    c0 : Array, shape (p,)
        Valid starting values.
    tol : float or Array, default 1e-10
        Absolute tolerance on :math:`\|\nabla F(c)\|_\infty`.
    max_iter : int or Array, default 200
        Maximum number of Newton iterations.

    Returns
    -------
    c : Array, shape (p,)
    criterion : Array, scalar
    grad_norm : Array, scalar
    n_iter : Array, scalar int32
    converged : Array, scalar bool
    """
    dtype = c0.dtype
    n_params = c0.shape[0]
    tol_arr = jnp.asarray(tol, dtype=dtype)
    max_iter_arr = jnp.asarray(max_iter, dtype=jnp.int32)
    steps = 0.5 ** jnp.arange(_N_HALVINGS, dtype=dtype)
    eye = jnp.eye(n_params, dtype=dtype)

    grad_fn = jax.grad(criterion_at)
    hess_fn = jax.hessian(criterion_at)

    v0 = criterion_at(c0)
    g0 = grad_fn(c0)
    done0 = (~jnp.isfinite(v0)) | (~jnp.all(jnp.isfinite(g0))) | (jnp.max(jnp.abs(g0)) <= tol_arr)

    def cond(state: tuple[Array, Array, Array, Array, Array]) -> Array:
        _, _, _, it, done = state
        return (~done) & (it < max_iter_arr)

    def body(
        state: tuple[Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array]:
        x, v, g, it, _ = state
        g_inf = jnp.max(jnp.abs(g))
        h = hess_fn(x)
        h = 0.5 * (h + h.T)
        h_finite = jnp.all(jnp.isfinite(h))
        eigs = jnp.linalg.eigvalsh(jnp.where(h_finite, h, eye))
        is_pd = h_finite & (eigs[0] > 1e-12)
        lam = jnp.where(is_pd, 0.0, jnp.maximum(0.0, -eigs[0]) + 1e-2)
        h_reg = jnp.where(h_finite, h + lam * eye, eye)
        d_newton = -jnp.linalg.solve(h_reg, g)
        is_descent = jnp.all(jnp.isfinite(d_newton)) & (jnp.dot(g, d_newton) < 0.0)
        direction = jnp.where(is_descent, d_newton, -g)
        dir_norm = jnp.linalg.norm(direction)
        direction = jnp.where(
            dir_norm > _MAX_STEP,
            direction * (_MAX_STEP / jnp.where(dir_norm > 0.0, dir_norm, 1.0)),
            direction,
        )

        cands = x[None, :] + steps[:, None] * direction[None, :]
        vals = jax.vmap(criterion_at)(cands)
        ok = jnp.isfinite(vals) & (vals <= v)
        any_ok = jnp.any(ok)
        best = cands[jnp.argmax(ok)]

        polish_x = cands[0]
        polish_val = vals[0]
        polish_g = grad_fn(polish_x)
        polish_ok = (
            (~ok[0])
            & is_pd
            & jnp.isfinite(polish_val)
            & jnp.all(jnp.isfinite(polish_g))
            & (polish_val <= v + 1e-14 * (1.0 + jnp.abs(v)))
            & (jnp.max(jnp.abs(polish_g)) < 0.5 * g_inf)
        )
        x_next = jnp.where(polish_ok, polish_x, jnp.where(any_ok, best, x))
        actually_moved = (polish_ok | any_ok) & (jnp.max(jnp.abs(x_next - x)) > 0.0)
        v_next = criterion_at(x_next)
        g_next = grad_fn(x_next)
        done = (
            (~jnp.isfinite(v_next))
            | (~jnp.all(jnp.isfinite(g_next)))
            | (jnp.max(jnp.abs(g_next)) <= tol_arr)
            | (~actually_moved)
        )
        return x_next, v_next, g_next, it + jnp.int32(1), done

    init = (c0, v0, g0, jnp.int32(0), done0)
    x_fin, v_fin, g_fin, it_fin, _ = jax.lax.while_loop(cond, body, init)
    grad_norm = jnp.max(jnp.abs(g_fin))
    converged = jnp.isfinite(v_fin) & jnp.all(jnp.isfinite(g_fin)) & (grad_norm <= tol_arr)
    return x_fin, v_fin, grad_norm, it_fin, converged


def _multidim_parameter_jacobians(
    c_hat: Array,
    eta_s: Array,
    eta_t: Array,
    prob: LinkingProblem,
    *,
    method: LinkMethod,
    symmetric: bool,
    transformation: LinkTransformation,
    loss: LinkLoss = "squared",
    loss_params: Array | None = None,
) -> tuple[Array, Array, Array]:
    r"""Jacobians of the transformation parameters ``c`` with respect to ``eta_s`` and ``eta_t``.

    :math:`J=-H_{cc}^{-1}H_{c\eta}` at :math:`\nabla_cF=0` (Ogasawara, 2001), with ``is_pd`` as in
    :func:`linking_jacobians`.
    """
    eye = jnp.eye(c_hat.shape[0], dtype=c_hat.dtype)

    def grad_c(c: Array, es: Array, et: Array) -> Array:
        g: Array = jax.grad(
            lambda x: multidim_linking_criterion(
                x,
                es,
                et,
                prob,
                method=method,
                symmetric=symmetric,
                transformation=transformation,
                loss=loss,
                loss_params=loss_params,
            )
        )(c)
        return g

    h_cc = jax.jacfwd(grad_c, argnums=0)(c_hat, eta_s, eta_t)
    h_cc = 0.5 * (h_cc + h_cc.T)
    h_finite = jnp.all(jnp.isfinite(h_cc))
    eigs = jnp.linalg.eigvalsh(jnp.where(h_finite, h_cc, eye))
    is_pd = h_finite & (eigs[0] > 1e-14)
    safe_h = jnp.where(is_pd, h_cc, eye)
    j_s = -jnp.linalg.solve(safe_h, jax.jacrev(grad_c, argnums=1)(c_hat, eta_s, eta_t))
    j_t = -jnp.linalg.solve(safe_h, jax.jacrev(grad_c, argnums=2)(c_hat, eta_s, eta_t))
    return j_s, j_t, is_pd


def multidim_linking_jacobians(
    c_hat: Array,
    eta_s: Array,
    eta_t: Array,
    prob: LinkingProblem,
    *,
    method: LinkMethod,
    symmetric: bool,
    transformation: LinkTransformation,
    loss: LinkLoss = "squared",
    loss_params: Array | None = None,
) -> tuple[Array, Array, Array]:
    r"""Jacobians of :math:`\kappa=(\operatorname{vec}\mathbf A,\boldsymbol\beta)` (DESIGN.md §35).

    With :math:`J_s=\partial\hat c/\partial\eta_s^\top=-H_{cc}^{-1}H_{c,\eta_s}` (likewise
    :math:`J_t`; Ogasawara, 2001) and :math:`G=\partial\kappa/\partial c^\top`,

    .. math::
        \frac{\partial\hat\kappa}{\partial\eta_s^\top}=GJ_s,\qquad
        \frac{\partial\hat\kappa}{\partial\eta_t^\top}=GJ_t,

    where :math:`\kappa` stacks :math:`\mathbf A` row-major and then :math:`\boldsymbol\beta`.

    Returns
    -------
    k_s, k_t : Array, shapes (D*D + D, m_s), (D*D + D, m_t)
    is_pd : Array, scalar bool
        ``True`` iff :math:`H_{cc}` is finite and positive definite.
    """
    n_factors = prob.tgt_nodes.shape[1]
    j_s, j_t, is_pd = _multidim_parameter_jacobians(
        c_hat,
        eta_s,
        eta_t,
        prob,
        method=method,
        symmetric=symmetric,
        transformation=transformation,
        loss=loss,
        loss_params=loss_params,
    )
    jac = jax.jacfwd(lambda x: linking_constants(x, n_factors, transformation))(c_hat)
    return jac @ j_s, jac @ j_t, is_pd


# ---- Precision-weighted linking (van der Linden & Barrett, 2016; DESIGN.md §48) ---------------


def precision_weighted_n_locations(kernel: ItemKernel) -> int:
    r"""Return the number of location estimates :math:`\hat v_{jk}` of one item (DESIGN.md §48).

    One for a dichotomous item (:class:`~flexpyirt.items.DichotomousKernel`,
    :class:`~flexpyirt.items.FourPLKernel`), :math:`K-1` for a graded
    (:class:`~flexpyirt.items.GradedKernel`) or generalized partial credit
    (:class:`~flexpyirt.items.GPCMKernel`) item. Other kernels, and multidimensional ones, raise
    :class:`~flexpyirt.errors.SpecificationError`.
    """
    if kernel.n_factors != 1:
        raise SpecificationError("Precision-weighted linking needs unidimensional item kernels.")
    if isinstance(kernel, (DichotomousKernel, FourPLKernel)):
        return 1
    if isinstance(kernel, (GradedKernel, GPCMKernel)):
        return int(kernel.n_categories) - 1
    raise SpecificationError(
        f"Precision-weighted linking is not defined for kernel {type(kernel).__name__}."
    )


def precision_weighted_mask(prob: LinkingProblem) -> np.ndarray:
    r"""Return the ``(J, 1 + L)`` mask of the item constants that exist (DESIGN.md §48, item 8).

    Column 0 (:math:`\hat u_j`) is always present; columns ``1..L`` hold the location estimates,
    ``L`` being the largest :func:`precision_weighted_n_locations` over the families.
    """
    counts = [
        (int(fam.src_params.shape[0]), precision_weighted_n_locations(fam.kernel))
        for fam in prob.families
    ]
    width = max(n for _, n in counts)
    rows = [np.broadcast_to(np.arange(width + 1) <= n, (j, width + 1)) for j, n in counts]
    return np.concatenate(rows, axis=0)


def precision_weighted_item_constants(eta_s: Array, eta_t: Array, prob: LinkingProblem) -> Array:
    r"""Per-item linking constants :math:`(\hat u_j, \hat v_{j1},\dots,\hat v_{jL})`.

    Under :math:`\theta^*=A\theta+B` a common item identifies :math:`A` by its slope and
    :math:`B` by each location parameter, which transforms as :math:`b^*=Ab+B` (van der Linden &
    Barrett, 2016, Eqs. 44–45, for dichotomous items; DESIGN.md §48, item 8, for polytomous ones):

    .. math::
        \hat u_j=\frac{\hat a^{\mathrm{src}}_j}{\hat a^{\mathrm{tgt}}_j},\qquad
        \hat v_{jk}=\hat b^{\mathrm{tgt}}_{jk}-\hat u_j\hat b^{\mathrm{src}}_{jk}
        =\frac{\hat c^{\mathrm{src}}_{jk}-\hat c^{\mathrm{tgt}}_{jk}}{\hat a^{\mathrm{tgt}}_j},

    with :math:`b_{jk}=-c_{jk}/a_j` and :math:`c_{jk}` the intercept :math:`d` of a dichotomous
    item, the boundary intercept :math:`d_k` of a graded item, or the step
    :math:`d_k-d_{k-1}` (:math:`d_0=0`) of a generalized partial credit item.

    Parameters
    ----------
    eta_s, eta_t : Array, shapes (m_s,), (m_t,)
        Common-item free parameters of source and target.
    prob : LinkingProblem
        Common items grouped by kernel (the quadrature fields are not used).

    Returns
    -------
    Array, shape (J, 1 + L)
        Column 0 is :math:`\hat u_j`, columns ``1..K_j-1`` are :math:`\hat v_{jk}` and the rest
        are 0 (:func:`precision_weighted_mask`); items in family order.
    """
    width = max(precision_weighted_n_locations(fam.kernel) for fam in prob.families)
    rows = []
    for fam in prob.families:
        xi_s = _expand(eta_s, fam.src_params, fam.src_free_index)
        xi_t = _expand(eta_t, fam.tgt_params, fam.tgt_free_index)
        n_loc = precision_weighted_n_locations(fam.kernel)
        loc_s = xi_s[:, 1 : 1 + n_loc]
        loc_t = xi_t[:, 1 : 1 + n_loc]
        if isinstance(fam.kernel, GPCMKernel):
            loc_s = jnp.diff(loc_s, axis=1, prepend=jnp.zeros_like(loc_s[:, :1]))
            loc_t = jnp.diff(loc_t, axis=1, prepend=jnp.zeros_like(loc_t[:, :1]))
        slope_t = xi_t[:, :1]
        v = jnp.pad((loc_s - loc_t) / slope_t, ((0, 0), (0, width - n_loc)))
        rows.append(jnp.concatenate([xi_s[:, :1] / slope_t, v], axis=1))
    return jnp.concatenate(rows, axis=0)


def precision_weighted_item_covariances(
    eta_s: Array,
    eta_t: Array,
    vcov_s: Array,
    vcov_t: Array,
    prob: LinkingProblem,
    vcov_st: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array]:
    r"""Per-item constants, their delta-method covariances and Jacobians (DESIGN.md §48).

    With :math:`g_j=\partial(\hat u_j,\hat{\mathbf v}_j)/\partial(\eta_s,\eta_t)` (automatic
    differentiation) and the common-item covariances :math:`\Sigma_s`, :math:`\Sigma_t`,
    :math:`\Sigma_{st}`,

    .. math::
        \operatorname{Cov}(\hat u_j,\hat{\mathbf v}_j)=G_{sj}\Sigma_sG_{sj}^\top
        +G_{tj}\Sigma_tG_{tj}^\top+G_{sj}\Sigma_{st}G_{tj}^\top+G_{tj}\Sigma_{st}^\top G_{sj}^\top

    (first-order multivariate delta method; van der Linden & Barrett, 2016). ``vcov_st`` is
    ``None`` for independent calibrations.

    Returns
    -------
    constants : Array, shape (J, 1 + L)
        :func:`precision_weighted_item_constants`.
    cov : Array, shape (J, 1 + L, 1 + L)
        Covariance of :math:`(\hat u_j,\hat v_{j1},\dots)` for each item (0 in the padding).
    jac_s, jac_t : Array, shapes (J, 1 + L, m_s), (J, 1 + L, m_t)
        Derivatives of the constants with respect to ``eta_s`` and ``eta_t``.
    scale : Array, shape (J, 1 + L)
        :math:`\sum_m G_{jkm}^2\Sigma_{mm}` over both sides: the variances without the
        covariance terms, against which a variance that cancels to rounding error (the same
        constrained parameter on both sides) is recognised as zero.
    """
    constants = precision_weighted_item_constants(eta_s, eta_t, prob)
    jac_s = jax.jacrev(precision_weighted_item_constants, argnums=0)(eta_s, eta_t, prob)
    jac_t = jax.jacrev(precision_weighted_item_constants, argnums=1)(eta_s, eta_t, prob)
    cov = jnp.einsum("jkm,mn,jln->jkl", jac_s, vcov_s, jac_s) + jnp.einsum(
        "jkm,mn,jln->jkl", jac_t, vcov_t, jac_t
    )
    if vcov_st is not None:
        cross = jnp.einsum("jkm,mn,jln->jkl", jac_s, vcov_st, jac_t)
        cov = cov + cross + jnp.swapaxes(cross, 1, 2)
    scale = jnp.einsum("jkm,m->jk", jac_s**2, jnp.diagonal(vcov_s)) + jnp.einsum(
        "jkm,m->jk", jac_t**2, jnp.diagonal(vcov_t)
    )
    return constants, 0.5 * (cov + jnp.swapaxes(cov, 1, 2)), jac_s, jac_t, scale


def precision_weighted_constants(
    item_constants: Array, weights: Array, jac_s: Array, jac_t: Array
) -> tuple[Array, Array, Array]:
    r"""Precision-weighted means :math:`(\hat A,\hat B)` and their Jacobians (DESIGN.md §48).

    .. math::
        \hat A=\frac{\sum_jw^u_j\hat u_j}{\sum_jw^u_j},\qquad
        \hat B=\frac{\sum_j\mathbf w_j^\top\hat{\mathbf v}_j}{\sum_j\mathbf 1^\top\mathbf w_j}

    (van der Linden & Barrett, 2016, Eq. 61; for an item with several locations
    :math:`\mathbf w_j=\hat\Sigma_j^{-1}\mathbf 1`, DESIGN.md §48, item 8), with the weights held
    fixed in the derivatives, which is exact to first order: :math:`\partial\hat A/\partial
    w^u_j=(\hat u_j-\hat A)/\sum_kw^u_k` vanishes in probability.

    Parameters
    ----------
    item_constants : Array, shape (J, 1 + L)
        :math:`(\hat u_j,\hat v_{j1},\dots,\hat v_{jL})`
        (:func:`precision_weighted_item_constants`).
    weights : Array, shape (J, 1 + L)
        Weights :math:`(w^u_j,\mathbf w_j)`, 0 in the padding; column 0 non-negative, and each
        of the two groups of columns with a positive sum. Location weights may be negative.
    jac_s, jac_t : Array, shapes (J, 1 + L, m_s), (J, 1 + L, m_t)
        Derivatives of the item constants (:func:`precision_weighted_item_covariances`).

    Returns
    -------
    constants : Array, shape (2,)
        :math:`(\hat A,\hat B)`.
    j_s, j_t : Array, shapes (2, m_s), (2, m_t)
        Derivatives of :math:`(\hat A,\hat B)` with respect to ``eta_s`` and ``eta_t``.
    """
    share_u = weights[:, 0] / jnp.sum(weights[:, 0])
    share_v = weights[:, 1:] / jnp.sum(weights[:, 1:])
    constants = jnp.stack(
        [jnp.sum(share_u * item_constants[:, 0]), jnp.sum(share_v * item_constants[:, 1:])]
    )

    def project(jac: Array) -> Array:
        return jnp.stack(
            [
                jnp.einsum("j,jm->m", share_u, jac[:, 0]),
                jnp.einsum("jk,jkm->m", share_v, jac[:, 1:]),
            ]
        )

    return constants, project(jac_s), project(jac_t)


def compose_constants(kappas: Array, n_factors: int) -> Array:
    r"""Compose consecutive links into one (Kolen & Brennan, 2014, §6.4; DESIGN.md §35).

    For links :math:`\boldsymbol\theta_{k+1}=\mathbf A_k\boldsymbol\theta_k+\boldsymbol\beta_k`,

    .. math::
        \mathbf A=\mathbf A_K\cdots\mathbf A_1,\qquad
        \boldsymbol\beta=\mathbf A_K(\cdots(\mathbf A_2\boldsymbol\beta_1+\boldsymbol\beta_2)
        \cdots)+\boldsymbol\beta_K,

    by the recursion :math:`(\mathbf A,\boldsymbol\beta)\leftarrow(\mathbf A_k\mathbf A,\,
    \mathbf A_k\boldsymbol\beta+\boldsymbol\beta_k)` from :math:`(\mathbf I,\mathbf 0)`. For
    :math:`D=1` this is :math:`A=\prod_kA_k`, :math:`B=A_K(\cdots(A_2B_1+B_2)\cdots)+B_K`.

    Parameters
    ----------
    kappas : Array, shape (K, D*D + D)
        Rows :math:`(\operatorname{vec}\mathbf A_k\text{ row-major},\boldsymbol\beta_k)`.
    n_factors : int
        :math:`D`.

    Returns
    -------
    Array, shape (D*D + D,)
    """
    d = n_factors

    def step(carry: tuple[Array, Array], row: Array) -> tuple[tuple[Array, Array], None]:
        a_mat, beta = carry
        a_k = row[: d * d].reshape(d, d)
        return (a_k @ a_mat, a_k @ beta + row[d * d :]), None

    init = (jnp.eye(d, dtype=kappas.dtype), jnp.zeros((d,), dtype=kappas.dtype))
    (a_mat, beta), _ = jax.lax.scan(step, init, kappas)
    return jnp.concatenate([a_mat.reshape(-1), beta])


def inverse_constants(kappa: Array, n_factors: int) -> Array:
    r"""Constants of the inverse link (DESIGN.md §35).

    :math:`\boldsymbol\theta=\mathbf A^{-1}\boldsymbol\theta^*-\mathbf A^{-1}\boldsymbol\beta`, so
    the constants are :math:`(\mathbf A^{-1},
    -\mathbf A^{-1}\boldsymbol\beta)`, which is :math:`(1/A,-B/A)` for :math:`D=1`.

    Parameters
    ----------
    kappa : Array, shape (D*D + D,)
        :math:`(\operatorname{vec}\mathbf A\text{ row-major},\boldsymbol\beta)`.
    n_factors : int
        :math:`D`.

    Returns
    -------
    Array, shape (D*D + D,)
    """
    d = n_factors
    a_mat = kappa[: d * d].reshape(d, d)
    a_inv = jnp.linalg.solve(a_mat, jnp.eye(d, dtype=kappa.dtype))
    return jnp.concatenate([a_inv.reshape(-1), -(a_inv @ kappa[d * d :])])


def multidim_linking_vcov(
    c_hat: Array,
    eta_s: Array,
    eta_t: Array,
    vcov_s: Array,
    vcov_t: Array,
    prob: LinkingProblem,
    *,
    method: LinkMethod,
    symmetric: bool,
    transformation: LinkTransformation,
    vcov_st: Array | None = None,
    loss: LinkLoss = "squared",
    loss_params: Array | None = None,
) -> tuple[Array, Array, Array]:
    r"""Delta-method covariance of the multidimensional linking constants (Ogasawara, 2001).

    As in :func:`linking_vcov`, the stationarity condition :math:`\nabla_c F = 0` gives
    :math:`J_s = -H_{cc}^{-1}H_{c,\eta_s}`, :math:`J_t = -H_{cc}^{-1}H_{c,\eta_t}` and

    .. math::
        \operatorname{Cov}(\hat c) = J_s\Sigma_sJ_s^\top + J_t\Sigma_tJ_t^\top
            + J_s\Sigma_{st}J_t^\top + J_t\Sigma_{st}^\top J_s^\top .

    The reported constants :math:`\kappa(c) = (\operatorname{vec}(\mathbf A), \boldsymbol\beta)`
    are a smooth function of :math:`c`, so with :math:`G = \partial\kappa/\partial c^\top`
    (``jax.jacfwd``; DESIGN.md §19)

    .. math::
        \operatorname{Cov}(\hat\kappa) = G\operatorname{Cov}(\hat c)\,G^\top,

    which has rank at most :math:`p` (structural zeros of a diagonal :math:`\mathbf A` have zero
    variance; the entries of an orthogonal :math:`\mathbf A` are linearly dependent to first
    order).

    Parameters
    ----------
    c_hat : Array, shape (p,)
        Estimated transformation parameters.
    eta_s, eta_t, vcov_s, vcov_t, prob, vcov_st
        As in :func:`linking_vcov`.
    method, symmetric, transformation
        Static selectors as in :func:`multidim_linking_criterion`.
    loss, loss_params
        Loss of the Haebara criterion and its traced parameters (:func:`linking_criterion`).

    Returns
    -------
    vcov : Array, shape (D*D + D, D*D + D)
        Covariance of :math:`(\operatorname{vec}(\mathbf A)\text{ row-major}, \boldsymbol\beta)`.
    vcov_params : Array, shape (p, p)
        Covariance of ``c``.
    valid : Array, scalar bool
        ``True`` iff :math:`H_{cc}` is finite and positive definite and the result is finite.
    """
    n_factors = prob.tgt_nodes.shape[1]
    j_s, j_t, is_pd = _multidim_parameter_jacobians(
        c_hat,
        eta_s,
        eta_t,
        prob,
        method=method,
        symmetric=symmetric,
        transformation=transformation,
        loss=loss,
        loss_params=loss_params,
    )
    cov_c = j_s @ vcov_s @ j_s.T + j_t @ vcov_t @ j_t.T
    if vcov_st is not None:
        cross = j_s @ vcov_st @ j_t.T
        cov_c = cov_c + cross + cross.T
    cov_c = 0.5 * (cov_c + cov_c.T)

    jac = jax.jacfwd(lambda x: linking_constants(x, n_factors, transformation))(c_hat)
    cov = jac @ cov_c @ jac.T
    cov = 0.5 * (cov + cov.T)
    valid = is_pd & jnp.all(jnp.isfinite(cov))
    return jnp.where(valid, cov, jnp.nan), jnp.where(valid, cov_c, jnp.nan), valid


# ---- Simultaneous linking of several forms: multiple equating coefficients (DESIGN.md §35) -----


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class MultipleLinkingProblem:
    r"""Static-shape pytree of a simultaneous linking problem over :math:`T` forms (Core pytree).

    The common items are dichotomous, :math:`P(\theta)=g+(u-g)\,\sigma(a\theta+d)` (2PL with
    :math:`g=0,u=1`; 3PL; 4PL). Every array is indexed ``[form, item]`` over the items that appear
    in at least two forms.

    Attributes
    ----------
    fixed : Array, shape (T, I, 4)
        Values of :math:`(a, d, g, u)` used where a parameter is fixed or the item is absent.
    free_index : Array, shape (T, I, 4)
        Int32 index into the concatenated free-parameter vector ``eta`` (``-1`` if fixed).
    present : Array, shape (T, I)
        1 where the item is in the form, else 0.
    nodes : Array, shape (T, Q)
        Quadrature nodes of each form on its own scale.
    weights : Array, shape (T, Q)
        Quadrature weights of each form (summing to 1; padded with zeros).
    base : int
        Static index of the base form, whose :math:`(A, B)` are fixed at :math:`(1, 0)`.
    """

    fixed: Array
    free_index: Array
    present: Array
    nodes: Array
    weights: Array
    base: int = field(metadata={"static": True})


def multiple_constants(c: Array, n_forms: int, base: int) -> tuple[Array, Array]:
    r"""Return :math:`(A_t, B_t)_{t=1}^T` from :math:`c=(A_{-\text{base}}, B_{-\text{base}})`."""
    others = jnp.asarray([t for t in range(n_forms) if t != base], dtype=jnp.int32)
    a_all = jnp.ones((n_forms,), dtype=c.dtype).at[others].set(c[: n_forms - 1])
    b_all = jnp.zeros((n_forms,), dtype=c.dtype).at[others].set(c[n_forms - 1 :])
    return a_all, b_all


def multiple_item_params(eta: Array, prob: MultipleLinkingProblem) -> Array:
    """Return the ``(T, I, 4)`` item parameters :math:`(a, d, g, u)` with free ones from ``eta``."""
    return _expand(eta, prob.fixed, prob.free_index)


def multiple_linking_criterion(
    c: Array,
    eta: Array,
    prob: MultipleLinkingProblem,
    *,
    method: LinkMethod,
) -> Array:
    r"""Haebara or Stocking–Lord criterion of simultaneous linking (Battauz, 2017).

    With the link :math:`\theta_{\text{base}}=A_t\theta_t+B_t` of each form (:math:`A_{\text{base}}
    =1`, :math:`B_{\text{base}}=0`), the common-item parameters of form :math:`t` in the IRT
    parameterization, :math:`a_{jt}` and :math:`b_{jt}=-d_{jt}/a_{jt}`, are put on the base scale
    and averaged over the forms :math:`\mathcal T_j` that contain item :math:`j`:

    .. math::
        a_j^*=\frac1{|\mathcal T_j|}\sum_{t\in\mathcal T_j}\frac{a_{jt}}{A_t},\qquad
        b_j^*=\frac1{|\mathcal T_j|}\sum_{t\in\mathcal T_j}(A_tb_{jt}+B_t).

    Each form's own curve is compared with the curve of these synthetic parameters taken back to
    its scale, :math:`a_j^*A_t` and :math:`(b_j^*-B_t)/A_t`, with its own asymptotes
    :math:`g_{jt},u_{jt}`, at its nodes :math:`\theta_{tq}` and weights :math:`w_{tq}`:

    .. math::
        H(c)=\sum_t\sum_qw_{tq}\sum_{j\in t}\sum_{k=0}^1\big(P_{jk}(\theta_{tq};\xi_{jt})
            -P_{jk}(\theta_{tq};\xi^*_{jt})\big)^2,\qquad
        SL(c)=\sum_t\sum_qw_{tq}\Big(\sum_{j\in t}P_j(\theta_{tq};\xi_{jt})
            -P_j(\theta_{tq};\xi^*_{jt})\Big)^2

    (``"haebara"``: both categories, as :func:`linking_criterion`, which is 4 times
    equateMultiple's ``irf`` value; ``"stocking_lord"``: twice its ``trf`` value). Returns ``NaN``
    if any :math:`A_t\le0`.
    """
    n_forms = prob.present.shape[0]
    a_all, b_all = multiple_constants(c, n_forms, prob.base)
    valid = jnp.all(a_all > 0.0)
    a_safe = jnp.where(valid, a_all, 1.0)
    xi = multiple_item_params(eta, prob)
    slope, intercept, lower, upper = xi[..., 0], xi[..., 1], xi[..., 2], xi[..., 3]
    present = prob.present
    count = jnp.sum(present, axis=0)
    safe_slope = jnp.where(present > 0, slope, 1.0)
    difficulty = -intercept / safe_slope
    slope_star = jnp.sum(present * safe_slope / a_safe[:, None], axis=0) / count
    difficulty_star = (
        jnp.sum(present * (a_safe[:, None] * difficulty + b_all[:, None]), axis=0) / count
    )
    back_slope = slope_star[None, :] * a_safe[:, None]  # (T, I)
    back_difficulty = (difficulty_star[None, :] - b_all[:, None]) / a_safe[:, None]
    nodes = prob.nodes[:, :, None]  # (T, Q, 1)
    own = lower[:, None, :] + (upper - lower)[:, None, :] * jax.nn.sigmoid(
        safe_slope[:, None, :] * nodes + intercept[:, None, :]
    )
    synthetic = lower[:, None, :] + (upper - lower)[:, None, :] * jax.nn.sigmoid(
        back_slope[:, None, :] * (nodes - back_difficulty[:, None, :])
    )
    diff = (own - synthetic) * present[:, None, :]  # (T, Q, I)
    if method == "haebara":
        val = 2.0 * jnp.sum(prob.weights * jnp.sum(diff**2, axis=2))
    else:
        val = jnp.sum(prob.weights * jnp.sum(diff, axis=2) ** 2)
    return jnp.where(valid, val, jnp.nan)


def _two_way_design(present: np.ndarray, base: int) -> np.ndarray:
    """Design of the additive model ``y_jt = item_j + form_t`` (base form's effect 0)."""
    n_forms, n_items = present.shape
    forms, items = np.nonzero(present)
    others = [t for t in range(n_forms) if t != base]
    design = np.zeros((forms.size, n_items + n_forms - 1))
    design[np.arange(forms.size), items] = 1.0
    for row, t in enumerate(forms):
        if t != base:
            design[row, n_items + others.index(int(t))] = 1.0
    return design


def _least_squares(design: np.ndarray, y: Array) -> Array:
    """Ordinary least squares by the normal equations (``design`` has full column rank)."""
    x = jnp.asarray(design)
    coef: Array = jnp.linalg.solve(x.T @ x, x.T @ y)
    return coef


def proportional_fit(
    slopes: np.ndarray, present: np.ndarray, base: int
) -> tuple[np.ndarray, np.ndarray]:
    r"""Fit :math:`a_{jt}=\alpha_j\beta_t` by iterative proportional fitting (Battauz, 2017).

    Solves :math:`\sum_t\delta_{jt}(a_{jt}-\alpha_j\beta_t)=0` for each item :math:`j` and
    :math:`\sum_j\delta_{jt}(a_{jt}-\alpha_j\beta_t)=0` for each form :math:`t` (``slopes`` and
    ``present`` are ``(T, I)``), returning ``(alpha, beta)`` with :math:`\beta_{\text{base}}=1`.
    """
    row_sum = np.sum(present * slopes, axis=0)
    col_sum = np.sum(present * slopes, axis=1)
    beta = col_sum / np.sum(present, axis=1)
    for _ in range(100_000):
        alpha = row_sum / (present.T @ beta)
        new_beta = col_sum / (present @ alpha)
        if np.max(np.abs(new_beta - beta)) <= 1e-15 * np.max(np.abs(new_beta)):
            beta = new_beta
            break
        beta = new_beta
    alpha = row_sum / (present.T @ beta)
    return alpha * beta[base], beta / beta[base]


def moment_constants(
    eta: Array,
    prob: MultipleLinkingProblem,
    present: np.ndarray,
    *,
    method: Literal["mean_mean", "mean_geometric_mean"],
    start: np.ndarray | None = None,
) -> Array:
    r"""Multiple mean–mean and mean–geometric-mean constants :math:`c` as a function of ``eta``.

    Haberman (2009); Battauz (2017).

    Slopes: :math:`a_{jt}=\alpha_jA_t` with :math:`A_{\text{base}}=1`, fitted by least squares on
    :math:`\log|a_{jt}|` (``"mean_geometric_mean"``, Haberman, 2009) or by the proportional-fitting
    equations :math:`\sum_t\delta_{jt}(|a_{jt}|-\alpha_jA_t)=0`,
    :math:`\sum_j\delta_{jt}(|a_{jt}|-\alpha_jA_t)=0` (``"mean_mean"``). Intercepts: least squares
    of :math:`A_tb_{jt}=b_j-B_t` with :math:`B_{\text{base}}=0`. ``present`` is the concrete
    ``(T, I)`` mask. For ``"mean_mean"``, ``start`` is the solution ``(alpha, A_{-base})`` at the
    estimates; the result is one Newton step of the equations from it, which has the derivative
    of the implicit solution (and equals it at the estimates).
    """
    n_forms, n_items = present.shape
    base = prob.base
    forms, items = np.nonzero(present)
    xi = multiple_item_params(eta, prob)
    slope = jnp.abs(xi[..., 0])
    difficulty = -xi[..., 1] / jnp.where(present > 0, xi[..., 0], 1.0)
    design = _two_way_design(present, base)
    others = np.asarray([t for t in range(n_forms) if t != base])
    if method == "mean_geometric_mean":
        coef = _least_squares(design, jnp.log(slope[forms, items]))
        a_all = jnp.ones((n_forms,), dtype=eta.dtype).at[others].set(jnp.exp(coef[n_items:]))
    else:
        assert start is not None
        mask = jnp.asarray(present, dtype=eta.dtype)

        def residual(z: Array, slopes: Array) -> Array:
            alpha = z[:n_items]
            beta = jnp.ones((n_forms,), dtype=z.dtype).at[others].set(z[n_items:])
            resid = mask * (slopes - beta[:, None] * alpha[None, :])
            return jnp.concatenate([jnp.sum(resid, axis=0), jnp.sum(resid, axis=1)[others]])

        z0 = jnp.asarray(start, dtype=eta.dtype)
        jac = jax.jacfwd(residual, argnums=0)(z0, jax.lax.stop_gradient(slope))
        z = z0 - jnp.linalg.solve(jac, residual(z0, slope))
        a_all = jnp.ones((n_forms,), dtype=eta.dtype).at[others].set(z[n_items:])
    coef_b = _least_squares(design, a_all[forms] * difficulty[forms, items])
    return jnp.concatenate([a_all[others], -coef_b[n_items:]])


def solve_multiple_linking(
    prob: MultipleLinkingProblem,
    eta: Array,
    c0: Array,
    *,
    method: LinkMethod,
    tol: float | Array = 1e-10,
    max_iter: int | Array = 200,
) -> tuple[Array, Array, Array, Array, Array]:
    """Minimize :func:`multiple_linking_criterion` by :func:`newton_minimize`."""

    def criterion_at(c: Array) -> Array:
        return multiple_linking_criterion(c, eta, prob, method=method)

    return newton_minimize(criterion_at, c0, tol=tol, max_iter=max_iter)


def multiple_linking_jacobian(
    c_hat: Array, eta: Array, prob: MultipleLinkingProblem, *, method: LinkMethod
) -> tuple[Array, Array]:
    r"""Jacobian of the simultaneous Haebara or Stocking–Lord constants (Ogasawara, 2001).

    :math:`\partial\hat c/\partial\eta^\top=-H_{cc}^{-1}H_{c\eta}`; also returns whether
    :math:`H_{cc}` is positive definite.
    """

    def grad_c(c: Array, e: Array) -> Array:
        g: Array = jax.grad(lambda x: multiple_linking_criterion(x, e, prob, method=method))(c)
        return g

    eye = jnp.eye(c_hat.shape[0], dtype=c_hat.dtype)
    h_cc = jax.jacfwd(grad_c, argnums=0)(c_hat, eta)
    h_cc = 0.5 * (h_cc + h_cc.T)
    h_finite = jnp.all(jnp.isfinite(h_cc))
    eigs = jnp.linalg.eigvalsh(jnp.where(h_finite, h_cc, eye))
    is_pd = h_finite & (eigs[0] > 1e-14)
    safe_h = jnp.where(is_pd, h_cc, eye)
    jac = -jnp.linalg.solve(safe_h, jax.jacrev(grad_c, argnums=1)(c_hat, eta))
    return jac, is_pd


# ---- Simultaneous linking with free item parameters (DESIGN.md §47.10) --------------------------


def joint_linking_criterion(
    z: Array,
    eta: Array,
    prob: MultipleLinkingProblem,
    item_weights: Array,
    *,
    loss: LinkLoss = "squared",
    loss_params: Array | None = None,
) -> Array:
    r"""Haebara criterion of simultaneous linking with free common item parameters.

    The item parameters :math:`(a_j,d_j)` of the common items on the base scale are estimated
    together with the constants (Robitzsch, 2020; sirt's ``linking.haebara``), instead of being the
    averages of :func:`multiple_linking_criterion`. With
    :math:`\theta_{\text{base}}=A_t\theta_t+B_t` item :math:`j` has slope :math:`a_jA_t` and
    intercept :math:`d_j+a_jB_t` on form :math:`t`'s scale, and

    .. math::
        H_\rho(c,a,d)=\sum_t\sum_qw_{tq}\sum_{j\in t}\omega_{jt}\sum_{k=0}^1\rho\big(
            P_{jk}(\theta_{tq};\xi_{jt})-P_{jk}(\theta_{tq};a_jA_t,d_j+a_jB_t,g_{jt},u_{jt})\big)

    with the loss :math:`\rho` of :func:`linking_loss` and the asymptotes of each form kept, as in
    :func:`multiple_linking_criterion` (DESIGN.md §47.10).

    Parameters
    ----------
    z : Array, shape (2 (T - 1) + 2 I,)
        :math:`(A_{-\text{base}},B_{-\text{base}},a_1,\dots,a_I,d_1,\dots,d_I)`.
    eta : Array
        Free parameters of every form.
    prob : MultipleLinkingProblem
    item_weights : Array, shape (T, I)
        :math:`\omega_{jt}\ge0`; 0 where the item is not in the form.
    loss, loss_params
        As in :func:`linking_loss`.

    Returns
    -------
    Array, scalar
        ``NaN`` if any :math:`A_t\le0`.
    """
    n_forms, n_items = prob.present.shape
    n_const = 2 * (n_forms - 1)
    a_all, b_all = multiple_constants(z[:n_const], n_forms, prob.base)
    slope, intercept = z[n_const : n_const + n_items], z[n_const + n_items :]
    valid = jnp.all(a_all > 0.0)
    xi = multiple_item_params(eta, prob)
    lower, span = xi[:, None, :, 2], (xi[..., 3] - xi[..., 2])[:, None, :]
    nodes = prob.nodes[:, :, None]  # (T, Q, 1)
    own = lower + span * jax.nn.sigmoid(xi[:, None, :, 0] * nodes + xi[:, None, :, 1])
    back_slope = a_all[:, None] * slope[None, :]  # (T, I)
    back_intercept = intercept[None, :] + b_all[:, None] * slope[None, :]
    common = lower + span * jax.nn.sigmoid(
        back_slope[:, None, :] * nodes + back_intercept[:, None, :]
    )
    rho = linking_loss(own - common, loss, loss_params)  # (T, Q, I), the same for both categories
    val = 2.0 * jnp.sum(prob.weights * jnp.sum(item_weights[:, None, :] * rho, axis=2))
    return jnp.where(valid, val, jnp.nan)


def joint_linking_start(c0: Array, eta: Array, prob: MultipleLinkingProblem) -> Array:
    r"""Return starting values ``z``: ``c0`` and the item parameters averaged on the base scale.

    The averages are :math:`a_j^*` and :math:`-a_j^*b_j^*` of :func:`multiple_linking_criterion`.
    """
    n_forms = prob.present.shape[0]
    a_all, b_all = multiple_constants(c0, n_forms, prob.base)
    xi = multiple_item_params(eta, prob)
    count = jnp.sum(prob.present, axis=0)
    safe = jnp.where(prob.present > 0, xi[..., 0], 1.0)
    slope = jnp.sum(prob.present * safe / a_all[:, None], axis=0) / count
    difficulty = (
        jnp.sum(prob.present * (b_all[:, None] - a_all[:, None] * xi[..., 1] / safe), axis=0)
        / count
    )
    return jnp.concatenate([c0, slope, -slope * difficulty])


def solve_joint_linking(
    prob: MultipleLinkingProblem,
    eta: Array,
    z0: Array,
    item_weights: Array,
    *,
    loss: LinkLoss = "squared",
    loss_params: Array | None = None,
    tol: float | Array = 1e-10,
    max_iter: int | Array = 200,
) -> tuple[Array, Array, Array, Array, Array]:
    """Minimize :func:`joint_linking_criterion` by :func:`newton_minimize`."""

    def criterion_at(z: Array) -> Array:
        return joint_linking_criterion(
            z, eta, prob, item_weights, loss=loss, loss_params=loss_params
        )

    return newton_minimize(criterion_at, z0, tol=tol, max_iter=max_iter)


def joint_linking_jacobian(
    z_hat: Array,
    eta: Array,
    prob: MultipleLinkingProblem,
    item_weights: Array,
    *,
    loss: LinkLoss = "squared",
    loss_params: Array | None = None,
) -> tuple[Array, Array]:
    r"""Jacobian of the constants of :func:`joint_linking_criterion` (Ogasawara, 2001).

    The first :math:`2(T-1)` rows of :math:`\partial\hat z/\partial\eta^\top=-H_{zz}^{-1}
    H_{z\eta}`, so the common item parameters are estimated along with the constants; also returns
    whether :math:`H_{zz}` is positive definite.
    """

    def grad_z(z: Array, e: Array) -> Array:
        g: Array = jax.grad(
            lambda x: joint_linking_criterion(
                x, e, prob, item_weights, loss=loss, loss_params=loss_params
            )
        )(z)
        return g

    eye = jnp.eye(z_hat.shape[0], dtype=z_hat.dtype)
    h_zz = jax.jacfwd(grad_z, argnums=0)(z_hat, eta)
    h_zz = 0.5 * (h_zz + h_zz.T)
    h_finite = jnp.all(jnp.isfinite(h_zz))
    eigs = jnp.linalg.eigvalsh(jnp.where(h_finite, h_zz, eye))
    is_pd = h_finite & (eigs[0] > 1e-14)
    safe_h = jnp.where(is_pd, h_zz, eye)
    jac = -jnp.linalg.solve(safe_h, jax.jacfwd(grad_z, argnums=1)(z_hat, eta))
    return jac[: 2 * (prob.present.shape[0] - 1)], is_pd


# ---- Likelihood-based simultaneous linking (DESIGN.md §35.18) -----------------------------------


def likelihood_linking_parameters(eta: Array, prob: MultipleLinkingProblem, pairs: Array) -> Array:
    r"""Common-item parameters :math:`\gamma=(a_{jt},\,b_{jt}=-d_{jt}/a_{jt})` of every form.

    ``pairs`` is the int32 ``(n, 2)`` array of the (form, item) pairs with the item in the form
    (``np.argwhere(present)``: by form, then item); the result holds the ``n`` slopes followed by
    the ``n`` difficulties.
    """
    forms, items = pairs[:, 0], pairs[:, 1]
    xi = multiple_item_params(eta, prob)
    slope = xi[forms, items, 0]
    return jnp.concatenate([slope, -xi[forms, items, 1] / slope])


def likelihood_linking_criterion(
    c: Array,
    eta: Array,
    prob: MultipleLinkingProblem,
    pairs: Array,
    precision: Array,
) -> Array:
    r"""Profile criterion of likelihood-based simultaneous linking (Battauz, 2017).

    The common-item estimates of form :math:`t` in the IRT parameterization,
    :math:`\hat\gamma=(\hat a_{jt},\hat b_{jt})`, are taken as normal around the values implied
    by item parameters :math:`(\alpha_j,\beta_j)` on the base scale and the link
    :math:`\theta_{\text{base}}=A_t\theta_t+B_t`,

    .. math::
        a_{jt}=A_t\alpha_j,\qquad b_{jt}=\frac{\beta_j-B_t}{A_t},\qquad
        \hat\gamma\sim N\big(\gamma(\alpha,\beta,c),\,\mathbf V\big),

    with a fixed covariance :math:`\mathbf V` (the estimates' own). For given constants
    :math:`c=(A_{-\text{base}},B_{-\text{base}})` the mean is linear in :math:`(\alpha,\beta)`,
    :math:`\gamma=\mathbf X(c)(\alpha,\beta)+\mathbf o(c)`, so they are profiled out by
    generalized least squares, and the criterion is the weighted residual sum of squares

    .. math::
        F(c)=\mathbf r^\top\mathbf W\mathbf r,\qquad
        \mathbf r=\hat\gamma-\mathbf o-\mathbf X(\mathbf X^\top\mathbf W\mathbf X)^{-1}
            \mathbf X^\top\mathbf W(\hat\gamma-\mathbf o),

    which is :math:`-2` times the profile log-likelihood up to a constant when
    :math:`\mathbf W=\mathbf V^{-1}` (equateMultiple ``lik``, whose value is :math:`F/2` plus a
    constant) and equateMultiple's ``indlik`` criterion when :math:`\mathbf W=
    \operatorname{diag}(\mathbf V)^{-1}`. ``precision`` is :math:`\mathbf W` in the layout of
    :func:`likelihood_linking_parameters`, whose ``pairs`` it takes. Returns ``NaN`` if any
    :math:`A_t\le0`.
    """
    n_forms, n_items = prob.present.shape
    forms, items = pairs[:, 0], pairs[:, 1]
    n_pairs = pairs.shape[0]
    a_all, b_all = multiple_constants(c, n_forms, prob.base)
    valid = jnp.all(a_all > 0.0)
    a_form = jnp.where(valid, a_all, 1.0)[forms]
    b_form = b_all[forms]
    gamma = likelihood_linking_parameters(eta, prob, pairs)
    rows = jnp.arange(n_pairs)
    design = jnp.zeros((2 * n_pairs, 2 * n_items), dtype=gamma.dtype)
    design = design.at[rows, items].set(a_form)
    design = design.at[n_pairs + rows, n_items + items].set(1.0 / a_form)
    offset = jnp.concatenate([jnp.zeros((n_pairs,), dtype=gamma.dtype), -b_form / a_form])
    y = gamma - offset
    weighted_design = precision @ design
    coef = jnp.linalg.solve(design.T @ weighted_design, weighted_design.T @ y)
    resid = y - design @ coef
    return jnp.where(valid, resid @ (precision @ resid), jnp.nan)


def solve_likelihood_linking(
    prob: MultipleLinkingProblem,
    eta: Array,
    pairs: Array,
    precision: Array,
    c0: Array,
    *,
    tol: float | Array = 1e-10,
    max_iter: int | Array = 200,
) -> tuple[Array, Array, Array, Array, Array]:
    """Minimize :func:`likelihood_linking_criterion` by :func:`newton_minimize`."""

    def criterion_at(c: Array) -> Array:
        return likelihood_linking_criterion(c, eta, prob, pairs, precision)

    return newton_minimize(criterion_at, c0, tol=tol, max_iter=max_iter)


def likelihood_linking_jacobian(
    c_hat: Array,
    eta: Array,
    prob: MultipleLinkingProblem,
    pairs: Array,
    precision: Array,
) -> tuple[Array, Array]:
    r"""Jacobian of the likelihood-based constants with respect to the item parameters.

    :math:`\partial\hat c/\partial\eta^\top=-H_{cc}^{-1}H_{c\eta}` with the weight matrix held
    fixed (Battauz, 2017; equateMultiple with ``obsinf = FALSE``); also returns whether
    :math:`H_{cc}` is positive definite.
    """

    def grad_c(c: Array, e: Array) -> Array:
        g: Array = jax.grad(lambda x: likelihood_linking_criterion(x, e, prob, pairs, precision))(c)
        return g

    eye = jnp.eye(c_hat.shape[0], dtype=c_hat.dtype)
    h_cc = jax.jacfwd(grad_c, argnums=0)(c_hat, eta)
    h_cc = 0.5 * (h_cc + h_cc.T)
    h_finite = jnp.all(jnp.isfinite(h_cc))
    eigs = jnp.linalg.eigvalsh(jnp.where(h_finite, h_cc, eye))
    is_pd = h_finite & (eigs[0] > 1e-14)
    safe_h = jnp.where(is_pd, h_cc, eye)
    jac = -jnp.linalg.solve(safe_h, jax.jacrev(grad_c, argnums=1)(c_hat, eta))
    return jac, is_pd


# ---- Simultaneous linking of multidimensional forms (DESIGN.md §35.16) -------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class MultidimMultipleLinkingProblem:
    r"""Static-shape pytree of a simultaneous multidimensional linking problem (Core pytree).

    The common items are dichotomous with :math:`D` slopes,
    :math:`P(\boldsymbol\theta)=g+(u-g)\,\sigma(\mathbf a^\top\boldsymbol\theta+d)`. Arrays are
    indexed ``[form, item]`` over the items in at least two forms.

    Attributes
    ----------
    fixed : Array, shape (T, I, D + 3)
        Values of :math:`(\mathbf a, d, g, u)` used where a parameter is fixed or the item absent.
    free_index : Array, shape (T, I, D + 3)
        Int32 index into the concatenated free-parameter vector ``eta`` (``-1`` if fixed).
    present : Array, shape (T, I)
        1 where the item is in the form, else 0.
    nodes : Array, shape (T, Q, D)
        Quadrature nodes of each form on its own scale.
    weights : Array, shape (T, Q)
        Quadrature weights of each form (summing to 1; padded with zeros).
    base : int
        Static index of the base form (:math:`\mathbf A=\mathbf I`, :math:`\boldsymbol\beta=0`).
    transformation : {"diagonal", "orthogonal", "oblique"}
        Static family of every :math:`\mathbf A_t` (DESIGN.md §19).
    """

    fixed: Array
    free_index: Array
    present: Array
    nodes: Array
    weights: Array
    base: int = field(metadata={"static": True})
    transformation: LinkTransformation = field(metadata={"static": True})


def multidim_multiple_transformations(
    c: Array, n_forms: int, base: int, n_factors: int, transformation: LinkTransformation
) -> tuple[Array, Array, Array]:
    r"""Return :math:`(\mathbf A_t)`, :math:`(\boldsymbol\beta_t)` and validity from ``c``.

    ``c`` concatenates the parameters :math:`c_t` (:func:`unpack_transformation`) of the forms
    other than ``base`` in order; the base form has :math:`(\mathbf I,\mathbf 0)`.
    """
    d = n_factors
    width = n_transformation_params(d, transformation)
    a_list: list[Array] = []
    b_list: list[Array] = []
    valid = jnp.asarray(True)
    k = 0
    for t in range(n_forms):
        if t == base:
            a_list.append(jnp.eye(d, dtype=c.dtype))
            b_list.append(jnp.zeros((d,), dtype=c.dtype))
            continue
        a_mat, beta, ok = unpack_transformation(c[k * width : (k + 1) * width], d, transformation)
        a_list.append(a_mat)
        b_list.append(beta)
        valid = valid & ok
        k += 1
    return jnp.stack(a_list), jnp.stack(b_list), valid


def multidim_multiple_constants(
    c: Array, n_forms: int, base: int, n_factors: int, transformation: LinkTransformation
) -> Array:
    r"""Stacked :math:`(\operatorname{vec}\mathbf A_t,\boldsymbol\beta_t)` of the non-base forms."""
    a_mats, betas, _ = multidim_multiple_transformations(
        c, n_forms, base, n_factors, transformation
    )
    others = [t for t in range(n_forms) if t != base]
    return jnp.concatenate([jnp.concatenate([a_mats[t].reshape(-1), betas[t]]) for t in others])


def multidim_multiple_linking_criterion(
    c: Array,
    eta: Array,
    prob: MultidimMultipleLinkingProblem,
    *,
    method: LinkMethod,
) -> Array:
    r"""Simultaneous multidimensional Haebara or Stocking–Lord criterion (DESIGN.md §35.16).

    With :math:`\boldsymbol\theta_{\text{base}}=\mathbf A_t\boldsymbol\theta_t+\boldsymbol\beta_t`,
    the common-item slopes of form :math:`t` are put on the base scale and averaged over the forms
    :math:`\mathcal T_j` containing item :math:`j`, and so are the points
    :math:`\mathbf p_{jt}=-d_{jt}\mathbf a_{jt}/\|\mathbf a_{jt}\|^2` of the hyperplanes
    :math:`\mathbf a_{jt}^\top\boldsymbol\theta+d_{jt}=0` (Reckase's multidimensional difficulty
    point):

    .. math::
        \mathbf a_j^*=\frac1{|\mathcal T_j|}\sum_{t\in\mathcal T_j}
        \mathbf A_t^{-\top}\mathbf a_{jt},\qquad
        \mathbf q_j^*=\frac1{|\mathcal T_j|}\sum_{t\in\mathcal T_j}(\mathbf A_t\mathbf p_{jt}
        +\boldsymbol\beta_t),\qquad d_j^*=-\mathbf a_j^{*\top}\mathbf q_j^*.

    On form :math:`t`'s scale the synthetic item has slopes :math:`\mathbf A_t^\top\mathbf a_j^*`,
    intercept :math:`d_j^*+\mathbf a_j^{*\top}\boldsymbol\beta_t` and the form's own asymptotes;
    the Haebara and Stocking–Lord sums of :func:`multiple_linking_criterion` compare it with the
    form's own item at the form's nodes. For :math:`D=1`, :math:`p_{jt}=b_{jt}` and this is the
    criterion of Battauz (2017). Returns ``NaN`` for an invalid ``c``.
    """
    n_forms = prob.present.shape[0]
    d = prob.nodes.shape[2]
    a_mats, betas, valid = multidim_multiple_transformations(
        c, n_forms, prob.base, d, prob.transformation
    )
    xi = _expand(eta, prob.fixed, prob.free_index)
    slopes, intercept = xi[..., :d], xi[..., d]
    lower, upper = xi[..., d + 1], xi[..., d + 2]
    present = prob.present
    count = jnp.sum(present, axis=0)
    norm2 = jnp.sum(slopes**2, axis=2)
    safe_norm2 = jnp.where(present > 0, norm2, 1.0)
    points = -(intercept / safe_norm2)[..., None] * slopes  # (T, I, D)
    a_inv_t = jnp.swapaxes(jnp.linalg.inv(a_mats), 1, 2)  # A_t^{-T}
    base_slopes = jnp.einsum("tkl,til->tik", a_inv_t, slopes)
    base_points = jnp.einsum("tkl,til->tik", a_mats, points) + betas[:, None, :]
    weight = (present / count[None, :])[..., None]
    slope_star = jnp.sum(weight * base_slopes, axis=0)  # (I, D)
    point_star = jnp.sum(weight * base_points, axis=0)
    intercept_star = -jnp.sum(slope_star * point_star, axis=1)  # (I,)
    back_slopes = jnp.einsum("tlk,il->tik", a_mats, slope_star)  # A_t^T a*
    back_intercept = intercept_star[None, :] + betas @ slope_star.T  # (T, I)
    own_lp = jnp.einsum("tqd,tid->tqi", prob.nodes, slopes) + intercept[:, None, :]
    syn_lp = jnp.einsum("tqd,tid->tqi", prob.nodes, back_slopes) + back_intercept[:, None, :]
    span = (upper - lower)[:, None, :]
    own = lower[:, None, :] + span * jax.nn.sigmoid(own_lp)
    synthetic = lower[:, None, :] + span * jax.nn.sigmoid(syn_lp)
    diff = (own - synthetic) * present[:, None, :]
    if method == "haebara":
        val = 2.0 * jnp.sum(prob.weights * jnp.sum(diff**2, axis=2))
    else:
        val = jnp.sum(prob.weights * jnp.sum(diff, axis=2) ** 2)
    return jnp.where(valid, val, jnp.nan)


def solve_multidim_multiple_linking(
    prob: MultidimMultipleLinkingProblem,
    eta: Array,
    c0: Array,
    *,
    method: LinkMethod,
    tol: float | Array = 1e-10,
    max_iter: int | Array = 200,
) -> tuple[Array, Array, Array, Array, Array]:
    """Minimize :func:`multidim_multiple_linking_criterion` by :func:`newton_minimize`."""

    def criterion_at(c: Array) -> Array:
        return multidim_multiple_linking_criterion(c, eta, prob, method=method)

    return newton_minimize(criterion_at, c0, tol=tol, max_iter=max_iter)


def multidim_multiple_linking_jacobian(
    c_hat: Array, eta: Array, prob: MultidimMultipleLinkingProblem, *, method: LinkMethod
) -> tuple[Array, Array]:
    r"""Jacobian of the stacked :math:`\kappa_t` of the non-base forms with respect to ``eta``.

    :math:`G\,(-H_{cc}^{-1}H_{c\eta})` (Ogasawara, 2001) with
    :math:`G=\partial\kappa/\partial c^\top`; also returns whether :math:`H_{cc}` is positive
    definite.
    """

    def grad_c(c: Array, e: Array) -> Array:
        g: Array = jax.grad(
            lambda x: multidim_multiple_linking_criterion(x, e, prob, method=method)
        )(c)
        return g

    eye = jnp.eye(c_hat.shape[0], dtype=c_hat.dtype)
    h_cc = jax.jacfwd(grad_c, argnums=0)(c_hat, eta)
    h_cc = 0.5 * (h_cc + h_cc.T)
    h_finite = jnp.all(jnp.isfinite(h_cc))
    eigs = jnp.linalg.eigvalsh(jnp.where(h_finite, h_cc, eye))
    is_pd = h_finite & (eigs[0] > 1e-14)
    safe_h = jnp.where(is_pd, h_cc, eye)
    jac_c = -jnp.linalg.solve(safe_h, jax.jacrev(grad_c, argnums=1)(c_hat, eta))
    n_forms = prob.present.shape[0]
    d = prob.nodes.shape[2]
    g_mat = jax.jacfwd(
        lambda x: multidim_multiple_constants(x, n_forms, prob.base, d, prob.transformation)
    )(c_hat)
    return g_mat @ jac_c, is_pd
