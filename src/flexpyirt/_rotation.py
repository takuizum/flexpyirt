r"""Analytic rotation kernels: gradient projection (GPA) with autodiff gradients (DESIGN.md §41.6).

Pure JAX functions of a loading matrix :math:`\mathbf A` (:math:`J\times D`). The orthogonal
rotation is :math:`\boldsymbol\Lambda=\mathbf A\mathbf T` with :math:`\mathbf T^\top\mathbf T=
\mathbf I` (Jennrich, 2001); the oblique one is :math:`\boldsymbol\Lambda=\mathbf A\mathbf
T^{-\top}`, :math:`\boldsymbol\Phi=\mathbf T^\top\mathbf T`, with unit-length columns of
:math:`\mathbf T` (Jennrich, 2002). Both minimize a criterion :math:`Q(\boldsymbol\Lambda)` by
GPArotation's ``GPForth`` / ``GPFoblq`` iteration (Bernaards & Jennrich, 2005), with the gradient
:math:`\partial f/\partial\mathbf T` of :math:`f(\mathbf T)=Q(\boldsymbol\Lambda(\mathbf T))`
taken by ``jax.grad``.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

__all__ = [
    "CRITERIA",
    "GPAResult",
    "criterion",
    "gpa",
    "oblique_loadings",
    "orthogonal_loadings",
]

# Step-halving attempts per GPA iteration (GPArotation: 0..10).
_N_HALVINGS = 11


def _quartimax(lam: Array, _: Array) -> Array:
    r""":math:`Q=-\tfrac14\sum_{jm}\lambda_{jm}^4` (GPArotation ``vgQ.quartimax``)."""
    return -jnp.sum(lam**4) / 4.0


def _varimax(lam: Array, _: Array) -> Array:
    r"""Varimax, :math:`Q=-\tfrac14\sum_{jm}(\lambda_{jm}^2-\overline{\lambda^2_{\cdot m}})^2`.

    Kaiser (1958).

    GPArotation ``vgQ.varimax``.
    """
    sq = lam**2
    centered = sq - jnp.mean(sq, axis=0, keepdims=True)
    return -jnp.sum(centered**2) / 4.0


def _oblimin(lam: Array, args: Array) -> Array:
    r"""Oblimin, :math:`Q=\tfrac14\sum_{jm}\lambda_{jm}^2\,x_{jm}`.

    With :math:`x_{jm}=\sum_{k\ne m}\lambda_{jk}^2`.

    Centered over items by :math:`\gamma/J` times the column sums when :math:`\gamma\ne0`
    (Jennrich & Sampson, 1966; GPArotation ``vgQ.oblimin``); ``args[0]`` is :math:`\gamma`.
    """
    sq = lam**2
    other = jnp.sum(sq, axis=1, keepdims=True) - sq
    other = other - (args[0] / lam.shape[0]) * jnp.sum(other, axis=0, keepdims=True)
    return jnp.sum(sq * other) / 4.0


def _geomin(lam: Array, args: Array) -> Array:
    r""":math:`Q=\sum_j\big(\prod_m(\lambda_{jm}^2+\delta)\big)^{1/D}` (Yates, 1987).

    GPArotation ``vgQ.geomin``; ``args[0]`` is :math:`\delta`.
    """
    return jnp.sum(jnp.exp(jnp.mean(jnp.log(lam**2 + args[0]), axis=1)))


def _target(lam: Array, args: Array) -> Array:
    r"""Target, :math:`Q=\sum_{(j,m)\in W}(\lambda_{jm}-b_{jm})^2` over the specified entries.

    Browne (1972).

    GPArotation ``vgQ.target`` with NA entries left out; ``args`` stacks the target
    :math:`\mathbf B` (0 where unspecified) and the 0/1 mask :math:`W` of specified entries.
    """
    target, mask = args[0], args[1]
    return jnp.sum(mask * (lam - target) ** 2)


CRITERIA: dict[str, Callable[[Array, Array], Array]] = {
    "quartimax": _quartimax,
    "varimax": _varimax,
    "oblimin": _oblimin,
    "geomin": _geomin,
    "target": _target,
}


def orthogonal_loadings(a: Array, t: Array) -> Array:
    r""":math:`\boldsymbol\Lambda=\mathbf A\mathbf T` (orthogonal rotation)."""
    return a @ t


def oblique_loadings(a: Array, t: Array) -> Array:
    r""":math:`\boldsymbol\Lambda=\mathbf A\mathbf T^{-\top}` (oblique rotation)."""
    out: Array = jnp.linalg.solve(t, a.T).T
    return out


def criterion(name: str, oblique: bool, a: Array, t: Array, args: Array) -> Array:
    r"""Return :math:`f(\mathbf T)=Q(\boldsymbol\Lambda(\mathbf T))` for criterion ``name``."""
    lam = oblique_loadings(a, t) if oblique else orthogonal_loadings(a, t)
    value: Array = CRITERIA[name](lam, args)
    return value


def _project(t: Array, g: Array, oblique: bool) -> Array:
    """Project the gradient onto the tangent space at ``t`` (GPForth / GPFoblq)."""
    if oblique:
        return g - t * jnp.sum(t * g, axis=0, keepdims=True)
    m = t.T @ g
    return g - t @ (0.5 * (m + m.T))


def _retract(x: Array, oblique: bool) -> Array:
    """Map ``x`` back to the constraint set: unit columns (oblique) or the polar factor."""
    if oblique:
        return x / jnp.sqrt(jnp.sum(x**2, axis=0, keepdims=True))
    u, _, vt = jnp.linalg.svd(x, full_matrices=False)
    return u @ vt


class GPAResult(NamedTuple):
    """Result of :func:`gpa` (arrays; the public wrapper builds the tables)."""

    t: Array
    value: Array
    gradient_norm: Array
    n_iter: Array
    converged: Array


@partial(jax.jit, static_argnames=("name", "oblique", "max_iter"))
def gpa(
    a: Array,
    t0: Array,
    args: Array,
    *,
    name: str,
    oblique: bool,
    tol: float,
    max_iter: int,
) -> GPAResult:
    r"""Minimize :math:`Q(\boldsymbol\Lambda(\mathbf T))` by gradient projection from ``t0``.

    Each iteration doubles the step :math:`\alpha`, then halves it (at most 11 times) until
    :math:`f(\mathbf T_{\text{new}})<f(\mathbf T)-\tfrac12\lVert\mathbf G_p\rVert_F^2\alpha`, with
    :math:`\mathbf T_{\text{new}}` the retraction of :math:`\mathbf T-\alpha\mathbf G_p`
    (Bernaards & Jennrich, 2005, the ``"gpa"`` algorithm of GPArotation). It stops when
    :math:`\lVert\mathbf G_p\rVert_F<` ``tol`` or after ``max_iter`` iterations.
    """
    f = partial(criterion, name, oblique, a)
    value_and_grad = jax.value_and_grad(lambda t: f(t, args))

    def outer_cond(state: Any) -> Array:
        _, _, _, _, s, it = state
        out: Array = (s >= tol) & (it < max_iter)
        return out

    def outer_body(state: Any) -> Any:
        t, val, g, alpha, s, it = state
        gp = _project(t, g, oblique)
        alpha = 2.0 * alpha

        def inner_cond(inner: Any) -> Array:
            _, val_new, _, al, k = inner
            accepted = val - val_new > 0.5 * s**2 * al
            out: Array = (~accepted) & (k < _N_HALVINGS)
            return out

        def inner_body(inner: Any) -> Any:
            _, _, _, al, k = inner
            al = 0.5 * al
            t_new = _retract(t - al * gp, oblique)
            val_new, g_new = value_and_grad(t_new)
            return t_new, val_new, g_new, al, k + 1

        t_new = _retract(t - alpha * gp, oblique)
        val_new, g_new = value_and_grad(t_new)
        t_new, val_new, g_new, alpha, _ = jax.lax.while_loop(
            inner_cond, inner_body, (t_new, val_new, g_new, alpha, jnp.asarray(1))
        )
        s_new = jnp.linalg.norm(_project(t_new, g_new, oblique))
        return t_new, val_new, g_new, alpha, s_new, it + 1

    val0, g0 = value_and_grad(t0)
    s0 = jnp.linalg.norm(_project(t0, g0, oblique))
    t, val, _, _, s, it = jax.lax.while_loop(
        outer_cond,
        outer_body,
        (t0, val0, g0, jnp.asarray(1.0, dtype=a.dtype), s0, jnp.asarray(0)),
    )
    return GPAResult(t=t, value=val, gradient_norm=s, n_iter=it, converged=s < tol)


def tangent_basis(t: Array, oblique: bool) -> Array:
    r"""Return the fixed basis of the local coordinates :math:`\mathbf c` of ``t`` (§41.7).

    Oblique: for each column :math:`\mathbf t_m`, an orthonormal basis :math:`\mathbf B_m`
    (:math:`D\times(D-1)`) of its orthogonal complement, stacked as ``(D, D, D - 1)``.
    Orthogonal: an empty placeholder (the coordinates are the :math:`D(D-1)/2` entries of a
    skew-symmetric matrix).
    """
    d = t.shape[0]
    if not oblique:
        return jnp.zeros((0,), dtype=t.dtype)
    bases = []
    for m in range(d):
        q, _ = jnp.linalg.qr(t[:, m : m + 1], mode="complete")
        bases.append(q[:, 1:])
    return jnp.stack(bases)


def local_rotation(t: Array, basis: Array, c: Array, oblique: bool) -> Array:
    r"""Return :math:`\mathbf T(\mathbf c)`, with :math:`\mathbf T(\mathbf 0)=` ``t``.

    Orthogonal: :math:`\mathbf T\exp(\mathbf S(\mathbf c))`, :math:`\mathbf S` skew-symmetric
    with upper triangle :math:`\mathbf c`. Oblique: column :math:`m` is
    :math:`(\mathbf t_m+\mathbf B_m\mathbf c_m)/\lVert\mathbf t_m+\mathbf B_m\mathbf c_m\rVert`,
    :math:`\mathbf c_m` the :math:`m`-th block of :math:`D-1` coordinates.
    """
    d = t.shape[0]
    if oblique:
        steps = jnp.einsum("mij,mj->im", basis, c.reshape(d, d - 1))
        moved = t + steps
        out: Array = moved / jnp.linalg.norm(moved, axis=0, keepdims=True)
        return out
    upper = jnp.triu_indices(d, k=1)
    skew = jnp.zeros((d, d), dtype=t.dtype).at[upper].set(c)
    rotated: Array = t @ jax.scipy.linalg.expm(skew - skew.T)
    return rotated


def n_local(d: int, oblique: bool) -> int:
    """Return the number of local coordinates, :math:`D(D-1)` (oblique) or :math:`D(D-1)/2`."""
    return d * (d - 1) if oblique else d * (d - 1) // 2


@partial(jax.jit, static_argnames=("name", "oblique"))
def local_derivatives(
    a: Array, t: Array, basis: Array, args: Array, *, name: str, oblique: bool
) -> tuple[Array, Array, Array]:
    r"""Return the gradient and Hessian of :math:`f(\mathbf c)` at :math:`\mathbf c=\mathbf 0`.

    Also the norm of the projected gradient at ``t``.
    """
    k = n_local(t.shape[0], oblique)

    def f_local(c: Array) -> Array:
        return criterion(name, oblique, a, local_rotation(t, basis, c, oblique), args)

    zero = jnp.zeros(k, dtype=a.dtype)
    g = jax.grad(f_local)(zero)
    h = jax.hessian(f_local)(zero)
    g_t = jax.grad(lambda tt: criterion(name, oblique, a, tt, args))(t)
    return g, h, jnp.linalg.norm(_project(t, g_t, oblique))


def newton_polish(
    a: Array, t: Array, args: Array, *, name: str, oblique: bool, tol: float, max_steps: int = 8
) -> tuple[Array, Array, bool]:
    r"""Refine a GPA solution by Newton steps in local coordinates (DESIGN.md §41.6).

    GPA's sufficient-decrease test stops making progress once the decrease is at rounding level
    (projected gradient about :math:`10^{-8}`); Newton steps
    :math:`\mathbf c=-\mathbf H^{-1}\mathbf g` on :math:`f(\mathbf c)` converge quadratically
    from there. A step is kept only when it lowers the projected gradient norm; a Hessian that is
    not positive definite stops the refinement. Returns ``(t, gradient_norm, improved)``.
    """
    basis = tangent_basis(t, oblique)
    g, h, s = local_derivatives(a, t, basis, args, name=name, oblique=oblique)
    improved = False
    for _ in range(max_steps):
        if float(s) < tol:
            break
        try:
            chol = jnp.linalg.cholesky(h)
        except Exception:  # pragma: no cover - jnp returns NaN instead of raising
            break
        if not bool(jnp.all(jnp.isfinite(chol))):
            break
        step = -jax.scipy.linalg.cho_solve((chol, True), g)
        t_new = local_rotation(t, basis, step, oblique)
        basis_new = tangent_basis(t_new, oblique)
        g_new, h_new, s_new = local_derivatives(
            a, t_new, basis_new, args, name=name, oblique=oblique
        )
        if not float(s_new) < float(s):
            break
        t, basis, g, h, s, improved = t_new, basis_new, g_new, h_new, s_new, True
    return t, s, improved
