r"""Delta-method standard errors of rotated loadings (DESIGN.md §41.7).

The rotation :math:`\hat{\mathbf T}` minimizes :math:`f(\mathbf T;\boldsymbol\eta)` over its
constraint set, where :math:`\boldsymbol\eta` are the free parameters of the unrotated fit. In
the local coordinates :math:`\mathbf c` of :func:`flexpyirt._rotation.local_rotation`,
:math:`\nabla_{\mathbf c}f(\hat{\mathbf c}(\boldsymbol\eta);\boldsymbol\eta)=\mathbf 0`, so by the
implicit function theorem

.. math::
    \frac{\partial\hat{\mathbf c}}{\partial\boldsymbol\eta}=-\mathbf H_{cc}^{-1}\mathbf H_{c\eta}

(Jennrich, 1973, for the same delta method in factor analysis). The covariance of a rotated
quantity :math:`g(\hat{\mathbf c}(\boldsymbol\eta),\boldsymbol\eta)` is
:math:`\mathbf J\,\widehat{\mathrm{Cov}}(\hat{\boldsymbol\eta})\mathbf J^\top` with
:math:`\mathbf J=\partial g/\partial\boldsymbol\eta+(\partial g/\partial\mathbf c)
(\partial\hat{\mathbf c}/\partial\boldsymbol\eta)`, all derivatives by JAX. Promax is
differentiated through its closed form after the implicit varimax step.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax import Array

from flexpyirt import _rotation
from flexpyirt._compile import LATENT_ITEM
from flexpyirt._exploratory import nominal_scale, scale_terms, slope_scales
from flexpyirt.errors import FlexpyirtWarning, SpecificationError
from flexpyirt.rotation import Rotation, _promax

if TYPE_CHECKING:
    from flexpyirt.result import FitResult

__all__ = ["rotated_standard_errors"]

_SCALE = 1.702


def _slope_map(fit: FitResult) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return fixed slopes ``(J, D)`` and the (item, factor, free_id) of the free slopes."""
    model = fit._model
    params = fit.parameters
    rows = params[params["item"] != LATENT_ITEM]
    col_of = {name: j for j, name in enumerate(model.item_names)}
    fixed = np.zeros((len(model.item_names), model.n_factors))
    js, ms, ids = [], [], []
    for item, param, est, free, fid in zip(
        rows["item"], rows["param"], rows["estimate"], rows["free"], rows["free_id"], strict=True
    ):
        if not (param.startswith("a") and param[1:].isdigit()):
            continue
        j, m = col_of[item], int(param[1:]) - 1
        if free:
            js.append(j)
            ms.append(m)
            ids.append(int(fid))
        else:
            fixed[j, m] = float(est)
    return fixed, np.array(js, dtype=int), np.array(ms, dtype=int), np.array(ids, dtype=int)


def _standardized(slopes: Array, scales: Array) -> Array:
    scaled = slopes * scales[:, None] / _SCALE
    return scaled / jnp.sqrt(1.0 + jnp.sum(scaled**2, axis=1, keepdims=True))


def rotated_standard_errors(
    fit: FitResult, rot: Rotation | None
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame]:
    """Return SEs of the pattern loadings, the factor correlations (oblique) and the slopes."""
    if fit.vcov is None:
        raise SpecificationError(
            "Standard errors of rotated loadings need a fit with a covariance matrix "
            "(fit(..., se='oakes'))."
        )
    model = fit._model
    d = model.n_factors
    items = pd.Index(model.item_names)
    factors = pd.Index(model.factor_names)
    fixed, js, ms, ids = _slope_map(fit)
    eta_hat = jnp.asarray(np.asarray(fit._eta, dtype=float))
    vcov = np.asarray(fit.vcov, dtype=float)

    def slopes_of(eta: Array) -> Array:
        return jnp.asarray(fixed).at[js, ms].set(eta[ids])

    base_scales = jnp.asarray(slope_scales(fit))
    # Nominal items: the multiplier depends on the estimated scoring function (mirt's Lambdas()).
    nominal_terms = scale_terms(fit)

    def scales_of(eta: Array) -> Array:
        scales = base_scales
        for j, n_cat, values, free, free_ids in nominal_terms:
            interior = jnp.asarray(values).at[np.flatnonzero(free)].set(eta[free_ids])
            scales = scales.at[j].set(nominal_scale(n_cat, interior, jnp))
        return scales

    def lam_of(eta: Array) -> Array:
        return _standardized(slopes_of(eta), scales_of(eta))

    if rot is None:
        jac = np.asarray(
            jax.jacfwd(lambda e: jnp.concatenate([lam_of(e).ravel(), slopes_of(e).ravel()]))(
                eta_hat
            )
        )
        cov = jac @ vcov @ jac.T
        se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
        n = len(items) * d
        return (
            pd.DataFrame(se[:n].reshape(-1, d), index=items, columns=factors),
            None,
            pd.DataFrame(se[n:].reshape(-1, d), index=items, columns=factors),
        )

    oblique = rot.oblique
    sign = jnp.asarray(rot.reflection)
    args = jnp.asarray(rot.criterion_args)
    name = rot.criterion_name
    lam_hat = np.asarray(lam_of(eta_hat))

    def rotation_input(eta: Array) -> Array:
        lam = lam_of(eta)
        if rot.normalize:
            lam = lam / jnp.sqrt(jnp.sum(lam**2, axis=1, keepdims=True))
        return lam

    if rot.method == "promax":
        # The implicit step is the Kaiser-normalized varimax under promax.
        h = np.sqrt((lam_hat**2).sum(axis=1))
        t_v, _, _ = _promax_varimax(lam_hat / h[:, None])
        t_hat = jnp.asarray(t_v)
        crit_oblique = False
    else:
        # rot.rotation_matrix is reflected; the minimizer of the criterion is T S (S = S^-1).
        t_hat = jnp.asarray(rot.rotation_matrix) * sign
        crit_oblique = oblique
    basis = _rotation.tangent_basis(t_hat, crit_oblique)
    k = _rotation.n_local(d, crit_oblique)

    def frame(c: Array) -> Array:
        return _rotation.local_rotation(t_hat, basis, c, crit_oblique)

    def f(c: Array, eta: Array) -> Array:
        return _rotation.criterion(name, crit_oblique, rotation_input(eta), frame(c), args)

    def outputs(c: Array, eta: Array) -> Array:
        t = frame(c)
        lam, slopes = lam_of(eta), slopes_of(eta)
        if rot.method == "promax":
            x = lam @ t
            power = x * jnp.abs(x) ** (rot.kappa - 1.0)
            u = jnp.linalg.solve(x.T @ x, x.T @ power)
            u = u * jnp.sqrt(jnp.diag(jnp.linalg.inv(u.T @ u)))[None, :]
            transform = t @ u
            phi = jnp.linalg.inv(transform) @ jnp.linalg.inv(transform).T
        elif oblique:
            transform = jnp.linalg.inv(t).T
            phi = t.T @ t
        else:
            transform = t
            phi = jnp.eye(d)
        pattern = (lam @ transform) * sign
        rotated = (slopes @ transform) * sign
        phi = phi * jnp.outer(sign, sign)
        upper = jnp.triu_indices(d, k=1)
        return jnp.concatenate([pattern.ravel(), phi[upper], rotated.ravel()])

    zero = jnp.zeros(k)
    h_cc = np.asarray(jax.hessian(f, argnums=0)(zero, eta_hat))
    h_ce = np.asarray(jax.jacfwd(jax.grad(f, argnums=0), argnums=1)(zero, eta_hat))
    eig = np.linalg.eigvalsh(0.5 * (h_cc + h_cc.T))
    n_out = 2 * len(items) * d + d * (d - 1) // 2
    if not np.all(eig > 1e-10 * max(1.0, float(np.abs(eig).max()))):
        warnings.warn(
            "The rotation criterion has no strict local minimum at the solution (singular "
            "Hessian); standard errors of the rotated loadings are NaN.",
            FlexpyirtWarning,
            stacklevel=3,
        )
        se = np.full(n_out, np.nan)
    else:
        dc = -np.linalg.solve(h_cc, h_ce)
        j_eta = np.asarray(jax.jacfwd(outputs, argnums=1)(zero, eta_hat))
        j_c = np.asarray(jax.jacfwd(outputs, argnums=0)(zero, eta_hat))
        jac = j_eta + j_c @ dc
        cov = jac @ vcov @ jac.T
        se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    n = len(items) * d
    n_phi = d * (d - 1) // 2
    pattern_se = pd.DataFrame(se[:n].reshape(-1, d), index=items, columns=factors)
    slope_se = pd.DataFrame(se[n + n_phi :].reshape(-1, d), index=items, columns=factors)
    phi_se = None
    if oblique:
        mat = np.zeros((d, d))
        upper = np.triu_indices(d, k=1)
        mat[upper] = se[n : n + n_phi]
        mat = mat + mat.T
        phi_se = pd.DataFrame(mat, index=factors, columns=factors)
    return pattern_se, phi_se, slope_se


def _promax_varimax(a_normalized: np.ndarray) -> tuple[np.ndarray, bool, int]:
    """Varimax rotation matrix of Kaiser-normalized loadings (the first step of promax)."""
    from flexpyirt.rotation import _run_gpa

    t, _, conv, n_iter, _ = _run_gpa(
        a_normalized,
        "varimax",
        False,
        np.array([0.0]),
        np.eye(a_normalized.shape[1])[None],
        1e-10,
        10_000,
    )
    return t, conv, n_iter


# Kept for reference by tests: promax's T from the public implementation.
promax_rotation = _promax
