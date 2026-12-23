r"""Stochastic optimisation by MALA with minibatches (Oka, Chen & Moustaki, 2025; DESIGN.md §46).

The latent traits are drawn by the Metropolis-adjusted Langevin algorithm of
:mod:`flexpyirt._mhrm`, and the parameters move along the first-order stochastic gradient of the
complete-data log-likelihood of a batch :math:`S` of persons,

.. math::
    \boldsymbol\eta\leftarrow\boldsymbol\eta+\frac{\gamma_t}{B}\operatorname{clip}\Big(
    \mathbf C^{-1}\frac1n\sum_{i\in S}\nabla_{\boldsymbol\eta}\ell_i(\boldsymbol\theta_i;
    \boldsymbol\eta),\pm1\Big),

with :math:`\mathbf C` a running complete-data information per person (the diagonal for the item
parameters, the whole block for the latent distribution) and :math:`B` the number of batches of
an epoch.

One jit-compiled kernel advances one epoch (a pass over a random permutation of the persons cut
into batches); :func:`fit_somala` runs the epochs from Python, averages the iterates and decides
convergence. The problem pytree, the feasibility safeguard, the Louis standard errors and the
result are those of MH-RM (DESIGN.md §42).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax import Array

from flexpyirt import _progress, _verbose
from flexpyirt._compile import Prepared
from flexpyirt._mhrm import (
    _INITIAL_SCALE,
    _WARMUP_STEPS,
    LARGEST_FACTOR,
    _build,
    _feasible_jit,
    _Latent,
    _latent_values,
    _mala,
    _person_logjoint,
    _Static,
    _take_step,
    _warmup,
    complete_derivatives,
    finish,
    relative_rule_met,
    relative_statistic,
)
from flexpyirt.errors import ConvergenceWarning, SpecificationError

if TYPE_CHECKING:
    from flexpyirt.method import SOMALA
    from flexpyirt.model import Model
    from flexpyirt.quadrature import Quadrature
    from flexpyirt.result import FitResult

__all__ = ["fit_somala"]

# Smallest per-person curvature used to scale a step (a parameter with almost no information).
_MIN_CURVATURE = 1e-2
# MALA steps per cycle of the Louis stage (the fit itself takes ``n_steps`` per batch).
_SE_STEPS = 5
# Newton steps of the complete-data fit to the drawn traits (the starting values, DESIGN.md §46.7).
_START_STEPS = 25
# EM iterations and smallest uniqueness of the linear factor model of the start.
_LINEAR_STEPS = 500
_MIN_UNIQUENESS = 0.05


def batch_gradient(st: _Static, theta: Array, eta: Array) -> tuple[Array, Array]:
    r"""Return the mean complete-data log-likelihood of the persons of ``st`` and its gradient.

    :math:`\bar\ell=n^{-1}\sum_{i\in S}\ell_i(\boldsymbol\theta_i;\boldsymbol\eta)` and
    :math:`\mathbf g_S=\nabla_{\boldsymbol\eta}\bar\ell`. Under exact posterior draws
    :math:`\mathbf g_S` is unbiased for the per-person marginal score by Fisher's identity
    (the minibatch gradient of Oka, Chen & Moustaki, 2025, equation 18, divided by :math:`N`).
    """

    def mean_loglik(x: Array) -> Array:
        return jnp.mean(_person_logjoint(st, theta, x))

    value, grad = jax.value_and_grad(mean_loglik)(eta)
    return value, grad


def _latent_parameters(st: _Static) -> Array:
    """Return ``(n_free,)`` bool: the free parameters of the latent distribution."""
    lat = st.latent
    count = jnp.zeros((st.n_free,)).at[lat.safe_index].add(jnp.where(lat.free, 1.0, 0.0))
    return count > 0


def curvature(st: _Static, theta: Array, eta: Array) -> Array:
    r"""Return the per-person complete-data information used to scale a step, ``(n_free, n_free)``.

    :math:`\mathbf C=-n^{-1}\sum_{i\in S}\nabla^2_{\boldsymbol\eta}\ell_i` from
    :func:`flexpyirt._mhrm.complete_derivatives`, keeping the diagonal and the whole block of
    the parameters of the latent distribution; the other entries are zero. The correlations of
    many factors are strongly tied to each other in :math:`\ell_i` (through
    :math:`\boldsymbol\Sigma^{-1}`), so their diagonal alone understates the step along their
    common directions by orders of magnitude (DESIGN.md §46.4).
    """
    _, _, neg_hess = complete_derivatives(st, theta, eta)
    latent = _latent_parameters(st)
    keep = (latent[:, None] & latent[None, :]) | jnp.eye(st.n_free, dtype=bool)
    return jnp.where(keep, neg_hess, 0.0) / st.y.shape[0]


def complete_data_se(st: _Static, precond: np.ndarray) -> np.ndarray:
    r"""Return the complete-data standard errors, ``(n_free,)``.

    :math:`s_k=\sqrt{[\mathbf C^{-1}]_{kk}/N}`, where :math:`\mathbf C` is ``precond``
    (:func:`curvature`, per person) with the floor of :func:`scaled_direction` and :math:`N` the
    number of persons. They are smaller than the standard errors of the estimate, which also
    count the information lost with the traits (Louis, 1982), and cost nothing beyond the
    preconditioner.
    """
    latent = np.asarray(_latent_parameters(st))
    diagonal = np.diag(precond)
    floored = np.maximum(diagonal, _MIN_CURVATURE)
    matrix = precond + np.diag(np.where(latent, 0.0, floored - diagonal))
    try:
        np.linalg.cholesky(matrix)  # raises when the latent block is not positive definite
        variance = np.diag(np.linalg.inv(matrix))
    except np.linalg.LinAlgError:
        variance = 1.0 / floored
    out: np.ndarray = np.sqrt(variance / st.y.shape[0])
    return out


def relative_drift(iterates: np.ndarray, se: np.ndarray) -> np.ndarray:
    r"""Return the drift within a block of iterates in standard errors, ``(n_free,)``.

    :math:`(\bar\eta_{2k}-\bar\eta_{1k})/s_k`, the means of the second and the first half of the
    rows of ``iterates`` (the middle row of an odd number is left out) over ``se``.
    """
    half = iterates.shape[0] // 2
    out: np.ndarray = (iterates[-half:].mean(axis=0) - iterates[:half].mean(axis=0)) / se
    return out


def scaled_direction(st: _Static, precond: Array) -> Callable[[Array], Array]:
    r"""Return :math:`\mathbf g\mapsto\mathbf C^{-1}\mathbf g` for the preconditioner ``precond``.

    The diagonal entries of the item parameters are floored at ``_MIN_CURVATURE``. When the
    block of the latent distribution is not positive definite (possible far from the
    estimate), every parameter is divided by its floored diagonal instead.
    """
    latent = _latent_parameters(st)
    diagonal = jnp.diag(precond)
    floored = jnp.maximum(diagonal, _MIN_CURVATURE)
    matrix = precond + jnp.diag(jnp.where(latent, 0.0, floored - diagonal))
    chol = jnp.linalg.cholesky(matrix)
    definite = jnp.all(jnp.isfinite(chol))
    chol = jnp.where(definite, chol, jnp.eye(st.n_free, dtype=precond.dtype))

    def solve(grad: Array) -> Array:
        full = jax.scipy.linalg.cho_solve((chol, True), grad)
        out: Array = jnp.where(definite, full, grad / floored)
        return out

    return solve


_curvature = jax.jit(curvature)


def retract_correlations(lat: _Latent, eta: Array, target: Array) -> Array:
    r"""Return ``target`` with each group's correlations moved along Cholesky rows.

    For a group whose correlations are all free, with :math:`\mathbf R=\mathbf B\mathbf B^\top`
    at ``eta`` (:math:`\mathbf B` lower triangular with unit rows) and the proposed change
    :math:`\boldsymbol\Delta=\mathbf R^{\text{target}}-\mathbf R`,

    .. math::
        \mathbf B^*=\mathbf B+\mathbf B\,\Phi(\mathbf B^{-1}\boldsymbol\Delta\mathbf B^{-\top}),
        \qquad \mathbf R^{\text{new}}=\tilde{\mathbf B}\tilde{\mathbf B}^\top ,

    where :math:`\Phi` keeps the strictly lower triangle and half the diagonal, and
    :math:`\tilde{\mathbf B}` is :math:`\mathbf B^*` with its rows scaled to unit length (the
    projection of Oka, Chen & Moustaki, 2025, section 3.3). :math:`\mathbf R^{\text{new}}` is a
    correlation matrix whatever the step and equals :math:`\mathbf R+\boldsymbol\Delta` to
    first order. The other entries of ``target``, and the correlations of a group with a fixed
    correlation, are returned unchanged.
    """
    d = int(lat.mean_idx.shape[0])
    rows, cols = np.triu_indices(d, 1)
    if not lat.any_free or rows.size == 0:
        return target
    position = lat.cor_idx[rows, cols]  # (P,) columns of the latent values
    index = lat.safe_index[:, position]  # (G, P) positions in eta
    whole = jnp.all(lat.free[:, position], axis=1)  # (G,) every correlation of the group is free

    def matrix(values: Array) -> Array:
        cor = jnp.where(lat.cor_mask, values[lat.cor_idx], 0.0)
        return cor + jnp.eye(d, dtype=values.dtype)

    def one(old: Array, new: Array) -> Array:
        chol = jnp.linalg.cholesky(old)
        inner = jax.scipy.linalg.solve_triangular(chol, new - old, lower=True)
        inner = jax.scipy.linalg.solve_triangular(chol, inner.T, lower=True).T
        moved = chol + chol @ (jnp.tril(inner, -1) + 0.5 * jnp.diag(jnp.diag(inner)))
        moved = moved / jnp.linalg.norm(moved, axis=1, keepdims=True)
        out: Array = (moved @ moved.T)[rows, cols]
        return out

    old = jax.vmap(matrix)(_latent_values(lat, eta))
    new = jax.vmap(matrix)(_latent_values(lat, target))
    retracted = jax.vmap(one)(old, new)  # (G, P)
    use = whole[:, None] & jnp.all(jnp.isfinite(retracted), axis=1, keepdims=True)
    use = jnp.broadcast_to(use, index.shape)
    total = jnp.zeros_like(target).at[index].add(jnp.where(use, retracted, 0.0))
    count = jnp.zeros_like(target).at[index].add(use.astype(target.dtype))
    return jnp.where(count > 0, total / jnp.maximum(count, 1.0), target)


def draw_batches(
    key: Array,
    n_persons: int,
    batch_size: int,
    sampling: Literal["permutation", "independent"],
) -> Array:
    r"""Return the persons of each batch of an epoch, ``(B, batch_size)`` with ``B = N // n``.

    ``"permutation"`` cuts one random permutation of the persons into :math:`B` batches (the
    :math:`N-Bn` remaining persons are left out of the epoch), so nobody is drawn twice in an
    epoch. ``"independent"`` draws every batch afresh, :math:`n` of all :math:`N` persons without
    replacement (Oka, Chen & Moustaki, 2025, whose code draws the batch of every update this
    way); a person may then be in several batches of an epoch or in none.
    """
    n_batches = n_persons // batch_size
    if sampling == "permutation":
        order = jax.random.permutation(key, n_persons)[: n_batches * batch_size]
        return order.reshape(n_batches, batch_size)
    keys = jax.random.split(key, n_batches)
    out: Array = jax.vmap(lambda k: jax.random.permutation(k, n_persons)[:batch_size])(keys)
    return out


def _epoch_core(
    st: _Static,
    key: Array,
    theta: Array,
    eta: Array,
    step_size: Array,
    gain: Array,
    precond: Array,
    tune: Array,
    batch_size: int,
    target: float,
    sampling: Literal["permutation", "independent"] = "permutation",
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    r"""Run one epoch: MALA draws and a gradient step for every batch.

    The :math:`\lfloor N/n\rfloor` batches of ``batch_size`` persons come from
    :func:`draw_batches`. For each batch its persons take
    ``st.n_mh_steps`` MALA steps and :math:`\boldsymbol\eta` moves by
    :math:`(\gamma/B)\operatorname{clip}(\mathbf C^{-1}\mathbf g_S,\pm1)`, halved while infeasible
    on the batch, so the gains of the :math:`B` updates of an epoch add up to :math:`\gamma`.
    :math:`\mathbf C` (``precond``, :func:`curvature`) is the running complete-data information
    per person, constant within the epoch and then moved towards that of the last batch by
    :math:`\mathbf C\leftarrow\mathbf C+\gamma(\mathbf C_S-\mathbf C)`. Returns ``(eta, mean of eta
    over the updates, theta, step size, precond, mean acceptance, mean complete loglik per
    person, batches with a halved step)``.
    """
    n_persons = st.y.shape[0]
    n_batches = n_persons // batch_size
    k_order, k_draw = jax.random.split(key)
    batches = draw_batches(k_order, n_persons, batch_size, sampling)
    scale = scaled_direction(st, precond)
    batch_gain = gain / n_batches

    def update(
        carry: tuple[Array, Array, Array], inputs: tuple[Array, Array]
    ) -> tuple[tuple[Array, Array, Array], tuple[Array, Array, Array, Array]]:
        th, par, h = carry
        rows, k = inputs
        batch = replace(st, y=st.y[rows], group=st.group[rows])
        drawn, rate, h = _mala(batch, k, th[rows], par, h, tune, target, st.n_mh_steps)
        value, grad = batch_gradient(batch, drawn, par)
        direction = jnp.clip(scale(grad), -1.0, 1.0)
        moved = retract_correlations(st.latent, par, par + batch_gain * direction)
        new, halvings = _take_step(batch, drawn, par, moved - par)
        return (th.at[rows].set(drawn), new, h), (new, rate, value, halvings)

    (theta, eta, step_size), (iterates, rates, values, halvings) = jax.lax.scan(
        update, (theta, eta, step_size), (batches, jax.random.split(k_draw, n_batches))
    )
    last = batches[-1]
    batch = replace(st, y=st.y[last], group=st.group[last])
    weight = jnp.minimum(gain, 1.0)  # a convex combination also when g1 > 1
    precond = precond + weight * (curvature(batch, theta[last], eta) - precond)
    return (
        eta,
        jnp.mean(iterates, axis=0),
        theta,
        step_size,
        precond,
        jnp.mean(rates),
        jnp.mean(values),
        jnp.sum(halvings > 0),
    )


_epoch = jax.jit(_epoch_core, static_argnames=("batch_size", "target", "sampling"))


def _max_abs(values: np.ndarray) -> float:
    return float(np.max(np.abs(values))) if values.size else 0.0


def _unmet(method: SOMALA, statistic: float, largest: float) -> str:
    """Return the text of the convergence warning after the number of epochs."""
    if np.isnan(statistic):
        return (
            f"the {method.stopping} stopping rule was never checked (n_average="
            f"{method.n_average}, window={method.window}); raise max_epochs."
        )
    if method.stopping == "relative":
        found = (
            f"at the last check the parameters drifted by {statistic:.3g} standard errors (root "
            f"mean square) and by {largest:.3g} at most between the halves of the last "
            f"{method.n_average} epochs"
        )
        return (
            f"{found} (tol={method.tol:g} and {LARGEST_FACTOR:g} times tol, "
            f"{method.n_consecutive} in a row needed)."
        )
    found = (
        f"at the last check the means of adjacent windows of {method.window} epochs differed "
        f"by up to {statistic:.3g}"
    )
    return f"{found} (tol={method.tol:g}, {method.n_consecutive} in a row needed)."


def loading_pattern(model: Model, table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return the slopes in effect and their starting values, both ``(J, D)``.

    A slope is in effect when it is free or fixed at a non-zero value in some group; the start is
    the mean of its table values over the groups where it is.
    """
    column = {name: j for j, (name, _) in enumerate(model.items)}
    total = np.zeros((len(column), model.n_factors))
    count = np.zeros_like(total)
    slopes = table[table["param"].astype(str).str.fullmatch(r"a\d+")]
    for item, param, value, free in zip(
        slopes["item"], slopes["param"], slopes["value"], slopes["free"], strict=True
    ):
        if bool(free) or float(value) != 0.0:
            cell = column[str(item)], int(str(param)[1:]) - 1
            total[cell] += float(value)
            count[cell] += 1
    return count > 0, total / np.maximum(count, 1)


def linear_factor_model(
    cor: np.ndarray, pattern: np.ndarray, loadings: np.ndarray, phi: np.ndarray, free: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    r"""Fit the linear factor model to a correlation matrix by EM; return the loadings and phi.

    :math:`\mathbf z_i=\boldsymbol\Lambda\boldsymbol\theta_i+\boldsymbol\varepsilon_i` with
    :math:`\boldsymbol\theta_i\sim N(\mathbf 0,\boldsymbol\Phi)` and diagonal uniquenesses (Rubin
    & Thayer, 1982). ``cor`` is ``(J, J)``, ``pattern`` marks the loadings that are estimated,
    ``loadings`` and ``phi`` are the starting values and ``free`` ``(D, D)`` marks the factor
    correlations that are estimated; the variances stay 1. One iteration costs
    :math:`O(J^2D)`, whatever the number of persons. ``None`` when the fit breaks down.
    """
    lam, phi = np.where(pattern, loadings, 0.0), phi.copy()
    psi = np.maximum(1.0 - np.einsum("jk,kl,jl->j", lam, phi, lam), _MIN_UNIQUENESS)
    try:
        for _ in range(_LINEAR_STEPS):
            weight = lam / psi[:, None]
            cov = np.linalg.inv(np.linalg.inv(phi) + lam.T @ weight)
            cross = cor @ weight @ cov  # E[z theta'], (J, D)
            second = cov + cov @ weight.T @ cross  # E[theta theta'], (D, D)
            for j, k in enumerate(pattern):
                lam[j, k] = np.linalg.solve(second[np.ix_(k, k)], cross[j, k])
            psi = 1.0 - 2.0 * np.sum(lam * cross, axis=1) + np.sum((lam @ second) * lam, axis=1)
            if free.any():
                scale = np.sqrt(np.diag(second))
                phi = np.where(free, second / np.outer(scale, scale), phi)
                lam = lam * scale
                np.linalg.cholesky(phi)
            psi = np.maximum(psi, _MIN_UNIQUENESS)
    except np.linalg.LinAlgError:
        return None
    flip = np.where(lam.sum(axis=0) < 0, -1.0, 1.0)
    if not np.any(np.where(free, 0.0, phi - np.eye(len(phi)))):  # no fixed non-zero correlation
        lam, phi = lam * flip, phi * np.outer(flip, flip)
    if not np.all(np.isfinite(lam)) or not np.all(np.isfinite(phi)):
        return None
    return lam, phi


def linear_draws(y: np.ndarray, model: Model, table: pd.DataFrame, key: Array) -> np.ndarray | None:
    r"""Draw the traits given the responses under a linear factor model, ``(N, D)``, or ``None``.

    The responses are standardised per item over the observed persons (:math:`z_{ij}`), the
    linear model with the loading pattern of ``model`` is fitted to their correlations
    (:func:`linear_factor_model`), and each person's traits are drawn from

    .. math::
        N(\mathbf V_i\textstyle\sum_j\boldsymbol\lambda_jz_{ij}/\psi_j,\ \mathbf V_i),\qquad
        \mathbf V_i=\Big(\boldsymbol\Phi^{-1}+\sum_j\boldsymbol\lambda_j
        \boldsymbol\lambda_j^\top/\psi_j\Big)^{-1},

    the sums over the observed items of the person (DESIGN.md §46.7). ``y`` holds ``-1`` for a
    missing response. The columns are standardised over the persons.
    """
    observed = y >= 0
    count = np.maximum(observed.sum(axis=0), 1)
    centred = np.where(observed, y - np.where(observed, y, 0).sum(axis=0) / count, 0.0)
    spread = np.sqrt((centred**2).sum(axis=0) / count)
    z = centred / np.where(spread > 0, spread, 1.0)
    seen = observed.astype(float)
    cor = (z.T @ z) / np.maximum(seen.T @ seen, 1.0)
    np.fill_diagonal(cor, 1.0)

    pattern, slopes = loading_pattern(model, table)
    if not pattern.any(axis=0).all():
        return None
    d = pattern.shape[1]
    phi, free = np.eye(d), np.zeros((d, d), dtype=bool)
    param = table["param"].astype(str)
    for a in range(d):
        for b in range(a + 1, d):
            rows = table[param == f"cor_{a + 1}{b + 1}"]
            if len(rows):
                free[a, b] = free[b, a] = bool(rows["free"].any())
                phi[a, b] = phi[b, a] = float(rows["value"].iloc[0])
    start = slopes / np.sqrt(1.702**2 + np.sum(slopes**2, axis=1, keepdims=True))
    fitted = linear_factor_model(cor, pattern, start, phi, free)
    if fitted is None:
        return None
    lam, phi = fitted
    psi = np.maximum(1.0 - np.einsum("jk,kl,jl->j", lam, phi, lam), _MIN_UNIQUENESS)
    weight = lam / psi[:, None]
    noise = np.asarray(jax.random.normal(key, (y.shape[0], d)), dtype=float)
    try:
        prior = np.linalg.inv(phi)
        if observed.all():
            cov = np.linalg.inv(prior + lam.T @ weight)
            theta = z @ weight @ cov + noise @ np.linalg.cholesky(cov).T
        else:
            theta = np.zeros((y.shape[0], d))
            products = np.einsum("jk,jl->jkl", weight, lam).reshape(len(lam), -1)
            for first in range(0, y.shape[0], 1000):  # the covariances of 1,000 persons at a time
                part = slice(first, first + 1000)
                cov = np.linalg.inv(prior + (seen[part] @ products).reshape(-1, d, d))
                theta[part] = np.einsum("nkl,nl->nk", cov, z[part] @ weight)
                theta[part] += np.einsum("nkl,nl->nk", np.linalg.cholesky(cov), noise[part])
    except np.linalg.LinAlgError:
        return None
    scale = theta.std(axis=0)
    if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        return None
    out: np.ndarray = (theta - theta.mean(axis=0)) / scale
    return out


def score_moments(st: _Static, scores: np.ndarray, eta: Array) -> Array:
    r"""Return ``eta`` with the free latent parameters at the moments of ``scores``.

    For group :math:`g`, the mean :math:`\bar{\mathbf s}_g`, the variances
    :math:`\operatorname{diag}\mathbf S_g` and the correlations of
    :math:`\mathbf S_g=n_g^{-1}\sum_{i\in g}(\mathbf s_i-\bar{\mathbf s}_g)
    (\mathbf s_i-\bar{\mathbf s}_g)^\top`: the complete-data maximum-likelihood estimate of a
    group whose latent parameters are all free, and of a group with means 0 and variances 1
    whose scores are standardised. A parameter shared by several groups takes the mean of
    their values; the result is kept within the bounds. The other entries are unchanged.
    """
    lat = st.latent
    free, index = np.asarray(lat.free), np.asarray(lat.safe_index)
    mean_idx, var_idx, cor_idx = (np.asarray(a) for a in (lat.mean_idx, lat.var_idx, lat.cor_idx))
    rows, cols = np.triu_indices(scores.shape[1], 1)
    membership = np.asarray(st.group) > 0  # (N, G)
    total, count = np.zeros(st.n_free), np.zeros(st.n_free)
    for g in range(free.shape[0]):
        member = scores[membership[:, g]]
        if member.shape[0] < 2:
            continue
        centre = member.mean(axis=0)
        cov = (member - centre).T @ (member - centre) / member.shape[0]
        spread = np.sqrt(np.diag(cov))
        values = np.full(free.shape[1], np.nan)
        values[mean_idx] = centre
        values[var_idx] = np.diag(cov)
        with np.errstate(divide="ignore", invalid="ignore"):
            values[cor_idx[rows, cols]] = (cov / np.outer(spread, spread))[rows, cols]
        use = free[g] & np.isfinite(values)
        np.add.at(total, index[g][use], values[use])
        np.add.at(count, index[g][use], 1.0)
    current = np.asarray(eta)
    moved = np.where(count > 0, total / np.maximum(count, 1.0), current)
    moved = np.clip(moved, np.asarray(st.lower), np.asarray(st.upper))
    return jnp.asarray(moved, dtype=eta.dtype)


def _complete_data_step_core(st: _Static, theta: Array, eta: Array) -> Array:
    r"""Take one complete-data Newton step on all persons, with the traits fixed.

    :math:`\boldsymbol\eta+\operatorname{clip}(\mathbf C^{-1}\mathbf g,\pm1)`, retracted and halved
    as an update of an epoch.
    """
    _, grad = batch_gradient(st, theta, eta)
    direction = jnp.clip(scaled_direction(st, curvature(st, theta, eta))(grad), -1.0, 1.0)
    moved = retract_correlations(st.latent, eta, eta + direction)
    return _take_step(st, theta, eta, moved - eta)[0]


_complete_data_step = jax.jit(_complete_data_step_core)


def linear_start(
    model: Model, prep: Prepared, st: _Static, eta: Array, key: Array
) -> tuple[Array, Array] | None:
    """Return ``(theta, eta)`` to start from, or ``None`` to keep the table's values.

    ``theta`` are the draws of :func:`linear_draws` and ``eta`` the complete-data
    maximum-likelihood estimate given them (the latent parameters from :func:`score_moments`,
    then ``_START_STEPS`` steps on every parameter). ``None`` for an exploratory model, whose
    table values already come from a factor analysis, when the linear model cannot be fitted, or
    when the result is not finite or not feasible (DESIGN.md §46.7).
    """
    if model.exploratory:
        return None
    scores = linear_draws(np.asarray(prep.y), model, prep.table, key)
    if scores is None:
        return None
    theta = jnp.asarray(scores, dtype=eta.dtype)
    if not bool(_feasible_jit(st, theta, eta)):
        return None
    # The Newton steps alone do not reach the correlations of many factors (30 factors, 435
    # correlations: off by up to 0.33 after 25 steps), so the latent block starts at its
    # closed form and the steps refine what the closed form does not cover.
    moments = score_moments(st, scores, eta)
    start = moments if bool(_feasible_jit(st, theta, moments)) else eta
    for _ in range(_START_STEPS):
        start = _complete_data_step(st, theta, start)
    if not bool(jnp.all(jnp.isfinite(start))) or not bool(_feasible_jit(st, theta, start)):
        return None
    return theta, start


def fit_somala(
    model: Model,
    prep: Prepared,
    *,
    method: SOMALA,
    quadrature: Quadrature | None,
    se: str | None,
    eta0: np.ndarray,
    key: Array,
    progress: bool = False,
    data_start: bool = True,
    track: bool = False,
) -> FitResult:
    """Fit ``model`` by SOMALA / D-SOMALA (DESIGN.md §46) and return a :class:`FitResult`.

    ``data_start=False`` (the caller was given a parameter table) starts from ``eta0`` as it is;
    otherwise from traits drawn under a linear factor model (:func:`linear_start`).
    """
    n_free = int(eta0.shape[0])
    n_persons = int(prep.y.shape[0])
    batch_size = n_persons if method.batch_size is None else method.batch_size
    if batch_size > n_persons:
        raise SpecificationError(
            f"batch_size={batch_size} exceeds the number of persons ({n_persons})."
        )
    st = _build(model, prep, n_free, method.n_steps, "mala")
    assert method.target_acceptance is not None  # filled by SOMALA.__post_init__
    assert method.n_average is not None and method.tol is not None
    assert method.n_consecutive is not None
    relative = method.stopping == "relative"
    target = float(method.target_acceptance)
    tuned = method.step_size is None

    k_warm, k_fit, k_settle, k_se = jax.random.split(key, 4)
    eta = jnp.asarray(np.asarray(eta0, dtype=float))
    theta = jnp.zeros((n_persons, model.n_factors), dtype=eta.dtype)
    step_size = jnp.asarray(_INITIAL_SCALE["mala"] if tuned else method.step_size, dtype=eta.dtype)
    if not bool(_feasible_jit(st, theta, eta)):
        raise SpecificationError("The starting values give a non-finite complete-data likelihood.")
    drawn = (
        linear_start(model, prep, st, eta, jax.random.fold_in(k_warm, 1)) if data_start else None
    )
    if drawn is not None:
        theta, eta = drawn
    theta, _, step_size = _warmup(
        st, k_warm, theta, eta, step_size, jnp.asarray(tuned), target=target, n_steps=_WARMUP_STEPS
    )

    precond = _curvature(st, theta, eta)
    g1, g2 = method.gain
    if _verbose.enabled(_verbose.INFO):
        _verbose.info(
            f"SOMALA: {n_persons} respondents, batch {batch_size}, {n_free} free parameters, "
            f"start from {'the table' if drawn is None else 'a linear factor model'}, "
            f"step size {float(step_size):.4g} after warmup ({'tuned' if tuned else 'fixed'}, "
            f"target acceptance {target:.2f}); burn-in {method.n_burn_in} epochs, then up to "
            f"{method.max_epochs} epochs ({method.stopping} rule, tol {method.tol:g}, checked "
            f"every {method.window} epochs, {method.n_consecutive} in a row)"
        )
    history: list[tuple[int, int, float, float, float, float, float, bool]] = []
    iterates: list[np.ndarray] = []
    trace: list[np.ndarray] | None = [] if track else None
    previous: np.ndarray | None = None
    n_small = 0
    statistic = largest = float("nan")
    converged = False
    with _progress.progress_line("SOMALA", enabled=progress) as line:
        for epoch in range(1, method.n_burn_in + method.max_epochs + 1):
            stage = 1 if epoch <= method.n_burn_in else 2
            gain = g1 * epoch ** (-g2)
            new, mean_eta, theta, step_size, precond, rate, value, n_halved = _epoch(
                st,
                jax.random.fold_in(k_fit, epoch),
                theta,
                eta,
                step_size,
                jnp.asarray(gain, dtype=eta.dtype),
                precond,
                # Tuned at full weight in the burn-in and with the decaying gain afterwards.
                jnp.asarray((1.0 if stage == 1 else min(gain, 1.0)) if tuned else 0.0),
                batch_size=batch_size,
                sampling=method.batch_sampling,
                target=target,
            )
            change = _max_abs(np.asarray(new - eta))
            eta = new
            if trace is not None:
                trace.append(np.asarray(eta))
            history.append(
                (
                    epoch,
                    stage,
                    gain,
                    float(rate),
                    float(step_size),
                    float(value),
                    change,
                    int(n_halved) > 0,
                )
            )
            line.update(f"stage {stage}, epoch {epoch}, acceptance {float(rate):.2f}")
            if _verbose.enabled(_verbose.DEBUG):
                _verbose.debug(
                    f"SOMALA epoch {epoch} (stage {stage}): gain {gain:.4g}, step size "
                    f"{float(step_size):.4g}, acceptance {float(rate):.3f}, complete-data "
                    f"log-lik {float(value):.4f}, max change {change:.3e}, "
                    f"{int(n_halved)} step halvings"
                )
            if stage == 1:
                continue
            iterates.append(np.asarray(mean_eta))
            if len(iterates) % method.window:
                continue
            if relative:
                if len(iterates) < method.n_average:
                    continue
                drift = relative_drift(
                    np.stack(iterates[-method.n_average :]),
                    complete_data_se(st, np.asarray(precond)),
                )
                statistic, largest = relative_statistic(drift)
                met = relative_rule_met(statistic, largest, method.tol)
                label = (
                    f"drift within the last {method.n_average} epochs {statistic:.3f} SE "
                    f"(root mean square; largest {largest:.2f} SE)"
                )
            else:
                before, previous = previous, np.mean(iterates[-method.window :], axis=0)
                if before is None:
                    continue
                statistic = _max_abs(previous - before)
                met = statistic < method.tol
                label = f"change of the {method.window}-epoch mean {statistic:.3e}"
            n_small = n_small + 1 if met else 0
            _verbose.debug(
                f"SOMALA convergence check after epoch {epoch}: {label} (tol {method.tol:g}), "
                f"{n_small}/{method.n_consecutive} in a row"
            )
            if n_small >= method.n_consecutive:
                converged = True
                break
        line.close(f"{'converged' if converged else 'NOT converged'} after {len(history)} epochs")
    if _verbose.enabled(_verbose.INFO):
        _verbose.info(
            f"SOMALA: {'converged' if converged else 'did not converge'} after {len(history)} "
            f"epochs, last step size {history[-1][4]:.4g}, last acceptance {history[-1][3]:.2f}, "
            f"estimate averaged over the last {min(method.n_average, len(iterates))} epochs"
        )
    if not converged:
        warnings.warn(
            f"SOMALA did not converge in {method.max_epochs} epochs: "
            f"{_unmet(method, statistic, largest)}",
            ConvergenceWarning,
            stacklevel=3,
        )
    # Polyak–Ruppert average of every update of the last epochs; the feasible set is convex.
    eta = jnp.asarray(np.mean(iterates[-method.n_average :], axis=0))
    # The chains of persons outside the last batches were drawn under earlier parameters, and
    # the average is not the last iterate: settle every chain at the estimate.
    st_se = replace(st, n_mh_steps=_SE_STEPS)
    theta, _, _ = _warmup(
        st_se,
        k_settle,
        theta,
        eta,
        step_size,
        jnp.asarray(False),
        target=target,
        n_steps=_WARMUP_STEPS,
    )
    hist = pd.DataFrame(
        history,
        columns=[
            "iter",
            "stage",
            "gain",
            "acceptance",
            "step_size",
            "complete_loglik",
            "max_change",
            "safeguard",
        ],
    )
    return finish(
        model,
        prep,
        st_se,
        eta=eta,
        theta=theta,
        scale=step_size,
        se=se,
        key=k_se,
        n_se_cycles=method.n_se_cycles,
        quadrature=quadrature,
        history=hist,
        converged=converged,
        method=method,
        progress=progress,
        trace=trace,
    )
