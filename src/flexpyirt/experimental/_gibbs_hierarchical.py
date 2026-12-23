r"""Jitted kernels of the 2PL Gibbs samplers with a hierarchical item prior (DESIGN.md §49).

Model: :math:`P(y_{ij}=1\mid\theta_i)=F(a_j(\theta_i-b_j))`, :math:`F=\Phi` or the logistic
function, :math:`\theta_i\sim N(0,1)` and

.. math::
   \boldsymbol\xi_j=(\log a_j,b_j)^\top\sim N_2(\mathbf B^\top\mathbf x_j,\boldsymbol\Sigma),\quad
   \operatorname{vec}\mathbf B\sim N(\mathbf 0,\tau^{-1}\mathbf I),\quad
   \boldsymbol\Sigma\sim\mathcal{IW}(\nu_0,\boldsymbol\Psi_0)

with item covariates :math:`\mathbf x_j` (row :math:`j` of :math:`\mathbf X`). One sweep draws the
augmentation and the persons with the kernels of :mod:`flexpyirt.experimental._gibbs`, then each
item pair by an independence Metropolis step with :math:`Z` (or :math:`\omega`) integrated out,
then :math:`\mathbf B` and :math:`\boldsymbol\Sigma` from their conjugate conditionals, then the
location and scale group moves given :math:`(\mathbf B,\boldsymbol\Sigma)` (DESIGN.md §49.4).
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from flexpyirt.experimental import _gibbs

__all__ = ["ChainOutput", "Moves", "Prior", "State", "run_chains", "sweep"]


class Prior(NamedTuple):
    r"""Covariates and hyperpriors.

    ``covariates`` is :math:`\mathbf X` (shape :math:`(J,p)`), ``coefficient_precision`` is
    :math:`\tau`, ``covariance_df`` is :math:`\nu_0` and ``covariance_scale`` is
    :math:`\boldsymbol\Psi_0` (shape :math:`(2,2)`).
    """

    covariates: Array
    coefficient_precision: Array
    covariance_df: Array
    covariance_scale: Array


class State(NamedTuple):
    r"""Carried state of one chain.

    Persons, :math:`u_j=\log a_j`, :math:`b_j`, :math:`\mathbf B` (shape :math:`(p,2)`) and
    :math:`\boldsymbol\Sigma` (shape :math:`(2,2)`).
    """

    theta: Array
    u: Array
    b: Array
    coefficients: Array
    covariance: Array


class Moves(NamedTuple):
    """Static switches. ``scale_shape_offset`` is 0 for the correct scale move (tests break it)."""

    location: bool = True
    scale: bool = True
    logistic: bool = False
    newton_steps: int = 8
    scale_shape_offset: float = 0.0
    defensive_items: bool = True


def _two_pl(state: State) -> _gibbs.State:
    """Return the slope–intercept state of the 2PL kernels: :math:`a=e^u`, :math:`d=-ab`."""
    a = jnp.exp(state.u)
    return _gibbs.State(theta=state.theta, a=a, d=-a * state.b)


def _item_log_posterior(
    u: Array,
    b: Array,
    theta: Array,
    data: _gibbs.Data,
    prior_mean: Array,
    precision: Array,
    logistic: bool,
) -> tuple[Array, Array, Array]:
    r"""Item log posteriors given :math:`\theta` with the augmentation integrated out.

    :math:`\ell_j=\sum_im_{ij}\log F(s_{ij}\eta_{ij})-\tfrac12\mathbf r_j^\top\boldsymbol\Omega
    \mathbf r_j`, :math:`\eta_{ij}=e^{u_j}(\theta_i-b_j)`,
    :math:`\mathbf r_j=(u_j,b_j)-\mathbf m_j`. Returns the values ``(J,)``, gradients ``(J, 2)``
    and the Gauss–Newton curvature ``(J, 2, 2)``
    :math:`\sum_im_{ij}c_{ij}\mathbf g_{ij}\mathbf g_{ij}^\top-\boldsymbol\Omega` with
    :math:`\mathbf g_{ij}=(a_j(\theta_i-b_j),-a_j)` and :math:`c_{ij}\le0` the second derivative of
    :math:`\log F` in :math:`\eta` (DESIGN.md §49.4), which is negative definite.
    """
    a = jnp.exp(u)
    centred = theta[:, None] - b[None, :]
    eta = a[None, :] * centred
    log_cdf, lam, curvature = _gibbs._link_terms(eta, data, logistic)
    m = data.mask
    g_u = eta
    g_b = -jnp.broadcast_to(a[None, :], eta.shape)
    resid = jnp.stack([u, b], axis=-1) - prior_mean
    prior_grad = resid @ precision
    value = jnp.sum(m * log_cdf, axis=0) - 0.5 * jnp.sum(resid * prior_grad, axis=-1)
    grad = (
        jnp.stack([jnp.sum(m * lam * g_u, axis=0), jnp.sum(m * lam * g_b, axis=0)], axis=-1)
        - prior_grad
    )
    w = m * curvature
    h_uu = jnp.sum(w * g_u**2, axis=0)
    h_ub = jnp.sum(w * g_u * g_b, axis=0)
    h_bb = jnp.sum(w * g_b**2, axis=0)
    hess = jnp.stack([jnp.stack([h_uu, h_ub], -1), jnp.stack([h_ub, h_bb], -1)], -2) - precision
    return value, grad, hess


def _collapsed_items(
    key: Array,
    state: State,
    data: _gibbs.Data,
    prior: Prior,
    newton_steps: int,
    logistic: bool,
    defensive: bool = True,
) -> tuple[State, Array]:
    r"""Independence Metropolis on :math:`p(u_j,b_j\mid\theta,\mathbf B,\boldsymbol\Sigma,y)`.

    Laplace proposal :math:`N(\hat{\boldsymbol\xi}_j,(-\mathbf H_j)^{-1})` from ``newton_steps``
    Gauss–Newton steps (length at most 1) started at the prior mean
    :math:`\mathbf B^\top\mathbf x_j`, so the proposal does not depend on the current item
    (DESIGN.md §49.4.2). With ``defensive`` (the default) the proposal is the mixture
    :math:`0.9\,N+0.1\,t_4` of :func:`flexpyirt.experimental._gibbs._defensive_draw` with the
    same centre and scale (Hesterberg, 1995). Returns the new state and the mean acceptance.
    """
    theta = state.theta
    prior_mean = prior.covariates @ state.coefficients
    precision = jnp.linalg.inv(state.covariance)
    n_items = state.u.shape[0]

    def log_post(xi: Array) -> tuple[Array, Array, Array]:
        return _item_log_posterior(xi[:, 0], xi[:, 1], theta, data, prior_mean, precision, logistic)

    def newton(_step: Array, xi: Array) -> Array:
        _, grad, hess = log_post(xi)
        step: Array = -jnp.linalg.solve(hess, grad[..., None])[..., 0]
        norm = jnp.linalg.norm(step, axis=-1, keepdims=True)
        tiny = np.finfo(norm.dtype).tiny
        damped: Array = xi + step * jnp.minimum(1.0, 1.0 / jnp.maximum(norm, tiny))
        return damped

    mode = jax.lax.fori_loop(0, newton_steps, newton, prior_mean)
    _, _, hess = log_post(mode)
    proposal_precision = -hess
    chol = jnp.linalg.cholesky(jnp.linalg.inv(proposal_precision))
    key_p, key_u = jax.random.split(key)
    normal = jax.random.normal(key_p, (n_items, 2), dtype=theta.dtype)
    if defensive:
        # The conditional is not Gaussian in (log a, b) far from the mode, and a Gaussian
        # independence proposal strands a chain at a point where the target's tail is heavier
        # than the proposal's (DESIGN.md §49.4.2): propose from the defensive mixture.
        keys = jax.random.split(jax.random.fold_in(key_p, 1), n_items)
        proposal = jax.vmap(_gibbs._defensive_draw)(keys, mode, chol, normal)
    else:
        proposal = mode + jnp.einsum("jkl,jl->jk", chol, normal)

    def log_q(xi: Array) -> Array:
        r = xi - mode
        quadratic = jnp.einsum("jk,jkl,jl->j", r, proposal_precision, r)
        if defensive:
            return _gibbs._defensive_log_q(quadratic, 2)
        return -0.5 * quadratic

    current = jnp.stack([state.u, state.b], axis=-1)
    log_ratio = log_post(proposal)[0] - log_post(current)[0] - log_q(proposal) + log_q(current)
    log_ratio = jnp.where(jnp.isnan(log_ratio), -jnp.inf, log_ratio)
    accept = jnp.log(jax.random.uniform(key_u, (n_items,), dtype=theta.dtype)) < log_ratio
    new = jnp.where(accept[:, None], proposal, current)
    moved = state._replace(u=new[:, 0], b=new[:, 1])
    return moved, jnp.mean(accept.astype(theta.dtype))


def draw_coefficients(
    key: Array, xi: Array, covariates: Array, precision: Array, coefficient_precision: Array
) -> Array:
    r"""Draw :math:`\mathbf B` from its normal conditional (DESIGN.md §49.4.3).

    :math:`\operatorname{vec}\mathbf B\sim N(\mathbf P^{-1}\operatorname{vec}(\mathbf X^\top
    \boldsymbol\Xi\boldsymbol\Omega),\mathbf P^{-1})`,
    :math:`\mathbf P=\boldsymbol\Omega\otimes\mathbf X^\top\mathbf X+\tau\mathbf I`, with
    :math:`\operatorname{vec}` stacking the columns. Returns :math:`\mathbf B` of shape
    :math:`(p,2)`.
    """
    n_features = covariates.shape[1]
    gram = covariates.T @ covariates
    full = jnp.kron(precision, gram) + coefficient_precision * jnp.eye(2 * n_features)
    rhs = (covariates.T @ xi @ precision).T.reshape(-1)
    chol = jnp.linalg.cholesky(full)
    mean = jax.scipy.linalg.cho_solve((chol, True), rhs)
    noise = jax.random.normal(key, mean.shape, dtype=mean.dtype)
    vec = mean + jax.scipy.linalg.solve_triangular(chol.T, noise, lower=False)
    return vec.reshape(2, n_features).T


def draw_inverse_wishart(key: Array, df: Array, scale: Array) -> Array:
    r"""Draw :math:`\boldsymbol\Sigma\sim\mathcal{IW}(\nu,\boldsymbol\Psi)` for a :math:`2\times2`.

    :math:`\boldsymbol\Omega=\boldsymbol\Sigma^{-1}\sim\mathcal W(\nu,\boldsymbol\Psi^{-1})` by the
    Bartlett decomposition: with :math:`\mathbf L\mathbf L^\top=\boldsymbol\Psi^{-1}` and
    :math:`\mathbf A` lower triangular, :math:`A_{kk}=\sqrt{\chi^2_{\nu-k+1}}`, :math:`A_{21}\sim
    N(0,1)`, :math:`\boldsymbol\Omega=\mathbf L\mathbf A\mathbf A^\top\mathbf L^\top` (Bartlett,
    1933; Odell & Feiveson, 1966).
    """
    key_c, key_n = jax.random.split(key)
    shapes = 0.5 * (df - jnp.arange(2, dtype=scale.dtype))
    chi2 = 2.0 * jax.random.gamma(key_c, shapes, dtype=scale.dtype)
    off = jax.random.normal(key_n, (), dtype=scale.dtype)
    bartlett = jnp.array([[jnp.sqrt(chi2[0]), 0.0], [off, jnp.sqrt(chi2[1])]], dtype=scale.dtype)
    chol = jnp.linalg.cholesky(jnp.linalg.inv(scale))
    factor = chol @ bartlett
    precision = factor @ factor.T
    cov: Array = jnp.linalg.inv(precision)
    return 0.5 * (cov + cov.T)


def _location_move(key: Array, state: State, prior: Prior) -> State:
    r"""Draw exactly along :math:`\theta\mapsto\theta-\mu`, :math:`b\mapsto b-\mu` (§49.4.5).

    :math:`\pi(\mu)` is normal with precision :math:`N+J\Omega_{22}` and mean
    :math:`(\sum_i\theta_i+\sum_j\boldsymbol\Omega_{2\cdot}\mathbf r_j)/\text{precision}`.
    """
    precision_items = jnp.linalg.inv(state.covariance)
    resid = jnp.stack([state.u, state.b], axis=-1) - prior.covariates @ state.coefficients
    n_items = state.u.shape[0]
    precision = state.theta.shape[0] + n_items * precision_items[1, 1]
    mean = (jnp.sum(state.theta) + jnp.sum(resid @ precision_items[:, 1])) / precision
    mu = mean + jax.random.normal(key, (), dtype=mean.dtype) / jnp.sqrt(precision)
    return state._replace(theta=state.theta - mu, b=state.b - mu)


def _scale_move(key: Array, state: State, prior: Prior, shape_offset: float) -> tuple[State, Array]:
    r"""Move along the scale ridge by independence Metropolis (DESIGN.md §49.4.5).

    :math:`\theta\mapsto\theta/s`, :math:`u\mapsto u+\log s`, :math:`b\mapsto b/s`.

    :math:`\pi(s)\propto s^{-N-J-1}e^{-S/(2s^2)}\prod_jN((u_j+\log s,b_j/s);\mathbf m_j,
    \boldsymbol\Sigma)`; proposal :math:`s^{-2}\sim\mathrm{Gamma}((N+J)/2,S/2)`, accepted with the
    ratio of the item prior.
    """
    n_persons = state.theta.shape[0]
    n_items = state.u.shape[0]
    shape = 0.5 * (n_persons + n_items) + shape_offset
    rate = 0.5 * jnp.sum(state.theta**2)
    key_g, key_u = jax.random.split(key)
    s = 1.0 / jnp.sqrt(jax.random.gamma(key_g, shape, dtype=state.theta.dtype) / rate)
    prior_mean = prior.covariates @ state.coefficients
    precision = jnp.linalg.inv(state.covariance)

    def log_item_prior(u: Array, b: Array) -> Array:
        r = jnp.stack([u, b], axis=-1) - prior_mean
        return -0.5 * jnp.sum(r * (r @ precision))

    moved = state._replace(theta=state.theta / s, u=state.u + jnp.log(s), b=state.b / s)
    log_ratio = log_item_prior(moved.u, moved.b) - log_item_prior(state.u, state.b)
    accept = jnp.log(jax.random.uniform(key_u, dtype=log_ratio.dtype)) < log_ratio
    new = jax.tree.map(lambda m, c: jnp.where(accept, m, c), moved, state)
    return new, accept.astype(state.theta.dtype)


def sweep(
    key: Array, state: State, data: _gibbs.Data, prior: Prior, moves: Moves
) -> tuple[State, Array]:
    """Run one sweep (DESIGN.md §49.4); return the state and the scale and item acceptance."""
    key_z, key_t, key_i, key_c, key_s, key_l, key_m = jax.random.split(key, 7)
    two_pl = _two_pl(state)
    if moves.logistic:
        w = _gibbs._draw_omega(key_z, two_pl)
        wu = data.y - 0.5
    else:
        z = _gibbs._draw_z(key_z, two_pl, data)
        w, wu = jnp.ones_like(z), z
    theta = _gibbs._draw_theta(key_t, w, wu, two_pl, data)
    state, item_accept = _collapsed_items(
        key_i,
        state._replace(theta=theta),
        data,
        prior,
        moves.newton_steps,
        moves.logistic,
        moves.defensive_items,
    )
    xi = jnp.stack([state.u, state.b], axis=-1)
    coefficients = draw_coefficients(
        key_c,
        xi,
        prior.covariates,
        jnp.linalg.inv(state.covariance),
        prior.coefficient_precision,
    )
    resid = xi - prior.covariates @ coefficients
    covariance = draw_inverse_wishart(
        key_s, prior.covariance_df + xi.shape[0], prior.covariance_scale + resid.T @ resid
    )
    state = state._replace(coefficients=coefficients, covariance=covariance)
    if moves.location:
        state = _location_move(key_l, state, prior)
    scale_accept = jnp.zeros((), dtype=theta.dtype)
    if moves.scale:
        state, scale_accept = _scale_move(key_m, state, prior, moves.scale_shape_offset)
    return state, jnp.stack([scale_accept, item_accept])


class ChainOutput(NamedTuple):
    """Output of :func:`run_chains`, each with a leading chain axis."""

    a: Array
    d: Array
    coefficients: Array
    covariance: Array
    theta: Array | None
    theta_mean: Array
    theta_m2: Array
    acceptance: Array


def _run_one_chain(
    key: Array,
    init: State,
    data: _gibbs.Data,
    prior: Prior,
    *,
    n_warmup: int,
    n_draws: int,
    thin: int,
    moves: Moves,
    store_theta: bool,
    on_sweep: _gibbs.OnSweep = None,
) -> ChainOutput:
    key_warmup, key_draws = jax.random.split(key)

    def warmup_step(state: State, k: Array) -> tuple[State, None]:
        return sweep(k, state, data, prior, moves)[0], None

    state, _ = _gibbs.scan_reporting(
        warmup_step, init, jax.random.split(key_warmup, n_warmup), on_sweep=on_sweep, phase=0
    )
    zeros = jnp.zeros(init.theta.shape, dtype=init.theta.dtype)

    def draw_step(
        carry: tuple[State, Array, Array, Array, Array], k: Array
    ) -> tuple[tuple[State, Array, Array, Array, Array], tuple[Array, ...]]:
        state, accepted, mean, m2, count = carry

        def thin_step(c: tuple[State, Array], kk: Array) -> tuple[tuple[State, Array], None]:
            s, acc = c
            s_new, rates = sweep(kk, s, data, prior, moves)
            return (s_new, acc + rates), None

        (state, accepted), _ = jax.lax.scan(thin_step, (state, accepted), jax.random.split(k, thin))
        count = count + 1.0
        delta = state.theta - mean
        mean = mean + delta / count
        m2 = m2 + delta * (state.theta - mean)
        a = jnp.exp(state.u)
        out = (
            a,
            -a * state.b,
            state.coefficients,
            state.covariance,
            state.theta if store_theta else jnp.zeros((0,), dtype=zeros.dtype),
        )
        return (state, accepted, mean, m2, count), out

    carry0 = (state, jnp.zeros(2, dtype=zeros.dtype), zeros, zeros, jnp.zeros((), zeros.dtype))
    (_, accepted, mean, m2, _), (a, d, coefficients, covariance, theta) = _gibbs.scan_reporting(
        draw_step, carry0, jax.random.split(key_draws, n_draws), on_sweep=on_sweep, phase=1
    )
    return ChainOutput(
        a=a,
        d=d,
        coefficients=coefficients,
        covariance=covariance,
        theta=theta if store_theta else None,
        theta_mean=mean,
        theta_m2=m2,
        acceptance=accepted / (n_draws * thin),
    )


@partial(
    jax.jit,
    static_argnames=("n_warmup", "n_draws", "thin", "moves", "store_theta", "on_sweep"),
)
def run_chains(
    keys: Array,
    inits: State,
    data: _gibbs.Data,
    prior: Prior,
    *,
    n_warmup: int,
    n_draws: int,
    thin: int,
    moves: Moves,
    store_theta: bool,
    on_sweep: _gibbs.OnSweep = None,
) -> ChainOutput:
    """Run independent chains, ``vmap``-ped over ``keys`` and the leading axis of ``inits``."""
    run = partial(
        _run_one_chain,
        n_warmup=n_warmup,
        n_draws=n_draws,
        thin=thin,
        moves=moves,
        store_theta=store_theta,
        on_sweep=on_sweep,
    )
    return jax.vmap(run, in_axes=(0, 0, None, None))(keys, inits, data, prior)
