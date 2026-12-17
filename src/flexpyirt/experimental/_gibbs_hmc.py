r"""Jitted HMC item step of the 2PL Gibbs samplers (DESIGN.md §43.5, ``item_step="hmc"``).

The persons keep their conjugate draw given the augmentation; each item pair :math:`(a_j,d_j)` is
then updated by one static HMC transition (Neal, 2011) on :math:`p(a_j,d_j\mid\theta,y)` with the
augmentation integrated out, in the coordinates :math:`(u_j,d_j)`, :math:`u_j=\log a_j`. The
leapfrog runs in whitened coordinates :math:`x_j=\mathbf L_jz_j` (dense :math:`2\times2` inverse
metric :math:`\mathbf L_j\mathbf L_j^\top`) for about a quarter period, :math:`\pi/2`. During
warm-up the metric comes from the curvature of the conditional and the step size from dual
averaging (Hoffman & Gelman, 2014); both are fixed afterwards. The rest of the sweep (augmentation,
persons, group moves) reuses :mod:`flexpyirt.experimental._gibbs` with the same random streams, so
the other item steps are untouched.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from flexpyirt.experimental import _gibbs
from flexpyirt.experimental._gibbs import ChainOutput, Data, Moves, Prior, State

__all__ = [
    "HMCSettings",
    "Tuning",
    "hmc_items",
    "item_precision",
    "leapfrog_steps",
    "run_chains",
    "sweep",
]


class HMCSettings(NamedTuple):
    r"""Static settings of the HMC item step (hashable).

    ``trajectory`` is the integration time in whitened units, ``max_steps`` caps the leapfrog steps
    and ``jitter`` the relative step-size jitter. ``target_accept``, ``gamma``, ``t0`` and
    ``kappa`` are the dual-averaging constants of Hoffman & Gelman (2014), ``initial_step`` their
    :math:`\epsilon_0`. ``log_jacobian=False`` drops the log-Jacobian of :math:`u=\log a`; tests
    use it to check that the joint-distribution test notices.
    """

    trajectory: float = 0.5 * float(np.pi)
    max_steps: int = 32
    jitter: float = 0.1
    target_accept: float = 0.8
    gamma: float = 0.05
    t0: float = 10.0
    kappa: float = 0.75
    initial_step: float = 1.0
    log_jacobian: bool = True


class Tuning(NamedTuple):
    """Step sizes ``(J,)`` and Cholesky factors ``(J, 2, 2)`` of the inverse metrics."""

    step_size: Array
    chol: Array


def leapfrog_steps(step_size: Array | np.ndarray, settings: HMCSettings) -> Array:
    r"""Leapfrog steps :math:`L_j=\mathrm{clip}(\mathrm{round}(T/\epsilon_j),1,L_{\max})`."""
    steps: Array = jnp.clip(
        jnp.round(settings.trajectory / jnp.asarray(step_size)), 1, settings.max_steps
    ).astype(jnp.int32)
    return steps


def _log_target(
    x: Array, theta: Array, data: Data, prior: Prior, logistic: bool, log_jacobian: bool
) -> Array:
    r"""Per-item log target :math:`\ell_j(e^{u_j},d_j)+u_j` at ``x`` of shape ``(J, 2)``."""
    u, d = x[:, 0], x[:, 1]
    value = _gibbs._item_log_posterior(jnp.exp(u), d, theta, data, prior, logistic)[0]
    return value + u if log_jacobian else value


def item_precision(state: State, data: Data, prior: Prior, logistic: bool) -> Array:
    r"""Curvature of the conditional in :math:`(\log a_j,d_j)`, for the metric.

    :math:`\mathbf P_j=\mathbf D_j(-\nabla^2\ell_j)\mathbf D_j` with
    :math:`\mathbf D_j=\mathrm{diag}(a_j,1)`: the Hessian in :math:`(a_j,d_j)` of the collapsed
    step mapped to :math:`(\log a_j,d_j)` without the first-derivative term, so it is positive
    definite (:math:`\ell_j` is concave in :math:`(a_j,d_j)`). Returns ``(J, 2, 2)``.
    """
    _, _, hess = _gibbs._item_log_posterior(state.a, state.d, state.theta, data, prior, logistic)
    scale = jnp.stack([state.a, jnp.ones_like(state.a)], axis=-1)
    precision: Array = -hess * scale[:, :, None] * scale[:, None, :]
    return precision


def _chol_of_inverse(precision: Array) -> Array:
    """Cholesky factors of the inverses of ``(J, 2, 2)`` positive-definite matrices."""
    chol: Array = jnp.linalg.cholesky(jnp.linalg.inv(precision))
    return chol


def hmc_items(
    key: Array,
    state: State,
    data: Data,
    prior: Prior,
    tuning: Tuning,
    settings: HMCSettings,
    logistic: bool,
) -> tuple[State, Array, Array]:
    r"""One static HMC transition per item on :math:`p(\log a_j,d_j\mid\theta,y)`.

    With :math:`x_j=\mathbf L_jz_j` and :math:`H=-\ell_j(x_j)+\tfrac12\|p_j\|^2`,
    :math:`p_j\sim N(0,\mathbf I)`, the leapfrog takes
    :math:`L_j=\mathrm{clip}(\mathrm{round}(T/\epsilon_j),1,L_{\max})` steps of size
    :math:`\epsilon_j\,\mathrm U(1-c,1+c)` and accepts with probability
    :math:`\min(1,e^{H_0-H_1})` (Neal, 2011). The items move in lockstep (a ``while_loop`` up to
    :math:`\max_jL_j`, masked per item). A non-finite energy rejects.

    Returns
    -------
    tuple
        The new state, the acceptance probabilities ``(J,)`` (for dual averaging) and the
        acceptance indicators ``(J,)``.
    """
    theta = state.theta
    dtype = theta.dtype
    n_items = state.a.shape[0]
    target = partial(
        _log_target,
        theta=theta,
        data=data,
        prior=prior,
        logistic=logistic,
        log_jacobian=settings.log_jacobian,
    )

    def value_and_grad(x: Array) -> tuple[Array, Array]:
        # The items are independent given theta: the gradient of the sum is the per-item gradient.
        (_, values), grad = jax.value_and_grad(
            lambda v: (jnp.sum(target(v)), target(v)), has_aux=True
        )(x)
        return values, grad

    chol = tuning.chol
    key_p, key_e, key_u = jax.random.split(key, 3)
    x0 = jnp.stack([jnp.log(state.a), state.d], axis=-1)
    z0 = jnp.linalg.solve(chol, x0[..., None])[..., 0]
    p0 = jax.random.normal(key_p, (n_items, 2), dtype=dtype)
    jitter = jax.random.uniform(
        key_e,
        (n_items,),
        dtype=dtype,
        minval=1.0 - settings.jitter,
        maxval=1.0 + settings.jitter,
    )
    eps = tuning.step_size * jitter
    n_steps = leapfrog_steps(tuning.step_size, settings)

    def to_z(g: Array) -> Array:
        return jnp.einsum("jkl,jk->jl", chol, g)

    logp0, g0 = value_and_grad(x0)
    carry0 = (jnp.zeros((), jnp.int32), z0, p0, to_z(g0), logp0)

    def cond(c: tuple[Array, Array, Array, Array, Array]) -> Array:
        return c[0] < jnp.max(n_steps)

    def body(
        c: tuple[Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array]:
        k, z, p, gz, logp = c
        active = (k < n_steps)[:, None]
        p_half = p + 0.5 * eps[:, None] * gz
        z_new = z + eps[:, None] * p_half
        logp_new, g_new = value_and_grad(jnp.einsum("jkl,jl->jk", chol, z_new))
        gz_new = to_z(g_new)
        p_new = p_half + 0.5 * eps[:, None] * gz_new
        return (
            k + 1,
            jnp.where(active, z_new, z),
            jnp.where(active, p_new, p),
            jnp.where(active, gz_new, gz),
            jnp.where(active[:, 0], logp_new, logp),
        )

    _, z1, p1, _, logp1 = jax.lax.while_loop(cond, body, carry0)
    energy0 = -logp0 + 0.5 * jnp.sum(p0**2, axis=-1)
    energy1 = -logp1 + 0.5 * jnp.sum(p1**2, axis=-1)
    log_ratio = energy0 - energy1
    log_ratio = jnp.where(jnp.isfinite(log_ratio), log_ratio, -jnp.inf)
    accept_prob = jnp.exp(jnp.minimum(log_ratio, 0.0))
    accept = jnp.log(jax.random.uniform(key_u, (n_items,), dtype=dtype)) < log_ratio
    x1 = jnp.einsum("jkl,jl->jk", chol, z1)
    new = jnp.where(accept[:, None], x1, x0)
    # Keep the current slope exactly when rejected (exp(log a) can differ from a in the last bit).
    a_new = jnp.where(accept, jnp.exp(new[:, 0]), state.a)
    return state._replace(a=a_new, d=new[:, 1]), accept_prob, accept.astype(dtype)


def sweep(
    key: Array,
    state: State,
    data: Data,
    prior: Prior,
    moves: Moves,
    tuning: Tuning,
    settings: HMCSettings,
) -> tuple[State, Array, Array, Array]:
    """One sweep with the HMC item step, then the group moves.

    The augmentation, the persons and the moves are those of :func:`_gibbs.sweep` for the
    one-group, one-factor 2PL, with the same key split; ``moves.collapsed_items`` and
    ``moves.interweave`` are ignored. With
    a 0-d ``tuning.chol`` (warm-up only) the metric is the curvature at the current state.

    Returns
    -------
    tuple
        The new state; the acceptance rates of :func:`_gibbs.sweep` (``[scale move, mean item
        acceptance, 0]``); the per-item acceptance
        probabilities ``(J,)``; and the curvature ``(J, 2, 2)`` used for the metric (the
        current-state curvature during warm-up, otherwise zeros).
    """
    key_z, key_t, key_i, key_l, key_s = jax.random.split(key, 5)
    if moves.logistic:
        w = _gibbs._draw_omega(key_z, state)
        wu = data.y - 0.5
    else:
        z = _gibbs._draw_z(key_z, state, data)
        w, wu = jnp.ones_like(z), z
    theta = _gibbs._draw_theta(key_t, w, wu, state, data)
    state = state._replace(theta=theta)
    if tuning.chol.ndim == 0:
        precision = item_precision(state, data, prior, moves.logistic)
        tuning = Tuning(step_size=tuning.step_size, chol=_chol_of_inverse(precision))
    else:
        precision = jnp.zeros_like(tuning.chol)
    state, accept_prob, accepted = hmc_items(
        key_i, state, data, prior, tuning, settings, moves.logistic
    )
    state, rates = _gibbs._population_and_moves(
        key_t, key_l, key_s, state, data, prior, moves, jnp.mean(accepted)
    )
    return state, rates, accept_prob, precision


class _DualAverage(NamedTuple):
    """Dual-averaging state per item (Hoffman & Gelman, 2014, Algorithm 5)."""

    log_step: Array
    log_step_bar: Array
    h_bar: Array
    mu: Array
    n_updates: Array


def _dual_average_start(step: Array) -> _DualAverage:
    log_step = jnp.log(step)
    zeros = jnp.zeros_like(log_step)
    return _DualAverage(
        log_step=log_step,
        log_step_bar=log_step,
        h_bar=zeros,
        mu=jnp.log(10.0) + log_step,
        n_updates=jnp.zeros((), dtype=log_step.dtype),
    )


def _dual_average_update(
    da: _DualAverage, accept_prob: Array, settings: HMCSettings
) -> _DualAverage:
    t = da.n_updates + 1.0
    weight = 1.0 / (t + settings.t0)
    h_bar = (1.0 - weight) * da.h_bar + weight * (settings.target_accept - accept_prob)
    log_step = da.mu - jnp.sqrt(t) / settings.gamma * h_bar
    eta = t ** (-settings.kappa)
    log_step_bar = eta * log_step + (1.0 - eta) * da.log_step_bar
    return _DualAverage(log_step, log_step_bar, h_bar, da.mu, t)


def _warmup(
    key: Array,
    init: State,
    data: Data,
    prior: Prior,
    *,
    n_warmup: int,
    moves: Moves,
    settings: HMCSettings,
    on_sweep: _gibbs.OnSweep = None,
) -> tuple[State, Tuning]:
    """Adapt the step sizes and metrics (DESIGN.md §43.5); returns the last state and the tuning.

    Sweeps ``[0, 0.75 W)`` whiten with the current curvature and accumulate it over
    ``[0.15 W, 0.75 W)``; then the metric is fixed to the inverse of the mean and dual averaging
    restarts for ``[0.75 W, W)``. The final step size is the averaged iterate.
    """
    n_items = init.a.shape[0]
    dtype = init.theta.dtype
    slow_start = int(0.15 * n_warmup)
    slow_end = int(0.75 * n_warmup)
    keys = jax.random.split(key, n_warmup)
    da0 = _dual_average_start(jnp.full(n_items, settings.initial_step, dtype=dtype))
    no_chol = jnp.zeros((), dtype=dtype)

    def local_step(
        carry: tuple[State, _DualAverage, Array, Array], xs: tuple[Array, Array]
    ) -> tuple[tuple[State, _DualAverage, Array, Array], None]:
        state, da, total, count = carry
        k, i = xs
        tuning = Tuning(step_size=jnp.exp(da.log_step), chol=no_chol)
        state, _, accept_prob, precision = sweep(k, state, data, prior, moves, tuning, settings)
        da = _dual_average_update(da, accept_prob, settings)
        use = (i >= slow_start).astype(dtype)
        return (state, da, total + use * precision, count + use), None

    total0 = jnp.zeros((n_items, 2, 2), dtype=dtype)
    (state, da, total, count), _ = _gibbs.scan_reporting(
        local_step,
        (init, da0, total0, jnp.zeros((), dtype=dtype)),
        (keys[:slow_end], jnp.arange(slow_end)),
        on_sweep=on_sweep,
        phase=0,
        total=n_warmup,
    )
    identity = jnp.broadcast_to(jnp.eye(2, dtype=dtype), (n_items, 2, 2))
    mean_precision = jnp.where(count > 0, total / jnp.maximum(count, 1.0), identity)
    chol = _chol_of_inverse(mean_precision)
    da = _dual_average_start(jnp.exp(da.log_step_bar))

    def fixed_step(
        carry: tuple[State, _DualAverage], k: Array
    ) -> tuple[tuple[State, _DualAverage], None]:
        state, da = carry
        tuning = Tuning(step_size=jnp.exp(da.log_step), chol=chol)
        state, _, accept_prob, _ = sweep(k, state, data, prior, moves, tuning, settings)
        return (state, _dual_average_update(da, accept_prob, settings)), None

    (state, da), _ = _gibbs.scan_reporting(
        fixed_step,
        (state, da),
        keys[slow_end:],
        on_sweep=on_sweep,
        phase=0,
        offset=slow_end,
        total=n_warmup,
    )
    return state, Tuning(step_size=jnp.exp(da.log_step_bar), chol=chol)


def _run_one_chain(
    key: Array,
    init: State,
    data: Data,
    prior: Prior,
    *,
    n_warmup: int,
    n_draws: int,
    thin: int,
    moves: Moves,
    settings: HMCSettings,
    store_theta: bool,
    on_sweep: _gibbs.OnSweep = None,
) -> tuple[ChainOutput, Tuning]:
    # The draw phase mirrors _gibbs._run_one_chain with the HMC sweep and the frozen tuning.
    key_warmup, key_draws = jax.random.split(key)
    state, tuning = _warmup(
        key_warmup,
        init,
        data,
        prior,
        n_warmup=n_warmup,
        moves=moves,
        settings=settings,
        on_sweep=on_sweep,
    )
    n_persons = init.theta.shape[0]
    zeros = jnp.zeros(n_persons, dtype=init.theta.dtype)

    def draw_step(
        carry: tuple[State, Array, Array, Array, Array], k: Array
    ) -> tuple[tuple[State, Array, Array, Array, Array], tuple[Array, Array, Array | None]]:
        state, accepted_total, mean, m2, count = carry

        def thin_step(c: tuple[State, Array], kk: Array) -> tuple[tuple[State, Array], None]:
            s, acc = c
            s_new, accepted, _, _ = sweep(kk, s, data, prior, moves, tuning, settings)
            return (s_new, acc + accepted), None

        (state, accepted_total), _ = jax.lax.scan(
            thin_step, (state, accepted_total), jax.random.split(k, thin)
        )
        count = count + 1.0
        delta = state.theta - mean
        mean = mean + delta / count
        m2 = m2 + delta * (state.theta - mean)
        out = (state.a, state.d, state.theta if store_theta else None)
        return (state, accepted_total, mean, m2, count), out

    carry0 = (
        state,
        jnp.zeros(3, dtype=zeros.dtype),
        zeros,
        zeros,
        jnp.zeros((), dtype=zeros.dtype),
    )
    (_, accepted_total, mean, m2, _), (a, d, theta) = _gibbs.scan_reporting(
        draw_step, carry0, jax.random.split(key_draws, n_draws), on_sweep=on_sweep, phase=1
    )
    out = ChainOutput(
        a=a,
        d=d,
        theta=theta,
        theta_mean=mean,
        theta_m2=m2,
        acceptance=accepted_total / (n_draws * thin),
    )
    return out, tuning


@partial(
    jax.jit,
    static_argnames=("n_warmup", "n_draws", "thin", "moves", "settings", "store_theta", "on_sweep"),
)
def run_chains(
    keys: Array,
    inits: State,
    data: Data,
    prior: Prior,
    *,
    n_warmup: int,
    n_draws: int,
    thin: int,
    moves: Moves,
    settings: HMCSettings,
    store_theta: bool,
    on_sweep: _gibbs.OnSweep = None,
) -> tuple[ChainOutput, Tuning]:
    """Run independent chains with the HMC item step, ``vmap``-ped over chains.

    Returns the draws (as :func:`_gibbs.run_chains`) and the adapted tuning per chain.
    """
    run = partial(
        _run_one_chain,
        n_warmup=n_warmup,
        n_draws=n_draws,
        thin=thin,
        moves=moves,
        settings=settings,
        store_theta=store_theta,
        on_sweep=on_sweep,
    )
    out: tuple[ChainOutput, Tuning] = jax.vmap(run, in_axes=(0, 0, None, None))(
        keys, inits, data, prior
    )
    return out
