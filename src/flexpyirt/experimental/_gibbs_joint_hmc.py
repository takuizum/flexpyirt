r"""Jitted joint person–item HMC step of the 3PL Gibbs samplers (DESIGN.md §43.23).

``guessing_step="hmc"``: each sweep is one static HMC transition (Neal, 2011) on
:math:`x=(\boldsymbol\theta,\mathbf u,\mathbf d,\boldsymbol\lambda)`, :math:`u_j=\log a_j`,
:math:`\lambda_j=\mathrm{logit}\,g_j`, with the guessing indicators :math:`W` and the augmentation
integrated out, followed by the location and scale group moves of
:mod:`flexpyirt.experimental._gibbs`. The persons and the items move together, which removes the
person–item coupling that limits the Gibbs sweep (Liu, Wong & Kong, 1994). The metric is
block-diagonal (one variance per person, a dense :math:`3\times3` covariance per item), taken from
the warm-up draws; the step size comes from dual averaging (Hoffman & Gelman, 2014); the number of
leapfrog steps is drawn uniformly from :math:`\{1,\dots,2\bar L\}` each sweep (Bou-Rabee &
Sanz-Serna, 2017). Tuning stops after warm-up. Other settings never reach this module, so their
draws are unchanged.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.special import log_ndtr

from flexpyirt.experimental import _gibbs
from flexpyirt.experimental._gibbs import ChainOutput, Data, Moves, Prior, State

__all__ = [
    "JointHMCSettings",
    "JointTuning",
    "hmc_step",
    "log_target",
    "mean_leapfrog_steps",
    "run_chains",
    "sweep",
]

_EIGEN_FLOOR = 1e-2


class JointHMCSettings(NamedTuple):
    r"""Static settings of the joint HMC step (hashable).

    ``trajectory`` is the mean integration time :math:`T` in whitened units and ``max_steps``
    caps :math:`\bar L=\mathrm{round}(T/\epsilon)`; each sweep takes
    :math:`L\sim\mathrm U\{1,\dots,2\bar L\}` leapfrog steps. ``target_accept``, ``gamma``, ``t0``
    and ``kappa`` are the dual-averaging constants of Hoffman & Gelman (2014), ``initial_step``
    their :math:`\epsilon_0`. ``slope_jacobian=False`` drops the log-Jacobian of
    :math:`u=\log a` and ``guessing_jacobian=False`` that of :math:`\lambda=\mathrm{logit}\,g`;
    tests use them to check that the joint-distribution test notices.
    """

    trajectory: float = float(np.pi)
    max_steps: int = 64
    target_accept: float = 0.8
    gamma: float = 0.05
    t0: float = 10.0
    kappa: float = 0.75
    initial_step: float = 0.1
    slope_jacobian: bool = True
    guessing_jacobian: bool = True


class JointTuning(NamedTuple):
    r"""Step size ``()``, person SDs ``(N,)`` and item Cholesky factors ``(J, 3, 3)``.

    The inverse metric is :math:`\mathrm{diag}(s_i^2)` for the persons and
    :math:`\mathbf L_j\mathbf L_j^\top` for item :math:`j`. A 0-d ``item_chol`` (warm-up only)
    selects the curvature at the current state.
    """

    step_size: Array
    person_sd: Array
    item_chol: Array


def mean_leapfrog_steps(step_size: Array | np.ndarray, settings: JointHMCSettings) -> Array:
    r""":math:`\bar L=\mathrm{clip}(\mathrm{round}(T/\epsilon),1,L_{\max})`."""
    steps: Array = jnp.clip(
        jnp.round(settings.trajectory / jnp.asarray(step_size)), 1, settings.max_steps
    ).astype(jnp.int32)
    return steps


def _item_terms(
    x_j: Array,
    theta: Array,
    y_j: Array,
    observed_j: Array,
    prior: Prior,
    logistic: bool,
    settings: JointHMCSettings,
) -> Array:
    """Log-likelihood of item ``j`` over the persons plus its priors and Jacobians."""
    assert prior.guessing_alpha is not None and prior.guessing_beta is not None
    u, d, lam = x_j[0], x_j[1], x_j[2]
    a = jnp.exp(u)
    eta = a * theta + d
    log_f = jax.nn.log_sigmoid(eta) if logistic else log_ndtr(eta)
    log_not_f = jax.nn.log_sigmoid(-eta) if logistic else log_ndtr(-eta)
    log_g = jax.nn.log_sigmoid(lam)
    log_not_g = jax.nn.log_sigmoid(-lam)
    right = jnp.logaddexp(log_g, log_not_g + log_f)
    wrong = log_not_g + log_not_f
    loglik = jnp.sum(jnp.where(observed_j, jnp.where(y_j > 0.5, right, wrong), 0.0))
    shape_shift = 0.0 if settings.guessing_jacobian else 1.0
    value = (
        loglik
        - 0.5 * (a - prior.slope_mean) ** 2 / prior.slope_sd**2
        - 0.5 * (d - prior.intercept_mean) ** 2 / prior.intercept_sd**2
        + (prior.guessing_alpha - shape_shift) * log_g
        + (prior.guessing_beta - shape_shift) * log_not_g
    )
    return value + u if settings.slope_jacobian else value


def log_target(
    theta: Array,
    x: Array,
    data: Data,
    prior: Prior,
    logistic: bool,
    settings: JointHMCSettings,
) -> Array:
    r"""Log posterior of the 3PL in the joint coordinates (DESIGN.md §43.23).

    :math:`x=(\boldsymbol\theta,\mathbf u,\mathbf d,\boldsymbol\lambda)`:

    .. math::
        \sum_{ij}m_{ij}\big\{y_{ij}\log\big(g_j+(1-g_j)F(\eta_{ij})\big)
        +(1-y_{ij})\log\big((1-g_j)F(-\eta_{ij})\big)\big\}-\tfrac12\sum_i\theta_i^2
        +\sum_j\Big\{\log\pi_a(e^{u_j})+u_j+\log\pi_d(d_j)+\alpha_g\log g_j+\beta_g\log(1-g_j)\Big\}

    with :math:`\eta_{ij}=e^{u_j}\theta_i+d_j`, :math:`g_j=1/(1+e^{-\lambda_j})`, :math:`F=\Phi` or
    the logistic function; :math:`W` and the augmentation are integrated out (DESIGN.md §43.23;
    item 15's joint-step target summed over the items, plus the persons' :math:`N(0,1)` prior).
    ``x`` has shape ``(J, 3)``.
    """
    observed = data.mask > 0.0
    items = jax.vmap(
        partial(_item_terms, prior=prior, logistic=logistic, settings=settings),
        in_axes=(0, None, 1, 1),
    )(x, theta, data.y, observed)
    return jnp.sum(items) - 0.5 * jnp.sum(theta**2)


def _floored_inverse_chol(precision: Array) -> Array:
    """Cholesky factors of the inverses of ``(J, 3, 3)`` matrices with eigenvalues floored."""
    sym = 0.5 * (precision + jnp.swapaxes(precision, -1, -2))
    eigval, eigvec = jnp.linalg.eigh(sym)
    inverse = jnp.einsum("jab,jb,jcb->jac", eigvec, 1.0 / jnp.maximum(eigval, _EIGEN_FLOOR), eigvec)
    chol: Array = jnp.linalg.cholesky(inverse)
    return chol


def curvature_tuning(
    step_size: Array,
    theta: Array,
    x: Array,
    data: Data,
    prior: Prior,
    logistic: bool,
    settings: JointHMCSettings,
) -> JointTuning:
    r"""Metric from the curvature at the current state (warm-up before the first estimate).

    Persons: :math:`s_i=\max(-\partial^2_{\theta_i}\log p,10^{-2})^{-1/2}` (the Hessian in
    :math:`\boldsymbol\theta` is diagonal given the items). Items: the inverse of the
    :math:`3\times3` block :math:`-\nabla^2_{x_j}\log p` with its eigenvalues floored at
    :math:`10^{-2}`, as in the joint guessing step.
    """
    observed = data.mask > 0.0

    def person_part(t: Array) -> Array:
        return log_target(t, x, data, prior, logistic, settings)

    grad_theta = jax.grad(person_part)
    # Diagonal Hessian: H @ 1 is its diagonal.
    diag = jax.jvp(grad_theta, (theta,), (jnp.ones_like(theta),))[1]
    person_sd = 1.0 / jnp.sqrt(jnp.maximum(-diag, _EIGEN_FLOOR))
    hessian = jax.vmap(
        jax.hessian(partial(_item_terms, prior=prior, logistic=logistic, settings=settings)),
        in_axes=(0, None, 1, 1),
    )(x, theta, data.y, observed)
    return JointTuning(step_size, person_sd, _floored_inverse_chol(-hessian))


def _items_to_x(state: State) -> Array:
    assert state.g is not None
    return jnp.stack([jnp.log(state.a), state.d, jnp.log(state.g) - jnp.log1p(-state.g)], axis=-1)


def hmc_step(
    key: Array,
    state: State,
    data: Data,
    prior: Prior,
    tuning: JointTuning,
    settings: JointHMCSettings,
    logistic: bool,
) -> tuple[State, Array, Array]:
    r"""One static HMC transition on the persons and items jointly.

    In whitened coordinates :math:`\theta_i=s_iz_i`, :math:`x_j=\mathbf L_jz_j` with momenta
    :math:`p\sim N(0,\mathbf I)` and :math:`H=-\log p(x)+\tfrac12\|p\|^2`, the leapfrog takes
    :math:`L\sim\mathrm U\{1,\dots,2\bar L\}` steps of size :math:`\epsilon` (drawn independently
    of the state) and accepts with probability :math:`\min(1,e^{H_0-H_1})` (Neal, 2011). A
    non-finite energy rejects.

    Returns
    -------
    tuple
        The new state, the acceptance probability (for dual averaging) and the acceptance
        indicator, both 0-d.
    """
    assert state.g is not None
    theta0 = state.theta
    dtype = theta0.dtype
    x0 = _items_to_x(state)
    sd, chol, eps = tuning.person_sd, tuning.item_chol, tuning.step_size
    key_t, key_x, key_l, key_u = jax.random.split(key, 4)
    p_theta0 = jax.random.normal(key_t, theta0.shape, dtype=dtype)
    p_x0 = jax.random.normal(key_x, x0.shape, dtype=dtype)
    mean_steps = mean_leapfrog_steps(eps, settings)
    n_steps = jax.random.randint(key_l, (), 1, 2 * mean_steps + 1)

    value_and_grad = jax.value_and_grad(
        partial(log_target, data=data, prior=prior, logistic=logistic, settings=settings),
        argnums=(0, 1),
    )

    def whitened_grad(theta: Array, x: Array) -> tuple[Array, Array, Array]:
        logp, (g_theta, g_x) = value_and_grad(theta, x)
        return logp, sd * g_theta, jnp.einsum("jkl,jk->jl", chol, g_x)

    logp0, gz_theta0, gz_x0 = whitened_grad(theta0, x0)

    def body(
        c: tuple[Array, Array, Array, Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
        k, theta, x, p_theta, p_x, gz_theta, gz_x, _ = c
        p_theta = p_theta + 0.5 * eps * gz_theta
        p_x = p_x + 0.5 * eps * gz_x
        theta = theta + eps * sd * p_theta
        x = x + eps * jnp.einsum("jkl,jl->jk", chol, p_x)
        logp, gz_theta, gz_x = whitened_grad(theta, x)
        p_theta = p_theta + 0.5 * eps * gz_theta
        p_x = p_x + 0.5 * eps * gz_x
        return k + 1, theta, x, p_theta, p_x, gz_theta, gz_x, logp

    carry0 = (jnp.zeros((), jnp.int32), theta0, x0, p_theta0, p_x0, gz_theta0, gz_x0, logp0)
    _, theta1, x1, p_theta1, p_x1, _, _, logp1 = jax.lax.while_loop(
        lambda c: c[0] < n_steps, body, carry0
    )
    energy0 = -logp0 + 0.5 * (jnp.sum(p_theta0**2) + jnp.sum(p_x0**2))
    energy1 = -logp1 + 0.5 * (jnp.sum(p_theta1**2) + jnp.sum(p_x1**2))
    log_ratio = energy0 - energy1
    log_ratio = jnp.where(jnp.isfinite(log_ratio), log_ratio, -jnp.inf)
    accept_prob = jnp.exp(jnp.minimum(log_ratio, 0.0))
    accept = jnp.log(jax.random.uniform(key_u, (), dtype=dtype)) < log_ratio
    # Keep the current values exactly when rejected (exp(log a) can differ from a in the last bit).
    new = state._replace(
        theta=jnp.where(accept, theta1, theta0),
        a=jnp.where(accept, jnp.exp(x1[:, 0]), state.a),
        d=jnp.where(accept, x1[:, 1], state.d),
        g=jnp.where(accept, jax.nn.sigmoid(x1[:, 2]), state.g),
    )
    return new, accept_prob, accept.astype(dtype)


def sweep(
    key: Array,
    state: State,
    data: Data,
    prior: Prior,
    moves: Moves,
    tuning: JointTuning,
    settings: JointHMCSettings,
) -> tuple[State, Array, Array]:
    """One joint HMC transition, then the location and scale moves.

    With a 0-d ``tuning.item_chol`` (warm-up only) the metric is the curvature at the current
    state. ``moves.collapsed_items``, ``moves.interweave`` and ``moves.joint_guessing`` are
    ignored. Returns the new state, the rates of :func:`_gibbs.sweep` (``[scale move, HMC
    acceptance, 0]``) and the acceptance probability (0-d).
    """
    _, key_t, key_i, key_l, key_s = jax.random.split(key, 5)
    if tuning.item_chol.ndim == 0:
        tuning = curvature_tuning(
            tuning.step_size,
            state.theta,
            _items_to_x(state),
            data,
            prior,
            moves.logistic,
            settings,
        )
    state, accept_prob, accepted = hmc_step(
        key_i, state, data, prior, tuning, settings, moves.logistic
    )
    state, rates = _gibbs._population_and_moves(
        key_t, key_l, key_s, state, data, prior, moves, accepted
    )
    return state, rates, accept_prob


class _DualAverage(NamedTuple):
    """Dual-averaging state (Hoffman & Gelman, 2014, Algorithm 5)."""

    log_step: Array
    log_step_bar: Array
    h_bar: Array
    mu: Array
    n_updates: Array


def _dual_average_start(step: Array) -> _DualAverage:
    log_step = jnp.log(step)
    zero = jnp.zeros_like(log_step)
    return _DualAverage(log_step, log_step, zero, jnp.log(10.0) + log_step, zero)


def _dual_average_update(
    da: _DualAverage, accept_prob: Array, settings: JointHMCSettings
) -> _DualAverage:
    t = da.n_updates + 1.0
    weight = 1.0 / (t + settings.t0)
    h_bar = (1.0 - weight) * da.h_bar + weight * (settings.target_accept - accept_prob)
    log_step = da.mu - jnp.sqrt(t) / settings.gamma * h_bar
    eta = t ** (-settings.kappa)
    log_step_bar = eta * log_step + (1.0 - eta) * da.log_step_bar
    return _DualAverage(log_step, log_step_bar, h_bar, da.mu, t)


class _Moments(NamedTuple):
    """Welford sums of the persons ``(N,)`` and items ``(J, 3)``, ``(J, 3, 3)``."""

    n: Array
    theta_mean: Array
    theta_m2: Array
    x_mean: Array
    x_m2: Array


def _moments_update(m: _Moments, theta: Array, x: Array, use: Array) -> _Moments:
    n = m.n + use
    safe = jnp.maximum(n, 1.0)
    d_theta = theta - m.theta_mean
    theta_mean = m.theta_mean + use * d_theta / safe
    theta_m2 = m.theta_m2 + use * d_theta * (theta - theta_mean)
    d_x = x - m.x_mean
    x_mean = m.x_mean + use * d_x / safe
    x_m2 = m.x_m2 + use * jnp.einsum("jk,jl->jkl", d_x, x - x_mean)
    return _Moments(n, theta_mean, theta_m2, x_mean, x_m2)


def _regularized_metric(m: _Moments) -> tuple[Array, Array]:
    r"""Stan's regularization :math:`\tfrac{n}{n+5}\hat\Sigma+10^{-3}\tfrac{5}{n+5}\mathbf I`."""
    n = m.n
    shrink = n / (n + 5.0)
    ridge = 1e-3 * 5.0 / (n + 5.0)
    denom = jnp.maximum(n - 1.0, 1.0)
    person_var = shrink * m.theta_m2 / denom + ridge
    item_cov = shrink * m.x_m2 / denom + ridge * jnp.eye(3, dtype=m.x_m2.dtype)
    item_cov = 0.5 * (item_cov + jnp.swapaxes(item_cov, -1, -2))
    return jnp.sqrt(person_var), jnp.linalg.cholesky(item_cov)


def _warmup(
    key: Array,
    init: State,
    data: Data,
    prior: Prior,
    *,
    n_warmup: int,
    moves: Moves,
    settings: JointHMCSettings,
    on_sweep: _gibbs.OnSweep = None,
) -> tuple[State, JointTuning]:
    """Adapt the step size and metric (DESIGN.md §43.23); returns the last state and the tuning.

    Sweeps ``[0, 0.75 W)`` whiten with the current curvature and accumulate the sample moments
    over ``[0.15 W, 0.75 W)``; then the metric is fixed to the regularized sample covariance and
    dual averaging restarts for ``[0.75 W, W)``. The final step size is the averaged iterate.
    """
    dtype = init.theta.dtype
    n_persons, n_items = init.theta.shape[0], init.a.shape[0]
    slow_start = int(0.15 * n_warmup)
    slow_end = int(0.75 * n_warmup)
    keys = jax.random.split(key, n_warmup)
    da0 = _dual_average_start(jnp.asarray(settings.initial_step, dtype=dtype))
    no_chol = jnp.zeros((), dtype=dtype)
    no_sd = jnp.zeros((), dtype=dtype)
    zero = jnp.zeros((), dtype=dtype)
    moments0 = _Moments(
        zero,
        jnp.zeros(n_persons, dtype=dtype),
        jnp.zeros(n_persons, dtype=dtype),
        jnp.zeros((n_items, 3), dtype=dtype),
        jnp.zeros((n_items, 3, 3), dtype=dtype),
    )

    def local_step(
        carry: tuple[State, _DualAverage, _Moments], xs: tuple[Array, Array]
    ) -> tuple[tuple[State, _DualAverage, _Moments], None]:
        state, da, moments = carry
        k, i = xs
        tuning = JointTuning(jnp.exp(da.log_step), no_sd, no_chol)
        state, _, accept_prob = sweep(k, state, data, prior, moves, tuning, settings)
        da = _dual_average_update(da, accept_prob, settings)
        use = (i >= slow_start).astype(dtype)
        moments = _moments_update(moments, state.theta, _items_to_x(state), use)
        return (state, da, moments), None

    (state, da, moments), _ = _gibbs.scan_reporting(
        local_step,
        (init, da0, moments0),
        (keys[:slow_end], jnp.arange(slow_end)),
        on_sweep=on_sweep,
        phase=0,
        total=n_warmup,
    )
    person_sd, item_chol = _regularized_metric(moments)
    da = _dual_average_start(jnp.exp(da.log_step_bar))

    def fixed_step(
        carry: tuple[State, _DualAverage], k: Array
    ) -> tuple[tuple[State, _DualAverage], None]:
        state, da = carry
        tuning = JointTuning(jnp.exp(da.log_step), person_sd, item_chol)
        state, _, accept_prob = sweep(k, state, data, prior, moves, tuning, settings)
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
    return state, JointTuning(jnp.exp(da.log_step_bar), person_sd, item_chol)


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
    settings: JointHMCSettings,
    store_theta: bool,
    on_sweep: _gibbs.OnSweep = None,
) -> tuple[ChainOutput, JointTuning]:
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
    ) -> tuple[
        tuple[State, Array, Array, Array, Array], tuple[Array, Array, Array | None, Array | None]
    ]:
        state, accepted_total, mean, m2, count = carry

        def thin_step(c: tuple[State, Array], kk: Array) -> tuple[tuple[State, Array], None]:
            s, acc = c
            s_new, rates, _ = sweep(kk, s, data, prior, moves, tuning, settings)
            return (s_new, acc + rates), None

        (state, accepted_total), _ = jax.lax.scan(
            thin_step, (state, accepted_total), jax.random.split(k, thin)
        )
        count = count + 1.0
        delta = state.theta - mean
        mean = mean + delta / count
        m2 = m2 + delta * (state.theta - mean)
        out = (state.a, state.d, state.theta if store_theta else None, state.g)
        return (state, accepted_total, mean, m2, count), out

    carry0 = (
        state,
        jnp.zeros(3, dtype=zeros.dtype),
        zeros,
        zeros,
        jnp.zeros((), dtype=zeros.dtype),
    )
    (_, accepted_total, mean, m2, _), (a, d, theta, g) = _gibbs.scan_reporting(
        draw_step, carry0, jax.random.split(key_draws, n_draws), on_sweep=on_sweep, phase=1
    )
    out = ChainOutput(
        a=a,
        d=d,
        theta=theta,
        theta_mean=mean,
        theta_m2=m2,
        acceptance=accepted_total / (n_draws * thin),
        g=g,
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
    settings: JointHMCSettings,
    store_theta: bool,
    on_sweep: _gibbs.OnSweep = None,
) -> tuple[ChainOutput, JointTuning]:
    """Run independent chains with the joint HMC step, ``vmap``-ped over chains.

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
    out: tuple[ChainOutput, JointTuning] = jax.vmap(run, in_axes=(0, 0, None, None))(
        keys, inits, data, prior
    )
    return out
