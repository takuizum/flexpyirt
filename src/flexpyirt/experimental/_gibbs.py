r"""Jitted kernels of the probit and logistic 2PL Gibbs samplers (DESIGN.md §43).

Model: :math:`P(y_{ij}=1\mid\theta_i)=F(a_j\theta_i+d_j)` with :math:`F=\Phi` (probit; Albert,
1992) or the logistic function (Pólya–Gamma augmentation; Polson, Scott & Windle, 2013),
:math:`\theta_i\sim N(0,1)`, :math:`a_j\sim N(\mu_a,\sigma_a^2)` truncated to :math:`a_j>0`,
:math:`d_j\sim N(\mu_d,\sigma_d^2)`. One sweep draws the augmentation, the persons, the item pairs
and then the group moves along the location / scale ridge (Liu & Sabatti, 2000). Both
augmentations make the likelihood Gaussian in :math:`\eta_{ij}`: with weights :math:`w_{ij}` and
weighted pseudo-responses :math:`(wu)_{ij}` it is
:math:`\exp\{(wu)_{ij}\eta_{ij}-w_{ij}\eta_{ij}^2/2\}`, where :math:`w=1`, :math:`wu=Z` for the
probit and :math:`w=\omega\sim\mathrm{PG}(1,\eta)`, :math:`wu=y-1/2` for the logit. The Rasch
model is the same sweep with one slope shared by all items (``Moves(common_slope=True)``;
DESIGN.md §43.11): :math:`\theta_i=\tau z_i`, :math:`z_i\sim N(0,1)`, :math:`a_j=a=\tau`, so the
state's ``theta`` holds :math:`z` and its ``a`` holds :math:`J` equal entries. With several groups
(DESIGN.md §43.13) :math:`\theta_i\sim N(\mu_{g(i)},\sigma_{g(i)}^2)`, the reference group (index
0) at :math:`N(0,1)`; the population parameters are drawn after the items and the group moves
carry them along. Everything here is a pure function of arrays; names, validation and results live
in :mod:`flexpyirt.experimental.gibbs`.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.special import log_ndtr, ndtr, ndtri

from flexpyirt.errors import SpecificationError
from flexpyirt.experimental._polya_gamma import polya_gamma

__all__ = [
    "Data",
    "Moves",
    "Prior",
    "State",
    "run_chains",
    "std_normal_above",
    "std_normal_between",
    "sweep",
]

_TAIL_LIMIT = 37.0
"""Truncation points beyond this are clipped (DESIGN.md §43.4)."""


class Data(NamedTuple):
    """Responses (0/1, missing set to 0) and the observation mask (1 observed, 0 missing).

    With several groups, ``group`` maps each person to a group index (0 is the reference group)
    and ``group_size`` holds the number of persons per group (float, shape ``(G,)``); both are
    ``None`` for one group.
    """

    y: Array
    mask: Array
    group: Array | None = None
    group_size: Array | None = None


class Prior(NamedTuple):
    """Means and SDs of the slope (truncated to positive) and intercept priors.

    ``group_mean_*`` and ``group_sd_*`` are the means and SDs of the priors of the focal groups'
    means and SDs (the latter truncated to positive); ``None`` for one group (DESIGN.md §43.13).
    """

    slope_mean: Array
    slope_sd: Array
    intercept_mean: Array
    intercept_sd: Array
    group_mean_mean: Array | None = None
    group_mean_sd: Array | None = None
    group_sd_mean: Array | None = None
    group_sd_sd: Array | None = None


class State(NamedTuple):
    """Carried state of one chain (``Z`` is redrawn at the start of each sweep).

    ``group_mean`` and ``group_sd`` (shape ``(G,)``, entry 0 fixed at 0 and 1) are the population
    parameters with several groups and ``None`` with one.
    """

    theta: Array
    a: Array
    d: Array
    group_mean: Array | None = None
    group_sd: Array | None = None


class Moves(NamedTuple):
    """Which group moves follow the sweep (static; hashable).

    ``scale_shape_offset`` is 0 for the correct move; tests set it to break the move's Jacobian and
    check that the joint-distribution test notices. ``collapsed_items`` replaces the augmented item
    draw by the partially collapsed Metropolis step of :func:`_collapsed_items`. ``interweave``
    (only without ``collapsed_items``) follows the augmented item draw by the ancillary one of
    :func:`_ancillary_items` (ASIS; probit only). ``logistic`` selects the logistic model and its
    Pólya–Gamma augmentation. ``common_slope`` ties the slopes into one (the Rasch model in its
    non-centered parameterization, DESIGN.md §43.11; not with ``interweave`` or several groups).
    ``move_group_means`` is ``True`` for the correct location move with several groups; tests
    clear it to leave the focal groups' means in place and check that the joint-distribution test
    notices.
    """

    location: bool = True
    scale: bool = True
    scale_shape_offset: float = 0.0
    collapsed_items: bool = True
    newton_steps: int = 8
    interweave: bool = False
    logistic: bool = False
    common_slope: bool = False
    move_group_means: bool = True


def std_normal_above(key: Array, lower: Array) -> Array:
    r"""Draw :math:`X\sim N(0,1)` conditional on :math:`X>l`, elementwise.

    Inversion on the side that keeps precision (DESIGN.md §43.4):
    :math:`X=\Phi^{-1}(\Phi(l)+U\Phi(-l))` for :math:`l<0` and
    :math:`X=-\Phi^{-1}(U\Phi(-l))` for :math:`l\ge0`, :math:`U\sim\mathrm U(0,1)`.
    :math:`l` is clipped to :math:`[-37,37]`.

    Parameters
    ----------
    key : jax.Array
        PRNG key.
    lower : jax.Array
        Truncation points :math:`l`.

    Returns
    -------
    jax.Array
        Draws, same shape as ``lower``.
    """
    lower = jnp.clip(lower, -_TAIL_LIMIT, _TAIL_LIMIT)
    tiny = np.finfo(lower.dtype).tiny
    u = jax.random.uniform(key, lower.shape, dtype=lower.dtype, minval=tiny, maxval=1.0)
    upper_mass = ndtr(-lower)
    below = jnp.minimum(ndtr(lower) + u * upper_mass, 1.0 - np.finfo(lower.dtype).epsneg)
    x_negative = ndtri(below)
    x_positive = -ndtri(u * upper_mass)
    x = jnp.where(lower < 0.0, x_negative, x_positive)
    # u * Phi(-l) can underflow for l near the clip; the draw is then l to within O(1/l).
    x = jnp.where(jnp.isfinite(x), x, lower)
    return jnp.maximum(x, lower)


def std_normal_between(key: Array, lower: Array, upper: Array) -> Array:
    r"""Draw :math:`X\sim N(0,1)` conditional on :math:`l<X<u`, elementwise.

    Inversion on the side that keeps precision: in the upper tail (:math:`l\ge0`)
    :math:`X=-\Phi^{-1}(\Phi(-l)-U(\Phi(-l)-\Phi(-u)))`, otherwise
    :math:`X=\Phi^{-1}(\Phi(l)+U(\Phi(u)-\Phi(l)))`; infinite bounds are allowed. The draw is
    clipped to :math:`[l,u]` against rounding in very narrow intervals.

    Parameters
    ----------
    key : jax.Array
        PRNG key.
    lower, upper : jax.Array
        Bounds :math:`l<u` (broadcast together).

    Returns
    -------
    jax.Array
        Draws.
    """
    lower, upper = jnp.broadcast_arrays(lower, upper)
    lo = jnp.clip(lower, -_TAIL_LIMIT, _TAIL_LIMIT)
    hi = jnp.clip(upper, -_TAIL_LIMIT, _TAIL_LIMIT)
    tiny = np.finfo(lo.dtype).tiny
    u = jax.random.uniform(key, lo.shape, dtype=lo.dtype, minval=tiny, maxval=1.0)
    upper_tail = lo >= 0.0
    tail_lo, tail_hi = ndtr(-lo), ndtr(-hi)
    x_upper = -ndtri(tail_lo - u * (tail_lo - tail_hi))
    cdf_lo, cdf_hi = ndtr(lo), ndtr(hi)
    x_lower = ndtri(cdf_lo + u * (cdf_hi - cdf_lo))
    x = jnp.where(upper_tail, x_upper, x_lower)
    x = jnp.where(jnp.isfinite(x), x, jnp.where(upper_tail, lo, hi))
    return jnp.clip(x, lo, hi)


def _draw_z(key: Array, state: State, data: Data) -> Array:
    r"""Draw :math:`Z_{ij}\sim N(\eta_{ij},1)` truncated to the side of :math:`y_{ij}` (§43.4.1)."""
    eta = state.theta[:, None] * state.a[None, :] + state.d[None, :]
    sign = 2.0 * data.y - 1.0
    x = std_normal_above(key, -sign * eta)
    return eta + sign * x


def _draw_omega(key: Array, state: State) -> Array:
    r"""Draw :math:`\omega_{ij}\sim\mathrm{PG}(1,\eta_{ij})` (logistic model)."""
    eta = state.theta[:, None] * state.a[None, :] + state.d[None, :]
    return polya_gamma(key, eta)


def _draw_theta(key: Array, w: Array, wu: Array, state: State, data: Data) -> Array:
    r"""Draw the persons given the augmentation (§43.4.2).

    :math:`\theta_i\sim N(v_i\sum_j m_{ij}a_j((wu)_{ij}-w_{ij}d_j), v_i)`,
    :math:`v_i=(1+\sum_j m_{ij}w_{ij}a_j^2)^{-1}`; :math:`w=1`, :math:`wu=Z` for the probit. With
    several groups (§43.13) the prior :math:`N(\mu_g,\sigma_g^2)` of the person's group gives
    :math:`v_i=(\sigma_g^{-2}+\sum_jm_{ij}w_{ij}a_j^2)^{-1}` and adds :math:`\mu_g/\sigma_g^2` to
    the sum.
    """
    a = state.a[None, :]
    data_precision = jnp.sum(data.mask * w * a**2, axis=1)
    data_shift = jnp.sum(data.mask * a * (wu - w * state.d[None, :]), axis=1)
    if state.group_mean is None or state.group_sd is None or data.group is None:
        precision = 1.0 + data_precision
        mean = data_shift / precision
    else:
        # Several groups (§43.13): the prior N(mu_g, sigma_g^2) of the person's own group.
        prior_precision = 1.0 / state.group_sd[data.group] ** 2
        precision = prior_precision + data_precision
        mean = (prior_precision * state.group_mean[data.group] + data_shift) / precision
    return mean + jax.random.normal(key, mean.shape, dtype=mean.dtype) / jnp.sqrt(precision)


class _ItemSums(NamedTuple):
    r"""Per-item likelihood sums of the item block given the augmentation (no prior terms).

    :math:`\sum_i m_{ij}w_{ij}\theta_i^2`, :math:`\sum_i m_{ij}w_{ij}\theta_i`,
    :math:`\sum_i m_{ij}w_{ij}`, :math:`\sum_i m_{ij}\theta_i(wu)_{ij}`,
    :math:`\sum_i m_{ij}(wu)_{ij}`.
    """

    tt: Array
    t1: Array
    one: Array
    tu: Array
    u: Array


def _item_sums(w: Array, wu: Array, theta: Array, data: Data) -> _ItemSums:
    mw = data.mask * w
    mwu = data.mask * wu
    t = theta[:, None]
    return _ItemSums(
        tt=jnp.sum(mw * t**2, axis=0),
        t1=jnp.sum(mw * t, axis=0),
        one=jnp.sum(mw, axis=0),
        tu=jnp.sum(t * mwu, axis=0),
        u=jnp.sum(mwu, axis=0),
    )


def _draw_items(
    key: Array, w: Array, wu: Array, theta: Array, data: Data, prior: Prior
) -> tuple[Array, Array]:
    r"""Exact draw of :math:`(a_j,d_j)` from the truncated bivariate normal of §43.4.3.

    With precision :math:`\mathbf P_j=\boldsymbol\Lambda_0+\sum_i m_{ij}w_{ij}\mathbf x_i
    \mathbf x_i^\top` and :math:`\mathbf r_j=\boldsymbol\Lambda_0\boldsymbol\beta_0+\sum_i m_{ij}
    \mathbf x_i(wu)_{ij}`,
    :math:`a_j` has the marginal :math:`N(b_{j1},\,1/(P_{11}-P_{12}^2/P_{22}))` truncated to
    :math:`a_j>0` and :math:`d_j\mid a_j\sim N((r_{j2}-P_{12}a_j)/P_{22},\,1/P_{22})`.
    """
    sums = _item_sums(w, wu, theta, data)
    lam_a = 1.0 / prior.slope_sd**2
    lam_d = 1.0 / prior.intercept_sd**2
    p_aa = lam_a + sums.tt
    p_ad = sums.t1
    p_dd = lam_d + sums.one
    r_a = lam_a * prior.slope_mean + sums.tu
    r_d = lam_d * prior.intercept_mean + sums.u
    det = p_aa * p_dd - p_ad**2
    mean_a = (p_dd * r_a - p_ad * r_d) / det
    sd_a = jnp.sqrt(p_dd / det)
    key_a, key_d = jax.random.split(key)
    a = mean_a + sd_a * std_normal_above(key_a, -mean_a / sd_a)
    mean_d = (r_d - p_ad * a) / p_dd
    d = mean_d + jax.random.normal(key_d, a.shape, dtype=a.dtype) / jnp.sqrt(p_dd)
    return a, d


def _draw_common_items(
    key: Array, w: Array, wu: Array, theta: Array, data: Data, prior: Prior
) -> tuple[Array, Array]:
    r"""Exact draw of the common slope and the intercepts (Rasch; DESIGN.md §43.11).

    :math:`(a,d_1,\dots,d_J)` is normal with the arrowhead precision
    :math:`P_{aa}=\lambda_a+\sum_{ij}m_{ij}w_{ij}z_i^2`, :math:`P_{ad_j}=\sum_im_{ij}w_{ij}z_i`,
    :math:`P_{d_jd_j}=\lambda_d+\sum_im_{ij}w_{ij}`. With the :math:`d_j` integrated out,
    :math:`a\sim N(\tilde r/\tilde P,1/\tilde P)` truncated to :math:`a>0`,
    :math:`\tilde P=P_{aa}-\sum_jP_{ad_j}^2/P_{d_jd_j}`,
    :math:`\tilde r=r_a-\sum_jP_{ad_j}r_{d_j}/P_{d_jd_j}`; then
    :math:`d_j\mid a\sim N((r_{d_j}-P_{ad_j}a)/P_{d_jd_j},1/P_{d_jd_j})`. Returns the slope
    broadcast to the :math:`J` items.
    """
    sums = _item_sums(w, wu, theta, data)
    lam_a = 1.0 / prior.slope_sd**2
    lam_d = 1.0 / prior.intercept_sd**2
    p_dd = lam_d + sums.one
    r_d = lam_d * prior.intercept_mean + sums.u
    p_tilde = lam_a + jnp.sum(sums.tt) - jnp.sum(sums.t1**2 / p_dd)
    r_tilde = lam_a * prior.slope_mean + jnp.sum(sums.tu) - jnp.sum(sums.t1 * r_d / p_dd)
    mean_a = r_tilde / p_tilde
    sd_a = 1.0 / jnp.sqrt(p_tilde)
    key_a, key_d = jax.random.split(key)
    a = mean_a + sd_a * std_normal_above(key_a, -mean_a / sd_a)
    mean_d = (r_d - sums.t1 * a) / p_dd
    d = mean_d + jax.random.normal(key_d, mean_d.shape, dtype=mean_d.dtype) / jnp.sqrt(p_dd)
    return jnp.broadcast_to(a, d.shape), d


def _ancillary_items(
    key: Array, z: Array, theta: Array, a: Array, d: Array, data: Data, prior: Prior
) -> tuple[Array, Array]:
    r"""ASIS step: update :math:`(a_j,d_j)` given the ancillary augmentation (Yu & Meng, 2011).

    With :math:`\varepsilon_{ij}=Z_{ij}-a_j\theta_i-d_j`, which is :math:`N(0,1)` whatever the item
    parameters, :math:`p(a_j,d_j\mid\varepsilon,\theta,y)\propto\pi(a_j,d_j)\prod_i
    \mathbf 1\{s_{ij}(a_j\theta_i+d_j+\varepsilon_{ij})>0\}`, the prior restricted to a convex
    polygon that contains the current value. One Gibbs pass draws :math:`a_j\mid d_j` and then
    :math:`d_j\mid a_j` from the prior truncated to the feasible interval; :math:`Z` is then
    :math:`a_j\theta_i+d_j+\varepsilon_{ij}` and is not needed further. Missing responses impose no
    constraint.
    """
    eps = z - (theta[:, None] * a[None, :] + d[None, :])
    sign = 2.0 * data.y - 1.0
    observed = data.mask > 0.0
    inf = jnp.inf
    # a | d: s (a theta + d + eps) > 0  <=>  s theta a > s c with c = -eps - d.
    c = -eps - d[None, :]
    slope_coef = sign * theta[:, None]
    safe = jnp.where(slope_coef == 0.0, 1.0, slope_coef)
    bound = c * sign / safe
    from_below = observed & (slope_coef > 0.0)
    from_above = observed & (slope_coef < 0.0)
    a_lo = jnp.maximum(jnp.max(jnp.where(from_below, bound, -inf), axis=0), 0.0)
    a_hi = jnp.min(jnp.where(from_above, bound, inf), axis=0)
    key_a, key_d = jax.random.split(key)
    std_a = std_normal_between(
        key_a,
        (a_lo - prior.slope_mean) / prior.slope_sd,
        (a_hi - prior.slope_mean) / prior.slope_sd,
    )
    a_new = jnp.where(a_lo < a_hi, prior.slope_mean + prior.slope_sd * std_a, a)
    # d | a: s (d - c') > 0 with c' = -eps - a theta.
    c2 = -eps - a_new[None, :] * theta[:, None]
    d_lo = jnp.max(jnp.where(observed & (sign > 0.0), c2, -inf), axis=0)
    d_hi = jnp.min(jnp.where(observed & (sign < 0.0), c2, inf), axis=0)
    std_d = std_normal_between(
        key_d,
        (d_lo - prior.intercept_mean) / prior.intercept_sd,
        (d_hi - prior.intercept_mean) / prior.intercept_sd,
    )
    d_new = jnp.where(d_lo < d_hi, prior.intercept_mean + prior.intercept_sd * std_d, d)
    return a_new, d_new


def _link_terms(eta: Array, data: Data, logistic: bool) -> tuple[Array, Array, Array]:
    r"""Per-response :math:`\log F(s\eta)` and its first and second derivatives in :math:`\eta`.

    Probit: :math:`\lambda=s\,\phi(\eta)/\Phi(s\eta)` and curvature :math:`-\lambda(\lambda+\eta)`;
    logistic: :math:`y-\sigma(\eta)` and :math:`-\sigma(\eta)(1-\sigma(\eta))`;
    :math:`s=2y-1`. Missing responses are not masked here.
    """
    sign = 2.0 * data.y - 1.0
    if logistic:
        log_cdf = -jnp.logaddexp(0.0, -sign * eta)
        prob = jax.nn.sigmoid(eta)
        return log_cdf, data.y - prob, -prob * (1.0 - prob)
    log_cdf = log_ndtr(sign * eta)
    lam = sign * jnp.exp(-0.5 * eta**2 - 0.5 * jnp.log(2.0 * jnp.pi) - log_cdf)
    return log_cdf, lam, -lam * (lam + eta)


def _laplace_metropolis_1d(
    key: Array,
    log_posterior: Callable[[Array], tuple[Array, Array, Array]],
    start: Array,
    current: Array,
    newton_steps: int,
    positive: bool,
) -> tuple[Array, Array]:
    r"""Independence Metropolis steps on independent 1-D concave log posteriors (elementwise).

    The proposal is :math:`N(\hat x,-1/\ell''(\hat x))` with :math:`\hat x` from ``newton_steps``
    Newton steps (capped at length 1) started at ``start``, which must not depend on ``current``.
    ``log_posterior(x)`` returns :math:`(\ell,\ell',\ell'')` elementwise. With ``positive``,
    proposals :math:`\le0` are rejected. Returns the new values and the acceptance indicators.
    """

    def newton(_step: Array, x: Array) -> Array:
        _, grad, hess = log_posterior(x)
        step = -grad / hess
        return x + jnp.clip(step, -1.0, 1.0)

    mode = jax.lax.fori_loop(0, newton_steps, newton, start)
    precision = -log_posterior(mode)[2]
    key_p, key_u = jax.random.split(key)
    proposal = mode + jax.random.normal(key_p, mode.shape, dtype=mode.dtype) / jnp.sqrt(precision)
    log_ratio = (
        log_posterior(proposal)[0]
        - log_posterior(current)[0]
        + 0.5 * precision * ((proposal - mode) ** 2 - (current - mode) ** 2)
    )
    if positive:
        log_ratio = jnp.where(proposal > 0.0, log_ratio, -jnp.inf)
    log_ratio = jnp.where(jnp.isnan(log_ratio), -jnp.inf, log_ratio)
    accept = jnp.log(jax.random.uniform(key_u, mode.shape, dtype=mode.dtype)) < log_ratio
    return jnp.where(accept, proposal, current), accept


def _collapsed_common_items(
    key: Array, state: State, data: Data, prior: Prior, newton_steps: int, logistic: bool
) -> tuple[State, Array]:
    r"""Collapsed item step of the common-slope (Rasch) sampler (DESIGN.md §43.11).

    With the augmentation integrated out, first each :math:`d_j\mid z,a,y` and then
    :math:`a\mid z,d,y` by an independence Metropolis step with a 1-D Laplace proposal (van Dyk &
    Park, 2008):
    :math:`\ell_j(d)=\sum_im_{ij}\log F(s_{ij}(az_i+d))-\lambda_d(d-\mu_d)^2/2` and
    :math:`\ell(a)=\sum_{ij}m_{ij}\log F(s_{ij}(az_i+d_j))-\lambda_a(a-\mu_a)^2/2`, :math:`a>0`.
    Returns the new state and the mean acceptance over the :math:`J+1` steps.
    """
    z = state.theta[:, None]
    slope = state.a[0]
    lam_a = 1.0 / prior.slope_sd**2
    lam_d = 1.0 / prior.intercept_sd**2
    n_items = state.d.shape[0]

    def intercept_posterior(d: Array) -> tuple[Array, Array, Array]:
        log_cdf, lam, curvature = _link_terms(slope * z + d[None, :], data, logistic)
        m = data.mask
        r = d - prior.intercept_mean
        return (
            jnp.sum(m * log_cdf, axis=0) - 0.5 * lam_d * r**2,
            jnp.sum(m * lam, axis=0) - lam_d * r,
            jnp.sum(m * curvature, axis=0) - lam_d,
        )

    key_d, key_a = jax.random.split(key)
    d, accept_d = _laplace_metropolis_1d(
        key_d,
        intercept_posterior,
        jnp.broadcast_to(prior.intercept_mean, (n_items,)).astype(state.d.dtype),
        state.d,
        newton_steps,
        positive=False,
    )

    def slope_posterior(a: Array) -> tuple[Array, Array, Array]:
        log_cdf, lam, curvature = _link_terms(a[0] * z + d[None, :], data, logistic)
        m = data.mask
        r = a - prior.slope_mean
        return (
            jnp.sum(m * log_cdf)[None] - 0.5 * lam_a * r**2,
            jnp.sum(m * lam * z)[None] - lam_a * r,
            jnp.sum(m * curvature * z**2)[None] - lam_a,
        )

    a, accept_a = _laplace_metropolis_1d(
        key_a,
        slope_posterior,
        jnp.reshape(prior.slope_mean, (1,)).astype(state.a.dtype),
        state.a[:1],
        newton_steps,
        positive=True,
    )
    accept = jnp.concatenate([accept_d, accept_a]).astype(state.d.dtype)
    new = State(theta=state.theta, a=jnp.broadcast_to(a, (n_items,)), d=d)
    return new, jnp.mean(accept)


def _item_log_posterior(
    a: Array, d: Array, theta: Array, data: Data, prior: Prior, logistic: bool
) -> tuple[Array, Array, Array]:
    r"""Item log posteriors given :math:`\theta` with :math:`Z` integrated out, with derivatives.

    :math:`\ell_j=\sum_i m_{ij}\log\Phi(s_{ij}\eta_{ij})+\log\pi(a_j,d_j)`,
    :math:`s_{ij}=2y_{ij}-1`. With :math:`\lambda=s\,\phi(\eta)/\Phi(s\eta)` (on the log scale),
    :math:`\partial\ell/\partial\eta=\lambda` and
    :math:`\partial^2\ell/\partial\eta^2=-\lambda(\lambda+\eta)`. Returns the values ``(J,)``,
    gradients ``(J, 2)`` and Hessians ``(J, 2, 2)`` in :math:`(a_j,d_j)`; the truncation of the
    slope prior is left to the caller. For the logistic model :math:`\log F(s\eta)=
    -\log(1+e^{-s\eta})`, :math:`\partial\ell/\partial\eta=y-\sigma(\eta)` and
    :math:`\partial^2\ell/\partial\eta^2=-\sigma(\eta)(1-\sigma(\eta))`.
    """
    eta = theta[:, None] * a[None, :] + d[None, :]
    log_cdf, lam, curvature = _link_terms(eta, data, logistic)
    w = data.mask
    t = theta[:, None]
    lam_a = 1.0 / prior.slope_sd**2
    lam_d = 1.0 / prior.intercept_sd**2
    value = (
        jnp.sum(w * log_cdf, axis=0)
        - 0.5 * lam_a * (a - prior.slope_mean) ** 2
        - 0.5 * lam_d * (d - prior.intercept_mean) ** 2
    )
    grad_a = jnp.sum(w * lam * t, axis=0) - lam_a * (a - prior.slope_mean)
    grad_d = jnp.sum(w * lam, axis=0) - lam_d * (d - prior.intercept_mean)
    h_aa = jnp.sum(w * curvature * t**2, axis=0) - lam_a
    h_ad = jnp.sum(w * curvature * t, axis=0)
    h_dd = jnp.sum(w * curvature, axis=0) - lam_d
    grad = jnp.stack([grad_a, grad_d], axis=-1)
    hess = jnp.stack([jnp.stack([h_aa, h_ad], -1), jnp.stack([h_ad, h_dd], -1)], -2)
    return value, grad, hess


def _collapsed_items(
    key: Array, state: State, data: Data, prior: Prior, newton_steps: int, logistic: bool
) -> tuple[State, Array]:
    r"""Draw the items by independence Metropolis on :math:`p(a_j,d_j\mid\theta,y)` (collapsed).

    :math:`Z` is integrated out, which removes the slow coupling of the items with the augmented
    data (van Dyk & Park, 2008). The proposal is the Laplace approximation
    :math:`N(\hat{\mathbf b}_j,(-\nabla^2\ell_j(\hat{\mathbf b}_j))^{-1})` with
    :math:`\hat{\mathbf b}_j` from ``newton_steps`` Newton steps started at the prior mean, so it
    depends on :math:`\theta` and :math:`y` only, as an independence proposal must. The log
    posterior is concave (probit or logistic regression with a normal prior), so Newton converges;
    its steps are capped at length 1. Proposals with :math:`a_j\le0` are rejected (truncated prior).
    """
    theta = state.theta
    n_items = state.a.shape[0]
    start = jnp.stack(
        [
            jnp.broadcast_to(prior.slope_mean, (n_items,)),
            jnp.broadcast_to(prior.intercept_mean, (n_items,)),
        ],
        axis=-1,
    )

    def newton(_step: Array, b: Array) -> Array:
        _, grad, hess = _item_log_posterior(b[:, 0], b[:, 1], theta, data, prior, logistic)
        step: Array = -jnp.linalg.solve(hess, grad[..., None])[..., 0]
        norm = jnp.linalg.norm(step, axis=-1, keepdims=True)
        damped: Array = b + step * jnp.minimum(1.0, 1.0 / jnp.maximum(norm, 1e-300))
        return damped

    mode = jax.lax.fori_loop(0, newton_steps, newton, start)
    _, _, hess = _item_log_posterior(mode[:, 0], mode[:, 1], theta, data, prior, logistic)
    cov = jnp.linalg.inv(-hess)
    chol = jnp.linalg.cholesky(cov)
    key_p, key_u = jax.random.split(key)
    noise = jax.random.normal(key_p, (n_items, 2), dtype=theta.dtype)
    proposal = mode + jnp.einsum("jkl,jl->jk", chol, noise)
    precision = -hess

    def log_q(b: Array) -> Array:
        r = b - mode
        return -0.5 * jnp.einsum("jk,jkl,jl->j", r, precision, r)

    current = jnp.stack([state.a, state.d], axis=-1)
    lp_prop = _item_log_posterior(proposal[:, 0], proposal[:, 1], theta, data, prior, logistic)[0]
    lp_cur = _item_log_posterior(state.a, state.d, theta, data, prior, logistic)[0]
    log_ratio = lp_prop - lp_cur - log_q(proposal) + log_q(current)
    log_ratio = jnp.where(proposal[:, 0] > 0.0, log_ratio, -jnp.inf)
    log_ratio = jnp.where(jnp.isnan(log_ratio), -jnp.inf, log_ratio)
    accept = jnp.log(jax.random.uniform(key_u, (n_items,), dtype=theta.dtype)) < log_ratio
    new = jnp.where(accept[:, None], proposal, current)
    return State(theta=theta, a=new[:, 0], d=new[:, 1]), jnp.mean(accept.astype(theta.dtype))


def _draw_population(key: Array, state: State, data: Data, prior: Prior) -> tuple[State, Array]:
    r"""Draw the focal groups' means and SDs given the persons (DESIGN.md §43.13).

    For each focal group :math:`g\ge1` (index 0 is the reference, fixed at :math:`N(0,1)`):
    :math:`\mu_g\mid\theta,\sigma_g\sim N((\sum_{i\in g}\theta_i/\sigma_g^2+m_\mu/s_\mu^2)/P,1/P)`,
    :math:`P=n_g/\sigma_g^2+1/s_\mu^2`; then :math:`\sigma_g` by an independence Metropolis step
    on :math:`\propto\sigma_g^{-n_g}\exp(-S_g/(2\sigma_g^2))\pi_\sigma(\sigma_g)`,
    :math:`S_g=\sum_{i\in g}(\theta_i-\mu_g)^2`, with the proposal
    :math:`\sigma_g^{-2}\sim\mathrm{Gamma}((n_g-1)/2,S_g/2)` (exact without the prior), so the
    acceptance ratio is :math:`\pi_\sigma(\sigma_g')/\pi_\sigma(\sigma_g)`. Returns the new
    state and the mean acceptance over the focal groups.
    """
    assert state.group_mean is not None and state.group_sd is not None
    assert data.group is not None and data.group_size is not None
    assert prior.group_mean_mean is not None and prior.group_mean_sd is not None
    assert prior.group_sd_mean is not None and prior.group_sd_sd is not None
    n_groups = state.group_mean.shape[0]
    focal = jnp.arange(n_groups) > 0
    n = data.group_size
    key_m, key_g, key_u = jax.random.split(key, 3)
    theta_sum = jax.ops.segment_sum(state.theta, data.group, num_segments=n_groups)
    lam_mu = 1.0 / prior.group_mean_sd**2
    var = state.group_sd**2
    precision = n / var + lam_mu
    mean = (theta_sum / var + lam_mu * prior.group_mean_mean) / precision
    drawn_mean = mean + jax.random.normal(key_m, mean.shape, dtype=mean.dtype) / jnp.sqrt(precision)
    group_mean = jnp.where(focal, drawn_mean, 0.0)
    resid = state.theta - group_mean[data.group]
    ss = jax.ops.segment_sum(resid**2, data.group, num_segments=n_groups)
    # The reference group is not drawn; harmless shape and rate keep its lane finite.
    shape = jnp.where(focal, 0.5 * (n - 1.0), 1.0)
    rate = jnp.where(focal, 0.5 * ss, 1.0)
    precision_draw = jax.random.gamma(key_g, shape, dtype=mean.dtype) / rate
    proposal = 1.0 / jnp.sqrt(precision_draw)

    sd_mean, sd_sd = prior.group_sd_mean, prior.group_sd_sd

    def log_prior(sd: Array) -> Array:
        return -0.5 * ((sd - sd_mean) / sd_sd) ** 2

    log_ratio = log_prior(proposal) - log_prior(state.group_sd)
    log_ratio = jnp.where(jnp.isnan(log_ratio), -jnp.inf, log_ratio)
    accept = jnp.log(jax.random.uniform(key_u, mean.shape, dtype=mean.dtype)) < log_ratio
    group_sd = jnp.where(focal, jnp.where(accept, proposal, state.group_sd), 1.0)
    rate_accepted = jnp.sum(jnp.where(focal, accept, False)) / jnp.maximum(n_groups - 1, 1)
    new = state._replace(group_mean=group_mean, group_sd=group_sd)
    return new, rate_accepted.astype(mean.dtype)


def _location_move(key: Array, state: State, prior: Prior) -> State:
    r"""Exact draw along :math:`T_\mu:\theta\mapsto\theta-\mu,\ d\mapsto d+a\mu` (§43.5).

    :math:`\pi(\mu)` is normal with precision :math:`N+\sum_ja_j^2/\sigma_d^2` and mean
    :math:`(\sum_i\theta_i-\sum_ja_j(d_j-\mu_d)/\sigma_d^2)/\text{precision}`.
    """
    lam_d = 1.0 / prior.intercept_sd**2
    precision = state.theta.shape[0] + lam_d * jnp.sum(state.a**2)
    mean = (
        jnp.sum(state.theta) - lam_d * jnp.sum(state.a * (state.d - prior.intercept_mean))
    ) / precision
    mu = mean + jax.random.normal(key, (), dtype=mean.dtype) / jnp.sqrt(precision)
    return state._replace(theta=state.theta - mu, d=state.d + state.a * mu)


def _location_move_groups(key: Array, state: State, data: Data, prior: Prior) -> State:
    r"""Location move with several groups (DESIGN.md §43.13).

    :math:`T_\mu:\theta_i\mapsto\theta_i-\mu`, :math:`d_j\mapsto d_j+a_j\mu`,
    :math:`\mu_g\mapsto\mu_g-\mu` (:math:`g\ge1`). :math:`\pi(\mu)` is normal with precision
    :math:`n_0+\sum_ja_j^2/\sigma_d^2+(G-1)/s_\mu^2` and mean
    :math:`(\sum_{i\in0}\theta_i-\sum_ja_j(d_j-\mu_d)/\sigma_d^2+\sum_{g\ge1}(\mu_g-m_\mu)/s_\mu^2)
    /\text{precision}`; the focal persons' priors depend on :math:`\theta_i-\mu_g` only.
    """
    assert state.group_mean is not None and data.group is not None
    assert data.group_size is not None
    assert prior.group_mean_mean is not None and prior.group_mean_sd is not None
    n_groups = state.group_mean.shape[0]
    focal = jnp.arange(n_groups) > 0
    lam_d = 1.0 / prior.intercept_sd**2
    lam_mu = 1.0 / prior.group_mean_sd**2
    reference = data.group == 0
    precision = data.group_size[0] + lam_d * jnp.sum(state.a**2) + (n_groups - 1) * lam_mu
    mean = (
        jnp.sum(jnp.where(reference, state.theta, 0.0))
        - lam_d * jnp.sum(state.a * (state.d - prior.intercept_mean))
        + lam_mu * jnp.sum(jnp.where(focal, state.group_mean - prior.group_mean_mean, 0.0))
    ) / precision
    mu = mean + jax.random.normal(key, (), dtype=mean.dtype) / jnp.sqrt(precision)
    return state._replace(
        theta=state.theta - mu,
        d=state.d + state.a * mu,
        group_mean=jnp.where(focal, state.group_mean - mu, 0.0),
    )


def _scale_move(
    key: Array,
    state: State,
    prior: Prior,
    shape_offset: float,
    common_slope: bool = False,
    data: Data | None = None,
) -> tuple[State, Array]:
    r"""Independence Metropolis along :math:`T_s:\theta\mapsto\theta/s,\ a\mapsto as` (§43.5).

    :math:`\pi(s)\propto s^{K-N-1}\exp(-S/(2s^2))\prod_k\pi_a(a_ks)`, :math:`S=\sum_i\theta_i^2`,
    over the :math:`K` free slopes (:math:`K=J`, or :math:`K=1` with ``common_slope``;
    DESIGN.md §43.11). The proposal :math:`s^{-2}\sim\mathrm{Gamma}((N-K)/2,\,S/2)` is exact
    without the slope prior, so the acceptance ratio is :math:`\prod_k\pi_a(a_ks')/\pi_a(a_k)`.

    With several groups (``data.group`` set; DESIGN.md §43.13) the focal groups' means and SDs
    move too, :math:`\mu_g\mapsto\mu_g/s`, :math:`\sigma_g\mapsto\sigma_g/s`, and only the
    reference group pins the scale: the proposal is
    :math:`s^{-2}\sim\mathrm{Gamma}((n_0+2(G-1)-K)/2,\,S_0/2)`, :math:`S_0=\sum_{i\in0}\theta_i^2`,
    and the priors of :math:`\mu_g` and :math:`\sigma_g` join the acceptance ratio.
    """
    n_slopes = 1 if common_slope else state.a.shape[0]
    grouped = data is not None and data.group is not None and state.group_mean is not None
    shape: Array | float
    if grouped:
        assert data is not None and data.group is not None and data.group_size is not None
        assert state.group_mean is not None and state.group_sd is not None
        n_groups = state.group_mean.shape[0]
        reference = data.group == 0
        shape = 0.5 * (data.group_size[0] + 2.0 * (n_groups - 1) - n_slopes) + shape_offset
        rate = 0.5 * jnp.sum(jnp.where(reference, state.theta**2, 0.0))
    else:
        shape = 0.5 * (state.theta.shape[0] - n_slopes) + shape_offset
        rate = 0.5 * jnp.sum(state.theta**2)
    key_g, key_u = jax.random.split(key)
    precision_ratio = jax.random.gamma(key_g, shape, dtype=state.theta.dtype) / rate
    s = 1.0 / jnp.sqrt(precision_ratio)

    def log_slope_prior(a: Array) -> Array:
        return -0.5 * jnp.sum(((a - prior.slope_mean) / prior.slope_sd) ** 2)

    slopes = state.a[:1] if common_slope else state.a
    log_ratio = log_slope_prior(slopes * s) - log_slope_prior(slopes)
    moved = state._replace(theta=state.theta / s, a=state.a * s)
    if grouped:
        assert state.group_mean is not None and state.group_sd is not None
        assert prior.group_mean_mean is not None and prior.group_mean_sd is not None
        assert prior.group_sd_mean is not None and prior.group_sd_sd is not None
        focal = jnp.arange(state.group_mean.shape[0]) > 0

        mean_mean, mean_sd = prior.group_mean_mean, prior.group_mean_sd
        sd_mean, sd_sd = prior.group_sd_mean, prior.group_sd_sd

        def log_population_prior(mean: Array, sd: Array) -> Array:
            z_mean = (mean - mean_mean) / mean_sd
            z_sd = (sd - sd_mean) / sd_sd
            return -0.5 * jnp.sum(jnp.where(focal, z_mean**2 + z_sd**2, 0.0))

        log_ratio = (
            log_ratio
            + log_population_prior(state.group_mean / s, state.group_sd / s)
            - log_population_prior(state.group_mean, state.group_sd)
        )
        moved = moved._replace(
            group_mean=jnp.where(focal, state.group_mean / s, 0.0),
            group_sd=jnp.where(focal, state.group_sd / s, 1.0),
        )
    accept = jnp.log(jax.random.uniform(key_u, dtype=log_ratio.dtype)) < log_ratio
    new = jax.tree.map(lambda m, c: jnp.where(accept, m, c), moved, state)
    return new, accept.astype(state.theta.dtype)


def sweep(key: Array, state: State, data: Data, prior: Prior, moves: Moves) -> tuple[State, Array]:
    """One Gibbs sweep followed by the group moves (DESIGN.md §43.4).

    With several groups (``state.group_mean`` set; DESIGN.md §43.13) the population parameters
    are drawn after the items, from a ``fold_in`` of the persons' key so that the random streams
    of the one-group sampler are unchanged, and the group moves carry them along.

    Returns the new state and the acceptance of the Metropolis steps: ``[scale move, mean over
    items of the collapsed item step, mean over focal groups of the group SD step]`` (0 for a
    step that is off).
    """
    grouped = state.group_mean is not None
    if grouped and (data.group is None or prior.group_mean_mean is None):
        raise SpecificationError("several groups need data.group and the population priors")
    if grouped and moves.common_slope:
        raise SpecificationError("several groups are not available with common_slope")
    population = (state.group_mean, state.group_sd)
    key_z, key_t, key_i, key_l, key_s = jax.random.split(key, 5)
    if moves.logistic:
        w = _draw_omega(key_z, state)
        wu = data.y - 0.5
    else:
        z = _draw_z(key_z, state, data)
        w, wu = jnp.ones_like(z), z
    theta = _draw_theta(key_t, w, wu, state, data)
    zero = jnp.zeros((), dtype=theta.dtype)
    if moves.common_slope:
        if moves.interweave:
            raise SpecificationError("interweave is not available with common_slope")
        if moves.collapsed_items:
            state, item_accept = _collapsed_common_items(
                key_i,
                State(theta=theta, a=state.a, d=state.d),
                data,
                prior,
                moves.newton_steps,
                moves.logistic,
            )
        else:
            a, d = _draw_common_items(key_i, w, wu, theta, data, prior)
            state, item_accept = State(theta=theta, a=a, d=d), zero
    elif moves.collapsed_items:
        state, item_accept = _collapsed_items(
            key_i,
            State(theta=theta, a=state.a, d=state.d),
            data,
            prior,
            moves.newton_steps,
            moves.logistic,
        )
    else:
        # The items use the same augmentation as the persons: Albert's order is Z, theta | Z,
        # then items | Z, theta (and likewise omega for the logit).
        a, d = _draw_items(key_i, w, wu, theta, data, prior)
        if moves.interweave and not moves.logistic:
            # Z stays consistent with y under the new (a, d): it is re-expressed through eps.
            # fold_in keeps the random streams of the other item steps unchanged.
            key_w = jax.random.fold_in(key_i, 1)
            a, d = _ancillary_items(key_w, z, theta, a, d, data, prior)
        state, item_accept = State(theta=theta, a=a, d=d), zero
    state = state._replace(group_mean=population[0], group_sd=population[1])
    population_accept = zero
    if grouped:
        state, population_accept = _draw_population(
            jax.random.fold_in(key_t, 1), state, data, prior
        )
    if moves.location:
        if grouped and moves.move_group_means:
            state = _location_move_groups(key_l, state, data, prior)
        else:
            state = _location_move(key_l, state, prior)
    scale_accept = zero
    if moves.scale:
        state, scale_accept = _scale_move(
            key_s,
            state,
            prior,
            moves.scale_shape_offset,
            moves.common_slope,
            data if grouped else None,
        )
    return state, jnp.stack([scale_accept, item_accept, population_accept])


class ChainOutput(NamedTuple):
    """Output of :func:`run_chains`, each with a leading chain axis.

    ``acceptance`` has the three rates of :func:`sweep`; ``group_mean`` and ``group_sd`` are the
    population draws with several groups, ``None`` with one.
    """

    a: Array
    d: Array
    theta: Array | None
    theta_mean: Array
    theta_m2: Array
    acceptance: Array
    group_mean: Array | None = None
    group_sd: Array | None = None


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
    store_theta: bool,
) -> ChainOutput:
    key_warmup, key_draws = jax.random.split(key)

    def warmup_step(state: State, k: Array) -> tuple[State, None]:
        return sweep(k, state, data, prior, moves)[0], None

    state, _ = jax.lax.scan(warmup_step, init, jax.random.split(key_warmup, n_warmup))
    n_persons = init.theta.shape[0]
    zeros = jnp.zeros(n_persons, dtype=init.theta.dtype)

    def draw_step(
        carry: tuple[State, Array, Array, Array, Array], k: Array
    ) -> tuple[
        tuple[State, Array, Array, Array, Array],
        tuple[Array, Array, Array | None, Array | None, Array | None],
    ]:
        state, accepted_total, mean, m2, count = carry

        def thin_step(c: tuple[State, Array], kk: Array) -> tuple[tuple[State, Array], None]:
            s, acc = c
            s_new, accepted = sweep(kk, s, data, prior, moves)
            return (s_new, acc + accepted), None

        (state, accepted_total), _ = jax.lax.scan(
            thin_step, (state, accepted_total), jax.random.split(k, thin)
        )
        count = count + 1.0
        # With a common slope the state holds z; the Rasch person parameter is a z (§43.11).
        theta = state.theta * state.a[0] if moves.common_slope else state.theta
        delta = theta - mean
        mean = mean + delta / count
        m2 = m2 + delta * (theta - mean)
        out = (state.a, state.d, theta if store_theta else None, state.group_mean, state.group_sd)
        return (state, accepted_total, mean, m2, count), out

    carry0 = (
        state,
        jnp.zeros(3, dtype=zeros.dtype),
        zeros,
        zeros,
        jnp.zeros((), dtype=zeros.dtype),
    )
    (_, accepted_total, mean, m2, _), (a, d, theta, group_mean, group_sd) = jax.lax.scan(
        draw_step, carry0, jax.random.split(key_draws, n_draws)
    )
    return ChainOutput(
        a=a,
        d=d,
        theta=theta,
        theta_mean=mean,
        theta_m2=m2,
        acceptance=accepted_total / (n_draws * thin),
        group_mean=group_mean,
        group_sd=group_sd,
    )


@partial(jax.jit, static_argnames=("n_warmup", "n_draws", "thin", "moves", "store_theta"))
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
    store_theta: bool,
) -> ChainOutput:
    """Run independent chains, ``vmap``-ped over ``keys`` and the leading axis of ``inits``."""
    run = partial(
        _run_one_chain,
        n_warmup=n_warmup,
        n_draws=n_draws,
        thin=thin,
        moves=moves,
        store_theta=store_theta,
    )
    return jax.vmap(run, in_axes=(0, 0, None, None))(keys, inits, data, prior)
