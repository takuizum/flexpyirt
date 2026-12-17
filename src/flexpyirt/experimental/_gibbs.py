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
carry them along. With a common slope and several groups (Rasch; DESIGN.md §43.21) they live on
the :math:`z` scale, :math:`z_i\sim N(m_{g(i)},s_{g(i)}^2)`, and are reported as
:math:`\mu_g=\tau m_g`, :math:`\sigma_g=\tau s_g`. The probit graded model (DESIGN.md §43.14;
``Moves(graded=True)``) keeps the intercepts in the cut points:
:math:`Z_{ij}\sim N(a_j\theta_i,1)` and :math:`y_{ij}=k` iff
:math:`-d_{jk}<Z_{ij}\le-d_{j,k+1}` (Albert & Chib, 1993), with ``State.d`` of shape
:math:`(J,K_{\max}-1)` and the padding masked by ``Data.threshold_mask``. Everything here is a
pure function of arrays; names, validation and results live in
:mod:`flexpyirt.experimental.gibbs`. The 3PL (DESIGN.md §43.15; ``State.g`` set) adds latent
guessing indicators :math:`W_{ij}` (Béguin & Glas, 2001; Sahu, 2002): the 2PL sweep runs on
:math:`W` in place of :math:`y`, and :math:`g_j\mid W,y` is Beta. With several factors
(DESIGN.md §43.16) the same indicators run the several-factor sweep (DESIGN.md §43.18).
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
from jax.typing import DTypeLike

from flexpyirt.errors import SpecificationError
from flexpyirt.experimental._polya_gamma import polya_gamma

__all__ = [
    "Data",
    "Moves",
    "Prior",
    "State",
    "run_chains",
    "scan_reporting",
    "std_normal_above",
    "std_normal_between",
    "sweep",
]

OnSweep = Callable[[Array, Array], None] | None
"""Host callback ``(phase, done)`` for progress (``_progress.gibbs_sweep``) or ``None``."""

_TICKS = 100
"""A scan reports to ``on_sweep`` about this many times (DESIGN.md §33.7)."""


def scan_reporting[C, X, Y](
    step: Callable[[C, X], tuple[C, Y]],
    carry: C,
    xs: X,
    *,
    on_sweep: OnSweep,
    phase: int,
    offset: int = 0,
    total: int | None = None,
) -> tuple[C, Y]:
    """``jax.lax.scan(step, carry, xs)`` that also reports progress to ``on_sweep``.

    With ``on_sweep=None`` this is exactly ``lax.scan``. Otherwise the scan also runs over a
    counter and calls ``jax.debug.callback(on_sweep, phase, offset + i + 1)`` about
    ``_TICKS`` times (and after the last step) inside a ``lax.cond``. The counter does not
    depend on the chain, so under ``vmap`` the callback runs once per tick for all chains, and the
    sampled values are those of the plain scan. ``total`` (default: the scan length) sets the
    tick spacing when one phase is split over several scans.
    """
    if on_sweep is None:
        return jax.lax.scan(step, carry, xs)
    n = int(jax.tree_util.tree_leaves(xs)[0].shape[0])
    every = max(1, (n if total is None else total) // _TICKS)
    last = offset + n

    def counted(c: C, x: tuple[X, Array]) -> tuple[C, Y]:
        inner, i = x
        done = offset + i + 1
        jax.lax.cond(
            (done % every == 0) | (done == last),
            lambda: jax.debug.callback(on_sweep, phase, done),
            lambda: None,
        )
        return step(c, inner)

    return jax.lax.scan(counted, carry, (xs, jnp.arange(n)))


_TAIL_LIMIT = 37.0
"""Truncation points beyond this are clipped (DESIGN.md §43.4)."""


class Data(NamedTuple):
    r"""Responses (0/1, missing set to 0) and the observation mask (1 observed, 0 missing).

    With several groups, ``group`` maps each person to a group index (0 is the reference group)
    and ``group_size`` holds the number of persons per group (float, shape ``(G,)``); both are
    ``None`` for one group. For the graded model ``y`` holds the category codes
    :math:`0,\dots,K_j-1` and ``threshold_mask`` (shape :math:`(J,K_{\max}-1)`, 1 for the
    :math:`K_j-1` real thresholds of item :math:`j`, which come first) marks the padding; it is
    ``None`` for the binary models. With several factors (DESIGN.md §43.16) ``slope_mask`` (shape
    :math:`(J,K)`, 1 for a free slope, 0 for a slope fixed at 0) is the confirmatory pattern
    :math:`\mathbf Q`; ``None`` for one factor.
    """

    y: Array
    mask: Array
    group: Array | None = None
    group_size: Array | None = None
    threshold_mask: Array | None = None
    slope_mask: Array | None = None


class Prior(NamedTuple):
    r"""Means and SDs of the slope (truncated to positive) and intercept priors.

    ``group_mean_*`` and ``group_sd_*`` are the means and SDs of the priors of the focal groups'
    means and SDs (the latter truncated to positive); ``None`` for one group (DESIGN.md §43.13).
    ``guessing_alpha`` and ``guessing_beta`` are the shapes of the Beta prior of the 3PL's lower
    asymptotes; ``None`` without guessing (DESIGN.md §43.15).
    ``correlation_concentration`` is :math:`\eta` of the LKJ prior of the factor correlation matrix
    (DESIGN.md §43.16); ``None`` without correlated factors.
    """

    slope_mean: Array
    slope_sd: Array
    intercept_mean: Array
    intercept_sd: Array
    group_mean_mean: Array | None = None
    group_mean_sd: Array | None = None
    group_sd_mean: Array | None = None
    group_sd_sd: Array | None = None
    guessing_alpha: Array | None = None
    guessing_beta: Array | None = None
    correlation_concentration: Array | None = None


class State(NamedTuple):
    """Carried state of one chain (``Z`` is redrawn at the start of each sweep).

    ``group_mean`` and ``group_sd`` (shape ``(G,)``, entry 0 fixed at 0 and 1) are the population
    parameters with several groups and ``None`` with one. ``g`` (shape ``(J,)``) holds the 3PL's
    lower asymptotes and is ``None`` without guessing. With several factors (DESIGN.md §43.16)
    ``theta`` has shape :math:`(N,K)`, ``a`` :math:`(J,K)`, the population parameters
    :math:`(G,K)`, and ``correlation`` is the factor correlation matrix :math:`(K,K)` (``None`` for
    orthogonal factors), or with several groups one per group, :math:`(G,K,K)` with the reference
    group first (DESIGN.md §43.19).
    """

    theta: Array
    a: Array
    d: Array
    group_mean: Array | None = None
    group_sd: Array | None = None
    g: Array | None = None
    correlation: Array | None = None


class Moves(NamedTuple):
    r"""Which group moves follow the sweep (static; hashable).

    ``scale_shape_offset`` is 0 for the correct move; tests set it to break the move's Jacobian and
    check that the joint-distribution test notices. ``collapsed_items`` replaces the augmented item
    draw by the partially collapsed Metropolis step of :func:`_collapsed_items`. ``interweave``
    (only without ``collapsed_items``) follows the augmented item draw by the ancillary one of
    :func:`_ancillary_items` (ASIS; probit only). ``logistic`` selects the logistic model and its
    Pólya–Gamma augmentation. ``common_slope`` ties the slopes into one (the Rasch model in its
    non-centered parameterization, DESIGN.md §43.11; not with ``interweave`` or several groups).
    ``move_group_means`` is ``True`` for the correct location move with several groups; tests
    clear it to leave the focal groups' means in place and check that the joint-distribution test
    notices. ``graded`` selects the probit graded model (DESIGN.md §43.14; not with ``logistic``,
    ``interweave`` or ``common_slope``); ``threshold_proposal_ratio`` and ``count_thresholds`` are
    ``True`` for the correct collapsed graded item step and location move, and tests clear them
    (dropping the proposal density from the Metropolis ratio, and moving only the first threshold
    of each item in the location move, as for a 2PL intercept) to check that the
    joint-distribution test notices. ``guessing_complement`` is ``True`` for the correct 3PL
    indicator draw; tests clear it (dropping :math:`1-g_j` from the denominator) to check that the
    joint-distribution test notices. ``joint_guessing`` follows the 3PL's :math:`g_j\mid W` draw by
    the joint step of :func:`_joint_guessing_items` (:math:`W` integrated out);
    ``guessing_jacobian=False`` (test only) drops the logit Jacobian from that step's target.
    ``factors`` selects the several-factor sweep of :func:`_sweep_factors` (DESIGN.md §43.16; not
    with ``interweave`` or ``common_slope``; with guessing, §43.18); ``correlation_jacobian`` and
    ``scale_cross_term`` are ``True`` for the correct correlation step and scale moves, and tests
    clear them (dropping the Jacobian of the partial-correlation transform, and treating the
    correlation matrix as the identity in the scale moves). ``guessing_all_factors`` and
    ``joint_guessing_all_slopes`` are ``True`` for the correct 3PL with several factors; tests clear
    them (drawing :math:`W` from the first factor's predictor only, and checking only the first
    slope's sign in the joint step) to check that the joint-distribution test notices (§43.18).
    ``unconstrained_slopes`` (only with ``factors``, orthogonal factors and one group) drops the
    positivity of the slopes for the exploratory model of DESIGN.md §43.17: the augmented slope
    step draws each :math:`\mathbf a_j` jointly from its normal conditional and the collapsed steps
    keep proposals of either sign.
    ``marginal_theta`` (3PL, one factor) follows the item steps by :func:`_marginal_theta_step`
    (DESIGN.md §43.22); ``theta_proposal_ratio=False`` (test only) drops its proposal density from
    the Metropolis ratio.
    ``population_cross_term`` is ``True`` for the correct SD step of correlated factors with
    several groups (DESIGN.md §43.19); tests clear it (treating each group's correlation matrix as
    the identity in that step).
    ``defensive_items`` is ``True`` for the defensive mixture proposal of the collapsed binary item
    steps (:func:`_collapsed_items`, :func:`_collapsed_items_factors` and the 1-D steps of
    :func:`_collapsed_common_items`) and of the collapsed graded steps
    (:func:`_collapsed_graded_items`, :func:`_collapsed_graded_items_factors`; DESIGN.md §43.24);
    tests and studies clear it to propose from the Laplace normal alone, which can freeze an item
    started in the tail of its conditional (with either link).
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
    graded: bool = False
    threshold_proposal_ratio: bool = True
    count_thresholds: bool = True
    guessing_complement: bool = True
    joint_guessing: bool = True
    guessing_jacobian: bool = True
    factors: bool = False
    correlation_jacobian: bool = True
    scale_cross_term: bool = True
    population_cross_term: bool = True
    guessing_all_factors: bool = True
    joint_guessing_all_slopes: bool = True
    unconstrained_slopes: bool = False
    marginal_theta: bool = True
    theta_proposal_ratio: bool = True
    defensive_items: bool = True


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
    defensive: bool = True,
) -> tuple[Array, Array]:
    r"""Independence Metropolis steps on independent 1-D concave log posteriors (elementwise).

    The proposal is the defensive mixture :math:`0.9\,N(\hat x,v)+0.1\,t_4(\hat x,v)`,
    :math:`v=-1/\ell''(\hat x)` (Hesterberg, 1995; DESIGN.md §43.24), or the normal alone without
    ``defensive``, with :math:`\hat x` from ``newton_steps`` Newton steps (capped at length 1)
    started at ``start``, which must not depend on ``current``. ``log_posterior(x)`` returns
    :math:`(\ell,\ell',\ell'')` elementwise. With ``positive``, proposals :math:`\le0` are
    rejected. Returns the new values and the acceptance indicators.
    """

    def newton(_step: Array, x: Array) -> Array:
        _, grad, hess = log_posterior(x)
        step = -grad / hess
        return x + jnp.clip(step, -1.0, 1.0)

    mode = jax.lax.fori_loop(0, newton_steps, newton, start)
    precision = -log_posterior(mode)[2]
    key_p, key_u = jax.random.split(key)
    step = jax.random.normal(key_p, mode.shape, dtype=mode.dtype) / jnp.sqrt(precision)
    if defensive:
        step = _defensive_factor(jax.random.fold_in(key_p, 1), mode.shape, mode.dtype) * step
    proposal = mode + step

    def log_q(x: Array) -> Array:
        quadratic = precision * (x - mode) ** 2
        return _defensive_log_q(quadratic, 1) if defensive else -0.5 * quadratic

    log_ratio = (
        log_posterior(proposal)[0] - log_posterior(current)[0] - log_q(proposal) + log_q(current)
    )
    if positive:
        log_ratio = jnp.where(proposal > 0.0, log_ratio, -jnp.inf)
    log_ratio = jnp.where(jnp.isnan(log_ratio), -jnp.inf, log_ratio)
    accept = jnp.log(jax.random.uniform(key_u, mode.shape, dtype=mode.dtype)) < log_ratio
    return jnp.where(accept, proposal, current), accept


def _collapsed_common_items(
    key: Array,
    state: State,
    data: Data,
    prior: Prior,
    newton_steps: int,
    logistic: bool,
    defensive: bool = True,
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
        defensive=defensive,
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
        defensive=defensive,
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
    key: Array,
    state: State,
    data: Data,
    prior: Prior,
    newton_steps: int,
    logistic: bool,
    defensive: bool = True,
) -> tuple[State, Array]:
    r"""Draw the items by independence Metropolis on :math:`p(a_j,d_j\mid\theta,y)` (collapsed).

    :math:`Z` is integrated out, which removes the slow coupling of the items with the augmented
    data (van Dyk & Park, 2008). The proposal is the defensive mixture (Hesterberg, 1995;
    DESIGN.md §43.24) :math:`0.9\,N(\hat{\mathbf b}_j,\mathbf C_j)+0.1\,t_4(\hat{\mathbf b}_j,
    \mathbf C_j)` of the Laplace approximation, :math:`\mathbf C_j=(-\nabla^2\ell_j(
    \hat{\mathbf b}_j))^{-1}`, or the normal alone without ``defensive``. The :math:`t`
    component bounds the importance ratio :math:`p/q` in the tails, where the log-likelihood falls
    off more slowly than the normal (linearly for the logit; for the probit with the curvature of
    the minority responses only); without it an item that is far in the tail (a start several
    posterior SDs off) rejects every proposal and stays frozen.
    :math:`\hat{\mathbf b}_j` comes from ``newton_steps`` Newton steps started at the prior mean, so
    the proposal depends on :math:`\theta` and :math:`y` only, as an independence proposal must.
    The log posterior is concave (probit or logistic regression with a normal prior), so Newton
    converges; its steps are capped at length 1. Proposals with :math:`a_j\le0` are rejected
    (truncated prior).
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
    step = jnp.einsum("jkl,jl->jk", chol, noise)
    if defensive:
        factor = _defensive_factor(jax.random.fold_in(key_p, 1), (n_items,), theta.dtype)
        step = factor[:, None] * step
    proposal = mode + step
    precision = -hess

    def log_q(b: Array) -> Array:
        r = b - mode
        quadratic = jnp.einsum("jk,jkl,jl->j", r, precision, r)
        return _defensive_log_q(quadratic, 2) if defensive else -0.5 * quadratic

    current = jnp.stack([state.a, state.d], axis=-1)
    lp_prop = _item_log_posterior(proposal[:, 0], proposal[:, 1], theta, data, prior, logistic)[0]
    lp_cur = _item_log_posterior(state.a, state.d, theta, data, prior, logistic)[0]
    log_ratio = lp_prop - lp_cur - log_q(proposal) + log_q(current)
    log_ratio = jnp.where(proposal[:, 0] > 0.0, log_ratio, -jnp.inf)
    log_ratio = jnp.where(jnp.isnan(log_ratio), -jnp.inf, log_ratio)
    accept = jnp.log(jax.random.uniform(key_u, (n_items,), dtype=theta.dtype)) < log_ratio
    new = jnp.where(accept[:, None], proposal, current)
    return State(theta=theta, a=new[:, 0], d=new[:, 1]), jnp.mean(accept.astype(theta.dtype))


# --- probit graded model (DESIGN.md §43.14) ----------------------------------------------------

_CUT_LIMIT = 1.0e3
"""Finite stand-in for the infinite outer cut points inside differentiated code."""


def _extended_thresholds(d: Array, threshold_mask: Array, limit: float) -> Array:
    r"""Pad the thresholds with the outer cut points of every item.

    Returns :math:`(d_{j0},\dots,d_{jK_{\max}})` with :math:`d_{j0}=+\infty` and
    :math:`d_{jk}=-\infty` beyond the item's last threshold, ``limit`` standing for infinity.
    """
    n_items = d.shape[0]
    inner = jnp.where(threshold_mask > 0.0, d, -limit)
    top = jnp.full((n_items, 1), limit, dtype=d.dtype)
    bottom = jnp.full((n_items, 1), -limit, dtype=d.dtype)
    return jnp.concatenate([top, inner, bottom], axis=1)


def _category_bounds(d: Array, data: Data, limit: float) -> tuple[Array, Array]:
    r"""Per response the thresholds :math:`d_{j,y_{ij}}` and :math:`d_{j,y_{ij}+1}` (N, J)."""
    assert data.threshold_mask is not None
    ext = _extended_thresholds(d, data.threshold_mask, limit)
    code = data.y.astype(jnp.int32)
    items = jnp.arange(d.shape[0])[None, :]
    return ext[items, code], ext[items, code + 1]


def _draw_z_graded(key: Array, state: State, data: Data) -> Array:
    r"""Draw :math:`Z_{ij}\sim N(a_j\theta_i,1)` truncated to :math:`(-d_{j,y},-d_{j,y+1}]`.

    Albert & Chib (1993); the cut points are :math:`-d_{jk}`, so the intercepts do not enter the
    mean of :math:`Z` (DESIGN.md §43.14). Missing responses (coded 0) are drawn and not used.
    """
    upper_d, lower_d = _category_bounds(state.d, data, jnp.inf)
    mean = state.theta[:, None] * state.a[None, :]
    return mean + std_normal_between(key, -upper_d - mean, -lower_d - mean)


def _draw_slopes_graded(key: Array, z: Array, theta: Array, data: Data, prior: Prior) -> Array:
    r"""Draw :math:`a_j\mid Z,\theta` (graded model; DESIGN.md §43.14).

    :math:`N((\mu_a/\sigma_a^2+\sum_im_{ij}\theta_iZ_{ij})/P,1/P)` truncated to :math:`a_j>0`,
    :math:`P=1/\sigma_a^2+\sum_im_{ij}\theta_i^2`; the thresholds enter only the truncation of
    :math:`Z`, so they drop out.
    """
    lam_a = 1.0 / prior.slope_sd**2
    t = theta[:, None]
    precision = lam_a + jnp.sum(data.mask * t**2, axis=0)
    mean = (lam_a * prior.slope_mean + jnp.sum(data.mask * t * z, axis=0)) / precision
    sd = 1.0 / jnp.sqrt(precision)
    return mean + sd * std_normal_above(key, -mean / sd)


def _draw_thresholds_graded(key: Array, z: Array, d: Array, data: Data, prior: Prior) -> Array:
    r"""Draw each :math:`d_{jk}\mid Z,d_{j,-k}` in turn, :math:`k=1,\dots,K_j-1` (plain sweep).

    The prior :math:`N(\mu_d,\sigma_d^2)` truncated to :math:`(L,U)`,
    :math:`L=\max(d_{j,k+1},\max_{i:y_{ij}\ge k}-Z_{ij})`,
    :math:`U=\min(d_{j,k-1},\min_{i:y_{ij}<k}-Z_{ij})` over the observed responses (Albert &
    Chib, 1993, with a proper prior). Exact, but :math:`U-L=O(1/N)` (Cowles, 1996).
    """
    assert data.threshold_mask is not None
    m = data.threshold_mask
    n_thresholds = d.shape[1]
    observed = data.mask > 0.0
    neg_z = -z
    inf = jnp.inf
    for k in range(n_thresholds):
        category = k + 1
        above = observed & (data.y >= category)
        below = observed & (data.y < category)
        lower = jnp.max(jnp.where(above, neg_z, -inf), axis=0)
        upper = jnp.min(jnp.where(below, neg_z, inf), axis=0)
        if k + 1 < n_thresholds:
            lower = jnp.maximum(lower, jnp.where(m[:, k + 1] > 0.0, d[:, k + 1], -inf))
        if k > 0:
            upper = jnp.minimum(upper, d[:, k - 1])
        x = std_normal_between(
            jax.random.fold_in(key, k),
            (lower - prior.intercept_mean) / prior.intercept_sd,
            (upper - prior.intercept_mean) / prior.intercept_sd,
        )
        drawn = prior.intercept_mean + prior.intercept_sd * x
        keep = (m[:, k] > 0.0) & (lower < upper)
        d = d.at[:, k].set(jnp.where(keep, drawn, jnp.where(m[:, k] > 0.0, d[:, k], 0.0)))
    return d


def _log_prob_between(lower: Array, upper: Array) -> Array:
    r""":math:`\log\{\Phi(u)-\Phi(l)\}=\log\Phi(u)+\log(-\mathrm{expm1}(\log\Phi(l)-\log\Phi(u)))`.

    Accurate in both tails; :math:`-\infty` (or NaN) when :math:`l\ge u`.
    """
    log_upper = log_ndtr(upper)
    return log_upper + jnp.log(-jnp.expm1(log_ndtr(lower) - log_upper))


def _graded_item_log_posterior(
    b: Array,
    theta: Array,
    code: Array,
    observed: Array,
    threshold_mask: Array,
    prior: Prior,
) -> Array:
    r"""Log posterior of one graded item given :math:`\theta`, :math:`Z` integrated out (§43.14).

    With :math:`\mathbf b=(a,d_1,\dots,d_{K_{\max}-1})`:
    :math:`\sum_im_i\log\{\Phi(a\theta_i+d_{y_i})-\Phi(a\theta_i+d_{y_i+1})\}+\log\pi(\mathbf b)`.
    Padded thresholds get a standard normal stand-in term (no likelihood), which keeps the Hessian
    regular; it cancels in the Metropolis ratio because those coordinates stay at 0. Not ordered
    thresholds give :math:`-\infty` (the truncation of the slope prior is left to the caller).
    """
    a, d = b[0], b[1:]
    ext = _extended_thresholds(d[None, :], threshold_mask[None, :], _CUT_LIMIT)[0]
    eta = a * theta
    upper = eta + ext[code]
    lower = eta + ext[code + 1]
    loglik = jnp.sum(jnp.where(observed, _log_prob_between(lower, upper), 0.0))
    lam_a = 1.0 / prior.slope_sd**2
    lam_d = 1.0 / prior.intercept_sd**2
    log_prior = (
        -0.5 * lam_a * (a - prior.slope_mean) ** 2
        - 0.5 * lam_d * jnp.sum(threshold_mask * (d - prior.intercept_mean) ** 2)
        - 0.5 * jnp.sum((1.0 - threshold_mask) * d**2)
    )
    pair = threshold_mask[1:] > 0.0
    ordered = jnp.all(jnp.where(pair, d[:-1] > d[1:], True))
    return jnp.where(ordered, loglik + log_prior, -jnp.inf)


def _graded_start(data: Data, prior: Prior, dtype: jnp.dtype) -> Array:
    r"""Data-only Newton start :math:`(\mu_a,\sqrt2\,\Phi^{-1}(\tilde p_{jk}))` (DESIGN.md §43.14).

    :math:`\tilde p_{jk}=(n_{j,\ge k}+(K_j-k)/K_j)/(n_j+1)` is strictly decreasing in :math:`k`,
    also when a category is empty.
    """
    assert data.threshold_mask is not None
    m = data.threshold_mask
    n_items, n_thresholds = m.shape
    categories = jnp.arange(1, n_thresholds + 1, dtype=dtype)
    n_cat = 1.0 + jnp.sum(m, axis=1, keepdims=True)
    at_least = jnp.sum(
        data.mask[:, :, None] * (data.y[:, :, None] >= categories[None, None, :]), axis=0
    )
    n = jnp.sum(data.mask, axis=0)[:, None]
    p = (at_least + (n_cat - categories[None, :]) / n_cat) / (n + 1.0)
    d0 = jnp.where(m > 0.0, jnp.sqrt(2.0) * ndtri(jnp.clip(p, 1e-12, 1.0 - 1e-12)), 0.0)
    a0 = jnp.broadcast_to(prior.slope_mean, (n_items, 1)).astype(dtype)
    return jnp.concatenate([a0, d0.astype(dtype)], axis=1)


def _collapsed_graded_items(
    key: Array,
    state: State,
    data: Data,
    prior: Prior,
    newton_steps: int,
    proposal_ratio: bool,
    defensive: bool = True,
) -> tuple[State, Array]:
    r"""Draw :math:`(a_j,\mathbf d_j)` jointly with :math:`Z` integrated out (DESIGN.md §43.14).

    Independence Metropolis on :math:`p(a_j,\mathbf d_j\mid\theta,y)` with the Laplace proposal
    :math:`N(\hat{\mathbf b}_j,\mathbf C_j)`, :math:`\mathbf C_j=(-\nabla^2\ell_j(
    \hat{\mathbf b}_j))^{-1}` (Cowles, 1996; van Dyk & Park, 2008), made defensive as in
    :func:`_collapsed_items`: :math:`0.9\,N+0.1\,t_4` with the same location and scale
    (Hesterberg, 1995; DESIGN.md §43.24), or the normal alone without ``defensive``. Toward
    extreme probabilities the majority categories lose their curvature, so without the :math:`t`
    component an item started far in the tail stays frozen. The target is concave on the ordered
    set (Pratt, 1981); ``newton_steps`` Newton steps start at :func:`_graded_start`, each capped
    at length 1 and cut back to 0.95 of the step to the boundary of the ordered set. Proposals
    that are not ordered or have :math:`a_j\le0` are rejected. ``proposal_ratio=False`` (test
    only) drops the proposal density from the ratio. Returns the new state and the mean acceptance
    over items.
    """
    assert data.threshold_mask is not None
    theta = state.theta
    dtype = theta.dtype
    m = data.threshold_mask
    code = data.y.astype(jnp.int32)
    observed = data.mask > 0.0
    b_mask = jnp.concatenate([jnp.ones((m.shape[0], 1), dtype=dtype), m], axis=1)
    pair = m[:, 1:] > 0.0

    def log_post(b: Array, code_j: Array, observed_j: Array, mask_j: Array) -> Array:
        return _graded_item_log_posterior(b, theta, code_j, observed_j, mask_j, prior)

    value = jax.vmap(log_post, in_axes=(0, 1, 1, 0))
    grad = jax.vmap(jax.grad(log_post), in_axes=(0, 1, 1, 0))
    hessian = jax.vmap(jax.hessian(log_post), in_axes=(0, 1, 1, 0))

    def newton(_step: Array, b: Array) -> Array:
        g = grad(b, code, observed, m)
        h = hessian(b, code, observed, m)
        step: Array = -jnp.linalg.solve(h, g[..., None])[..., 0]
        norm = jnp.linalg.norm(step, axis=-1, keepdims=True)
        step = step * jnp.minimum(1.0, 1.0 / jnp.maximum(norm, 1e-300))
        d, d_step = b[:, 1:], step[:, 1:]
        gap = d[:, :-1] - d[:, 1:]
        gap_step = d_step[:, :-1] - d_step[:, 1:]
        to_boundary = jnp.where(
            pair & (gap_step < 0.0), gap / jnp.where(gap_step < 0.0, -gap_step, 1.0), jnp.inf
        )
        fraction = jnp.minimum(1.0, 0.95 * jnp.min(to_boundary, axis=1, initial=jnp.inf))
        moved: Array = b + fraction[:, None] * step
        return moved

    mode = jax.lax.fori_loop(0, newton_steps, newton, _graded_start(data, prior, dtype))
    precision = -hessian(mode, code, observed, m)
    chol = jnp.linalg.cholesky(jnp.linalg.inv(precision))
    key_p, key_u = jax.random.split(key)
    noise = b_mask * jax.random.normal(key_p, mode.shape, dtype=dtype)
    step = jnp.einsum("jkl,jl->jk", chol, noise)
    if defensive:
        factor = _defensive_factor(jax.random.fold_in(key_p, 1), (m.shape[0],), dtype)
        step = factor[:, None] * step
    proposal = b_mask * (mode + step)
    dimension = jnp.sum(b_mask, axis=1)

    def log_q(b: Array) -> Array:
        r = b - mode
        quadratic = jnp.einsum("jk,jkl,jl->j", r, precision, r)
        return _defensive_log_q(quadratic, dimension) if defensive else -0.5 * quadratic

    current = jnp.concatenate([state.a[:, None], state.d], axis=1)
    log_ratio = value(proposal, code, observed, m) - value(current, code, observed, m)
    if proposal_ratio:
        log_ratio = log_ratio - log_q(proposal) + log_q(current)
    log_ratio = jnp.where(proposal[:, 0] > 0.0, log_ratio, -jnp.inf)
    log_ratio = jnp.where(jnp.isnan(log_ratio), -jnp.inf, log_ratio)
    accept = jnp.log(jax.random.uniform(key_u, (m.shape[0],), dtype=dtype)) < log_ratio
    new = jnp.where(accept[:, None], proposal, current)
    return state._replace(a=new[:, 0], d=new[:, 1:]), jnp.mean(accept.astype(dtype))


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


def _intercept_terms(
    state: State, prior: Prior, data: Data | None, count_thresholds: bool
) -> tuple[Array, Array, Callable[[Array], Array]]:
    r"""Intercept terms of the location move.

    Returns :math:`\sum_jn_ja_j^2`, :math:`\sum_ja_j\sum_k(d_{jk}-\mu_d)` and the shift
    :math:`d_{jk}\mapsto d_{jk}+a_j\mu`.
    :math:`n_j=1` for the binary models and :math:`K_j-1` thresholds for the graded model
    (DESIGN.md §43.14); with ``count_thresholds=False`` (test only) the graded model shifts and
    counts its first threshold only, as if it were a 2PL intercept.
    """
    if state.d.ndim == 1:
        return (
            jnp.sum(state.a**2),
            jnp.sum(state.a * (state.d - prior.intercept_mean)),
            lambda mu: state.d + state.a * mu,
        )
    assert data is not None and data.threshold_mask is not None
    m = data.threshold_mask
    if not count_thresholds:
        # Test only: the 2PL move applied to the first threshold alone.
        m = m * (jnp.arange(m.shape[1]) == 0)[None, :]
    counts = jnp.sum(m, axis=1)
    return (
        jnp.sum(counts * state.a**2),
        jnp.sum(state.a * jnp.sum(m * (state.d - prior.intercept_mean), axis=1)),
        lambda mu: state.d + m * state.a[:, None] * mu,
    )


def _location_move(
    key: Array,
    state: State,
    prior: Prior,
    data: Data | None = None,
    count_thresholds: bool = True,
) -> State:
    r"""Exact draw along :math:`T_\mu:\theta\mapsto\theta-\mu,\ d\mapsto d+a\mu` (§43.5).

    :math:`\pi(\mu)` is normal with precision :math:`N+\sum_ja_j^2/\sigma_d^2` and mean
    :math:`(\sum_i\theta_i-\sum_ja_j(d_j-\mu_d)/\sigma_d^2)/\text{precision}`. For the graded
    model every threshold moves, :math:`d_{jk}\mapsto d_{jk}+a_j\mu`, and the sums run over the
    thresholds: precision :math:`N+\sum_j(K_j-1)a_j^2/\sigma_d^2` (DESIGN.md §43.14).
    """
    lam_d = 1.0 / prior.intercept_sd**2
    a2, a_dev, shift = _intercept_terms(state, prior, data, count_thresholds)
    precision = state.theta.shape[0] + lam_d * a2
    mean = (jnp.sum(state.theta) - lam_d * a_dev) / precision
    mu = mean + jax.random.normal(key, (), dtype=mean.dtype) / jnp.sqrt(precision)
    return state._replace(theta=state.theta - mu, d=shift(mu))


def _location_move_groups(
    key: Array, state: State, data: Data, prior: Prior, count_thresholds: bool = True
) -> State:
    r"""Location move with several groups (DESIGN.md §43.13).

    :math:`T_\mu:\theta_i\mapsto\theta_i-\mu`, :math:`d_j\mapsto d_j+a_j\mu`,
    :math:`\mu_g\mapsto\mu_g-\mu` (:math:`g\ge1`). :math:`\pi(\mu)` is normal with precision
    :math:`n_0+\sum_ja_j^2/\sigma_d^2+(G-1)/s_\mu^2` and mean
    :math:`(\sum_{i\in0}\theta_i-\sum_ja_j(d_j-\mu_d)/\sigma_d^2+\sum_{g\ge1}(\mu_g-m_\mu)/s_\mu^2)
    /\text{precision}`; the focal persons' priors depend on :math:`\theta_i-\mu_g` only. For the
    graded model the intercept sums run over the thresholds (DESIGN.md §43.14).
    """
    assert state.group_mean is not None and data.group is not None
    assert data.group_size is not None
    assert prior.group_mean_mean is not None and prior.group_mean_sd is not None
    n_groups = state.group_mean.shape[0]
    focal = jnp.arange(n_groups) > 0
    lam_d = 1.0 / prior.intercept_sd**2
    lam_mu = 1.0 / prior.group_mean_sd**2
    reference = data.group == 0
    a2, a_dev, shift = _intercept_terms(state, prior, data, count_thresholds)
    precision = data.group_size[0] + lam_d * a2 + (n_groups - 1) * lam_mu
    mean = (
        jnp.sum(jnp.where(reference, state.theta, 0.0))
        - lam_d * a_dev
        + lam_mu * jnp.sum(jnp.where(focal, state.group_mean - prior.group_mean_mean, 0.0))
    ) / precision
    mu = mean + jax.random.normal(key, (), dtype=mean.dtype) / jnp.sqrt(precision)
    return state._replace(
        theta=state.theta - mu,
        d=shift(mu),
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


def _draw_indicators(
    key: Array, state: State, data: Data, moves: Moves, eta: Array | None = None
) -> Array:
    r"""Draw the 3PL's latent indicators :math:`W_{ij}` (DESIGN.md §43.15).

    :math:`W_{ij}=0` when :math:`y_{ij}=0`, and for a correct response
    :math:`P(W_{ij}=1\mid\cdot)=F(\eta_{ij})/(g_j+(1-g_j)F(\eta_{ij}))` (Béguin & Glas, 2001;
    Sahu, 2002): 1 if the person knows the answer, 0 if the correct response is a guess.
    ``moves.guessing_complement=False`` (test only) uses :math:`F/(g_j+F)`. ``eta`` (several
    factors, DESIGN.md §43.18) is the linear predictor
    :math:`\mathbf a_j^\top\boldsymbol\theta_i+d_j`; by default the one-factor
    :math:`a_j\theta_i+d_j`.
    """
    assert state.g is not None
    if eta is None:
        eta = state.theta[:, None] * state.a[None, :] + state.d[None, :]
    known = jax.nn.sigmoid(eta) if moves.logistic else ndtr(eta)
    g = state.g[None, :]
    guess = g * (1.0 - known) if moves.guessing_complement else g
    prob = known / (known + guess)
    u = jax.random.uniform(key, eta.shape, dtype=eta.dtype)
    return data.y * (u < prob).astype(eta.dtype)


def _draw_guessing(key: Array, indicators: Array, data: Data, prior: Prior) -> Array:
    r"""Draw :math:`g_j\mid W,y` from its Beta conditional (DESIGN.md §43.15).

    :math:`\mathrm{Beta}(\alpha_g+\sum_im_{ij}(1-W_{ij})y_{ij},\
    \beta_g+\sum_im_{ij}(1-W_{ij})(1-y_{ij}))`: only the guesses inform :math:`g_j`.
    """
    assert prior.guessing_alpha is not None and prior.guessing_beta is not None
    guessed = data.mask * (1.0 - indicators)
    right = jnp.sum(guessed * data.y, axis=0)
    wrong = jnp.sum(guessed * (1.0 - data.y), axis=0)
    return jax.random.beta(
        key, prior.guessing_alpha + right, prior.guessing_beta + wrong, dtype=right.dtype
    )


def _three_pl_item_log_posterior(
    b: Array,
    theta: Array,
    y: Array,
    observed: Array,
    prior: Prior,
    logistic: bool,
    jacobian: bool = True,
) -> Array:
    r"""Log posterior of one 3PL item in :math:`(a,d,\lambda)`, :math:`g=1/(1+e^{-\lambda})`.

    Given :math:`\theta` with :math:`W` and the augmentation integrated out (DESIGN.md §43.15):
    :math:`\sum_im_i\{y_i\log(g+(1-g)F(\eta_i))+(1-y_i)\log((1-g)F(-\eta_i))\}` plus the normal
    priors of :math:`a` and :math:`d` and the Beta prior of :math:`g` with the logit's Jacobian,
    :math:`\alpha_g\log g+\beta_g\log(1-g)`. ``jacobian=False`` (test only) drops the Jacobian,
    leaving :math:`(\alpha_g-1)\log g+(\beta_g-1)\log(1-g)`.
    """
    assert prior.guessing_alpha is not None and prior.guessing_beta is not None
    a, d, lam = b[0], b[1], b[2]
    eta = a * theta + d
    log_f = jax.nn.log_sigmoid(eta) if logistic else log_ndtr(eta)
    log_not_f = jax.nn.log_sigmoid(-eta) if logistic else log_ndtr(-eta)
    log_g = jax.nn.log_sigmoid(lam)
    log_not_g = jax.nn.log_sigmoid(-lam)
    right = jnp.logaddexp(log_g, log_not_g + log_f)
    wrong = log_not_g + log_not_f
    loglik = jnp.sum(jnp.where(observed, jnp.where(y > 0.5, right, wrong), 0.0))
    lam_a = 1.0 / prior.slope_sd**2
    lam_d = 1.0 / prior.intercept_sd**2
    shape_shift = 0.0 if jacobian else 1.0
    return (
        loglik
        - 0.5 * lam_a * (a - prior.slope_mean) ** 2
        - 0.5 * lam_d * (d - prior.intercept_mean) ** 2
        + (prior.guessing_alpha - shape_shift) * log_g
        + (prior.guessing_beta - shape_shift) * log_not_g
    )


def _joint_guessing_items(
    key: Array,
    state: State,
    data: Data,
    prior: Prior,
    newton_steps: int,
    logistic: bool,
    jacobian: bool = True,
) -> tuple[State, Array]:
    r"""Draw :math:`(a_j,d_j,g_j)` jointly with :math:`W` and the augmentation integrated out.

    Independence Metropolis in :math:`(a_j,d_j,\mathrm{logit}\,g_j)` with a Laplace-type proposal
    (van Dyk & Park, 2008; DESIGN.md §43.15). The 3PL log-likelihood is not concave, so the
    Newton steps and the proposal use the negative Hessian with its eigenvalues floored at
    :math:`10^{-2}`; the start depends on the data only. Proposals with :math:`a_j\le0` are
    rejected. Returns the new state and the mean acceptance over items.
    """
    assert state.g is not None and prior.guessing_alpha is not None
    assert prior.guessing_beta is not None
    theta = state.theta
    dtype = theta.dtype
    observed = data.mask > 0.0

    def log_post(b: Array, y_j: Array, observed_j: Array) -> Array:
        return _three_pl_item_log_posterior(b, theta, y_j, observed_j, prior, logistic, jacobian)

    value = jax.vmap(log_post, in_axes=(0, 1, 1))
    grad = jax.vmap(jax.grad(log_post), in_axes=(0, 1, 1))
    hessian = jax.vmap(jax.hessian(log_post), in_axes=(0, 1, 1))

    def floored_precision(b: Array) -> Array:
        h = hessian(b, data.y, observed)
        h = 0.5 * (h + jnp.swapaxes(h, -1, -2))
        eigval, eigvec = jnp.linalg.eigh(-h)
        floored = jnp.maximum(eigval, 1e-2)
        precision: Array = jnp.einsum("jab,jb,jcb->jac", eigvec, floored, eigvec)
        return precision

    def newton(_step: Array, b: Array) -> Array:
        step: Array = jnp.linalg.solve(floored_precision(b), grad(b, data.y, observed)[..., None])[
            ..., 0
        ]
        norm = jnp.linalg.norm(step, axis=-1, keepdims=True)
        moved: Array = b + step * jnp.minimum(1.0, 1.0 / jnp.maximum(norm, 1e-300))
        return moved

    n_items = state.a.shape[0]
    with_guess = jnp.mean(data.y * data.mask, axis=0) / jnp.maximum(
        jnp.mean(data.mask, axis=0), 1e-12
    )
    start_g = prior.guessing_alpha / (prior.guessing_alpha + prior.guessing_beta)
    p = jnp.clip((with_guess - start_g) / (1.0 - start_g), 0.02, 0.98)
    start = jnp.stack(
        [
            jnp.broadcast_to(prior.slope_mean, (n_items,)).astype(dtype),
            jnp.sqrt(2.0) * ndtri(p),
            jnp.broadcast_to(jnp.log(start_g / (1.0 - start_g)), (n_items,)).astype(dtype),
        ],
        axis=-1,
    )
    mode = jax.lax.fori_loop(0, newton_steps, newton, start)
    precision = floored_precision(mode)
    chol = jnp.linalg.cholesky(jnp.linalg.inv(precision))
    key_p, key_u = jax.random.split(key)
    proposal = mode + jnp.einsum(
        "jkl,jl->jk", chol, jax.random.normal(key_p, mode.shape, dtype=dtype)
    )

    def log_q(b: Array) -> Array:
        r = b - mode
        return -0.5 * jnp.einsum("jk,jkl,jl->j", r, precision, r)

    current = jnp.stack([state.a, state.d, jnp.log(state.g) - jnp.log1p(-state.g)], axis=-1)
    log_ratio = (
        value(proposal, data.y, observed)
        - value(current, data.y, observed)
        - log_q(proposal)
        + log_q(current)
    )
    log_ratio = jnp.where(proposal[:, 0] > 0.0, log_ratio, -jnp.inf)
    log_ratio = jnp.where(jnp.isnan(log_ratio), -jnp.inf, log_ratio)
    accept = jnp.log(jax.random.uniform(key_u, (n_items,), dtype=dtype)) < log_ratio
    new = jnp.where(accept[:, None], proposal, current)
    return (
        state._replace(a=new[:, 0], d=new[:, 1], g=jax.nn.sigmoid(new[:, 2])),
        jnp.mean(accept.astype(dtype)),
    )


def _marginal_theta_step(
    key: Array,
    state: State,
    data: Data,
    newton_steps: int,
    logistic: bool,
    proposal_ratio: bool = True,
) -> tuple[State, Array]:
    r"""Redraw the persons with :math:`W` integrated out (3PL, one factor; DESIGN.md §43.22).

    Independence Metropolis per person on
    :math:`p(\theta_i\mid\mathbf y_i,\mathbf a,\mathbf d,\mathbf g)\propto
    N(\theta_i;\mu_g,\sigma_g^2)\prod_jP(y_{ij}\mid\theta_i)^{m_{ij}}`, the 3PL response
    probabilities, with a Laplace proposal: damped Newton steps from the prior mean to the mode
    (negative curvature floored at the prior precision), a normal proposal there. The proposal
    does not depend on the current :math:`\theta_i`, so the step leaves the posterior invariant.
    Returns the state and the mean acceptance.
    """
    assert state.g is not None
    a, d, g = state.a[None, :], state.d[None, :], state.g[None, :]
    observed = data.mask > 0.0
    if state.group_mean is None or state.group_sd is None or data.group is None:
        mu = jnp.zeros_like(state.theta)
        prior_precision = jnp.ones_like(state.theta)
    else:
        mu = state.group_mean[data.group]
        prior_precision = 1.0 / state.group_sd[data.group] ** 2

    def log_post(theta: Array) -> Array:
        eta = theta[:, None] * a + d
        log_f = jax.nn.log_sigmoid(eta) if logistic else log_ndtr(eta)
        log_not_f = jax.nn.log_sigmoid(-eta) if logistic else log_ndtr(-eta)
        right = jnp.logaddexp(jnp.log(g), jnp.log1p(-g) + log_f)
        wrong = jnp.log1p(-g) + log_not_f
        ll = jnp.sum(jnp.where(observed, jnp.where(data.y > 0.5, right, wrong), 0.0), axis=1)
        return ll - 0.5 * prior_precision * (theta - mu) ** 2

    grad = jax.grad(lambda t: jnp.sum(log_post(t)))

    def hess_diag(theta: Array) -> Array:
        # persons are independent, so d/dtheta_i of grad_i is the diagonal of the Hessian
        _, tangent = jax.jvp(grad, (theta,), (jnp.ones_like(theta),))
        out: Array = tangent
        return out

    def newton(_s: Array, t: Array) -> Array:
        precision = jnp.maximum(-hess_diag(t), prior_precision)
        step = grad(t) / precision
        moved: Array = t + jnp.clip(step, -1.0, 1.0)
        return moved

    mode = jax.lax.fori_loop(0, newton_steps, newton, mu)
    precision = jnp.maximum(-hess_diag(mode), prior_precision)
    sd = 1.0 / jnp.sqrt(precision)
    key_p, key_u = jax.random.split(key)
    proposal = mode + sd * jax.random.normal(key_p, mode.shape, dtype=mode.dtype)

    def log_q(t: Array) -> Array:
        density: Array = -0.5 * precision * (t - mode) ** 2
        return density

    current = state.theta
    log_ratio = log_post(proposal) - log_post(current)
    if proposal_ratio:
        log_ratio = log_ratio - log_q(proposal) + log_q(current)
    log_ratio = jnp.where(jnp.isnan(log_ratio), -jnp.inf, log_ratio)
    accept = jnp.log(jax.random.uniform(key_u, current.shape, dtype=current.dtype)) < log_ratio
    return state._replace(theta=jnp.where(accept, proposal, current)), jnp.mean(
        accept.astype(current.dtype)
    )


def _marginal_theta_one_factor(key: Array, state: State, data: Data, moves: Moves) -> State:
    """:func:`_marginal_theta_step` for a factor state with one factor (DESIGN.md §43.22).

    Drops the factor axis of ``theta``, ``a`` and the population parameters, runs the step and
    puts the new ``theta`` back; the other fields of ``state`` are kept.
    """
    flat = State(
        theta=state.theta[..., 0],
        a=state.a[..., 0],
        d=state.d,
        g=state.g,
        group_mean=None if state.group_mean is None else state.group_mean[..., 0],
        group_sd=None if state.group_sd is None else state.group_sd[..., 0],
    )
    moved, _ = _marginal_theta_step(
        key, flat, data, moves.newton_steps, moves.logistic, moves.theta_proposal_ratio
    )
    return state._replace(theta=moved.theta[..., None])


def sweep(key: Array, state: State, data: Data, prior: Prior, moves: Moves) -> tuple[State, Array]:
    """One Gibbs sweep followed by the group moves (DESIGN.md §43.4).

    With several groups (``state.group_mean`` set; DESIGN.md §43.13) the population parameters
    are drawn after the items, from a ``fold_in`` of the persons' key so that the random streams
    of the one-group sampler are unchanged, and the group moves carry them along.

    Returns the new state and the acceptance of the Metropolis steps: ``[scale move, mean over
    items of the collapsed item step, mean over focal groups of the group SD step]`` (0 for a
    step that is off); the several-factor sweep (``moves.factors``) adds the correlation step.
    """
    grouped = state.group_mean is not None
    if grouped and (data.group is None or prior.group_mean_mean is None):
        raise SpecificationError("several groups need data.group and the population priors")
    guessing = state.g is not None
    if guessing and (prior.guessing_alpha is None or prior.guessing_beta is None):
        raise SpecificationError("the 3PL needs the guessing prior")
    if guessing and (moves.graded or moves.common_slope):
        raise SpecificationError("guessing is not available with graded or common_slope")
    if moves.unconstrained_slopes and not moves.factors:
        raise SpecificationError("unconstrained_slopes needs factors (DESIGN.md §43.17)")
    if moves.factors:
        return _sweep_factors(key, state, data, prior, moves)
    if moves.graded:
        return _sweep_graded(key, state, data, prior, moves)
    population = (state.group_mean, state.group_sd, state.g)
    key_z, key_t, key_i, key_l, key_s = jax.random.split(key, 5)
    full_data = data
    if guessing:
        # 3PL (§43.15): the 2PL sweep runs on the indicators W in place of y. fold_in keeps the
        # random streams of the other models unchanged.
        indicators = _draw_indicators(jax.random.fold_in(key_z, 1), state, data, moves)
        data = data._replace(y=indicators)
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
                moves.defensive_items,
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
            moves.defensive_items,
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
    state = state._replace(group_mean=population[0], group_sd=population[1], g=population[2])
    if guessing:
        state = state._replace(
            g=_draw_guessing(jax.random.fold_in(key_z, 2), data.y, full_data, prior)
        )
        if moves.joint_guessing:
            # W is stale from here on; it is redrawn at the start of the next sweep.
            state, item_accept = _joint_guessing_items(
                jax.random.fold_in(key_z, 3),
                state,
                full_data,
                prior,
                moves.newton_steps,
                moves.logistic,
                moves.guessing_jacobian,
            )
        if moves.marginal_theta:
            state, _ = _marginal_theta_step(
                jax.random.fold_in(key_z, 4),
                state,
                full_data,
                moves.newton_steps,
                moves.logistic,
                moves.theta_proposal_ratio,
            )
    return _population_and_moves(key_t, key_l, key_s, state, full_data, prior, moves, item_accept)


def _population_and_moves(
    key_t: Array,
    key_l: Array,
    key_s: Array,
    state: State,
    data: Data,
    prior: Prior,
    moves: Moves,
    item_accept: Array,
) -> tuple[State, Array]:
    """End a sweep: the population step (several groups) and the group moves."""
    grouped = state.group_mean is not None
    zero = jnp.zeros((), dtype=state.theta.dtype)
    population_accept = zero
    if grouped:
        state, population_accept = _draw_population(
            jax.random.fold_in(key_t, 1), state, data, prior
        )
    if moves.location:
        if grouped and moves.move_group_means:
            state = _location_move_groups(key_l, state, data, prior, moves.count_thresholds)
        else:
            state = _location_move(key_l, state, prior, data, moves.count_thresholds)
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


def _sweep_graded(
    key: Array, state: State, data: Data, prior: Prior, moves: Moves
) -> tuple[State, Array]:
    r"""One sweep of the probit graded model (DESIGN.md §43.14).

    :math:`Z\mid\cdot`, :math:`\theta\mid Z,\mathbf a` (no intercept), then the items: with
    ``collapsed_items`` the joint independence Metropolis step of
    :func:`_collapsed_graded_items` with :math:`Z` integrated out, otherwise
    :math:`a_j\mid Z,\theta` and the thresholds one at a time given :math:`Z`; then the
    population step and the group moves shared with the 2PL.
    """
    if data.threshold_mask is None or state.d.ndim != 2:
        raise SpecificationError("the graded model needs data.threshold_mask and 2-D thresholds")
    if moves.logistic or moves.interweave or moves.common_slope:
        raise SpecificationError(
            "the graded model is probit only, without interweave or common_slope"
        )
    population = (state.group_mean, state.group_sd)
    key_z, key_t, key_i, key_l, key_s = jax.random.split(key, 5)
    z = _draw_z_graded(key_z, state, data)
    no_intercept = state._replace(d=jnp.zeros_like(state.a))
    theta = _draw_theta(key_t, jnp.ones_like(z), z, no_intercept, data)
    zero = jnp.zeros((), dtype=theta.dtype)
    if moves.collapsed_items:
        state, item_accept = _collapsed_graded_items(
            key_i,
            State(theta=theta, a=state.a, d=state.d),
            data,
            prior,
            moves.newton_steps,
            moves.threshold_proposal_ratio,
            moves.defensive_items,
        )
    else:
        key_a, key_d = jax.random.split(key_i)
        a = _draw_slopes_graded(key_a, z, theta, data, prior)
        d = _draw_thresholds_graded(key_d, z, state.d, data, prior)
        state, item_accept = State(theta=theta, a=a, d=d), zero
    state = state._replace(group_mean=population[0], group_sd=population[1])
    return _population_and_moves(key_t, key_l, key_s, state, data, prior, moves, item_accept)


# --- several factors (DESIGN.md §43.16) --------------------------------------------------------


def _key_for(key: Array, k: int) -> Array:
    """Return the key of coordinate ``k``: ``key`` itself for ``k = 0``, as with one factor."""
    return key if k == 0 else jax.random.fold_in(key, k)


def _linear_predictor_factors(state: State) -> Array:
    r""":math:`\eta_{ij}=\mathbf a_j^\top\boldsymbol\theta_i+d_j` (binary items), shape (N, J)."""
    return state.theta @ state.a.T + state.d[None, :]


def _draw_theta_factors(
    key: Array, w: Array, wu: Array, state: State, data: Data, intercept: bool = True
) -> Array:
    r"""Draw the persons given the augmentation, several factors (DESIGN.md §43.16).

    :math:`\boldsymbol\theta_i\sim N(\mathbf P_i^{-1}\mathbf r_i,\mathbf P_i^{-1})` with
    :math:`\mathbf P_i=\boldsymbol\Phi^{-1}+\sum_jm_{ij}w_{ij}\mathbf a_j\mathbf a_j^\top` and
    :math:`\mathbf r_i=\sum_jm_{ij}\mathbf a_j((wu)_{ij}-w_{ij}d_j)`; drawn as
    :math:`\mathbf P_i^{-1}\mathbf r_i+\mathbf L_i^{-\top}\boldsymbol\epsilon` with
    :math:`\mathbf P_i=\mathbf L_i\mathbf L_i^\top`. Orthogonal factors (``state.correlation`` is
    ``None``) have :math:`\boldsymbol\Phi=\mathbf I`, or with several groups the prior
    :math:`N(\boldsymbol\mu_g,\operatorname{diag}\boldsymbol\sigma_g^2)` of the person's group.
    Correlated factors with several groups (``state.correlation`` of shape :math:`(G,K,K)`;
    DESIGN.md §43.19) have :math:`N(\boldsymbol\mu_g,\boldsymbol\Sigma_g)`,
    :math:`\boldsymbol\Sigma_g=\mathbf D_g\boldsymbol\Phi_g\mathbf D_g`: :math:`\mathbf P_i`
    takes :math:`\boldsymbol\Sigma_g^{-1}` and :math:`\mathbf r_i` gains
    :math:`\boldsymbol\Sigma_g^{-1}\boldsymbol\mu_g`.
    ``intercept=False`` (graded model) drops :math:`d_j`.
    """
    a = state.a
    mw = data.mask * w
    residual = wu - w * state.d[None, :] if intercept else wu
    data_precision = jnp.einsum("ij,jk,jl->ikl", mw, a, a)
    shift = (data.mask * residual) @ a
    n_factors = a.shape[1]
    if state.correlation is not None and state.correlation.ndim == 3:
        # Several groups (DESIGN.md §43.19): N(mu_g, D_g Phi_g D_g) for the person's group.
        assert state.group_mean is not None and state.group_sd is not None
        assert data.group is not None
        scale = 1.0 / state.group_sd
        prior_precision = scale[:, :, None] * jnp.linalg.inv(state.correlation) * scale[:, None, :]
        person_precision = prior_precision[data.group]
        precision = person_precision + data_precision
        shift = shift + jnp.einsum("ikl,il->ik", person_precision, state.group_mean[data.group])
    elif state.correlation is not None:
        precision = jnp.linalg.inv(state.correlation)[None, :, :] + data_precision
    elif state.group_mean is not None and state.group_sd is not None and data.group is not None:
        prior_precision = 1.0 / state.group_sd[data.group] ** 2
        precision = data_precision + jax.vmap(jnp.diag)(prior_precision)
        shift = shift + prior_precision * state.group_mean[data.group]
    else:
        precision = data_precision + jnp.eye(n_factors, dtype=a.dtype)[None, :, :]
    chol = jnp.linalg.cholesky(precision)
    half = jax.lax.linalg.triangular_solve(chol, shift[:, :, None], left_side=True, lower=True)
    mean = jax.lax.linalg.triangular_solve(
        chol, half, left_side=True, lower=True, transpose_a=True
    )[:, :, 0]
    noise = jax.random.normal(key, mean.shape, dtype=mean.dtype)
    spread = jax.lax.linalg.triangular_solve(
        chol, noise[:, :, None], left_side=True, lower=True, transpose_a=True
    )[:, :, 0]
    return mean + spread


def _draw_slopes_coordinatewise(
    key: Array, precision: Array, linear: Array, a: Array, slope_mask: Array
) -> Array:
    r"""One Gibbs scan over the free slopes of each item from a truncated normal.

    For the normal :math:`N(\mathbf Q^{-1}\mathbf t,\mathbf Q^{-1})` truncated to the positive
    orthant in the free coordinates (``precision`` :math:`\mathbf Q` of shape (J, K, K),
    ``linear`` :math:`\mathbf t` of shape (J, K)), draw each free :math:`a_{jk}\mid
    \mathbf a_{j,-k}\sim N((t_k-\sum_{l\ne k}Q_{kl}a_l)/Q_{kk},1/Q_{kk})` truncated to
    :math:`a_{jk}>0`, in turn; fixed slopes are set to 0. With one slope this is the exact draw.
    """
    for k in range(a.shape[1]):
        q_kk = precision[:, k, k]
        others = jnp.sum(precision[:, k, :] * a, axis=1) - q_kk * a[:, k]
        mean = (linear[:, k] - others) / q_kk
        sd = 1.0 / jnp.sqrt(q_kk)
        drawn = mean + sd * std_normal_above(_key_for(key, k), -mean / sd)
        a = a.at[:, k].set(jnp.where(slope_mask[:, k] > 0.0, drawn, 0.0))
    return a


def _draw_slopes_joint(key: Array, precision: Array, linear: Array) -> Array:
    r"""Draw each item's slopes from their untruncated normal conditional (§43.17).

    The conditional :math:`N(\mathbf Q_j^{-1}\mathbf t_j,\mathbf Q_j^{-1})` of the exploratory
    model, with ``precision`` :math:`\mathbf Q_j` of shape (J, K, K) and ``linear``
    :math:`\mathbf t_j` of shape (J, K). The draw is
    :math:`\mathbf Q_j^{-1}\mathbf t_j+\mathbf L_j^{-\top}\boldsymbol\epsilon_j` with
    :math:`\mathbf Q_j=\mathbf L_j\mathbf L_j^\top`.
    """
    chol = jnp.linalg.cholesky(precision)
    mean = jax.scipy.linalg.cho_solve((chol, True), linear[..., None])[..., 0]
    noise = jax.random.normal(key, linear.shape, dtype=linear.dtype)
    spread = jax.scipy.linalg.solve_triangular(
        jnp.swapaxes(chol, -1, -2), noise[..., None], lower=False
    )[..., 0]
    drawn: Array = mean + spread
    return drawn


def _draw_items_factors(
    key: Array,
    w: Array,
    wu: Array,
    theta: Array,
    a: Array,
    data: Data,
    prior: Prior,
    unconstrained: bool = False,
) -> tuple[Array, Array]:
    r"""Draw :math:`(\mathbf a_j,d_j)` given the augmentation, several factors (§43.16).

    The weighted regression of item 4.3 on :math:`(\boldsymbol\theta_i,1)` with
    :math:`\mathbf P_j=\boldsymbol\Lambda_0+\sum_im_{ij}w_{ij}\mathbf x_i\mathbf x_i^\top`: the
    free slopes one at a time with :math:`d_j` integrated out (precision
    :math:`\mathbf P_{aa}-\mathbf p_{ad}\mathbf p_{ad}^\top/P_{dd}`, linear term
    :math:`\mathbf r_a-\mathbf p_{ad}r_d/P_{dd}`), each truncated to be positive, then
    :math:`d_j\mid\mathbf a_j\sim N((r_d-\mathbf p_{ad}^\top\mathbf a_j)/P_{dd},1/P_{dd})`. With
    ``unconstrained`` (exploratory model, §43.17) the slopes are drawn jointly without truncation.
    """
    assert data.slope_mask is not None
    mw = data.mask * w
    mwu = data.mask * wu
    lam_a = 1.0 / prior.slope_sd**2
    lam_d = 1.0 / prior.intercept_sd**2
    n_factors = theta.shape[1]
    p_aa = lam_a * jnp.eye(n_factors, dtype=theta.dtype) + jnp.einsum(
        "ij,ik,il->jkl", mw, theta, theta
    )
    p_ad = mw.T @ theta
    p_dd = lam_d + jnp.sum(mw, axis=0)
    r_a = lam_a * prior.slope_mean + mwu.T @ theta
    r_d = lam_d * prior.intercept_mean + jnp.sum(mwu, axis=0)
    schur = p_aa - p_ad[:, :, None] * p_ad[:, None, :] / p_dd[:, None, None]
    linear = r_a - p_ad * (r_d / p_dd)[:, None]
    key_a, key_d = jax.random.split(key)
    if unconstrained:
        a = _draw_slopes_joint(key_a, schur, linear)
    else:
        a = _draw_slopes_coordinatewise(key_a, schur, linear, a, data.slope_mask)
    mean_d = (r_d - jnp.sum(p_ad * a, axis=1)) / p_dd
    d = mean_d + jax.random.normal(key_d, mean_d.shape, dtype=mean_d.dtype) / jnp.sqrt(p_dd)
    return a, d


def _draw_slopes_graded_factors(
    key: Array,
    z: Array,
    theta: Array,
    a: Array,
    data: Data,
    prior: Prior,
    unconstrained: bool = False,
) -> Array:
    r"""Draw :math:`\mathbf a_j\mid Z,\boldsymbol\theta` (graded model, several factors; §43.16).

    The regression of :math:`Z_{\cdot j}` on :math:`\boldsymbol\theta_i` without intercept,
    precision :math:`\lambda_a\mathbf I+\sum_im_{ij}\boldsymbol\theta_i\boldsymbol\theta_i^\top`,
    linear term :math:`\lambda_a\mu_a+\sum_im_{ij}\boldsymbol\theta_iZ_{ij}`, free slopes one at a
    time, each truncated to be positive (``unconstrained``: jointly, untruncated; §43.17).
    """
    assert data.slope_mask is not None
    lam_a = 1.0 / prior.slope_sd**2
    n_factors = theta.shape[1]
    precision = lam_a * jnp.eye(n_factors, dtype=theta.dtype) + jnp.einsum(
        "ij,ik,il->jkl", data.mask, theta, theta
    )
    linear = lam_a * prior.slope_mean + (data.mask * z).T @ theta
    if unconstrained:
        return _draw_slopes_joint(key, precision, linear)
    return _draw_slopes_coordinatewise(key, precision, linear, a, data.slope_mask)


def _masked_hessian(hess: Array, b_mask: Array) -> Array:
    """Keep the free block of per-item Hessians and put -1 on the diagonal of fixed coordinates."""
    pair = b_mask[:, :, None] * b_mask[:, None, :]
    eye = jnp.eye(b_mask.shape[1], dtype=hess.dtype)[None, :, :]
    return pair * hess - (1.0 - b_mask)[:, :, None] * eye


def _item_log_posterior_factors(
    b: Array, theta: Array, data: Data, prior: Prior, logistic: bool
) -> tuple[Array, Array, Array]:
    r"""Item log posteriors given :math:`\boldsymbol\theta`, augmentation integrated out (§43.16).

    With :math:`\mathbf b_j=(\mathbf a_j,d_j)` and :math:`\mathbf x_i=(\boldsymbol\theta_i,1)`:
    :math:`\ell_j=\sum_im_{ij}\log F(s_{ij}\mathbf b_j^\top\mathbf x_i)-\tfrac{\lambda_a}2
    \sum_kq_{jk}(a_{jk}-\mu_a)^2-\tfrac{\lambda_d}2(d_j-\mu_d)^2`, gradient
    :math:`\sum_im_{ij}\lambda_{ij}\mathbf x_i-\dots` and Hessian
    :math:`\sum_im_{ij}c_{ij}\mathbf x_i\mathbf x_i^\top-\boldsymbol\Lambda_0` (``_link_terms``).
    Fixed slopes get gradient 0 and Hessian :math:`-1` on their diagonal, so Newton leaves them
    at 0. Returns values (J,), gradients (J, K+1) and Hessians (J, K+1, K+1).
    """
    assert data.slope_mask is not None
    n_factors = theta.shape[1]
    a, d = b[:, :n_factors], b[:, n_factors]
    eta = theta @ a.T + d[None, :]
    log_cdf, lam, curvature = _link_terms(eta, data, logistic)
    m = data.mask
    q = data.slope_mask
    lam_a = 1.0 / prior.slope_sd**2
    lam_d = 1.0 / prior.intercept_sd**2
    x = jnp.concatenate([theta, jnp.ones((theta.shape[0], 1), dtype=theta.dtype)], axis=1)
    value = (
        jnp.sum(m * log_cdf, axis=0)
        - 0.5 * lam_a * jnp.sum(q * (a - prior.slope_mean) ** 2, axis=1)
        - 0.5 * lam_d * (d - prior.intercept_mean) ** 2
    )
    prior_grad = jnp.concatenate(
        [lam_a * (a - prior.slope_mean), (lam_d * (d - prior.intercept_mean))[:, None]], axis=1
    )
    b_mask = jnp.concatenate([q, jnp.ones((q.shape[0], 1), dtype=q.dtype)], axis=1)
    grad = b_mask * ((m * lam).T @ x - prior_grad)
    prior_diag = jnp.concatenate(
        [jnp.full((n_factors,), lam_a, dtype=theta.dtype), jnp.reshape(lam_d, (1,))]
    )
    hess = jnp.einsum("ij,ik,il->jkl", m * curvature, x, x) - jnp.diag(prior_diag)[None, :, :]
    return value, grad, _masked_hessian(hess, b_mask)


def _collapsed_items_factors(
    key: Array,
    state: State,
    data: Data,
    prior: Prior,
    newton_steps: int,
    logistic: bool,
    unconstrained: bool = False,
    defensive: bool = True,
) -> tuple[State, Array]:
    r"""Collapsed item step with several factors (DESIGN.md §43.16).

    Independence Metropolis on :math:`p(\mathbf a_j,d_j\mid\boldsymbol\theta,y)` with the
    defensive Laplace proposal after ``newton_steps`` Newton steps (capped at length 1) from the
    prior means, as in :func:`_collapsed_items` (the :math:`t_4` component in the item's own
    dimension, its free slopes plus the intercept); fixed slopes stay 0 (masked noise) and
    proposals with a free slope :math:`\le0` are rejected (kept with ``unconstrained``, the
    exploratory model of §43.17).
    """
    assert data.slope_mask is not None
    theta = state.theta
    q = data.slope_mask
    n_items, n_factors = q.shape
    b_mask = jnp.concatenate([q, jnp.ones((n_items, 1), dtype=q.dtype)], axis=1)
    start = jnp.concatenate(
        [q * prior.slope_mean, jnp.broadcast_to(prior.intercept_mean, (n_items, 1))], axis=1
    ).astype(theta.dtype)

    def newton(_step: Array, b: Array) -> Array:
        _, grad, hess = _item_log_posterior_factors(b, theta, data, prior, logistic)
        step: Array = -jnp.linalg.solve(hess, grad[..., None])[..., 0]
        norm = jnp.linalg.norm(step, axis=-1, keepdims=True)
        damped: Array = b + step * jnp.minimum(1.0, 1.0 / jnp.maximum(norm, 1e-300))
        return damped

    mode = jax.lax.fori_loop(0, newton_steps, newton, start)
    _, _, hess = _item_log_posterior_factors(mode, theta, data, prior, logistic)
    chol = jnp.linalg.cholesky(jnp.linalg.inv(-hess))
    key_p, key_u = jax.random.split(key)
    noise = b_mask * jax.random.normal(key_p, (n_items, n_factors + 1), dtype=theta.dtype)
    step = jnp.einsum("jkl,jl->jk", chol, noise)
    if defensive:
        factor = _defensive_factor(jax.random.fold_in(key_p, 1), (n_items,), theta.dtype)
        step = factor[:, None] * step
    proposal = b_mask * (mode + step)
    precision = -hess
    dimension = jnp.sum(b_mask, axis=1)

    def log_q(b: Array) -> Array:
        r = b - mode
        quadratic = jnp.einsum("jk,jkl,jl->j", r, precision, r)
        return _defensive_log_q(quadratic, dimension) if defensive else -0.5 * quadratic

    current = jnp.concatenate([state.a, state.d[:, None]], axis=1)
    lp_prop = _item_log_posterior_factors(proposal, theta, data, prior, logistic)[0]
    lp_cur = _item_log_posterior_factors(current, theta, data, prior, logistic)[0]
    log_ratio = lp_prop - lp_cur - log_q(proposal) + log_q(current)
    if not unconstrained:
        positive = jnp.all(jnp.where(q > 0.0, proposal[:, :n_factors] > 0.0, True), axis=1)
        log_ratio = jnp.where(positive, log_ratio, -jnp.inf)
    log_ratio = jnp.where(jnp.isnan(log_ratio), -jnp.inf, log_ratio)
    accept = jnp.log(jax.random.uniform(key_u, (n_items,), dtype=theta.dtype)) < log_ratio
    new = jnp.where(accept[:, None], proposal, current)
    return (
        state._replace(a=new[:, :n_factors], d=new[:, n_factors]),
        jnp.mean(accept.astype(theta.dtype)),
    )


def _graded_item_log_posterior_factors(
    b: Array,
    theta: Array,
    code: Array,
    observed: Array,
    slope_mask: Array,
    threshold_mask: Array,
    prior: Prior,
) -> Array:
    r"""Log posterior of one graded item with several factors, :math:`Z` integrated out (§43.16).

    :math:`\mathbf b=(\mathbf a,d_1,\dots,d_{K_{\max}-1})`, :math:`\eta_i=\mathbf a^\top
    \boldsymbol\theta_i`; the target of :func:`_graded_item_log_posterior` with the free slopes'
    priors. Fixed slopes and padded thresholds get a standard normal stand-in term.
    """
    n_factors = theta.shape[1]
    a, d = b[:n_factors], b[n_factors:]
    ext = _extended_thresholds(d[None, :], threshold_mask[None, :], _CUT_LIMIT)[0]
    eta = theta @ a
    upper = eta + ext[code]
    lower = eta + ext[code + 1]
    loglik = jnp.sum(jnp.where(observed, _log_prob_between(lower, upper), 0.0))
    lam_a = 1.0 / prior.slope_sd**2
    lam_d = 1.0 / prior.intercept_sd**2
    log_prior = (
        -0.5 * lam_a * jnp.sum(slope_mask * (a - prior.slope_mean) ** 2)
        - 0.5 * jnp.sum((1.0 - slope_mask) * a**2)
        - 0.5 * lam_d * jnp.sum(threshold_mask * (d - prior.intercept_mean) ** 2)
        - 0.5 * jnp.sum((1.0 - threshold_mask) * d**2)
    )
    pair = threshold_mask[1:] > 0.0
    ordered = jnp.all(jnp.where(pair, d[:-1] > d[1:], True))
    return jnp.where(ordered, loglik + log_prior, -jnp.inf)


def _collapsed_graded_items_factors(
    key: Array,
    state: State,
    data: Data,
    prior: Prior,
    newton_steps: int,
    proposal_ratio: bool,
    unconstrained: bool = False,
    defensive: bool = True,
) -> tuple[State, Array]:
    r"""Collapsed graded item step with several factors (DESIGN.md §43.16).

    :func:`_collapsed_graded_items` on :math:`(\mathbf a_j,d_{j1},\dots)`: Newton from
    :math:`\mu_a` on the free slopes and the data-only thresholds of :func:`_graded_start`, the
    steps cut back to stay ordered. Fixed slopes and padding get gradient 0 and Hessian
    :math:`-1` on their diagonal (no coupling with the free coordinates), so Newton and the
    proposal keep them at 0 and the proposal density is that of the free block. With
    ``unconstrained`` (exploratory model, §43.17) proposals with negative slopes are kept. The
    proposal is the defensive mixture of the free block (DESIGN.md §43.24), or the normal alone
    without ``defensive``.
    """
    assert data.threshold_mask is not None and data.slope_mask is not None
    theta = state.theta
    dtype = theta.dtype
    m = data.threshold_mask
    q = data.slope_mask
    n_factors = q.shape[1]
    code = data.y.astype(jnp.int32)
    observed = data.mask > 0.0
    b_mask = jnp.concatenate([q, m], axis=1)
    pair = m[:, 1:] > 0.0

    def log_post(b: Array, code_j: Array, observed_j: Array, q_j: Array, mask_j: Array) -> Array:
        return _graded_item_log_posterior_factors(b, theta, code_j, observed_j, q_j, mask_j, prior)

    axes = (0, 1, 1, 0, 0)
    value = jax.vmap(log_post, in_axes=axes)
    grad = jax.vmap(jax.grad(log_post), in_axes=axes)
    hessian = jax.vmap(jax.hessian(log_post), in_axes=axes)

    def masked_hessian(b: Array) -> Array:
        # Fixed slopes and padding: Hessian -1 on their diagonal, no coupling (as the binary step).
        return _masked_hessian(hessian(b, code, observed, q, m), b_mask)

    def newton(_step: Array, b: Array) -> Array:
        g = b_mask * grad(b, code, observed, q, m)
        h = masked_hessian(b)
        step: Array = -jnp.linalg.solve(h, g[..., None])[..., 0]
        norm = jnp.linalg.norm(step, axis=-1, keepdims=True)
        step = step * jnp.minimum(1.0, 1.0 / jnp.maximum(norm, 1e-300))
        d, d_step = b[:, n_factors:], step[:, n_factors:]
        gap = d[:, :-1] - d[:, 1:]
        gap_step = d_step[:, :-1] - d_step[:, 1:]
        to_boundary = jnp.where(
            pair & (gap_step < 0.0), gap / jnp.where(gap_step < 0.0, -gap_step, 1.0), jnp.inf
        )
        fraction = jnp.minimum(1.0, 0.95 * jnp.min(to_boundary, axis=1, initial=jnp.inf))
        moved: Array = b + fraction[:, None] * step
        return moved

    thresholds = _graded_start(data, prior, dtype)[:, 1:]
    start = jnp.concatenate([(q * prior.slope_mean).astype(dtype), thresholds], axis=1)
    mode = jax.lax.fori_loop(0, newton_steps, newton, start)
    precision = -masked_hessian(mode)
    chol = jnp.linalg.cholesky(jnp.linalg.inv(precision))
    key_p, key_u = jax.random.split(key)
    noise = b_mask * jax.random.normal(key_p, mode.shape, dtype=dtype)
    step = jnp.einsum("jkl,jl->jk", chol, noise)
    if defensive:
        factor = _defensive_factor(jax.random.fold_in(key_p, 1), (m.shape[0],), dtype)
        step = factor[:, None] * step
    proposal = b_mask * (mode + step)
    dimension = jnp.sum(b_mask, axis=1)

    def log_q(b: Array) -> Array:
        r = b - mode
        quadratic = jnp.einsum("jk,jkl,jl->j", r, precision, r)
        return _defensive_log_q(quadratic, dimension) if defensive else -0.5 * quadratic

    current = jnp.concatenate([state.a, state.d], axis=1)
    log_ratio = value(proposal, code, observed, q, m) - value(current, code, observed, q, m)
    if proposal_ratio:
        log_ratio = log_ratio - log_q(proposal) + log_q(current)
    if not unconstrained:
        positive = jnp.all(jnp.where(q > 0.0, proposal[:, :n_factors] > 0.0, True), axis=1)
        log_ratio = jnp.where(positive, log_ratio, -jnp.inf)
    log_ratio = jnp.where(jnp.isnan(log_ratio), -jnp.inf, log_ratio)
    accept = jnp.log(jax.random.uniform(key_u, (m.shape[0],), dtype=dtype)) < log_ratio
    new = jnp.where(accept[:, None], proposal, current)
    return (
        state._replace(a=new[:, :n_factors], d=new[:, n_factors:]),
        jnp.mean(accept.astype(dtype)),
    )


def _partial_correlation_pairs(n_factors: int) -> list[tuple[int, int]]:
    """Pairs :math:`(k, l)`, :math:`k<l`, of the canonical partial correlations, row by row."""
    return [(k, row) for row in range(1, n_factors) for k in range(row)]


def _cholesky_from_partial_correlations(z: Array, n_factors: int) -> Array:
    r"""Cholesky factor of the correlation matrix from the C-vine partial correlations.

    :math:`L_{11}=1`, :math:`L_{l1}=z_{1l}`, :math:`L_{lk}=z_{kl}(1-\sum_{m<k}L_{lm}^2)^{1/2}`,
    :math:`L_{ll}=(1-\sum_{m<l}L_{lm}^2)^{1/2}` (Joe, 2006; Lewandowski, Kurowicka & Joe, 2009).
    ``z`` is ordered as :func:`_partial_correlation_pairs`.
    """
    rows = [jnp.zeros(n_factors, dtype=z.dtype).at[0].set(1.0)]
    index = 0
    for row in range(1, n_factors):
        entries = []
        remaining = jnp.ones((), dtype=z.dtype)
        for _k in range(row):
            value = z[index] * jnp.sqrt(remaining)
            entries.append(value)
            remaining = remaining - value**2
            index += 1
        entries.append(jnp.sqrt(remaining))
        entries += [jnp.zeros((), dtype=z.dtype)] * (n_factors - row - 1)
        rows.append(jnp.stack(entries))
    return jnp.stack(rows)


def _partial_correlations_from_cholesky(chol: Array) -> Array:
    r"""Invert :func:`_cholesky_from_partial_correlations`.

    :math:`z_{kl}=L_{lk}/(1-\sum_{m<k}L_{lm}^2)^{1/2}`.
    """
    n_factors = chol.shape[0]
    values = []
    for k, row in _partial_correlation_pairs(n_factors):
        remaining = 1.0 - jnp.sum(chol[row, :k] ** 2)
        values.append(chol[row, k] / jnp.sqrt(remaining))
    return jnp.stack(values)


def _log_one_minus_tanh_squared(y: Array) -> Array:
    r""":math:`\log(1-\tanh^2y)=2\log2-2|y|-2\log(1+e^{-2|y|})`, accurate for large :math:`|y|`."""
    t = jnp.abs(y)
    return 2.0 * (jnp.log(2.0) - t - jnp.log1p(jnp.exp(-2.0 * t)))


def _correlation_log_target(
    y: Array, scatter: Array, n_persons: Array, concentration: Array, jacobian: bool
) -> Array:
    r"""Log density of :math:`\mathbf y=\operatorname{atanh}\mathbf z` given the persons (§43.16).

    :math:`\sum_{k<l}(\eta-N/2+(K-k-1)/2)\log(1-z_{kl}^2)-\tfrac12\operatorname{tr}
    (\boldsymbol\Phi^{-1}\mathbf S)`: the LKJ prior :math:`|\boldsymbol\Phi|^{\eta-1}`, the
    likelihood of :math:`N` persons with scatter :math:`\mathbf S`, the Jacobian
    :math:`\prod(1-z_{kl}^2)^{(K-k-1)/2}` of :math:`\mathbf z\mapsto\boldsymbol\Phi` (Joe, 2006;
    :math:`k` 1-based) and :math:`\prod(1-z_{kl}^2)` of :math:`\mathbf y\mapsto\mathbf z`.
    ``jacobian=False`` (test only) drops both Jacobians.
    """
    n_factors = scatter.shape[0]
    z = jnp.tanh(y)
    chol = _cholesky_from_partial_correlations(z, n_factors)
    log_one_minus = _log_one_minus_tanh_squared(y)
    level = jnp.asarray([k for k, _row in _partial_correlation_pairs(n_factors)], dtype=y.dtype)
    if jacobian:
        coefficient = concentration - 0.5 * n_persons + 0.5 * (n_factors - level - 2.0)
    else:
        coefficient = concentration - 1.0 - 0.5 * n_persons + jnp.zeros_like(level)
    half = jax.scipy.linalg.solve_triangular(chol, scatter, lower=True)
    whitened = jax.scipy.linalg.solve_triangular(chol, half.T, lower=True)
    return jnp.sum(coefficient * log_one_minus) - 0.5 * jnp.trace(whitened)


def _draw_correlation(
    key: Array, state: State, prior: Prior, newton_steps: int, jacobian: bool
) -> tuple[State, Array]:
    r"""Draw the factor correlation matrix given the persons (DESIGN.md §43.16).

    Independence Metropolis on :math:`\mathbf y=\operatorname{atanh}\mathbf z` (C-vine partial
    correlations) with the Laplace proposal :math:`N(\hat{\mathbf y},(-\nabla^2\log p)^{-1})`:
    ``newton_steps`` Newton steps (capped at length 1) from the transformed sample correlation of
    :math:`\boldsymbol\theta`, the negative Hessian's eigenvalues floored at :math:`10^{-8}`.
    Returns the new state and the acceptance indicator.
    """
    assert state.correlation is not None and prior.correlation_concentration is not None
    theta = state.theta
    n_persons = jnp.asarray(theta.shape[0], dtype=theta.dtype)
    correlation, accept = _correlation_step(
        key,
        state.correlation,
        theta.T @ theta,
        n_persons,
        prior.correlation_concentration,
        newton_steps,
        jacobian,
    )
    return state._replace(correlation=correlation), accept


def _correlation_step(
    key: Array,
    current_correlation: Array,
    scatter: Array,
    n_persons: Array,
    concentration: Array,
    newton_steps: int,
    jacobian: bool,
    defensive: Array | None = None,
) -> tuple[Array, Array]:
    r"""Run the correlation step of :func:`_draw_correlation` on a scatter matrix.

    The target :math:`|\boldsymbol\Phi|^{\eta-1-n/2}\exp(-\tfrac12\operatorname{tr}
    \boldsymbol\Phi^{-1}\mathbf S)` depends on the persons only through :math:`\mathbf S` and
    :math:`n`, so with several groups (DESIGN.md §43.19) it runs per group on the standardized
    scatter :math:`\mathbf S_g=\sum_{i\in g}\mathbf u_i\mathbf u_i^\top` and :math:`n_g`. Returns
    the new correlation matrix and the acceptance indicator. ``defensive`` (a boolean, ``True`` for
    the focal groups of DESIGN.md §43.19) replaces the Laplace proposal by the defensive mixture
    of :func:`_defensive_draw`; ``None`` keeps the step of item 16 unchanged.
    """
    dtype = scatter.dtype

    def target(y: Array) -> Array:
        return _correlation_log_target(y, scatter, n_persons, concentration, jacobian)

    gradient = jax.grad(target)
    hessian = jax.hessian(target)

    def regularized_precision(y: Array) -> Array:
        values, vectors = jnp.linalg.eigh(-hessian(y))
        floored: Array = (vectors * jnp.maximum(values, 1e-8)) @ vectors.T
        return floored

    sd = jnp.sqrt(jnp.diag(scatter))
    sample = scatter / (sd[:, None] * sd[None, :])
    n_factors = scatter.shape[0]
    sample = (sample + 1e-6 * jnp.eye(n_factors, dtype=dtype)) / (1.0 + 1e-6)
    z0 = _partial_correlations_from_cholesky(jnp.linalg.cholesky(sample))
    start = jnp.arctanh(jnp.clip(z0, -0.999, 0.999))

    def newton(_step: Array, y: Array) -> Array:
        step = jnp.linalg.solve(regularized_precision(y), gradient(y))
        norm = jnp.linalg.norm(step)
        moved: Array = y + step * jnp.minimum(1.0, 1.0 / jnp.maximum(norm, 1e-300))
        return moved

    mode = jax.lax.fori_loop(0, newton_steps, newton, start)
    precision = regularized_precision(mode)
    chol = jnp.linalg.cholesky(jnp.linalg.inv(precision))
    key_p, key_u = jax.random.split(key)
    normal = jax.random.normal(key_p, mode.shape, dtype=dtype)
    proposal = mode + chol @ normal
    if defensive is not None:
        mixed = _defensive_draw(jax.random.fold_in(key_p, 1), mode, chol, normal)
        proposal = jnp.where(defensive, mixed, proposal)
    current_z = _partial_correlations_from_cholesky(jnp.linalg.cholesky(current_correlation))
    current = jnp.arctanh(jnp.clip(current_z, -1.0 + 1e-15, 1.0 - 1e-15))

    def log_q(y: Array) -> Array:
        r = y - mode
        value: Array = -0.5 * r @ precision @ r
        if defensive is not None:
            value = jnp.where(defensive, _defensive_log_q(-2.0 * value, mode.shape[0]), value)
        return value

    log_ratio = target(proposal) - target(current) - log_q(proposal) + log_q(current)
    log_ratio = jnp.where(jnp.isnan(log_ratio), -jnp.inf, log_ratio)
    accept = jnp.log(jax.random.uniform(key_u, dtype=dtype)) < log_ratio
    new_chol = _cholesky_from_partial_correlations(jnp.tanh(proposal), n_factors)
    proposed = new_chol @ new_chol.T
    # Exact unit diagonal and symmetry against rounding.
    proposed = 0.5 * (proposed + proposed.T)
    proposed = proposed.at[jnp.diag_indices(n_factors)].set(1.0)
    correlation = jnp.where(accept, proposed, current_correlation)
    return correlation, accept.astype(dtype)


_DEFENSIVE_WEIGHT = 0.1
"""Weight of the Student-t component of the defensive proposals (DESIGN.md §43.19)."""

_DEFENSIVE_DF = 4.0
"""Degrees of freedom of the Student-t component of the defensive proposals."""


def _defensive_draw(key: Array, mode: Array, chol: Array, normal: Array) -> Array:
    r"""Draw from the defensive mixture of a Laplace normal and a Student-t (DESIGN.md §43.19).

    :math:`(1-w)N(\hat{\mathbf y},\mathbf C)+w\,t_\nu(\hat{\mathbf y},\mathbf C)` with :math:`w`
    :data:`_DEFENSIVE_WEIGHT` and :math:`\nu` :data:`_DEFENSIVE_DF` (Hesterberg, 1995). ``chol`` is
    the Cholesky factor of :math:`\mathbf C` (a scalar SD in one dimension) and ``normal`` the
    standard normal draw of the Gaussian proposal, which the Gaussian component reuses; the choice
    and the :math:`\chi^2_\nu` mixing variable take their random numbers from ``key``.
    """
    key_c, key_w = jax.random.split(key)
    dtype = mode.dtype
    use_t = jax.random.uniform(key_c, dtype=dtype) < _DEFENSIVE_WEIGHT
    chi2 = 2.0 * jax.random.gamma(key_w, _DEFENSIVE_DF / 2.0, dtype=dtype)
    factor = jnp.where(use_t, jnp.sqrt(_DEFENSIVE_DF / chi2), 1.0)
    step = chol @ normal if chol.ndim == 2 else chol * normal
    drawn: Array = mode + factor * step
    return drawn


def _defensive_log_q(quadratic: Array, dimension: int | Array) -> Array:
    r"""Log density of the defensive mixture at :math:`q=\mathbf r^\top\mathbf P\mathbf r`.

    :math:`\log\{(1-w)\phi_d(q)+w\,t_{\nu,d}(q)\}` without the common factor
    :math:`|\mathbf P|^{1/2}`, which cancels in an independence Metropolis ratio.
    """
    nu = _DEFENSIVE_DF
    log_normal = -0.5 * dimension * jnp.log(2.0 * jnp.pi) - 0.5 * quadratic
    log_t = (
        jax.scipy.special.gammaln(0.5 * (nu + dimension))
        - jax.scipy.special.gammaln(0.5 * nu)
        - 0.5 * dimension * jnp.log(nu * jnp.pi)
        - 0.5 * (nu + dimension) * jnp.log1p(quadratic / nu)
    )
    mixed: Array = jnp.logaddexp(
        jnp.log1p(-_DEFENSIVE_WEIGHT) + log_normal, jnp.log(_DEFENSIVE_WEIGHT) + log_t
    )
    return mixed


def _defensive_factor(key: Array, shape: tuple[int, ...], dtype: DTypeLike) -> Array:
    r"""Elementwise scale factors that turn Laplace normal steps into defensive-mixture steps.

    With probability :data:`_DEFENSIVE_WEIGHT` an element uses the Student-:math:`t_\nu` component,
    :math:`\sqrt{\nu/\chi^2_\nu}` (:math:`\nu` :data:`_DEFENSIVE_DF`), otherwise 1: a normal
    step :math:`\mathbf C^{1/2}\mathbf z` times the factor is a draw from
    :math:`(1-w)N(\mathbf 0,\mathbf C)+w\,t_\nu(\mathbf 0,\mathbf C)` (Hesterberg, 1995). The
    vectorized form of :func:`_defensive_draw` for a batch of independent proposals (DESIGN.md
    §43.24).
    """
    key_c, key_w = jax.random.split(key)
    use_t = jax.random.uniform(key_c, shape, dtype=dtype) < _DEFENSIVE_WEIGHT
    chi2 = 2.0 * jax.random.gamma(key_w, _DEFENSIVE_DF / 2.0, shape, dtype=dtype)
    factor: Array = jnp.where(use_t, jnp.sqrt(_DEFENSIVE_DF / chi2), 1.0)
    return factor


def _laplace_log_scale(count: Array, quad: Array, cross: Array) -> tuple[Array, Array]:
    r"""Mode and SD of the Laplace approximation of :math:`cx-\tfrac12Ae^{2x}-Be^x` in :math:`x`.

    :math:`e^{\hat x}=(-B+\sqrt{B^2+4Ac})/(2A)`, curvature :math:`-e^{\hat x}\sqrt{B^2+4Ac}`
    (DESIGN.md §43.16, §43.19).
    """
    root = jnp.sqrt(cross**2 + 4.0 * quad * count)
    mode = jnp.log((root - cross) / (2.0 * quad))
    return mode, 1.0 / jnp.sqrt(jnp.exp(mode) * root)


def _population_correlated(
    key_population: Array,
    key_correlation: Array,
    state: State,
    data: Data,
    prior: Prior,
    newton_steps: int,
    jacobian: bool,
    cross_term: bool,
) -> tuple[State, Array, Array]:
    r"""Draw the population of correlated factors with several groups (DESIGN.md §43.19).

    Group :math:`g` has :math:`\boldsymbol\theta_i\sim N(\boldsymbol\mu_g,\mathbf D_g
    \boldsymbol\Phi_g\mathbf D_g)`, the reference group (index 0) :math:`N(\mathbf 0,
    \boldsymbol\Phi_1)`. In turn: each focal :math:`\boldsymbol\mu_g` from its normal conditional
    (precision :math:`n_g\boldsymbol\Sigma_g^{-1}+\mathbf I/s_\mu^2`); each focal
    :math:`\sigma_{gk}`, :math:`k=1,\dots,K`, by independence Metropolis in
    :math:`x=-\log\sigma_{gk}` with the Laplace proposal of
    :math:`(n_g-1)x-\tfrac12A_{gk}e^{2x}-B_{gk}e^x`,
    :math:`A_{gk}=\Psi_{g,kk}\sum_{i\in g}r_{ik}^2`,
    :math:`B_{gk}=\sum_{i\in g}r_{ik}\sum_{l\ne k}\Psi_{g,kl}u_{il}` (:math:`\mathbf r_i=
    \boldsymbol\theta_i-\boldsymbol\mu_g`, :math:`\mathbf u_i=\mathbf D_g^{-1}\mathbf r_i`,
    :math:`\boldsymbol\Psi_g=\boldsymbol\Phi_g^{-1}`), the SD prior in the ratio; then every
    group's :math:`\boldsymbol\Phi_g` by :func:`_correlation_step` on
    :math:`\mathbf S_g=\sum_{i\in g}\mathbf u_i\mathbf u_i^\top`. The reference group's correlation
    step uses ``key_correlation`` itself and focal group :math:`g` its ``fold_in`` by :math:`g`, so
    one group gives the draws of :func:`_draw_correlation`. The SD steps and the focal groups'
    correlation steps propose from the defensive mixture of :func:`_defensive_draw`: in
    :math:`x` the SD target has an exponential left tail, heavier than the Laplace normal's, so a
    Gaussian independence proposal sticks when a chain starts far below the mode (and the focal
    correlations follow the SDs). ``cross_term=False`` (test only) sets
    :math:`B_{gk}=0`. Returns the state and the acceptance of the SD step (mean over the focal
    groups and factors; 0 with one group) and of the correlation step (mean over the groups).
    """
    assert state.correlation is not None and state.correlation.ndim == 3
    assert state.group_mean is not None and state.group_sd is not None
    assert data.group is not None and data.group_size is not None
    assert prior.group_mean_mean is not None and prior.group_mean_sd is not None
    assert prior.group_sd_mean is not None and prior.group_sd_sd is not None
    assert prior.correlation_concentration is not None
    theta = state.theta
    dtype = theta.dtype
    n_groups, n_factors = state.group_mean.shape
    focal = jnp.arange(n_groups) > 0
    member = (data.group[:, None] == jnp.arange(n_groups)[None, :]).astype(dtype)
    size = data.group_size
    psi = jnp.linalg.inv(state.correlation)
    key_mean, key_sd = jax.random.split(key_population)
    sd_mean, sd_sd = prior.group_sd_mean, prior.group_sd_sd
    concentration = prior.correlation_concentration

    # Means: N(P^{-1} t, P^{-1}) with P = n_g Sigma_g^{-1} + I / s_mu^2.
    scale = 1.0 / state.group_sd
    sigma_inverse = scale[:, :, None] * psi * scale[:, None, :]
    lam_mu = 1.0 / prior.group_mean_sd**2
    precision = size[:, None, None] * sigma_inverse + lam_mu * jnp.eye(n_factors, dtype=dtype)
    linear = jnp.einsum("gkl,gl->gk", sigma_inverse, member.T @ theta) + lam_mu * (
        prior.group_mean_mean
    )
    chol = jnp.linalg.cholesky(precision)
    mean = jax.vmap(lambda c, t: jax.scipy.linalg.cho_solve((c, True), t))(chol, linear)
    noise = jax.random.normal(key_mean, (n_groups, n_factors), dtype=dtype)
    spread = jax.vmap(lambda c, e: jax.scipy.linalg.solve_triangular(c.T, e, lower=False))(
        chol, noise
    )
    group_mean = jnp.where(focal[:, None], mean + spread, 0.0)

    # SDs, one factor at a time.
    group_sd = state.group_sd
    residual = theta - group_mean[data.group]
    count = size - 1.0
    sd_accepted = jnp.zeros((), dtype=dtype)
    for k in range(n_factors):
        key_draw, key_u = jax.random.split(_key_for(key_sd, k))
        standardized = residual / group_sd[data.group]
        person_psi = psi[data.group]
        others = jnp.einsum("il,il->i", person_psi[:, k, :], standardized) - (
            person_psi[:, k, k] * standardized[:, k]
        )
        quad = psi[:, k, k] * (member.T @ residual[:, k] ** 2)
        cross = member.T @ (residual[:, k] * others) if cross_term else jnp.zeros_like(quad)
        mode, spread_x = _laplace_log_scale(count, quad, cross)
        normal = jax.random.normal(key_draw, (n_groups,), dtype=dtype)
        proposal = jax.vmap(_defensive_draw)(
            jax.random.split(jax.random.fold_in(key_draw, 1), n_groups), mode, spread_x, normal
        )
        current = -jnp.log(group_sd[:, k])

        def log_target(x: Array, quad: Array = quad, cross: Array = cross) -> Array:
            prior_z = (jnp.exp(-x) - sd_mean) / sd_sd
            value: Array = (
                count * x - 0.5 * quad * jnp.exp(2.0 * x) - cross * jnp.exp(x) - 0.5 * prior_z**2
            )
            return value

        def log_q(x: Array, mode: Array = mode, spread_x: Array = spread_x) -> Array:
            return _defensive_log_q(((x - mode) / spread_x) ** 2, 1)

        log_ratio = log_target(proposal) - log_target(current) - log_q(proposal) + log_q(current)
        log_ratio = jnp.where(jnp.isnan(log_ratio), -jnp.inf, log_ratio)
        uniform = jax.random.uniform(key_u, (n_groups,), dtype=dtype)
        accept = focal & (jnp.log(uniform) < log_ratio)
        group_sd = group_sd.at[:, k].set(jnp.where(accept, jnp.exp(-proposal), group_sd[:, k]))
        sd_accepted = sd_accepted + jnp.sum(accept.astype(dtype))
    sd_rate = (
        sd_accepted / ((n_groups - 1) * n_factors) if n_groups > 1 else jnp.zeros((), dtype=dtype)
    )

    # Correlations of every group from the standardized scatter.
    standardized = residual / group_sd[data.group]
    scatter = jnp.einsum("ig,ik,il->gkl", member, standardized, standardized)
    keys = jnp.stack(
        [key_correlation] + [jax.random.fold_in(key_correlation, g) for g in range(1, n_groups)]
    )
    correlation, correlation_accept = jax.vmap(
        lambda k, c, sc, n, f: _correlation_step(
            k, c, sc, n, concentration, newton_steps, jacobian, f
        )
    )(keys, state.correlation, scatter, size, focal)
    new = state._replace(group_mean=group_mean, group_sd=group_sd, correlation=correlation)
    return new, sd_rate, jnp.mean(correlation_accept)


def _population_factors(key: Array, state: State, data: Data, prior: Prior) -> tuple[State, Array]:
    r"""Draw the population parameters of item 13 per factor (orthogonal factors; DESIGN.md §43.16).

    Given the population parameters the factors are independent, so each factor's focal means
    and SDs are drawn by :func:`_draw_population` on that factor's coordinates.
    """
    assert state.group_mean is not None and state.group_sd is not None
    means, sds, rates = [], [], []
    for k in range(state.theta.shape[1]):
        view = state._replace(
            theta=state.theta[:, k],
            group_mean=state.group_mean[:, k],
            group_sd=state.group_sd[:, k],
        )
        new, rate = _draw_population(_key_for(key, k), view, data, prior)
        assert new.group_mean is not None and new.group_sd is not None
        means.append(new.group_mean)
        sds.append(new.group_sd)
        rates.append(rate)
    new_state = state._replace(group_mean=jnp.stack(means, 1), group_sd=jnp.stack(sds, 1))
    return new_state, jnp.mean(jnp.stack(rates))


def _location_move_factors(
    key: Array, state: State, data: Data, prior: Prior, count_thresholds: bool = True
) -> State:
    r"""Exact draw along :math:`T_{\boldsymbol\mu}` with several factors (DESIGN.md §43.16).

    :math:`\boldsymbol\theta_i\mapsto\boldsymbol\theta_i-\boldsymbol\mu`,
    :math:`d_{jk}\mapsto d_{jk}+\mathbf a_j^\top\boldsymbol\mu`, and
    :math:`\boldsymbol\mu_g\mapsto\boldsymbol\mu_g-\boldsymbol\mu` with groups;
    :math:`\pi(\boldsymbol\mu)` is normal with precision
    :math:`n_1\boldsymbol\Phi^{-1}+\sum_jn_j\mathbf a_j\mathbf a_j^\top/\sigma_d^2+(G-1)\mathbf I/
    s_\mu^2` and linear term :math:`\boldsymbol\Phi^{-1}\sum_{i\in1}\boldsymbol\theta_i-
    \sum_j\mathbf a_j\sum_k(d_{jk}-\mu_d)/\sigma_d^2+\sum_{g\ge2}(\boldsymbol\mu_g-m_\mu)/s_\mu^2`.
    """
    a = state.a
    n_factors = a.shape[1]
    dtype = a.dtype
    lam_d = 1.0 / prior.intercept_sd**2
    if state.d.ndim == 1:
        counts = jnp.ones(a.shape[0], dtype=dtype)
        deviation = state.d - prior.intercept_mean
        threshold_mask = None
    else:
        assert data.threshold_mask is not None
        threshold_mask = data.threshold_mask
        if not count_thresholds:
            threshold_mask = threshold_mask * (jnp.arange(threshold_mask.shape[1]) == 0)[None, :]
        counts = jnp.sum(threshold_mask, axis=1)
        deviation = jnp.sum(threshold_mask * (state.d - prior.intercept_mean), axis=1)
    precision = lam_d * (a.T * counts[None, :]) @ a
    linear = -lam_d * (a.T @ deviation)
    grouped = state.group_mean is not None and data.group is not None
    if grouped:
        assert state.group_mean is not None and data.group is not None
        assert data.group_size is not None
        assert prior.group_mean_mean is not None and prior.group_mean_sd is not None
        n_groups = state.group_mean.shape[0]
        focal = (jnp.arange(n_groups) > 0)[:, None]
        lam_mu = 1.0 / prior.group_mean_sd**2
        reference = (data.group == 0)[:, None]
        n_reference = data.group_size[0]
        theta_sum = jnp.sum(jnp.where(reference, state.theta, 0.0), axis=0)
        precision = precision + (n_groups - 1) * lam_mu * jnp.eye(n_factors, dtype=dtype)
        linear = linear + lam_mu * jnp.sum(
            jnp.where(focal, state.group_mean - prior.group_mean_mean, 0.0), axis=0
        )
    else:
        n_reference = jnp.asarray(state.theta.shape[0], dtype=dtype)
        theta_sum = jnp.sum(state.theta, axis=0)
    if state.correlation is not None:
        inverse = jnp.linalg.inv(state.correlation)
        precision = precision + n_reference * inverse
        linear = linear + inverse @ theta_sum
    else:
        precision = precision + n_reference * jnp.eye(n_factors, dtype=dtype)
        linear = linear + theta_sum
    chol = jnp.linalg.cholesky(precision)
    mean = jax.scipy.linalg.cho_solve((chol, True), linear)
    noise = jax.random.normal(key, (n_factors,), dtype=dtype)
    mu = mean + jax.scipy.linalg.solve_triangular(chol.T, noise, lower=False)
    shift = a @ mu
    d = state.d + shift if threshold_mask is None else state.d + threshold_mask * shift[:, None]
    new = state._replace(theta=state.theta - mu[None, :], d=d)
    if grouped:
        assert state.group_mean is not None
        focal = (jnp.arange(state.group_mean.shape[0]) > 0)[:, None]
        new = new._replace(group_mean=jnp.where(focal, state.group_mean - mu[None, :], 0.0))
    return new


def _scale_move_factor(
    key: Array,
    state: State,
    data: Data,
    prior: Prior,
    factor: int,
    shape_offset: float,
    cross_term: bool,
) -> tuple[State, Array]:
    r"""Scale move of one factor with :math:`\boldsymbol\Phi` fixed (DESIGN.md §43.16).

    :math:`\theta_{ik}\mapsto\theta_{ik}/s`, :math:`a_{jk}\mapsto a_{jk}s`.

    In :math:`v=-\log s`, :math:`\log\pi(v)=(N-J_k)v-\tfrac12A_ke^{2v}-B_ke^v+\sum_j\log
    \pi_a(a_{jk}e^{-v})`. Orthogonal factors (and one factor): :math:`B_k=0` and the exact
    proposal :math:`s^{-2}\sim\mathrm{Gamma}((N-J_k)/2,A_k/2)` of :func:`_scale_move` (with groups
    the reference persons pin the scale and the focal groups' :math:`\mu_{gk}`,
    :math:`\sigma_{gk}` move along). Correlated factors: the Laplace proposal in :math:`v` of the
    first three terms. ``cross_term=False`` (test only) uses the orthogonal move for correlated
    factors. Independence Metropolis from the identity in both cases.
    """
    assert data.slope_mask is not None
    k = factor
    dtype = state.theta.dtype
    free = data.slope_mask[:, k]
    n_free = jnp.sum(free)
    theta_k = state.theta[:, k]
    a_k = state.a[:, k]
    key_g, key_u = jax.random.split(key)

    def log_slope_prior(slopes: Array) -> Array:
        return -0.5 * jnp.sum(free * ((slopes - prior.slope_mean) / prior.slope_sd) ** 2)

    grouped = state.group_mean is not None and data.group is not None
    correlated = state.correlation is not None and cross_term
    if correlated:
        assert state.correlation is not None
        inverse = jnp.linalg.inv(state.correlation)
        if grouped:
            # Several groups (DESIGN.md §43.19): the reference persons pin the scale, and the
            # focal groups' persons, means and SDs add n_1 + 2(G - 1) - J_k to the count.
            assert data.group is not None and data.group_size is not None
            assert state.group_mean is not None
            reference_theta = jnp.where((data.group == 0)[:, None], state.theta, 0.0)
            reference_k = reference_theta[:, k]
            quad = inverse[k, k] * jnp.sum(reference_k**2)
            others = reference_theta @ inverse[:, k] - inverse[k, k] * reference_k
            cross = jnp.sum(reference_k * others)
            count = (
                data.group_size[0]
                + 2.0 * (state.group_mean.shape[0] - 1)
                - n_free
                + 2.0 * shape_offset
            )
        else:
            quad = inverse[k, k] * jnp.sum(theta_k**2)
            others = state.theta @ inverse[:, k] - inverse[k, k] * theta_k
            cross = jnp.sum(theta_k * others)
            count = state.theta.shape[0] - n_free + 2.0 * shape_offset
        root = jnp.sqrt(cross**2 + 4.0 * quad * count)
        mode = jnp.log((root - cross) / (2.0 * quad))
        sd = 1.0 / jnp.sqrt(jnp.exp(mode) * root)
        v = mode + sd * jax.random.normal(key_g, dtype=dtype)

        def log_target(v: Array) -> Array:
            value: Array = count * v - 0.5 * quad * jnp.exp(2.0 * v) - cross * jnp.exp(v)
            return value

        def log_q(v: Array) -> Array:
            return -0.5 * ((v - mode) / sd) ** 2

        zero = jnp.zeros((), dtype=dtype)
        s = jnp.exp(-v)
        log_ratio = (
            (log_target(v) - log_target(zero) - log_q(v) + log_q(zero))
            + log_slope_prior(a_k * s)
            - log_slope_prior(a_k)
        )
    else:
        shape: Array
        if grouped:
            assert data.group is not None and data.group_size is not None
            assert state.group_mean is not None
            n_groups = state.group_mean.shape[0]
            reference = data.group == 0
            shape = 0.5 * (data.group_size[0] + 2.0 * (n_groups - 1) - n_free) + shape_offset
            rate = 0.5 * jnp.sum(jnp.where(reference, theta_k**2, 0.0))
        else:
            shape = 0.5 * (state.theta.shape[0] - n_free) + shape_offset
            rate = 0.5 * jnp.sum(theta_k**2)
        precision_ratio = jax.random.gamma(key_g, shape, dtype=dtype) / rate
        s = 1.0 / jnp.sqrt(precision_ratio)
        log_ratio = log_slope_prior(a_k * s) - log_slope_prior(a_k)
    moved = state._replace(
        theta=state.theta.at[:, k].set(theta_k / s), a=state.a.at[:, k].set(a_k * s)
    )
    if grouped:
        assert state.group_mean is not None and state.group_sd is not None
        assert prior.group_mean_mean is not None and prior.group_mean_sd is not None
        assert prior.group_sd_mean is not None and prior.group_sd_sd is not None
        focal = jnp.arange(state.group_mean.shape[0]) > 0
        mean_k, sd_k = state.group_mean[:, k], state.group_sd[:, k]
        mean_mean, mean_sd = prior.group_mean_mean, prior.group_mean_sd
        sd_mean, sd_sd = prior.group_sd_mean, prior.group_sd_sd

        def log_population_prior(mean: Array, sd: Array) -> Array:
            z_mean = (mean - mean_mean) / mean_sd
            z_sd = (sd - sd_mean) / sd_sd
            return -0.5 * jnp.sum(jnp.where(focal, z_mean**2 + z_sd**2, 0.0))

        log_ratio = (
            log_ratio
            + log_population_prior(mean_k / s, sd_k / s)
            - log_population_prior(mean_k, sd_k)
        )
        moved = moved._replace(
            group_mean=state.group_mean.at[:, k].set(jnp.where(focal, mean_k / s, 0.0)),
            group_sd=state.group_sd.at[:, k].set(jnp.where(focal, sd_k / s, 1.0)),
        )
    accept = jnp.log(jax.random.uniform(key_u, dtype=log_ratio.dtype)) < log_ratio
    new = jax.tree.map(lambda m, c: jnp.where(accept, m, c), moved, state)
    return new, accept.astype(dtype)


def _three_pl_item_log_posterior_factors(
    b: Array,
    theta: Array,
    y: Array,
    observed: Array,
    slope_mask: Array,
    prior: Prior,
    logistic: bool,
    jacobian: bool = True,
) -> Array:
    r"""Log posterior of one 3PL item, several factors, in :math:`(\mathbf a,d,\lambda)` (§43.18).

    :func:`_three_pl_item_log_posterior` with :math:`\eta_i=(\mathbf q\odot\mathbf a)^\top
    \boldsymbol\theta_i+d`: the 3PL log-likelihood given :math:`\boldsymbol\theta` with :math:`W`
    and the augmentation integrated out, the normal priors of the free slopes and :math:`d`, and
    :math:`\alpha_g\log g+\beta_g\log(1-g)` (the Beta prior with the logit's Jacobian;
    ``jacobian=False``, test only, drops the Jacobian). Fixed slopes (:math:`q_k=0`) do not enter,
    so their gradient and Hessian entries are 0.
    """
    assert prior.guessing_alpha is not None and prior.guessing_beta is not None
    n_factors = theta.shape[1]
    slopes = b[:n_factors]
    d, lam = b[n_factors], b[n_factors + 1]
    eta = theta @ (slope_mask * slopes) + d
    log_f = jax.nn.log_sigmoid(eta) if logistic else log_ndtr(eta)
    log_not_f = jax.nn.log_sigmoid(-eta) if logistic else log_ndtr(-eta)
    log_g = jax.nn.log_sigmoid(lam)
    log_not_g = jax.nn.log_sigmoid(-lam)
    right = jnp.logaddexp(log_g, log_not_g + log_f)
    wrong = log_not_g + log_not_f
    loglik = jnp.sum(jnp.where(observed, jnp.where(y > 0.5, right, wrong), 0.0))
    lam_a = 1.0 / prior.slope_sd**2
    lam_d = 1.0 / prior.intercept_sd**2
    shape_shift = 0.0 if jacobian else 1.0
    return (
        loglik
        - 0.5 * lam_a * jnp.sum(slope_mask * (slopes - prior.slope_mean) ** 2)
        - 0.5 * lam_d * (d - prior.intercept_mean) ** 2
        + (prior.guessing_alpha - shape_shift) * log_g
        + (prior.guessing_beta - shape_shift) * log_not_g
    )


def _joint_guessing_items_factors(
    key: Array,
    state: State,
    data: Data,
    prior: Prior,
    newton_steps: int,
    logistic: bool,
    jacobian: bool = True,
    all_slopes: bool = True,
) -> tuple[State, Array]:
    r"""Joint step on :math:`(\mathbf a_j,d_j,\mathrm{logit}\,g_j)` with several factors (§43.18).

    Independence Metropolis (van Dyk & Park, 2008) on
    :math:`p(\mathbf a_j,d_j,g_j\mid\boldsymbol\theta,\mathbf y)` with :math:`W` and the
    augmentation integrated out, as :func:`_joint_guessing_items`, in :math:`K+2` coordinates. Fixed
    slopes are padded coordinates: the Hessian gets :math:`-1` on their diagonal and no coupling,
    so the eigenvalue floor :math:`10^{-2}` of the negative Hessian acts on the free block only;
    the start, the Newton steps and the proposal noise are masked, so fixed slopes stay 0 and
    cancel in the ratio. Proposals with a free slope :math:`\le0` are rejected
    (``all_slopes=False``, test only, checks the first slope only, as the one-factor step). With
    one factor this is :func:`_joint_guessing_items`. Returns the new state and the mean acceptance.
    """
    assert state.g is not None and prior.guessing_alpha is not None
    assert prior.guessing_beta is not None and data.slope_mask is not None
    theta = state.theta
    dtype = theta.dtype
    observed = data.mask > 0.0
    q = data.slope_mask
    n_items, n_factors = q.shape
    ones = jnp.ones((n_items, 2), dtype=q.dtype)
    b_mask = jnp.concatenate([q, ones], axis=1)

    def log_post(b: Array, y_j: Array, observed_j: Array, q_j: Array) -> Array:
        return _three_pl_item_log_posterior_factors(
            b, theta, y_j, observed_j, q_j, prior, logistic, jacobian
        )

    axes = (0, 1, 1, 0)
    value = jax.vmap(log_post, in_axes=axes)
    grad = jax.vmap(jax.grad(log_post), in_axes=axes)
    hessian = jax.vmap(jax.hessian(log_post), in_axes=axes)

    def floored_precision(b: Array) -> Array:
        h = _masked_hessian(hessian(b, data.y, observed, q), b_mask)
        h = 0.5 * (h + jnp.swapaxes(h, -1, -2))
        eigval, eigvec = jnp.linalg.eigh(-h)
        floored = jnp.maximum(eigval, 1e-2)
        precision: Array = jnp.einsum("jab,jb,jcb->jac", eigvec, floored, eigvec)
        return precision

    def newton(_step: Array, b: Array) -> Array:
        gradient = b_mask * grad(b, data.y, observed, q)
        step: Array = jnp.linalg.solve(floored_precision(b), gradient[..., None])[..., 0]
        norm = jnp.linalg.norm(step, axis=-1, keepdims=True)
        moved: Array = b + b_mask * step * jnp.minimum(1.0, 1.0 / jnp.maximum(norm, 1e-300))
        return moved

    with_guess = jnp.mean(data.y * data.mask, axis=0) / jnp.maximum(
        jnp.mean(data.mask, axis=0), 1e-12
    )
    start_g = prior.guessing_alpha / (prior.guessing_alpha + prior.guessing_beta)
    p = jnp.clip((with_guess - start_g) / (1.0 - start_g), 0.02, 0.98)
    start = jnp.concatenate(
        [
            (q * prior.slope_mean).astype(dtype),
            (jnp.sqrt(2.0) * ndtri(p))[:, None],
            jnp.broadcast_to(jnp.log(start_g / (1.0 - start_g)), (n_items, 1)).astype(dtype),
        ],
        axis=-1,
    )
    mode = jax.lax.fori_loop(0, newton_steps, newton, start)
    precision = floored_precision(mode)
    chol = jnp.linalg.cholesky(jnp.linalg.inv(precision))
    key_p, key_u = jax.random.split(key)
    noise = b_mask * jax.random.normal(key_p, mode.shape, dtype=dtype)
    proposal = b_mask * (mode + jnp.einsum("jkl,jl->jk", chol, noise))

    def log_q(b: Array) -> Array:
        r = b - mode
        return -0.5 * jnp.einsum("jk,jkl,jl->j", r, precision, r)

    current = jnp.concatenate(
        [state.a, state.d[:, None], (jnp.log(state.g) - jnp.log1p(-state.g))[:, None]], axis=-1
    )
    log_ratio = (
        value(proposal, data.y, observed, q)
        - value(current, data.y, observed, q)
        - log_q(proposal)
        + log_q(current)
    )
    if all_slopes:
        positive = jnp.all(jnp.where(q > 0.0, proposal[:, :n_factors] > 0.0, True), axis=1)
    else:
        positive = proposal[:, 0] > 0.0
    log_ratio = jnp.where(positive, log_ratio, -jnp.inf)
    log_ratio = jnp.where(jnp.isnan(log_ratio), -jnp.inf, log_ratio)
    accept = jnp.log(jax.random.uniform(key_u, (n_items,), dtype=dtype)) < log_ratio
    new = jnp.where(accept[:, None], proposal, current)
    return (
        state._replace(
            a=new[:, :n_factors],
            d=new[:, n_factors],
            g=jax.nn.sigmoid(new[:, n_factors + 1]),
        ),
        jnp.mean(accept.astype(dtype)),
    )


def _sweep_factors(
    key: Array, state: State, data: Data, prior: Prior, moves: Moves
) -> tuple[State, Array]:
    r"""One sweep with several factors (DESIGN.md §43.16).

    The augmentation (Albert's :math:`Z`, Pólya–Gamma :math:`\omega`, or the graded model's
    two-sided :math:`Z`), the persons from their multivariate normal, the items (collapsed or
    augmented), the correlation matrix (correlated factors), the population step per factor
    (orthogonal factors with groups) or :func:`_population_correlated` (correlated factors with
    groups, DESIGN.md §43.19; the moves then see the reference group's correlation), then the
    location move and one scale move per factor. The
    random streams follow :func:`sweep`, so with one factor the draws are those of the one-factor
    sweep. With guessing (``state.g`` set; DESIGN.md §43.18) the indicators :math:`W` replace
    :math:`y` in those steps, and :math:`g\mid W` and the joint step of
    :func:`_joint_guessing_items_factors` follow the items, as in the one-factor 3PL. Returns the
    new state and the acceptance ``[scale moves (mean over factors), item step, group SD step,
    correlation step]``.
    """
    if data.slope_mask is None or state.theta.ndim != 2 or state.a.ndim != 2:
        raise SpecificationError("several factors need data.slope_mask and 2-D theta and slopes")
    if moves.interweave or moves.common_slope:
        raise SpecificationError(
            "several factors are not available with interweave or common_slope"
        )
    grouped = state.group_mean is not None
    if grouped and state.correlation is not None and state.correlation.ndim != 3:
        raise SpecificationError(
            "several groups need orthogonal factors (correlation None) or one correlation "
            "matrix per group, shape (G, K, K)"
        )
    if not grouped and state.correlation is not None and state.correlation.ndim != 2:
        raise SpecificationError("one group needs one correlation matrix, shape (K, K)")
    if state.correlation is not None and prior.correlation_concentration is None:
        raise SpecificationError("correlated factors need prior.correlation_concentration")
    if moves.unconstrained_slopes and (grouped or state.correlation is not None):
        raise SpecificationError(
            "unconstrained slopes (exploratory model) need orthogonal factors and one group"
        )
    if moves.graded:
        if data.threshold_mask is None or state.d.ndim != 2:
            raise SpecificationError(
                "the graded model needs data.threshold_mask and 2-D thresholds"
            )
        if moves.logistic:
            raise SpecificationError("the graded model is probit only")
    key_z, key_t, key_i, key_l, key_s = jax.random.split(key, 5)
    zero = jnp.zeros((), dtype=state.theta.dtype)
    guessing = state.g is not None
    full_data = data
    if moves.graded:
        upper_d, lower_d = _category_bounds(state.d, data, jnp.inf)
        mean = state.theta @ state.a.T
        z = mean + std_normal_between(key_z, -upper_d - mean, -lower_d - mean)
        theta = _draw_theta_factors(key_t, jnp.ones_like(z), z, state, data, intercept=False)
        moved = state._replace(theta=theta)
        if moves.collapsed_items:
            state, item_accept = _collapsed_graded_items_factors(
                key_i,
                moved,
                data,
                prior,
                moves.newton_steps,
                moves.threshold_proposal_ratio,
                moves.unconstrained_slopes,
                moves.defensive_items,
            )
        else:
            key_a, key_d = jax.random.split(key_i)
            a = _draw_slopes_graded_factors(
                key_a, z, theta, state.a, data, prior, moves.unconstrained_slopes
            )
            d = _draw_thresholds_graded(key_d, z, state.d, data, prior)
            state, item_accept = moved._replace(a=a, d=d), zero
    else:
        eta = _linear_predictor_factors(state)
        if guessing:
            # 3PL (§43.18): the steps of §43.16 run on the indicators W in place of y; fold_in
            # keeps the random streams of the other models unchanged, as in sweep (§43.15).
            assert state.g is not None
            eta_w = eta
            if not moves.guessing_all_factors:
                eta_w = state.theta[:, :1] * state.a[None, :, 0] + state.d[None, :]
            indicators = _draw_indicators(jax.random.fold_in(key_z, 1), state, data, moves, eta_w)
            data = data._replace(y=indicators)
        if moves.logistic:
            w = polya_gamma(key_z, eta)
            wu = data.y - 0.5
        else:
            sign = 2.0 * data.y - 1.0
            z = eta + sign * std_normal_above(key_z, -sign * eta)
            w, wu = jnp.ones_like(z), z
        theta = _draw_theta_factors(key_t, w, wu, state, data)
        moved = state._replace(theta=theta)
        if moves.collapsed_items:
            state, item_accept = _collapsed_items_factors(
                key_i,
                moved,
                data,
                prior,
                moves.newton_steps,
                moves.logistic,
                moves.unconstrained_slopes,
                moves.defensive_items,
            )
        else:
            a, d = _draw_items_factors(
                key_i, w, wu, theta, state.a, data, prior, moves.unconstrained_slopes
            )
            state, item_accept = moved._replace(a=a, d=d), zero
    if guessing:
        state = state._replace(
            g=_draw_guessing(jax.random.fold_in(key_z, 2), data.y, full_data, prior)
        )
        if moves.joint_guessing:
            # W is stale from here on; it is redrawn at the start of the next sweep.
            state, item_accept = _joint_guessing_items_factors(
                jax.random.fold_in(key_z, 3),
                state,
                full_data,
                prior,
                moves.newton_steps,
                moves.logistic,
                moves.guessing_jacobian,
                moves.joint_guessing_all_slopes,
            )
        if moves.marginal_theta and state.theta.shape[-1] == 1:
            # One factor: the marginal person step of the one-factor 3PL (§43.22), with the same
            # key, so the draws equal those of the sweep without factors.
            state = _marginal_theta_one_factor(
                jax.random.fold_in(key_z, 4), state, full_data, moves
            )
        data = full_data
    correlation_accept = zero
    population_accept = zero
    group_correlation = None
    if grouped and state.correlation is not None:
        state, population_accept, correlation_accept = _population_correlated(
            jax.random.fold_in(key_t, 1),
            jax.random.fold_in(key_t, 2),
            state,
            data,
            prior,
            moves.newton_steps,
            moves.correlation_jacobian,
            moves.population_cross_term,
        )
        # The moves see the reference group's correlation (DESIGN.md §43.19).
        group_correlation = state.correlation
        assert group_correlation is not None
        state = state._replace(correlation=group_correlation[0])
    else:
        if state.correlation is not None:
            state, correlation_accept = _draw_correlation(
                jax.random.fold_in(key_t, 2),
                state,
                prior,
                moves.newton_steps,
                moves.correlation_jacobian,
            )
        if grouped:
            state, population_accept = _population_factors(
                jax.random.fold_in(key_t, 1), state, data, prior
            )
    if moves.location:
        if grouped and not moves.move_group_means:
            raise SpecificationError("move_group_means=False is not available with factors")
        state = _location_move_factors(key_l, state, data, prior, moves.count_thresholds)
    scale_accept = zero
    if moves.scale:
        rates = []
        for k in range(state.theta.shape[1]):
            state, rate = _scale_move_factor(
                _key_for(key_s, k),
                state,
                data,
                prior,
                k,
                moves.scale_shape_offset,
                moves.scale_cross_term,
            )
            rates.append(rate)
        scale_accept = jnp.mean(jnp.stack(rates))
    if group_correlation is not None:
        state = state._replace(correlation=group_correlation)
    return state, jnp.stack([scale_accept, item_accept, population_accept, correlation_accept])


class ChainOutput(NamedTuple):
    r"""Output of :func:`run_chains`, each with a leading chain axis.

    ``acceptance`` has the three rates of :func:`sweep`; ``group_mean`` and ``group_sd`` are the
    population draws with several groups, ``None`` with one (with ``common_slope`` on the
    :math:`\theta` scale, :math:`\tau m_g` and :math:`\tau s_g`; DESIGN.md §43.21); ``g`` the
    3PL's lower asymptotes, ``None`` without guessing; ``correlation`` holds the draws of the
    factor correlation matrix (``None`` without correlated factors).
    """

    a: Array
    d: Array
    theta: Array | None
    theta_mean: Array
    theta_m2: Array
    acceptance: Array
    group_mean: Array | None = None
    group_sd: Array | None = None
    g: Array | None = None
    correlation: Array | None = None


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
    on_sweep: OnSweep = None,
) -> ChainOutput:
    key_warmup, key_draws = jax.random.split(key)

    def warmup_step(state: State, k: Array) -> tuple[State, None]:
        return sweep(k, state, data, prior, moves)[0], None

    state, _ = scan_reporting(
        warmup_step, init, jax.random.split(key_warmup, n_warmup), on_sweep=on_sweep, phase=0
    )
    zeros = jnp.zeros(init.theta.shape, dtype=init.theta.dtype)
    n_rates = jax.eval_shape(lambda: sweep(key_draws, init, data, prior, moves)[1]).shape

    def draw_step(
        carry: tuple[State, Array, Array, Array, Array], k: Array
    ) -> tuple[
        tuple[State, Array, Array, Array, Array],
        tuple[Array, Array, Array | None, Array | None, Array | None, Array | None, Array | None],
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
        # With a common slope the state holds z; the Rasch person parameter is a z (§43.11), and
        # with several groups the population parameters are reported on that scale too (§43.21).
        theta = state.theta * state.a[0] if moves.common_slope else state.theta
        group_mean, group_sd = state.group_mean, state.group_sd
        if moves.common_slope and group_mean is not None and group_sd is not None:
            group_mean, group_sd = group_mean * state.a[0], group_sd * state.a[0]
        delta = theta - mean
        mean = mean + delta / count
        m2 = m2 + delta * (theta - mean)
        out = (
            state.a,
            state.d,
            theta if store_theta else None,
            group_mean,
            group_sd,
            state.g,
            state.correlation,
        )
        return (state, accepted_total, mean, m2, count), out

    carry0 = (
        state,
        jnp.zeros(n_rates, dtype=zeros.dtype),
        zeros,
        zeros,
        jnp.zeros((), dtype=zeros.dtype),
    )
    (_, accepted_total, mean, m2, _), (a, d, theta, group_mean, group_sd, g, correlation) = (
        scan_reporting(
            draw_step, carry0, jax.random.split(key_draws, n_draws), on_sweep=on_sweep, phase=1
        )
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
        g=g,
        correlation=correlation,
    )


@partial(
    jax.jit,
    static_argnames=("n_warmup", "n_draws", "thin", "moves", "store_theta", "on_sweep"),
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
    store_theta: bool,
    on_sweep: OnSweep = None,
) -> ChainOutput:
    """Run independent chains, ``vmap``-ped over ``keys`` and the leading axis of ``inits``.

    ``on_sweep`` is ``None`` or the module-level ``_progress.gibbs_sweep`` (static: a per-call
    closure would be baked into the jit cache; DESIGN.md §33.3).
    """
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
