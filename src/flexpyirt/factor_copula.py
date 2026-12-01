r"""Factor copula item model (Nikoloulopoulos & Joe, 2015; DESIGN.md §40.8).

Items are independent given a latent variable :math:`V\sim U(0,1)`, and item :math:`j` is tied
to :math:`V` by a bivariate copula :math:`C_j(\cdot,\cdot;\delta_j)` instead of a logistic or
normal-ogive response function:

.. math::
    P(Y_j\le k\mid V=v)=C_{j|V}(a_{jk}\mid v;\delta_j)
    =\frac{\partial C_j(a_{jk},v;\delta_j)}{\partial v},

where :math:`a_{jk}=P(Y_j\le k)` are the marginal cumulative proportions of the categories. In
flexpyirt the latent variable is :math:`\theta=\Phi^{-1}(V)\sim N(0,1)` on the usual quadrature
grid and the thresholds are on the normal scale, :math:`\tau_{jk}=\Phi^{-1}(a_{j,k-1})`.

With the bivariate normal copula this is the normal-ogive graded model. The Frank copula has
no tail dependence; the Gumbel copula puts the dependence in the upper tail (high categories
and high :math:`\theta`) and the survival Gumbel copula in the lower tail.

The model is written against the public extension contract (:class:`~flexpyirt.items.ItemModel`,
:class:`~flexpyirt.items.ItemKernel`, DESIGN.md §20): the estimation core is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Literal, get_args

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.special import log_ndtr, ndtr
from scipy.special import ndtri

from flexpyirt.errors import SpecificationError
from flexpyirt.items import _log1mexp, register_item_model

__all__ = ["FactorCopula", "FactorCopulaKernel", "LinkCopula"]

LinkCopula = Literal["normal", "frank", "gumbel", "survival_gumbel"]
_LINKS: tuple[str, ...] = get_args(LinkCopula)

_BOUNDS: dict[str, tuple[float, float]] = {
    "normal": (-0.999, 0.999),
    "frank": (1e-4, 50.0),
    "gumbel": (1.0, 50.0),
    "survival_gumbel": (1.0, 50.0),
}
_TINY = 1e-300


def _normal_conditional(tau: Array, theta: Array, rho: Array) -> tuple[Array, Array]:
    r""":math:`C_{1|2}(\Phi(\tau)\mid\Phi(\theta))=\Phi\big((\tau-\rho\theta)/\sqrt{1-\rho^2}\big)`."""
    z = (tau[None, :] - rho * theta[:, None]) / jnp.sqrt(1.0 - rho * rho)
    return log_ndtr(z), log_ndtr(-z)


def _frank_conditional(tau: Array, theta: Array, delta: Array) -> tuple[Array, Array]:
    r"""Conditional distribution of the Frank copula (Frank, 1979), :math:`\delta>0`.

    With :math:`e_x=e^{-\delta x}-1` and :math:`g_x=e^{-\delta x}-e^{-\delta}`,

    .. math::
        C_{1|2}(u\mid v)=\frac{e^{-\delta v}e_u}{D},\qquad
        1-C_{1|2}(u\mid v)=\frac{-g_u}{D},\qquad
        D=e_1e^{-\delta}+e_1g_v+g_ue_v,

    where every term of :math:`D` is negative, so nothing cancels (the textbook denominator
    :math:`e_1+e_ue_v` does for arguments near 1).
    """
    u, u_bar = ndtr(tau)[None, :], ndtr(-tau)[None, :]
    v, v_bar = ndtr(theta)[:, None], ndtr(-theta)[:, None]
    e_1 = jnp.expm1(-delta)
    e_u = jnp.expm1(-delta * u)
    e_v = jnp.expm1(-delta * v)
    g_u = jnp.exp(-delta) * jnp.expm1(delta * u_bar)
    g_v = jnp.exp(-delta) * jnp.expm1(delta * v_bar)
    log_den = jnp.log(-(e_1 * jnp.exp(-delta) + e_1 * g_v + g_u * e_v))
    log_lower = -delta * v + jnp.log(jnp.maximum(-e_u, _TINY)) - log_den
    log_upper = jnp.log(jnp.maximum(g_u, _TINY)) - log_den
    return log_lower, log_upper


def _gumbel_log_conditional(log_u: Array, log_v: Array, delta: Array) -> Array:
    r""":math:`\log C_{1|2}(u\mid v)` of the Gumbel copula (Joe, 2014, §4.8), :math:`\delta\ge1`.

    With :math:`x=-\log u`, :math:`y=-\log v` and :math:`t=\log\big(1+(x/y)^\delta\big)`,

    .. math::
        \log C_{1|2}(u\mid v)=-y\,\mathrm{expm1}(t/\delta)-\Big(1-\frac1\delta\Big)t.

    Both terms are non-positive, so nothing cancels: the value keeps its relative accuracy when
    the conditional probability is close to 1, and its complement (:func:`_log1mexp`) is then
    accurate too. The textbook form
    :math:`-(x^\delta+y^\delta)^{1/\delta}+(1/\delta-1)\log(x^\delta+y^\delta)
    +(\delta-1)\log y+y` is the same number but loses every probability below about
    :math:`10^{-10}` to rounding.
    """
    log_x = jnp.log(jnp.maximum(-log_u, _TINY))
    y = jnp.maximum(-log_v, _TINY)
    t = jnp.logaddexp(0.0, delta * (log_x - jnp.log(y)))
    out: Array = -y * jnp.expm1(t / delta) - (1.0 - 1.0 / delta) * t
    # The conditional probability rounds to 1 only when it is within about 1e-300 of it.
    return jnp.minimum(out, -_TINY)


def _gumbel_conditional(tau: Array, theta: Array, delta: Array) -> tuple[Array, Array]:
    """Gumbel copula: the lower part directly, the upper part as its complement."""
    log_lower = _gumbel_log_conditional(log_ndtr(tau)[None, :], log_ndtr(theta)[:, None], delta)
    return log_lower, _log1mexp(log_lower)


def _survival_gumbel_conditional(tau: Array, theta: Array, delta: Array) -> tuple[Array, Array]:
    r"""Survival Gumbel copula: :math:`C_{1|2}(u\mid v)=1-C^{G}_{1|2}(1-u\mid1-v)`."""
    log_upper = _gumbel_log_conditional(log_ndtr(-tau)[None, :], log_ndtr(-theta)[:, None], delta)
    return _log1mexp(log_upper), log_upper


_CONDITIONALS = {
    "normal": _normal_conditional,
    "frank": _frank_conditional,
    "gumbel": _gumbel_conditional,
    "survival_gumbel": _survival_gumbel_conditional,
}


def _check(n_categories: int, link: str) -> None:
    if n_categories < 2:
        raise SpecificationError(f"FactorCopula needs at least 2 categories, got {n_categories}.")
    if link not in _LINKS:
        raise SpecificationError(f"Unknown link {link!r}; use one of {list(_LINKS)}.")


@dataclass(frozen=True)
class FactorCopulaKernel:
    r"""Category probabilities of an item linked to the latent variable by a copula.

    Parameters ``("delta", "tau1", ..., "tau{K-1}")`` with :math:`\tau_1<\dots<\tau_{K-1}`:

    .. math::
        P(Y\le k\mid\theta)=C_{1|2}\big(\Phi(\tau_{k+1})\mid\Phi(\theta);\delta\big),
        \qquad k=0,\dots,K-2

    (Nikoloulopoulos & Joe, 2015), and :math:`P(Y=k\mid\theta)` by differences. Disordered
    thresholds give NaN, which the M-step line search rejects. ``delta`` takes the place of the
    slope in the kernel contract (DESIGN.md §20).
    """

    n_categories: int
    link: LinkCopula = "normal"
    n_factors: int = 1

    def __post_init__(self) -> None:
        """Validate the number of categories, the link and the number of factors."""
        _check(self.n_categories, self.link)
        if self.n_factors != 1:
            raise SpecificationError(
                f"FactorCopula items support one factor, got {self.n_factors} (DESIGN.md §40.8)."
            )

    def with_factors(self, n_factors: int) -> FactorCopulaKernel:
        """Return the kernel for ``n_factors`` dimensions (only 1 is supported)."""
        return FactorCopulaKernel(self.n_categories, self.link, n_factors)

    @property
    def param_names(self) -> tuple[str, ...]:
        """``("delta", "tau1", ..., "tau{K-1}")``."""
        return ("delta", *(f"tau{k}" for k in range(1, self.n_categories)))

    @property
    def slope_params(self) -> tuple[str, ...]:
        """``("delta",)``: the dependence parameter is the item's link to the factor."""
        return ("delta",)

    @property
    def intercept_params(self) -> tuple[str, ...]:
        """``("tau1", ..., "tau{K-1}")``."""
        return self.param_names[1:]

    def log_prob(self, theta: Array, params: Array) -> Array:
        """Return ``(Q, n_categories)`` category log-probabilities."""
        log_lower, log_upper = _CONDITIONALS[self.link](params[1:], theta[:, 0], params[0])
        # Middle categories: the difference of the smaller pair of tails. With ordered
        # thresholds two neighbouring tails can still round to the same value at an extreme
        # node (the category is then practically impossible): the gap is floored.
        gap_lower = jnp.minimum(log_lower[:, :-1] - log_lower[:, 1:], -_TINY)
        gap_upper = jnp.minimum(log_upper[:, 1:] - log_upper[:, :-1], -_TINY)
        from_lower = log_lower[:, 1:] + _log1mexp(gap_lower)
        from_upper = log_upper[:, :-1] + _log1mexp(gap_upper)
        middle = jnp.where(log_lower[:, 1:] < jnp.log(0.5), from_lower, from_upper)
        out = jnp.concatenate([log_lower[:, :1], middle, log_upper[:, -1:]], axis=1)
        ordered = jnp.all(params[2:] > params[1:-1])
        return jnp.where(ordered, out, jnp.nan)


@register_item_model
@dataclass(frozen=True)
class FactorCopula:
    r"""Factor copula item model with ``n_categories`` ordered categories ``0..K-1``.

    :math:`P(Y\le k\mid\theta)=C_{1|2}(\Phi(\tau_{k+1})\mid\Phi(\theta);\delta)` with
    :math:`\theta\sim N(0,1)` (Nikoloulopoulos & Joe, 2015). The thresholds :math:`\tau_k` are
    the normal quantiles of the marginal cumulative proportions; ``delta`` is the dependence
    parameter of the linking copula:

    - ``"normal"``: ``delta`` is a correlation in (-1, 1); symmetric dependence (the normal-ogive
      graded model).
    - ``"frank"``: ``delta`` in (0, 50]; symmetric, no tail dependence.
    - ``"gumbel"``: ``delta`` in [1, 50], 1 is independence; dependence in the upper tail.
    - ``"survival_gumbel"``: ``delta`` in [1, 50], 1 is independence; dependence in the lower tail.

    All links but ``"normal"`` model positive dependence only: recode reverse-keyed items
    (an item that goes against the factor ends at the lower bound of ``delta``, which is
    independence). ``delta`` takes the slope's place in the library, so the boundary warning of
    ``fit()`` for slopes beyond 20 also fires for a Frank ``delta`` above 20 (Kendall's tau
    about 0.82), which is a strong but valid dependence.
    The R package FactorCopula (``mle1factor``) fits the same model with the thresholds fixed at
    the sample proportions; fix the ``tau`` rows in the parameter table to reproduce it.

    Parameters
    ----------
    n_categories : int
        Number of ordered response categories (at least 2).
    link : {"normal", "frank", "gumbel", "survival_gumbel"}, default "normal"
        Bivariate copula linking the item to the latent variable.
    """

    n_categories: int
    link: LinkCopula = "normal"
    name: ClassVar[str] = "FactorCopula"

    def __post_init__(self) -> None:
        """Validate the number of categories and the link."""
        _check(self.n_categories, self.link)

    @property
    def kernel(self) -> FactorCopulaKernel:
        """Kernel with this number of categories and link."""
        return FactorCopulaKernel(self.n_categories, self.link)

    def default_free(self) -> tuple[bool, ...]:
        """All parameters are free."""
        return (True,) * self.n_categories

    def start_values(self, item: np.ndarray, rest: np.ndarray) -> np.ndarray:
        r"""Return ``delta`` from the item–rest correlation and thresholds from the margins.

        :math:`\tau_k^{(0)}=\Phi^{-1}(\hat P(Y\le k-1))` (the marginal maximum likelihood
        estimate of the thresholds given the copula; Nikoloulopoulos & Joe, 2015).
        """
        r = 0.4
        if item.std() > 0 and rest.std() > 0:
            r = float(np.clip(np.corrcoef(item, rest)[0, 1], -0.9, 0.9))
        positive = max(r, 0.1)
        delta = {
            "normal": r if abs(r) >= 0.1 else 0.1,
            "frank": float(np.clip(8.0 * positive, 0.5, 20.0)),
            "gumbel": float(np.clip(1.0 / (1.0 - positive), 1.1, 10.0)),
            "survival_gumbel": float(np.clip(1.0 / (1.0 - positive), 1.1, 10.0)),
        }[self.link]
        cumulative = [float((item < k).mean()) for k in range(1, self.n_categories)]
        tau = [float(ndtri(np.clip(p, 0.005, 0.995))) for p in cumulative]
        for k in range(1, len(tau)):
            tau[k] = max(tau[k], tau[k - 1] + 0.05)
        return np.array([delta, *tau])

    def bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Bounds of ``delta`` by link; thresholds are unbounded (ordered by the line search)."""
        lower, upper = _BOUNDS[self.link]
        n = self.n_categories - 1
        return (lower, *(-np.inf,) * n), (upper, *(np.inf,) * n)


def conditional_cdf(link: LinkCopula, u: Array, v: Array, delta: Array) -> Array:
    r""":math:`C_{1|2}(u\mid v;\delta)` on the probability scale, for checks and plots.

    ``u`` and ``v`` are one-dimensional; returns ``(len(v), len(u))``.
    """
    log_lower, _ = _CONDITIONALS[link](
        jnp.asarray(ndtri(np.asarray(u))), jnp.asarray(ndtri(np.asarray(v))), delta
    )
    out: Array = jnp.exp(log_lower)
    return out
