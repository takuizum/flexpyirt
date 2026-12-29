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
from functools import partial
from typing import Any, ClassVar, Literal, NamedTuple, get_args

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.special import betainc, gammaln, log_ndtr, ndtri
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr as ndtr_np
from scipy.special import ndtri as ndtri_np
from scipy.special import stdtrit

from flexpyirt._precision import tiny_floor
from flexpyirt.errors import SpecificationError
from flexpyirt.items import _log1mexp, register_item_model

__all__ = ["FactorCopula", "FactorCopulaKernel", "LinkCopula"]

LinkCopula = Literal["normal", "t", "frank", "gumbel", "survival_gumbel"]
_LINKS: tuple[str, ...] = get_args(LinkCopula)

_BOUNDS: dict[str, tuple[float, float]] = {
    "normal": (-0.999, 0.999),
    "t": (-0.999, 0.999),
    "frank": (1e-4, 50.0),
    "gumbel": (1.0, 50.0),
    "survival_gumbel": (1.0, 50.0),
}


def _tiny(x: Array) -> Array:
    """Floor of ``x``'s dtype guarding a ``log``: ``1e-300`` in float64, else its smallest normal.

    A literal ``1e-300`` rounds to 0 in ``float32`` and would no longer guard (DESIGN.md §44).
    """
    return jnp.asarray(tiny_floor(jnp.result_type(x)), dtype=jnp.result_type(x))


class _Prob(NamedTuple):
    r"""A probability ``u`` as its log lower part, log upper part and normal quantile.

    ``z`` is :math:`\Phi^{-1}(u)`; ``None`` means "not known exactly" and is computed from the
    smaller tail on demand (:func:`_normal_quantile`). In the first stage of a model ``z`` is the
    threshold (or the node) itself, so nothing is lost to a round trip.
    """

    log_lower: Array
    log_upper: Array
    z: Array | None = None


def _normal_quantile(p: _Prob) -> Array:
    r""":math:`\Phi^{-1}(u)` from the smaller of the two tails (accurate near 0 and 1)."""
    if p.z is not None:
        return p.z
    lower = ndtri(jnp.exp(p.log_lower))
    upper = -ndtri(jnp.exp(p.log_upper))
    out: Array = jnp.where(p.log_lower < jnp.log(0.5), lower, upper)
    return out


def _from_normal_quantile(z: Array) -> _Prob:
    return _Prob(log_ndtr(z), log_ndtr(-z), z)


def _normal_conditional(u: _Prob, v: _Prob, rho: Array, nu: float) -> _Prob:
    r""":math:`C_{1|2}(u\mid v)=\Phi\big((\Phi^{-1}(u)-\rho\Phi^{-1}(v))/\sqrt{1-\rho^2}\big)`."""
    z = (_normal_quantile(u) - rho * _normal_quantile(v)) / jnp.sqrt(1.0 - rho * rho)
    return _from_normal_quantile(z)


@partial(jax.custom_jvp, nondiff_argnums=(1,))
def _t_quantile_of_normal(z: Array, nu: float) -> Array:
    r""":math:`t_\nu^{-1}(\Phi(z))` by SciPy ``stdtrit`` from the smaller tail (host callback)."""

    def host(values: np.ndarray) -> np.ndarray:
        lower = np.asarray(stdtrit(nu, ndtr_np(-np.abs(values))))
        return np.where(values > 0, -lower, lower).astype(values.dtype)

    shape = jax.ShapeDtypeStruct(z.shape, z.dtype)  # type: ignore[no-untyped-call]
    out: Array = jax.pure_callback(host, shape, z, vmap_method="broadcast_all")
    return out


def _log_t_density(y: Array, nu: float) -> Array:
    r""":math:`\log f_\nu(y)`, without overflow of :math:`y^2` for very large :math:`|y|`."""
    log_term = jnp.logaddexp(0.0, 2.0 * jnp.log(jnp.maximum(jnp.abs(y), _tiny(y))) - np.log(nu))
    const = gammaln((nu + 1.0) / 2.0) - gammaln(nu / 2.0) - 0.5 * np.log(nu * np.pi)
    out: Array = const - (nu + 1.0) / 2.0 * log_term
    return out


@_t_quantile_of_normal.defjvp
def _t_quantile_of_normal_jvp(nu: float, primals: tuple[Array], tangents: tuple[Array]) -> Any:
    (z,) = primals
    (z_dot,) = tangents
    y = _t_quantile_of_normal(z, nu)
    log_slope = -0.5 * z * z - 0.5 * np.log(2.0 * np.pi) - _log_t_density(y, nu)
    return y, jnp.exp(log_slope) * z_dot


@partial(jax.custom_jvp, nondiff_argnums=(1,))
def _log_t_cdf(z: Array, df: float) -> Array:
    r""":math:`\log T_{\mathrm{df}}(z)` from the incomplete beta function of the smaller tail."""
    tail = 0.5 * betainc(df / 2.0, 0.5, df / (df + z * z))
    out: Array = jnp.where(
        z < 0.0,
        jnp.log(jnp.maximum(tail, _tiny(tail))),
        jnp.log1p(-jnp.minimum(tail, 1.0 - np.finfo(np.dtype(jnp.result_type(tail))).epsneg)),
    )
    return out


@_log_t_cdf.defjvp
def _log_t_cdf_jvp(df: float, primals: tuple[Array], tangents: tuple[Array]) -> Any:
    (z,) = primals
    (z_dot,) = tangents
    out = _log_t_cdf(z, df)
    # d log T / dz = f / T (the density is the t density with df degrees of freedom).
    return out, jnp.exp(_log_t_density(z, df) - out) * z_dot


def _t_conditional(u: _Prob, v: _Prob, rho: Array, nu: float) -> _Prob:
    r"""Conditional distribution of the bivariate :math:`t_\nu` copula (Joe, 2014, §4.12).

    With :math:`x=t_\nu^{-1}(v)`, :math:`y=t_\nu^{-1}(u)`,

    .. math::
        C_{1|2}(u\mid v;\rho)=T_{\nu+1}\!\left(\frac{y-\rho x}
        {\sqrt{(\nu+x^2)(1-\rho^2)/(\nu+1)}}\right),

    and the upper part is :math:`T_{\nu+1}(-\cdot)`.
    """
    x = _t_quantile_of_normal(_normal_quantile(v), nu)
    y = _t_quantile_of_normal(_normal_quantile(u), nu)
    z = (y - rho * x) / jnp.sqrt((nu + x * x) * (1.0 - rho * rho) / (nu + 1.0))
    return _Prob(_log_t_cdf(z, nu + 1.0), _log_t_cdf(-z, nu + 1.0))


def _frank_conditional(u: _Prob, v: _Prob, delta: Array, nu: float) -> _Prob:
    r"""Conditional distribution of the Frank copula (Frank, 1979), :math:`\delta>0`.

    With :math:`e_x=e^{-\delta x}-1` and :math:`g_x=e^{-\delta x}-e^{-\delta}`,

    .. math::
        C_{1|2}(u\mid v)=\frac{e^{-\delta v}e_u}{D},\qquad
        1-C_{1|2}(u\mid v)=\frac{-g_u}{D},\qquad
        D=e_1e^{-\delta}+e_1g_v+g_ue_v,

    where every term of :math:`D` is negative, so nothing cancels (the textbook denominator
    :math:`e_1+e_ue_v` does for arguments near 1).
    """
    u_, u_bar = jnp.exp(u.log_lower), jnp.exp(u.log_upper)
    v_, v_bar = jnp.exp(v.log_lower), jnp.exp(v.log_upper)
    e_1 = jnp.expm1(-delta)
    e_u = jnp.expm1(-delta * u_)
    e_v = jnp.expm1(-delta * v_)
    g_u = jnp.exp(-delta) * jnp.expm1(delta * u_bar)
    g_v = jnp.exp(-delta) * jnp.expm1(delta * v_bar)
    log_den = jnp.log(-(e_1 * jnp.exp(-delta) + e_1 * g_v + g_u * e_v))
    log_lower = -delta * v_ + jnp.log(jnp.maximum(-e_u, _tiny(e_u))) - log_den
    log_upper = jnp.log(jnp.maximum(g_u, _tiny(g_u))) - log_den
    return _Prob(log_lower, log_upper)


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
    log_x = jnp.log(jnp.maximum(-log_u, _tiny(log_u)))
    y = jnp.maximum(-log_v, _tiny(log_v))
    t = jnp.logaddexp(0.0, delta * (log_x - jnp.log(y)))
    out: Array = -y * jnp.expm1(t / delta) - (1.0 - 1.0 / delta) * t
    # The conditional probability rounds to 1 only within the smallest normal number of it.
    return jnp.minimum(out, -_tiny(out))


def _gumbel_conditional(u: _Prob, v: _Prob, delta: Array, nu: float) -> _Prob:
    """Gumbel copula: the lower part directly, the upper part as its complement."""
    log_lower = _gumbel_log_conditional(u.log_lower, v.log_lower, delta)
    return _Prob(log_lower, _log1mexp(log_lower))


def _survival_gumbel_conditional(u: _Prob, v: _Prob, delta: Array, nu: float) -> _Prob:
    r"""Survival Gumbel copula: :math:`C_{1|2}(u\mid v)=1-C^{G}_{1|2}(1-u\mid1-v)`."""
    log_upper = _gumbel_log_conditional(u.log_upper, v.log_upper, delta)
    return _Prob(_log1mexp(log_upper), log_upper)


_CONDITIONALS = {
    "normal": _normal_conditional,
    "t": _t_conditional,
    "frank": _frank_conditional,
    "gumbel": _gumbel_conditional,
    "survival_gumbel": _survival_gumbel_conditional,
}


def _check(n_categories: int, link: str, nu: float) -> None:
    if n_categories < 2:
        raise SpecificationError(f"FactorCopula needs at least 2 categories, got {n_categories}.")
    if link not in _LINKS:
        raise SpecificationError(f"Unknown link {link!r}; use one of {list(_LINKS)}.")
    if not (np.isfinite(nu) and nu > 0):
        raise SpecificationError(f"nu must be a positive finite number, got {nu!r}.")


@dataclass(frozen=True)
class FactorCopulaKernel:
    r"""Category probabilities of an item linked to the latent variables by copulas.

    Parameters ``("delta", "tau1", ..., "tau{K-1}")`` with :math:`\tau_1<\dots<\tau_{K-1}` for one
    factor, ``("a1", "a2", "tau1", ...)`` for two (the multidimensional layout of the core;
    ``a1`` and ``a2`` are the dependence parameters :math:`\\delta_1,\\delta_2`):

    .. math::
        P(Y\le k\mid\theta)=C_{1|2}\big(\Phi(\tau_{k+1})\mid\Phi(\theta);\delta\big),
        \qquad k=0,\dots,K-2

    (Nikoloulopoulos & Joe, 2015) and, with two factors (Krupskii & Joe, 2013),

    .. math::
        P(Y\le k\mid\theta_1,\theta_2)=C_{1|2}\Big(C_{1|2}\big(\Phi(\tau_{k+1})\mid
        \Phi(\theta_1);\delta_1\big)\Big|\,\Phi(\theta_2);\delta_2\Big),

    and :math:`P(Y=k\mid\theta)` by differences. Disordered thresholds give NaN, which the M-step
    line search rejects. The ``delta`` parameters take the place of the slopes in the kernel
    contract (DESIGN.md §20). ``nu`` is the degrees of freedom of the ``"t"`` link (fixed).
    """

    n_categories: int
    link: LinkCopula = "normal"
    n_factors: int = 1
    nu: float = 5.0

    def __post_init__(self) -> None:
        """Validate the number of categories, the link, ``nu`` and the number of factors."""
        _check(self.n_categories, self.link, self.nu)
        if self.n_factors not in (1, 2):
            raise SpecificationError(
                f"FactorCopula items support one or two factors, got {self.n_factors} "
                "(DESIGN.md §40.8)."
            )

    def with_factors(self, n_factors: int) -> FactorCopulaKernel:
        """Return the kernel for ``n_factors`` dimensions (1 or 2)."""
        return FactorCopulaKernel(self.n_categories, self.link, n_factors, self.nu)

    @property
    def param_names(self) -> tuple[str, ...]:
        """``("delta", "tau1", ...)``, or ``("a1", "a2", "tau1", ...)`` with two factors."""
        deltas = ("delta",) if self.n_factors == 1 else ("a1", "a2")
        return (*deltas, *(f"tau{k}" for k in range(1, self.n_categories)))

    @property
    def rotational_indeterminacy(self) -> bool:
        """``False``: no rotation of the factors leaves the probabilities unchanged (§40.8)."""
        return False

    @property
    def slope_params(self) -> tuple[str, ...]:
        """The dependence parameters: the item's links to the factors."""
        return self.param_names[: self.n_factors]

    @property
    def intercept_params(self) -> tuple[str, ...]:
        """``("tau1", ..., "tau{K-1}")``."""
        return self.param_names[self.n_factors :]

    def log_prob(self, theta: Array, params: Array) -> Array:
        """Return ``(Q, n_categories)`` category log-probabilities."""
        d = self.n_factors
        tau = params[d:]
        conditional = _CONDITIONALS[self.link]
        current = _Prob(log_ndtr(tau)[None, :], log_ndtr(-tau)[None, :], tau[None, :])
        for factor in range(d):
            node = _from_normal_quantile(theta[:, factor][:, None])
            current = conditional(current, node, params[factor], self.nu)
        log_lower, log_upper = current.log_lower, current.log_upper
        # Middle categories: the difference of the smaller pair of tails. With ordered
        # thresholds two neighbouring tails can still round to the same value at an extreme
        # node (the category is then practically impossible): the gap is floored.
        gap_lower = jnp.minimum(log_lower[:, :-1] - log_lower[:, 1:], -_tiny(log_lower))
        gap_upper = jnp.minimum(log_upper[:, 1:] - log_upper[:, :-1], -_tiny(log_upper))
        from_lower = log_lower[:, 1:] + _log1mexp(gap_lower)
        from_upper = log_upper[:, :-1] + _log1mexp(gap_upper)
        middle = jnp.where(log_lower[:, 1:] < jnp.log(0.5), from_lower, from_upper)
        out = jnp.concatenate([log_lower[:, :1], middle, log_upper[:, -1:]], axis=1)
        ordered = jnp.all(tau[1:] > tau[:-1])
        return jnp.where(ordered, out, jnp.nan)


def _item_rest_correlation(item: np.ndarray, rest: np.ndarray) -> float:
    """Item–rest correlation clipped to [-0.9, 0.9]; 0.4 when it is undefined."""
    if item.std() > 0 and rest.std() > 0:
        return float(np.clip(np.corrcoef(item, rest)[0, 1], -0.9, 0.9))
    return 0.4


def _frank_delta(tau: float) -> float:
    r"""Return the Frank parameter with Kendall's tau ``tau`` in (0, 0.9).

    Solves :math:`\tau=1-\frac4\delta\Big(1-\frac1\delta\int_0^\delta\frac{t}{e^t-1}\,dt\Big)`
    (Joe, 2014, §4.5).
    """

    def excess(delta: float) -> float:
        integral = float(quad(lambda t: t / np.expm1(t) if t > 0.0 else 1.0, 0.0, delta)[0])
        return 1.0 - 4.0 / delta * (1.0 - integral / delta) - tau

    return float(brentq(excess, 1e-2, 50.0))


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
    - ``"t"``: ``delta`` is the correlation of a bivariate :math:`t_\nu` copula, in (-1, 1);
      symmetric, with dependence in both tails. ``nu`` is fixed.
    - ``"frank"``: ``delta`` in (0, 50]; symmetric, no tail dependence.
    - ``"gumbel"``: ``delta`` in [1, 50], 1 is independence; dependence in the upper tail.
    - ``"survival_gumbel"``: ``delta`` in [1, 50], 1 is independence; dependence in the lower tail.

    For two factors (``Model.with_factors({"f1": items, "f2": items}, correlated=False)`` with
    every item loading on both) the second copula acts on the first stage's conditional
    distribution (Krupskii & Joe, 2013) and the item has dependence parameters ``a1`` and ``a2``,
    both of this ``link``.

    The links other than ``"normal"`` and ``"t"`` model positive dependence only: recode
    reverse-keyed items (an item that goes against the factor ends at the lower bound of
    ``delta``, which is independence). ``delta`` takes the slope's place in the library, so the
    boundary warning of ``fit()`` for slopes beyond 20 also fires for a Frank ``delta`` above 20
    (Kendall's tau about 0.82), which is a strong but valid dependence.
    The R package FactorCopula (``mle1factor``, ``mle2factor``) fits the same models with the
    thresholds fixed at the sample proportions; fix the ``tau`` rows in the parameter table to
    reproduce it.

    Parameters
    ----------
    n_categories : int
        Number of ordered response categories (at least 2).
    link : {"normal", "t", "frank", "gumbel", "survival_gumbel"}, default "normal"
        Bivariate copula linking the item to the latent variables.
    nu : float, default 5.0
        Degrees of freedom of the ``"t"`` link (positive, not estimated); FactorCopula has 1 to 9.
    """

    n_categories: int
    link: LinkCopula = "normal"
    nu: float = 5.0
    name: ClassVar[str] = "FactorCopula"

    def __post_init__(self) -> None:
        """Validate the number of categories, the link and ``nu``."""
        _check(self.n_categories, self.link, self.nu)

    @property
    def kernel(self) -> FactorCopulaKernel:
        """Kernel with this number of categories and link."""
        return FactorCopulaKernel(self.n_categories, self.link, 1, self.nu)

    def default_free(self) -> tuple[bool, ...]:
        """All parameters are free."""
        return (True,) * self.n_categories

    def factor_slope_start(self, item: np.ndarray, rest: np.ndarray, n_loaded: int) -> float:
        r"""Return the start of one of the ``n_loaded`` dependence parameters (two factors).

        The squared item–rest correlation is split evenly over the factors,
        :math:`\rho=r/\sqrt{n}`, and the links other than ``"normal"`` and ``"t"`` start at the
        same Kendall's tau, :math:`\tau=(2/\pi)\arcsin\rho` (DESIGN.md §40.8).
        """
        rho = _item_rest_correlation(item, rest) / float(np.sqrt(n_loaded))
        if self.link in ("normal", "t"):
            return rho if abs(rho) >= 0.1 else 0.1
        tau = 2.0 / np.pi * float(np.arcsin(max(rho, 0.1)))
        return _frank_delta(tau) if self.link == "frank" else 1.0 / (1.0 - tau)

    def start_values(self, item: np.ndarray, rest: np.ndarray) -> np.ndarray:
        r"""Return ``delta`` from the item–rest correlation and thresholds from the margins.

        :math:`\tau_k^{(0)}=\Phi^{-1}(\hat P(Y\le k-1))` (the marginal maximum likelihood
        estimate of the thresholds given the copula; Nikoloulopoulos & Joe, 2015).
        """
        r = _item_rest_correlation(item, rest)
        positive = max(r, 0.1)
        delta = {
            "normal": r if abs(r) >= 0.1 else 0.1,
            "t": r if abs(r) >= 0.1 else 0.1,
            "frank": float(np.clip(8.0 * positive, 0.5, 20.0)),
            "gumbel": float(np.clip(1.0 / (1.0 - positive), 1.1, 10.0)),
            "survival_gumbel": float(np.clip(1.0 / (1.0 - positive), 1.1, 10.0)),
        }[self.link]
        cumulative = [float((item < k).mean()) for k in range(1, self.n_categories)]
        tau = [float(ndtri_np(np.clip(p, 0.005, 0.995))) for p in cumulative]
        for k in range(1, len(tau)):
            tau[k] = max(tau[k], tau[k - 1] + 0.05)
        return np.array([delta, *tau])

    def bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Bounds of ``delta`` by link; thresholds are unbounded (ordered by the line search)."""
        lower, upper = _BOUNDS[self.link]
        n = self.n_categories - 1
        return (lower, *(-np.inf,) * n), (upper, *(np.inf,) * n)


def conditional_cdf(link: LinkCopula, u: Array, v: Array, delta: Array, nu: float = 5.0) -> Array:
    r""":math:`C_{1|2}(u\mid v;\delta)` on the probability scale, for checks and plots.

    ``u`` and ``v`` are one-dimensional; returns ``(len(v), len(u))``. ``nu`` is used by ``"t"``.
    """
    z_u = jnp.asarray(ndtri_np(np.asarray(u)))[None, :]
    z_v = jnp.asarray(ndtri_np(np.asarray(v)))[:, None]
    result = _CONDITIONALS[link](_from_normal_quantile(z_u), _from_normal_quantile(z_v), delta, nu)
    out: Array = jnp.exp(result.log_lower)
    return out
