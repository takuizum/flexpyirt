r"""Copulas for the residual dependence of items inside a testlet (DESIGN.md §40.1–40.2).

Conditional on :math:`\theta`, the joint distribution of the items of a testlet is a copula of
their cumulative category probabilities :math:`F_j(k\mid\theta)` (Braeken, Tuerlinckx & De Boeck,
2007),

.. math::
    P(\mathbf Y\le\mathbf y\mid\theta)
    =C\big(F_1(y_1\mid\theta),\dots,F_m(y_m\mid\theta);\delta\big),

so the marginal item response functions are unchanged. Each class here is one family
:math:`C(\cdot;\delta)` with a single dependence parameter. The classes are specifications (frozen,
no fields); :meth:`Copula.cdf` is a pure JAX function used inside jit.

Testlets are declared with :meth:`flexpyirt.Model.with_copula`. Arguments below
:data:`MIN_ARGUMENT` are clipped, so a cumulative probability smaller than that (a steep item
at an extreme node) is treated as :data:`MIN_ARGUMENT`; the margins are then exact to about
that value only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Protocol, runtime_checkable

import jax.numpy as jnp
import numpy as np
from jax import Array

__all__ = [
    "COPULA_FAMILIES",
    "MIN_ARGUMENT",
    "BoundaryMixture",
    "CookJohnson",
    "Copula",
    "Frank",
    "GumbelHougaard",
]

MIN_ARGUMENT = 1e-10
"""Copula arguments are clipped to ``[MIN_ARGUMENT, 1]`` (finite values and derivatives).

An argument that is exactly 0 makes the copula 0; callers handle that case themselves
(:func:`flexpyirt._copula.cell_probabilities` never evaluates it).
"""

_DEBYE_NODES, _DEBYE_WEIGHTS = np.polynomial.legendre.leggauss(48)


@runtime_checkable
class Copula(Protocol):
    """A one-parameter copula family in any dimension ``m >= 2``.

    Attributes
    ----------
    name : str
        Identifier of the family (lower ``snake_case``).
    lower, upper : float
        Default bounds of the dependence parameter ``delta``.
    start : float
        Default starting value of ``delta``.
    """

    name: ClassVar[str]
    lower: ClassVar[float]
    upper: ClassVar[float]
    start: ClassVar[float]

    def cdf(self, u: Array, delta: Array) -> Array:
        r"""Copula value :math:`C(u_1,\dots,u_m;\delta)`.

        Parameters
        ----------
        u : (..., m) float
            Arguments in ``(0, 1]``; values below :data:`MIN_ARGUMENT` are clipped.
        delta : () float
            Dependence parameter.

        Returns
        -------
        (...) float
        """
        ...

    def kendall_tau(self, delta: Array) -> Array:
        """Kendall's tau of the bivariate copula with continuous margins.

        A display quantity: it is not the tau of the discrete responses.
        """
        ...


@dataclass(frozen=True)
class Frank:
    r"""Frank copula (Frank, 1979), positive dependence.

    .. math::
        C(u;\delta)=-\frac1\delta\log\Big(1+\frac{\prod_{i=1}^m(e^{-\delta u_i}-1)}
        {(e^{-\delta}-1)^{m-1}}\Big),\qquad\delta>0,

    with independence as :math:`\delta\to0`. For :math:`m\ge3` the formula is a copula only for
    :math:`\delta>0`; negative dependence is not offered for :math:`m=2` either. sirt's
    ``rasch.copula2(copula.type = "frank")`` uses the same function.

    Notes
    -----
    With :math:`a=1-e^{-\delta}`, :math:`a_i=1-e^{-\delta u_i}` and
    :math:`s=\sum_i\log(a_i/a)\le0` the value is :math:`-\log(1-ae^{s})/\delta`. When
    :math:`ae^s` is close to 1 (strong dependence, arguments near 1), :math:`1-ae^s` is evaluated
    as :math:`e^{-\delta}-a\,\mathrm{expm1}(s)`, a sum of positive terms, and :math:`\log(a_i/a)`
    as :math:`\mathrm{log1p}(-(a-a_i)/a)`.
    """

    name: ClassVar[str] = "frank"
    lower: ClassVar[float] = 1e-4
    upper: ClassVar[float] = 50.0
    start: ClassVar[float] = 1.0

    def cdf(self, u: Array, delta: Array) -> Array:
        """Copula value; see :meth:`Copula.cdf`."""
        u = jnp.clip(u, MIN_ARGUMENT, 1.0)
        a = -jnp.expm1(-delta)
        shortfall = jnp.exp(-delta) * jnp.expm1(delta * (1.0 - u)) / a  # (a - a_i) / a
        log_ratio = jnp.where(
            shortfall < 0.5,
            jnp.log1p(-jnp.minimum(shortfall, 0.5)),
            jnp.log(-jnp.expm1(-delta * u)) - jnp.log(a),
        )
        s = jnp.sum(log_ratio, axis=-1)
        joint = a * jnp.exp(s)
        log_complement = jnp.where(
            joint < 0.5,
            jnp.log1p(-jnp.minimum(joint, 0.5)),
            jnp.log(jnp.exp(-delta) - a * jnp.expm1(s)),
        )
        out: Array = -log_complement / delta
        return out

    def kendall_tau(self, delta: Array) -> Array:
        r""":math:`\tau=1-\frac4\delta\big(1-D_1(\delta)\big)`, :math:`D_1` the Debye function.

        :math:`D_1(\delta)=\frac1\delta\int_0^\delta\frac{t}{e^t-1}\,\mathrm dt` by 48-point
        Gauss–Legendre quadrature (Nelsen, 2006, §5.1).
        """
        t = 0.5 * delta * (jnp.asarray(_DEBYE_NODES) + 1.0)
        debye = 0.5 * jnp.sum(jnp.asarray(_DEBYE_WEIGHTS) * t / jnp.expm1(t))
        out: Array = 1.0 - 4.0 / delta * (1.0 - debye)
        return out


@dataclass(frozen=True)
class CookJohnson:
    r"""Cook–Johnson (Clayton) copula (Cook & Johnson, 1981).

    .. math::
        C(u;\delta)=\Big(\sum_{i=1}^mu_i^{-\delta}-m+1\Big)^{-1/\delta},\qquad\delta>0,

    with independence as :math:`\delta\to0`. The dependence is stronger in the lower tail of the
    arguments. The arguments are the cumulative probabilities :math:`F_j(k\mid\theta)` (for a
    binary item :math:`F_j(0)=1-P_j`), as in sirt's ``rasch.copula2(copula.type =
    "cook.johnson")``; applying the copula to survival probabilities gives a different model.

    Notes
    -----
    Evaluated as :math:`\exp\{-\mathrm{log1p}(\sum_i\mathrm{expm1}(-\delta\log u_i))/\delta\}`.
    """

    name: ClassVar[str] = "cook_johnson"
    lower: ClassVar[float] = 1e-4
    upper: ClassVar[float] = 25.0
    start: ClassVar[float] = 0.5

    def cdf(self, u: Array, delta: Array) -> Array:
        """Copula value; see :meth:`Copula.cdf`."""
        u = jnp.clip(u, MIN_ARGUMENT, 1.0)
        excess = jnp.sum(jnp.expm1(-delta * jnp.log(u)), axis=-1)
        out: Array = jnp.exp(-jnp.log1p(excess) / delta)
        return out

    def kendall_tau(self, delta: Array) -> Array:
        r""":math:`\tau=\delta/(\delta+2)` (Nelsen, 2006)."""
        out: Array = delta / (delta + 2.0)
        return out


@dataclass(frozen=True)
class BoundaryMixture:
    r"""Mixture of independence and perfect positive dependence (Braeken, 2011).

    .. math::
        C(u;\delta)=(1-\delta)\prod_{i=1}^mu_i+\delta\min_iu_i,\qquad0\le\delta\le1.

    :math:`\delta=0` is independence and :math:`\delta=1` the Fréchet–Hoeffding upper bound.
    sirt's ``rasch.copula2(copula.type = "bound.mixt")`` uses the same function. The value is
    not differentiable where two arguments are equal.
    """

    name: ClassVar[str] = "boundary_mixture"
    lower: ClassVar[float] = 0.0
    upper: ClassVar[float] = 1.0
    start: ClassVar[float] = 0.3

    def cdf(self, u: Array, delta: Array) -> Array:
        """Copula value; see :meth:`Copula.cdf`."""
        u = jnp.clip(u, MIN_ARGUMENT, 1.0)
        out: Array = (1.0 - delta) * jnp.prod(u, axis=-1) + delta * jnp.min(u, axis=-1)
        return out

    def kendall_tau(self, delta: Array) -> Array:
        r""":math:`\tau=\delta(\delta+2)/3` (Fréchet family; Nelsen, 2006)."""
        out: Array = delta * (delta + 2.0) / 3.0
        return out


@dataclass(frozen=True)
class GumbelHougaard:
    r"""Gumbel–Hougaard copula (Nelsen, 2006, §4.2; Joe, 2014, §4.8).

    .. math::
        C(u;\delta)=\exp\Big\{-\Big(\sum_{i=1}^m(-\log u_i)^\delta\Big)^{1/\delta}\Big\},
        \qquad\delta\ge1,

    with independence at :math:`\delta=1`. The dependence is stronger in the upper tail of the
    arguments (cumulative probabilities near 1), the mirror image of :class:`CookJohnson`.
    sirt has no counterpart.

    Notes
    -----
    :math:`(-\log u_i)^\delta` and the outer power are evaluated in logs, with the value 0 for
    an argument equal to 1 (and for all arguments equal to 1) set directly.
    """

    name: ClassVar[str] = "gumbel_hougaard"
    lower: ClassVar[float] = 1.0
    upper: ClassVar[float] = 50.0
    start: ClassVar[float] = 1.5

    def cdf(self, u: Array, delta: Array) -> Array:
        """Copula value; see :meth:`Copula.cdf`."""
        x = -jnp.log(jnp.clip(u, MIN_ARGUMENT, 1.0))
        positive = x > 0.0
        powers = jnp.where(positive, jnp.exp(delta * jnp.log(jnp.where(positive, x, 1.0))), 0.0)
        total = jnp.sum(powers, axis=-1)
        some = total > 0.0
        root = jnp.where(some, jnp.exp(jnp.log(jnp.where(some, total, 1.0)) / delta), 0.0)
        out: Array = jnp.exp(-root)
        return out

    def kendall_tau(self, delta: Array) -> Array:
        r""":math:`\tau=1-1/\delta` (Nelsen, 2006)."""
        out: Array = 1.0 - 1.0 / delta
        return out


COPULA_FAMILIES: dict[str, Copula] = {
    family.name: family for family in (Frank(), CookJohnson(), BoundaryMixture(), GumbelHougaard())
}
"""Copula families by ``name``, as stored in the parameter table and in JSON."""
