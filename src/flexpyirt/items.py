"""Item response models (Spec layer) and their log-probability kernels (Core layer).

An *item model* (``TwoPL``, ``Rasch``, ``ThreePL``, ``FourPL``, ``GRM``, ``GPCM``, ``PCM``,
``Nominal``) is what the user writes in a specification. It owns the default free/fixed pattern and
starting values. Its *kernel* holds only the pure log-probability function used inside jit. Item
models that share a kernel (``Rasch`` and ``TwoPL``; ``ThreePL`` and ``FourPL``; ``GRM`` with the
same number of categories; ``GPCM`` and ``PCM`` with the same number of categories; ``Nominal``
with the same number of categories) are estimated together as one "family" (DESIGN.md §4.3, §6).

:class:`ItemModel` and :class:`ItemKernel` are also the public extension point for user-defined
item models (DESIGN.md §20): a class that implements them can be used in a :class:`~flexpyirt.Model`
like a built-in one, and :func:`register_item_model` lets it round-trip through JSON.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any, ClassVar, Protocol

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from flexpyirt.errors import SpecificationError
from flexpyirt.quadrature import MAX_KERNEL_FACTORS

__all__ = [
    "GPCM",
    "GRM",
    "PCM",
    "DichotomousKernel",
    "FourPL",
    "FourPLKernel",
    "GPCMKernel",
    "GradedKernel",
    "ItemKernel",
    "ItemModel",
    "Nominal",
    "NominalKernel",
    "Rasch",
    "ThreePL",
    "TwoPL",
    "register_item_model",
]


def _validate_n_factors(n_factors: int) -> None:
    if n_factors < 1 or n_factors > MAX_KERNEL_FACTORS:
        raise SpecificationError(
            f"Item kernels support 1 to {MAX_KERNEL_FACTORS} factors, got {n_factors}."
        )


def _slope_names(n_factors: int) -> tuple[str, ...]:
    if n_factors == 1:
        return ("a",)
    return tuple(f"a{m}" for m in range(1, n_factors + 1))


def _linear_predictor(theta: Array, slopes: Array, n_factors: int) -> Array:
    """Return ``theta @ slopes`` of shape ``(Q,)``; accepts 1-D or ``(Q, 1)`` for ``D == 1``."""
    if n_factors == 1:
        t = theta[:, 0] if theta.ndim == 2 else theta
        return slopes[0] * t
    return theta @ slopes


class ItemKernel(Protocol):
    """Pure log-probability function of an item family (Core layer).

    This is the public contract for the kernel of a user-defined item model (DESIGN.md §20).
    Implementations must be hashable and compare equal exactly when they describe the same
    function (a frozen dataclass does both): kernels are static arguments of jit, and items whose
    kernels are equal are estimated together as one family.

    Required members are listed here. Four members are optional: ``irt_names``,
    ``irt_dependency_indices`` and ``irt_thresholds(params)`` add display thresholds (with
    delta-method SEs) to :attr:`FitResult.items`; a kernel without them has no display columns.
    ``rotational_indeterminacy`` (default ``True``) is ``False`` for a kernel whose slopes are not
    the entries of a linear loading matrix: ``fit()`` then skips the rotational identification
    checks of a multidimensional model (see :func:`has_rotational_indeterminacy`).

    Parameter layout: ``param_names[:n_factors]`` are the slopes and equal ``slope_params``; the
    remaining parameters follow in a fixed order that does not depend on ``n_factors``.
    """

    @property
    def n_factors(self) -> int:
        """Number of latent factors (1 to ``MAX_KERNEL_FACTORS``)."""
        ...

    def with_factors(self, n_factors: int) -> ItemKernel:
        """Return a copy of this kernel with ``n_factors`` latent dimensions."""
        ...

    @property
    def param_names(self) -> tuple[str, ...]:
        """Internal parameter names, in order: ``n_factors`` slopes first."""
        ...

    @property
    def n_categories(self) -> int:
        """Number of response categories (coded ``0..n_categories-1``)."""
        ...

    @property
    def slope_params(self) -> tuple[str, ...]:
        """Parameters that carry the latent scale: ``param_names[:n_factors]``."""
        ...

    @property
    def intercept_params(self) -> tuple[str, ...]:
        """Parameters that carry the latent location (identification checks; may be empty)."""
        ...

    def log_prob(self, theta: Array, params: Array) -> Array:
        """Return ``(Q, n_categories)`` log-probabilities at nodes ``theta`` of shape ``(Q, D)``."""
        ...

    def __hash__(self) -> int:
        """Kernels must be hashable (static arguments of jit)."""
        ...


def has_rotational_indeterminacy(kernel: ItemKernel) -> bool:
    """Return ``kernel.rotational_indeterminacy``, or ``True`` for a kernel without it.

    Optional member of the kernel contract. A kernel whose slopes are not the entries of a linear
    loading matrix (for example the two-factor copula of DESIGN.md §40.8, which has no rotation
    that leaves its probabilities unchanged) sets it to ``False``; a multidimensional model whose
    items all do is exempt from the rotational identification checks of ``fit()``.
    """
    return bool(getattr(kernel, "rotational_indeterminacy", True))


def irt_names(kernel: ItemKernel) -> tuple[str, ...]:
    """Return ``kernel.irt_names``, or ``()`` for a kernel without display thresholds."""
    return tuple(getattr(kernel, "irt_names", ()))


def irt_dependency_indices(kernel: ItemKernel) -> tuple[tuple[int, ...], ...]:
    """Return ``kernel.irt_dependency_indices``, or ``()`` without display thresholds."""
    return tuple(getattr(kernel, "irt_dependency_indices", ()))


def irt_thresholds(kernel: ItemKernel, params: Array) -> Array:
    """Return ``kernel.irt_thresholds(params)``, or an empty array without display thresholds."""
    if not irt_names(kernel):
        return jnp.empty((0,), dtype=params.dtype)
    result: Array = kernel.irt_thresholds(params)  # type: ignore[attr-defined]
    return result


@dataclass(frozen=True)
class DichotomousKernel:
    r"""Two-parameter logistic kernel in slope–intercept form.

    .. math::
        P(y=1\mid\boldsymbol\theta) = \sigma(\mathbf a^\top\boldsymbol\theta + d), \qquad
        \log P(y=1\mid\boldsymbol\theta) = \log\sigma(z),\quad
        \log P(y=0\mid\boldsymbol\theta) = \log\sigma(-z),\quad
        z = \mathbf a^\top\boldsymbol\theta + d.

    Birnbaum (1968); Reckase (2009); slope–intercept parameterization as in mirt (Chalmers, 2012).
    """

    n_factors: int = 1

    def __post_init__(self) -> None:
        """Validate the number of factors."""
        _validate_n_factors(self.n_factors)

    def with_factors(self, n_factors: int) -> DichotomousKernel:
        """Return a dichotomous kernel with ``n_factors`` latent dimensions."""
        return replace(self, n_factors=n_factors)

    @property
    def param_names(self) -> tuple[str, ...]:
        """``("a", "d")`` for ``D == 1`` or ``("a1", ..., "aD", "d")`` for ``D > 1``."""
        return (*_slope_names(self.n_factors), "d")

    @property
    def n_categories(self) -> int:
        """Two categories."""
        return 2

    @property
    def slope_params(self) -> tuple[str, ...]:
        """``("a",)`` for ``D == 1`` or ``("a1", ..., "aD")`` for ``D > 1``."""
        return _slope_names(self.n_factors)

    @property
    def intercept_params(self) -> tuple[str, ...]:
        """``("d",)``."""
        return ("d",)

    @property
    def irt_names(self) -> tuple[str, ...]:
        """``("b",)`` for unidimensional models; empty for ``D > 1``."""
        return ("b",) if self.n_factors == 1 else ()

    @property
    def irt_dependency_indices(self) -> tuple[tuple[int, ...], ...]:
        """``((0, 1),)`` for ``D == 1``; empty for ``D > 1``."""
        return ((0, 1),) if self.n_factors == 1 else ()

    def irt_thresholds(self, params: Array) -> Array:
        r"""Return IRT difficulty :math:`b = -d / a` for ``D == 1`` (Birnbaum, 1968)."""
        if self.n_factors > 1:
            return jnp.empty((0,), dtype=params.dtype)
        return jnp.array([-params[1] / params[0]])

    def log_prob(self, theta: Array, params: Array) -> Array:
        """Return ``(Q, 2)`` log-probabilities of responses 0 and 1."""
        d = self.n_factors
        z = _linear_predictor(theta, params[:d], d) + params[d]
        return jnp.stack([jax.nn.log_sigmoid(-z), jax.nn.log_sigmoid(z)], axis=-1)


@dataclass(frozen=True)
class FourPLKernel:
    r"""Four-parameter logistic kernel in slope–intercept form, shared by 3PL and 4PL items.

    .. math::
        P(y=1\mid\boldsymbol\theta) = g + (u-g)\,\sigma(\mathbf a^\top\boldsymbol\theta+d),
        \qquad 0\le g<u\le 1,

    computed in log space as (DESIGN.md §15.3)

    .. math::
        \log P(y=1) &= \operatorname{logaddexp}\big(\log g,\ \log(u-g)+\log\sigma(z)\big),\\
        \log P(y=0) &= \operatorname{logaddexp}\big(\log(1-u),\ \log(u-g)+\log\sigma(-z)\big),
        \qquad z=\mathbf a^\top\boldsymbol\theta+d.

    At :math:`g=0` the first log-probability is :math:`\log(u-g)+\log\sigma(z)` and at :math:`u=1`
    the second is :math:`\log(u-g)+\log\sigma(-z)`, selected with a double ``where`` so that
    neither :math:`\log 0` nor its infinite derivative is ever evaluated: with :math:`g=0`,
    :math:`u=1` the kernel returns exactly the 2PL log-probabilities, and gradients and Hessians
    with respect to every parameter (including the fixed boundary ones) are finite. A candidate
    with :math:`u\le g` gives NaN, which the M-step line search rejects.

    Birnbaum (1968) for the 3PL; Barton & Lord (1981) for the upper asymptote; slope–intercept
    parameterization and parameter names as in mirt (Chalmers, 2012).
    """

    n_factors: int = 1

    def __post_init__(self) -> None:
        """Validate the number of factors."""
        _validate_n_factors(self.n_factors)

    def with_factors(self, n_factors: int) -> FourPLKernel:
        """Return a 4PL kernel with ``n_factors`` latent dimensions."""
        return replace(self, n_factors=n_factors)

    @property
    def param_names(self) -> tuple[str, ...]:
        """``("a", "d", "g", "u")`` for ``D == 1`` or ``("a1", ..., "aD", "d", "g", "u")``."""
        return (*_slope_names(self.n_factors), "d", "g", "u")

    @property
    def n_categories(self) -> int:
        """Two categories."""
        return 2

    @property
    def slope_params(self) -> tuple[str, ...]:
        """``("a",)`` for ``D == 1`` or ``("a1", ..., "aD")`` for ``D > 1``."""
        return _slope_names(self.n_factors)

    @property
    def intercept_params(self) -> tuple[str, ...]:
        """``("d",)``; the asymptotes ``g`` and ``u`` carry neither scale nor location."""
        return ("d",)

    @property
    def irt_names(self) -> tuple[str, ...]:
        """``("b",)`` for unidimensional models; empty for ``D > 1``."""
        return ("b",) if self.n_factors == 1 else ()

    @property
    def irt_dependency_indices(self) -> tuple[tuple[int, ...], ...]:
        """``((0, 1),)`` for ``D == 1``; empty for ``D > 1``."""
        return ((0, 1),) if self.n_factors == 1 else ()

    def irt_thresholds(self, params: Array) -> Array:
        r"""Return IRT difficulty :math:`b = -d / a` for ``D == 1`` (Birnbaum, 1968)."""
        if self.n_factors > 1:
            return jnp.empty((0,), dtype=params.dtype)
        return jnp.array([-params[1] / params[0]])

    def log_prob(self, theta: Array, params: Array) -> Array:
        """Return ``(Q, 2)`` log-probabilities of responses 0 and 1."""
        nf = self.n_factors
        d, g, u = params[nf], params[nf + 1], params[nf + 2]
        z = _linear_predictor(theta, params[:nf], nf) + d
        log_span = jnp.log(u - g)
        core1 = log_span + jax.nn.log_sigmoid(z)
        core0 = log_span + jax.nn.log_sigmoid(-z)
        # Double where: the log's argument is replaced by 1 where the asymptote term vanishes, so
        # the unselected branch is finite and contributes a zero (not NaN) gradient.
        has_g = g > 0
        has_rest = u < 1
        log_g = jnp.log(jnp.where(has_g, g, 1.0))
        log_rest = jnp.log(jnp.where(has_rest, 1.0 - u, 1.0))
        log_p1 = jnp.where(has_g, jnp.logaddexp(log_g, core1), core1)
        log_p0 = jnp.where(has_rest, jnp.logaddexp(log_rest, core0), core0)
        valid = (g >= 0) & (u <= 1) & (u > g)
        out = jnp.stack([log_p0, log_p1], axis=-1)
        return jnp.where(valid, out, jnp.nan)


def _log1mexp(x: Array) -> Array:
    r"""Return :math:`\log(1-e^{x})` for :math:`x<0`, stably and with NaN-free gradients.

    Mächler (2012): use :math:`\log(-\mathrm{expm1}(x))` for :math:`x>-\log 2` and
    :math:`\mathrm{log1p}(-e^x)` otherwise. Each branch gets an input clamped to its own safe
    domain so the unused branch never produces inf/NaN (whose gradient would leak through
    ``where``). For :math:`x\ge 0` the result is NaN, which the M-step line search rejects.
    """
    near = x > -jnp.log(2.0)
    x_near = jnp.where(near, x, -1.0)
    x_far = jnp.where(near, -1.0, x)
    out = jnp.where(near, jnp.log(-jnp.expm1(x_near)), jnp.log1p(-jnp.exp(x_far)))
    return jnp.where(x < 0, out, jnp.nan)


@dataclass(frozen=True)
class GradedKernel:
    r"""Graded response kernel (Samejima, 1969) in slope–intercept form.

    .. math::
        P(y\ge k\mid\boldsymbol\theta)=\sigma(\mathbf a^\top\boldsymbol\theta+d_k),
        \quad k=1,\dots,K-1,\qquad d_1>\dots>d_{K-1},

        P(y=k\mid\boldsymbol\theta)=P(y\ge k\mid\boldsymbol\theta)-P(y\ge k+1\mid\boldsymbol\theta).

    Log-probabilities: :math:`\log\sigma(-z_1)` for :math:`k=0`, :math:`\log\sigma(z_{K-1})` for
    :math:`k=K-1`, and
    :math:`\log\sigma(z_k)+\mathrm{log1mexp}(\log\sigma(z_{k+1})-\log\sigma(z_k))` in between
    (DESIGN.md §14.7). Disordered intercepts give NaN.
    """

    n_categories: int
    n_factors: int = 1

    def __post_init__(self) -> None:
        """Validate the number of categories and factors."""
        if self.n_categories < 2:
            raise SpecificationError(f"GRM needs at least 2 categories, got {self.n_categories}.")
        _validate_n_factors(self.n_factors)

    def with_factors(self, n_factors: int) -> GradedKernel:
        """Return a graded kernel with ``n_factors`` latent dimensions."""
        return replace(self, n_factors=n_factors)

    @property
    def param_names(self) -> tuple[str, ...]:
        """``("a", "d1", ..., "d{K-1}")`` or ``("a1", ..., "aD", "d1", ..., "d{K-1}")``."""
        return (*_slope_names(self.n_factors), *(f"d{k}" for k in range(1, self.n_categories)))

    @property
    def slope_params(self) -> tuple[str, ...]:
        """``("a",)`` for ``D == 1`` or ``("a1", ..., "aD")`` for ``D > 1``."""
        return _slope_names(self.n_factors)

    @property
    def intercept_params(self) -> tuple[str, ...]:
        """``("d1", ..., "d{K-1}")``."""
        return self.param_names[self.n_factors :]

    @property
    def irt_names(self) -> tuple[str, ...]:
        """``("b1", ..., "b{K-1}")`` for ``D == 1``; empty for ``D > 1``."""
        if self.n_factors > 1:
            return ()
        return tuple(f"b{k}" for k in range(1, self.n_categories))

    @property
    def irt_dependency_indices(self) -> tuple[tuple[int, ...], ...]:
        """Each ``bk`` depends on ``(a, dk)`` for ``D == 1``; empty for ``D > 1``."""
        if self.n_factors > 1:
            return ()
        return tuple((0, k) for k in range(1, self.n_categories))

    def irt_thresholds(self, params: Array) -> Array:
        r"""Return IRT thresholds :math:`b_k = -d_k / a` for ``D == 1`` (Samejima, 1969)."""
        if self.n_factors > 1:
            return jnp.empty((0,), dtype=params.dtype)
        return -params[1:] / params[0]

    def log_prob(self, theta: Array, params: Array) -> Array:
        """Return ``(Q, n_categories)`` category log-probabilities."""
        d = self.n_factors
        lin = _linear_predictor(theta, params[:d], d)
        z = lin[:, None] + params[None, d:]  # (Q, K-1)
        log_cum = jax.nn.log_sigmoid(z)  # log P(y >= k), k = 1..K-1
        first = jax.nn.log_sigmoid(-z[:, :1])
        last = log_cum[:, -1:]
        middle = log_cum[:, :-1] + _log1mexp(log_cum[:, 1:] - log_cum[:, :-1])
        return jnp.concatenate([first, middle, last], axis=1)


@dataclass(frozen=True)
class GPCMKernel:
    r"""Generalized partial credit kernel (Muraki, 1992) in slope–intercept form.

    .. math::
        P(y=k\mid\boldsymbol\theta)
        = \frac{\exp(k\,\mathbf a^\top\boldsymbol\theta + d_k)}
               {\sum_{c=0}^{K-1}\exp(c\,\mathbf a^\top\boldsymbol\theta + d_c)},
        \qquad k=0,\dots,K-1,\quad d_0=0,

    with fixed scoring coefficients :math:`\mathrm{ak}_k=k` and :math:`d_0=0` (not a parameter),
    matching mirt's ``itemtype="gpcm"`` (Chalmers, 2012). Computed with ``jax.nn.log_softmax``;
    there is no ordering constraint on :math:`d_1,\dots,d_{K-1}`. Shared by :class:`GPCM` and
    :class:`PCM` items with the same ``n_categories`` (DESIGN.md §15.8).
    """

    n_categories: int
    n_factors: int = 1

    def __post_init__(self) -> None:
        """Validate the number of categories and factors."""
        if self.n_categories < 2:
            raise SpecificationError(f"GPCM needs at least 2 categories, got {self.n_categories}.")
        _validate_n_factors(self.n_factors)

    def with_factors(self, n_factors: int) -> GPCMKernel:
        """Return a GPCM kernel with ``n_factors`` latent dimensions."""
        return replace(self, n_factors=n_factors)

    @property
    def param_names(self) -> tuple[str, ...]:
        """``("a", "d1", ..., "d{K-1}")`` or ``("a1", ..., "aD", "d1", ..., "d{K-1}")``."""
        return (*_slope_names(self.n_factors), *(f"d{k}" for k in range(1, self.n_categories)))

    @property
    def slope_params(self) -> tuple[str, ...]:
        """``("a",)`` for ``D == 1`` or ``("a1", ..., "aD")`` for ``D > 1``."""
        return _slope_names(self.n_factors)

    @property
    def intercept_params(self) -> tuple[str, ...]:
        """``("d1", ..., "d{K-1}")``."""
        return self.param_names[self.n_factors :]

    @property
    def irt_names(self) -> tuple[str, ...]:
        """``("b1", ..., "b{K-1}")`` for ``D == 1``; empty for ``D > 1``."""
        if self.n_factors > 1:
            return ()
        return tuple(f"b{k}" for k in range(1, self.n_categories))

    @property
    def irt_dependency_indices(self) -> tuple[tuple[int, ...], ...]:
        r"""``b1`` depends on ``(a, d1)``; ``bk`` (:math:`k\ge 2`) on ``(a, d{k-1}, dk)``."""
        if self.n_factors > 1:
            return ()
        return ((0, 1), *((0, k - 1, k) for k in range(2, self.n_categories)))

    def irt_thresholds(self, params: Array) -> Array:
        r"""Return step difficulties :math:`b_k = -(d_k - d_{k-1}) / a` for ``D == 1``.

        Muraki (1992); Masters (1982).
        """
        if self.n_factors > 1:
            return jnp.empty((0,), dtype=params.dtype)
        intercepts = jnp.concatenate([jnp.zeros((1,), dtype=params.dtype), params[1:]])
        return -jnp.diff(intercepts) / params[0]

    def log_prob(self, theta: Array, params: Array) -> Array:
        """Return ``(Q, n_categories)`` category log-probabilities."""
        d = self.n_factors
        categories = jnp.arange(self.n_categories, dtype=theta.dtype)
        intercepts = jnp.concatenate([jnp.zeros((1,), dtype=params.dtype), params[d:]])
        lin = _linear_predictor(theta, params[:d], d)
        eta = lin[:, None] * categories[None, :] + intercepts[None, :]
        return jax.nn.log_softmax(eta, axis=-1)


@dataclass(frozen=True)
class NominalKernel:
    r"""Nominal response kernel (Bock, 1972; Thissen, Cai & Bock, 2010) in slope–intercept form.

    .. math::
        P(y=k\mid\boldsymbol\theta)
        = \frac{\exp\big(\mathrm{ak}_k\,\mathbf a^\top\boldsymbol\theta + d_k\big)}
               {\sum_{c=0}^{K-1}\exp\big(\mathrm{ak}_c\,\mathbf a^\top\boldsymbol\theta + d_c\big)},
        \qquad k=0,\dots,K-1,\quad \mathrm{ak}_0=0,\ \mathrm{ak}_{K-1}=K-1,\ d_0=0,

    with fixed boundary scoring coefficients :math:`\mathrm{ak}_0=0`,
    :math:`\mathrm{ak}_{K-1}=K-1` and intercept :math:`d_0=0` (not parameters), matching mirt's
    ``itemtype="nominal"`` (Chalmers, 2012). Computed with ``jax.nn.log_softmax``; there is no
    ordering constraint on :math:`\mathrm{ak}_1,\dots,\mathrm{ak}_{K-2}` or
    :math:`d_1,\dots,d_{K-1}` (DESIGN.md §16.6).
    """

    n_categories: int
    n_factors: int = 1

    def __post_init__(self) -> None:
        """Validate the number of categories and factors."""
        if self.n_categories < 2:
            raise SpecificationError(
                f"Nominal needs at least 2 categories, got {self.n_categories}."
            )
        _validate_n_factors(self.n_factors)

    def with_factors(self, n_factors: int) -> NominalKernel:
        """Return a nominal kernel with ``n_factors`` latent dimensions."""
        return replace(self, n_factors=n_factors)

    @property
    def param_names(self) -> tuple[str, ...]:
        """``("a", "ak1", ..., "ak{K-2}", "d1", ..., "d{K-1}")`` (or ``a1..aD`` for ``D > 1``)."""
        return (
            *_slope_names(self.n_factors),
            *(f"ak{k}" for k in range(1, self.n_categories - 1)),
            *(f"d{k}" for k in range(1, self.n_categories)),
        )

    @property
    def slope_params(self) -> tuple[str, ...]:
        """``("a",)`` for ``D == 1`` or ``("a1", ..., "aD")`` for ``D > 1``."""
        return _slope_names(self.n_factors)

    @property
    def intercept_params(self) -> tuple[str, ...]:
        """``("d1", ..., "d{K-1}")``; ``ak1..ak{K-2}`` carry relative category shape."""
        return tuple(f"d{k}" for k in range(1, self.n_categories))

    @property
    def irt_names(self) -> tuple[str, ...]:
        """Empty tuple (the nominal model has no theta-scale display thresholds; DESIGN §16.6)."""
        return ()

    @property
    def irt_dependency_indices(self) -> tuple[tuple[int, ...], ...]:
        """Empty tuple."""
        return ()

    def irt_thresholds(self, params: Array) -> Array:
        """Return an empty 1-D array (no display thresholds for the nominal model)."""
        return jnp.empty((0,), dtype=params.dtype)

    def log_prob(self, theta: Array, params: Array) -> Array:
        """Return ``(Q, n_categories)`` category log-probabilities."""
        d = self.n_factors
        n_ak = self.n_categories - 2
        ak = jnp.concatenate(
            [
                jnp.zeros((1,), dtype=params.dtype),
                params[d : d + n_ak],
                jnp.array([float(self.n_categories - 1)], dtype=params.dtype),
            ]
        )
        intercepts = jnp.concatenate([jnp.zeros((1,), dtype=params.dtype), params[d + n_ak :]])
        lin = _linear_predictor(theta, params[:d], d)
        eta = lin[:, None] * ak[None, :] + intercepts[None, :]
        return jax.nn.log_softmax(eta, axis=-1)


class ItemModel(Protocol):
    """An item model as used in a specification (Spec layer).

    This is the public contract for a user-defined item model (DESIGN.md §20); every member is
    required. ``default_free``, ``start_values`` and ``bounds`` describe the unidimensional
    parameter layout ``kernel.param_names`` (the slope first); in a model with ``D`` factors the
    slope entry applies to each of the ``D`` slopes. Implementations should be frozen dataclasses
    (hashable, compared by value).

    One more member is optional: ``factor_slope_start(item, rest, n_loaded)`` returns the starting
    value of a free slope in a model with several factors (see :func:`factor_slope_start`).
    """

    name: ClassVar[str]
    """Model name shown in tables and stored in JSON (must not clash with a built-in name)."""

    @property
    def kernel(self) -> ItemKernel:
        """Log-probability kernel with ``n_factors == 1``; equal kernels form one family."""
        ...

    def default_free(self) -> tuple[bool, ...]:
        """Whether each kernel parameter is estimated by default."""
        ...

    def start_values(self, item: np.ndarray, rest: np.ndarray) -> np.ndarray:
        """Classical starting values from one item's observed responses and their rest scores.

        ``item`` and ``rest`` have the same length and contain observed responses only.
        """
        ...

    def bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Lower and upper bounds of each kernel parameter."""
        ...


def _slope_start(item: np.ndarray, rest: np.ndarray) -> float:
    r"""Return the starting slope from the item–rest correlation (DESIGN.md §4.10).

    :math:`a^{(0)}=\mathrm{clip}(1.7\,r/\sqrt{1-r^2},0.25,3)`.
    """
    if item.std() == 0 or rest.std() == 0:
        return 1.0
    r = float(np.clip(np.corrcoef(item, rest)[0, 1], -0.95, 0.95))
    return float(np.clip(1.7 * r / np.sqrt(1.0 - r * r), 0.25, 3.0))


def factor_slope_start(
    item_model: ItemModel, item: np.ndarray, rest: np.ndarray, n_loaded: int
) -> float:
    r"""Return the starting value of one free slope in a model with several factors.

    ``rest`` holds the rest scores on the items of that factor and ``n_loaded`` is the number of
    factors the item loads on. The rule is :math:`a^{(0)}/\sqrt{n}` with the logistic slope of
    :func:`_slope_start`, clipped to [0.25, 3] (DESIGN.md §15.31). An item model whose slopes are
    on another scale (the dependence parameter of a copula, DESIGN.md §40.8) replaces it with the
    optional method ``factor_slope_start(item, rest, n_loaded)``.
    """
    own = getattr(item_model, "factor_slope_start", None)
    if own is not None:
        return float(own(item, rest, n_loaded))
    return float(np.clip(_slope_start(item, rest) / np.sqrt(n_loaded), 0.25, 3.0))


def _intercept_start(p: float, a: float) -> float:
    r"""Return :math:`\mathrm{logit}(p)\sqrt{1+(a/1.7)^2}`, :math:`p` clipped to [0.01, 0.99]."""
    p = float(np.clip(p, 0.01, 0.99))
    return float(np.log(p / (1.0 - p)) * np.sqrt(1.0 + (a / 1.7) ** 2))


def _unbounded(n: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    return (-np.inf,) * n, (np.inf,) * n


@dataclass(frozen=True)
class TwoPL:
    r"""Two-parameter logistic model, :math:`P(y=1\mid\theta)=\sigma(a\theta+d)`.

    Both the slope :math:`a` and the intercept :math:`d` are estimated. The IRT difficulty is
    :math:`b=-d/a`.
    """

    name: ClassVar[str] = "2PL"

    @property
    def kernel(self) -> DichotomousKernel:
        """Shared dichotomous kernel."""
        return DichotomousKernel()

    def default_free(self) -> tuple[bool, ...]:
        """Slope and intercept are free."""
        return (True, True)

    def start_values(self, item: np.ndarray, rest: np.ndarray) -> np.ndarray:
        """Return starting values (DESIGN.md §4.10)."""
        a = _slope_start(item, rest)
        return np.array([a, _intercept_start(item.mean(), a)])

    def bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Unbounded."""
        return _unbounded(2)


@dataclass(frozen=True)
class Rasch:
    r"""Rasch model, :math:`P(y=1\mid\theta)=\sigma(\theta+d)` (Rasch, 1960).

    The slope is fixed at 1 and the scale is carried by the latent variance, which is estimated
    by default in a single-group model (DESIGN.md §4.5), as in mirt's ``itemtype="Rasch"``.
    """

    name: ClassVar[str] = "Rasch"

    @property
    def kernel(self) -> DichotomousKernel:
        """Shared dichotomous kernel."""
        return DichotomousKernel()

    def default_free(self) -> tuple[bool, ...]:
        """Slope fixed (at 1), intercept free."""
        return (False, True)

    def start_values(self, item: np.ndarray, rest: np.ndarray) -> np.ndarray:
        """Return starting values; the slope is 1."""
        return np.array([1.0, _intercept_start(item.mean(), 1.0)])

    def bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Unbounded."""
        return _unbounded(2)


def _asymptote_starts(p: float, *, free_upper: bool) -> tuple[float, float]:
    r"""Return starting :math:`(g^{(0)}, u^{(0)})` for proportion correct :math:`p` (DESIGN §15.4).

    :math:`g^{(0)}=\min(0.2,\,p/2)` and :math:`u^{(0)}=\max(0.95,\,(1+p)/2)` (4PL) or 1 (3PL), so
    that :math:`g^{(0)}<p<u^{(0)}` with :math:`p` clipped to :math:`[0.01, 0.99]`.
    """
    p = float(np.clip(p, 0.01, 0.99))
    g = min(0.2, 0.5 * p)
    u = max(0.95, 0.5 * (1.0 + p)) if free_upper else 1.0
    return g, u


def _guessing_start_values(item: np.ndarray, rest: np.ndarray, *, free_upper: bool) -> np.ndarray:
    r"""Return starting :math:`(a, d, g, u)` for 3PL / 4PL items (DESIGN.md §4.10, §15.4).

    :math:`a^{(0)}` as for the 2PL; :math:`d^{(0)}` as for the 2PL but from the proportion
    correct rescaled to the span of the asymptotes, :math:`(p-g^{(0)})/(u^{(0)}-g^{(0)})`.
    """
    p = float(item.mean())
    g, u = _asymptote_starts(p, free_upper=free_upper)
    a = _slope_start(item, rest)
    return np.array([a, _intercept_start((p - g) / (u - g), a), g, u])


_ASYMPTOTE_BOUNDS = ((-np.inf, -np.inf, 0.0, 0.0), (np.inf, np.inf, 1.0, 1.0))


@dataclass(frozen=True)
class ThreePL:
    r"""Three-parameter logistic model, :math:`P(y=1\mid\theta)=g+(1-g)\,\sigma(a\theta+d)`.

    Birnbaum (1968). The slope :math:`a`, intercept :math:`d` and lower asymptote ("guessing")
    :math:`g` are estimated on their natural scale with :math:`0<g<1`; the upper asymptote
    :math:`u` is fixed at 1. Same model and parameter names as mirt's ``itemtype="3PL"`` (mirt
    estimates :math:`g` on the logit scale; the maximum is the same). Shares
    :class:`FourPLKernel` with :class:`FourPL`. The IRT difficulty is :math:`b=-d/a`.
    """

    name: ClassVar[str] = "3PL"

    @property
    def kernel(self) -> FourPLKernel:
        """Shared four-parameter kernel."""
        return FourPLKernel()

    def default_free(self) -> tuple[bool, ...]:
        """Return free flags: ``a``, ``d``, ``g`` free; ``u`` fixed (at 1)."""
        return (True, True, True, False)

    def start_values(self, item: np.ndarray, rest: np.ndarray) -> np.ndarray:
        """Return starting values (DESIGN.md §15.4); ``u`` is 1."""
        return _guessing_start_values(item, rest, free_upper=False)

    def bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Return parameter bounds: ``a``, ``d`` unbounded; ``g``, ``u`` in ``[0, 1]``."""
        return _ASYMPTOTE_BOUNDS


@dataclass(frozen=True)
class FourPL:
    r"""Four-parameter logistic model, :math:`P(y=1\mid\theta)=g+(u-g)\,\sigma(a\theta+d)`.

    Barton & Lord (1981). All of :math:`a, d, g, u` are estimated on their natural scale with
    :math:`0<g<1`, :math:`0<u<1` (and :math:`g<u`). Same model and parameter names as mirt's
    ``itemtype="4PL"``. Shares :class:`FourPLKernel` with :class:`ThreePL`.
    """

    name: ClassVar[str] = "4PL"

    @property
    def kernel(self) -> FourPLKernel:
        """Shared four-parameter kernel."""
        return FourPLKernel()

    def default_free(self) -> tuple[bool, ...]:
        """All four parameters are free."""
        return (True, True, True, True)

    def start_values(self, item: np.ndarray, rest: np.ndarray) -> np.ndarray:
        """Return starting values (DESIGN.md §15.4)."""
        return _guessing_start_values(item, rest, free_upper=True)

    def bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Return parameter bounds: ``a``, ``d`` unbounded; ``g``, ``u`` in ``[0, 1]``."""
        return _ASYMPTOTE_BOUNDS


@dataclass(frozen=True)
class GRM:
    r"""Graded response model (Samejima, 1969) with ``n_categories`` ordered categories ``0..K-1``.

    :math:`P(y\ge k\mid\theta)=\sigma(a\theta+d_k)` with :math:`d_1>\dots>d_{K-1}`; the IRT
    thresholds are :math:`b_k=-d_k/a`. Same parameterization as mirt's ``itemtype="graded"``.
    """

    n_categories: int
    name: ClassVar[str] = "GRM"

    def __post_init__(self) -> None:
        """Validate the number of categories."""
        if self.n_categories < 2:
            raise SpecificationError(f"GRM needs at least 2 categories, got {self.n_categories}.")

    @property
    def kernel(self) -> GradedKernel:
        """Graded kernel with this number of categories."""
        return GradedKernel(self.n_categories)

    def default_free(self) -> tuple[bool, ...]:
        """All parameters are free."""
        return (True,) * self.n_categories

    def start_values(self, item: np.ndarray, rest: np.ndarray) -> np.ndarray:
        r"""Return starting values (DESIGN.md §4.10).

        :math:`a^{(0)}` from the item–rest correlation and
        :math:`d_k^{(0)}=\mathrm{logit}(P(y\ge k))\sqrt{1+(a^{(0)}/1.7)^2}`.
        """
        a = _slope_start(item, rest)
        cum = [float((item >= k).mean()) for k in range(1, self.n_categories)]
        d = [_intercept_start(p, a) for p in cum]
        # keep strictly decreasing even after clipping
        for k in range(1, len(d)):
            d[k] = min(d[k], d[k - 1] - 0.05)
        return np.array([a, *d])

    def bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Unbounded (ordering is enforced by the line search)."""
        return _unbounded(self.n_categories)


def _gpcm_intercept_starts(item: np.ndarray, n_categories: int, a: float) -> list[float]:
    r"""Return starting :math:`d_1,\dots,d_{K-1}` for GPCM/PCM (DESIGN.md §4.10, §15.9).

    Each step :math:`\delta_c^{(0)}=\mathrm{logit}(p_c)\sqrt{1+(a/1.7)^2}` uses the cumulative
    proportion :math:`p_c=\hat P(y\ge c)` (clipped to :math:`[0.01, 0.99]`), and
    :math:`d_k^{(0)}=\sum_{c=1}^{k}\delta_c^{(0)}`. Reduces to :func:`_intercept_start` for
    ``n_categories == 2``.
    """
    steps = [_intercept_start(float((item >= c).mean()), a) for c in range(1, n_categories)]
    return [float(v) for v in np.cumsum(steps)]


@dataclass(frozen=True)
class GPCM:
    r"""Generalized partial credit model (Muraki, 1992) with ``n_categories`` categories ``0..K-1``.

    .. math::
        P(y=k\mid\theta) = \frac{\exp(k\,a\theta + d_k)}{\sum_{c=0}^{K-1}\exp(c\,a\theta + d_c)},
        \qquad d_0 = 0.

    Slope :math:`a` and intercepts :math:`d_1,\dots,d_{K-1}` are estimated with no ordering
    constraint; step difficulties displayed in :attr:`FitResult.items` are
    :math:`b_k=-(d_k-d_{k-1})/a` with :math:`d_0=0`. Same parameterization as mirt's
    ``itemtype="gpcm"`` (Chalmers, 2012). With ``n_categories=2`` this is identical to
    :class:`TwoPL`.
    Shares :class:`GPCMKernel` with :class:`PCM` of the same ``n_categories``.
    """

    n_categories: int
    name: ClassVar[str] = "GPCM"

    def __post_init__(self) -> None:
        """Validate the number of categories."""
        if self.n_categories < 2:
            raise SpecificationError(f"GPCM needs at least 2 categories, got {self.n_categories}.")

    @property
    def kernel(self) -> GPCMKernel:
        """GPCM kernel with this number of categories."""
        return GPCMKernel(self.n_categories)

    def default_free(self) -> tuple[bool, ...]:
        """All parameters are free."""
        return (True,) * self.n_categories

    def start_values(self, item: np.ndarray, rest: np.ndarray) -> np.ndarray:
        """Return starting values (DESIGN.md §4.10, §15.9)."""
        a = _slope_start(item, rest)
        return np.array([a, *_gpcm_intercept_starts(item, self.n_categories, a)])

    def bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Unbounded."""
        return _unbounded(self.n_categories)


@dataclass(frozen=True)
class PCM:
    r"""Partial credit model (Masters, 1982) with ``n_categories`` categories ``0..K-1``.

    .. math::
        P(y=k\mid\theta) = \frac{\exp(k\theta + d_k)}{\sum_{c=0}^{K-1}\exp(c\theta + d_c)},
        \qquad d_0 = 0.

    GPCM with slope fixed at :math:`a=1`; step difficulties are :math:`b_k=-(d_k-d_{k-1})` with
    :math:`d_0=0`. In a single-group model whose items are all :class:`Rasch` or :class:`PCM`, the
    latent variance is estimated by default (DESIGN.md §4.5, §15.8), matching mirt's
    ``itemtype="Rasch"`` on polytomous data. With ``n_categories=2`` this is identical to
    :class:`Rasch`.
    Shares :class:`GPCMKernel` with :class:`GPCM` of the same ``n_categories``.
    """

    n_categories: int
    name: ClassVar[str] = "PCM"

    def __post_init__(self) -> None:
        """Validate the number of categories."""
        if self.n_categories < 2:
            raise SpecificationError(f"PCM needs at least 2 categories, got {self.n_categories}.")

    @property
    def kernel(self) -> GPCMKernel:
        """Shared GPCM kernel with this number of categories."""
        return GPCMKernel(self.n_categories)

    def default_free(self) -> tuple[bool, ...]:
        """Slope fixed (at 1), intercepts free."""
        return (False, *(True,) * (self.n_categories - 1))

    def start_values(self, item: np.ndarray, rest: np.ndarray) -> np.ndarray:
        """Return starting values (DESIGN.md §4.10, §15.9); the slope is 1."""
        return np.array([1.0, *_gpcm_intercept_starts(item, self.n_categories, 1.0)])

    def bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Unbounded."""
        return _unbounded(self.n_categories)


@dataclass(frozen=True)
class Nominal:
    r"""Nominal response model (Bock, 1972) with ``n_categories`` categories ``0..K-1``.

    .. math::
        P(y=k\mid\theta)
        = \frac{\exp(a\,\mathrm{ak}_k\,\theta + d_k)}
               {\sum_{c=0}^{K-1}\exp(a\,\mathrm{ak}_c\,\theta + d_c)},
        \qquad \mathrm{ak}_0 = 0,\quad \mathrm{ak}_{K-1} = K - 1,\quad d_0 = 0.

    Thissen, Cai & Bock (2010) overall-slope × scoring-function parameterization, matching
    mirt's ``itemtype="nominal"`` (Chalmers, 2012; DESIGN.md §16.6). The overall slope :math:`a`
    (or :math:`a_1,\dots,a_D` for multidimensional models), interior scoring coefficients
    :math:`\mathrm{ak}_1,\dots,\mathrm{ak}_{K-2}`, and intercepts :math:`d_1,\dots,d_{K-1}` are
    estimated with no ordering constraint. Fixing :math:`\mathrm{ak}_k=k` reproduces
    :class:`GPCM` identically (and with ``n_categories=2`` there are no free ``ak`` parameters, so
    ``Nominal(2)`` equals :class:`GPCM`\(2\) / :class:`TwoPL`).
    """

    n_categories: int
    name: ClassVar[str] = "Nominal"

    def __post_init__(self) -> None:
        """Validate the number of categories."""
        if self.n_categories < 2:
            raise SpecificationError(
                f"Nominal needs at least 2 categories, got {self.n_categories}."
            )

    @property
    def kernel(self) -> NominalKernel:
        """Nominal kernel with this number of categories."""
        return NominalKernel(self.n_categories)

    def default_free(self) -> tuple[bool, ...]:
        """All parameters are free."""
        return (True,) * (2 * self.n_categories - 2)

    def start_values(self, item: np.ndarray, rest: np.ndarray) -> np.ndarray:
        """Return starting values at the GPCM point ``ak_k = k`` (DESIGN.md §4.10, §16.6)."""
        a = _slope_start(item, rest)
        ak = [float(k) for k in range(1, self.n_categories - 1)]
        return np.array([a, *ak, *_gpcm_intercept_starts(item, self.n_categories, a)])

    def bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Unbounded."""
        return _unbounded(2 * self.n_categories - 2)


# --------------------------------------------------------------------------------------------
# User-defined item models (DESIGN.md §20)
# --------------------------------------------------------------------------------------------

BUILTIN_ITEM_MODELS: tuple[type[Any], ...] = (
    TwoPL,
    Rasch,
    ThreePL,
    FourPL,
    GRM,
    GPCM,
    PCM,
    Nominal,
)
"""Item-model classes defined by flexpyirt."""

BUILTIN_KERNELS: tuple[type[Any], ...] = (
    DichotomousKernel,
    FourPLKernel,
    GradedKernel,
    GPCMKernel,
    NominalKernel,
)
"""Kernel classes defined by flexpyirt."""

BUILTIN_ITEM_MODEL_NAMES: frozenset[str] = frozenset(m.name for m in BUILTIN_ITEM_MODELS)


def is_builtin_item_model(item_model: ItemModel) -> bool:
    """Return whether ``item_model`` is one of flexpyirt's own item models."""
    return type(item_model) in BUILTIN_ITEM_MODELS


def check_item_model(item: str, item_model: ItemModel) -> None:
    """Check that a user-defined ``item_model`` keeps the contract of DESIGN.md §20.

    Built-in item models are not checked. Raises :class:`SpecificationError` naming ``item``.
    """
    if is_builtin_item_model(item_model):
        return
    where = f"item {item!r} ({type(item_model).__name__})"
    name = getattr(type(item_model), "name", None)
    if not isinstance(name, str) or not name:
        raise SpecificationError(f"Item model of {where} needs a non-empty class attribute 'name'.")
    if name in BUILTIN_ITEM_MODEL_NAMES:
        raise SpecificationError(f"Item model of {where} reuses the built-in name {name!r}.")
    try:
        kernel = item_model.kernel
        hash(kernel)
    except TypeError as e:
        raise SpecificationError(f"The kernel of {where} must be hashable: {e}") from e
    if kernel.n_factors != 1:
        raise SpecificationError(
            f"The kernel of {where} must be unidimensional (n_factors == 1); multidimensional "
            "models call kernel.with_factors()."
        )
    params = tuple(kernel.param_names)
    if len(set(params)) != len(params):
        raise SpecificationError(f"The kernel of {where} has duplicated param_names {params}.")
    if tuple(kernel.slope_params) != params[:1]:
        raise SpecificationError(
            f"The kernel of {where} must list exactly one slope, first: slope_params "
            f"{tuple(kernel.slope_params)} != param_names[:1] {params[:1]}."
        )
    unknown = [p for p in kernel.intercept_params if p not in params[1:]]
    if unknown:
        raise SpecificationError(
            f"intercept_params {unknown} of {where} are not non-slope param_names."
        )
    if int(kernel.n_categories) < 2:
        raise SpecificationError(f"The kernel of {where} needs n_categories >= 2.")
    free = tuple(item_model.default_free())
    lower, upper = item_model.bounds()
    for label, seq in (("default_free()", free), ("bounds()[0]", lower), ("bounds()[1]", upper)):
        if len(seq) != len(params):
            raise SpecificationError(
                f"{label} of {where} has {len(seq)} entries; param_names has {len(params)}."
            )
    if not all(lo < hi for lo, hi in zip(lower, upper, strict=True)):
        raise SpecificationError(f"bounds() of {where} need lower < upper for every parameter.")


ItemModelToDict = Callable[[Any], Mapping[str, Any]]
ItemModelFromDict = Callable[[Mapping[str, Any]], Any]

_JSON_FIELD_TYPES = (bool, int, float, str)


@dataclass(frozen=True)
class _Registration:
    cls: type[Any]
    to_dict: ItemModelToDict
    from_dict: ItemModelFromDict


_REGISTRY: dict[str, _Registration] = {}


def registered_item_model(name: str) -> _Registration | None:
    """Return the JSON registration of a user-defined item model ``name`` (or ``None``)."""
    return _REGISTRY.get(name)


def registration_for(item_model: ItemModel) -> _Registration | None:
    """Return the JSON registration of ``item_model``'s class (or ``None``)."""
    reg = _REGISTRY.get(getattr(type(item_model), "name", ""))
    return reg if reg is not None and reg.cls is type(item_model) else None


def _dataclass_to_dict(item_model: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in dataclasses.fields(item_model):
        if not f.init:
            continue
        value = getattr(item_model, f.name)
        if not isinstance(value, _JSON_FIELD_TYPES) or (
            isinstance(value, float) and not math.isfinite(value)
        ):
            raise SpecificationError(
                f"Field {f.name!r} of {type(item_model).__name__} is {value!r}; the default JSON "
                "encoding takes bool, int, finite float and str fields only. Pass to_dict= and "
                "from_dict= to register_item_model()."
            )
        out[f.name] = value
    return out


def register_item_model(
    cls: type[Any],
    *,
    to_dict: ItemModelToDict | None = None,
    from_dict: ItemModelFromDict | None = None,
) -> type[Any]:
    """Register a user-defined item model so that fits using it can be saved as JSON.

    :meth:`FitResult.to_json` stores an item model as ``{"type": cls.name, **to_dict(model)}`` and
    :meth:`FitResult.from_json` rebuilds it with ``from_dict(fields)`` (the stored object without
    ``"type"``). The defaults handle a dataclass whose ``__init__`` fields are ``bool``, ``int``,
    finite ``float`` or ``str``: ``to_dict`` returns those fields and ``from_dict`` is
    ``cls(**fields)``. Registration lasts for the Python session; register the class again (for
    example in the module that defines it) before loading a saved fit in a new session.
    Registering another class with the same ``__qualname__`` under the same name replaces the
    earlier one (a re-run notebook cell). Usable as a class decorator.

    Parameters
    ----------
    cls : type
        The item-model class (implements :class:`ItemModel`); ``cls.name`` is the JSON ``"type"``.
    to_dict : callable, optional
        ``model -> mapping`` of JSON-serializable values (without the key ``"type"``).
    from_dict : callable, optional
        ``mapping -> model``, the inverse of ``to_dict``.

    Returns
    -------
    type
        ``cls`` unchanged.

    Raises
    ------
    SpecificationError
        If ``cls.name`` is missing or names a built-in model, if another class is already
        registered under ``cls.name`` (with another ``__qualname__``), or if the default encoding is
        used for a non-dataclass.
    """
    name = getattr(cls, "name", None)
    if not isinstance(name, str) or not name:
        raise SpecificationError(f"{cls!r} needs a non-empty class attribute 'name'.")
    if name in BUILTIN_ITEM_MODEL_NAMES or cls in BUILTIN_ITEM_MODELS:
        raise SpecificationError(f"{name!r} is a built-in item model and is already registered.")
    if (to_dict is None) != (from_dict is None):
        raise SpecificationError("Pass both to_dict= and from_dict=, or neither.")
    if to_dict is None or from_dict is None:
        if not dataclasses.is_dataclass(cls):
            raise SpecificationError(
                f"{cls.__name__} is not a dataclass; pass to_dict= and from_dict= to "
                "register_item_model()."
            )
        to_dict = _dataclass_to_dict

        def from_dict(fields: Mapping[str, Any]) -> Any:
            return cls(**fields)

    existing = _REGISTRY.get(name)
    if existing is not None and existing.cls.__qualname__ != cls.__qualname__:
        # A class of the same qualified name replaces the earlier one (a re-run notebook cell).
        raise SpecificationError(
            f"Item model name {name!r} is already registered for {existing.cls!r}."
        )
    _REGISTRY[name] = _Registration(cls=cls, to_dict=to_dict, from_dict=from_dict)
    return cls
