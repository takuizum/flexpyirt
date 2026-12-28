"""Exception and warning classes raised by flexpyirt.

All errors raised intentionally by the library derive from :class:`FlexpyirtError`, and all
warnings from :class:`FlexpyirtWarning`, so callers can catch them as a family (DESIGN.md §10).

The classes shared with flexpyctt (``SpecificationError`` and the warnings) are defined there and
re-exported here; ``FlexpyirtError`` and ``FlexpyirtWarning`` are flexpyctt's base classes under
flexpyirt's names, so catching them also catches what a flexpyctt function raises
(DESIGN.md §16.18).
"""

from __future__ import annotations

from flexpyctt.errors import (
    ConvergenceWarning,
    FlexpycttError,
    FlexpycttWarning,
    HeywoodWarning,
    NotPositiveDefiniteWarning,
    SpecificationError,
)

__all__ = [
    "ConvergenceWarning",
    "FixedLatentWarning",
    "FlexpyirtError",
    "FlexpyirtWarning",
    "HeywoodWarning",
    "IdentificationError",
    "MissingDependencyError",
    "NotPositiveDefiniteWarning",
    "PrecisionError",
    "PrecisionWarning",
    "ScreeningWarning",
    "SpecificationError",
]


FlexpyirtError = FlexpycttError
"""Base class for all errors raised by flexpyirt (``flexpyctt.FlexpycttError``)."""

FlexpyirtWarning = FlexpycttWarning
"""Base class for all warnings emitted by flexpyirt (``flexpyctt.FlexpycttWarning``)."""


class IdentificationError(FlexpyirtError, ValueError):
    """The model is not identified.

    Example: freeing the mean and variance of a focal group without any anchor item. Raised before
    estimation starts.
    """


class MissingDependencyError(FlexpyirtError, ImportError):
    """An optional dependency needed by the called function is not installed.

    Example: a function of :mod:`flexpyirt.plotting` without matplotlib (install
    ``flexpyirt[plot]``). ``import flexpyirt`` never needs the optional dependencies.
    """


class PrecisionError(FlexpyirtError, RuntimeError):
    """64-bit floating point is not enabled in JAX.

    No longer raised: since flexpyirt computes in ``float32`` when ``jax_enable_x64`` is off
    (DESIGN.md §44), this class is kept only so that existing ``except PrecisionError`` clauses
    still import.
    """


class PrecisionWarning(FlexpyirtWarning):
    """The precision of the computation may not be the one you want (DESIGN.md §44).

    Emitted once per process: when JAX runs in 32-bit mode (``jax_enable_x64`` off), so
    flexpyirt computes in ``float32``; and when it computes in ``float64`` on a GPU or TPU,
    where ``float32`` is usually much faster. flexpyirt never changes ``jax_enable_x64`` itself.
    """


class FixedLatentWarning(FlexpyirtWarning):
    """Item parameters are fixed, but the latent mean or variance is fixed too (DESIGN.md §52).

    Fixed item parameters (FIPC) already set the scale, so a reference group left at its fixed
    mean and variance (by default :math:`N(0, 1)`) is a restriction on the population, not an
    identification constraint. Free them with ``with_latent(Normal.free())``.
    """


class ScreeningWarning(FlexpyirtWarning):
    """Common-item purification stopped while kept anchor items were still flagged.

    Emitted by :func:`flexpyirt.screen_common_items` when ``max_iter`` removal steps are used up or
    a removal would take the anchor set below ``min_items`` (DESIGN.md §22).
    """
