"""Warning emitted by the experimental estimators."""

from __future__ import annotations

from flexpyirt.errors import FlexpyirtWarning

__all__ = ["ExperimentalWarning"]


class ExperimentalWarning(FlexpyirtWarning):
    """A function of :mod:`flexpyirt.experimental` was called.

    Its API may change without a deprecation period, and it has not yet passed every validation
    check required of the rest of the library (DESIGN.md §43).
    """
