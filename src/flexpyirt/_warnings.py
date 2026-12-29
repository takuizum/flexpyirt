"""Warnings that point at the user's code (DESIGN.md §44, item 7)."""

from __future__ import annotations

import os
import warnings

__all__ = ["warn_user"]

_PACKAGE_PREFIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "")
"""Directory of the package with a trailing separator, so that ``flexpyirt_x/`` does not match."""


def warn_user(message: str, category: type[Warning]) -> None:
    """Emit a warning at the line outside flexpyirt that led to it.

    A numeric ``stacklevel`` has to count every internal frame, including the wrapper of
    :func:`flexpyirt._precision.full_precision`. This skips the frames of the package instead, so
    neither a decorator nor a helper function changes where the warning points.

    Parameters
    ----------
    message : str
        Text of the warning.
    category : type of Warning
        Class of the warning.
    """
    warnings.warn(message, category, skip_file_prefixes=(_PACKAGE_PREFIX,))
