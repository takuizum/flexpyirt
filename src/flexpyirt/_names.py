"""Validation of user-facing item names (DESIGN.md §15.51, #285)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from flexpyirt.errors import SpecificationError

_MAX_SHOWN = 5


def require_str_names(labels: Iterable[Any], *, what: str, hint: str) -> list[str]:
    """Return ``labels`` as a list, raising if any label is not a ``str``.

    Item names are compared by exact string equality across the API, so non-``str`` labels
    (``int``, tuples from a ``MultiIndex``, ...) are rejected rather than converted with
    ``str()``: a silent conversion would make ``1`` and ``"1"`` the same item.

    Parameters
    ----------
    labels : iterable
        Candidate names (``numpy.str_`` is accepted; it subclasses ``str``).
    what : str
        What the labels are, for the message (e.g. ``"Response data column labels"``).
    hint : str
        How to convert them, for the message (e.g. ``"df.rename(columns=str)"``).

    Raises
    ------
    SpecificationError
        If any label is not a ``str``.
    """
    out = list(labels)
    bad = [label for label in out if not isinstance(label, str)]
    if bad:
        shown = ", ".join(f"{label!r} ({type(label).__name__})" for label in bad[:_MAX_SHOWN])
        more = f" and {len(bad) - _MAX_SHOWN} more" if len(bad) > _MAX_SHOWN else ""
        raise SpecificationError(
            f"{what} must be str; got non-str labels {shown}{more}. "
            f"Convert them first, e.g. {hint}."
        )
    return [str(label) for label in out]
