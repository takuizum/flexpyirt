"""Validation of user-facing names and labels (DESIGN.md §15.51, §15.57, §15.58)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from flexpyirt.errors import SpecificationError

_MAX_SHOWN = 5


def _show(labels: list[Any]) -> str:
    """List labels with their types, e.g. ``1 (int), '1' (str)``."""
    shown = ", ".join(f"{label!r} ({type(label).__name__})" for label in labels[:_MAX_SHOWN])
    more = f" and {len(labels) - _MAX_SHOWN} more" if len(labels) > _MAX_SHOWN else ""
    return shown + more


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
        raise SpecificationError(
            f"{what} must be str; got non-str labels {_show(bad)}. Convert them first, e.g. {hint}."
        )
    return [str(label) for label in out]


def _identity(label: Any) -> tuple[type, Any]:
    """Return a key that is equal for two labels meaning the same thing.

    NumPy scalars count as their Python value (``numpy.int64(1)`` is ``1``), while ``1``, ``1.0``,
    ``True`` and ``"1"``, some of which Python calls equal, stay different.
    """
    value = label.item() if isinstance(label, np.generic) else label
    for kind in (str, bool, int, float):
        if isinstance(value, kind):
            return kind, value
    return type(value), value


def is_missing(value: Any) -> bool:
    """Whether one value is missing: None, NaN, ``pandas.NA`` or NaT (never a string)."""
    return bool(pd.api.types.is_scalar(value) and pd.isna(value))


def names_of(labels: Iterable[Any], *, what: str, noun: str) -> list[str]:
    """Return the name (the label as a string) of each label, raising if two collide.

    Labels are matched by name, so the integer label ``1`` is the group ``"1"``. Different labels
    with one name (``1`` and ``"1"``) would silently become one. Repeated labels are kept.

    Parameters
    ----------
    labels : iterable
        Hashable labels, normally the distinct ones.
    what : str
        Where the labels come from, for the message (e.g. ``"group="``).
    noun : str
        What a label names, for the message (e.g. ``"group"``).

    Raises
    ------
    SpecificationError
        If different labels have the same name, or a label is missing.
    """
    originals = list(labels)
    if any(is_missing(label) for label in originals):
        raise SpecificationError(f"{what} has missing labels (NaN or None).")
    column = np.empty(len(originals), dtype=object)
    for i, label in enumerate(originals):
        column[i] = label
    names: list[str] = column.astype(str).tolist()
    by_name: dict[str, dict[tuple[type, Any], Any]] = {}
    for name, label in zip(names, originals, strict=True):
        by_name.setdefault(name, {}).setdefault(_identity(label), label)
    for name, distinct in by_name.items():
        if len(distinct) > 1:
            raise SpecificationError(
                f"{what} has different labels that all become the {noun} name {name!r}: "
                f"{_show(list(distinct.values()))}. Labels are matched by str(label): convert "
                f"the labels to str first if they are one {noun}, or rename one if they are not."
            )
    return names


def unmask(data: np.ma.MaskedArray[Any, Any]) -> np.ndarray:
    """Return a masked array as an object array with None in the masked entries."""
    out = np.ma.getdata(data).astype(object)
    out[np.ma.getmaskarray(data)] = None
    return out


def label_array(labels: Any) -> np.ndarray:
    """Return ``labels`` as an array that keeps the original labels.

    ``numpy.asarray([1, "1"])`` already turns the integer into a string (and ``[1, True]`` into
    ``[1, 1]``), so a list or tuple of mixed types becomes an object array instead.
    """
    if isinstance(labels, np.ma.MaskedArray):
        return unmask(labels)
    if hasattr(labels, "to_numpy"):
        return np.asarray(labels.to_numpy())
    if isinstance(labels, (list, tuple)) and len(set(map(type, labels))) > 1:
        return np.asarray(labels, dtype=object)
    return np.asarray(labels)


def encode_labels(
    labels: np.ndarray, *, what: str, noun: str, reject_equal: bool = False
) -> tuple[np.ndarray, list[str], list[Any]]:
    """Code one-dimensional ``labels`` by name, in order of first appearance.

    Returns the codes, the distinct names and one original label per name (DESIGN.md §15.57).
    ``reject_equal`` is for labels that are not checked against declared names: there ``1``,
    ``1.0`` and ``True``, equal in Python but with different names, would silently be separate.

    Raises
    ------
    SpecificationError
        If a label is missing (NaN, None, NA, NaT) or unhashable, if different labels have the
        same name, or (``reject_equal``) if equal labels have different types.
    """
    if np.any(pd.isna(labels)):
        raise SpecificationError(f"{what} has missing labels (NaN or None).")
    distinct: list[Any]
    if labels.dtype == object:
        values = labels.tolist()
        # Keyed by type too: 1 == 1.0 == True as dictionary keys.
        keys = list(zip(map(type, values), values, strict=True))
        try:
            position = {key: i for i, key in enumerate(dict.fromkeys(keys))}
        except TypeError as exc:
            raise SpecificationError(f"{what} has labels that are not hashable: {exc}.") from exc
        rows = np.fromiter((position[key] for key in keys), dtype=np.int64, count=len(keys))
        distinct = [value for _, value in position]
        names = names_of(distinct, what=what, noun=noun)
    else:
        # One dtype, so different labels have different names.
        uniques, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
        order = np.argsort(first)
        rank = np.empty(order.size, dtype=np.int64)
        rank[order] = np.arange(order.size)
        rows = rank[inverse.reshape(-1)]
        distinct = list(uniques[order])
        names = uniques[order].astype(str).tolist()
    index = {name: i for i, name in enumerate(dict.fromkeys(names))}
    originals = dict(zip(reversed(names), reversed(distinct), strict=True))
    code_of = np.array([index[name] for name in names], dtype=np.int64)
    kept = [originals[name] for name in index]
    if reject_equal and len(set(kept)) < len(kept):
        first_seen: dict[Any, Any] = {}
        pairs = [(first_seen.setdefault(label, label), label) for label in kept]
        equal = next([a, b] for a, b in pairs if a is not b)
        raise SpecificationError(
            f"{what} has labels that are equal but of different types: {_show(equal)}. "
            f"Convert the labels to one type first."
        )
    return code_of[rows], list(index), kept
