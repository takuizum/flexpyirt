"""Validation of user-facing item names (§15.51, #285) and group labels (§15.57, #290)."""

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


def group_names_of(labels: Iterable[Any], *, what: str) -> list[str]:
    """Return the group name (the label as a string) of each label, raising if two collide.

    Groups are matched by name, so the integer label ``1`` is the group ``"1"``. Different labels
    with one name (``1`` and ``"1"``) would silently become one group.

    Parameters
    ----------
    labels : iterable
        Hashable labels, normally the distinct ones.
    what : str
        Where the labels come from, for the message (e.g. ``"group="``).

    Raises
    ------
    SpecificationError
        If different labels have the same name.
    """
    originals = list(labels)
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
                f"{what} has different labels that all become the group name {name!r}: "
                f"{_show(list(distinct.values()))}. Groups are matched by str(label): convert "
                "the labels to str first if they are one group, or rename one if they are not."
            )
    return names


def group_label_array(group: Any) -> np.ndarray:
    """Return ``group`` as an array that keeps the original labels.

    ``numpy.asarray([1, "1"])`` already turns the integer into a string (and ``[1, True]`` into
    ``[1, 1]``), so a list or tuple of mixed types becomes an object array instead.
    """
    if hasattr(group, "to_numpy"):
        return np.asarray(group.to_numpy())
    if isinstance(group, (list, tuple)) and len(set(map(type, group))) > 1:
        return np.asarray(group, dtype=object)
    return np.asarray(group)


def encode_group_labels(
    labels: np.ndarray, *, what: str
) -> tuple[np.ndarray, list[str], list[Any]]:
    """Code one-dimensional ``labels`` by group name, in order of first appearance.

    Returns the codes, the distinct names and one original label per name (DESIGN.md §15.57).

    Raises
    ------
    SpecificationError
        If a label is missing (NaN, None, NA, NaT) or unhashable, or if different labels have the
        same name.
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
        names = group_names_of(distinct, what=what)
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
    return code_of[rows], list(index), [originals[name] for name in index]
