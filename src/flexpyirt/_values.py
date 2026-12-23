"""Conversion of user-facing numeric data: responses, weights, covariates (DESIGN.md §15.58)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from flexpyirt._names import unmask
from flexpyirt.errors import SpecificationError


def _parse(value: Any) -> float | None:
    """Return one cell as a float, or None if it is not a number.

    Numeric strings are read as numbers; ``"nan"`` and ``"inf"``, which ``float`` accepts, are not.
    """
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if isinstance(value, (str, bytes)) and not np.isfinite(number):
        return None
    return number


def _is_numeric(dtype: Any) -> bool:
    is_type = pd.api.types
    return bool(is_type.is_numeric_dtype(dtype) and not is_type.is_complex_dtype(dtype))


def _column(values: pd.Series, *, what: str) -> np.ndarray:
    """Return one column as floats with NaN for missing values."""
    if _is_numeric(values.dtype):
        if isinstance(values.dtype, np.dtype):
            return values.to_numpy(dtype=float)
        return values.to_numpy(dtype=float, na_value=np.nan)
    cells = values.astype(object).to_numpy()
    try:
        codes, distinct = pd.factorize(cells)  # missing values have code -1
    except TypeError:  # unhashable cells
        codes, distinct = np.where(pd.isna(cells), -1, np.arange(len(cells))), cells
    parsed = [_parse(cell) for cell in distinct]
    bad = [code for code, number in enumerate(parsed) if number is None]
    if bad:
        rows = np.flatnonzero(np.isin(codes, bad))
        cell = cells[rows[0]]
        more = f" (and {len(rows) - 1} more such values)" if len(rows) > 1 else ""
        raise SpecificationError(
            f"{what} must be numeric, but row {rows[0]} (counting from 0) is {cell!r} "
            f"({type(cell).__name__}){more}. Missing values are NaN or None, not a string."
        )
    lookup = np.array([*parsed, np.nan], dtype=float)
    return np.asarray(lookup[codes])


def to_frame(data: Any) -> Any:
    """Return a polars (or other non-pandas) DataFrame as a pandas one, other data unchanged.

    Polars columns go through NumPy, because ``polars.DataFrame.to_pandas`` needs pyarrow.
    """
    if isinstance(data, pd.DataFrame) or not hasattr(data, "to_pandas"):
        return data
    if hasattr(data, "get_columns"):
        return pd.DataFrame({column.name: column.to_numpy() for column in data.get_columns()})
    return data.to_pandas()


def to_float_array(data: Any, *, what: str, columns: Sequence[str] | None = None) -> np.ndarray:
    """Return ``data`` as a float array with NaN for missing values.

    Booleans and numeric strings are read as numbers. Missing values are None, NaN, ``pandas.NA``,
    NaT, polars nulls and masked entries.

    Parameters
    ----------
    data : DataFrame, Series or array-like
        Numeric data. The shape is kept and not checked.
    what : str
        What the data are, for the message (e.g. ``"weights="``).
    columns : sequence of str, optional
        What each column of two-dimensional data is, for the message, in place of ``what``.

    Raises
    ------
    SpecificationError
        If a value is neither a number nor missing; the message gives its column, row and type.
    """
    if isinstance(data, pd.DataFrame):
        if all(isinstance(t, np.dtype) and _is_numeric(t) for t in data.dtypes):
            return data.to_numpy(dtype=float)
        parts = [data.iloc[:, j] for j in range(data.shape[1])]
    else:
        if isinstance(data, pd.Series):
            return _column(data, what=what)
        array = as_cells(data)
        if array.dtype.kind in "biuf":
            return np.asarray(array, dtype=float)
        if array.ndim != 2:
            flat = _column(pd.Series(array.reshape(-1)), what=what)
            return flat.reshape(array.shape)
        parts = [pd.Series(array[:, j]) for j in range(array.shape[1])]
    labels = [f"{what} column {j}" for j in range(len(parts))] if columns is None else columns
    out = [_column(part, what=label) for part, label in zip(parts, labels, strict=True)]
    return np.column_stack(out) if out else np.empty((len(data), 0))


def as_cells(data: Any) -> np.ndarray:
    """Return an array-like as an array, keeping the original cells unless all are numbers.

    ``numpy.asarray([[0, None], ["1", 1]])`` would turn some cells into other types. Masked
    entries become None.
    """
    if isinstance(data, np.ma.MaskedArray):
        return unmask(data)
    if hasattr(data, "to_numpy"):
        data = data.to_numpy()
    if isinstance(data, np.ndarray):
        return data
    try:
        array = np.asarray(data)
    except ValueError:  # rows of different lengths
        return np.asarray(data, dtype=object)
    return array if array.dtype.kind in "biuf" else np.asarray(data, dtype=object)
