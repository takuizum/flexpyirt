"""Floating-point precision of the computations (DESIGN.md §44).

flexpyirt computes in the precision of JAX's default float dtype: ``float64`` when
``jax_enable_x64`` is on, ``float32`` when it is off (JAX's own default). The library never changes
this global setting (CLAUDE.md, principle 4). :func:`check_precision` runs at the entry of
:func:`flexpyirt.fit` and the other public functions that compute with JAX; it emits a
:class:`~flexpyirt.errors.PrecisionWarning` once per process when the computation runs in
``float32``, and once when it runs in ``float64`` on a GPU or TPU, where ``float64`` is slow.
The same functions are wrapped in :func:`full_precision`, which runs them under
``jax.default_matmul_precision("highest")``: JAX's default ``float32`` contraction precision on a
GPU (TF32 on Ampere and later) or a TPU (bfloat16 passes) is too coarse for the EM to converge.
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable
from typing import Any, Literal

import jax
import numpy as np

from flexpyirt.errors import PrecisionWarning

__all__ = [
    "MATMUL_PRECISION",
    "check_precision",
    "float_dtype",
    "full_precision",
    "tiny_floor",
    "x64_enabled",
]

MATMUL_PRECISION = "highest"
"""Contraction precision of every public function (``jax_default_matmul_precision``)."""

_FLOAT32_MESSAGE = (
    "JAX is running in 32-bit mode (jax_enable_x64 is off), so flexpyirt computes in float32. "
    "Estimates agree with float64 to about the EM tolerance on typical models, but the R mirt "
    "validation applies to float64 only. For float64, call "
    '`jax.config.update("jax_enable_x64", True)` before creating any JAX arrays (or set '
    "JAX_ENABLE_X64=1)."
)
_ACCELERATOR_MESSAGE = (
    "flexpyirt is computing in float64 on a {backend} ({device}). float64 is much slower than "
    "float32 on most GPUs and is emulated on TPUs. Unless you need float64 (for example to "
    "reproduce R mirt to many digits), consider float32: start Python without "
    'jax.config.update("jax_enable_x64", True) (JAX_ENABLE_X64 unset).'
)

_warned: set[str] = set()
"""Warnings already emitted in this process (``"float32"``, ``"accelerator"``)."""


def x64_enabled() -> bool:
    """Return whether JAX currently uses 64-bit floating point.

    Returns
    -------
    bool
        ``True`` if a NumPy ``float64`` request is kept as ``float64`` by JAX.
    """
    return bool(jax.dtypes.canonicalize_dtype(np.float64) == np.dtype(np.float64))


def float_dtype() -> Literal["float64", "float32"]:
    """Return the name of the float dtype flexpyirt computes in (JAX's default float dtype).

    Returns
    -------
    {"float64", "float32"}
        ``"float64"`` when ``jax_enable_x64`` is on, else ``"float32"``.
    """
    return "float64" if x64_enabled() else "float32"


def tiny_floor(dtype: Any) -> float:
    """Return the positive floor that guards a ``log`` in ``dtype``.

    ``1e-300`` in ``float64`` (the historical value, so ``float64`` results are unchanged) and the
    smallest normal number of any other float dtype, in which ``1e-300`` would round to 0.

    Parameters
    ----------
    dtype : dtype-like
        A floating-point dtype.

    Returns
    -------
    float
    """
    dt = np.dtype(dtype)
    return 1e-300 if dt == np.float64 else float(np.finfo(dt).tiny)


def check_precision(*, stacklevel: int = 3) -> Literal["float64", "float32"]:
    """Return the compute dtype and emit the one-time precision warnings (DESIGN.md §44).

    Parameters
    ----------
    stacklevel : int, default 3
        ``stacklevel`` of the warning (3 points at the caller of the public function).

    Returns
    -------
    {"float64", "float32"}
        The value of :func:`float_dtype`.

    Warns
    -----
    PrecisionWarning
        Once per process when JAX runs in 32-bit mode, and once per process when JAX runs in
        64-bit mode on a backend other than the CPU (GPU or TPU).
    """
    dtype = float_dtype()
    if dtype == "float32":
        if "float32" not in _warned:
            _warned.add("float32")
            warnings.warn(_FLOAT32_MESSAGE, PrecisionWarning, stacklevel=stacklevel)
        return dtype
    backend = jax.default_backend()
    if backend != "cpu" and "accelerator" not in _warned:
        _warned.add("accelerator")
        devices = jax.devices()
        device = str(getattr(devices[0], "device_kind", backend)) if devices else backend
        warnings.warn(
            _ACCELERATOR_MESSAGE.format(backend=backend.upper(), device=device),
            PrecisionWarning,
            stacklevel=stacklevel,
        )
    return dtype


def full_precision[**P, R](func: Callable[P, R]) -> Callable[P, R]:
    """Run ``func`` with full-precision matrix products (DESIGN.md §44).

    JAX's default precision of ``float32`` ``dot``, ``matmul`` and ``einsum`` lets the backend use
    fewer bits: TF32 (10-bit mantissa) on NVIDIA Ampere and later GPUs and bfloat16 passes on TPUs.
    That error, about ``1e-3`` relative, is far above the EM tolerance, so the EM stalls or stops
    early. Every public function that computes with JAX is wrapped in
    ``jax.default_matmul_precision("highest")``. It has no effect on ``float64`` (always full
    precision) or on the CPU, and it does not change the user's global setting.

    Parameters
    ----------
    func : callable
        A public function.

    Returns
    -------
    callable
        ``func`` run under ``jax.default_matmul_precision(MATMUL_PRECISION)``.
    """

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        with jax.default_matmul_precision(MATMUL_PRECISION):
            return func(*args, **kwargs)

    return wrapper
