"""Progress lines on ``sys.stderr`` for long-running loops (DESIGN.md §28).

Pure host-side Python: nothing here is traced. EM reports from inside ``jax.jit`` through
:func:`em_iteration`, a module-level function passed to ``jax.debug.callback``; it forwards to the
reporter that ``fit()`` registered with :func:`em_reporter`.
"""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from flexpyirt.errors import SpecificationError

__all__ = ["ProgressLine", "check_progress", "em_iteration", "em_reporter", "progress_line"]

_MIN_INTERVAL = 0.1
"""Seconds between two rewrites of a status line (the last state is always written)."""


def check_progress(value: object) -> None:
    """Raise :class:`SpecificationError` unless ``value`` is a bool."""
    if not isinstance(value, bool):
        raise SpecificationError(f"progress must be a bool, got {type(value).__name__}.")


class ProgressLine:
    """One status line on ``sys.stderr``, rewritten in place with a carriage return.

    ``sys.stderr`` is looked up at every write so that redirected or captured streams (pytest,
    Jupyter) receive the output.
    """

    def __init__(self, label: str, *, enabled: bool = True) -> None:
        self.label = label
        self.enabled = enabled
        self._width = 0
        self._last_write = 0.0
        self._pending: str | None = None
        self._start = time.perf_counter()
        self._lock = threading.Lock()

    @property
    def elapsed(self) -> float:
        """Seconds since the line was created."""
        return time.perf_counter() - self._start

    def _write(self, text: str, *, end: str = "") -> None:
        line = f"{self.label}: {text}"
        pad = " " * max(0, self._width - len(line))
        stream = sys.stderr
        stream.write(f"\r{line}{pad}{end}")
        stream.flush()
        self._width = 0 if end else len(line)
        self._last_write = time.perf_counter()

    def update(self, text: str, *, force: bool = False) -> None:
        """Show ``text``; skipped (but remembered) if the last write was under 0.1 s ago."""
        if not self.enabled:
            return
        with self._lock:
            if force or time.perf_counter() - self._last_write >= _MIN_INTERVAL:
                self._write(text)
                self._pending = None
            else:
                self._pending = text

    def flush(self) -> None:
        """Write a status that :meth:`update` held back."""
        if not self.enabled:
            return
        with self._lock:
            if self._pending is not None:
                self._write(self._pending)
                self._pending = None

    def close(self, text: str) -> None:
        """Replace the status with the summary ``text`` and end the line."""
        if not self.enabled:
            return
        with self._lock:
            self._pending = None
            self._write(f"{text} ({self.elapsed:.1f} s)", end="\n")


@contextmanager
def progress_line(label: str, *, enabled: bool) -> Iterator[ProgressLine]:
    """Yield a :class:`ProgressLine`; if the block raises, end the line before the traceback."""
    line = ProgressLine(label, enabled=enabled)
    try:
        yield line
    except BaseException:
        if enabled and line._width:
            sys.stderr.write("\n")
            sys.stderr.flush()
        raise


class _EMReporter:
    """Formats EM iterations for one ``fit()`` call."""

    def __init__(self, line: ProgressLine, *, max_iter: int, tol: float, squarem: bool) -> None:
        self.line = line
        self.max_iter = max_iter
        self.tol = tol
        self.squarem = squarem
        self.last_iter = 0

    def iteration(
        self, it: int, loglik: float, log_posterior: float, change: float, n_evals: int
    ) -> None:
        if it <= self.last_iter:  # stale or repeated callback
            return
        self.last_iter = it
        parts = [f"iter {it}/{self.max_iter}", f"log-lik {loglik:.4f}"]
        if log_posterior != loglik:  # priors attached
            parts.append(f"log-post {log_posterior:.4f}")
        parts.append(f"max change {change:.2e} (tol {self.tol:.0e})")
        if self.squarem:
            parts.append(f"EM maps {n_evals}")
        self.line.update("  ".join(parts), force=it == 1)


_EM_REPORTERS: list[_EMReporter] = []
_EM_LOCK = threading.Lock()


@contextmanager
def em_reporter(
    line: ProgressLine, *, max_iter: int, tol: float, squarem: bool
) -> Iterator[_EMReporter]:
    """Register the reporter that :func:`em_iteration` forwards to while the block runs."""
    reporter = _EMReporter(line, max_iter=max_iter, tol=tol, squarem=squarem)
    with _EM_LOCK:
        _EM_REPORTERS.append(reporter)
    try:
        yield reporter
    finally:
        with _EM_LOCK:
            _EM_REPORTERS.remove(reporter)
        line.flush()


def em_iteration(it: Any, loglik: Any, log_posterior: Any, change: Any, n_evals: Any) -> None:
    """Host callback for ``jax.debug.callback`` inside the EM loop (no-op without a reporter)."""
    with _EM_LOCK:
        reporter = _EM_REPORTERS[-1] if _EM_REPORTERS else None
    if reporter is None:
        return
    reporter.iteration(int(it), float(loglik), float(log_posterior), float(change), int(n_evals))
