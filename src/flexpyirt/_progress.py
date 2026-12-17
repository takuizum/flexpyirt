"""Progress lines on ``sys.stderr`` for long-running loops (DESIGN.md §33).

Pure host-side Python: nothing here is traced. EM reports from inside ``jax.jit`` through
:func:`em_iteration`, a module-level function passed to ``jax.debug.callback``; it forwards to the
reporter that ``fit()`` registered with :func:`em_reporter`. The Gibbs samplers of
``flexpyirt.experimental`` report their sweeps the same way through :func:`gibbs_sweep` and
:func:`gibbs_reporter`.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from flexpyirt.errors import SpecificationError

__all__ = [
    "ENV_VAR",
    "ProgressLine",
    "active",
    "check_progress",
    "em_iteration",
    "em_reporter",
    "gibbs_reporter",
    "gibbs_sweep",
    "progress_line",
]

_MIN_INTERVAL = 0.1
"""Seconds between two rewrites of a status line (the last state is always written)."""


ENV_VAR = "FLEXPYIRT_PROGRESS"
"""Environment variable that turns all progress output off when set to 0, false, no or off."""


def check_progress(value: object) -> None:
    """Raise :class:`SpecificationError` unless ``value`` is a bool."""
    if not isinstance(value, bool):
        raise SpecificationError(f"progress must be a bool, got {type(value).__name__}.")


def active(progress: bool) -> bool:
    """``progress``, unless :data:`ENV_VAR` turns progress output off (DESIGN.md §33.8)."""
    return progress and os.environ.get(ENV_VAR, "").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def _interactive(stream: Any) -> bool:
    """Tell whether ``stream`` shows a line rewritten in place: a terminal or Jupyter."""
    try:
        if stream.isatty():
            return True
    except (AttributeError, ValueError):  # no isatty, or a closed stream
        pass
    return type(stream).__module__.startswith("ipykernel")


class ProgressLine:
    """One status line on ``sys.stderr``, rewritten in place with a carriage return.

    ``sys.stderr`` is looked up at every write so that redirected or captured streams (pytest,
    Jupyter) receive the output. ``enabled`` is passed through :func:`active`. When ``sys.stderr``
    is not a terminal or a Jupyter stream at creation (a log file, a CI job, pytest's capture),
    the line is not :attr:`live`: the status updates are dropped and only the summary of
    :meth:`close` is written, as one plain line (DESIGN.md §33.8).
    """

    def __init__(self, label: str, *, enabled: bool = True) -> None:
        self.label = label
        self.enabled = active(enabled)
        self.live = self.enabled and _interactive(sys.stderr)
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
        self._last_write = time.perf_counter()
        if not self.live:
            if end:
                sys.stderr.write(f"{line}{end}")
                sys.stderr.flush()
            return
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


class _GibbsReporter:
    """Formats the warm-up sweeps and kept draws of one Gibbs run (DESIGN.md §33.7)."""

    def __init__(
        self, line: ProgressLine, *, n_chains: int, n_warmup: int, n_draws: int, thin: int
    ) -> None:
        self.line = line
        self.n_chains = n_chains
        self.totals = (n_warmup, n_draws)
        self.thin = thin
        self.last = (-1, 0)

    def sweep(self, phase: int, done: int) -> None:
        if (phase, done) <= self.last:  # stale or repeated callback
            return
        self.last = (phase, done)
        chains = f"{self.n_chains} chain{'s' if self.n_chains > 1 else ''}"
        if phase == 0:
            text = f"warm-up {done}/{self.totals[0]} sweeps  {chains}"
        else:
            thin = f" (thin {self.thin})" if self.thin > 1 else ""
            text = f"draws {done}/{self.totals[1]}{thin}  {chains}"
        self.line.update(text, force=done == self.totals[phase])


_GIBBS_REPORTERS: list[_GibbsReporter] = []


@contextmanager
def gibbs_reporter(
    line: ProgressLine, *, n_chains: int, n_warmup: int, n_draws: int, thin: int
) -> Iterator[_GibbsReporter]:
    """Register the reporter that :func:`gibbs_sweep` forwards to while the block runs."""
    reporter = _GibbsReporter(
        line, n_chains=n_chains, n_warmup=n_warmup, n_draws=n_draws, thin=thin
    )
    with _EM_LOCK:
        _GIBBS_REPORTERS.append(reporter)
    try:
        yield reporter
    finally:
        with _EM_LOCK:
            _GIBBS_REPORTERS.remove(reporter)
        line.flush()


def gibbs_sweep(phase: Any, done: Any) -> None:
    """Host callback for ``jax.debug.callback`` in the Gibbs scans (no-op without a reporter).

    ``phase`` is 0 during warm-up (``done`` counts sweeps) and 1 while drawing (``done`` counts
    kept draws).
    """
    with _EM_LOCK:
        reporter = _GIBBS_REPORTERS[-1] if _GIBBS_REPORTERS else None
    if reporter is None:
        return
    reporter.sweep(int(phase), int(done))
