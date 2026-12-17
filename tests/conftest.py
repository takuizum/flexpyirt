"""Test-session configuration.

The test suite (not the library) enables 64-bit JAX globally, as a user would, and turns progress
output off with ``FLEXPYIRT_PROGRESS=0``.

Scheduling (CONTRIBUTING.md, "Tests"):

- pytest-xdist (``--dist loadfile``) runs a module on one worker, so the JAX compilations and the
  ``functools.cache``-d fits of a module are reused. A heavy test that needs its own fit belongs in
  a module of its own, so it runs on another worker.
- ``--shard K/N`` runs only the modules of shard K (1-based) of N. Modules are packed into shards
  by the seconds per module in a durations file (longest first, each into the least loaded shard):
  ``tests/durations.json`` (the whole suite) by default, ``tests/durations-fast.json`` (the fast
  tier) with ``--durations-file``. A module missing from the file counts as its number of tests
  times the mean seconds per test of the modules it has.
- ``--write-durations PATH`` writes the measured seconds per module, the input for those files.
- The terminal summary lists tests that are not marked ``slow`` but took longer than
  ``SLOW_SECONDS``.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import json
import os
from collections import defaultdict
from collections.abc import Generator, Iterator
from pathlib import Path

import jax
import pytest

jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]

# Progress output is on by default (DESIGN.md §33.8); the suite turns it off so that test logs stay
# quiet. tests/test_progress.py turns it back on for its own tests.
os.environ["FLEXPYIRT_PROGRESS"] = "0"

DURATIONS = Path(__file__).parent / "durations.json"
DURATIONS_FAST = Path(__file__).parent / "durations-fast.json"
SLOW_SECONDS = 5.0
"""A test (with its share of a cached fit) slower than this must be marked ``slow``."""

_module_seconds: defaultdict[str, float] = defaultdict(float)
_unmarked_slow: dict[str, float] = {}


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("flexpyirt")
    group.addoption(
        "--shard",
        default=None,
        metavar="K/N",
        help="Run only shard K (1-based) of N; modules are balanced by --durations-file.",
    )
    group.addoption(
        "--durations-file",
        default=str(DURATIONS),
        metavar="PATH",
        help="Seconds per test module (JSON) that balance --shard (default: tests/durations.json).",
    )
    group.addoption(
        "--write-durations",
        default=None,
        metavar="PATH",
        help="Write the measured seconds per test module to PATH (JSON).",
    )


WORKER_MEMORY = 3 * 2**30
"""Memory to allow per xdist worker (bytes): a worker holds 1.5-2 GB inside a module, and single
modules reach 5-10 GB (measured 2026-12-14 on the whole suite)."""


@pytest.hookimpl(wrapper=True)
def pytest_xdist_auto_num_workers(config: pytest.Config) -> Generator[None, int, int]:
    """Cap ``-n auto`` by the machine's memory: one worker per ``WORKER_MEMORY``.

    One worker per core ran the whole suite out of memory on 16 cores with 31 GB (16 workers
    passed 26 GB after 13 minutes). An explicit ``-n N`` is not capped.
    """
    n_workers: int = yield
    try:
        total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        return n_workers
    return max(1, min(n_workers, total // WORKER_MEMORY))


def _module(item: pytest.Item) -> str:
    return item.path.stem


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Record each test's module and ``slow`` mark in its reports (read in the main process)."""
    for item in items:
        item.user_properties.append(("test_module", _module(item)))
        item.user_properties.append(("slow", item.get_closest_marker("slow") is not None))


def _parse_shard(value: str) -> tuple[int, int]:
    try:
        k, n = (int(part) for part in value.split("/"))
    except ValueError:
        raise pytest.UsageError(f"--shard must look like K/N, got {value!r}") from None
    if not 1 <= k <= n:
        raise pytest.UsageError(f"--shard needs 1 <= K <= N, got {value!r}")
    return k, n


def assign_shards(seconds: dict[str, float], n_shards: int) -> dict[str, int]:
    """Pack modules into ``n_shards`` shards: longest first, each into the least loaded shard.

    Ties are broken by name so every xdist worker gets the same assignment.
    """
    load = [0.0] * n_shards
    shard_of = {}
    for name in sorted(seconds, key=lambda g: (-seconds[g], g)):
        target = min(range(n_shards), key=lambda s: (load[s], s))
        shard_of[name] = target
        load[target] += seconds[name]
    return shard_of


def module_seconds(known: dict[str, float], counts: dict[str, int]) -> dict[str, float]:
    """Seconds of each collected module: from ``known``, else its tests at the mean per test.

    The mean is taken over the collected modules that ``known`` has (1 s if it has none), so a
    module missing from the durations file weighs like an average one rather than next to
    nothing (#272).
    """
    measured = [g for g in counts if g in known]
    n_tests = sum(counts[g] for g in measured)
    per_test = sum(float(known[g]) for g in measured) / n_tests if n_tests else 1.0
    return {g: float(known[g]) if g in known else c * per_test for g, c in counts.items()}


class _ShardPlugin:
    """Deselects the modules of other shards (after ``-m``/``-k`` selection)."""

    def __init__(self, k: int, n: int, durations: Path) -> None:
        self.k, self.n, self.durations = k, n, durations

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(
        self, config: pytest.Config, items: list[pytest.Item]
    ) -> None:
        path = self.durations
        known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        counts: defaultdict[str, int] = defaultdict(int)
        for item in items:
            counts[_module(item)] += 1
        seconds = module_seconds(known, counts)
        shard_of = assign_shards(seconds, self.n)
        keep = [item for item in items if shard_of[_module(item)] == self.k - 1]
        drop = [item for item in items if shard_of[_module(item)] != self.k - 1]
        if drop:
            config.hook.pytest_deselected(items=drop)
            items[:] = keep


def pytest_configure(config: pytest.Config) -> None:
    shard = config.getoption("--shard")
    if shard:
        plugin = _ShardPlugin(*_parse_shard(shard), Path(config.getoption("--durations-file")))
        config.pluginmanager.register(plugin, "flexpyirt-shard")


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    props = dict(report.user_properties)
    if "test_module" not in props:
        return
    _module_seconds[str(props["test_module"])] += report.duration
    if report.when == "call" and not props["slow"] and report.duration > SLOW_SECONDS:
        _unmarked_slow[report.nodeid] = report.duration


def pytest_sessionfinish(session: pytest.Session) -> None:
    path = session.config.getoption("--write-durations")
    if path and not hasattr(session.config, "workerinput"):
        rounded = {g: round(s, 1) for g, s in sorted(_module_seconds.items())}
        Path(path).write_text(json.dumps(rounded, indent=2) + "\n", encoding="utf-8")


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    if not _unmarked_slow:
        return
    terminalreporter.section(f"tests over {SLOW_SECONDS:g} s not marked slow")
    for nodeid, seconds in sorted(_unmarked_slow.items(), key=lambda kv: -kv[1]):
        terminalreporter.write_line(f"{seconds:8.1f}s  {nodeid}")


RELEASE_ABOVE = 2 * 2**30
"""Resident memory of a process (bytes) above which compilations are dropped after a test."""

_release_above = float(RELEASE_ABOVE)


def _resident_memory() -> int | None:
    """Resident memory of this process in bytes (Linux; ``None`` elsewhere)."""
    try:
        with open("/proc/self/statm", encoding="ascii") as handle:
            return int(handle.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return None


def _release() -> None:
    jax.clear_caches()  # type: ignore[no-untyped-call]
    gc.collect()
    _trim_heap()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item: pytest.Item) -> Generator[None, None, None]:
    """Drop compiled JAX executables inside a long module once the process holds too much.

    A module with many compilations otherwise grows until it ends: single workers reached
    5-9 GB in the whole suite (2026-12-14), and ten of them passed 27 GB. What a module keeps
    on purpose (cached fits and data) is not freed by this, so the threshold moves up to 1 GB
    above what is left when the release does not bring the process under it.
    """
    global _release_above
    yield
    used = _resident_memory()
    if used is None or used <= _release_above:
        return
    _release()
    left = _resident_memory()
    if left is not None and left > 0.8 * _release_above:
        _release_above = left + 2**30


@pytest.fixture(autouse=True, scope="module")
def _release_jax_compilations() -> Iterator[None]:
    """Drop compiled JAX executables after each test module.

    Compiled programs otherwise accumulate for the whole session; with the full suite this grew
    past the memory of the GitHub-hosted runner (the Python 3.11 job was killed with a runner
    shutdown signal in ``tests/test_mirt_m4_scoring.py``). Later modules recompile what they use
    (from the persistent compilation cache when ``JAX_COMPILATION_CACHE_DIR`` is set, as in CI).

    The freed memory is then handed back to the system (:func:`_trim_heap`): glibc keeps it in
    its arenas otherwise, and the resident memory of a worker keeps its high-water mark. Measured
    on 16 modules in one process (2026-12-14): 1.87 GB at the end without the trim, 0.95 GB with
    it; with 8 workers the whole suite passed 24 GB at 40% without it.
    """
    global _release_above
    yield
    _release()
    _release_above = float(RELEASE_ABOVE)


def _trim_heap() -> None:
    """Return freed heap memory to the system (glibc ``malloc_trim``; a no-op elsewhere)."""
    with contextlib.suppress(OSError, AttributeError):
        ctypes.CDLL("libc.so.6").malloc_trim(0)
