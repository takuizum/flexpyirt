"""Verbose reports through the ``flexpyirt`` logger (DESIGN.md §50)."""

from __future__ import annotations

import logging
import sys
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from typing import Any

import jax
import numpy as np
import pandas as pd
import pytest

from flexpyirt import BAEM, MHRM, SOMALA, Model, TwoPL, _progress, _verbose, fit, rotate
from flexpyirt.errors import SpecificationError

ITEMS = [f"i{k}" for k in range(5)]


@cache
def _data() -> pd.DataFrame:
    """300 respondents, five 2PL items."""
    rng = np.random.default_rng(3)
    a = rng.uniform(0.8, 1.6, 5)
    d = rng.normal(0.0, 0.8, 5)
    theta = rng.normal(size=(300, 1))
    y = (rng.random((300, 5)) < 1 / (1 + np.exp(-(theta * a + d)))).astype(float)
    return pd.DataFrame(y, columns=ITEMS)


def _spec() -> Model:
    return Model.uniform(TwoPL(), items=ITEMS)


def _two_factor() -> Model:
    """A confirmatory two-factor model of the five items (MH-RM and SOMALA need two factors)."""
    return _spec().with_factors({"F1": ITEMS[:3], "F2": ITEMS[3:]})


def _messages(caplog: pytest.LogCaptureFixture, level: int) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "flexpyirt" and r.levelno == level]


@pytest.mark.parametrize(("value", "expected"), [(False, 0), (True, 1), (0, 0), (1, 1), (2, 2)])
def test_check_verbose(value: Any, expected: int) -> None:
    assert _verbose.check_verbose(value) == expected


@pytest.mark.parametrize("value", [3, -1, "yes", 1.0, None])
def test_check_verbose_rejects(value: Any) -> None:
    with pytest.raises(SpecificationError, match="verbose"):
        _verbose.check_verbose(value)


def test_fit_rejects_bad_verbose() -> None:
    with pytest.raises(SpecificationError, match="verbose"):
        fit(_spec(), _data(), verbose=3)


def test_fit_levels(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="flexpyirt")
    quiet = fit(_spec(), _data(), se=None)
    assert not [r for r in caplog.records if r.name == "flexpyirt"]

    caplog.clear()
    one = fit(_spec(), _data(), se=None, verbose=True)
    info = _messages(caplog, logging.INFO)
    assert info[0].startswith("fit: 300 respondents, 5 items")
    assert any(m.startswith("EM: converged after") for m in info)
    assert not _messages(caplog, logging.DEBUG)

    caplog.clear()
    two = fit(_spec(), _data(), se=None, verbose=2)
    debug = _messages(caplog, logging.DEBUG)
    assert len(debug) == two.n_iter
    assert debug[0].startswith("EM iter 1: log-lik")
    assert f"iter {two.n_iter}:" in debug[-1]

    for res in (one, two):
        np.testing.assert_array_equal(res.parameters["estimate"], quiet.parameters["estimate"])


def test_level_one_compiles_no_callback(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def counting(*args: Any) -> None:
        calls.append(int(args[0]))

    monkeypatch.setattr(_progress, "em_iteration", counting)
    fit(_spec(), _data(), se=None, verbose=1)
    assert calls == []


def test_standard_errors_and_squarem(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="flexpyirt")
    fit(_spec(), _data(), method=BAEM(squarem=True), verbose=1)
    info = _messages(caplog, logging.INFO)
    assert any(m.startswith("SQUAREM: converged") and "EM maps" in m for m in info)
    assert any(m.startswith("standard errors (oakes): 10/10 finite") for m in info)


def test_inner_calls_are_silenced(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="flexpyirt")
    with _verbose.session(2):
        _verbose.info("outer")
        with _verbose.quiet():
            _verbose.info("inner")
        fit(_spec(), _data(), se=None)  # no verbose: reports nothing
    assert _messages(caplog, logging.INFO) == ["outer"]


def test_default_handler_writes_to_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    logger = logging.getLogger("flexpyirt")
    root = logging.getLogger()
    saved = root.handlers[:]
    root.handlers.clear()  # no handler anywhere: the session attaches its own
    try:
        assert not logger.hasHandlers()
        with _verbose.session(1):
            _verbose.info("hello")
            _verbose.debug("hidden")
        assert not logger.hasHandlers()
    finally:
        root.handlers[:] = saved
    err = capsys.readouterr().err
    assert err == "flexpyirt: hello\n"


@pytest.fixture
def live_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    """Undo conftest's ``FLEXPYIRT_PROGRESS=0`` and treat pytest's capture as a terminal."""
    monkeypatch.delenv(_progress.ENV_VAR, raising=False)
    monkeypatch.setattr(_progress, "_interactive", lambda stream: True)


@contextmanager
def _without_root_handlers() -> Iterator[None]:
    """Remove the root handlers (pytest's), so that the session attaches its stderr handler.

    Inside the test body: pytest adds its capture handlers after the fixtures are set up.
    """
    root = logging.getLogger()
    saved = root.handlers[:]
    root.handlers.clear()
    try:
        yield
    finally:
        root.handlers[:] = saved


@pytest.mark.usefixtures("live_progress")
def test_log_line_does_not_run_into_status_line(capsys: pytest.CaptureFixture[str]) -> None:
    line = _progress.ProgressLine("EM")
    line.update("iter 1", force=True)
    line.update("iter 2")  # held back (throttled)
    with _progress.suspended():
        sys.stderr.write("log line\n")
    line.close("done")
    err = capsys.readouterr().err
    # The status is erased before the log line and drawn again (with the held-back state) after.
    before, after = err.split("log line\n")
    assert before.endswith("\r")
    assert before.split("\r")[-2].strip() == ""
    assert after.startswith("\rEM: iter 2")
    assert after.rstrip().split("\r")[-1].startswith("EM: done")


def test_rotate_verbose(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="flexpyirt")
    rng = np.random.default_rng(0)
    a = rng.normal(size=(8, 2))
    quiet = rotate(a, method="geomin", n_starts=2, key=jax.random.key(0))
    loud = rotate(a, method="geomin", n_starts=2, key=jax.random.key(0), verbose=2)
    np.testing.assert_array_equal(quiet.loadings, loud.loadings)
    info = _messages(caplog, logging.INFO)
    assert len(info) == 1 and info[0].startswith("rotation 'geomin' (oblique): criterion")
    debug = _messages(caplog, logging.DEBUG)
    assert [m.split(":")[0] for m in debug[:2]] == ["rotation start 1/2", "rotation start 2/2"]


def test_mhrm_verbose(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="flexpyirt")
    method = MHRM(
        n_burn_in=3, n_sem_cycles=3, max_cycles=4, n_se_cycles=5, stopping="absolute", tol=10.0
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = fit(_two_factor(), _data(), method=method, key=jax.random.key(0), se=None, verbose=2)
    info = _messages(caplog, logging.INFO)
    assert info[0].startswith("MH-RM: 300 respondents, ")
    assert info[-1].startswith("MH-RM: converged after")
    debug = _messages(caplog, logging.DEBUG)
    assert len(debug) == res.n_iter
    assert debug[0].startswith("MH-RM cycle 1 (stage 1): gain")


def test_somala_verbose(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="flexpyirt")
    method = SOMALA(
        n_burn_in=2, max_epochs=10, window=2, n_consecutive=2, n_average=4, n_se_cycles=5,
        stopping="relative", tol=10.0,
        loglik="quadrature",
    )  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit(_two_factor(), _data(), method=method, key=jax.random.key(0), se=None, verbose=2)
    info = _messages(caplog, logging.INFO)
    assert info[0].startswith("SOMALA: 300 respondents")
    assert any(m.startswith("SOMALA: converged after") for m in info)
    debug = _messages(caplog, logging.DEBUG)
    assert debug[0].startswith("SOMALA epoch 1 (stage 1)")
    assert any(m.startswith("SOMALA convergence check") for m in debug)


@pytest.mark.slow
def test_bootstrap_verbose(caplog: pytest.LogCaptureFixture) -> None:
    res = fit(_spec(), _data(), se=None)
    caplog.set_level(logging.DEBUG, logger="flexpyirt")
    boot = res.bootstrap(_data(), n_replicates=3, key=jax.random.key(1), verbose=2)
    info = _messages(caplog, logging.INFO)
    assert info[0] == "bootstrap: parametric, 3 replicates of a BAEM fit"
    assert info[-1].startswith(f"bootstrap: {boot.n_converged}/3 replicates converged")
    debug = _messages(caplog, logging.DEBUG)
    assert [m.split(":")[0] for m in debug] == [f"replicate {b}/3" for b in (1, 2, 3)]


@pytest.mark.usefixtures("live_progress")
def test_fit_with_live_progress_and_verbose(capsys: pytest.CaptureFixture[str]) -> None:
    """Progress (on by default) and verbose=2 together: each log line starts a terminal row."""
    with _without_root_handlers():
        res = fit(_spec(), _data(), se=None, verbose=2)
    err = capsys.readouterr().err
    rows = err.split("\n")
    logged = [row.split("\r")[-1] for row in rows if "flexpyirt: " in row]
    # Every log record follows a carriage return or starts the row: none is appended to a status.
    assert len(logged) == res.n_iter + 2  # start line, one per iteration, EM summary
    assert all(text.startswith("flexpyirt: ") for text in logged)
    assert logged[1].startswith("flexpyirt: EM iter 1: log-lik")
    # The status line still ends with its summary.
    assert any(row.split("\r")[-1].startswith("EM: converged after") for row in rows)
