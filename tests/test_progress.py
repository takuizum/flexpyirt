"""Progress output with ``progress=True`` (DESIGN.md §33)."""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Callable
from functools import cache
from typing import Literal

import jax
import numpy as np
import pandas as pd
import pytest

from flexpyirt import (
    BAEM,
    EmpiricalHistogram,
    Model,
    Normal,
    NormalPrior,
    TwoPL,
    _progress,
    dif_screen,
    dimensionality,
    fit,
    model_parallel_analysis,
    screen_common_items,
)
from flexpyirt.errors import ConvergenceWarning, SpecificationError

ITEMS = [f"i{k}" for k in range(6)]


@pytest.fixture(autouse=True)
def _live_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    """Undo conftest's ``FLEXPYIRT_PROGRESS=0`` and treat pytest's capture as a terminal."""
    monkeypatch.delenv(_progress.ENV_VAR, raising=False)
    monkeypatch.setattr(_progress, "_interactive", lambda stream: True)


@cache
def _data() -> tuple[pd.DataFrame, np.ndarray]:
    """Two groups of 400 respondents, six 2PL items."""
    rng = np.random.default_rng(7)
    a = rng.uniform(0.8, 1.8, 6)
    d = rng.normal(0.0, 0.8, 6)
    theta = np.r_[rng.normal(0.0, 1.0, 400), rng.normal(0.3, 1.0, 400)][:, None]
    y = (rng.random((800, 6)) < 1 / (1 + np.exp(-(theta * a + d)))).astype(float)
    return pd.DataFrame(y, columns=ITEMS), np.repeat(["r", "f"], 400)


def _lines(err: str) -> list[str]:
    """Final text of each output line (the last ``\\r`` segment), without padding."""
    return [line.split("\r")[-1].rstrip() for line in err.split("\n") if line.strip()]


@pytest.mark.slow
@pytest.mark.parametrize(
    ("method", "label"),
    [(BAEM(), "EM"), (BAEM(squarem=True), "SQUAREM"), (BAEM(anderson=True), "Anderson EM")],
)
def test_fit_progress_same_estimates(
    method: BAEM, label: str, capsys: pytest.CaptureFixture[str]
) -> None:
    df, _ = _data()
    spec = Model.uniform(TwoPL(), items=ITEMS)
    quiet = fit(spec, df, method=method, progress=False)
    assert capsys.readouterr().err == ""
    loud = fit(spec, df, method=method, progress=True)
    err = capsys.readouterr().err
    np.testing.assert_array_equal(loud._eta, quiet._eta)
    np.testing.assert_array_equal(loud.parameters["se"], quiet.parameters["se"])
    assert loud.n_iter == quiet.n_iter
    assert f"{label}: iter 1/{method.max_iter}  log-lik " in err
    assert f"{label}: iter {quiet.n_iter}/{method.max_iter}" in err
    lines = _lines(err)
    assert lines[0].startswith(f"{label}: converged after {quiet.n_iter} iterations, log-lik ")
    assert f"{quiet.loglik:.4f}" in lines[0]
    assert lines[1].startswith("Standard errors (oakes): done")
    if method.squarem or method.anderson:
        assert "EM maps " in err


@pytest.mark.slow
def test_fit_progress_warmup_and_starts(capsys: pytest.CaptureFixture[str]) -> None:
    df, _ = _data()
    spec = Model.uniform(TwoPL(), items=ITEMS)
    res = fit(spec, df, method=BAEM(warmup_dtype="float32"), se=None, progress=True)
    lines = _lines(capsys.readouterr().err)
    assert lines[0].startswith(
        f"EM (float32 warmup): converged after {res.n_warmup_iter} iterations"
    )
    assert lines[1].startswith(f"EM: converged after {res.n_iter} iterations")

    quiet = fit(spec, df, se=None, n_starts=3, key=jax.random.key(0), progress=False)
    capsys.readouterr()
    loud = fit(spec, df, se=None, n_starts=3, key=jax.random.key(0), progress=True)
    err = capsys.readouterr().err
    np.testing.assert_array_equal(loud._eta, quiet._eta)
    assert "3 starts: estimating all starts together" in err
    assert _lines(err)[-1].startswith("3 starts: 3/3 converged, best start ")


@pytest.mark.slow
def test_fit_progress_eh_squarem_and_priors(capsys: pytest.CaptureFixture[str]) -> None:
    df, _ = _data()
    eh = Model.uniform(TwoPL(), items=ITEMS).with_latent(EmpiricalHistogram())
    with pytest.warns(ConvergenceWarning):
        fit(eh, df, method=BAEM(squarem=True, max_iter=3), se=None, progress=True)
    err = capsys.readouterr().err
    assert "SQUAREM: iter 1/3" in err
    assert _lines(err)[-1].startswith("SQUAREM: did not converge after 3 iterations")
    assert "Standard errors" not in err

    spec = Model.uniform(TwoPL(), items=ITEMS).prior(param="a", dist=NormalPrior(1.0, 0.5))
    with pytest.warns(ConvergenceWarning):
        fit(spec, df, method=BAEM(max_iter=3), se=None, progress=True)
    err = capsys.readouterr().err
    assert "log-post " in err
    assert _lines(err)[-1].startswith("EM: did not converge after 3 iterations")


def test_progress_must_be_bool() -> None:
    df, _ = _data()
    with pytest.raises(SpecificationError, match="progress must be a bool"):
        fit(Model.uniform(TwoPL(), items=ITEMS), df, progress=1)  # type: ignore[arg-type]


def test_em_callback_without_reporter_is_noop(capsys: pytest.CaptureFixture[str]) -> None:
    _progress.em_iteration(1, -1.0, -1.0, 0.1, 1)
    assert capsys.readouterr().err == ""


def test_progress_line_throttles_and_flushes(capsys: pytest.CaptureFixture[str]) -> None:
    line = _progress.ProgressLine("Task")
    line.update("a", force=True)
    line.update("b")  # within 0.1 s of "a": held back
    assert capsys.readouterr().err == "\rTask: a"
    line.flush()
    assert capsys.readouterr().err == "\rTask: b"
    line.close("ok")
    err = capsys.readouterr().err
    assert err.startswith("\rTask: ok (") and err.endswith(" s)\n")
    quiet = _progress.ProgressLine("Task", enabled=False)
    quiet.update("a", force=True)
    quiet.close("ok")
    assert capsys.readouterr().err == ""


def test_progress_line_ends_on_error(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(RuntimeError), _progress.progress_line("Task", enabled=True) as line:
        line.update("working", force=True)
        raise RuntimeError
    assert capsys.readouterr().err == "\rTask: working\n"


@pytest.mark.slow
def test_dif_progress(capsys: pytest.CaptureFixture[str]) -> None:
    df, grp = _data()
    spec = Model.uniform(TwoPL(), items=ITEMS).with_groups(r=Normal.standard(), f=Normal.free())
    res = fit(spec.equal_across_groups(items=ITEMS[:4]), df, group=grp, se=None, progress=False)
    quiet = res.dif(df, group=grp, items=["i4", "i5"], progress=False)
    loud = res.dif(df, group=grp, items=["i4", "i5"], progress=True)
    err = capsys.readouterr().err
    pd.testing.assert_frame_equal(loud, quiet)
    assert "DIF: 2 refits (estimated together)" in err
    assert _lines(err)[-1].startswith("DIF: 2 refits done")
    assert "EM: iter" not in err  # the inner fits are silent

    screen = dif_screen(spec, df, group=grp, items=["i4", "i5"], se=None, progress=True)
    err = capsys.readouterr().err
    assert "DIF screen: round 1, fit 1" in err
    assert "(estimated together)" in err
    assert _lines(err)[-1].startswith(f"DIF screen: {screen.n_rounds} round(s), ")


@pytest.mark.slow
def test_parallel_analysis_progress(capsys: pytest.CaptureFixture[str]) -> None:
    df, _ = _data()
    res = fit(Model.uniform(TwoPL(), items=ITEMS), df, se=None, progress=False)
    key = jax.random.key(3)
    quiet = model_parallel_analysis(res, df, key=key, n_replications=5, progress=False)
    loud = model_parallel_analysis(res, df, key=key, n_replications=5, progress=True)
    err = capsys.readouterr().err
    np.testing.assert_array_equal(loud.replications, quiet.replications)
    assert "Model-based parallel analysis: replication 1/5" in err
    assert _lines(err)[-1].startswith("Model-based parallel analysis: 5 replications done")

    dimensionality(df, key=key, fit=res, n_replications=5, progress=True)
    lines = _lines(capsys.readouterr().err)
    assert lines[0].startswith("Model-based parallel analysis: 5 replications done")
    assert lines[-1].startswith("Dimensionality: done")


@pytest.mark.slow
def test_m2_progress(capsys: pytest.CaptureFixture[str]) -> None:
    df, _ = _data()
    res = fit(Model.uniform(TwoPL(), items=ITEMS), df, se=None, progress=False)
    quiet = res.m2(df, progress=False)
    capsys.readouterr()
    loud = res.m2(df, progress=True)
    err = capsys.readouterr().err
    pd.testing.assert_frame_equal(loud, quiet)
    assert "M2: covariance of the margins, group 1/1" in err
    assert _lines(err)[-1].startswith("M2: done")
    with pytest.raises(SpecificationError, match="progress must be a bool"):
        res.m2(df, progress="yes")  # type: ignore[arg-type]


@pytest.mark.slow
def test_item_fit_progress(capsys: pytest.CaptureFixture[str]) -> None:
    df, _ = _data()
    res = fit(Model.uniform(TwoPL(), items=ITEMS), df, se=None, progress=False)
    stats: tuple[Literal["s_x2", "infit", "outfit"], ...] = ("s_x2", "infit", "outfit")
    quiet = res.item_fit(df, statistics=stats, progress=False)
    capsys.readouterr()
    loud = res.item_fit(df, statistics=stats, progress=True)
    err = capsys.readouterr().err
    pd.testing.assert_frame_equal(loud, quiet)
    assert "Item fit: S-X2, expected tables" in err
    assert "Item fit: infit / outfit, scoring respondents (EAP)" in err
    assert _lines(err)[-1].startswith("Item fit: done")
    with pytest.raises(SpecificationError, match="progress must be a bool"):
        res.item_fit(df, progress=1)  # type: ignore[arg-type]


@pytest.mark.slow
def test_person_fit_progress(capsys: pytest.CaptureFixture[str]) -> None:
    df, _ = _data()
    res = fit(Model.uniform(TwoPL(), items=ITEMS), df, se=None, progress=False)
    quiet = res.person_fit(df, progress=False)
    capsys.readouterr()
    loud = res.person_fit(df, progress=True)
    err = capsys.readouterr().err
    pd.testing.assert_frame_equal(loud, quiet)
    assert "Person fit: scoring respondents (EAP)" in err
    assert "Person fit: person statistics" in err
    assert _lines(err)[-1].startswith("Person fit: done")
    with pytest.raises(SpecificationError, match="progress must be a bool"):
        res.person_fit(df, progress=1)  # type: ignore[arg-type]


@pytest.mark.slow
def test_bootstrap_progress(capsys: pytest.CaptureFixture[str]) -> None:
    df, _ = _data()
    res = fit(Model.uniform(TwoPL(), items=ITEMS), df, se=None, progress=False)
    key = jax.random.key(5)
    for kind in ("parametric", "nonparametric"):
        quiet = res.bootstrap(df, n_replicates=4, key=key, kind=kind, progress=False)
        capsys.readouterr()
        loud = res.bootstrap(df, n_replicates=4, key=key, kind=kind, progress=True)
        err = capsys.readouterr().err
        pd.testing.assert_frame_equal(loud.replicates, quiet.replicates)
        assert "Bootstrap: estimating 4 replicates together" in err
        assert _lines(err)[-1].startswith("Bootstrap: 4 replicates, ")
    with pytest.raises(SpecificationError, match="progress must be a bool"):
        res.bootstrap(df, n_replicates=4, key=key, progress=1)  # type: ignore[arg-type]


@pytest.mark.slow
def test_jsi_progress(capsys: pytest.CaptureFixture[str]) -> None:
    df, _ = _data()
    res = fit(Model.uniform(TwoPL(), items=ITEMS), df, se=None, progress=False)
    quiet = res.jsi(df, progress=False)
    capsys.readouterr()
    loud = res.jsi(df, progress=True)
    err = capsys.readouterr().err
    pd.testing.assert_frame_equal(loud.matrix, quiet.matrix)
    assert "JSI: item 1/6 removed" in err
    assert _lines(err)[-1].startswith("JSI: 6 items removed")
    with pytest.raises(SpecificationError, match="progress must be a bool"):
        res.jsi(df, progress="no")  # type: ignore[arg-type]


@pytest.mark.slow
def test_screen_common_items_progress(capsys: pytest.CaptureFixture[str]) -> None:
    df, _ = _data()
    spec = Model.uniform(TwoPL(), items=ITEMS)
    source = fit(spec, df.iloc[:400], se=None, progress=False)
    target = fit(spec, df.iloc[400:], se=None, progress=False)
    quiet = screen_common_items(source, target, progress=False)
    capsys.readouterr()
    loud = screen_common_items(source, target, progress=True)
    err = capsys.readouterr().err
    pd.testing.assert_frame_equal(loud.table, quiet.table)
    assert "Screening: linking on 6 common items" in err
    assert "Screening: step 0, 6 of 6 items kept" in err
    assert _lines(err)[-1].startswith("Screening: ")
    assert "items removed" in _lines(err)[-1]
    with pytest.raises(SpecificationError, match="progress must be a bool"):
        screen_common_items(source, target, progress=0)  # type: ignore[arg-type]


def _public_with_progress() -> list[tuple[str, Callable[..., object]]]:
    import flexpyirt
    from flexpyirt import experimental
    from flexpyirt.result import FitResult

    found = []
    for owner, names in (
        (flexpyirt, flexpyirt.__all__),
        (experimental, experimental.__all__),
        (FitResult, [n for n in vars(FitResult) if not n.startswith("_")]),
    ):
        for name in names:
            obj = getattr(owner, name)
            if callable(obj) and not inspect.isclass(obj):
                try:
                    params = inspect.signature(obj).parameters
                except (TypeError, ValueError):
                    continue
                if "progress" in params:
                    found.append((name, obj))
    return found


def test_progress_is_on_by_default() -> None:
    found = _public_with_progress()
    names = {name for name, _ in found}
    assert {"fit", "score", "dimensionality", "gibbs_probit_2pl", "m2", "bootstrap"} <= names
    for name, obj in found:
        param = inspect.signature(obj).parameters["progress"]
        assert param.default is True, name
        assert param.kind is inspect.Parameter.KEYWORD_ONLY, name


def test_environment_variable_turns_progress_off(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for value in ("0", "false", "Off", " no "):
        monkeypatch.setenv(_progress.ENV_VAR, value)
        assert not _progress.active(True)
        line = _progress.ProgressLine("Task")
        assert not line.enabled and not line.live
        line.update("a", force=True)
        line.close("ok")
    assert capsys.readouterr().err == ""
    monkeypatch.setenv(_progress.ENV_VAR, "1")
    assert _progress.active(True)
    assert not _progress.active(False)


def test_progress_off_a_terminal_writes_the_summary_only(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.undo()  # the real _interactive: pytest's capture is not a terminal
    monkeypatch.delenv(_progress.ENV_VAR, raising=False)
    line = _progress.ProgressLine("Task")
    assert line.enabled and not line.live
    line.update("a", force=True)
    line.flush()
    assert capsys.readouterr().err == ""
    line.close("ok")
    err = capsys.readouterr().err
    assert err.startswith("Task: ok (") and err.endswith(" s)\n") and "\r" not in err


def test_score_progress(capsys: pytest.CaptureFixture[str]) -> None:
    df, _ = _data()
    res = fit(Model.uniform(TwoPL(), items=ITEMS), df.iloc[:200], se=None, progress=False)
    for method in ("EAP", "WLE"):
        quiet = res.score(df.iloc[:50], method=method, progress=False)
        assert capsys.readouterr().err == ""
        loud = res.score(df.iloc[:50], method=method)
        err = capsys.readouterr().err
        pd.testing.assert_frame_equal(loud, quiet)
        assert f"Scoring ({method}): coding the responses" in err
        assert _lines(err)[-1].startswith(f"Scoring ({method}): 50 respondents (")
    with pytest.raises(SpecificationError, match="progress must be a bool"):
        res.score(df, progress=1)  # type: ignore[arg-type]


@pytest.mark.slow
def test_gibbs_progress(capsys: pytest.CaptureFixture[str]) -> None:
    from flexpyirt.experimental import gibbs_probit_2pl

    df, _ = _data()
    y = df.iloc[:60].to_numpy()
    kwargs = {"key": jax.random.key(3), "n_chains": 2, "n_warmup": 30, "n_draws": 20, "thin": 2}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        quiet = gibbs_probit_2pl(y, progress=False, **kwargs)  # type: ignore[arg-type]
        assert capsys.readouterr().err == ""
        loud = gibbs_probit_2pl(y, **kwargs)  # type: ignore[arg-type]
    err = capsys.readouterr().err
    pd.testing.assert_frame_equal(loud.summary(), quiet.summary())
    assert "gibbs: warm-up 30/30 sweeps  2 chains" in err
    assert "gibbs: draws 20/20 (thin 2)  2 chains" in err
    assert _lines(err)[-1].startswith("gibbs: 2 x (30 warm-up + 40 sweeps), 20 draws kept")


def test_gibbs_sweep_without_reporter_is_noop(capsys: pytest.CaptureFixture[str]) -> None:
    _progress.gibbs_sweep(0, 1)
    assert capsys.readouterr().err == ""
