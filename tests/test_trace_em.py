"""``fit(..., track="params")`` with BA-EM: plain EM, SQUAREM and Anderson (DESIGN.md §51.7)."""

from __future__ import annotations

from functools import cache

import jax
import numpy as np
import pandas as pd
import pytest

from flexpyirt import BAEM, EmpiricalHistogram, Model, TwoPL, fit
from flexpyirt.errors import SpecificationError
from flexpyirt.fit import _check_trace_size

METHODS = {
    "em": BAEM(squarem=False, max_iter=300),
    "squarem": BAEM(squarem=True, max_iter=300),
    "anderson": BAEM(squarem=False, anderson=True, max_iter=300),
}


@cache
def _data() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    n, j = 400, 6
    a = rng.uniform(0.8, 1.8, j)
    b = rng.normal(0, 1, j)
    theta = rng.standard_normal(n)
    y = (rng.random((n, j)) < 1 / (1 + np.exp(-a * (theta[:, None] - b)))).astype(int)
    return pd.DataFrame(y, columns=[f"i{k}" for k in range(j)])


def _model() -> Model:
    return Model.uniform(TwoPL(), items=list(_data().columns))


@pytest.mark.parametrize("name", list(METHODS))
def test_trace_matches_history_and_estimates(name: str) -> None:
    method = METHODS[name]
    plain = fit(_model(), _data(), method=method, se=None, progress=False)
    traced = fit(_model(), _data(), method=method, se=None, progress=False, track="params")
    assert plain.trace is None
    trace = traced.trace
    assert trace is not None
    assert list(trace["iter"]) == list(traced.history["iter"])
    free = traced.parameters[traced.parameters["free"]].drop_duplicates("free_id")
    assert trace.shape == (traced.n_iter, 1 + len(free))
    assert trace.columns[1:].is_unique
    assert np.isfinite(trace.iloc[:, 1:].to_numpy()).all()
    expected = free.sort_values("free_id")["estimate"].to_numpy(dtype=float)
    np.testing.assert_allclose(trace.iloc[-1, 1:].to_numpy(dtype=float), expected)
    # Observation only: identical estimates and history, and the trace is a copy.
    pd.testing.assert_frame_equal(plain.parameters, traced.parameters)
    pd.testing.assert_frame_equal(plain.history, traced.history)
    trace.iloc[0, 1] = 1e9
    assert traced.trace is not None and traced.trace.iloc[0, 1] != 1e9


def test_plain_em_rows_are_the_steps_of_max_change() -> None:
    traced = fit(_model(), _data(), method=METHODS["em"], se=None, progress=False, track="params")
    assert traced.trace is not None
    steps = np.abs(np.diff(traced.trace.iloc[:, 1:].to_numpy(dtype=float), axis=0)).max(axis=1)
    np.testing.assert_allclose(steps, traced.history["max_change"].to_numpy()[1:])


def test_not_tracking_leaves_no_trace_and_json_drops_it() -> None:
    traced = fit(
        _model(), _data(), method=METHODS["squarem"], se=None, progress=False, track="params"
    )
    from flexpyirt import FitResult

    assert FitResult.from_json(traced.to_json()).trace is None


def test_unsupported_combinations_raise() -> None:
    model, data = _model(), _data()
    with pytest.raises(SpecificationError, match="n_starts"):
        fit(model, data, n_starts=2, key=jax.random.key(0), track="params", progress=False)
    eh = Model.uniform(TwoPL(), items=list(data.columns)).with_latent(EmpiricalHistogram())
    with pytest.raises(SpecificationError, match="EmpiricalHistogram"):
        fit(eh, data, track="params", progress=False)


def test_memory_guard() -> None:
    _check_trace_size(1000, 100, np.dtype("float64"))
    with pytest.raises(SpecificationError, match="max_iter"):
        _check_trace_size(100_000, 1_500, np.dtype("float64"))
