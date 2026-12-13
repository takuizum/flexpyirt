"""M0 acceptance tests: the package imports and exposes its skeleton types."""

import dataclasses
import os
import subprocess
import sys
import textwrap

import pytest

import flexpyirt
from flexpyirt import FitResult, Model, TwoPL, errors, fit
from flexpyirt._precision import check_precision, x64_enabled


def test_public_api() -> None:
    assert set(flexpyirt.__all__) >= {"Model", "FitResult", "fit", "errors"}
    assert isinstance(flexpyirt.__version__, str)


def test_spec_and_result_are_frozen() -> None:
    assert dataclasses.is_dataclass(Model)
    assert dataclasses.is_dataclass(FitResult)
    model = Model.uniform(TwoPL(), items=["i1", "i2"])
    with pytest.raises(dataclasses.FrozenInstanceError):
        model.foo = 1  # type: ignore[attr-defined]


def test_error_hierarchy() -> None:
    for cls in (
        errors.SpecificationError,
        errors.IdentificationError,
        errors.PrecisionError,
    ):
        assert issubclass(cls, errors.FlexpyirtError)
    assert issubclass(errors.SpecificationError, ValueError)
    assert issubclass(errors.IdentificationError, ValueError)
    for warn in (errors.ConvergenceWarning, errors.HeywoodWarning):
        assert issubclass(warn, errors.FlexpyirtWarning)
        assert issubclass(warn, UserWarning)


def test_precision_is_float64_when_enabled() -> None:
    assert x64_enabled()
    assert check_precision() == "float64"


def test_fit_is_keyword_only_and_rejects_undeclared_groups() -> None:
    spec = Model.uniform(TwoPL(), items=["i1", "i2"])
    data = [[0, 1], [1, 0]]
    with pytest.raises(TypeError):
        fit(spec, data, None)  # type: ignore[call-arg]
    with pytest.raises(errors.SpecificationError, match="with_groups"):
        fit(spec, data, group=[0, 1])


def _run_isolated(code: str, *, x64: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "JAX_ENABLE_X64": x64, "JAX_PLATFORMS": "cpu"}
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.slow
def test_import_does_not_touch_global_x64() -> None:
    proc = _run_isolated(
        """
        import jax
        import flexpyirt
        assert not jax.config.jax_enable_x64
        """,
        x64="0",
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.slow
def test_fit_without_x64_runs_in_float32_and_warns_once() -> None:
    proc = _run_isolated(
        """
        import warnings
        import numpy as np
        import flexpyirt
        from flexpyirt.errors import PrecisionWarning
        rng = np.random.default_rng(0)
        data = (rng.random((200, 4)) < 0.6).astype(float)
        spec = flexpyirt.Model.uniform(flexpyirt.TwoPL(), items=['i1', 'i2', 'i3', 'i4'])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = flexpyirt.fit(spec, data, item_names=['i1', 'i2', 'i3', 'i4'])
            flexpyirt.fit(spec, data, item_names=['i1', 'i2', 'i3', 'i4'])
        precision = [w for w in caught if issubclass(w.category, PrecisionWarning)]
        assert len(precision) == 1, [str(w.message) for w in caught]
        assert "float32" in str(precision[0].message)
        assert res.dtype == "float32" and res._eta.dtype == np.float32
        assert np.isfinite(res.loglik)
        """,
        x64="0",
    )
    assert proc.returncode == 0, proc.stderr
