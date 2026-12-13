"""Precision of the computation (DESIGN.md §44).

flexpyirt computes in JAX's default float dtype: ``float64`` with ``jax_enable_x64``, ``float32``
without. A ``float32`` fit must agree with the ``float64`` fit of the same data to about the EM
tolerance, ``PrecisionWarning`` is emitted once per process (32-bit mode, or ``float64`` on a GPU or
TPU), and the experimental ``BAEM(e_step_dtype=...)`` must stay within its stated accuracy.

The mirt comparisons are all in ``float64`` (the test suite enables x64 in ``conftest.py``); the
``float32`` fits here switch the flag off around one fit and back on.
"""

from __future__ import annotations

import ast
import importlib
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from flexpyirt import (
    BAEM,
    GRM,
    BetaPrior,
    EmpiricalHistogram,
    FitResult,
    Model,
    Normal,
    ThreePL,
    TwoPL,
    _precision,
    fit,
)
from flexpyirt.errors import FlexpyirtWarning, PrecisionWarning, SpecificationError
from flexpyirt.experimental import ExperimentalWarning

fit_module = importlib.import_module("flexpyirt.fit")

TOL = 1e-4
"""EM tolerance of every fit here (the default)."""
ETA_ATOL_F32 = 1e-3
"""float32 against float64 estimates: both stop within about ``TOL`` of the same maximum."""
SE_RTOL_F32 = 1e-2
LOGLIK_RTOL_F32 = 1e-5
"""Two runs that stop one iteration apart differ by about 1e-6 relative (2-factor model)."""
ETA_ATOL_16 = {"float16": 5e-3, "bfloat16": 2e-2}
"""Stated accuracy of ``BAEM(e_step_dtype=...)`` (about 1e-3 and 1e-2, with a margin)."""


def _simulate(n: int, n_items: int, seed: int, *, n_categories: int = 2, dims: int = 1) -> Any:
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=(n, dims))
    a = rng.uniform(0.8, 1.8, size=(n_items, dims))
    linear = theta @ a.T
    if n_categories == 2:
        p = 1.0 / (1.0 + np.exp(-(linear + rng.normal(size=n_items))))
        y = (rng.random((n, n_items)) < p).astype(float)
    else:
        cuts = np.sort(rng.normal(size=(n_items, n_categories - 1)), axis=1)
        latent = linear[:, :, None] + rng.logistic(size=(n, n_items, 1))
        y = (latent > cuts[None]).sum(axis=2).astype(float)
    y[rng.random(y.shape) < 0.03] = np.nan
    return pd.DataFrame(y, columns=[f"q{j + 1:02d}" for j in range(n_items)])


def _cases() -> dict[str, Callable[[], tuple[Model, pd.DataFrame, Any]]]:
    df = _simulate(1500, 12, seed=1)
    poly = _simulate(1200, 8, seed=2, n_categories=4)
    md = _simulate(1500, 10, seed=3, dims=2)
    groups = np.repeat(["ref", "focal"], [800, 700])
    names = list(df.columns)
    return {
        "2pl": lambda: (Model.uniform(TwoPL(), items=names), df, None),
        "3pl_prior": lambda: (
            Model.uniform(ThreePL(), items=names).prior(param="g", dist=BetaPrior(5, 17)),
            df,
            None,
        ),
        "grm": lambda: (Model.uniform(GRM(n_categories=4), items=poly.columns), poly, None),
        "two_group": lambda: (
            Model.uniform(TwoPL(), items=names)
            .with_groups(ref=Normal.standard(), focal=Normal.free())
            .equal_across_groups(items=names[:6]),
            df,
            groups,
        ),
        "eh": lambda: (
            Model.uniform(TwoPL(), items=names).with_latent(EmpiricalHistogram()),
            df,
            None,
        ),
        "mirt_2f": lambda: (
            Model.uniform(TwoPL(), items=md.columns).with_factors(
                {"F1": list(md.columns[:5]), "F2": list(md.columns[5:])}
            ),
            md,
            None,
        ),
    }


@contextmanager
def _float32() -> Iterator[None]:
    """Run the block with ``jax_enable_x64`` off (the one-time warnings are not checked here)."""
    jax.config.update("jax_enable_x64", False)  # type: ignore[no-untyped-call]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PrecisionWarning)
            yield
    finally:
        jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]


@cache
def _fit(case: str, dtype: str) -> FitResult:
    spec, data, group = _cases()[case]()
    if dtype == "float32":
        with _float32():
            return fit(spec, data, group=group, method=BAEM(tol=TOL))
    return fit(spec, data, group=group, method=BAEM(tol=TOL))


def _se(res: FitResult) -> np.ndarray:
    assert res.vcov is not None
    return np.sqrt(np.diag(np.asarray(res.vcov, dtype=np.float64)))


# ---- float32 fits ----------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("case", list(_cases()))
def test_float32_fit_agrees_with_float64(case: str) -> None:
    ref = _fit(case, "float64")
    res = _fit(case, "float32")
    assert ref.dtype == "float64" and res.dtype == "float32"
    assert res._eta.dtype == np.float32
    assert res.converged
    np.testing.assert_allclose(
        np.asarray(res._eta, dtype=np.float64), ref._eta, rtol=0, atol=ETA_ATOL_F32
    )
    np.testing.assert_allclose(_se(res), _se(ref), rtol=SE_RTOL_F32)
    assert abs(res.loglik / ref.loglik - 1.0) < LOGLIK_RTOL_F32


def test_float32_result_round_trips_through_json() -> None:
    res = _fit("2pl", "float32")
    text = res.to_json()
    assert '"dtype": "float32"' in text
    loaded = FitResult.from_json(text)
    assert loaded.dtype == "float32"
    assert "float32" in loaded.summary()
    assert '"dtype"' not in _fit("2pl", "float64").to_json()  # float64 files are unchanged


def test_float32_scores_agree_with_float64() -> None:
    ref = _fit("2pl", "float64")
    _, data, _ = _cases()["2pl"]()
    expected = ref.score(data.iloc[:200])["theta"].to_numpy()
    with _float32():
        got = ref.score(data.iloc[:200])["theta"].to_numpy()
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-4)


def test_warmup_needs_x64() -> None:
    spec, data, _ = _cases()["2pl"]()
    with _float32(), pytest.raises(SpecificationError, match="jax_enable_x64"):
        fit(spec, data, method=BAEM(warmup_dtype="float32"))


# ---- PrecisionWarning ------------------------------------------------------------------------


@pytest.fixture
def fresh_warnings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_precision, "_warned", set())


def _precision_warnings(call: Callable[[], Any]) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [str(w.message) for w in caught if issubclass(w.category, PrecisionWarning)]


@pytest.mark.usefixtures("fresh_warnings")
def test_no_warning_in_float64_on_cpu() -> None:
    assert jax.default_backend() == "cpu"
    assert _precision_warnings(_precision.check_precision) == []


@pytest.mark.usefixtures("fresh_warnings")
@pytest.mark.parametrize("backend", ["gpu", "tpu"])
def test_accelerator_warning_once(monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
    monkeypatch.setattr(jax, "default_backend", lambda: backend)
    first = _precision_warnings(_precision.check_precision)
    assert len(first) == 1
    assert backend.upper() in first[0] and "float32" in first[0]
    assert _precision_warnings(_precision.check_precision) == []  # once per process


@pytest.mark.usefixtures("fresh_warnings")
def test_accelerator_warning_from_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    spec, data, _ = _cases()["2pl"]()
    messages = _precision_warnings(lambda: fit(spec, data.iloc[:300], se=None))
    assert len(messages) == 1 and "GPU" in messages[0]


@pytest.mark.usefixtures("fresh_warnings")
def test_float32_warning_once_and_no_accelerator_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    jax.config.update("jax_enable_x64", False)  # type: ignore[no-untyped-call]
    try:
        first = _precision_warnings(_precision.check_precision)
        second = _precision_warnings(_precision.check_precision)
        assert _precision.float_dtype() == "float32"
    finally:
        jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]
    assert len(first) == 1 and "32-bit mode" in first[0]
    assert second == []


def test_precision_warning_is_a_flexpyirt_warning() -> None:
    assert issubclass(PrecisionWarning, FlexpyirtWarning)
    assert issubclass(PrecisionWarning, UserWarning)


def test_tiny_floor() -> None:
    assert _precision.tiny_floor(np.float64) == 1e-300
    assert _precision.tiny_floor(np.float32) == pytest.approx(np.finfo(np.float32).tiny)
    assert np.float32(_precision.tiny_floor(np.float32)) > 0.0


# ---- full-precision contractions -----------------------------------------------------------
# JAX's default float32 dot/einsum precision is TF32 on Ampere and later GPUs and bfloat16 passes on
# TPUs; float32 fits on an L4 and a TPU v5e stalled or stopped early with it. The CPU always
# computes in full precision, so these tests check the precision the kernels are compiled with.


def _public_functions_calling_check_precision() -> list[tuple[str, ast.FunctionDef]]:
    root = Path(_precision.__file__).parent
    found = []
    for path in sorted(root.rglob("*.py")):
        if path.name == "_precision.py":
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.FunctionDef) and any(
                isinstance(call, ast.Call) and getattr(call.func, "id", None) == "check_precision"
                for call in ast.walk(node)
            ):
                found.append((f"{path.relative_to(root)}:{node.name}", node))
    return found


def test_every_entry_point_has_full_precision() -> None:
    functions = _public_functions_calling_check_precision()
    assert len(functions) > 30
    missing = [
        name
        for name, node in functions
        if not any(getattr(d, "id", None) == "full_precision" for d in node.decorator_list)
    ]
    assert missing == []


def test_full_precision_compiles_float32_contractions_at_highest() -> None:
    a = jnp.ones((4, 3), dtype=jnp.float32)
    kernel = jax.jit(lambda x: jnp.einsum("ij,ik->jk", x, x) + x.T @ x)

    @_precision.full_precision
    def lowered() -> str:
        return str(kernel.lower(a).as_text())

    before = jax.config.jax_default_matmul_precision
    text = lowered()
    dots = [line for line in text.splitlines() if "dot_general" in line]
    assert len(dots) == 2
    assert all("precision = [HIGHEST, HIGHEST]" in line for line in dots)
    assert jax.config.jax_default_matmul_precision == before  # the global setting is restored
    assert "HIGHEST" not in str(kernel.lower(a).as_text())


def test_fit_runs_its_kernels_at_highest_precision(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []
    run_em = fit_module._run_em

    def recording_run_em(*args: Any, **kwargs: Any) -> Any:
        seen.append(jax.config.jax_default_matmul_precision)
        return run_em(*args, **kwargs)

    monkeypatch.setattr(fit_module, "_run_em", recording_run_em)
    spec, data, group = _cases()["2pl"]()
    with _float32():
        fit(spec, data, group=group, method=BAEM(tol=TOL))
    assert seen and set(seen) == {_precision.MATMUL_PRECISION}


# ---- BAEM(e_step_dtype=...) ------------------------------------------------------------------


@pytest.mark.parametrize("value", ["float32", "float64", "half", 16])
def test_invalid_e_step_dtype(value: object) -> None:
    with pytest.raises(SpecificationError, match="e_step_dtype"):
        BAEM(e_step_dtype=value)  # type: ignore[arg-type]


def test_e_step_dtype_excludes_warmup() -> None:
    with pytest.raises(SpecificationError, match="at most one"):
        BAEM(e_step_dtype="float16", warmup_dtype="float32")


def test_e_step_dtype_unsupported_fits() -> None:
    spec, data, _ = _cases()["2pl"]()
    method = BAEM(e_step_dtype="float16")
    with pytest.raises(SpecificationError, match="e_step_dtype"):
        fit(spec, data, method=method, n_starts=2, key=jax.random.key(0))


@cache
def _fit_e_step(case: str, e_step_dtype: str) -> tuple[FitResult, list[type[Warning]]]:
    spec, data, group = _cases()[case]()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = fit(
            spec,
            data,
            group=group,
            method=BAEM(tol=TOL, e_step_dtype=e_step_dtype),  # type: ignore[arg-type]
        )
    return res, [w.category for w in caught]


@pytest.mark.slow
@pytest.mark.parametrize("case", ["2pl", "grm", "two_group"])
@pytest.mark.parametrize("e_step_dtype", ["float16", "bfloat16"])
def test_e_step_dtype_within_stated_accuracy(case: str, e_step_dtype: str) -> None:
    ref = _fit(case, "float64")
    res, categories = _fit_e_step(case, e_step_dtype)
    assert ExperimentalWarning in categories
    assert res.dtype == "float64"
    np.testing.assert_allclose(res._eta, ref._eta, rtol=0, atol=ETA_ATOL_16[e_step_dtype])
    np.testing.assert_allclose(_se(res), _se(ref), rtol=2e-2)
    # The reported log-likelihood is the full-precision one at the reduced fit's estimates.
    assert abs(ref.loglik - res.loglik) < 0.05
    assert e_step_dtype in res.summary()


def test_e_step_dtype_loglik_is_full_precision() -> None:
    res, _ = _fit_e_step("2pl", "float16")
    _, data, _ = _cases()["2pl"]()
    table = res.parameters.drop(columns=["estimate", "se"])
    table["value"] = res.parameters["estimate"]
    table["free"] = False
    spec, _, _ = _cases()["2pl"]()
    at_estimates = fit(spec, data, table=table, se=None)
    assert res.loglik == pytest.approx(at_estimates.loglik, rel=1e-12, abs=1e-9)


def test_float16_e_step_does_not_overflow_with_large_counts() -> None:
    # Four items: a frequent pattern times the weight 1000 counts far above 65504, float16's max.
    df = _simulate(2000, 4, seed=7)
    df = df.fillna(0.0)
    spec = Model.uniform(TwoPL(), items=df.columns)
    ref = fit(spec, df, se=None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        res = fit(
            spec,
            df,
            weights=np.full(len(df), 1000.0),
            method=BAEM(e_step_dtype="float16"),
            se=None,
        )
    assert np.isfinite(res.loglik)
    np.testing.assert_allclose(res._eta, ref._eta, rtol=0, atol=ETA_ATOL_16["float16"])


def test_e_step_dtype_json_round_trip() -> None:
    res, _ = _fit_e_step("2pl", "bfloat16")
    loaded = FitResult.from_json(res.to_json())
    assert isinstance(loaded._method, BAEM)
    assert loaded._method.e_step_dtype == "bfloat16"
    assert loaded.loglik == res.loglik
