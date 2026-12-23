"""EM without the expected-count table for item models linear in theta (DESIGN.md §4.2, #283).

Families of the 2PL / Rasch and GPCM / PCM kernels without missing responses give the M-step their
moments ``T = sum_p c_p 1[y = k] sum_q h_pq (theta_q, 1)`` instead of the ``(J, K, Q)`` table. Both
forms are the same function, so moments, M-steps, converged estimates, log-likelihoods and standard
errors must agree in float64. ``CompiledProblem.moments`` selects the form.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from flexpyirt import (
    BAEM,
    GPCM,
    GRM,
    PCM,
    EmpiricalHistogram,
    LogNormalPrior,
    Model,
    Normal,
    Quadrature,
    Rasch,
    ThreePL,
    TwoPL,
    _core,
    fit,
)
from flexpyirt._compile import compile_problem, prepare

fit_module = importlib.import_module("flexpyirt.fit")  # ``flexpyirt.fit`` is the function

ITEMS = [f"i{j}" for j in range(8)]
QUAD = Quadrature.equispaced(41, bounds=(-6, 6))
Problem = tuple[_core.CompiledProblem, jax.Array]


def _data(n_groups: int = 1, seed: int = 283) -> tuple[pd.DataFrame, np.ndarray]:
    """Items i0-i4 dichotomous, i5-i7 with 3 categories; two correlated factors, no missing."""
    rng = np.random.default_rng(seed)
    slopes, d = rng.uniform(0.8, 2.0, 8), rng.normal(0.0, 0.8, 8)
    n = 200 * n_groups
    f1 = rng.normal(size=n)
    f2 = 0.5 * f1 + np.sqrt(0.75) * rng.normal(size=n)
    z = slopes * np.where(np.arange(8) % 2 == 0, f1[:, None], f2[:, None]) + d
    p = 1.0 / (1.0 + np.exp(-z))
    y = (rng.uniform(size=p.shape) < p).astype(int)
    y[:, 5:] += (rng.uniform(size=(n, 3)) < p[:, 5:]).astype(int)
    return pd.DataFrame(y, columns=ITEMS), np.repeat([f"g{g}" for g in range(n_groups)], 200)


def _model(dichotomous: Any = None, polytomous: Any = None) -> Model:
    two = TwoPL() if dichotomous is None else dichotomous
    three = GPCM(n_categories=3) if polytomous is None else polytomous
    return Model.from_items({i: two if j < 5 else three for j, i in enumerate(ITEMS)})


def _problem(
    spec: Model, quad: Quadrature = QUAD, n_groups: int = 1, *, covariates: Any = None
) -> Problem:
    df, group = _data(n_groups)
    prep = prepare(
        spec,
        df,
        group=group if n_groups > 1 else None,
        item_names=None,
        table=None,
        covariates=covariates,
    )
    comp = compile_problem(spec, prep.y, prep.group, prep.table, quad, covariates=prep.covariates)
    return comp.problem, jnp.asarray(comp.eta0)


def _moments(problem: Problem) -> Problem:
    return replace(problem[0], moments=True), problem[1]


def _close(a: Any, b: Any, tol: float) -> None:
    a, b = np.asarray(a), np.asarray(b)
    scale = max(1.0, float(np.max(np.abs(b), initial=0.0)))
    np.testing.assert_allclose(a, b, rtol=0, atol=tol * scale)


def _perturbed(eta: jax.Array) -> jax.Array:
    return eta + 0.05 * jnp.asarray(np.random.default_rng(1).normal(size=eta.shape))


def _regression() -> Problem:
    x = pd.DataFrame({"x": np.random.default_rng(5).integers(0, 3, 200).astype(float)})
    return _problem(_model().with_latent_regression(["x"]), covariates=x)


TWO_FACTORS = {"f1": ITEMS[::2], "f2": ITEMS[1::2]}
CASES: dict[str, Callable[[], Problem]] = {
    "2pl-gpcm": lambda: _problem(_model()),
    "rasch-pcm": lambda: _problem(_model(Rasch(), PCM(n_categories=3))),
    "mixed-with-grm": lambda: _problem(_model(polytomous=GRM(n_categories=3))),
    "priors": lambda: _problem(_model().prior(param="a", dist=LogNormalPrior(0.0, 0.5))),
    "equal-slopes": lambda: _problem(_model().equal_across_items(items=None, params=["a"])),
    "histogram": lambda: _problem(_model().with_latent(EmpiricalHistogram())),
    "regression": _regression,
    "two-factors": lambda: _problem(
        _model().with_factors(TWO_FACTORS, correlated=True), Quadrature.equispaced(15)
    ),
    "qmc": lambda: _problem(
        _model().with_factors(TWO_FACTORS, correlated=True), Quadrature.qmc(500)
    ),
}


def test_dispatch() -> None:
    """Only complete families of the built-in linear kernels use moments, and only if it pays."""
    df, _ = _data()

    def uses(spec: Model, data: pd.DataFrame, **changes: Any) -> list[bool] | None:
        prep = prepare(spec, data, group=None, item_names=None, table=None)
        prob = compile_problem(spec, prep.y, prep.group, prep.table, QUAD).problem
        assert not prob.moments  # every reader of the table gets the table
        out = _core.with_moments(replace(prob, **changes))
        return None if out is None else [_core._uses_moments(out, fam) for fam in out.families]

    assert uses(_model(), df) == [True, True]
    assert uses(_model(Rasch(), PCM(n_categories=3)), df) == [True, True]
    assert uses(_model(polytomous=GRM(n_categories=3)), df) == [True, False]
    assert uses(_model(ThreePL()), df) == [False, True]
    assert uses(_model(ThreePL(), GRM(n_categories=3)), df) is None
    missing = df.astype(float)
    missing.iloc[0, 6] = np.nan
    assert uses(_model(), missing) == [True, False]
    missing.iloc[1, 0] = np.nan
    assert uses(_model(), missing) is None
    assert uses(_model(), df, e_step_dtype="bfloat16") is None
    # Three contrasts for one factor: too few to pay.
    few = Model.uniform(TwoPL(), items=ITEMS[:3])
    assert uses(few, df[ITEMS[:3]]) is None
    latents = {"g0": Normal.standard(), "g1": Normal.standard()}
    prob, _ = _problem(_model().with_groups(latents), n_groups=2)
    assert _core.with_moments(prob) is None
    prob, _ = CASES["2pl-gpcm"]()
    assert _core.with_moments(_core.cast_floats(prob, jnp.float32)) is None


def test_reliable() -> None:
    """A slope or intercept beyond the bound, or a non-finite estimate, is refused."""
    prob, eta = _moments(CASES["2pl-gpcm"]())
    fam = prob.families[0]
    a, d = (int(fam.free_index[0, 1, k]) for k in (0, 1))
    assert _core.moments_reliable(prob, eta)
    assert _core.moments_reliable(prob, eta.at[a].set(15.0).at[d].set(5.0))
    assert not _core.moments_reliable(prob, eta.at[a].set(-20.0))
    assert not _core.moments_reliable(prob, eta.at[d].set(101.0))
    assert not _core.moments_reliable(prob, eta.at[a].set(jnp.nan))


@pytest.mark.slow
def test_fit_falls_back_to_the_table(monkeypatch: pytest.MonkeyPatch) -> None:
    """``fit()`` from moments equals the table's; a steep solution is refitted with the table."""
    df, _ = _data()
    seen: list[bool] = []
    run = fit_module._run_reported

    def spy(runner: Any, problem: _core.CompiledProblem, *args: Any, **kwargs: Any) -> Any:
        seen.append(problem.moments)
        return run(runner, problem, *args, **kwargs)

    monkeypatch.setattr(fit_module, "_run_reported", spy)

    def run_fit() -> Any:
        return fit(_model(), df, quadrature=QUAD, method=BAEM(tol=1e-9, max_iter=2000), se="oakes")

    by_moments = run_fit()
    monkeypatch.setattr(_core, "MOMENT_MAX_LOGIT", 1.0)
    refitted = run_fit()
    monkeypatch.setattr(_core, "with_moments", lambda prob: None)
    table = run_fit()
    assert seen == [True, True, False, False]
    assert refitted.loglik == table.loglik
    pd.testing.assert_frame_equal(refitted.parameters, table.parameters)
    np.testing.assert_allclose(by_moments.loglik, table.loglik, rtol=1e-12)
    for column, tol in (("estimate", 1e-7), ("se", 1e-6)):
        np.testing.assert_allclose(
            by_moments.parameters[column], table.parameters[column], rtol=0, atol=tol
        )


@pytest.mark.slow
@pytest.mark.parametrize("name", CASES)
def test_moments_and_m_step_match_table(name: str) -> None:
    """The moments are those of the table, and the M-step from either is the same."""
    table, eta0 = CASES[name]()
    prob, eta = replace(table, moments=True), _perturbed(eta0)

    def step(p: _core.CompiledProblem, e: jax.Array) -> Any:
        counts, loglik = _core.e_step(p, e)
        return (
            counts,
            loglik,
            _core.m_step(p, e, counts, 3)
            if not p.latent.is_eh
            else (_core._m_step_eh(p, e, counts, 3)),
        )

    counts, loglik, new = jax.jit(step)(prob, eta)
    counts_t, loglik_t, new_t = jax.jit(step)(table, eta)
    assert not counts_t.m
    assert any(m is not None for m in counts.m)
    design = _core._design(prob.nodes)
    for m, r, r_t in zip(counts.m, counts.r, counts_t.r, strict=True):
        if m is None:
            _close(r, r_t, 1e-12)
        else:
            assert r.shape[-1] == 0  # the table is not computed
            _close(m, r_t[:, :, 1:] @ design, 1e-12)
    _close(counts.n, counts_t.n, 1e-12)
    _close(loglik, loglik_t, 1e-12)
    for a, b in zip(jax.tree.leaves(new), jax.tree.leaves(new_t), strict=True):
        _close(a, b, 1e-10)


def test_default_e_step_keeps_the_table() -> None:
    """Oakes' information, item fit, DIF and projection read ``r``: the default computes it."""
    prob, eta = CASES["2pl-gpcm"]()
    counts, _ = jax.jit(_core.e_step)(prob, eta)
    assert not counts.m
    assert all(r.shape[-1] == prob.nodes.shape[0] for r in counts.r)


@pytest.mark.slow
@pytest.mark.parametrize("unconstrained", [False, True])
@pytest.mark.parametrize("loop", ["em", "squarem", "anderson"])
def test_converged_fits_match_table(loop: str, unconstrained: bool) -> None:
    """Every EM loop: same estimates, log-likelihood and Oakes standard errors at convergence."""
    prob, eta0 = CASES["two-factors" if loop == "em" else "2pl-gpcm"]()
    table, prob = prob, replace(prob, moments=True)

    def run(p: _core.CompiledProblem, e: jax.Array) -> Any:
        out = getattr(_core, loop)(
            p, e, tol=1e-9, max_iter=3000, n_newton=3, unconstrained=unconstrained
        )
        return out, _core.information_oakes(table, out.eta)  # as fit() does: from the table

    (out, info), (out_t, info_t) = jax.jit(run)(prob, eta0), jax.jit(run)(table, eta0)
    assert bool(out.converged) and bool(out_t.converged)
    np.testing.assert_allclose(out.loglik, out_t.loglik, rtol=1e-12)
    np.testing.assert_allclose(out.eta, out_t.eta, rtol=0, atol=1e-7)
    se, se_t = (np.sqrt(np.diag(np.linalg.inv(np.asarray(i)))) for i in (info, info_t))
    np.testing.assert_allclose(se, se_t, rtol=1e-6)


@pytest.mark.parametrize("name", ["2pl-gpcm", "two-factors", "equal-slopes"])
def test_chunked_e_step_matches_flat(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The pattern-chunked E-step (no ``(P, Q)`` array) and its log-likelihood."""
    prob, eta0 = _moments(CASES[name]())
    eta = _perturbed(eta0)
    assert _core._moment_chunk_rows(prob) is None

    def step(p: _core.CompiledProblem, e: jax.Array) -> Any:
        return (*_core.e_step(p, e), _core._em_loglik(p, e))

    flat = jax.jit(step)(prob, eta)
    monkeypatch.setattr(_core, "_MOMENT_CHUNK_BYTES", 16 * 8 * prob.nodes.shape[0])
    assert _core._moment_chunk_rows(prob) == 16
    chunked = jax.jit(lambda p, e: step(p, e))(prob, eta)
    for a, b in zip(jax.tree.leaves(chunked), jax.tree.leaves(flat), strict=True):
        assert a.shape == b.shape
        _close(a, b, 1e-12)


def test_chunking_needs_every_family_on_moments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_core, "_MOMENT_CHUNK_BYTES", 8)
    for name in ("mixed-with-grm", "regression"):
        assert _core._moment_chunk_rows(_moments(CASES[name]())[0]) is None
    assert _core._moment_chunk_rows(_moments(CASES["2pl-gpcm"]())[0]) == 1
    assert _core._moment_chunk_rows(CASES["2pl-gpcm"]()[0]) is None
