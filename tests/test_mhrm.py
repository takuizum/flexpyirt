"""MH-RM estimation (DESIGN.md §42, VALIDATION.md V74).

V74a: agreement with BA-EM on product grids for two factors; V74b: the six-factor
independent-cluster model against separate unidimensional fits (exact factorization); V74c: mirt's
MH-RM (the six-factor exploratory 2PL of V78c and a three-factor confirmatory GRM); V74d: unit
tests (derivatives, determinism, specification errors). MH-RM is stochastic, so the tolerances of
V74a-c come from its Monte Carlo spread over seeds, measured when the tests were written.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import replace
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
    GPCM,
    GRM,
    MHRM,
    SOMALA,
    FitResult,
    Model,
    Normal,
    Quadrature,
    ThreePL,
    TwoPL,
    _mhrm,
    fit,
)
from flexpyirt._compile import prepare
from flexpyirt._mhrm import _solve
from flexpyirt.errors import ConvergenceWarning, FlexpyirtWarning, SpecificationError

REFERENCE = Path(__file__).parent / "reference"
# Short stages for the quick tests: they check the plumbing, not the accuracy.
QUICK = MHRM(n_burn_in=20, n_sem_cycles=10, max_cycles=20, n_se_cycles=10)
# The same with a loose tolerance, so that fits (and bootstrap replicates) count as converged.
QUICK_CONVERGED = MHRM(
    n_burn_in=20, n_sem_cycles=10, max_cycles=40, n_se_cycles=10, stopping="absolute", tol=0.5
)


@cache
def _two_factor_data(n: int = 2000, seed: int = 1) -> pd.DataFrame:
    """Two correlated factors (0.4), five items each, 2PL."""
    rng = np.random.default_rng(seed)
    j = 10
    slopes = np.zeros((j, 2))
    slopes[:5, 0] = rng.uniform(1, 2, 5)
    slopes[5:, 1] = rng.uniform(1, 2, 5)
    d = rng.normal(0, 1, j)
    theta = rng.multivariate_normal([0, 0], [[1, 0.4], [0.4, 1]], n)
    y = (rng.random((n, j)) < 1 / (1 + np.exp(-(theta @ slopes.T + d)))).astype(int)
    return pd.DataFrame(y, columns=[f"i{k}" for k in range(j)])


def _confirmatory(items: list[str]) -> Model:
    return Model.uniform(TwoPL(), items=items).with_factors({"F1": items[:5], "F2": items[5:]})


@cache
def _polytomous_data(kind: str, n: int = 2000, seed: int = 3) -> pd.DataFrame:
    """Two factors with cross-loadings; GRM (K=4) or GPCM (K=3) responses."""
    rng = np.random.default_rng(seed)
    j = 8
    slopes = np.zeros((j, 2))
    slopes[:4, 0] = rng.uniform(1.0, 1.8, 4)
    slopes[4:, 1] = rng.uniform(1.0, 1.8, 4)
    slopes[[1, 6], [1, 0]] = 0.6
    theta = rng.standard_normal((n, 2))
    lin = theta @ slopes.T  # (n, j)
    if kind == "GRM":
        d = np.sort(rng.normal(0, 1, (j, 3)), axis=1)[:, ::-1] + np.array([1.0, 0.0, -1.0])
        cum = 1 / (1 + np.exp(-(lin[:, :, None] + d[None])))  # P(y >= k), k = 1..3
        y = (rng.random((n, j))[:, :, None] < cum).sum(axis=2)
    else:
        d = np.c_[np.zeros(j), rng.normal(0.3, 0.5, j), rng.normal(0.0, 0.5, j)]
        z = np.arange(3)[None, None, :] * lin[:, :, None] + np.cumsum(d, axis=1)[None]
        p = np.exp(z - z.max(axis=2, keepdims=True))
        p /= p.sum(axis=2, keepdims=True)
        u = rng.random((n, j))[:, :, None]
        y = (u > np.cumsum(p, axis=2)).sum(axis=2)
    return pd.DataFrame(y, columns=[f"p{k}" for k in range(j)])


# ---- settings and specification (V74d) ------------------------------------------------------


def test_settings_are_validated() -> None:
    m = MHRM()
    assert (m.n_burn_in, m.n_sem_cycles, m.max_cycles, m.gain) == (150, 100, 2000, (0.1, 0.75))
    assert (m.stopping, m.tol) == ("relative", 0.25)
    assert MHRM(stopping="absolute").tol == 1e-3  # mirt's rule
    with pytest.raises(SpecificationError, match="stopping"):
        MHRM(stopping="mirt")  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="n_burn_in"):
        MHRM(n_burn_in=0)
    with pytest.raises(SpecificationError, match="gain"):
        MHRM(gain=(0.1, 0.4))
    with pytest.raises(SpecificationError, match="target_acceptance"):
        MHRM(target_acceptance=1.0)
    with pytest.raises(SpecificationError, match="tol"):
        MHRM(tol=0.0)


def test_tol_without_stopping_warns() -> None:
    """The unit of ``tol`` changed with the default rule (DESIGN §42.3)."""
    with pytest.warns(FlexpyirtWarning, match=r"default 0\.25.*stopping='absolute'") as record:
        method = MHRM(tol=1e-4)
    assert (method.stopping, method.tol) == ("relative", 1e-4)
    assert record[0].filename == __file__  # points at the caller
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert MHRM().stopping == "relative"
        chosen = MHRM(stopping="relative", tol=0.1)
        MHRM(stopping="absolute", tol=1e-4)
        assert replace(chosen, loglik=None).tol == 0.1  # as bootstrap() does


def test_unsupported_options_raise() -> None:
    data = _two_factor_data().iloc[:300]
    items = list(data.columns)
    model = _confirmatory(items)
    key = jax.random.key(0)
    with pytest.raises(SpecificationError, match="PRNG key"):
        fit(model, data, method=QUICK)
    with pytest.raises(SpecificationError, match="multidimensional"):
        fit(Model.uniform(TwoPL(), items=items), data, method=QUICK, key=key)
    three = Model.uniform(ThreePL(), items=items).with_factors({"F1": items[:5], "F2": items[5:]})
    with pytest.raises(SpecificationError, match="item models"):
        fit(three, data, method=QUICK, key=key)
    with pytest.raises(SpecificationError, match="se="):
        fit(model, data, method=QUICK, key=key, se="hessian")
    with pytest.raises(SpecificationError, match="n_starts"):
        fit(model, data, method=QUICK, key=key, n_starts=2)
    with pytest.raises(SpecificationError, match="weights"):
        fit(model, data, method=QUICK, key=key, weights=np.ones(len(data)))
    with pytest.raises(SpecificationError, match="louis"):
        fit(model, data, se="louis")


@pytest.mark.parametrize("method", [MHRM(), SOMALA()], ids=["MHRM", "SOMALA"])
def test_testlet_copulas_raise(method: MHRM | SOMALA) -> None:
    """Both estimators assume local independence: they must not ignore the copulas (#420)."""
    data = _two_factor_data().iloc[:300]
    items = list(data.columns)
    model = _confirmatory(items).with_copula(testlets={"t1": items[:2], "t2": items[5:7]})
    name = type(method).__name__
    with pytest.raises(SpecificationError, match=f"{name} does not support testlet copulas"):
        fit(model, data, method=method, key=jax.random.key(0))


@pytest.mark.parametrize("method", [MHRM(), SOMALA()], ids=["MHRM", "SOMALA"])
def test_bootstrap_with_testlet_copulas_raises(method: MHRM | SOMALA) -> None:
    """A result saved before fit() refused the copulas must not be refitted without them (#420)."""
    data = _two_factor_data().iloc[:300]
    items = list(data.columns)
    model = _confirmatory(items).with_copula(testlets={"t1": items[:2]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        res = fit(model, data, method=BAEM(max_iter=1), quadrature=Quadrature(n_points=5), se=None)
    old = replace(res, _method=method)
    with pytest.raises(SpecificationError, match="testlet copulas"):
        old.bootstrap(data, n_replicates=2, key=jax.random.key(0))


def _static(
    model: Model, data: pd.DataFrame, group: np.ndarray | None = None
) -> tuple[_mhrm._Static, np.ndarray]:
    prep = prepare(model, data, group=group, item_names=None, table=None)
    table = prep.table
    n_free = int(table["free_id"].max()) + 1
    rows = table[table["free"]].drop_duplicates("free_id")
    eta = np.zeros(n_free)
    eta[rows["free_id"].to_numpy(dtype=int)] = rows["value"].to_numpy(dtype=float)
    return _mhrm._build(model, prep, n_free, 5), eta


def test_scattered_derivatives_match_autodiff_of_the_whole_likelihood() -> None:
    """Per-item derivatives mapped onto shared and latent parameters equal ``jax.hessian``."""
    data = _polytomous_data("GRM").iloc[:200].copy()
    data.iloc[::7, 2] = np.nan  # missing responses contribute nothing
    items = list(data.columns)
    model = (
        Model.uniform(GRM(4), items=items)
        .with_factors({"F1": items[:5], "F2": items[3:]})
        .equal_across_items(items=items[:2], params=["a1"])
    )
    st, eta0 = _static(model, data)
    rng = np.random.default_rng(0)
    eta = jnp.asarray(eta0 + 0.05 * rng.standard_normal(eta0.shape))
    theta = jnp.asarray(rng.standard_normal((st.y.shape[0], 2)))

    @jax.jit
    def reference(e: jax.Array) -> tuple[jax.Array, ...]:
        def total(x: jax.Array) -> jax.Array:
            return jnp.sum(_mhrm._person_logjoint(st, theta, x))

        per_person = jax.jacfwd(lambda x: _mhrm._person_logjoint(st, theta, x))(e)
        return total(e), jax.grad(total)(e), -jax.hessian(total)(e), per_person

    value, grad, neg_hess = jax.jit(_mhrm.complete_derivatives)(st, theta, eta)
    scores = jax.jit(_mhrm.person_scores)(st, theta, eta)
    ref_value, ref_grad, ref_hess, ref_scores = reference(eta)
    np.testing.assert_allclose(value, ref_value, rtol=1e-12)
    np.testing.assert_allclose(grad, ref_grad, atol=1e-9)
    np.testing.assert_allclose(neg_hess, ref_hess, atol=1e-9)
    np.testing.assert_allclose(scores.sum(axis=0), grad, atol=1e-9)
    np.testing.assert_allclose(scores, ref_scores, atol=1e-10)


@pytest.mark.slow
def test_same_key_same_fit_and_round_trip() -> None:
    data = _two_factor_data().iloc[:300]
    model = _confirmatory(list(data.columns))
    a = fit(model, data, method=QUICK, key=jax.random.key(7))
    b = fit(model, data, method=QUICK, key=jax.random.key(7))
    c = fit(model, data, method=QUICK, key=jax.random.key(8))
    pd.testing.assert_frame_equal(a.parameters, b.parameters)
    assert not np.allclose(a.parameters["estimate"], c.parameters["estimate"])
    assert a.se_method == "louis"
    assert a.n_iter == len(a.history)
    assert set(a.history["stage"]) <= {1, 2, 3}
    assert a.history["acceptance"].between(0.05, 0.95).all()
    assert "MH-RM" in a.summary()
    loaded = FitResult.from_json(a.to_json())
    assert loaded._method == QUICK
    pd.testing.assert_frame_equal(loaded.parameters, a.parameters)
    assert loaded.loglik == a.loglik
    assert json.loads(a.to_json())["method"]["type"] == "MHRM"
    # The log-likelihood is the deterministic one on the result's quadrature.
    assert a._quadrature.kind == "equispaced"
    scores = a.score(data.iloc[:5])
    assert scores.shape == (5, 4)


def test_track_params_keeps_eta_per_cycle_and_changes_nothing() -> None:
    data = _two_factor_data().iloc[:300]
    model = _confirmatory(list(data.columns))
    key = jax.random.key(7)
    plain = fit(model, data, method=QUICK, key=key)
    traced = fit(model, data, method=QUICK, key=key, track="params")
    assert plain.trace is None
    trace = traced.trace
    assert trace is not None
    # One row per history row, the same ``iter``, one labelled column per free parameter.
    assert list(trace["iter"]) == list(traced.history["iter"])
    free = traced.parameters[traced.parameters["free"]].drop_duplicates("free_id")
    assert trace.shape == (traced.n_iter, 1 + len(free))
    assert trace.columns[1:].is_unique
    # Confirmatory: the last row is the reported estimate, and max_change is the step between rows
    # (except at the start of stage 3, which moves from the stage-2 mean, not from the last row).
    last = trace.iloc[-1, 1:].to_numpy(dtype=float)
    expected = free.sort_values("free_id")["estimate"].to_numpy(dtype=float)
    np.testing.assert_allclose(last, expected)
    steps = np.abs(np.diff(trace.iloc[:, 1:].to_numpy(dtype=float), axis=0)).max(axis=1)
    stage = traced.history["stage"].to_numpy()
    same = stage[1:] == stage[:-1]
    np.testing.assert_allclose(steps[same], traced.history["max_change"].to_numpy()[1:][same])
    # Tracking is observation only.
    pd.testing.assert_frame_equal(plain.parameters, traced.parameters)
    pd.testing.assert_frame_equal(plain.history, traced.history)
    # Not saved: a round trip drops it.
    assert FitResult.from_json(traced.to_json()).trace is None
    # The returned frame is a copy.
    trace.iloc[0, 1] = 1e9
    assert traced.trace is not None and traced.trace.iloc[0, 1] != 1e9


def test_track_is_validated() -> None:
    data = _two_factor_data().iloc[:300]
    model = _confirmatory(list(data.columns))
    with pytest.raises(SpecificationError, match="track"):
        fit(model, data, method=QUICK, key=jax.random.key(0), track="all")  # type: ignore[arg-type]


# ---- V74a: two factors against BA-EM on product grids ----------------------------------------


@pytest.mark.slow
def test_confirmatory_2pl_agrees_with_baem() -> None:
    data = _two_factor_data()
    model = _confirmatory(list(data.columns))
    em = fit(model, data, method=BAEM(tol=1e-7))
    mh = fit(model, data, method=MHRM(), key=jax.random.key(0))
    assert mh.converged
    a = em.parameters[em.parameters["free"]]
    b = mh.parameters[mh.parameters["free"]]
    # Over five seeds (2026-12-02): largest |difference| 0.059, RMS 0.014; seed 0: 0.027.
    np.testing.assert_allclose(b["estimate"], a["estimate"], atol=0.06)
    # Louis SEs against Oakes: seed 0 within 2.0%, seed 1 within 2.2%.
    np.testing.assert_allclose(b["se"], a["se"], rtol=0.04)
    # The correlation and the log-likelihood on the same grid.
    assert float(b["estimate"].iloc[-1]) == pytest.approx(float(a["estimate"].iloc[-1]), abs=0.02)
    assert mh.loglik <= em.loglik + 1e-6
    assert mh.loglik == pytest.approx(em.loglik, abs=0.5)


@pytest.mark.slow
@pytest.mark.parametrize(("kind", "item_model"), [("GRM", GRM(4)), ("GPCM", GPCM(3))])
def test_exploratory_polytomous_agrees_with_baem(kind: str, item_model: GRM | GPCM) -> None:
    data = _polytomous_data(kind)
    model = Model.uniform(item_model, items=list(data.columns)).with_exploratory_factors(2)
    em = fit(model, data, method=BAEM(tol=1e-7))
    mh = fit(model, data, method=MHRM(), key=jax.random.key(1))
    assert mh.converged
    # Rotation-invariant comparisons: intercepts, communalities, oblimin loadings.
    d_cols = [c for c in em.items.columns if c.startswith("d")]
    np.testing.assert_allclose(mh.items[d_cols], em.items[d_cols], atol=0.06)
    lo_em, lo_mh = em.loadings(), mh.loadings()
    np.testing.assert_allclose(lo_mh.communality, lo_em.communality, atol=0.03)
    np.testing.assert_allclose(lo_mh.pattern, lo_em.pattern, atol=0.05)
    assert mh.loglik == pytest.approx(em.loglik, abs=0.5)
    # SEs are taken at the MH-RM estimate, so they inherit its Monte Carlo error: GPCM seed 1 has
    # p5.a1 0.06 (0.55 SE) above the MLE and its SE 9.3% above Oakes (unchanged with 4000 SE
    # cycles); with seed 2 every SE is within 3.5% (2026-12-02).
    se_ratio = mh.parameters["se"] / em.parameters["se"]
    assert float(np.nanmax(np.abs(se_ratio - 1.0))) < 0.10


# ---- V74b: exact factorization ---------------------------------------------------------------


@pytest.mark.slow
def test_six_independent_clusters_reproduce_separate_fits() -> None:
    from tests.test_adaptive_qmc import _cluster_data, _separate_fits

    data, blocks = _cluster_data()
    model = Model.uniform(TwoPL(), items=list(data.columns)).with_factors(
        {f"F{m + 1}": b for m, b in enumerate(blocks)}, correlated=False
    )
    res = fit(model, data, method=MHRM(), key=jax.random.key(2))
    assert res.converged
    assert res._quadrature.kind == "adaptive_qmc"
    params = res.parameters.set_index(["item", "param"])
    z, ratio = [], []
    for m, one in enumerate(_separate_fits()):
        for item, row in one.parameters.set_index("item").iterrows():
            if item == "__latent__":
                continue
            name = "d" if row["param"] == "d" else f"a{m + 1}"
            got = params.loc[[(str(item), name)]].iloc[0]
            z.append((float(got["estimate"]) - float(row["estimate"])) / float(row["se"]))
            ratio.append(float(got["se"]) / float(row["se"]))
    z_arr, ratio_arr = np.abs(np.array(z)), np.array(ratio)
    # MH-RM's Monte Carlo error in SE units (2026-12-02, seeds 0-2): the weakly determined slope
    # q22.a6 (2.36, SE 0.40) is the worst, 0.87 SE off with seed 2 (absolute 0.35); RMS 0.15 SE.
    # Its SE, taken at the MH-RM estimate, is 34% low there; the median SE ratio is within 1%.
    assert float(z_arr.max()) < 1.0
    assert float(np.sqrt(np.mean(z_arr**2))) < 0.3
    assert abs(float(np.median(ratio_arr)) - 1.0) < 0.03
    # The adaptive-QMC log-likelihood of an estimate below the maximum (V78a: -1.09 at the MLE).
    total = sum(f.loglik for f in _separate_fits())
    assert total - 3.0 < res.loglik < total + 0.5


# ---- V74c: mirt's MH-RM ---------------------------------------------------------------------


def _align(reference: np.ndarray, loadings: np.ndarray) -> np.ndarray:
    """Permute and reflect the columns of ``loadings`` to best match ``reference``."""
    from scipy.optimize import linear_sum_assignment

    cross = np.abs(reference.T @ loadings)
    _, cols = linear_sum_assignment(-cross)
    aligned = loadings[:, cols]
    return aligned * np.sign(np.sum(aligned * reference, axis=0))


def _reference_data(ref: dict[str, Any]) -> pd.DataFrame:
    data = pd.DataFrame(np.asarray(ref["patterns"], dtype=float), columns=ref["items"])
    return data.loc[data.index.repeat(np.asarray(ref["counts"], dtype=int))].reset_index(drop=True)


@pytest.mark.slow
def test_six_factor_exploratory_against_mirt_mhrm() -> None:
    from tests._reference import check_reference_meta

    ref = json.loads((REFERENCE / "v78_mhrm.json").read_text())
    check_reference_meta(ref["meta"])
    data = _reference_data(ref)
    model = Model.uniform(TwoPL(), items=ref["items"]).with_exploratory_factors(6)
    res = fit(model, data, method=MHRM(), key=jax.random.key(3), se=None)
    assert res.converged
    fits = ref["fits"]
    d_mhrm = np.array([f["d"] for f in fits])
    h2_mhrm = np.array([f["h2"] for f in fits])
    tol_d = max(0.04, 4.0 * float(d_mhrm.std(axis=0).max()))
    tol_h2 = max(0.04, 4.0 * float(h2_mhrm.std(axis=0).max()))
    np.testing.assert_allclose(res.items["d"].to_numpy(), d_mhrm.mean(axis=0), atol=tol_d)
    lo = res.loadings(rotation="oblimin")
    np.testing.assert_allclose(lo.communality.to_numpy(), h2_mhrm.mean(axis=0), atol=tol_h2)
    for f in fits:
        ob_ref = np.asarray(f["oblimin"])
        np.testing.assert_allclose(_align(ob_ref, lo.pattern.to_numpy()), ob_ref, atol=0.08)


@cache
def _v74() -> dict[str, Any]:
    data: dict[str, Any] = json.loads((REFERENCE / "v74_mhrm.json").read_text())
    return data


def _v74_model(items: list[str]) -> Model:
    return Model.uniform(GRM(4), items=items).with_factors(
        {"F1": items[0:5], "F2": items[4:9], "F3": items[8:12]}
    )


def _mirt_order(res: FitResult, labels: list[str]) -> pd.DataFrame:
    """flexpyirt's free parameters in mirt's order (labels ``item.param``)."""
    rows = res.parameters[res.parameters["free"]]
    names = {
        f"{item}.{param}": k
        for k, (item, param) in enumerate(zip(rows["item"], rows["param"], strict=True))
    }
    renamed = []
    for label in labels:
        item, param = label.split(".", 1)
        if item == "GROUP":
            a, b = sorted(param.removeprefix("COV_"))  # mirt's COV_21 is cor_12
            label = f"__latent__.cor_{a}{b}"
        renamed.append(names[label])
    return rows.iloc[renamed]


@pytest.mark.slow
def test_confirmatory_grm_against_mirt_mhrm_and_em() -> None:
    from tests._reference import check_reference_meta

    ref = _v74()
    check_reference_meta(ref["meta"])
    data = _reference_data(ref)
    model = _v74_model(ref["items"])
    res = fit(model, data, method=MHRM(), key=jax.random.key(4))
    assert res.converged
    em = ref["em"]
    ours = _mirt_order(res, em["labels"])
    est_em = np.asarray(em["estimate"])
    mh_est = np.array([f["estimate"] for f in ref["fits"]])
    mh_se = np.array([f["se"] for f in ref["fits"]])
    # Estimates against mirt EM (the MLE), with the tolerance from mirt's MH-RM spread around it
    # (2026-12-02: mirt's three seeds at most 0.054 off, RMS 0.015; flexpyirt seeds 4-6 at most
    # 0.045, RMS 0.013).
    spread = float(np.abs(mh_est - est_em).max())
    np.testing.assert_allclose(ours["estimate"], est_em, atol=max(0.06, 1.5 * spread))
    # Louis SEs against mirt's Oakes SEs (seeds 4-6: ratios 0.96-1.04). mirt's own MH-RM SEs are
    # much noisier (ratios to Oakes 0.85-1.69), so they only bound ours.
    se_em = np.asarray(em["se"])
    np.testing.assert_allclose(ours["se"], se_em, rtol=0.06)
    worst_ours = float(np.max(np.abs(ours["se"].to_numpy() / se_em - 1.0)))
    assert worst_ours < float(np.max(np.abs(mh_se / se_em - 1.0)))
    # flexpyirt's 15^3 grid against mirt's 21^3 (flexpyirt EM: 0.22 above mirt's EM value).
    assert res.loglik == pytest.approx(em["loglik"], abs=1.0)


@pytest.mark.slow
def test_baem_and_mhrm_scores_and_rotation_agree() -> None:
    """Results of an MH-RM fit run through scoring and rotation (DESIGN.md §42.5-§42.6)."""
    data = _polytomous_data("GRM")
    model = Model.uniform(GRM(4), items=list(data.columns)).with_exploratory_factors(2)
    em = fit(model, data, method=BAEM(tol=1e-7))
    mh = fit(model, data, method=MHRM(), key=jax.random.key(5))
    rot_em, rot_mh = em.rotate("oblimin"), mh.rotate("oblimin")
    np.testing.assert_allclose(
        rot_mh.score(data.iloc[:20]).to_numpy(), rot_em.score(data.iloc[:20]).to_numpy(), atol=0.08
    )
    lo = mh.loadings(se=True)
    assert lo.pattern_se is not None
    assert np.all(np.isfinite(lo.pattern_se.to_numpy()))


# ---- multiple groups (DESIGN.md §42.1, second stage) -------------------------------------------


@cache
def _two_group_data() -> tuple[pd.DataFrame, np.ndarray]:
    """Two groups, two correlated factors, 2PL; the focal group has other latent moments."""
    rng = np.random.default_rng(21)
    j = 10
    slopes = np.zeros((j, 2))
    slopes[:5, 0] = rng.uniform(1, 2, 5)
    slopes[5:, 1] = rng.uniform(1, 2, 5)
    slopes[4, 1] = 0.6
    d = rng.normal(0, 0.8, j)

    def draw(n: int, mean: list[float], cov: list[list[float]]) -> np.ndarray:
        theta = rng.multivariate_normal(mean, cov, n)
        prob = 1 / (1 + np.exp(-(theta @ slopes.T + d)))
        out: np.ndarray = (rng.random(prob.shape) < prob).astype(int)
        return out

    y = np.vstack(
        [
            draw(1200, [0, 0], [[1, 0.3], [0.3, 1]]),
            draw(1000, [0.4, -0.2], [[1.3, 0.5], [0.5, 0.8]]),
        ]
    )
    items = [f"i{k}" for k in range(j)]
    return pd.DataFrame(y, columns=items), np.array(["ref"] * 1200 + ["foc"] * 1000)


def _two_group_model(items: list[str]) -> Model:
    return (
        Model.uniform(TwoPL(), items=items)
        .with_factors({"F1": items[:5], "F2": items[4:]})
        .with_groups({"ref": Normal(), "foc": Normal.free()})
        .equal_across_groups(items=items[:6])
    )


def test_derivatives_in_chunks_of_persons_equal_one_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    """A large problem is summed over chunks of persons: same values as all persons at once.

    203 persons in chunks of 41 (the last one padded), two groups, some responses missing.
    """
    data, groups = _two_group_data()
    data, groups = data.iloc[1100:1303].reset_index(drop=True), groups[1100:1303]
    rng = np.random.default_rng(2)
    data = data.mask(rng.random(data.shape) < 0.1)
    st, eta0 = _static(_two_group_model(list(data.columns)), data, groups)
    eta = jnp.asarray(eta0 + 0.05 * rng.standard_normal(eta0.shape))
    theta = jnp.asarray(rng.standard_normal((st.y.shape[0], 2)))
    assert _mhrm._person_chunks(st, theta) is None
    one_pass = _mhrm.complete_derivatives(st, theta, eta)
    scores = _mhrm.person_scores(st, theta, eta)

    per_person = sum(int(np.prod(block.free.shape)) for block in st.blocks)
    per_person += int(np.prod(st.latent.free.shape)) * theta.shape[1]
    monkeypatch.setattr(_mhrm, "_CHUNK_ELEMENTS", 41 * per_person)
    chunks = _mhrm._person_chunks(st, theta)
    assert chunks is not None
    assert chunks[1].shape == (5, 41, 2)
    for chunked, whole in zip(_mhrm.complete_derivatives(st, theta, eta), one_pass, strict=True):
        np.testing.assert_allclose(chunked, whole, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(_mhrm.person_scores(st, theta, eta), scores, rtol=0, atol=1e-13)


def test_two_group_derivatives_match_autodiff_and_a_direct_likelihood() -> None:
    """Group-wise item parameters and latent moments: mapped derivatives equal ``jax.hessian``."""
    from scipy.stats import multivariate_normal

    data, groups = _two_group_data()
    data, groups = data.iloc[1100:1300].reset_index(drop=True), groups[1100:1300]
    items = list(data.columns)
    model = _two_group_model(items)
    st, eta0 = _static(model, data, groups)
    rng = np.random.default_rng(1)
    eta = jnp.asarray(eta0 + 0.05 * rng.standard_normal(eta0.shape))
    theta = jnp.asarray(rng.standard_normal((st.y.shape[0], 2)))

    def total(x: jax.Array) -> jax.Array:
        return jnp.sum(_mhrm._person_logjoint(st, theta, x))

    value, grad, neg_hess = jax.jit(_mhrm.complete_derivatives)(st, theta, eta)
    scores = jax.jit(_mhrm.person_scores)(st, theta, eta)
    np.testing.assert_allclose(value, total(eta), rtol=1e-12)
    np.testing.assert_allclose(grad, jax.grad(total)(eta), atol=1e-9)
    np.testing.assert_allclose(neg_hess, -jax.hessian(total)(eta), atol=1e-9)
    per_person = jax.jacfwd(lambda x: _mhrm._person_logjoint(st, theta, x))(eta)
    np.testing.assert_allclose(scores, per_person, atol=1e-10)

    # The complete-data log-likelihood written out from the parameter table, group by group.
    prep = prepare(model, data, group=groups, item_names=None, table=None)
    table = prep.table.copy()
    values = table["value"].to_numpy(dtype=float).copy()
    free = table["free"].to_numpy(dtype=bool)
    values[free] = np.asarray(eta)[table["free_id"].to_numpy()[free]]
    table["value"] = values
    th = np.asarray(theta)
    expected = 0.0
    for code, name in enumerate(prep.group_names):
        rows = prep.group == code
        sub = table[table["group"] == name].set_index(["item", "param"])["value"]
        a = np.array([[sub[(i, "a1")], sub[(i, "a2")]] for i in items])
        d = np.array([sub[(i, "d")] for i in items])
        p = 1 / (1 + np.exp(-(th[rows] @ a.T + d)))
        y = prep.y[rows]
        expected += float(np.sum(np.where(y == 1, np.log(p), np.log1p(-p))))
        lat = sub.loc["__latent__"]
        cov = np.array(
            [
                [lat["var_1"], lat["cor_12"] * np.sqrt(lat["var_1"] * lat["var_2"])],
                [lat["cor_12"] * np.sqrt(lat["var_1"] * lat["var_2"]), lat["var_2"]],
            ]
        )
        mean = [lat["mean_1"], lat["mean_2"]]
        expected += float(np.sum(multivariate_normal(mean, cov).logpdf(th[rows])))
    assert float(value) == pytest.approx(expected, rel=1e-12)


@pytest.mark.slow
def test_two_groups_agree_with_baem() -> None:
    data, groups = _two_group_data()
    model = _two_group_model(list(data.columns))
    em = fit(
        model, data, group=groups, method=BAEM(tol=1e-8), quadrature=Quadrature.gauss_hermite(31)
    )
    mh = fit(model, data, group=groups, method=MHRM(), key=jax.random.key(0))
    assert mh.converged
    free = em.parameters["free"].to_numpy(dtype=bool)
    est_em = em.parameters["estimate"].to_numpy(dtype=float)[free]
    est_mh = mh.parameters["estimate"].to_numpy(dtype=float)[free]
    se_em = em.parameters["se"].to_numpy(dtype=float)[free]
    # Monte Carlo error of the stopped Robbins-Monro iterates: 0.08 or one SE (as V74 and V90).
    assert np.all(np.abs(est_mh - est_em) <= np.maximum(0.08, se_em))
    se_mh = mh.parameters["se"].to_numpy(dtype=float)[free]
    # At the MH-RM estimate (its Monte Carlo error moves the SEs of weakly determined
    # parameters by up to a third); at the EM maximum see the test below.
    np.testing.assert_allclose(se_mh, se_em, rtol=0.35)
    assert mh.loglik <= em.loglik + 1e-6
    # Each estimate is off by a few tenths of an SE (Monte Carlo error), which costs about
    # 0.5 * sum (delta / SE)^2 ~ 0.05 per parameter in log-likelihood.
    assert mh.loglik > em.loglik - max(0.5, 0.05 * em.n_params)
    scores = mh.score(data.iloc[[0, 1500]], group=groups[[0, 1500]])
    assert scores.shape == (2, 4)


@pytest.mark.slow
def test_two_group_louis_information_at_the_mle_matches_oakes() -> None:
    """Louis (1982) from the sampler at the BA-EM maximum reproduces the Oakes SEs (§42.4)."""
    data, groups = _two_group_data()
    model = _two_group_model(list(data.columns))
    em = fit(
        model, data, group=groups, method=BAEM(tol=1e-9), quadrature=Quadrature.gauss_hermite(31)
    )
    assert em.vcov is not None
    st, _ = _static(model, data, groups)
    eta = jnp.asarray(em._eta)
    theta = jnp.zeros((st.y.shape[0], 2))
    theta, _, scale = _mhrm._warmup(
        st,
        jax.random.key(0),
        theta,
        eta,
        jnp.asarray(1.0),
        jnp.asarray(True),
        target=0.3,
        n_steps=300,
    )
    info, _ = _mhrm._louis(st, jax.random.key(1), theta, eta, scale, n_cycles=8000)
    se = np.sqrt(np.diag(np.linalg.inv(np.asarray(info))))
    # Measured 2026-12-02: within 3% with 8000 cycles here (V90's data: 0.4% with 4000); with
    # 2000 cycles one seed was 14% off for a focal-only item (Monte Carlo error of the average).
    np.testing.assert_allclose(se, np.sqrt(np.diag(em.vcov)), rtol=0.05)


# ---- V93: bootstrap and profile intervals of MH-RM fits (DESIGN.md §42.9) ---------------------


@pytest.mark.slow
def test_bootstrap_refits_by_mhrm() -> None:
    """A replicate is fit_mhrm on its resampled rows with the replicate's key; keys reproduce."""
    data = _two_factor_data(400)
    model = _confirmatory(list(data.columns))
    res = fit(model, data, method=QUICK_CONVERGED, key=jax.random.key(11), se=None)
    key = jax.random.key(12)
    boot = res.bootstrap(data, n_replicates=2, key=key, kind="nonparametric")
    assert boot.n_converged == 2
    again = res.bootstrap(data, n_replicates=2, key=key, kind="nonparametric")
    pd.testing.assert_frame_equal(boot.replicates, again.replicates)
    k_draw, k_fit = jax.random.split(jax.random.split(key, 2)[1])
    rows = np.asarray(jax.random.randint(k_draw, (400,), 0, 400))
    table = res.parameters.copy()
    table["value"] = table["estimate"]
    prep = prepare(
        model, data.iloc[rows].to_numpy(float), group=None, item_names=list(data.columns),
        table=table.drop(columns=["estimate", "se"]),
    )  # fmt: skip
    direct = _mhrm.fit_mhrm(
        model,
        prep,
        method=QUICK_CONVERGED,
        quadrature=res._quadrature,
        se=None,
        eta0=res._eta,
        key=k_fit,
    )
    np.testing.assert_allclose(boot.replicates.iloc[1], direct._eta, atol=1e-12)
    parametric = res.bootstrap(data, n_replicates=2, key=key, statistic=lambda f, x: f.loglik)
    assert parametric.statistics is not None and parametric.statistics.shape == (2,)


@pytest.mark.slow
def test_profile_ci_of_mhrm_fit_is_the_baem_profile() -> None:
    """Profiled by BA-EM on the result's quadrature: the BA-EM fit's interval (V93a)."""
    data = _two_factor_data(1000)
    model = _confirmatory(list(data.columns))
    res = fit(model, data, method=MHRM(), key=jax.random.key(1), se=None)
    em = fit(model, data, quadrature=res._quadrature, method=BAEM(tol=1e-9), se=None)
    params = ["i0.a1", "i7.d", "latent.cor_12"]
    got = res.profile_ci(data, params=params)
    expected = em.profile_ci(data, params=params)
    np.testing.assert_allclose(
        got[["estimate", "lower", "upper"]], expected[["estimate", "lower", "upper"]], atol=1e-6
    )


@pytest.mark.slow
def test_mhrm_bootstrap_study() -> None:
    """V93b: the committed study (validation/simulation/mhrm_bootstrap.py, B = 200)."""
    out = json.loads(
        (
            Path(__file__).parents[1] / "validation" / "simulation" / "mhrm_bootstrap.json"
        ).read_text()
    )
    summary = out["summary"]
    assert out["n_converged"] >= 0.95 * out["n_boot"]
    assert summary["replicate_diff_over_se_max"] < 0.3
    lo, hi = summary["boot_se_ratio_mhrm_em"]
    assert lo > 0.95 and hi < 1.08
    lo, hi = summary["boot_se_over_oakes"]
    assert lo > 0.85 and hi < 1.25


def test_solve_uses_the_pseudo_inverse_only_for_a_singular_matrix() -> None:
    regular = np.array([[2.0, 0.5], [0.5, 1.0]])
    vec = np.array([1.0, 2.0])
    np.testing.assert_allclose(
        _solve(jnp.asarray(regular), jnp.asarray(vec)), np.linalg.solve(regular, vec), rtol=1e-12
    )
    # A singular matrix gives the solution of least norm, not NaN.
    solution = _solve(jnp.ones((2, 2)), jnp.asarray([2.0, 2.0]))
    np.testing.assert_allclose(solution, [1.0, 1.0], rtol=1e-12)


# ---- V74e: the relative stopping rule --------------------------------------------------------


def test_mean_newton_step_against_its_formula() -> None:
    gamma = np.array([[4.0, 1.0], [1.0, 2.0]])
    change = np.array([0.3, -0.2])
    expected = change / 0.5 / np.sqrt(np.diag(np.linalg.inv(gamma)))
    np.testing.assert_allclose(_mhrm.mean_newton_step(change, 0.5, gamma), expected, rtol=1e-12)
    # Not positive definite: the diagonal alone.
    indefinite = np.array([[4.0, 5.0], [5.0, 1.0]])
    np.testing.assert_allclose(
        _mhrm.mean_newton_step(change, 0.5, indefinite), change / 0.5 * [2.0, 1.0], rtol=1e-12
    )


def test_the_relative_rule_needs_both_conditions() -> None:
    many = np.full(100, 0.1)
    assert _mhrm.relative_rule_met(*_mhrm.relative_statistic(many), 0.25)
    # One parameter that still moves hardly shows in the root mean square.
    many[3] = 1.0
    rms, largest = _mhrm.relative_statistic(many)
    assert rms < 0.25 and largest == 1.0
    assert not _mhrm.relative_rule_met(rms, largest, 0.25)
    assert not _mhrm.relative_rule_met(0.3, 0.3, 0.25)
    assert _mhrm.relative_statistic(np.empty(0)) == (0.0, 0.0)


def test_the_relative_rule_stops_at_the_first_check_that_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_mhrm, "_FIRST_CHECK", 20)
    monkeypatch.setattr(_mhrm, "_CHECK_EVERY", 10)
    steps: list[np.ndarray] = []
    original = _mhrm.mean_newton_step

    def spy(change: np.ndarray, total_gain: float, info: np.ndarray) -> np.ndarray:
        steps.append(original(change, total_gain, info))
        # The traced iterates give the same change, and the gains the same sum.
        calls.append((change, total_gain))
        return steps[-1]

    calls: list[tuple[np.ndarray, float]] = []
    monkeypatch.setattr(_mhrm, "mean_newton_step", spy)
    data = _two_factor_data().iloc[:300]
    method = MHRM(
        n_burn_in=60, n_sem_cycles=20, max_cycles=400, stopping="relative", tol=0.2, loglik=None
    )
    res = fit(
        _confirmatory(list(data.columns)),
        data,
        method=method,
        key=jax.random.key(1),
        se=None,
        track="params",
    )
    assert res.converged
    met = [_mhrm.relative_rule_met(*_mhrm.relative_statistic(u), 0.2) for u in steps]
    assert met == [False] * (len(met) - 1) + [True]
    last = 20 + 10 * (len(steps) - 1)
    assert res.n_iter == 80 + last
    assert res.trace is not None
    path = res.trace.drop(columns="iter").to_numpy()[80:]
    gains = (0.1 / np.arange(last // 2 + 1, last + 1)) ** 0.75
    np.testing.assert_allclose(calls[-1][0], path[last - 1] - path[last // 2 - 1], atol=1e-12)
    np.testing.assert_allclose(calls[-1][1], gains.sum(), rtol=1e-12)


def test_the_warning_of_the_relative_rule_says_what_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _two_factor_data().iloc[:200]
    model = _confirmatory(list(data.columns))
    key = jax.random.key(0)
    with pytest.warns(ConvergenceWarning, match="never checked"):
        fit(model, data, method=QUICK, key=key, se=None)
    monkeypatch.setattr(_mhrm, "_FIRST_CHECK", 10)
    monkeypatch.setattr(_mhrm, "_CHECK_EVERY", 10)
    with pytest.warns(ConvergenceWarning, match="mean Newton step was .* standard errors"):
        fit(model, data, method=replace(QUICK, tol=1e-6), key=key, se=None)


def test_a_file_of_schema_20_reads_as_the_absolute_rule() -> None:
    data = _two_factor_data().iloc[:200]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        res = fit(
            _confirmatory(list(data.columns)), data, method=QUICK, key=jax.random.key(0), se=None
        )
    payload = json.loads(res.to_json())
    assert payload["method"]["stopping"] == "relative"
    assert FitResult.from_json(json.dumps(payload))._method == QUICK
    payload["schema_version"] = 20
    del payload["model"]["latent_priors"]  # added in version 22
    del payload["method"]["stopping"]
    payload["method"]["tol"] = 1e-3
    old = FitResult.from_json(json.dumps(payload))._method
    assert old == replace(QUICK, stopping="absolute", tol=1e-3)


@pytest.mark.slow
def test_only_the_relative_rule_sees_an_unfinished_fit() -> None:
    """Two weak factors with a correlation of 0.95: mirt's rule stops at a wrong estimate."""
    rng = np.random.default_rng(5)
    slopes, intercepts = rng.uniform(0.5, 1.0, 12), rng.normal(size=12)
    theta = rng.multivariate_normal([0, 0], [[1, 0.95], [0.95, 1]], 20_000)
    p = 1 / (1 + np.exp(-(slopes * theta[:, np.repeat([0, 1], 6)] + intercepts)))
    data = pd.DataFrame((rng.random(p.shape) < p).astype(int), columns=[f"i{j}" for j in range(12)])
    items = list(data.columns)
    model = Model.uniform(TwoPL(), items=items).with_factors({"F1": items[:6], "F2": items[6:]})
    key = jax.random.key(1)
    mirt_rule = MHRM(stopping="absolute", loglik=None)
    stopped = fit(model, data, method=mirt_rule, key=key, se=None)
    correlation = float(stopped._eta[-1])
    assert stopped.converged and correlation < 0.85  # BA-EM: 0.960
    with pytest.warns(ConvergenceWarning, match="mean Newton step"):
        res = fit(model, data, method=MHRM(max_cycles=200, loglik=None), key=key, se=None)
    assert not res.converged
