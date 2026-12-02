"""Adaptive QMC quadrature for many factors (DESIGN.md §41.11, VALIDATION.md V78a/V78b).

V78a: with uncorrelated factors and every item loading on one factor, the marginal likelihood
factorizes, so a six-factor fit must reproduce six separate unidimensional fits. V78b: a
two-factor exploratory fit against a fine Gauss-Hermite product grid.
"""

from __future__ import annotations

import json
from functools import cache

import numpy as np
import pandas as pd
import pytest

from flexpyirt import BAEM, FitResult, Model, Quadrature, TwoPL, fit
from flexpyirt._adaptive import standard_points
from flexpyirt.errors import SpecificationError

D_FACTOR = 6
PER_FACTOR = 4


@cache
def _cluster_data(n: int = 1500, seed: int = 7) -> tuple[pd.DataFrame, list[list[str]]]:
    """Independent clusters: item block m loads on factor m only; factors uncorrelated."""
    rng = np.random.default_rng(seed)
    j = D_FACTOR * PER_FACTOR
    slopes = np.zeros((j, D_FACTOR))
    for m in range(D_FACTOR):
        slopes[PER_FACTOR * m : PER_FACTOR * (m + 1), m] = rng.uniform(1.0, 2.2, PER_FACTOR)
    d = rng.normal(0.0, 0.8, j)
    theta = rng.standard_normal((n, D_FACTOR))
    prob = 1.0 / (1.0 + np.exp(-(theta @ slopes.T + d)))
    y = (rng.random(prob.shape) < prob).astype(int)
    items = [f"q{k:02d}" for k in range(j)]
    blocks = [items[PER_FACTOR * m : PER_FACTOR * (m + 1)] for m in range(D_FACTOR)]
    return pd.DataFrame(y, columns=items), blocks


@cache
def _two_factor_data(n: int = 1500, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    j = 10
    slopes = np.zeros((j, 2))
    slopes[:5, 0] = rng.uniform(1, 2, 5)
    slopes[5:, 1] = rng.uniform(1, 2, 5)
    slopes[:, 0] += 0.3
    d = rng.normal(0, 1, j)
    theta = rng.standard_normal((n, 2))
    y = (rng.random((n, j)) < 1 / (1 + np.exp(-(theta @ slopes.T + d)))).astype(int)
    return pd.DataFrame(y, columns=[f"i{k}" for k in range(j)])


# ---- specification -------------------------------------------------------------------------


def test_quadrature_options() -> None:
    q = Quadrature.adaptive_qmc()
    assert (q.kind, q.n_points, q.sequence, q.proposal_scale) == (
        "adaptive_qmc",
        2048,
        "sobol",
        1.2,
    )
    with pytest.raises(SpecificationError, match="points"):
        Quadrature.adaptive_qmc(10)
    with pytest.raises(SpecificationError, match="sequence"):
        Quadrature.adaptive_qmc(sequence="random")
    with pytest.raises(SpecificationError, match="max_stages"):
        Quadrature.adaptive_qmc(max_stages=1)
    with pytest.raises(SpecificationError, match="proposal_scale"):
        Quadrature.adaptive_qmc(proposal_scale=0.5)
    with pytest.raises(SpecificationError, match="per-pattern"):
        q.grid(2)


def test_standard_points_are_deterministic_normal() -> None:
    z1 = standard_points(4096, 6)
    z2 = standard_points(4096, 6)
    np.testing.assert_array_equal(z1, z2)
    assert np.all(np.isfinite(z1))
    np.testing.assert_allclose(z1.mean(axis=0), 0.0, atol=0.01)
    np.testing.assert_allclose(z1.var(axis=0), 1.0, atol=0.02)


def test_unsupported_models_raise() -> None:
    data, blocks = _cluster_data()
    items = list(data.columns)
    quad = Quadrature.adaptive_qmc(128)
    one = Model.uniform(TwoPL(), items=items)
    with pytest.raises(SpecificationError, match="multidimensional"):
        fit(one, data, quadrature=quad)
    correlated = Model.uniform(TwoPL(), items=items).with_factors(
        {f"F{m + 1}": b for m, b in enumerate(blocks)}
    )
    with pytest.raises(SpecificationError, match="free parameters"):
        fit(correlated, data, quadrature=quad)
    expl = Model.uniform(TwoPL(), items=items).with_exploratory_factors(2)
    with pytest.raises(SpecificationError, match="n_starts"):
        fit(expl, data, quadrature=quad, n_starts=2, key=__import__("jax").random.key(0))
    with pytest.raises(SpecificationError, match="se="):
        fit(expl, data, quadrature=quad, se="sandwich")


def test_more_than_five_factors_need_adaptive_quadrature() -> None:
    data, blocks = _cluster_data()
    model = Model.uniform(TwoPL(), items=list(data.columns)).with_factors(
        {f"F{m + 1}": b for m, b in enumerate(blocks)}, correlated=False
    )
    with pytest.raises(SpecificationError, match="up to 5 factors"):
        fit(model, data, quadrature=Quadrature.qmc(1000))


# ---- V78a: exact factorization --------------------------------------------------------------


@cache
def _six_factor_fit() -> FitResult:
    data, blocks = _cluster_data()
    model = Model.uniform(TwoPL(), items=list(data.columns)).with_factors(
        {f"F{m + 1}": b for m, b in enumerate(blocks)}, correlated=False
    )
    return fit(model, data, method=BAEM(tol=1e-6), quadrature=Quadrature.adaptive_qmc())


@cache
def _separate_fits() -> list[FitResult]:
    data, blocks = _cluster_data()
    return [
        fit(
            Model.uniform(TwoPL(), items=b),
            data[b],
            method=BAEM(tol=1e-8),
            quadrature=Quadrature.gauss_hermite(61),
        )
        for b in blocks
    ]


@pytest.mark.slow
def test_six_factors_reproduce_separate_unidimensional_fits() -> None:
    res = _six_factor_fit()
    assert res.converged
    sep = _separate_fits()
    params = res.parameters.set_index(["item", "param"])
    worst = 0.0
    for m, one in enumerate(sep):
        for item, row in one.parameters.set_index("item").iterrows():
            if item == "__latent__":
                continue
            name = "d" if row["param"] == "d" else f"a{m + 1}"
            got = float(params.at[(item, name), "estimate"])  # type: ignore[arg-type]
            worst = max(worst, abs(got - float(row["estimate"])))
            se_got = float(params.at[(item, name), "se"])  # type: ignore[arg-type]
            assert se_got == pytest.approx(float(row["se"]), rel=2e-2), (item, name)
    # Measured with 2048 points (2026-12-01): 8.9e-3, SEs within 1.1%, log-likelihood -1.09 (the
    # importance-sampling estimate of a log-integral is biased low).
    assert worst < 2e-2
    assert res.loglik == pytest.approx(sum(f.loglik for f in sep), abs=2.0)


# ---- V78b: two factors against a fine product grid ------------------------------------------


@pytest.mark.slow
def test_two_factor_exploratory_against_gauss_hermite() -> None:
    data = _two_factor_data()
    model = Model.uniform(TwoPL(), items=list(data.columns)).with_exploratory_factors(2)
    grid = fit(model, data, method=BAEM(tol=1e-7), quadrature=Quadrature.gauss_hermite(41))
    adaptive = fit(model, data, method=BAEM(tol=1e-7), quadrature=Quadrature.adaptive_qmc())
    assert adaptive.loglik == pytest.approx(grid.loglik, abs=0.3)
    # Rotation-invariant comparisons: intercepts and rotated loadings.
    np.testing.assert_allclose(adaptive.items["d"], grid.items["d"], atol=2e-2)
    np.testing.assert_allclose(
        adaptive.loadings().pattern.to_numpy(), grid.loadings().pattern.to_numpy(), atol=2e-2
    )
    eap_grid = grid.score(data.iloc[:10], method="EAP")
    eap_adaptive = adaptive.score(data.iloc[:10])
    np.testing.assert_allclose(eap_adaptive.to_numpy(), eap_grid.to_numpy(), atol=5e-2)
    with pytest.raises(SpecificationError, match="adaptive QMC"):
        adaptive.score(data.iloc[:10], method="MAP")
    # JSON keeps the quadrature, and scoring works after loading.
    payload = json.loads(adaptive.to_json())
    assert payload["quadrature"]["type"] == "adaptive_qmc"
    loaded = FitResult.from_json(adaptive.to_json())
    pd.testing.assert_frame_equal(loaded.score(data.iloc[:10]), eap_adaptive)


# ---- V78c: six-factor exploratory fit against mirt's MH-RM -----------------------------------

MHRM_FILE = __import__("pathlib").Path(__file__).parent / "reference" / "v78_mhrm.json"


def _align(reference: np.ndarray, loadings: np.ndarray) -> np.ndarray:
    """Permute and reflect the columns of ``loadings`` to best match ``reference``."""
    from scipy.optimize import linear_sum_assignment

    cross = np.abs(reference.T @ loadings)
    _, cols = linear_sum_assignment(-cross)
    aligned = loadings[:, cols]
    return aligned * np.sign(np.sum(aligned * reference, axis=0))


@pytest.mark.slow
def test_six_factor_exploratory_against_mirt_mhrm() -> None:
    from tests._reference import check_reference_meta

    ref = json.loads(MHRM_FILE.read_text())
    check_reference_meta(ref["meta"])
    items = ref["items"]
    data = pd.DataFrame(np.asarray(ref["patterns"], dtype=float), columns=items)
    data = data.loc[data.index.repeat(np.asarray(ref["counts"], dtype=int))]
    model = Model.uniform(TwoPL(), items=items).with_exploratory_factors(6)
    res = fit(model, data, method=BAEM(tol=1e-5), quadrature=Quadrature.adaptive_qmc())
    fits = ref["fits"]
    d_mhrm = np.array([f["d"] for f in fits])
    h2_mhrm = np.array([f["h2"] for f in fits])
    # MH-RM's Monte Carlo spread over seeds sets the tolerance (at least 0.03).
    tol_d = max(0.03, 4.0 * float(d_mhrm.std(axis=0).max()))
    tol_h2 = max(0.03, 4.0 * float(h2_mhrm.std(axis=0).max()))
    np.testing.assert_allclose(res.items["d"].to_numpy(), d_mhrm.mean(axis=0), atol=tol_d)
    lo = res.loadings(rotation="oblimin")
    np.testing.assert_allclose(lo.communality.to_numpy(), h2_mhrm.mean(axis=0), atol=tol_h2)
    first = np.asarray(fits[0]["oblimin"])
    seeds = np.array([_align(first, np.asarray(f["oblimin"])) for f in fits])
    # Measured 0.053 (item i24, an anchor) with a seed SD of 0.013 (2026-12-02).
    tol_loadings = max(0.06, 4.0 * float(seeds.std(axis=0).max()))
    np.testing.assert_allclose(
        _align(first, lo.pattern.to_numpy()), seeds.mean(axis=0), atol=tol_loadings
    )
