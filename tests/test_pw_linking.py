"""Precision-weighted linking (van der Linden & Barrett, 2016; DESIGN.md §48; VALIDATION V99).

Three kinds of checks:

- the paper's own example (van der Linden & Barrett, 2016, Tables 1-4), within the rounding of
  the printed tables;
- ``tests/reference/v99_pw_linking.json`` from ``validation/r/v99_pw_linking_reference.R``: base-R
  precision-weighted linking with hand-derived gradients on the mirt calibrations of V20a (2PL),
  V20d (3PL), V20b (GRM), V20c (GPCM) and V20f (2PL + GPCM), compared on identical inputs
  (mirt's estimates and Oakes covariance blocks) and, in the slow tests, end to end (both forms
  calibrated in flexpyirt);
- unit tests of the shell: exact recovery, the zero-variance rules, one multiple-group fit on both
  sides, the derived links (inverse, chain, equating), summaries and errors, and for polytomous
  anchors (DESIGN.md §48, item 8) a NumPy delta method with per-item GLS weights.
"""

from __future__ import annotations

import json
import math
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
    FitResult,
    Model,
    Nominal,
    Normal,
    TwoPL,
    fit,
    irt_equate,
    link,
    link_chain,
)
from flexpyirt._linking import (
    LinkingFamily,
    LinkingProblem,
    precision_weighted_constants,
    precision_weighted_item_covariances,
    precision_weighted_mask,
    transform_kernel_params,
)
from flexpyirt.errors import SpecificationError
from flexpyirt.items import ItemKernel, ItemModel
from flexpyirt.linking import _precision_weights
from tests._reference import check_reference_meta
from tests.test_m5_linking import _make_fixed_fit, _simulate

REFERENCE_DIR = Path(__file__).parent / "reference"

# ---- The paper's example: van der Linden & Barrett (2016), Tables 1-4 -------------------------
# Common items: (a, b) in calibration 1 (source) and calibration 2 (target), Table 1.
PAPER_TABLE1 = np.array(
    [
        [2.612, -0.843, 2.162, -1.725],
        [2.707, -0.558, 2.334, -1.333],
        [2.612, -0.297, 2.358, -0.959],
        [2.751, -0.008, 2.125, -0.728],
        [2.83, 0.283, 2.14, -0.364],
        [2.722, 0.296, 2.283, -0.338],
        [2.596, 0.536, 2.013, -0.046],
        [2.506, 0.773, 2.183, 0.33],
        [3.15, 1.09, 2.478, 0.663],
        [2.605, 1.331, 2.176, 1.004],
        [1.022, -0.652, 0.745, -1.518],
        [0.897, -0.523, 0.685, -1.486],
        [0.86, -0.51, 0.698, -1.071],
        [0.854, -0.209, 0.715, -0.857],
        [0.938, 0.311, 0.77, -0.447],
        [0.904, 0.205, 0.715, -0.455],
        [0.971, 0.497, 0.647, -0.276],
        [0.924, 0.841, 0.762, 0.248],
        [0.946, 1.087, 0.655, 0.562],
        [0.826, 1.352, 0.647, 0.86],
    ]
)
# Table 2: Var(a), Var(b), Cov(a, b) of calibration 1, then of calibration 2.
PAPER_TABLE2 = np.array(
    [
        [0.023, 0.001, 0.001, 0.019, 0.004, 0.002],
        [0.020, 0.001, 0.001, 0.017, 0.002, 0.000],
        [0.015, 0.001, 0.001, 0.015, 0.001, 0.000],
        [0.015, 0.001, 0.002, 0.009, 0.001, 0.001],
        [0.018, 0.001, 0.004, 0.010, 0.001, 0.002],
        [0.017, 0.001, 0.004, 0.011, 0.001, 0.001],
        [0.015, 0.002, 0.004, 0.009, 0.001, 0.002],
        [0.016, 0.003, 0.006, 0.014, 0.002, 0.004],
        [0.044, 0.006, 0.016, 0.020, 0.003, 0.007],
        [0.033, 0.009, 0.016, 0.022, 0.006, 0.011],
        [0.008, 0.036, 0.015, 0.009, 0.215, 0.039],
        [0.007, 0.053, 0.018, 0.009, 0.292, 0.047],
        [0.007, 0.055, 0.017, 0.008, 0.180, 0.034],
        [0.006, 0.048, 0.016, 0.007, 0.125, 0.027],
        [0.008, 0.032, 0.014, 0.007, 0.073, 0.020],
        [0.007, 0.036, 0.014, 0.007, 0.109, 0.026],
        [0.007, 0.027, 0.013, 0.007, 0.152, 0.031],
        [0.008, 0.036, 0.016, 0.008, 0.066, 0.021],
        [0.009, 0.035, 0.017, 0.009, 0.136, 0.033],
        [0.010, 0.062, 0.023, 0.010, 0.139, 0.034],
    ]
)
# Table 3: u_i, sigma_ui, v_i, sigma_vi.
PAPER_TABLE3 = np.array(
    [
        [1.208, 0.105, -0.707, 0.104],
        [1.160, 0.088, -0.686, 0.069],
        [1.108, 0.077, -0.630, 0.045],
        [1.295, 0.082, -0.718, 0.047],
        [1.322, 0.088, -0.738, 0.074],
        [1.192, 0.079, -0.691, 0.069],
        [1.290, 0.086, -0.737, 0.106],
        [1.148, 0.084, -0.557, 0.134],
        [1.271, 0.111, -0.723, 0.228],
        [1.197, 0.117, -0.589, 0.287],
        [1.372, 0.210, -0.624, 0.413],
        [1.309, 0.218, -0.801, 0.516],
        [1.232, 0.194, -0.443, 0.425],
        [1.194, 0.178, -0.607, 0.406],
        [1.218, 0.171, -0.826, 0.396],
        [1.264, 0.191, -0.714, 0.444],
        [1.501, 0.238, -1.022, 0.573],
        [1.213, 0.184, -0.772, 0.490],
        [1.444, 0.256, -1.008, 0.724],
        [1.277, 0.247, -0.866, 0.811],
    ]
)
# Table 4, precision-weighted row: u, sigma_u, v, sigma_v.
PAPER_TABLE4_PW = (1.226, 0.026, -0.684, 0.023)

# Table 1 has three decimals: u_i and v_i are within half a unit of the third decimal after
# propagation (largest observed 4.9e-4).
TOL_PAPER_CONSTANTS = 6e-4
# Table 2 has three decimals, so a variance printed as 0.001 is anywhere in [0.0005, 0.0015). The
# recomputed sigma_ui are within 3.0% of Table 3 and sigma_vi within 10.6% (items 3 and 4, whose
# variances of b print as 0.001).
TOL_PAPER_SIGMA_U_REL = 0.035
TOL_PAPER_SIGMA_V_REL = 0.12
# Table 4 from Table 3's own rounded values: recomputed (1.2259, 0.0258, -0.6847, 0.0232).
TOL_PAPER_TABLE4 = 1e-3


def _paper_problem() -> tuple[LinkingProblem, jax.Array, jax.Array, jax.Array, jax.Array]:
    """The 20 common items as 2PL slope-intercept parameters with item-block covariances.

    ``d = -a b``; the covariance of ``(a, d)`` is ``K S K^T`` with ``K = [[1, 0], [-b, -a]]`` and
    ``S`` the covariance of ``(a, b)`` from Table 2. ``(u_j, v_j)`` depend on ``(a, b)`` only, so
    the 3PL asymptotes of the paper's items do not enter.
    """
    kernel = TwoPL().kernel
    n_items = PAPER_TABLE1.shape[0]
    sides = []
    for col_a, col_b, col_cov in ((0, 1, 0), (2, 3, 3)):
        a = PAPER_TABLE1[:, col_a]
        b = PAPER_TABLE1[:, col_b]
        eta = np.column_stack([a, -a * b]).ravel()
        cov = np.zeros((2 * n_items, 2 * n_items))
        for j in range(n_items):
            var_a, var_b, cov_ab = PAPER_TABLE2[j, col_cov : col_cov + 3]
            s_ab = np.array([[var_a, cov_ab], [cov_ab, var_b]])
            k = np.array([[1.0, 0.0], [-b[j], -a[j]]])
            cov[2 * j : 2 * j + 2, 2 * j : 2 * j + 2] = k @ s_ab @ k.T
        sides.append((jnp.asarray(eta), jnp.asarray(cov)))
    index = jnp.asarray(np.arange(2 * n_items, dtype=np.int32).reshape(n_items, 2))
    zeros = jnp.zeros((n_items, 2))
    family = LinkingFamily(
        kernel=kernel,
        src_params=zeros,
        tgt_params=zeros,
        src_free_index=index,
        tgt_free_index=index,
    )
    prob = LinkingProblem(
        families=(family,),
        tgt_nodes=jnp.zeros((1,)),
        tgt_weights=jnp.ones((1,)),
        src_nodes=jnp.zeros((1,)),
        src_weights=jnp.ones((1,)),
    )
    return prob, sides[0][0], sides[1][0], sides[0][1], sides[1][1]


def test_paper_item_constants_match_table3() -> None:
    prob, eta_s, eta_t, vcov_s, vcov_t = _paper_problem()
    values_j, cov, _, _, _ = precision_weighted_item_covariances(eta_s, eta_t, vcov_s, vcov_t, prob)
    values = np.asarray(values_j)
    sd = np.sqrt(np.diagonal(np.asarray(cov), axis1=1, axis2=2))
    np.testing.assert_allclose(values[:, 0], PAPER_TABLE3[:, 0], atol=TOL_PAPER_CONSTANTS)
    np.testing.assert_allclose(values[:, 1], PAPER_TABLE3[:, 2], atol=TOL_PAPER_CONSTANTS)
    np.testing.assert_allclose(sd[:, 0], PAPER_TABLE3[:, 1], rtol=TOL_PAPER_SIGMA_U_REL)
    np.testing.assert_allclose(sd[:, 1], PAPER_TABLE3[:, 3], rtol=TOL_PAPER_SIGMA_V_REL)


def test_paper_precision_weighted_constants_match_table4() -> None:
    """Table 3's constants and SEs give Table 4's precision-weighted row (Eqs. 61-62)."""
    values = jnp.asarray(PAPER_TABLE3[:, [0, 2]])
    weights = jnp.asarray(PAPER_TABLE3[:, [1, 3]] ** -2)
    no_params = jnp.zeros((PAPER_TABLE3.shape[0], 2, 0))
    constants, _, _ = precision_weighted_constants(values, weights, no_params, no_params)
    u_hat, v_hat = (float(x) for x in constants)
    sigma_u, sigma_v = (float(x) for x in np.asarray(weights).sum(axis=0) ** -0.5)
    np.testing.assert_allclose(
        [u_hat, sigma_u, v_hat, sigma_v], PAPER_TABLE4_PW, atol=TOL_PAPER_TABLE4
    )


def test_block_diagonal_covariance_reduces_to_eq62() -> None:
    """With independent item estimates the delta method equals (sum w)^(-1/2) (Eq. 62)."""
    prob, eta_s, eta_t, vcov_s, vcov_t = _paper_problem()
    values, cov, jac_s, jac_t, _ = precision_weighted_item_covariances(
        eta_s, eta_t, vcov_s, vcov_t, prob
    )
    variances = np.diagonal(np.asarray(cov), axis1=1, axis2=2)
    weights = jnp.asarray(1.0 / variances)
    _, j_s, j_t = precision_weighted_constants(values, weights, jac_s, jac_t)
    vcov = np.asarray(j_s @ vcov_s @ j_s.T + j_t @ vcov_t @ j_t.T)
    np.testing.assert_allclose(
        np.sqrt(np.diag(vcov)), (1.0 / variances).sum(axis=0) ** -0.5, rtol=1e-12
    )


def test_item_jacobians_match_finite_differences() -> None:
    prob, eta_s, eta_t, vcov_s, vcov_t = _paper_problem()
    _, _, jac_s, jac_t, _ = precision_weighted_item_covariances(eta_s, eta_t, vcov_s, vcov_t, prob)
    step = 1e-6
    for k in (0, 1, 7, 38):
        e = jnp.zeros_like(eta_s).at[k].set(step)
        plus = precision_weighted_item_covariances(eta_s + e, eta_t, vcov_s, vcov_t, prob)[0]
        minus = precision_weighted_item_covariances(eta_s - e, eta_t, vcov_s, vcov_t, prob)[0]
        np.testing.assert_allclose(
            np.asarray(jac_s)[:, :, k], np.asarray(plus - minus) / (2 * step), atol=1e-8
        )
        plus = precision_weighted_item_covariances(eta_s, eta_t + e, vcov_s, vcov_t, prob)[0]
        minus = precision_weighted_item_covariances(eta_s, eta_t - e, vcov_s, vcov_t, prob)[0]
        np.testing.assert_allclose(
            np.asarray(jac_t)[:, :, k], np.asarray(plus - minus) / (2 * step), atol=1e-8
        )


# ---- V99: base-R precision-weighted linking on the V20 mirt calibrations ---------------------
V99_CASES = {
    "v99a_2pl": "v20a_2pl",
    "v99b_3pl": "v20d_3pl",
    "v99c_grm": "v20b_grm",
    "v99d_gpcm": "v20c_gpcm",
    "v99e_mixed": "v20f_mixed",
}
# Identical inputs: both sides evaluate closed-form expressions in float64.
TOL_V99_DIRECT_REL = 1e-10
# End to end: both forms calibrated in flexpyirt (tight BA-EM, Oakes SEs). Measured 2026-12-15:
# (A, B) within 6.9e-10, item constants 7.6e-10, standard errors 7.4e-10 relative; the margin
# allows for platform differences in the calibrations.
TOL_V99_FULL_AB = 1e-7
TOL_V99_FULL_SE_REL = 1e-6
TOL_V99_FULL_ITEM = 1e-7


@cache
def _v99() -> dict[str, Any]:
    raw = dict(json.loads((REFERENCE_DIR / "v99_pw_linking.json").read_text()))
    check_reference_meta(raw["meta"])
    for case in raw["cases"].values():
        check_reference_meta(case["meta"])
    return raw


@cache
def _v20() -> dict[str, Any]:
    return dict(json.loads((REFERENCE_DIR / "v20_linking.json").read_text()))


def _v99_direct(
    v20_name: str,
) -> tuple[LinkingProblem, jax.Array, jax.Array, jax.Array, jax.Array]:
    """mirt's common-item estimates and Oakes covariance blocks as a linking problem."""
    from tests.test_mirt_m5_linking import _form_model

    case = _v20()["cases"][v20_name]
    spec = _form_model(case["target"])
    by_kernel: dict[ItemKernel, list[str]] = {}
    for item in case["common_items"]:
        by_kernel.setdefault(spec.item_kernel(dict(spec.items)[item]), []).append(item)
    sides = {}
    for side in ("source", "target"):
        cv = case["common_vcov"][side]
        pos = {(str(i), str(p)): k for k, (i, p) in enumerate(cv["labels"])}
        vcov = np.asarray(cv["vcov"], dtype=float).reshape(len(pos), len(pos))
        sides[side] = (pos, jnp.asarray(cv["values"], dtype=float), jnp.asarray(vcov))
    families = []
    for kernel, items in by_kernel.items():
        arrays = {}
        for side in ("source", "target"):
            pos = sides[side][0]
            params = np.array(
                [
                    [float(case[side]["params"][i].get(p, 1.0)) for p in kernel.param_names]
                    for i in items
                ]
            )
            index = np.array(
                [[pos.get((i, p), -1) for p in kernel.param_names] for i in items], dtype=np.int32
            )
            arrays[side] = (jnp.asarray(params), jnp.asarray(index))
        families.append(
            LinkingFamily(
                kernel=kernel,
                src_params=arrays["source"][0],
                tgt_params=arrays["target"][0],
                src_free_index=arrays["source"][1],
                tgt_free_index=arrays["target"][1],
            )
        )
    prob = LinkingProblem(
        families=tuple(families),
        tgt_nodes=jnp.zeros((1,)),
        tgt_weights=jnp.ones((1,)),
        src_nodes=jnp.zeros((1,)),
        src_weights=jnp.ones((1,)),
    )
    return prob, sides["source"][1], sides["target"][1], sides["source"][2], sides["target"][2]


@pytest.mark.parametrize("name", sorted(V99_CASES))
def test_v99_on_mirt_estimates_matches_base_r(name: str) -> None:
    """Item constants, within-item weights and (A, B) on mirt's inputs, one row per location."""
    ref = _v99()["cases"][name]
    prob, eta_s, eta_t, vcov_s, vcov_t = _v99_direct(V99_CASES[name])
    values_j, cov_j, jac_s, jac_t, scale_j = precision_weighted_item_covariances(
        eta_s, eta_t, vcov_s, vcov_t, prob
    )
    item_ref = ref["item_constants"]
    values = np.asarray(values_j)
    cov = np.asarray(cov_j)
    mask = precision_weighted_mask(prob)
    rows, cols = np.nonzero(mask[:, 1:])
    cols = cols + 1
    names = list(ref["common_items"])
    assert [names[r] for r in rows] == list(item_ref["item"])
    np.testing.assert_array_equal(cols, item_ref["location"])
    np.testing.assert_allclose(values[rows, 0], item_ref["u"], rtol=TOL_V99_DIRECT_REL)
    np.testing.assert_allclose(values[rows, cols], item_ref["v"], rtol=TOL_V99_DIRECT_REL)
    np.testing.assert_allclose(np.sqrt(cov[rows, 0, 0]), item_ref["u_se"], rtol=TOL_V99_DIRECT_REL)
    np.testing.assert_allclose(
        np.sqrt(cov[rows, cols, cols]), item_ref["v_se"], rtol=TOL_V99_DIRECT_REL
    )
    np.testing.assert_allclose(cov[rows, 0, cols], item_ref["cov_uv"], rtol=1e-8, atol=1e-15)
    weights = _precision_weights(values, cov, np.asarray(scale_j), mask, names)
    np.testing.assert_allclose(
        (weights[:, 0] / weights[:, 0].sum())[rows], item_ref["u_weight"], rtol=TOL_V99_DIRECT_REL
    )
    np.testing.assert_allclose(
        weights[rows, cols] / weights[:, 1:].sum(), item_ref["v_weight"], rtol=TOL_V99_DIRECT_REL
    )
    constants, j_s, j_t = precision_weighted_constants(values_j, jnp.asarray(weights), jac_s, jac_t)
    vcov = np.asarray(j_s @ vcov_s @ j_s.T + j_t @ vcov_t @ j_t.T)
    np.testing.assert_allclose(np.asarray(constants), [ref["A"], ref["B"]], rtol=1e-12)
    np.testing.assert_allclose(vcov, np.asarray(ref["vcov"]), rtol=TOL_V99_DIRECT_REL)
    np.testing.assert_allclose(
        [weights[:, 0].sum() ** -0.5, weights[:, 1:].sum() ** -0.5],
        [ref["A_se_independent"], ref["B_se_independent"]],
        rtol=TOL_V99_DIRECT_REL,
    )


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(V99_CASES))
def test_v99_end_to_end_matches_base_r(name: str) -> None:
    from tests.test_mirt_m5_linking import _fit_form

    ref = _v99()["cases"][name]
    source = _fit_form(V99_CASES[name], "source")
    target = _fit_form(V99_CASES[name], "target")
    res = link(source, target, method="precision_weighted")
    assert res.common_items == tuple(ref["common_items"])
    assert res.item_constants is not None
    table = res.item_constants
    np.testing.assert_allclose(table["u"], ref["item_constants"]["u"], atol=TOL_V99_FULL_ITEM)
    np.testing.assert_allclose(table["v"], ref["item_constants"]["v"], atol=TOL_V99_FULL_ITEM)
    np.testing.assert_allclose(
        table["u_se"], ref["item_constants"]["u_se"], rtol=TOL_V99_FULL_SE_REL
    )
    np.testing.assert_allclose(
        table["v_se"], ref["item_constants"]["v_se"], rtol=TOL_V99_FULL_SE_REL
    )
    np.testing.assert_allclose([res.A, res.B], [ref["A"], ref["B"]], atol=TOL_V99_FULL_AB)
    np.testing.assert_allclose(
        [res.A_se, res.B_se], [ref["A_se"], ref["B_se"]], rtol=TOL_V99_FULL_SE_REL
    )


# ---- Shell: recovery, rules, derived links, errors -------------------------------------------
_ANCHORS = [f"c{j}" for j in range(6)]


def _true_params() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(5)
    return {
        name: np.array([float(rng.uniform(0.8, 2.0)), float(rng.normal(0.0, 1.0))])
        for name in [*_ANCHORS, "t0", "t1", "s0", "s1"]
    }


def _transformed(params: np.ndarray, a_const: float, b_const: float) -> np.ndarray:
    """Item on the source scale whose curve under theta* = A theta + B is ``params``."""
    a, d = params
    return np.array([a * a_const, d + a * b_const])


@pytest.fixture(scope="module")
def two_forms() -> tuple[FitResult, FitResult]:
    """Two 2PL forms with 6 anchors, source theta ~ N(0.5, 1.2^2), calibrated with Oakes SEs."""
    true = _true_params()
    tgt_items = [*_ANCHORS, "t0", "t1"]
    src_items = [*_ANCHORS, "s0", "s1"]
    m_t = Model.from_items({n: TwoPL() for n in tgt_items})
    m_s = Model.from_items({n: TwoPL() for n in src_items})
    d_t = _simulate(m_t, {n: true[n] for n in tgt_items}, n_obs=2500, seed=1)
    d_s = _simulate(m_s, {n: true[n] for n in src_items}, n_obs=2500, seed=2, mean=0.5, sd=1.2)
    method = BAEM(tol=1e-8, squarem=True)
    return fit(m_s, d_s, method=method, se="oakes"), fit(m_t, d_t, method=method, se="oakes")


def test_exact_recovery_on_fixed_items() -> None:
    """Items fixed at an exact transformation: every u_j and v_j equal (A, B); weights equal."""
    true = _true_params()
    a_const, b_const = 1.3, -0.4
    names = _ANCHORS
    m = Model.from_items({n: TwoPL() for n in names})
    target = _make_fixed_fit(m, {n: true[n] for n in names})
    source = _make_fixed_fit(m, {n: _transformed(true[n], a_const, b_const) for n in names})
    res = link(source, target, method="precision_weighted")
    assert pytest.approx(a_const, abs=1e-12) == res.A
    assert pytest.approx(b_const, abs=1e-12) == res.B
    assert res.A_se == 0.0 and res.B_se == 0.0
    assert res.item_constants is not None
    np.testing.assert_allclose(res.item_constants["u_weight"], 1.0 / len(names))
    np.testing.assert_allclose(res.item_constants["u"], a_const, rtol=1e-12)
    np.testing.assert_allclose(res.item_constants["v"], b_const, atol=1e-12)


def test_fixed_items_that_disagree_raise() -> None:
    true = _true_params()
    m = Model.from_items({n: TwoPL() for n in _ANCHORS})
    target = _make_fixed_fit(m, {n: true[n] for n in _ANCHORS})
    shifted = {n: _transformed(true[n], 1.3, -0.4) for n in _ANCHORS}
    shifted["c0"] = _transformed(true["c0"], 1.5, -0.4)
    source = _make_fixed_fit(m, shifted)
    with pytest.raises(SpecificationError, match="fixed values differ"):
        link(source, target, method="precision_weighted")


def test_mixed_fixed_and_free_items_raise() -> None:
    """One anchor fixed in both fits (zero variance) next to estimated anchors: an error."""
    true = _true_params()
    m = Model.from_items({n: TwoPL() for n in _ANCHORS})
    fits = []
    for seed, mean, sd in ((1, 0.0, 1.0), (2, 0.5, 1.2)):
        df = _simulate(m, {n: true[n] for n in _ANCHORS}, n_obs=1500, seed=seed, mean=mean, sd=sd)
        table = m.parameter_table(df)
        is_c0 = table["item"] == "c0"
        table.loc[is_c0, "value"] = [float(true["c0"][0]), float(true["c0"][1])]
        table.loc[is_c0, "free"] = False
        fits.append(fit(m, df, table=table, method=BAEM(tol=1e-6), se="oakes"))
    with pytest.raises(SpecificationError, match=r"\['c0'\].*zero variance"):
        link(fits[1], fits[0], method="precision_weighted")
    res = link(fits[1], fits[0], method="precision_weighted", items=_ANCHORS[1:])
    assert res.A > 0 and res.A_se > 0


def test_matches_independent_numpy_delta_method(two_forms: tuple[FitResult, FitResult]) -> None:
    """Analytic gradients and the fits' full vcov, written out in NumPy."""
    source, target = two_forms
    res = link(source, target, method="precision_weighted")
    assert source.vcov is not None and target.vcov is not None

    def side(fit_res: FitResult) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = fit_res.parameters
        p = p[p["item"].isin(_ANCHORS)]
        est = p.pivot(index="item", columns="param", values="estimate").loc[_ANCHORS]
        fid = p.pivot(index="item", columns="param", values="free_id").loc[_ANCHORS]
        ids = fid[["a", "d"]].to_numpy(dtype=int)
        return est[["a", "d"]].to_numpy(dtype=float), ids, np.asarray(fit_res.vcov)

    (x_s, id_s, v_s), (x_t, id_t, v_t) = side(source), side(target)
    n = len(_ANCHORS)
    g_s = np.zeros((2 * n, v_s.shape[0]))
    g_t = np.zeros((2 * n, v_t.shape[0]))
    u = x_s[:, 0] / x_t[:, 0]
    v = (x_s[:, 1] - x_t[:, 1]) / x_t[:, 0]
    for j in range(n):
        g_s[j, id_s[j, 0]] = 1.0 / x_t[j, 0]
        g_t[j, id_t[j, 0]] = -x_s[j, 0] / x_t[j, 0] ** 2
        g_s[n + j, id_s[j, 1]] = 1.0 / x_t[j, 0]
        g_t[n + j, id_t[j, 1]] = -1.0 / x_t[j, 0]
        g_t[n + j, id_t[j, 0]] = -(x_s[j, 1] - x_t[j, 1]) / x_t[j, 0] ** 2
    item_cov = g_s @ v_s @ g_s.T + g_t @ v_t @ g_t.T
    w = 1.0 / np.diag(item_cov)
    w_u, w_v = w[:n] / w[:n].sum(), w[n:] / w[n:].sum()
    jac_s = np.vstack([w_u @ g_s[:n], w_v @ g_s[n:]])
    jac_t = np.vstack([w_u @ g_t[:n], w_v @ g_t[n:]])
    vcov = jac_s @ v_s @ jac_s.T + jac_t @ v_t @ jac_t.T
    np.testing.assert_allclose([res.A, res.B], [w_u @ u, w_v @ v], rtol=1e-12)
    assert res.vcov is not None
    np.testing.assert_allclose(res.vcov, vcov, rtol=1e-10)
    assert res.item_constants is not None
    np.testing.assert_allclose(res.item_constants["u_weight"], w_u, rtol=1e-10)
    np.testing.assert_allclose(res.item_constants["v_se"], np.sqrt(np.diag(item_cov))[n:])


def test_derived_links_use_the_sensitivities(two_forms: tuple[FitResult, FitResult]) -> None:
    source, target = two_forms
    res = link(source, target, method="precision_weighted")
    inv = res.inverse()
    assert inv.item_constants is None
    assert pytest.approx(1.0 / res.A, rel=1e-12) == inv.A
    assert pytest.approx(res.A_se / res.A**2, rel=1e-10) == inv.A_se
    # A link followed by its inverse is the identity; its derivatives cancel through the shared
    # fits, so its standard errors vanish only if the sensitivities were carried along.
    round_trip = link_chain([res, inv])
    assert pytest.approx(1.0, abs=1e-12) == round_trip.A
    assert pytest.approx(0.0, abs=1e-12) == round_trip.B
    assert round_trip.A_se < 1e-10 and round_trip.B_se < 1e-10
    eq = irt_equate(source, target, link=res, se=True)
    assert np.all(np.isfinite(eq.table["equated_se"].to_numpy()))


def test_summary_and_html_show_item_constants(two_forms: tuple[FitResult, FitResult]) -> None:
    source, target = two_forms
    res = link(source, target, method="precision_weighted")
    assert math.isnan(res.criterion) and math.isnan(res.grad_norm)
    assert res.converged and res.n_iter == 0
    text = res.summary()
    assert "precision_weighted" in text and "Common-item linking constants" in text
    assert "u_weight" in res._repr_html_()
    assert link(source, target).item_constants is None


@pytest.fixture(scope="module")
def multigroup_fit() -> FitResult:
    """Two groups; anchors c0-c3 equal across groups, c4-c7 free in each group."""
    items = [f"c{j}" for j in range(8)]
    rng = np.random.default_rng(11)
    true = {
        n: np.array([float(rng.lognormal(0.1, 0.25)), float(rng.normal(0.0, 0.9))]) for n in items
    }
    base = Model.uniform(TwoPL(), items=items)
    df = pd.concat(
        [
            _simulate(base, true, n_obs=1500, seed=21),
            _simulate(base, true, n_obs=1500, seed=22, mean=0.5, sd=1.2),
        ],
        ignore_index=True,
    )
    spec = base.with_groups(ref=Normal.standard(), focal=Normal.free()).equal_across_groups(
        items=items[:4]
    )
    grp = np.repeat(["ref", "focal"], 1500)
    return fit(spec, df, group=grp, method=BAEM(tol=1e-8, squarem=True), se="oakes")


@pytest.mark.slow
def test_one_multigroup_fit_on_both_sides(multigroup_fit: FitResult) -> None:
    """Equal anchors give (1, 0) with zero SE; free items use the joint covariance's cross block."""
    res = multigroup_fit
    shared = link(
        res,
        res,
        method="precision_weighted",
        source_group="focal",
        target_group="ref",
        items=["c0", "c1", "c2", "c3"],
    )
    assert pytest.approx(1.0, abs=1e-12) == shared.A
    assert pytest.approx(0.0, abs=1e-12) == shared.B
    assert shared.vcov is not None and np.max(np.abs(shared.vcov)) < 1e-12
    free = link(
        res,
        res,
        method="precision_weighted",
        source_group="focal",
        target_group="ref",
        items=["c4", "c5", "c6", "c7"],
    )
    assert free.vcov is not None
    assert 0.0 < free.A_se < 0.2 and 0.0 < free.B_se < 0.2
    # Adding a shared anchor to free ones is a mix of zero and positive variances.
    with pytest.raises(SpecificationError, match="zero variance"):
        link(
            res,
            res,
            method="precision_weighted",
            source_group="focal",
            target_group="ref",
            items=["c0", "c4", "c5"],
        )


def test_specification_errors(two_forms: tuple[FitResult, FitResult]) -> None:
    source, target = two_forms
    with pytest.raises(SpecificationError, match="symmetric"):
        link(source, target, method="precision_weighted", symmetric=True)
    with pytest.raises(SpecificationError, match="nodes"):
        link(source, target, method="precision_weighted", nodes=np.linspace(-4, 4, 21))
    with pytest.raises(SpecificationError, match="Unknown method"):
        link(source, target, method="mean_sigma")  # type: ignore[arg-type]

    true = _true_params()
    m = Model.from_items({n: TwoPL() for n in _ANCHORS})
    df = _simulate(m, {n: true[n] for n in _ANCHORS}, n_obs=800, seed=4)
    no_se = fit(m, df, method=BAEM(tol=1e-6), se=None)
    with pytest.raises(SpecificationError, match="covariance matrix"):
        link(no_se, target, method="precision_weighted")

    nominal = Model.from_items({"p0": Nominal(n_categories=3), "p1": TwoPL()})
    n_nominal = len(nominal.item_kernel(Nominal(n_categories=3)).param_names)
    nominal_fit = _make_fixed_fit(
        nominal, {"p0": np.linspace(1.0, -0.5, n_nominal), "p1": np.array([1.0, 0.0])}
    )
    with pytest.raises(SpecificationError, match=r"generalized partial credit.*\['p0'\]"):
        link(nominal_fit, nominal_fit, method="precision_weighted")


def test_reflected_scale_raises() -> None:
    true = _true_params()
    m = Model.from_items({n: TwoPL() for n in _ANCHORS})
    target = _make_fixed_fit(m, {n: true[n] for n in _ANCHORS})
    source = _make_fixed_fit(m, {n: true[n] * np.array([-1.0, 1.0]) for n in _ANCHORS})
    with pytest.raises(SpecificationError, match="opposite signs"):
        link(source, target, method="precision_weighted")


# ---- Polytomous common items (DESIGN.md §48, item 8) -----------------------------------------
_POLY_ANCHORS: dict[str, ItemModel] = {
    "d0": TwoPL(),
    "d1": TwoPL(),
    "d2": TwoPL(),
    "g0": GRM(n_categories=4),
    "g1": GRM(n_categories=4),
    "g2": GRM(n_categories=4),
    "p0": GPCM(n_categories=4),
    "p1": GPCM(n_categories=4),
    "p2": GPCM(n_categories=4),
}
_POLY_TRUE = {
    "d0": np.array([1.2, 0.3]),
    "d1": np.array([0.9, -0.5]),
    "d2": np.array([1.6, 0.1]),
    "g0": np.array([1.4, 1.8, 0.4, -0.9]),
    "g1": np.array([1.0, 1.2, -0.1, -1.5]),
    "g2": np.array([1.7, 2.0, 0.8, -0.3]),
    "p0": np.array([1.1, 0.8, 1.0, 0.2]),
    "p1": np.array([0.8, 0.5, 0.4, -0.6]),
    "p2": np.array([1.3, 1.2, 1.6, 1.1]),
    "x0": np.array([1.1, -0.2]),
    "x1": np.array([1.3, 1.0, 0.0, -1.0]),
}


def _poly_model(names: list[str]) -> Model:
    extra: dict[str, ItemModel] = {"x0": TwoPL(), "x1": GRM(n_categories=4)}
    return Model.from_items({n: {**_POLY_ANCHORS, **extra}[n] for n in names})


def test_polytomous_exact_recovery_on_fixed_items() -> None:
    """Fixed 2PL, GRM and GPCM anchors at an exact transformation: every u_j, v_jk is (A, B)."""
    a_const, b_const = 1.3, -0.4
    names = list(_POLY_ANCHORS)
    m = _poly_model(names)
    target = _make_fixed_fit(m, {n: _POLY_TRUE[n] for n in names})
    source = _make_fixed_fit(
        m,
        {
            n: np.asarray(
                transform_kernel_params(
                    m.item_kernel(_POLY_ANCHORS[n]),
                    jnp.asarray(_POLY_TRUE[n]),
                    jnp.asarray(1.0 / a_const),
                    jnp.asarray(-b_const / a_const),
                )
            )
            for n in names
        },
    )
    res = link(source, target, method="precision_weighted")
    assert pytest.approx(a_const, abs=1e-12) == res.A
    assert pytest.approx(b_const, abs=1e-12) == res.B
    assert res.A_se == 0.0 and res.B_se == 0.0
    table = res.item_constants
    assert table is not None
    assert len(table) == 3 * 1 + 6 * 3
    assert table.groupby("item")["location"].max().to_dict() == {
        n: 1 if n.startswith("d") else 3 for n in names
    }
    np.testing.assert_allclose(table["u"], a_const, rtol=1e-12)
    np.testing.assert_allclose(table["v"], b_const, atol=1e-12)
    np.testing.assert_allclose(table["v_weight"], 1.0 / len(table))


@pytest.fixture(scope="module")
def poly_forms() -> tuple[FitResult, FitResult]:
    """2PL, GRM and GPCM anchors; source theta ~ N(0.5, 1.2^2); Oakes SEs."""
    anchors = list(_POLY_ANCHORS)
    m_t = _poly_model([*anchors, "x0"])
    m_s = _poly_model([*anchors, "x1"])
    d_t = _simulate(m_t, {n: _POLY_TRUE[n] for n in [*anchors, "x0"]}, n_obs=2500, seed=11)
    d_s = _simulate(
        m_s, {n: _POLY_TRUE[n] for n in [*anchors, "x1"]}, n_obs=2500, seed=12, mean=0.5, sd=1.2
    )
    method = BAEM(tol=1e-8, squarem=True)
    return fit(m_s, d_s, method=method, se="oakes"), fit(m_t, d_t, method=method, se="oakes")


def test_polytomous_matches_independent_numpy_delta_method(
    poly_forms: tuple[FitResult, FitResult],
) -> None:
    """Analytic gradients, GLS weights per item and the full vcov, written out in NumPy."""
    source, target = poly_forms
    res = link(source, target, method="precision_weighted")
    assert source.vcov is not None and target.vcov is not None
    anchors = list(_POLY_ANCHORS)

    def side(fit_res: FitResult) -> dict[tuple[str, str], tuple[float, int]]:
        p = fit_res.parameters
        p = p[p["item"].isin(anchors)]
        return {
            (str(i), str(q)): (float(e), int(f))
            for i, q, e, f in zip(p["item"], p["param"], p["estimate"], p["free_id"], strict=True)
        }

    src, tgt = side(source), side(target)
    v_s, v_t = np.asarray(source.vcov), np.asarray(target.vcov)
    u_rows, v_rows, v_item = [], [], []
    for name in anchors:
        a_s, ia_s = src[(name, "a")]
        a_t, ia_t = tgt[(name, "a")]
        g_s = np.zeros(v_s.shape[0])
        g_t = np.zeros(v_t.shape[0])
        g_s[ia_s] = 1.0 / a_t
        g_t[ia_t] = -a_s / a_t**2
        u_rows.append((a_s / a_t, g_s, g_t))
        locs = ["d"] if name.startswith("d") else ["d1", "d2", "d3"]
        for k, loc in enumerate(locs):
            c_s, ic_s = src[(name, loc)]
            c_t, ic_t = tgt[(name, loc)]
            g_s = np.zeros(v_s.shape[0])
            g_t = np.zeros(v_t.shape[0])
            g_s[ic_s] += 1.0 / a_t
            g_t[ic_t] -= 1.0 / a_t
            if name.startswith("p") and k > 0:
                prev_s, ip_s = src[(name, locs[k - 1])]
                prev_t, ip_t = tgt[(name, locs[k - 1])]
                c_s, c_t = c_s - prev_s, c_t - prev_t
                g_s[ip_s] -= 1.0 / a_t
                g_t[ip_t] += 1.0 / a_t
            g_t[ia_t] -= (c_s - c_t) / a_t**2
            v_rows.append(((c_s - c_t) / a_t, g_s, g_t))
            v_item.append(name)

    def stack(rows: list[tuple[float, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, ...]:
        return (
            np.array([r[0] for r in rows]),
            np.vstack([r[1] for r in rows]),
            np.vstack([r[2] for r in rows]),
        )

    u, gu_s, gu_t = stack(u_rows)
    v, gv_s, gv_t = stack(v_rows)
    cov_u = np.diag(gu_s @ v_s @ gu_s.T + gu_t @ v_t @ gu_t.T)
    cov_v = gv_s @ v_s @ gv_s.T + gv_t @ v_t @ gv_t.T
    w_u = (1.0 / cov_u) / (1.0 / cov_u).sum()
    w_v = np.zeros(len(v))
    items_v = np.array(v_item)
    for name in anchors:
        idx = np.flatnonzero(items_v == name)
        w_v[idx] = np.linalg.solve(cov_v[np.ix_(idx, idx)], np.ones(idx.size))
    w_v = w_v / w_v.sum()
    jac_s = np.vstack([w_u @ gu_s, w_v @ gv_s])
    jac_t = np.vstack([w_u @ gu_t, w_v @ gv_t])
    vcov = jac_s @ v_s @ jac_s.T + jac_t @ v_t @ jac_t.T
    np.testing.assert_allclose([res.A, res.B], [w_u @ u, w_v @ v], rtol=1e-12)
    assert res.vcov is not None
    np.testing.assert_allclose(res.vcov, vcov, rtol=1e-10)
    table = res.item_constants
    assert table is not None
    assert list(table["item"]) == v_item
    np.testing.assert_allclose(table["v"], v, rtol=1e-12)
    np.testing.assert_allclose(table["v_se"], np.sqrt(np.diag(cov_v)), rtol=1e-10)
    np.testing.assert_allclose(table["v_weight"], w_v, rtol=1e-10, atol=1e-14)
    first = table.drop_duplicates("item")
    np.testing.assert_allclose(first["u_weight"], w_u, rtol=1e-10)
    assert pytest.approx(1.0, abs=1e-12) == first["u_weight"].sum()
    assert pytest.approx(1.0, abs=1e-12) == table["v_weight"].sum()
    # The constants recover the simulated transformation (theta_tgt = 1.2 theta_src + 0.5).
    assert abs(res.A - 1.2) < 4 * res.A_se and abs(res.B - 0.5) < 4 * res.B_se


def test_mixed_anchors_reduce_to_dichotomous_on_dichotomous_subset(
    poly_forms: tuple[FitResult, FitResult],
) -> None:
    """With only the 2PL anchors, the polytomous code path is the paper's estimator."""
    source, target = poly_forms
    res = link(source, target, method="precision_weighted", items=["d0", "d1", "d2"])
    table = res.item_constants
    assert table is not None
    assert list(table["location"]) == [1, 1, 1]
    w = 1.0 / table["v_se"].to_numpy() ** 2
    assert pytest.approx(float(w @ table["v"] / w.sum()), rel=1e-12) == res.B


def test_within_item_weights_are_gls_and_can_be_negative() -> None:
    """Two strongly correlated locations with unequal variances: Sigma^-1 1 has a negative entry."""
    values = np.array([[1.1, 0.4, 0.6]])
    block = np.array([[0.01, 0.019], [0.019, 0.04]])
    cov = np.zeros((1, 3, 3))
    cov[0, 0, 0] = 0.02
    cov[0, 1:, 1:] = block
    mask = np.ones((1, 3), dtype=bool)
    scale = np.ones((1, 3))
    weights = _precision_weights(values, cov, scale, mask, ["i"])
    np.testing.assert_allclose(weights[0, 1:], np.linalg.solve(block, np.ones(2)))
    assert weights[0, 2] < 0.0 < weights[0, 1:].sum()
    cov[0, 1:, 1:] = [[0.01, 0.01], [0.01, 0.01]]
    with pytest.raises(SpecificationError, match="not positive definite"):
        _precision_weights(values, cov, scale, mask, ["i"])
