"""Rubin's rules for plausible values (DESIGN.md §34.10, VALIDATION.md V69a).

References from ``validation/r/v69_pool_reference.R``: ``mitools::MIcombine()`` and
``mice::pool.scalar()``.
"""

from __future__ import annotations

import json
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
import pytest

from flexpyirt import PooledEstimate, pool_plausible_values
from flexpyirt.errors import SpecificationError
from tests._reference import REFERENCE_DIR, check_reference_meta


@cache
def _ref() -> dict[str, Any]:
    raw: dict[str, Any] = json.loads((REFERENCE_DIR / "v69_pool.json").read_text())
    check_reference_meta(raw["meta"])
    return raw


@pytest.mark.parametrize("case", ["m5", "m10"])
def test_v69a_covariance_matrices_match_mitools(case: str) -> None:
    ref = _ref()[case]
    est = np.asarray(ref["estimates"], dtype=float)
    cov = np.asarray(ref["covariances"], dtype=float)
    pooled = pool_plausible_values(est, cov, names=ref["names"])
    mi = ref["mitools"]
    np.testing.assert_allclose(pooled.estimate, mi["coefficients"], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pooled.total, mi["variance"], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pooled.df, mi["df"], rtol=1e-10)
    np.testing.assert_allclose(pooled.fraction_missing, mi["missinfo"], rtol=1e-10)
    assert pooled.names == tuple(ref["names"])
    assert pooled.n_imputations == ref["m"]


@pytest.mark.parametrize("case", ["m5", "m10"])
@pytest.mark.parametrize("rule", ["mice_rubin", "mice_barnard_rubin"])
def test_v69a_scalars_match_mice(case: str, rule: str) -> None:
    ref = _ref()[case]
    est = np.asarray(ref["estimates"], dtype=float)
    se2 = np.diagonal(np.asarray(ref["covariances"], dtype=float), axis1=1, axis2=2)
    df_complete = None if rule == "mice_rubin" else float(ref["dfcom"])
    for k, expected in enumerate(ref[rule]):
        p = pool_plausible_values(est[:, k], se2[:, k], df_complete=df_complete)
        np.testing.assert_allclose(p.estimate[0], expected["qbar"], rtol=1e-12)
        np.testing.assert_allclose(p.within[0, 0], expected["ubar"], rtol=1e-12)
        np.testing.assert_allclose(p.between[0, 0], expected["b"], rtol=1e-12)
        np.testing.assert_allclose(p.total[0, 0], expected["t"], rtol=1e-12)
        np.testing.assert_allclose(p.df[0], expected["df"], rtol=1e-10)
        np.testing.assert_allclose(p.relative_increase[0], expected["r"], rtol=1e-10)
        np.testing.assert_allclose(p.fraction_missing[0], expected["fmi"], rtol=1e-10)
    # Vector input with only variances gives the same per-quantity results.
    vec = pool_plausible_values(est, se2, df_complete=df_complete)
    np.testing.assert_allclose(vec.df, [e["df"] for e in ref[rule]], rtol=1e-10)


def test_v69a_zero_between_variance() -> None:
    ref = _ref()["zero_between"]
    p = pool_plausible_values(ref["Q"], ref["U"])
    assert p.estimate[0] == pytest.approx(ref["qbar"])
    assert p.total[0, 0] == pytest.approx(ref["t"])
    assert ref["df"] == "inf" and np.isinf(p.df[0])
    assert p.fraction_missing[0] == pytest.approx(ref["fmi"])
    # With complete-data df the Barnard–Rubin df is the observed-data df.
    q = pool_plausible_values(ref["Q"], ref["U"], df_complete=50.0)
    assert q.df[0] == pytest.approx(51 / 53 * 50)


def test_summary_and_dataframe_input() -> None:
    rng = np.random.default_rng(3)
    est = pd.DataFrame(rng.normal(size=(5, 2)), columns=["mean", "slope"])
    se = pd.DataFrame(rng.uniform(0.1, 0.2, size=(5, 2)), columns=["mean", "slope"])
    pooled = pool_plausible_values(est, se**2)
    assert isinstance(pooled, PooledEstimate)
    table = pooled.summary(level=0.9)
    assert list(table.index) == ["mean", "slope"]
    np.testing.assert_allclose(table["se"], np.sqrt(np.diag(pooled.total)))
    from scipy import stats

    half = stats.t.ppf(0.95, pooled.df) * pooled.se
    np.testing.assert_allclose(table["ci_upper"] - table["estimate"], half)
    series = [est.iloc[m] for m in range(5)]
    again = pool_plausible_values(series, se.to_numpy() ** 2)
    np.testing.assert_allclose(again.estimate, pooled.estimate)
    assert again.names == ("mean", "slope")


def test_pool_validates_inputs() -> None:
    with pytest.raises(SpecificationError, match="at least two"):
        pool_plausible_values([1.0], [0.1])
    with pytest.raises(SpecificationError, match="shape"):
        pool_plausible_values([1.0, 2.0], [0.1, 0.1, 0.1])
    with pytest.raises(SpecificationError, match="non-negative"):
        pool_plausible_values([1.0, 2.0], [0.1, -0.1])
    with pytest.raises(SpecificationError, match="finite"):
        pool_plausible_values([1.0, np.nan], [0.1, 0.1])
    with pytest.raises(SpecificationError, match="df_complete"):
        pool_plausible_values([1.0, 2.0], [0.1, 0.1], df_complete=0)
    with pytest.raises(SpecificationError, match="symmetric"):
        pool_plausible_values(
            np.zeros((2, 2)), np.array([[[1.0, 0.5], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]]])
        )
    with pytest.raises(SpecificationError, match="names"):
        pool_plausible_values([1.0, 2.0], [0.1, 0.1], names=["a", "b"])
    with pytest.raises(SpecificationError, match="level"):
        pool_plausible_values([1.0, 2.0], [0.1, 0.1]).summary(level=1.0)
