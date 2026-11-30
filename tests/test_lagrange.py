"""Unit tests for Lagrange multiplier (score) tests (DESIGN.md §38, #183).

The mirt comparison is ``tests/test_mirt_v66_lagrange.py`` (V66).
"""

from __future__ import annotations

from functools import cache

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from flexpyirt import BAEM, FitResult, Model, Normal, Quadrature, Rasch, TwoPL, fit
from flexpyirt._compile import TABLE_COLUMNS, compile_problem, prepare
from flexpyirt._core import marginal_loglik
from flexpyirt.errors import SpecificationError
from flexpyirt.lagrange import _release, parameter_row_labels

ITEMS = [f"i{j}" for j in range(6)]
QUAD = Quadrature.equispaced(41, bounds=(-6, 6))


@cache
def _two_groups() -> tuple[pd.DataFrame, np.ndarray]:
    """Two groups of 800; item i2 is harder for group B (intercept DIF of -0.8)."""
    rng = np.random.default_rng(183)
    a = rng.lognormal(0, 0.2, len(ITEMS))
    d = rng.normal(size=len(ITEMS))
    rows = []
    for shift, dif in ((0.0, 0.0), (0.3, -0.8)):
        theta = rng.normal(shift, 1.0, 800)
        d_g = d.copy()
        d_g[2] += dif
        p = 1 / (1 + np.exp(-(np.outer(theta, a) + d_g)))
        rows.append((rng.random(p.shape) < p).astype(float))
    group = np.repeat(["A", "B"], 800)
    return pd.DataFrame(np.vstack(rows), columns=ITEMS), group


def _spec() -> Model:
    return (
        Model.uniform(TwoPL(), items=ITEMS)
        .with_groups(A=Normal.standard(), B=Normal.free())
        .equal_across_groups(items=ITEMS)
    )


@cache
def _fit() -> FitResult:
    data, group = _two_groups()
    return fit(_spec(), data, group=group, quadrature=QUAD, method=BAEM(tol=1e-9))


@pytest.mark.slow
def test_flags_the_dif_item() -> None:
    data, group = _two_groups()
    out = _fit().lagrange(data, [f"B.{i}.d" for i in ITEMS], group=group, p_adjust="holm")
    assert list(out.columns) == ["parameters", "X2", "df", "p", "p_adjusted"]
    flagged = out.loc[out["p_adjusted"] < 0.05, "parameters"].tolist()
    assert flagged == ["B.i2.d"]
    assert (out["df"] == 1).all()


def test_score_test_is_close_to_the_likelihood_ratio() -> None:
    """For the DIF item, LM and LR agree to first order (both large here)."""
    data, group = _two_groups()
    res = _fit()
    lm = float(res.lagrange(data, ["B.i2.d"], group=group)["X2"].iloc[0])
    table = res.parameters[list(TABLE_COLUMNS)].copy()
    table["value"] = res.parameters["estimate"].to_numpy()
    released = _release(table, [parameter_row_labels(res)["B.i2.d"]], ["B.i2.d"])
    refit = fit(_spec(), data, group=group, table=released, quadrature=QUAD, method=BAEM(tol=1e-9))
    lr = 2 * (refit.loglik - res.loglik)
    assert lm == pytest.approx(lr, rel=0.25)
    assert lm > 20


@pytest.mark.slow
def test_statistic_from_finite_differences() -> None:
    """LM = s' I^-1 s with the score from central differences and I = -Hessian of the
    released model; the score of the parameter still shared is nonzero after a split."""
    data, group = _two_groups()
    res = _fit()
    table = res.parameters[list(TABLE_COLUMNS)].copy()
    table["value"] = res.parameters["estimate"].to_numpy()
    released = _release(table, [parameter_row_labels(res)["B.i0.a"]], ["B.i0.a"])
    prep = prepare(_spec(), data, group=group, item_names=None, table=released)
    comp = compile_problem(_spec(), prep.y, prep.group, prep.table, QUAD)
    eta = np.asarray(comp.eta0)
    loglik = jax.jit(lambda e: marginal_loglik(comp.problem, e))
    step = 1e-5
    score = np.array(
        [
            (
                float(loglik(jnp.asarray(eta + step * unit)))
                - float(loglik(jnp.asarray(eta - step * unit)))
            )
            / (2 * step)
            for unit in np.eye(eta.shape[0])
        ]
    )
    hess = np.asarray(jax.hessian(lambda e: marginal_loglik(comp.problem, e))(jnp.asarray(eta)))
    want = score @ np.linalg.solve(-hess, score)
    got = float(res.lagrange(data, ["B.i0.a"], group=group)["X2"].iloc[0])
    assert got == pytest.approx(want, rel=1e-5)
    shared = int(
        released.loc[(released["group"] == "A") & (released["item"] == "i0"), "free_id"].iloc[0]
    )
    assert abs(score[shared]) > 1e-3


def test_joint_test_and_fixed_parameters() -> None:
    rng = np.random.default_rng(5)
    theta = rng.normal(size=600)
    a = np.array([1.0, 1.0, 1.0, 2.0, 0.6])
    d = np.linspace(-1, 1, 5)
    p = 1 / (1 + np.exp(-(np.outer(theta, a) + d)))
    data = pd.DataFrame(
        (rng.random(p.shape) < p).astype(float), columns=[f"r{j}" for j in range(5)]
    )
    res = fit(Model.uniform(Rasch(), items=data.columns), data, quadrature=QUAD)
    out = res.lagrange(data, ["r3.a", ["r3.a", "r4.a"]])
    assert out["df"].tolist() == [1, 2]
    assert out["X2"].iloc[1] >= out["X2"].iloc[0] - 1e-9
    assert out["p"].iloc[0] < 0.05  # r3 discriminates more than the Rasch slope


def test_errors() -> None:
    data, group = _two_groups()
    res = _fit()
    with pytest.raises(SpecificationError, match="Unknown parameters"):
        res.lagrange(data, ["B.nope.d"], group=group)
    with pytest.raises(SpecificationError, match="already a free parameter"):
        res.lagrange(data, ["B.latent.mean"], group=group)
    with pytest.raises(SpecificationError, match="twice"):
        res.lagrange(data, [["B.i0.d", "B.i0.d"]], group=group)
    with pytest.raises(SpecificationError, match="one or more"):
        res.lagrange(data, [], group=group)
    with pytest.raises(SpecificationError, match="rows"):
        res.lagrange(data.iloc[700:900], ["B.i0.d"], group=group[700:900])
