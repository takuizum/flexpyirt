"""The E-step at extreme item parameters (issue #193, DESIGN.md §4.2).

The complete-family split adds the offset :math:`\\sum_j\\log P_{j0}` and the contrasts
:math:`\\log P_{jk}-\\log P_{j0}`; with a slope near :math:`10^{25}` both are about
:math:`\\pm10^{26}` and used to cancel catastrophically, giving a marginal log-likelihood above
the saturated one. The direct sum over patterns and nodes is the reference.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp

from flexpyirt import GPCM, Model, Quadrature, ThreePL, TwoPL
from flexpyirt._compile import compile_problem, prepare
from flexpyirt._core import marginal_loglik

QUAD = Quadrature.equispaced(41, bounds=(-6, 6))


def _data(n_items: int, n_categories: int = 2, missing: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(193)
    theta = rng.normal(size=400)
    cuts = np.linspace(-1, 1, n_categories - 1)
    y = (theta[:, None, None] + rng.normal(0, 1, (400, n_items, 1)) > cuts).sum(-1).astype(float)
    if missing:
        y[rng.random(y.shape) < 0.05] = np.nan
    return pd.DataFrame(y, columns=[f"i{j}" for j in range(n_items)])


def _direct(spec: Model, data: pd.DataFrame, values: dict[tuple[str, str], float]) -> float:
    """Marginal log-likelihood summed directly from the kernels' log-probabilities."""
    nodes = QUAD.nodes()
    weights = np.exp(-0.5 * nodes**2)
    log_w = np.log(weights / weights.sum())
    y = data.to_numpy()
    total = np.zeros((y.shape[0], nodes.shape[0]))
    for j, (name, item_model) in enumerate(spec.items):
        kernel = spec.item_kernel(item_model)
        params = jnp.asarray([values[(name, p)] for p in kernel.param_names])
        lp = np.asarray(kernel.log_prob(jnp.asarray(nodes), params))  # (Q, K)
        observed = ~np.isnan(y[:, j])
        total[observed] += lp[:, y[observed, j].astype(int)].T
    return float(np.sum(logsumexp(total + log_w, axis=1)))


@pytest.mark.parametrize(
    ("item_model", "n_categories", "missing", "extreme"),
    [
        (ThreePL(), 2, False, {"a": 2.4e25, "d": 9.58, "g": 1e-8}),  # the case of #193
        (TwoPL(), 2, False, {"a": 3e20, "d": 1.0}),  # rank-D split
        (TwoPL(), 2, True, {"a": 3e20, "d": 1.0}),  # missing responses: general path
        (GPCM(n_categories=3), 3, False, {"a": 1e18}),  # rank-D split, polytomous
    ],
)
def test_loglik_matches_direct_sum_at_extreme_slopes(
    item_model: object, n_categories: int, missing: bool, extreme: dict[str, float]
) -> None:
    data = _data(5, n_categories, missing)
    spec = Model.uniform(item_model, items=data.columns)  # type: ignore[arg-type]
    prep = prepare(spec, data, group=None, item_names=None, table=None)
    table = prep.table.copy()
    for param, value in extreme.items():
        rows = (table["item"] == "i2") & (table["param"] == param)
        table.loc[rows, "value"] = value
    values = {
        (str(i), str(p)): float(v)
        for i, p, v in zip(table["item"], table["param"], table["value"], strict=True)
    }
    comp = compile_problem(spec, prep.y, prep.group, table, QUAD)
    got = float(marginal_loglik(comp.problem, jnp.asarray(comp.eta0)))
    want = _direct(spec, data, values)
    assert got == pytest.approx(want, rel=1e-9)
    counts = data.dropna().value_counts().to_numpy()
    if not missing:
        saturated = float(np.sum(counts * np.log(counts / counts.sum())))
        assert got < saturated
