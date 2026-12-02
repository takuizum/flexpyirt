"""Direct (NumPy) likelihood of models with testlet copulas, for the copula tests.

Independent of ``flexpyirt._copula``: the Frank copula is its defining formula and a joint
probability is the inclusion–exclusion sum over the corners of its rectangle (Braeken,
Tuerlinckx & De Boeck, 2007; DESIGN.md §40.1), evaluated row by row.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import numpy as np


def frank_cdf(u: np.ndarray, delta: float) -> np.ndarray:
    r""":math:`-\frac1\delta\log\big(1+\prod_i(e^{-\delta u_i}-1)/(e^{-\delta}-1)^{m-1}\big)`.

    ``u`` is ``(..., m)``.
    """
    m = u.shape[-1]
    product = np.prod(np.expm1(-delta * u), axis=-1)
    out: np.ndarray = -np.log1p(product / np.expm1(-delta) ** (m - 1)) / delta
    return out


def sub_pattern_probability(
    probs: Sequence[np.ndarray], responses: Sequence[float], delta: float
) -> np.ndarray:
    r"""``(Q,)`` probability of one testlet's responses, a missing response summed out.

    ``probs[j]`` is the ``(Q, K_j)`` category probabilities of item ``j`` at the nodes. The
    probability is :math:`\sum_{\mathbf s}(-1)^{|\mathbf s|}C(F_1(y_1-s_1),\dots;\delta)` with
    :math:`F_j=1` (and no lower corner) for a missing response.
    """
    n_nodes = probs[0].shape[0]
    upper: list[np.ndarray] = []
    lower: list[np.ndarray | None] = []
    for p, y in zip(probs, responses, strict=True):
        cumulative = np.concatenate([np.zeros((n_nodes, 1)), np.cumsum(p, axis=1)], axis=1)
        cumulative[:, -1] = 1.0
        if np.isnan(y):
            upper.append(np.ones(n_nodes))
            lower.append(None)
        else:
            upper.append(cumulative[:, int(y) + 1])
            lower.append(cumulative[:, int(y)])
    total = np.zeros(n_nodes)
    for corner in itertools.product([0, 1], repeat=len(probs)):
        arguments = []
        for s, up, lo in zip(corner, upper, lower, strict=True):
            if s == 1 and lo is not None:
                arguments.append(lo)
            elif s == 0:
                arguments.append(up)
        if len(arguments) < len(probs):  # a lower corner of a missing response: no such term
            continue
        total += (-1) ** sum(corner) * frank_cdf(np.stack(arguments, axis=-1), delta)
    return total


def direct_loglik(
    y: np.ndarray,
    probs: Sequence[np.ndarray],
    weights: np.ndarray,
    testlets: Sequence[tuple[Sequence[int], float]],
) -> float:
    r"""Marginal log-likelihood :math:`\sum_i\log\sum_qw_qL_i(\boldsymbol\theta_q)`, row by row.

    Parameters
    ----------
    y : (N, J) float
        Responses, missing as NaN.
    probs : sequence of (Q, K_j) float
        Category probabilities of each item at the ``Q`` nodes.
    weights : (Q,) float
        Normalized node weights.
    testlets : sequence of (columns, delta)
        Frank testlets: the columns of their items and the dependence parameter.
    """
    in_testlet = {col for cols, _ in testlets for col in cols}
    like = np.ones((y.shape[0], weights.shape[0]))
    for j, p in enumerate(probs):
        if j in in_testlet:
            continue
        observed = ~np.isnan(y[:, j])
        like[observed] *= p[:, y[observed, j].astype(int)].T
    for cols, delta in testlets:
        cache: dict[tuple[float, ...], np.ndarray] = {}
        for i, row in enumerate(y[:, list(cols)]):
            key = tuple(-1.0 if np.isnan(v) else float(v) for v in row)
            if key not in cache:
                cache[key] = sub_pattern_probability([probs[c] for c in cols], list(row), delta)
            like[i] *= cache[key]
    return float(np.sum(np.log(like @ weights)))


def logistic_probs(
    nodes: np.ndarray, slopes: np.ndarray, intercepts: np.ndarray
) -> list[np.ndarray]:
    """Per item, ``(Q, 2)`` probabilities of the multidimensional 2PL ``sigmoid(a'theta + d)``."""
    p1 = 1.0 / (1.0 + np.exp(-(nodes @ slopes.T + intercepts)))  # (Q, J)
    return [np.stack([1.0 - p1[:, j], p1[:, j]], axis=1) for j in range(p1.shape[1])]


def simulate_frank(
    rng: np.random.Generator,
    p1: np.ndarray,
    testlets: Sequence[tuple[Sequence[int], float]],
) -> np.ndarray:
    """Binary responses with success probabilities ``p1`` ``(N, J)`` and Frank testlets.

    The joint response of a testlet is drawn from its cell probabilities (inversion).
    """
    n = p1.shape[0]
    y = (rng.random(p1.shape) < p1).astype(float)
    for cols, delta in testlets:
        probs = [np.stack([1.0 - p1[:, c], p1[:, c]], axis=1) for c in cols]
        cells = list(itertools.product([0, 1], repeat=len(cols)))
        table = np.stack(
            [sub_pattern_probability(probs, [float(v) for v in cell], delta) for cell in cells],
            axis=1,
        )
        table = np.maximum(table, 0.0)
        table /= table.sum(axis=1, keepdims=True)
        draw = (rng.random((n, 1)) > np.cumsum(table, axis=1)).sum(axis=1)
        y[:, list(cols)] = np.asarray(cells, dtype=float)[np.minimum(draw, len(cells) - 1)]
    return y
