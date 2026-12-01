r"""Joint response probabilities of a testlet under a copula (Core layer, DESIGN.md §40.4)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import jax.numpy as jnp
from jax import Array

from flexpyirt.copulas import Copula
from flexpyirt.errors import SpecificationError

MAX_CELLS = 4096
"""Largest number of joint response cells :math:`\\prod_jK_j` of one testlet."""

MIN_CELL_PROBABILITY = 1e-15
"""Floor of a cell probability.

A cell is a difference of copula values, so a probability at rounding level can come out
negative. sirt's ``rasch.copula2`` floors at ``1e-14``.
"""


def cell_probabilities(copula: Copula, probabilities: Sequence[Array], delta: Array) -> Array:
    r"""Probabilities of every joint response of a testlet.

    With :math:`F_j(k)=\sum_{l\le k}P_{jl}`, :math:`F_j(-1)=0` and :math:`F_j(K_j-1)=1`
    (Braeken, Tuerlinckx & De Boeck, 2007),

    .. math::
        P(\mathbf Y=\mathbf y\mid\theta)=\sum_{\mathbf s\in\{0,1\}^m}(-1)^{|\mathbf s|}\,
        C\big(F_1(y_1-s_1\mid\theta),\dots,F_m(y_m-s_m\mid\theta);\delta\big).

    The copula is evaluated once on the product grid of the cumulative probabilities and
    differenced along every item axis, which gives all cells together. A term with an argument
    :math:`F_j(-1)=0` is 0 and is not evaluated.

    Parameters
    ----------
    copula : Copula
        Copula family (static).
    probabilities : sequence of (Q, K_j) float
        Category probabilities of each item at the ``Q`` nodes; ``m >= 2`` items.
    delta : () float
        Dependence parameter.

    Returns
    -------
    (Q, K_1, ..., K_m) float
        Cell probabilities, floored at :data:`MIN_CELL_PROBABILITY`. Summing over the axis of an
        item gives the table of the other items (the copula with that argument at 1), so a
        missing response is handled by summation.

    Raises
    ------
    SpecificationError
        Fewer than two items, or more than :data:`MAX_CELLS` cells.
    """
    n_items = len(probabilities)
    if n_items < 2:
        raise SpecificationError(f"A testlet needs at least two items, got {n_items}.")
    n_cells = math.prod(int(p.shape[-1]) for p in probabilities)
    if n_cells > MAX_CELLS:
        raise SpecificationError(
            f"A testlet with {n_cells} joint response cells exceeds the limit of {MAX_CELLS}."
        )
    cumulative = []
    for j, p in enumerate(probabilities):
        partial = jnp.cumsum(p[:, :-1], axis=-1)
        top = jnp.ones_like(p[:, :1])
        shape = [1] * n_items
        shape[j] = p.shape[-1]
        cumulative.append(jnp.concatenate([partial, top], axis=-1).reshape(-1, *shape))
    u = jnp.stack(jnp.broadcast_arrays(*cumulative), axis=-1)  # (Q, K_1, ..., K_m, m)
    table = copula.cdf(u, delta)
    for axis in range(1, n_items + 1):
        lower = jnp.zeros_like(jnp.take(table, jnp.array([0]), axis=axis))
        table = jnp.diff(table, axis=axis, prepend=lower)
    out: Array = jnp.maximum(table, MIN_CELL_PROBABILITY)
    return out
