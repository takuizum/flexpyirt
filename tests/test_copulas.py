"""Copula families and testlet cell probabilities (DESIGN.md §40.1–40.4). sirt comparison: V68."""

from __future__ import annotations

import itertools
import json
from decimal import Decimal, getcontext

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import integrate

from flexpyirt._copula import MAX_CELLS, MIN_CELL_PROBABILITY, cell_probabilities
from flexpyirt.copulas import BoundaryMixture, CookJohnson, Copula, Frank, GumbelHougaard
from flexpyirt.errors import SpecificationError
from tests._reference import REFERENCE_DIR, check_reference_meta

FAMILIES: list[tuple[Copula, list[float]]] = [
    (Frank(), [1e-4, 0.3, 2.0, 12.0, 50.0]),
    (CookJohnson(), [1e-4, 0.3, 2.0, 12.0, 25.0]),
    (BoundaryMixture(), [0.0, 0.2, 0.7, 1.0]),
    (GumbelHougaard(), [1.0, 1.3, 3.0, 12.0, 50.0]),
]
CASES = [(copula, delta) for copula, deltas in FAMILIES for delta in deltas]
IDS = [f"{copula.name}-{delta:g}" for copula, delta in CASES]


def _probabilities(seed: int, n_categories: tuple[int, ...], n_nodes: int = 7) -> list[jax.Array]:
    rng = np.random.default_rng(seed)
    return [jnp.asarray(rng.dirichlet(np.ones(k), size=n_nodes)) for k in n_categories]


def _frank_decimal(u: list[float], delta: float) -> float:
    d = Decimal(delta)
    num = Decimal(1)
    for value in u:
        num *= (-d * Decimal(value)).exp() - 1
    den = ((-d).exp() - 1) ** (len(u) - 1)
    return float(-(1 + num / den).ln() / d)


def _cook_johnson_decimal(u: list[float], delta: float) -> float:
    d = Decimal(delta)
    total = sum(((-d * Decimal(value).ln()).exp() for value in u), Decimal(0))
    return float((-(total - len(u) + 1).ln() / d).exp())


def test_classes_satisfy_the_protocol() -> None:
    for copula, _ in FAMILIES:
        assert isinstance(copula, Copula)
        assert copula.lower <= copula.start <= copula.upper
    assert Frank() == Frank()
    assert repr(CookJohnson()) == "CookJohnson()"


@pytest.mark.parametrize(("copula", "delta"), CASES, ids=IDS)
def test_margins_and_frechet_bounds(copula: Copula, delta: float) -> None:
    rng = np.random.default_rng(1)
    u = rng.uniform(0.01, 0.99, size=(50, 4))
    d = jnp.asarray(delta)
    for i in range(4):
        only = np.ones_like(u)
        only[:, i] = u[:, i]
        np.testing.assert_allclose(copula.cdf(jnp.asarray(only), d), u[:, i], rtol=1e-12)
    value = np.asarray(copula.cdf(jnp.asarray(u), d))
    assert np.all(value <= u.min(axis=1) + 1e-14)
    # Positive dependence: at least the independence copula (exact at the lower bound of delta).
    assert np.all(value >= u.prod(axis=1) * (1 - 1e-3) - 1e-14)


@pytest.mark.parametrize("delta", [1e-4, 0.5, 3.0, 20.0, 50.0])
def test_frank_matches_the_formula_in_high_precision(delta: float) -> None:
    getcontext().prec = 60
    rng = np.random.default_rng(2)
    rows = [*rng.uniform(0.001, 1.0, size=(20, 3)).tolist(), [0.999999, 0.99999, 1.0], [1e-6] * 3]
    got = np.asarray(Frank().cdf(jnp.asarray(rows), jnp.asarray(delta)))
    want = np.array([_frank_decimal(row, delta) for row in rows])
    np.testing.assert_allclose(got, want, rtol=1e-11)


@pytest.mark.parametrize("delta", [1e-4, 0.5, 3.0, 25.0])
def test_cook_johnson_matches_the_formula_in_high_precision(delta: float) -> None:
    getcontext().prec = 60
    rng = np.random.default_rng(3)
    rows = [*rng.uniform(0.001, 1.0, size=(20, 3)).tolist(), [0.999999, 0.99999, 1.0], [1e-6] * 3]
    got = np.asarray(CookJohnson().cdf(jnp.asarray(rows), jnp.asarray(delta)))
    want = np.array([_cook_johnson_decimal(row, delta) for row in rows])
    np.testing.assert_allclose(got, want, rtol=1e-11)


def _gumbel_decimal(u: list[float], delta: float) -> float:
    d = Decimal(delta)
    total = sum(((-Decimal(value).ln()) ** d for value in u if value < 1.0), Decimal(0))
    return float((-(total ** (1 / d))).exp()) if total > 0 else 1.0


@pytest.mark.parametrize("delta", [1.0, 1.3, 3.0, 12.0, 50.0])
def test_gumbel_hougaard_matches_the_formula_in_high_precision(delta: float) -> None:
    getcontext().prec = 60
    rng = np.random.default_rng(12)
    rows = [
        *rng.uniform(0.001, 1.0, size=(20, 3)).tolist(),
        [0.999999, 0.99999, 1.0],
        [1e-6] * 3,
        [1.0] * 3,
    ]
    got = np.asarray(GumbelHougaard().cdf(jnp.asarray(rows), jnp.asarray(delta)))
    want = np.array([_gumbel_decimal(row, delta) for row in rows])
    np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-300)


def test_independence_at_the_lower_bound() -> None:
    u = jnp.asarray(np.random.default_rng(4).uniform(0.05, 1.0, size=(30, 3)))
    product = np.prod(np.asarray(u), axis=1)
    np.testing.assert_allclose(Frank().cdf(u, jnp.asarray(1e-4)), product, atol=1e-4)
    np.testing.assert_allclose(CookJohnson().cdf(u, jnp.asarray(1e-4)), product, atol=1e-4)
    np.testing.assert_allclose(BoundaryMixture().cdf(u, jnp.asarray(0.0)), product, rtol=1e-14)
    np.testing.assert_allclose(GumbelHougaard().cdf(u, jnp.asarray(1.0)), product, rtol=1e-13)


def test_kendall_tau() -> None:
    for delta in (0.5, 5.0, 30.0):
        debye = integrate.quad(lambda t: t / np.expm1(t), 0.0, delta)[0] / delta
        want = 1 - 4 / delta * (1 - debye)
        np.testing.assert_allclose(Frank().kendall_tau(jnp.asarray(delta)), want, rtol=1e-10)
    assert abs(float(Frank().kendall_tau(jnp.asarray(1e-4)))) < 1e-4
    np.testing.assert_allclose(CookJohnson().kendall_tau(jnp.asarray(2.0)), 0.5)
    np.testing.assert_allclose(BoundaryMixture().kendall_tau(jnp.asarray(1.0)), 1.0)
    np.testing.assert_allclose(BoundaryMixture().kendall_tau(jnp.asarray(0.0)), 0.0)
    np.testing.assert_allclose(GumbelHougaard().kendall_tau(jnp.asarray(4.0)), 0.75)


@pytest.mark.parametrize(("copula", "delta"), CASES, ids=IDS)
def test_cell_table_is_a_distribution_with_the_item_margins(copula: Copula, delta: float) -> None:
    probs = _probabilities(5, (2, 3, 4))
    table = np.asarray(cell_probabilities(copula, probs, jnp.asarray(delta)))
    assert table.shape == (7, 2, 3, 4)
    assert table.min() >= MIN_CELL_PROBABILITY
    np.testing.assert_allclose(table.sum(axis=(1, 2, 3)), 1.0, atol=1e-12)
    np.testing.assert_allclose(table.sum(axis=(2, 3)), probs[0], atol=1e-12)
    np.testing.assert_allclose(table.sum(axis=(1, 3)), probs[1], atol=1e-12)
    np.testing.assert_allclose(table.sum(axis=(1, 2)), probs[2], atol=1e-12)


@pytest.mark.parametrize(("copula", "delta"), CASES, ids=IDS)
def test_summing_over_an_item_gives_the_table_of_the_others(copula: Copula, delta: float) -> None:
    """A missing response: the copula with that argument at 1 (DESIGN.md §40.1)."""
    probs = _probabilities(6, (3, 2, 3))
    d = jnp.asarray(delta)
    full = np.asarray(cell_probabilities(copula, probs, d))
    for drop in range(3):
        rest = [p for j, p in enumerate(probs) if j != drop]
        np.testing.assert_allclose(
            full.sum(axis=drop + 1), cell_probabilities(copula, rest, d), atol=1e-12
        )


@pytest.mark.parametrize(("copula", "delta"), CASES, ids=IDS)
def test_cell_table_matches_inclusion_exclusion(copula: Copula, delta: float) -> None:
    n_categories = (2, 3, 2)
    probs = _probabilities(7, n_categories, n_nodes=3)
    d = jnp.asarray(delta)
    table = np.asarray(cell_probabilities(copula, probs, d))
    cumulative = [
        np.concatenate([np.zeros((3, 1)), np.cumsum(np.asarray(p), axis=1)], axis=1) for p in probs
    ]
    for cum in cumulative:
        cum[:, -1] = 1.0
    for y in itertools.product(*(range(k) for k in n_categories)):
        want = np.zeros(3)
        for s in itertools.product((0, 1), repeat=3):
            u = np.stack([cumulative[j][:, y[j] + 1 - s[j]] for j in range(3)], axis=1)
            value = np.where(u.min(axis=1) > 0, np.asarray(copula.cdf(jnp.asarray(u), d)), 0.0)
            want += (-1) ** sum(s) * value
        cell: tuple[slice | int, ...] = (slice(None), *y)
        np.testing.assert_allclose(table[cell], np.maximum(want, 1e-15), atol=1e-13)


@pytest.mark.parametrize("delta", [0.0, 0.35, 1.0])
def test_boundary_mixture_closed_form(delta: float) -> None:
    r"""(1 - d) prod_j P_j(y_j) + d [min_j F_j(y_j) - max_j F_j(y_j - 1)]_+ (Braeken, 2011)."""
    n_categories = (2, 3, 3)
    probs = [np.asarray(p) for p in _probabilities(8, n_categories)]
    table = np.asarray(
        cell_probabilities(BoundaryMixture(), [jnp.asarray(p) for p in probs], jnp.asarray(delta))
    )
    upper = [np.cumsum(p, axis=1) for p in probs]
    lower = [u - p for u, p in zip(upper, probs, strict=True)]
    for y in itertools.product(*(range(k) for k in n_categories)):
        independent = np.prod([probs[j][:, y[j]] for j in range(3)], axis=0)
        highest = np.min(np.stack([upper[j][:, y[j]] for j in range(3)]), axis=0)
        lowest = np.max(np.stack([lower[j][:, y[j]] for j in range(3)]), axis=0)
        comonotone = highest - lowest
        want = (1 - delta) * independent + delta * np.maximum(comonotone, 0.0)
        cell: tuple[slice | int, ...] = (slice(None), *y)
        np.testing.assert_allclose(table[cell], np.maximum(want, 1e-15), atol=1e-13)


@pytest.mark.parametrize(("copula", "delta"), CASES, ids=IDS)
def test_gradients_are_finite_under_jit(copula: Copula, delta: float) -> None:
    probs = _probabilities(9, (2, 2, 3))
    # A node where one category is practically impossible.
    extreme = jnp.asarray([[1.0 - 1e-13, 1e-13]])
    probs[0] = jnp.concatenate([probs[0][:-1], extreme])

    def total(d: jax.Array, first: jax.Array) -> jax.Array:
        return jnp.sum(jnp.log(cell_probabilities(copula, [first, *probs[1:]], d)))

    grad_delta, grad_probs = jax.jit(jax.grad(total, argnums=(0, 1)))(jnp.asarray(delta), probs[0])
    assert np.isfinite(grad_delta)
    assert np.all(np.isfinite(grad_probs))


def test_cell_table_rejects_bad_testlets() -> None:
    probs = _probabilities(10, (2,))
    with pytest.raises(SpecificationError, match="at least two items"):
        cell_probabilities(Frank(), probs, jnp.asarray(1.0))
    many = _probabilities(11, (2,) * 13, n_nodes=1)
    assert MAX_CELLS < 2**13
    with pytest.raises(SpecificationError, match="exceeds the limit"):
        cell_probabilities(Frank(), many, jnp.asarray(1.0))


SIRT_TYPES: dict[str, Copula] = {
    "frank": Frank(),
    "cook.johnson": CookJohnson(),
    "bound.mixt": BoundaryMixture(),
}


@pytest.mark.parametrize("copula_type", sorted(SIRT_TYPES))
def test_pattern_likelihoods_match_sirt(copula_type: str) -> None:
    """V68 (b): ``IRT.likelihood(rasch.copula2(...))`` at fixed parameters, all 2^9 patterns."""
    ref = json.loads((REFERENCE_DIR / "v68_copula.json").read_text())
    check_reference_meta(ref["meta"])
    case = ref["cases"][copula_type]
    theta = np.asarray(ref["theta"])
    patterns = np.asarray(ref["patterns"])
    cluster = np.asarray(ref["itemcluster"])
    p1 = 1 / (1 + np.exp(-np.asarray(case["a"]) * (theta[:, None] - np.asarray(case["b"]))))
    probs = np.stack([1 - p1, p1], axis=-1)  # (Q, J, 2)
    likelihood = np.ones((len(patterns), len(theta)))
    for j in np.flatnonzero(cluster == 0):
        likelihood *= probs[:, j, :][:, patterns[:, j]].T
    for c, delta in enumerate(case["delta"], start=1):
        members = np.flatnonzero(cluster == c)
        table = np.asarray(
            cell_probabilities(
                SIRT_TYPES[copula_type],
                [jnp.asarray(probs[:, j, :]) for j in members],
                jnp.asarray(float(delta)),
            )
        )
        likelihood *= table[(slice(None), *patterns[:, members].T)].T
    want = np.asarray(case["likelihood"])
    assert want.shape == likelihood.shape == (512, 9)
    np.testing.assert_allclose(likelihood, want, rtol=1e-10, atol=1e-14)
