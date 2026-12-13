"""Global search of multidimensional ML, MAP and WLE scoring (#294, DESIGN.md §15.52)."""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Callable
from functools import partial
from typing import Literal, get_args

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from jax import Array

from flexpyirt import GRM, FitResult, Model, Quadrature, ThreePL, TwoPL, _adaptive, _scoring, fit
from flexpyirt.errors import FlexpyirtWarning

FACTOR_NAMES = ("F1", "F2")
Method = Literal["ML", "MAP", "WLE"]
METHODS: tuple[Method, ...] = get_args(Method)

# Four 3PL items on two factors: slopes (J, 2), intercepts and guessing parameters. With each
# of them the search from EAP alone stops at a lower local maximum of the WLE objective for at
# least one response pattern (found by a random search over such models).
MODELS: dict[str, tuple[list[list[float]], list[float], list[float]]] = {
    "a": (
        [[0.88, 0.0], [2.09, 0.5], [1.62, 1.9], [0.0, 0.5]],
        [0.82, -0.91, 0.19, -1.34],
        [0.17, 0.2, 0.28, 0.26],
    ),
    "b": (
        [[0.5, 0.0], [0.0, 0.48], [1.64, 1.13], [0.0, 0.68]],
        [-2.87, 1.65, -0.49, -1.32],
        [0.24, 0.29, 0.23, 0.13],
    ),
    "c": (
        [[1.68, 0.0], [2.01, 0.8], [0.96, 2.22], [0.0, 2.11]],
        [-2.02, -0.69, -2.85, -1.93],
        [0.14, 0.13, 0.22, 0.11],
    ),
}


def _fixed_2d(
    kernel_3pl: bool,
    slopes: list[list[float]],
    intercepts: list[float],
    guessing: list[float],
    *,
    quadrature: Quadrature | None = None,
) -> tuple[FitResult, list[str]]:
    """A two-factor FitResult with fixed item parameters and a standard normal latent."""
    n_items = len(intercepts)
    items = [f"c{j}" for j in range(1, n_items + 1)]
    rng = np.random.default_rng(0)
    dummy = pd.DataFrame(rng.integers(0, 2, size=(8, n_items)).astype(float), columns=items)
    dummy.iloc[0] = 0.0
    dummy.iloc[1] = 1.0
    spec = Model.uniform(ThreePL() if kernel_3pl else TwoPL(), items=items).with_factors(
        {"F1": items[:-1], "F2": items[1:]}
    )
    table = spec.parameter_table(dummy)
    values = []
    for item, param in zip(table["item"], table["param"], strict=True):
        if item == "__latent__":
            values.append(1.0 if param.startswith("var") else 0.0)
            continue
        j = items.index(item)
        by_name = {"a1": slopes[j][0], "a2": slopes[j][1], "d": intercepts[j], "g": guessing[j]}
        values.append(by_name.get(param, 1.0))
    table["value"] = values
    table["free"] = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FlexpyirtWarning)
        return fit(spec, dummy, table=table, quadrature=quadrature, se=None), items


def _log_traces(
    theta: np.ndarray, slopes: np.ndarray, intercepts: np.ndarray, guessing: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(Q, J)`` log P, log (1 - P) and the weight of ``a a'`` in the information of 3PL items."""
    logit = theta @ slopes.T + intercepts
    log_p = np.logaddexp(np.log(guessing), np.log1p(-guessing) - np.logaddexp(0.0, -logit))
    log_q = np.log1p(-guessing) - np.logaddexp(0.0, logit)
    log_slope = np.log1p(-guessing) - np.logaddexp(0.0, -logit) - np.logaddexp(0.0, logit)
    return log_p, log_q, np.exp(2.0 * log_slope - log_p - log_q)


def _objectives(
    theta: np.ndarray,
    pattern: np.ndarray,
    slopes: np.ndarray,
    intercepts: np.ndarray,
    guessing: np.ndarray,
) -> dict[str, np.ndarray]:
    """ML, MAP (standard normal prior) and WLE objectives of one pattern at ``(Q, 2)`` points."""
    log_p, log_q, weight = _log_traces(theta, slopes, intercepts, guessing)
    loglik = np.where(pattern == 1.0, log_p, log_q).sum(axis=1)
    i11 = weight @ slopes[:, 0] ** 2
    i12 = weight @ (slopes[:, 0] * slopes[:, 1])
    i22 = weight @ slopes[:, 1] ** 2
    det = i11 * i22 - i12**2
    with np.errstate(divide="ignore", invalid="ignore"):
        half_log_det = 0.5 * np.log(np.where(det > 0.0, det, np.nan))
    return {
        "ML": loglik,
        "MAP": loglik - 0.5 * np.sum(theta**2, axis=1),
        "WLE": loglik + half_log_det,
    }


def _reached(
    method: str,
    estimate: np.ndarray,
    pattern: np.ndarray,
    slopes: np.ndarray,
    intercepts: np.ndarray,
    guessing: np.ndarray,
) -> float:
    """Objective value at an estimate; a diverging dimension counts as its best point in the box."""
    ray = np.linspace(0.0, 20.0, 2001)
    axes = [np.sign(t) * ray if np.isinf(t) else np.array([t]) for t in estimate]
    points = np.stack([m.ravel() for m in np.meshgrid(*axes, indexing="ij")], axis=1)
    return float(np.nanmax(_objectives(points, pattern, slopes, intercepts, guessing)[method]))


def _lattice(n_points: int) -> np.ndarray:
    axis = np.linspace(-20.0, 20.0, n_points)
    first, second = np.meshgrid(axis, axis, indexing="ij")
    return np.stack([first.ravel(), second.ravel()], axis=1)


def _check_against_lattice(res: FitResult, items: list[str], name: str) -> None:
    slopes, intercepts, guessing = (np.asarray(v, dtype=float) for v in MODELS[name])
    patterns = np.array(list(itertools.product([0.0, 1.0], repeat=len(items))))
    data = pd.DataFrame(patterns, columns=items)
    theta = _lattice(401)
    columns = [f"theta_{f}" for f in FACTOR_NAMES]
    scores = {m: res.score(data, method=m)[columns].to_numpy() for m in METHODS}
    for row, pattern in enumerate(patterns):
        on_lattice = _objectives(theta, pattern, slopes, intercepts, guessing)
        for method in METHODS:
            estimate = scores[method][row]
            best = float(np.nanmax(on_lattice[method]))
            reached = _reached(method, estimate, pattern, slopes, intercepts, guessing)
            # An ML dimension that reaches the bound or has SE > 30 is reported as infinite
            # (§15.41), and the other coordinate is where the search stopped, not the maximum
            # along that edge: such patterns agree to 0.05 only.
            tol = 0.05 if np.isinf(estimate).any() else 1e-3
            where = theta[np.nanargmax(on_lattice[method])]
            assert reached >= best - tol, (name, method, pattern, estimate, where)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["a", "b", "c"])
def test_multidim_mode_scores_are_global_maxima_for_3pl(name: str) -> None:
    """Every pattern of a 2-D 3PL model reaches the largest value on a 401 x 401 lattice."""
    res, items = _fixed_2d(True, *MODELS[name])
    _check_against_lattice(res, items, name)


def _fresh_jit(scorer: Callable[..., tuple[Array, Array]]) -> Callable[..., tuple[Array, Array]]:
    """``jit`` of a new function object, so a trace made before a monkeypatch is not reused."""
    compiled: Callable[..., tuple[Array, Array]] = jax.jit(lambda prob, eta: scorer(prob, eta))
    return compiled


def _wle_case() -> tuple[FitResult, np.ndarray, float]:
    """Model "b", pattern (1, 0, 0, 1) and the largest WLE objective on an 801 x 801 lattice."""
    slopes, intercepts, guessing = (np.asarray(v, dtype=float) for v in MODELS["b"])
    res, _ = _fixed_2d(True, *MODELS["b"])
    pattern = np.array([1.0, 0.0, 0.0, 1.0])
    on_lattice = _objectives(_lattice(801), pattern, slopes, intercepts, guessing)["WLE"]
    return res, pattern, float(np.nanmax(on_lattice))


def _wle_value(estimate: np.ndarray, pattern: np.ndarray) -> float:
    slopes, intercepts, guessing = (np.asarray(v, dtype=float) for v in MODELS["b"])
    return _reached("WLE", estimate, pattern, slopes, intercepts, guessing)


@pytest.mark.slow
def test_wle_reaches_a_maximum_the_search_from_eap_misses() -> None:
    """Pattern (1, 0, 0, 1) of model "b": the WLE maximum -5.9264 is at (7.78, -11.49)."""
    res, pattern, best = _wle_case()
    prob = res._compiled_for(pattern[None, :].astype(np.int64))
    theta, se = _fresh_jit(_scoring._wle_scores_multidim)(prob, jnp.asarray(res._eta))
    estimate = np.asarray(theta)[0]
    np.testing.assert_allclose(estimate, [7.78168, -11.49263], atol=1e-4)
    assert _wle_value(estimate, pattern) == pytest.approx(-5.9264, abs=1e-4)
    assert _wle_value(estimate, pattern) >= best - 1e-4
    assert np.isfinite(np.asarray(se)[0]).all()


@pytest.mark.slow
def test_search_from_eap_alone_stops_at_a_lower_wle_maximum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same pattern with one search: a local maximum -7.1925 at (-0.488, 0.572)."""
    res, pattern, best = _wle_case()
    prob = res._compiled_for(pattern[None, :].astype(np.int64))

    def from_eap_only(
        f: Callable[[Array], Array], x0: Array, starts: Array, bound: float | None = None
    ) -> Array:
        return _scoring._newton_nd(f, x0, bound)

    monkeypatch.setattr(_scoring, "_global_newton_nd", from_eap_only)
    single, _ = _fresh_jit(_scoring._wle_scores_multidim)(prob, jnp.asarray(res._eta))
    estimate = np.asarray(single)[0]
    np.testing.assert_allclose(estimate, [-0.48808, 0.57213], atol=1e-4)
    assert _wle_value(estimate, pattern) == pytest.approx(-7.1925, abs=1e-4)
    assert _wle_value(estimate, pattern) < best - 1.0


@pytest.mark.slow
def test_concave_models_search_from_eap_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """2PL and graded items: ML and MAP make one search (their objectives are concave)."""

    def no_second_start(*args: object, **kwargs: object) -> None:
        raise AssertionError("the start nodes must not be used for a concave objective")

    monkeypatch.setattr(_scoring, "_global_newton_nd", no_second_start)
    items = [f"q{j}" for j in range(4)]
    rng = np.random.default_rng(3)
    data = pd.DataFrame(rng.integers(0, 2, size=(40, 4)).astype(float), columns=items)
    data["q3"] = rng.integers(0, 3, size=40).astype(float)
    spec = Model.from_items(
        {"q0": TwoPL(), "q1": TwoPL(), "q2": TwoPL(), "q3": GRM(3)}
    ).with_factors({"F1": items[:3], "F2": items[1:]})
    table = spec.parameter_table(data)
    table["free"] = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FlexpyirtWarning)
        res = fit(spec, data, table=table, se=None)
    prob = res._compiled_for(data.to_numpy().astype(np.int64))
    eta = jnp.asarray(res._eta)
    assert _scoring._concave_in_theta(prob)
    for scorer in (_scoring._map_scores_multidim, _scoring._ml_scores_multidim):
        theta, _ = _fresh_jit(scorer)(prob, eta)
        assert theta.shape[1] == 2
    with pytest.raises(AssertionError, match="start nodes"):
        _fresh_jit(_scoring._wle_scores_multidim)(prob, eta)  # WLE always uses them


def test_global_newton_nd_moves_to_the_higher_of_two_modes() -> None:
    """A mixture of two bumps: the search from a point near the lower one finds the higher one."""
    low, high = jnp.asarray([-2.0, -2.0]), jnp.asarray([3.0, 1.0])

    def log_density(x: Array) -> Array:
        return jnp.logaddexp(-0.5 * jnp.sum((x - low) ** 2), 1.0 - 0.5 * jnp.sum((x - high) ** 2))

    axis = np.linspace(-6.0, 6.0, 7)
    starts = jnp.asarray(np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2))
    x0 = jnp.asarray([-2.5, -1.5])
    single = np.asarray(_scoring._newton_nd(log_density, x0))
    both = np.asarray(_scoring._global_newton_nd(log_density, x0, starts))
    np.testing.assert_allclose(single, low, atol=1e-3)
    np.testing.assert_allclose(both, high, atol=1e-3)
    assert float(log_density(jnp.asarray(both))) > float(log_density(jnp.asarray(single))) + 0.9
    # From a start in the higher basin, the second search changes nothing.
    again = np.asarray(_scoring._global_newton_nd(log_density, jnp.asarray([2.0, 1.0]), starts))
    np.testing.assert_allclose(again, both, atol=1e-8)
    # With a bound, a start outside the box is not used.
    bounded = _scoring._global_newton_nd(log_density, x0, _scoring.start_nodes(starts, 2.5), 2.5)
    assert np.all(np.abs(np.asarray(bounded)) < 2.5)


def test_start_nodes() -> None:
    axis = np.linspace(-6.0, 6.0, 5)
    nodes = jnp.asarray(np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2))
    np.testing.assert_array_equal(_scoring.start_nodes(nodes), nodes)  # MAP: the nodes
    boxed = np.asarray(_scoring.start_nodes(nodes, 20.0))  # ML, WLE: and the nodes stretched
    assert boxed.shape == (50, 2)
    np.testing.assert_array_equal(boxed[:25], nodes)
    np.testing.assert_allclose(boxed[25:], np.asarray(nodes) * 19.5 / 6.0)
    # Nodes beyond the bound are moved inside it; more than 4096 nodes are thinned evenly.
    far = np.asarray(_scoring.start_nodes(jnp.asarray([[30.0, -1.0], [0.0, 2.0]]), 20.0))
    np.testing.assert_allclose(far[:2], [[19.5, -1.0], [0.0, 2.0]])
    many = jnp.asarray(np.arange(2 * 10000, dtype=float).reshape(10000, 2))
    thinned = np.asarray(_scoring.start_nodes(many))
    assert thinned.shape == (4096, 2)
    np.testing.assert_array_equal(thinned[[0, -1]], np.asarray(many)[[0, -1]])


@pytest.mark.slow
def test_adaptive_point_scores_use_a_second_start() -> None:
    """The point scorer of adaptive QMC fits: same pattern, starts from the standard points."""
    res, pattern, best = _wle_case()
    data = pd.DataFrame(pattern[None, :], columns=[f"c{j}" for j in range(1, 5)])
    eap = res.score(data, method="EAP")[[f"theta_{f}" for f in FACTOR_NAMES]].to_numpy()
    table = res.parameters.copy()
    table["value"] = table["estimate"]
    # Every parameter is fixed; the kernel still indexes a free vector, so give it one entry.
    terms = _adaptive._model_terms(res._model, table, 1)
    points = _adaptive.standard_points(256, 2)
    scorer = jax.jit(partial(_adaptive._point_scores, terms, method="WLE"))
    theta, se = scorer(
        jnp.zeros(1),
        jnp.asarray(pattern[None, :].astype(int)),
        jnp.zeros(1, dtype=int),
        jnp.asarray(eap),
        jnp.asarray(points),
    )
    assert _wle_value(np.asarray(theta)[0], pattern) >= best - 1e-4
    assert np.isfinite(np.asarray(se)).all()
