"""Robust Haebara linking of several factors (DESIGN.md §47.8 (f); VALIDATION.md V98f).

No reference implementation exists. The criterion is recomputed in NumPy from the response functions
written out here, its minimum is found again by SciPy, the Jacobians are compared with central
differences of the solver, and the cases that reduce to the unidimensional robust link (one
factor; items that each load on one factor) are compared with it, which itself agrees with R (V98b).
"""

from __future__ import annotations

from dataclasses import replace
from itertools import product
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import minimize

from flexpyirt import link
from flexpyirt._linking import (
    LinkingFamily,
    LinkingProblem,
    LinkLoss,
    LinkTransformation,
    linking_constants,
    multidim_linking_criterion,
    multidim_linking_jacobians,
    multidim_linking_vcov,
    solve_linking,
    solve_multidim_linking,
    unpack_transformation,
)
from flexpyirt.errors import SpecificationError
from flexpyirt.items import FourPLKernel, GPCMKernel, GradedKernel, ItemKernel, NominalKernel
from tests.test_m6_linking_multidim import (
    _TARGET,
    TRANSFORMATIONS,
    _fixed_fit,
    _problem,
    _true_params,
)
from tests.test_robust_linking import _loss_vector, _reference
from tests.test_robust_linking import _problem as _unidimensional_problem

LOSSES: list[tuple[LinkLoss, dict[str, float]]] = [
    ("power", {"power": 1.0, "smoothing": 1e-3}),
    ("power", {"power": 0.5, "smoothing": 1e-3}),
    ("pseudo_huber", {"huber_scale": 0.03}),
]
_STATIC = ("method", "symmetric", "transformation", "loss")
_criterion = jax.jit(multidim_linking_criterion, static_argnames=_STATIC)
_solve = jax.jit(solve_multidim_linking, static_argnames=_STATIC)
_jacobians = jax.jit(multidim_linking_jacobians, static_argnames=_STATIC)
_vcov = jax.jit(multidim_linking_vcov, static_argnames=_STATIC)


# ---- An independent recomputation ----------------------------------------------------------------


def _logistic(x: np.ndarray) -> np.ndarray:
    out: np.ndarray = 1.0 / (1.0 + np.exp(-x))
    return out


def _curves(kernel: ItemKernel, params: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Category probabilities ``(Q, K)`` from the textbook formulas."""
    d = theta.shape[1]
    lp, rest = theta @ params[:d], params[d:]
    if isinstance(kernel, GradedKernel):
        above = np.column_stack(
            [np.ones(lp.size), *(_logistic(lp + x) for x in rest), np.zeros(lp.size)]
        )
        graded: np.ndarray = above[:, :-1] - above[:, 1:]
        return graded
    if isinstance(kernel, (GPCMKernel, NominalKernel)):
        k = kernel.n_categories
        if isinstance(kernel, NominalKernel):
            scores = np.concatenate([[0.0], rest[: k - 2], [k - 1.0]])
            rest = rest[k - 2 :]
        else:
            scores = np.arange(k, dtype=float)
        z = np.exp(lp[:, None] * scores + np.concatenate([[0.0], rest]))
        out: np.ndarray = z / z.sum(axis=1, keepdims=True)
        return out
    lower, upper = (rest[1], rest[2]) if isinstance(kernel, FourPLKernel) else (0.0, 1.0)
    p = lower + (upper - lower) * _logistic(lp + rest[0])
    return np.column_stack([1.0 - p, p])


def _rho(diff: np.ndarray, loss: str, params: dict[str, float]) -> np.ndarray:
    if loss == "squared":
        return diff**2
    if loss == "power":
        return np.asarray((diff**2 + params["smoothing"]) ** (params["power"] / 2))
    delta = params["huber_scale"]
    return np.asarray(2 * delta**2 * (np.sqrt(1 + (diff / delta) ** 2) - 1))


def _numpy_criterion(
    a_mat: np.ndarray,
    beta: np.ndarray,
    prob: LinkingProblem,
    *,
    symmetric: bool,
    loss: str,
    params: dict[str, float],
) -> float:
    """DESIGN.md §47.2 with theta* = A theta + beta, item by item (fixed item parameters)."""
    nodes_t, nodes_s = np.asarray(prob.tgt_nodes), np.asarray(prob.src_nodes)
    back = (nodes_t - beta) @ np.linalg.inv(a_mat).T
    ahead = nodes_s @ a_mat.T + beta
    total = 0.0
    for family in prob.families:
        n_items = len(family.src_params)
        omega = np.ones(n_items) if family.item_weights is None else np.asarray(family.item_weights)
        for w, src, tgt in zip(
            omega, np.asarray(family.src_params), np.asarray(family.tgt_params), strict=True
        ):
            diff = _curves(family.kernel, tgt, nodes_t) - _curves(family.kernel, src, back)
            total += float(w * np.asarray(prob.tgt_weights) @ _rho(diff, loss, params).sum(axis=1))
            if symmetric:
                diff = _curves(family.kernel, src, nodes_s) - _curves(family.kernel, tgt, ahead)
                rho = _rho(diff, loss, params).sum(axis=1)
                total += float(w * np.asarray(prob.src_weights) @ rho)
    return total


def _weighted(prob: LinkingProblem) -> LinkingProblem:
    """The problem with a different weight on every common item (DESIGN.md §47.10)."""
    rng = np.random.default_rng(11)
    return replace(
        prob,
        families=tuple(
            replace(f, item_weights=jnp.asarray(rng.uniform(0.2, 1.0, len(f.src_params))))
            for f in prob.families
        ),
    )


def _drifted(prob: LinkingProblem, *, seed: int = 3) -> LinkingProblem:
    """The noiseless problem with noise on the source items and one item that drifted."""
    rng = np.random.default_rng(seed)
    families = []
    for i, family in enumerate(prob.families):
        src = np.array(family.src_params)
        src += rng.normal(0.0, 0.02, src.shape)
        if isinstance(family.kernel, FourPLKernel):
            src[:, -2:] = np.asarray(family.src_params)[:, -2:]
        if i == 2:
            src[:, -1] += 0.9
        families.append(
            LinkingFamily(
                kernel=family.kernel,
                src_params=jnp.asarray(src),
                tgt_params=family.tgt_params,
                src_free_index=jnp.full(src.shape, -1, dtype=jnp.int32),
                tgt_free_index=jnp.full(src.shape, -1, dtype=jnp.int32),
            )
        )
    return LinkingProblem(
        tuple(families), prob.tgt_nodes, prob.tgt_weights, prob.src_nodes, prob.src_weights
    )


def _robust_solution(
    prob: LinkingProblem,
    eta_s: jax.Array,
    eta_t: jax.Array,
    start: jax.Array,
    loss: LinkLoss,
    params: dict[str, float],
    **kwargs: Any,
) -> tuple[jax.Array, jax.Array, bool]:
    """Squared solution, then the robust loss from it (one relaxed stage, as ``link()`` does)."""
    c, crit, *_, ok = _solve(prob, eta_s, eta_t, start, tol=1e-12, **kwargs)
    if loss != "squared":
        relaxed = {k: (0.1 if k != "power" else v) for k, v in params.items()}
        for stage in (relaxed, params):
            c, crit, *_, ok = _solve(
                prob,
                eta_s,
                eta_t,
                c,
                tol=1e-12,
                loss=loss,
                loss_params=_loss_vector(loss, stage),
                **kwargs,
            )
    return c, crit, bool(ok)


@pytest.mark.parametrize(
    ("n_factors", "transformation"),
    [
        pytest.param(d, name, marks=() if (d, name) == (2, "oblique") else pytest.mark.slow)
        for d in (2, 3)
        for name in TRANSFORMATIONS
    ],
)
def test_criterion_equals_numpy(n_factors: int, transformation: LinkTransformation) -> None:
    c = jnp.asarray(_true_params(transformation, n_factors)) + 0.05
    prob, eta_s, eta_t = _problem(
        n_factors, _true_params(transformation, n_factors), transformation
    )
    plain = _drifted(prob)
    a_mat, beta, _ = unpack_transformation(c, n_factors, transformation)
    for prob, symmetric in product((plain, _weighted(plain)), (False, True)):
        for loss, params in [("squared", {}), *LOSSES]:
            got = _criterion(
                c,
                eta_s,
                eta_t,
                prob,
                method="haebara",
                symmetric=symmetric,
                transformation=transformation,
                loss=loss,
                loss_params=_loss_vector(loss, params),
            )
            want = _numpy_criterion(
                np.asarray(a_mat),
                np.asarray(beta),
                prob,
                symmetric=symmetric,
                loss=loss,
                params=params,
            )
            assert float(got) == pytest.approx(want, rel=1e-12), (loss, symmetric)


@pytest.mark.slow
@pytest.mark.parametrize("transformation", TRANSFORMATIONS)
@pytest.mark.parametrize(("loss", "params"), LOSSES)
@pytest.mark.parametrize("weighted", [False, True])
def test_solution_is_the_minimum_scipy_finds(
    transformation: LinkTransformation, loss: LinkLoss, params: dict[str, float], weighted: bool
) -> None:
    c_true = _true_params(transformation, 2)
    prob, eta_s, eta_t = _problem(2, c_true, transformation)
    prob = _weighted(_drifted(prob)) if weighted else _drifted(prob)
    kwargs: dict[str, Any] = {
        "method": "haebara",
        "symmetric": False,
        "transformation": transformation,
    }
    c, crit, ok = _robust_solution(prob, eta_s, eta_t, jnp.asarray(c_true), loss, params, **kwargs)
    assert ok

    def objective(x: np.ndarray) -> float:
        a_mat, beta, _ = unpack_transformation(jnp.asarray(x), 2, transformation)
        return _numpy_criterion(
            np.asarray(a_mat), np.asarray(beta), prob, symmetric=False, loss=loss, params=params
        )

    squared, *_ = _solve(prob, eta_s, eta_t, jnp.asarray(c_true), **kwargs)
    found = minimize(
        objective,
        np.asarray(squared),
        method="Nelder-Mead",
        options={
            "xatol": 1e-9,
            "fatol": 1e-14,
            "maxiter": 20000,
            "maxfev": 20000,
            "adaptive": True,
        },
    )
    assert float(crit) <= found.fun + 1e-12
    np.testing.assert_allclose(np.asarray(c), found.x, atol=1e-5)


# ---- Reductions ----------------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("transformation", TRANSFORMATIONS)
def test_reduces_to_the_squared_loss(transformation: LinkTransformation) -> None:
    c_true = jnp.asarray(_true_params(transformation, 2))
    prob, eta_s, eta_t = _problem(2, np.asarray(c_true), transformation)
    prob = _drifted(prob)
    kwargs: dict[str, Any] = {
        "method": "haebara",
        "symmetric": True,
        "transformation": transformation,
        "tol": 1e-12,
    }
    squared, *_ = _solve(prob, eta_s, eta_t, c_true, **kwargs)
    for loss, vector in (("power", [2.0, 1e-3]), ("pseudo_huber", [1e3, 0.0])):
        robust, *_, ok = _solve(
            prob, eta_s, eta_t, c_true, loss=loss, loss_params=jnp.asarray(vector), **kwargs
        )
        assert bool(ok)
        np.testing.assert_allclose(robust, squared, atol=1e-8)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["v98_2pl", "v98_3pl", "v98_graded"])
def test_one_factor_equals_the_r_reference(name: str) -> None:
    """The multidimensional code with D = 1 on the V98 forms."""
    prob, eta_s, eta_t = _unidimensional_problem(name)
    prob = LinkingProblem(
        prob.families,
        prob.tgt_nodes[:, None],
        prob.tgt_weights,
        prob.src_nodes[:, None],
        prob.src_weights,
    )
    for key, result in _reference()["cases"][name]["results"].items():
        c, crit, ok = _robust_solution(
            prob,
            eta_s,
            eta_t,
            jnp.asarray([1.0, 0.0]),
            result["loss"],
            result.get("loss_parameters") or {},
            method="haebara",
            symmetric=result["symmetric"],
            transformation="diagonal",
        )
        assert ok, key
        np.testing.assert_allclose(c, [result["A"], result["B"]], atol=1e-8, err_msg=key)
        assert float(crit) == pytest.approx(result["criterion"], rel=1e-10), key


@pytest.mark.slow
@pytest.mark.parametrize(("loss", "params"), LOSSES)
def test_simple_structure_equals_one_link_per_factor(
    loss: LinkLoss, params: dict[str, float]
) -> None:
    """Items on one factor each and product weights: D separate unidimensional links."""
    base, _, _ = _unidimensional_problem("v98_2pl")
    src, tgt = np.asarray(base.families[0].src_params), np.asarray(base.families[0].tgt_params)
    grid, weight = np.linspace(-4, 4, 15), np.exp(-0.5 * np.linspace(-4, 4, 15) ** 2)
    weight /= weight.sum()
    empty = jnp.zeros((0,))

    def problem(rows: np.ndarray, factor: int | None) -> LinkingProblem:
        s, t = src[rows], tgt[rows]
        if factor is None:  # the two-factor problem: even items on factor 1, odd ones on factor 2
            on = np.stack([rows % 2 == 0, rows % 2 == 1], axis=1).astype(float)
            s = np.column_stack([s[:, :1] * on, s[:, 1]])
            t = np.column_stack([t[:, :1] * on, t[:, 1]])
            kernel = base.families[0].kernel.with_factors(2)
            nodes = np.stack([np.repeat(grid, 15), np.tile(grid, 15)], axis=1)
            weights = np.repeat(weight, 15) * np.tile(weight, 15)
        else:
            kernel, nodes, weights = base.families[0].kernel, grid, weight
        none = jnp.full(s.shape, -1, dtype=jnp.int32)
        family = LinkingFamily(kernel, jnp.asarray(s), jnp.asarray(t), none, none)
        n, w = jnp.asarray(nodes), jnp.asarray(weights)
        return LinkingProblem((family,), n, w, n, w)

    rows = np.arange(src.shape[0])
    both, _, ok = _robust_solution(
        problem(rows, None),
        empty,
        empty,
        jnp.asarray([1.0, 1.0, 0.0, 0.0]),
        loss,
        params,
        method="haebara",
        symmetric=False,
        transformation="diagonal",
    )
    assert ok
    for m in (0, 1):
        start = jnp.asarray([both[m], both[2 + m]])
        alone, *_, converged = solve_linking(
            problem(rows[rows % 2 == m], m),
            empty,
            empty,
            start,
            method="haebara",
            symmetric=False,
            tol=1e-12,
            loss=loss,
            loss_params=_loss_vector(loss, params),
        )
        assert bool(converged)
        np.testing.assert_allclose(start, alone, atol=1e-9)


# ---- Standard errors -----------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize(
    ("transformation", "loss", "params", "weighted"),
    [(name, *LOSSES[0], False) for name in TRANSFORMATIONS]
    + [("oblique", *x, False) for x in LOSSES[1:]]
    + [("oblique", *x, True) for x in LOSSES],
)
def test_jacobians_equal_central_differences(
    transformation: LinkTransformation, loss: LinkLoss, params: dict[str, float], weighted: bool
) -> None:
    c_true = _true_params(transformation, 2)
    prob, eta_s, eta_t = _problem(2, c_true, transformation, free=True)
    if weighted:
        prob = _weighted(prob)
    rng = np.random.default_rng(3)
    eta_s = eta_s + jnp.asarray(rng.normal(0.0, 0.03, eta_s.shape[0]))
    eta_t = eta_t + jnp.asarray(rng.normal(0.0, 0.03, eta_t.shape[0]))
    kwargs: dict[str, Any] = {
        "method": "haebara",
        "symmetric": True,
        "transformation": transformation,
    }
    c, _, ok = _robust_solution(prob, eta_s, eta_t, jnp.asarray(c_true), loss, params, **kwargs)
    assert ok
    kwargs |= {"loss": loss, "loss_params": _loss_vector(loss, params)}
    k_s, k_t, is_pd = _jacobians(c, eta_s, eta_t, prob, **kwargs)
    assert bool(is_pd)

    @jax.jit
    @jax.vmap
    def constants(es: jax.Array, et: jax.Array) -> jax.Array:
        out, *_ = solve_multidim_linking(prob, es, et, c, tol=1e-13, **kwargs)
        return linking_constants(out, 2, transformation)

    step = 1e-6
    n = eta_s.size
    moves = step * jnp.concatenate([jnp.eye(n), -jnp.eye(n)])
    still_s, still_t = (jnp.broadcast_to(e, (2 * n, n)) for e in (eta_s, eta_t))
    for jac, out in (
        (k_s, constants(eta_s + moves, still_t)),
        (k_t, constants(still_s, eta_t + moves)),
    ):
        numeric = np.asarray((out[:n] - out[n:]) / (2 * step)).T
        np.testing.assert_allclose(jac, numeric, atol=2e-6 * float(np.max(np.abs(numeric))))

    sd = 0.03
    cov, _, valid = _vcov(c, eta_s, eta_t, sd**2 * jnp.eye(n), sd**2 * jnp.eye(n), prob, **kwargs)
    assert bool(valid)
    np.testing.assert_allclose(cov, sd**2 * (k_s @ k_s.T + k_t @ k_t.T), rtol=1e-10, atol=1e-16)


# ---- link() --------------------------------------------------------------------------------------


@pytest.mark.slow
def test_link_with_two_factors() -> None:
    """``link()`` on two fits whose first common item drifted."""
    source_params = {name: list(values) for name, values in _TARGET.items()}
    a_true, beta_true = np.array([1.2, 0.85]), np.array([0.3, -0.2])
    for values in source_params.values():  # theta_target = A theta_source + beta
        slopes = np.array(values[:2])
        values[:2] = (slopes * a_true).tolist()
    for name, n_locations in (("c1", 1), ("c2", 1), ("c3", 1), ("c4", 1), ("c5", 2), ("c8", 1)):
        shift = float(np.array(_TARGET[name][:2]) @ beta_true)
        for k in range(n_locations):
            source_params[name][2 + k] += shift
    common = ["c1", "c2", "c3", "c4", "c5", "c8"]
    source_params["c1"][2] += 1.0
    source = _fixed_fit(source_params, cor=0.3, seed=2)
    target = _fixed_fit(_TARGET, cor=0.3, seed=1)
    squared = link(source, target, method="haebara", items=common)
    robust = link(source, target, method="haebara", items=common, loss="power", smoothing=1e-5)
    assert robust.converged
    assert robust.loss_parameters == {"power": 1.0, "smoothing": 1e-5}
    assert "power loss" in robust.summary()

    def error(result: Any) -> float:
        return float(
            np.max(np.abs(np.concatenate([np.diag(result.A) - a_true, result.B - beta_true])))
        )

    assert error(robust) < 0.1 * error(squared)
    with pytest.raises(SpecificationError, match="method='haebara'"):
        link(source, target, items=common, loss="power")
    huber = link(
        source, target, method="haebara", items=common, loss="pseudo_huber", huber_scale=1e-5**0.5
    )
    np.testing.assert_allclose(huber.A, robust.A, atol=1e-8)
    np.testing.assert_allclose(huber.B, robust.B, atol=1e-8)
