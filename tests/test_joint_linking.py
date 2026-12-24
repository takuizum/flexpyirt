"""Simultaneous Haebara linking with free common item parameters (DESIGN.md §47.10; V107).

Reference values: ``validation/r/v107_joint_haebara_reference.R`` ->
``tests/reference/sirt/v107_joint_haebara.json`` (``sirt::linking.haebara``, its solutions polished
by Newton steps on sirt's own gradient). sirt sums one of the two category curves, so its criterion
is half of ours, and scales the weights of every item to sum to 1 over the forms that contain it.
"""

from __future__ import annotations

import json
from functools import cache
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flexpyirt._linking import (
    LinkLoss,
    MultipleLinkingProblem,
    joint_linking_criterion,
    joint_linking_jacobian,
    joint_linking_start,
    moment_constants,
    multiple_constants,
    solve_joint_linking,
)
from flexpyirt.linking import _continuation_stages
from tests._reference import SIRT_REFERENCE_DIR

RUNS = [
    f"{loss}{weighted}"
    for weighted in ("", "_weighted")
    for loss in ("L2", "power_p1_eps0.001", "power_p1_eps0.0001", "power_p0.5_eps0.001")
]
_criterion = jax.jit(joint_linking_criterion, static_argnames=("loss",))
_solve = jax.jit(solve_joint_linking, static_argnames=("loss",))
_jacobian = jax.jit(joint_linking_jacobian, static_argnames=("loss",))


@cache
def _reference() -> dict[str, Any]:
    out: dict[str, Any] = json.loads((SIRT_REFERENCE_DIR / "v107_joint_haebara.json").read_text())
    return out


def _problem(base: int = 0) -> tuple[MultipleLinkingProblem, jax.Array]:
    ref = _reference()
    forms, items = ref["forms"], ref["items"]
    shape = (len(forms), len(items))
    fixed = np.zeros((*shape, 4))
    fixed[..., 0] = fixed[..., 3] = 1.0
    free_index = np.full((*shape, 4), -1, dtype=np.int32)
    present = np.zeros(shape)
    eta: list[float] = []
    for row in ref["parameters"]:
        cell = forms.index(row["form"]), items.index(row["item"])
        present[cell] = 1.0
        free_index[cell][:2] = [len(eta), len(eta) + 1]
        eta += [row["a"], -row["a"] * row["b"]]
    grid = [np.tile(ref[name], (shape[0], 1)) for name in ("nodes", "weights")]
    prob = MultipleLinkingProblem(
        fixed=jnp.asarray(fixed),
        free_index=jnp.asarray(free_index),
        present=jnp.asarray(present),
        nodes=jnp.asarray(grid[0]),
        weights=jnp.asarray(grid[1]),
        base=base,
    )
    return prob, jnp.asarray(eta)


def _weights(run: dict[str, Any]) -> jax.Array:
    ref = _reference()
    out = np.zeros((len(ref["forms"]), len(ref["items"])))
    for row, weight in zip(ref["parameters"], run["weights_used"], strict=True):
        out[ref["forms"].index(row["form"]), ref["items"].index(row["item"])] = weight
    return jnp.asarray(out)


def _loss_of(run: dict[str, Any]) -> tuple[LinkLoss, dict[str, float]]:
    if run["dist"] == "L2":
        return "squared", {}
    return "power", {"power": run["power"], "smoothing": run["smoothing"]}


def _solution(
    prob: MultipleLinkingProblem,
    eta: jax.Array,
    weights: jax.Array,
    loss: LinkLoss,
    params: dict[str, float],
) -> tuple[jax.Array, float, jax.Array | None]:
    """The squared solution from the mean-geometric mean start, then the stages of the loss."""
    c0 = moment_constants(eta, prob, np.asarray(prob.present), method="mean_geometric_mean")
    z, crit, *_, ok = _solve(
        prob, eta, joint_linking_start(c0, eta, prob), weights, tol=1e-12, loss="squared"
    )
    assert bool(ok)
    vector = None
    if loss != "squared":
        for vector in _continuation_stages(loss, params):
            z, crit, *_, ok = _solve(
                prob, eta, z, weights, tol=1e-12, loss=loss, loss_params=vector
            )
        assert bool(ok)
    return z, float(crit), vector


@pytest.mark.parametrize("name", RUNS)
def test_criterion_at_the_sirt_solution(name: str) -> None:
    """The value at sirt's own solution, which does not depend on either optimiser."""
    prob, eta = _problem()
    run = _reference()["runs"][name]
    loss, params = _loss_of(run)
    item_a, item_b = np.asarray(run["item_a"]), np.asarray(run["item_b"])
    z = np.concatenate([run["A"][1:], run["B"][1:], item_a, -item_a * item_b])
    vector = jnp.asarray([params["power"], params["smoothing"]]) if params else None
    got = _criterion(jnp.asarray(z), eta, prob, _weights(run), loss=loss, loss_params=vector)
    assert float(got) == pytest.approx(2.0 * run["criterion"], rel=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("name", RUNS)
def test_solution_equals_sirt(name: str) -> None:
    prob, eta = _problem()
    run = _reference()["runs"][name]
    loss, params = _loss_of(run)
    z, crit, _ = _solution(prob, eta, _weights(run), loss, params)
    n_forms, n_items = prob.present.shape
    a_all, b_all = multiple_constants(z[: 2 * (n_forms - 1)], n_forms, 0)
    np.testing.assert_allclose(a_all, run["A"], atol=1e-8)
    np.testing.assert_allclose(b_all, run["B"], atol=1e-8)
    slope, intercept = z[-2 * n_items : -n_items], z[-n_items:]
    np.testing.assert_allclose(slope, run["item_a"], atol=1e-7)
    np.testing.assert_allclose(-intercept / slope, run["item_b"], atol=1e-7)
    assert crit == pytest.approx(2.0 * run["criterion"], rel=1e-10)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("loss", "params"),
    [("squared", {}), ("power", {"power": 1.0, "smoothing": 1e-3})],
)
def test_base_form_only_changes_the_scale(loss: LinkLoss, params: dict[str, float]) -> None:
    """Every form is compared on its own scale, so the links between forms ignore the base."""
    constants = []
    for base in (0, 2):
        prob, eta = _problem(base)
        z, *_ = _solution(prob, eta, prob.present, loss, params)
        a_all, b_all = multiple_constants(z[:6], 4, base)
        constants.append((a_all / a_all[0], (b_all - b_all[0]) / a_all[0]))
    np.testing.assert_allclose(constants[0], constants[1], atol=1e-8)


@pytest.mark.slow
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize(
    ("loss", "params"),
    [
        ("squared", {}),
        ("power", {"power": 1.0, "smoothing": 1e-3}),
        ("power", {"power": 0.5, "smoothing": 1e-3}),
        ("pseudo_huber", {"huber_scale": 0.03}),
    ],
)
def test_jacobian_equals_central_differences(
    loss: LinkLoss, params: dict[str, float], weighted: bool
) -> None:
    prob, eta = _problem()
    omega = _weights(_reference()["runs"]["L2_weighted"]) if weighted else prob.present
    z, _, vector = _solution(prob, eta, omega, loss, params)
    jac, is_pd = _jacobian(z, eta, prob, omega, loss=loss, loss_params=vector)
    assert bool(is_pd)
    columns = np.arange(0, eta.size, 7)  # slopes and intercepts of items in every form
    step = 1e-6
    for k in columns:
        ends = [
            _solve(
                prob,
                eta.at[k].add(sign * step),
                z,
                omega,
                tol=1e-13,
                loss=loss,
                loss_params=vector,
            )[0][:6]
            for sign in (1.0, -1.0)
        ]
        numeric = (ends[0] - ends[1]) / (2.0 * step)
        np.testing.assert_allclose(jac[:, k], numeric, atol=1e-6)
