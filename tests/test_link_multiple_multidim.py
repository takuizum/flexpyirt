"""V94: simultaneous linking of multidimensional forms (DESIGN.md §35.16, VALIDATION.md V94, #206).

No reference implementation exists, so the method is checked as DESIGN.md §35.16 decided:

(a) one factor: the multidimensional criterion and its derivatives equal the unidimensional ones
    (Battauz, 2017) to rounding, and its solution on equateMultiple's V70 forms gives
    equateMultiple's constants;
(b) exact recovery of known transformations from noiseless two-factor forms (every family);
(c) invariance to the base form: ``between(s, t)`` does not depend on the base;
(d) the delta-method covariance equals central differences of the whole pipeline.
"""

from __future__ import annotations

import dataclasses
import json
import math
import warnings
from functools import cache
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from flexpyirt import FitResult, Model, Quadrature, TwoPL, fit, link_multiple
from flexpyirt._linking import (
    LinkMethod,
    LinkTransformation,
    MultidimMultipleLinkingProblem,
    MultipleLinkingProblem,
    multidim_multiple_linking_criterion,
    multidim_multiple_linking_jacobian,
    multiple_linking_criterion,
    multiple_linking_jacobian,
    solve_multidim_multiple_linking,
    transform_multidim_kernel_params,
)
from flexpyirt.errors import SpecificationError
from flexpyirt.linking import _multidim_multiple_start
from tests._reference import check_reference_meta

V70 = Path(__file__).parent / "reference" / "v70_link_multiple.json"
TRANSFORMATIONS: tuple[LinkTransformation, ...] = ("diagonal", "orthogonal", "oblique")


# ---- (a) one factor ----------------------------------------------------------------------------


@cache
def _v70() -> dict[str, Any]:
    raw = dict(json.loads(V70.read_text()))
    check_reference_meta(raw["meta"])
    return raw


def _v70_problems(
    dataset: str, base: int
) -> tuple[MultipleLinkingProblem, MultidimMultipleLinkingProblem, jax.Array]:
    """V70's forms as both problems, every common-item parameter free (``eta``)."""
    ref = _v70()
    forms = [ref["datasets"][dataset]["forms"][n] for n in ref["form_names"]]
    values = [dict(zip(f["names"], f["values"], strict=True)) for f in forms]
    items_per_form = [
        [label.split(".", 1)[1] for label in f["names"] if label.startswith("Dffclt.")]
        for f in forms
    ]
    counts: dict[str, int] = {}
    for items in items_per_form:
        for item in items:
            counts[item] = counts.get(item, 0) + 1
    common = [
        i for i in dict.fromkeys(i for items in items_per_form for i in items) if counts[i] > 1
    ]
    n_forms, n_items = len(forms), len(common)
    fixed = np.zeros((n_forms, n_items, 4))
    fixed[..., 0] = 1.0
    fixed[..., 3] = 1.0
    free_index = np.full((n_forms, n_items, 4), -1, dtype=np.int32)
    present = np.zeros((n_forms, n_items))
    eta: list[float] = []
    for t, (vals, items) in enumerate(zip(values, items_per_form, strict=True)):
        for j, item in enumerate(common):
            if item not in items:
                continue
            a, b = vals[f"Dscrmn.{item}"], vals[f"Dffclt.{item}"]
            g = vals.get(f"Gussng.{item}", 0.0)
            present[t, j] = 1.0
            fixed[t, j, :3] = [a, -a * b, g]
            n_free = 3 if dataset == "3pl" else 2
            free_index[t, j, :n_free] = np.arange(len(eta), len(eta) + n_free)
            eta.extend([a, -a * b, g][:n_free])
    nodes = np.tile(np.asarray(ref["link_nodes"], dtype=float), (n_forms, 1))
    weights = np.tile(np.asarray(ref["link_weights"], dtype=float), (n_forms, 1))
    weights = weights / weights.sum(axis=1, keepdims=True)
    one = MultipleLinkingProblem(
        fixed=jnp.asarray(fixed),
        free_index=jnp.asarray(free_index),
        present=jnp.asarray(present),
        nodes=jnp.asarray(nodes),
        weights=jnp.asarray(weights),
        base=base,
    )
    multi = MultidimMultipleLinkingProblem(
        fixed=jnp.asarray(fixed),
        free_index=jnp.asarray(free_index),
        present=jnp.asarray(present),
        nodes=jnp.asarray(nodes[..., None]),
        weights=jnp.asarray(weights),
        base=base,
        transformation="diagonal",
    )
    return one, multi, jnp.asarray(eta)


def _to_multidim(c: np.ndarray, n_forms: int) -> np.ndarray:
    """``(A_others, B_others)`` -> per form ``(A_t, B_t)`` (the diagonal layout for D=1)."""
    k = n_forms - 1
    return np.column_stack([c[:k], c[k:]]).ravel()


_solve = jax.jit(solve_multidim_multiple_linking, static_argnames=("method",))
_jacobian = jax.jit(multidim_multiple_linking_jacobian, static_argnames=("method",))
_jacobian_1d = jax.jit(multiple_linking_jacobian, static_argnames=("method",))


@pytest.mark.slow
@pytest.mark.parametrize(
    ("dataset", "key", "method", "base"),
    [
        ("2pl", "haebara", "haebara", 0),
        ("2pl", "stocking_lord", "stocking_lord", 0),
        ("2pl", "haebara_base3", "haebara", 2),
        ("3pl", "haebara", "haebara", 0),
        ("3pl", "stocking_lord", "stocking_lord", 0),
    ],
)
def test_one_factor_reduces_to_equatemultiple(
    dataset: str, key: str, method: LinkMethod, base: int
) -> None:
    one, multi, eta = _v70_problems(dataset, base)
    n_forms = 5
    want = _v70()["datasets"][dataset]["cases"][key]
    others = [t for t in range(n_forms) if t != base]
    c_ref = np.concatenate([np.asarray(want["A"])[others], np.asarray(want["B"])[others]])

    # The criteria and their gradients agree at equateMultiple's solution and away from it.
    for c in (c_ref, c_ref * 1.1 + 0.05):
        cm = jnp.asarray(_to_multidim(c, n_forms))
        v1 = float(multiple_linking_criterion(jnp.asarray(c), eta, one, method=method))
        vm = float(multidim_multiple_linking_criterion(cm, eta, multi, method=method))
        assert vm == pytest.approx(v1, rel=1e-13)
        g1 = np.asarray(
            jax.grad(multiple_linking_criterion)(jnp.asarray(c), eta, one, method=method)
        )
        gm = np.asarray(
            jax.grad(multidim_multiple_linking_criterion)(cm, eta, multi, method=method)
        )
        np.testing.assert_allclose(gm, _to_multidim(g1, n_forms), rtol=1e-11, atol=1e-14)

    # From the multidimensional starting values, the solver reaches equateMultiple's constants.
    c0 = _multidim_multiple_start(
        np.asarray(multi.fixed), np.asarray(multi.present), base, 1, "diagonal"
    )
    c_hat, _, _, _, converged = _solve(multi, eta, jnp.asarray(c0), method=method, tol=1e-12)
    assert bool(converged)
    np.testing.assert_allclose(np.asarray(c_hat), _to_multidim(c_ref, n_forms), atol=1e-8)

    # The derivatives that give the standard errors are the unidimensional ones (V70).
    jac_m, pd_m = _jacobian(c_hat, eta, multi, method=method)
    c_1d = jnp.asarray(np.asarray(c_hat).reshape(-1, 2).T.ravel())
    jac_1, pd_1 = _jacobian_1d(c_1d, eta, one, method=method)
    assert bool(pd_m) and bool(pd_1)
    jac_1 = np.asarray(jac_1)
    k = n_forms - 1
    rearranged = np.stack([jac_1[[i, k + i]] for i in range(k)]).reshape(2 * k, -1)
    np.testing.assert_allclose(np.asarray(jac_m), rearranged, rtol=1e-9, atol=1e-12)


# ---- two-factor forms --------------------------------------------------------------------------

_N_BANK = 16
_FORM_ITEMS = (range(0, 8), range(4, 12), range(8, 16), (*range(12, 16), *range(0, 4)))
"""Four forms of 8 items in a cycle (each pair of neighbours shares 4 items)."""


def _bank() -> np.ndarray:
    """Base-scale 2PL parameters ``(a1, a2, d)``; every item loads on both factors."""
    rng = np.random.default_rng(94)
    slopes = rng.uniform(0.3, 1.5, (_N_BANK, 2))
    slopes[::3, 1] *= 0.2  # some items mostly on factor 1, others mostly on factor 2
    slopes[1::3, 0] *= 0.2
    return np.column_stack([slopes, rng.normal(0.0, 0.8, _N_BANK)])


def _rotation(angle: float) -> np.ndarray:
    return np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])


_TRUE: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
    "diagonal": [
        (np.diag([1.2, 0.85]), np.array([0.3, -0.2])),
        (np.diag([0.9, 1.15]), np.array([-0.25, 0.4])),
        (np.diag([1.1, 1.05]), np.array([0.1, 0.15])),
    ],
    "orthogonal": [
        (1.15 * _rotation(0.3), np.array([0.3, -0.2])),
        (0.9 * _rotation(-0.2), np.array([-0.25, 0.4])),
        (1.05 * _rotation(0.15), np.array([0.1, 0.15])),
    ],
    "oblique": [
        (np.array([[1.2, 0.2], [-0.15, 0.85]]), np.array([0.3, -0.2])),
        (np.array([[0.9, -0.1], [0.25, 1.15]]), np.array([-0.25, 0.4])),
        (np.array([[1.1, 0.05], [0.1, 1.05]]), np.array([0.1, 0.15])),
    ],
}
"""Links of forms 2-4 onto form 1's scale, :math:`\\theta_1=A_t\\theta_t+\\beta_t`."""


def _form_fit(params: dict[str, np.ndarray], seed: int) -> FitResult:
    """A two-factor 2PL fit with every parameter fixed at ``params``."""
    items = list(params)
    # A confirmatory structure (each factor has items not loading on it); the values below fix
    # every slope, zero or not, so the forms can be any transformation of the bank.
    model = Model.uniform(TwoPL(), items=items).with_factors(
        {
            "f1": [i for i in items if int(i[1:]) % 3 != 1],
            "f2": [i for i in items if int(i[1:]) % 3 != 0],
        },
        correlated=False,
    )
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(rng.integers(0, 2, (80, len(items))).astype(float), columns=items)
    table = model.parameter_table(data)
    latent = {"mean_1": 0.0, "mean_2": 0.0, "var_1": 1.0, "var_2": 1.0, "cor_12": 0.0}
    names = ("a1", "a2", "d")
    table["value"] = [
        latent[str(p)] if item == "__latent__" else float(params[str(item)][names.index(str(p))])
        for item, p in zip(table["item"], table["param"], strict=True)
    ]
    table["free"] = False
    return fit(model, data, table=table, quadrature=Quadrature.equispaced(11), se=None)


@cache
def _forms(transformation: str, noise: float) -> tuple[FitResult, ...]:
    bank = _bank()
    kernel = TwoPL().kernel.with_factors(2)
    rng = np.random.default_rng(7)
    out = []
    for t, items in enumerate(_FORM_ITEMS):
        a_mat, beta = (np.eye(2), np.zeros(2)) if t == 0 else _TRUE[transformation][t - 1]
        a_inv = np.linalg.inv(a_mat)
        params = {}
        for j in items:
            xi = np.asarray(
                transform_multidim_kernel_params(
                    kernel, jnp.asarray(bank[j]), jnp.asarray(a_inv), jnp.asarray(-a_inv @ beta)
                )
            )
            params[f"i{j}"] = xi + rng.normal(0.0, noise, 3)
        out.append(_form_fit(params, seed=t))
    return tuple(out)


@pytest.mark.slow
@pytest.mark.parametrize("transformation", TRANSFORMATIONS)
@pytest.mark.parametrize("method", ["haebara", "stocking_lord"])
def test_recovers_known_transformations(
    transformation: LinkTransformation, method: LinkMethod
) -> None:
    fits = _forms(transformation, 0.0)
    multi = link_multiple(fits, method=method, transformation=transformation, tol=1e-11)
    assert multi.converged and multi.transformation == transformation
    assert multi.criterion == pytest.approx(0.0, abs=1e-18)
    assert multi.vcov is None or not np.any(multi.vcov)  # every parameter is fixed
    for t, (a_mat, beta) in enumerate(_TRUE[transformation], start=1):
        lk = multi.links[f"form{t + 1}"]
        np.testing.assert_allclose(lk.A, a_mat, atol=1e-8)
        np.testing.assert_allclose(lk.B, beta, atol=1e-8)
        assert lk._factor_names == ("f1", "f2") and lk.transformation == transformation
    table = multi.constants
    assert list(table.columns) == ["form", "constant", "estimate", "se"]
    assert len(table) == 4 * 6
    base_rows = table[table["form"] == "form1"]
    np.testing.assert_array_equal(base_rows["estimate"], [1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    assert "A[2,1]" in set(table["constant"]) and "form4" in multi.summary()


@pytest.mark.slow
@pytest.mark.parametrize("transformation", TRANSFORMATIONS)
def test_between_does_not_depend_on_the_base(transformation: LinkTransformation) -> None:
    fits = _forms(transformation, 0.05)
    on_first = link_multiple(fits, base=0, transformation=transformation, tol=1e-12)
    on_third = link_multiple(fits, base=2, transformation=transformation, tol=1e-12)
    assert on_first.converged and on_third.converged
    assert on_first.criterion > 1e-6  # noisy forms: not an exact fit
    assert on_third.criterion == pytest.approx(on_first.criterion, rel=1e-9)
    for source, target in (("form2", "form4"), ("form4", "form1"), ("form1", "form3")):
        one, other = on_first.between(source, target), on_third.between(source, target)
        np.testing.assert_allclose(one.A, other.A, atol=1e-8)
        np.testing.assert_allclose(one.B, other.B, atol=1e-8)


# ---- (d) standard errors -----------------------------------------------------------------------


def _stage1_fits() -> tuple[FitResult, FitResult, FitResult]:
    from tests.test_link_multidim_chain import _fits

    return _fits()


def _shifted(res: FitResult, k: int, step: float) -> FitResult:
    eta = np.asarray(res._eta, dtype=float).copy()
    eta[k] += step
    params = res.parameters.copy()
    rows = params["free_id"] == k
    params.loc[rows, "estimate"] = params.loc[rows, "estimate"] + step
    return dataclasses.replace(res, _eta=eta, parameters=params)


_NODES = Quadrature.equispaced(9, bounds=(-4.0, 4.0)).grid(2)
_WEIGHTS = np.exp(-0.5 * np.sum(_NODES**2, axis=1))


def _multiple(fits: list[FitResult], transformation: LinkTransformation) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return link_multiple(
            fits,
            base=1,
            transformation=transformation,
            nodes=_NODES,
            weights=_WEIGHTS,
            tol=1e-11,
        )


@pytest.mark.slow
@pytest.mark.parametrize("transformation", ["diagonal", "oblique"])
def test_standard_errors_equal_central_differences(transformation: LinkTransformation) -> None:
    fits = list(_stage1_fits())
    multi = _multiple(fits, transformation)
    assert multi.converged and multi.vcov is not None
    assert multi.vcov.shape == (12, 12)

    def constants(*forms: FitResult) -> np.ndarray:
        result = _multiple(list(forms), transformation)
        return np.concatenate([result.links[n]._kappa() for n in ("form1", "form3")])

    shared = {f"i{k}" for k in range(5, 15)}
    step = 1e-5
    cov = np.zeros((12, 12))
    for idx, res in enumerate(fits):
        table = res.parameters
        fids = sorted({int(f) for f in table.loc[table["item"].isin(shared), "free_id"] if f >= 0})
        grad = np.zeros((12, res._eta.shape[0]))
        for k in fids:
            plus, minus = list(fits), list(fits)
            plus[idx] = _shifted(res, k, step)
            minus[idx] = _shifted(res, k, -step)
            grad[:, k] = (constants(*plus) - constants(*minus)) / (2 * step)
        assert res.vcov is not None
        cov += grad @ res.vcov @ grad.T
    np.testing.assert_allclose(multi.vcov, cov, rtol=1e-4, atol=1e-6 * np.max(np.abs(cov)))
    # The links keep their correlation: between() of two non-base forms has finite SEs.
    lk = multi.between("form1", "form3")
    assert lk.vcov is not None and np.all(np.isfinite(lk.A_se))


@pytest.mark.slow
def test_errors() -> None:
    fits = _forms("diagonal", 0.0)
    with pytest.raises(SpecificationError, match="supports"):
        link_multiple(fits, method="mean_mean")
    with pytest.raises(SpecificationError, match="transformation"):
        link_multiple(fits, transformation="rotation")  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match=r"shape \(Q, 2\)"):
        link_multiple(fits, nodes=np.linspace(-3, 3, 7))
    rng = np.random.default_rng(0)
    data = pd.DataFrame(rng.integers(0, 2, (200, 3)).astype(float), columns=["i0", "i1", "i2"])
    flat = fit(Model.uniform(TwoPL(), items=list(data.columns)), data, se=None)
    with pytest.raises(SpecificationError, match="same number of factors"):
        link_multiple([fits[0], flat])
