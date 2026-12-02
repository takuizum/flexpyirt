"""Chains, inverses and standard errors of multidimensional links (DESIGN.md §35, #206).

``link_chain()`` and ``LinkResult.inverse()`` act on the constants
:math:`\\kappa=(\\operatorname{vec}\\mathbf A,\\boldsymbol\\beta)` by one formula for every number
of factors. For one factor it is the unidimensional formula, checked here to rounding; the
equateIRT comparisons of the unidimensional chain and inverse (V63, V70) run through the same
code. For two factors the derivatives are checked against central differences: of the closed
forms, and of the whole pipeline (fits -> links -> chain), which does not use the
implicit-function derivatives.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Callable
from functools import cache

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from flexpyirt import (
    BAEM,
    FitResult,
    LinkResult,
    Model,
    Quadrature,
    TwoPL,
    fit,
    link,
    link_chain,
)
from flexpyirt._linking import LinkTransformation, compose_constants, inverse_constants
from flexpyirt.errors import SpecificationError

NODES = Quadrature.equispaced(9, bounds=(-4.0, 4.0)).grid(2)
WEIGHTS = np.exp(-0.5 * np.sum(NODES**2, axis=1))
WEIGHTS = WEIGHTS / WEIGHTS.sum()
TRANSFORMATIONS: tuple[LinkTransformation, ...] = ("diagonal", "orthogonal", "oblique")


# ---- closed forms ------------------------------------------------------------------------------


def test_one_factor_reduces_to_the_unidimensional_formulas() -> None:
    rng = np.random.default_rng(206)
    a = rng.uniform(0.5, 1.8, 4)
    b = rng.normal(0.0, 0.7, 4)
    kappas = jnp.asarray(np.column_stack([a, b]))
    composed = np.asarray(compose_constants(kappas, 1))
    want_b = 0.0
    for a_k, b_k in zip(a, b, strict=True):
        want_b = a_k * want_b + b_k
    np.testing.assert_allclose(composed, [np.prod(a), want_b], rtol=4e-16)
    # Derivative of the chain: dA/dA_k = A / A_k, dB/dB_k = A_K...A_{k+1}.
    deriv = np.asarray(jax.jacobian(lambda k: compose_constants(k, 1))(kappas))
    np.testing.assert_allclose(deriv[0, :, 0], np.prod(a) / a, rtol=4e-16)
    tail = np.array([np.prod(a[k + 1 :]) for k in range(4)])
    np.testing.assert_allclose(deriv[1, :, 1], tail, rtol=4e-16)
    np.testing.assert_array_equal(deriv[0, :, 1], 0.0)

    kappa = jnp.asarray([a[0], b[0]])
    np.testing.assert_allclose(
        np.asarray(inverse_constants(kappa, 1)), [1 / a[0], -b[0] / a[0]], rtol=4e-16
    )
    want = np.array([[-1 / a[0] ** 2, 0.0], [b[0] / a[0] ** 2, -1 / a[0]]])
    got = np.asarray(jax.jacobian(lambda k: inverse_constants(k, 1))(kappa))
    np.testing.assert_allclose(got, want, rtol=4e-16)


def _central(fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray, step: float) -> np.ndarray:
    cols = []
    for i in range(x.size):
        e = np.zeros_like(x)
        e.flat[i] = step
        cols.append((fn(x + e) - fn(x - e)) / (2 * step))
    return np.stack(cols, axis=-1).reshape(*fn(x).shape, *x.shape)


@pytest.mark.parametrize("n_factors", [2, 3])
def test_closed_form_jacobians_match_central_differences(n_factors: int) -> None:
    d = n_factors
    rng = np.random.default_rng(d)
    kappas = np.stack(
        [
            np.concatenate([(np.eye(d) + rng.normal(0, 0.3, (d, d))).ravel(), rng.normal(0, 1, d)])
            for _ in range(3)
        ]
    )
    closed_forms: list[tuple[Callable[[jax.Array], jax.Array], np.ndarray]] = [
        (jax.jit(lambda k: compose_constants(k, d)), kappas),
        (jax.jit(lambda k: inverse_constants(k, d)), kappas[0]),
    ]
    for fn, x in closed_forms:
        auto = np.asarray(jax.jacobian(fn)(jnp.asarray(x)))
        numeric = _central(lambda k, f=fn: np.asarray(f(jnp.asarray(k))), x, 1e-6)  # type: ignore[misc]
        np.testing.assert_allclose(auto, numeric, rtol=1e-7, atol=1e-9)
    # Composition and inversion agree with the matrix formulas.
    a_mats = kappas[:, : d * d].reshape(3, d, d)
    betas = kappas[:, d * d :]
    composed = np.asarray(compose_constants(jnp.asarray(kappas), d))
    np.testing.assert_allclose(composed[: d * d].reshape(d, d), a_mats[2] @ a_mats[1] @ a_mats[0])
    np.testing.assert_allclose(
        composed[d * d :], a_mats[2] @ (a_mats[1] @ betas[0] + betas[1]) + betas[2]
    )
    inv = np.asarray(inverse_constants(jnp.asarray(kappas[0]), d))
    np.testing.assert_allclose(inv[: d * d].reshape(d, d) @ a_mats[0], np.eye(d), atol=1e-14)


# ---- two-factor forms --------------------------------------------------------------------------

# Every set of common items (i5-i9, i10-i14) loads on both factors, with one cross-loading item.
_LOAD_1 = [0, 1, 2, 3, 5, 6, 7, 10, 11, 12, 15, 16, 17]
_LOAD_2 = [3, 4, 7, 8, 9, 12, 13, 14, 17, 18, 19]
_FORMS = ((0, 10), (5, 15), (10, 20))


@cache
def _fits() -> tuple[FitResult, FitResult, FitResult]:
    """Three two-factor 2PL forms of 10 items; consecutive forms share 5 items.

    Estimates from a short EM run; the covariance matrices are replaced by a positive definite
    stand-in (the delta method only needs some covariance of the free parameters).
    """
    rng = np.random.default_rng(206)
    slopes = np.zeros((20, 2))
    slopes[_LOAD_1, 0] = rng.uniform(0.8, 1.6, len(_LOAD_1))
    slopes[_LOAD_2, 1] = rng.uniform(0.8, 1.6, len(_LOAD_2))
    intercepts = rng.normal(0.0, 0.8, 20)
    names = [f"i{k}" for k in range(20)]
    out = []
    for f, (lo, hi) in enumerate(_FORMS):
        cols = list(range(lo, hi))
        items = [names[c] for c in cols]
        theta = rng.normal(0.2 * f, 1.0 + 0.1 * f, (1000, 2))
        p = 1 / (1 + np.exp(-(theta @ slopes[cols].T + intercepts[cols])))
        data = pd.DataFrame((rng.random(p.shape) < p).astype(float), columns=items)
        factors = {
            "f1": [names[c] for c in cols if c in _LOAD_1],
            "f2": [names[c] for c in cols if c in _LOAD_2],
        }
        model = Model.uniform(TwoPL(), items=items).with_factors(factors)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = fit(
                model,
                data,
                quadrature=Quadrature.equispaced(11, bounds=(-5, 5)),
                method=BAEM(tol=1e-4),
                se=None,
            )
        n_free = res._eta.shape[0]
        root = rng.normal(0.0, 0.02, (n_free, n_free))
        vcov = root @ root.T + np.diag(rng.uniform(0.01, 0.04, n_free) ** 2)
        out.append(dataclasses.replace(res, vcov=vcov))
    return out[0], out[1], out[2]


def _shifted(res: FitResult, k: int, step: float) -> FitResult:
    """``res`` with free parameter ``k`` moved by ``step`` (estimates and ``_eta``)."""
    eta = np.asarray(res._eta, dtype=float).copy()
    eta[k] += step
    params = res.parameters.copy()
    rows = params["free_id"] == k
    params.loc[rows, "estimate"] = params.loc[rows, "estimate"] + step
    return dataclasses.replace(res, _eta=eta, parameters=params)


def _link(src: FitResult, tgt: FitResult, transformation: LinkTransformation) -> LinkResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return link(
            src,
            tgt,
            method="haebara",
            transformation=transformation,
            nodes=NODES,
            weights=WEIGHTS,
            tol=1e-11,
        )


def _numeric_vcov(
    fn: Callable[..., np.ndarray], fits: list[FitResult], step: float = 1e-5
) -> np.ndarray:
    """Covariance of ``fn(*fits)`` from central differences over the fits' common-item parameters.

    Only the parameters of items in two forms can move a link (the nodes and weights are given).
    """
    cov = 0.0
    shared = {"i5", "i6", "i7", "i8", "i9", "i10", "i11", "i12", "i13", "i14"}
    for idx, res in enumerate(fits):
        table = res.parameters
        fids = sorted(
            {int(f) for f in table.loc[table["item"].isin(shared), "free_id"] if int(f) >= 0}
        )
        grad = np.zeros((fn(*fits).size, res._eta.shape[0]))
        for k in fids:
            plus, minus = list(fits), list(fits)
            plus[idx] = _shifted(res, k, step)
            minus[idx] = _shifted(res, k, -step)
            grad[:, k] = (fn(*plus) - fn(*minus)) / (2 * step)
        assert res.vcov is not None
        cov = cov + grad @ res.vcov @ grad.T
    return np.asarray(cov)


@pytest.mark.slow
@pytest.mark.parametrize("transformation", TRANSFORMATIONS)
def test_link_sensitivity_equals_central_differences(transformation: LinkTransformation) -> None:
    f1, f2, _ = _fits()
    lk = _link(f1, f2, transformation)
    assert lk.converged and lk.vcov is not None
    assert len(lk._sensitivity) == 2
    assert lk._sensitivity[0][2].shape[0] == 6  # (vec A, beta)

    def constants(a: FitResult, b: FitResult) -> np.ndarray:
        return _link(a, b, transformation)._kappa()

    want = _numeric_vcov(constants, [f1, f2])
    scale = np.max(np.abs(want))
    np.testing.assert_allclose(lk.vcov, want, rtol=1e-4, atol=1e-6 * scale)


@pytest.mark.slow
def test_chain_and_inverse_standard_errors_equal_central_differences() -> None:
    f1, f2, f3 = _fits()

    def chained(a: FitResult, b: FitResult, c: FitResult) -> np.ndarray:
        return link_chain([_link(a, b, "oblique"), _link(b, c, "diagonal")])._kappa()

    def inverted(a: FitResult, b: FitResult, c: FitResult) -> np.ndarray:
        return _link(b, c, "orthogonal").inverse()._kappa()

    fits = [f1, f2, f3]
    chain = link_chain([_link(f1, f2, "oblique"), _link(f2, f3, "diagonal")])
    assert chain.vcov is not None and chain.transformation == "oblique"
    want = _numeric_vcov(chained, fits)
    np.testing.assert_allclose(chain.vcov, want, rtol=1e-4, atol=1e-6 * np.max(np.abs(want)))
    inv = _link(f2, f3, "orthogonal").inverse()
    assert inv.vcov is not None
    want = _numeric_vcov(inverted, fits)
    np.testing.assert_allclose(inv.vcov, want, rtol=1e-4, atol=1e-6 * np.max(np.abs(want)))


@pytest.mark.slow
def test_inverse_and_chain_of_two_factor_links() -> None:
    f1, f2, f3 = _fits()
    l12 = _link(f1, f2, "oblique")
    l23 = _link(f2, f3, "oblique")
    a12, b12 = np.asarray(l12.A), np.asarray(l12.B)

    inv = l12.inverse()
    np.testing.assert_allclose(inv.A @ a12, np.eye(2), atol=1e-14)
    np.testing.assert_allclose(inv.B, -np.linalg.solve(a12, b12), atol=1e-14)
    assert inv.A_se.shape == (2, 2) and inv.B_se.shape == (2,)
    assert inv._factor_names == f2._model.factor_names
    theta = np.array([[0.3, -1.0], [1.2, 0.4]])
    np.testing.assert_allclose(inv.transform_theta(l12.transform_theta(theta)), theta, atol=1e-13)
    back = inv.inverse()
    np.testing.assert_allclose(back.A, a12, atol=1e-13)
    np.testing.assert_allclose(back.B, b12, atol=1e-13)
    assert back.vcov is not None and l12.vcov is not None
    np.testing.assert_allclose(back.vcov, l12.vcov, rtol=1e-10, atol=1e-16)
    # inverse() puts the target's items on the source scale: transforming them back with the
    # link itself gives the target's estimates.
    assert set(inv.items["item"]) == set(f2._model.item_names)
    on_source = inv.items.set_index("item")
    target = f2.parameters.set_index(["item", "param"])["estimate"]
    for item in ("i5", "i12"):
        a_src = on_source.loc[item, ["a1", "a2"]].to_numpy(dtype=float)
        d_src = float(on_source.loc[item, "d"])  # type: ignore[arg-type]
        a_tgt = np.linalg.solve(a12.T, a_src)
        np.testing.assert_allclose(a_tgt, [target[(item, "a1")], target[(item, "a2")]], atol=1e-12)
        assert d_src - a_tgt @ b12 == pytest.approx(target[(item, "d")], abs=1e-12)

    chain = link_chain([l12, l23])
    np.testing.assert_allclose(chain.A, np.asarray(l23.A) @ a12, rtol=1e-14)
    np.testing.assert_allclose(chain.B, np.asarray(l23.A) @ b12 + l23.B, rtol=1e-13)
    np.testing.assert_allclose(
        chain.transform_theta(theta), l23.transform_theta(l12.transform_theta(theta)), atol=1e-13
    )
    assert chain.vcov is not None and chain.vcov.shape == (6, 6)
    assert np.all(np.linalg.eigvalsh(chain.vcov) > -1e-14)
    assert "chain of 2 links" in chain.summary() and "A[2,1]" in chain.summary()
    assert chain._factor_names == f1._model.factor_names

    # A link followed by its inverse is the identity, with no error at all.
    loop = link_chain([l12, l12.inverse()])
    np.testing.assert_allclose(loop.A, np.eye(2), atol=1e-14)
    np.testing.assert_allclose(loop.B, 0.0, atol=1e-14)
    assert loop.vcov is not None
    np.testing.assert_allclose(loop.vcov, 0.0, atol=1e-15)

    # The chain keeps a shared transformation family and is oblique otherwise.
    diag12, diag23 = _link(f1, f2, "diagonal"), _link(f2, f3, "diagonal")
    both = link_chain([diag12, diag23])
    assert both.transformation == "diagonal"
    assert both.vcov is not None
    np.testing.assert_array_equal(both.vcov[[1, 2], :], 0.0)  # structural zeros stay zero
    assert link_chain([diag12, _link(f2, f3, "orthogonal")]).transformation == "oblique"


@pytest.mark.slow
def test_chain_rejects_links_of_different_dimension() -> None:
    f1, f2, _ = _fits()
    l12 = _link(f1, f2, "diagonal")
    rng = np.random.default_rng(0)
    data = pd.DataFrame(rng.integers(0, 2, (200, 3)).astype(float), columns=["u1", "u2", "u3"])
    one = fit(Model.uniform(TwoPL(), items=list(data.columns)), data, se=None)
    flat = link(one, one)
    assert flat._dimension == 1 and l12._dimension == 2
    with pytest.raises(SpecificationError, match="same number of factors"):
        link_chain([flat, l12])
