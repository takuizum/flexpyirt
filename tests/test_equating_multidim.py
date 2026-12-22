"""Observed-score equating of multidimensional forms (DESIGN.md §35.17, VALIDATION.md V103, #206).

No reference implementation is known. Checked here: (a) the ``(Q, D)`` code path with one factor
against the V51 and V63 reference values; (b) the summed-score distributions against enumeration
of every response pattern, computed with NumPy only; (c) forms that load on one of two
independent factors against the unidimensional computation on that factor; (d) the delta-method
standard errors against central differences of the whole pipeline (fits -> link -> equating).
"""

from __future__ import annotations

import dataclasses
import itertools
import warnings
from collections.abc import Sequence
from typing import Any

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from flexpyirt import (
    BAEM,
    GRM,
    FitResult,
    LinkResult,
    Model,
    Quadrature,
    TwoPL,
    fit,
    irt_equate,
    scale_table,
    score_distribution,
)
from flexpyirt.equating import (
    _build_form,
    _equated_se,
    _FormSpec,
    _observed_score_equate,
    _observed_score_function,
)
from flexpyirt.errors import SpecificationError
from tests import test_link_multidim_chain as md
from tests import test_r_equating as v51
from tests import test_r_equating_se as v63

# ---- (a) one factor through the (Q, D) path ----------------------------------------------------


def _as_matrix(spec: _FormSpec) -> _FormSpec:
    """``spec`` of a one-factor form with a ``(1, 1)`` slope matrix and ``(Q, 1)`` nodes."""
    form = dataclasses.replace(
        spec.form,
        slope=jnp.reshape(spec.form.slope, (1, 1)),
        intercept=jnp.reshape(spec.form.intercept, (1,)),
    )
    return dataclasses.replace(spec, form=form, nodes=spec.nodes[:, None])


@pytest.mark.parametrize("population", ["new", "old", "synthetic"])
@pytest.mark.parametrize("case", ["dichotomous", "polytomous"])
def test_one_factor_matrix_path_matches_v51(case: str, population: str) -> None:
    ref = v51._reference()[case]
    if case == "dichotomous":
        want = ref["ose_equateirt"][population]["equated"]
        weight, tol = float(ref["ose_equateirt"][population]["w"]), v51.TOL_EXACT
    else:
        want = ref["ose"][population]["equated"]
        weight, tol = float(ref["ose"][population]["w"]), v51.TOL_EQUATE
    equated, _, _ = _observed_score_equate(
        _as_matrix(v51._spec(case, "new")), _as_matrix(v51._spec(case, "old")), weight
    )
    np.testing.assert_allclose(equated, want, rtol=0, atol=tol)


@pytest.mark.slow
@pytest.mark.parametrize("path", ["12", "13"])
def test_one_factor_matrix_path_standard_errors_match_v63(path: str) -> None:
    ref = v63._reference()
    want = ref["cases"]["haebara"][f"ose{path}"]
    l12, _, chain = v63._links("haebara")
    name, lk = ("test2", l12.inverse()) if path == "12" else ("test3", chain.inverse())
    new, old = v63._fit(name), v63._fit("test1")
    specs = [
        _as_matrix(
            _build_form(new, list(new._model.item_names), "all", slope=lk.A, intercept=lk.B)
        ),
        _as_matrix(_build_form(old, list(old._model.item_names), "all")),
    ]
    weight = float(ref["synthetic_weight"])
    equated, f, g = _observed_score_equate(specs[0], specs[1], weight)
    se = _equated_se(
        new,
        old,
        specs[0],
        specs[1],
        ("all", "all"),
        lk,
        _observed_score_function(specs[0], specs[1], weight, f, g),
    )
    scores = np.asarray(want["score"], dtype=int)
    np.testing.assert_allclose(equated[scores], want["equated"], atol=v63.TOL_EQUATED)
    np.testing.assert_allclose(se[scores], want["se"], rtol=v63.TOL_SE_REL, atol=v63.TOL_SE_ABS)


# ---- fits with every parameter fixed -----------------------------------------------------------

# (slopes on factors 1 and 2, intercepts); one intercept is a 2PL item, two a GRM item.
Item = tuple[tuple[float, float], tuple[float, ...]]
NEW_ITEMS: dict[str, Item] = {
    "n1": ((1.2, 0.0), (0.3,)),
    "n2": ((0.9, 0.5), (-0.4,)),
    "n3": ((0.0, 1.4), (0.8,)),
    "n4": ((0.6, 1.1), (1.0, -0.7)),
    "n5": ((1.5, -0.3), (-1.1,)),
}
OLD_ITEMS: dict[str, Item] = {
    "o1": ((1.0, 0.0), (-0.2,)),
    "o2": ((0.0, 1.3), (0.5,)),
    "o3": ((0.8, 0.7), (0.9, -0.9)),
    "o4": ((1.1, 0.4), (0.0,)),
}
NEW_LATENT = {"mean_1": 0.0, "mean_2": 0.0, "var_1": 1.0, "var_2": 1.0, "cor_12": 0.4}
OLD_LATENT = {"mean_1": 0.3, "mean_2": -0.2, "var_1": 1.2, "var_2": 0.8, "cor_12": -0.3}
QUAD = Quadrature.equispaced(13, bounds=(-5.0, 5.0))


def _fixed(items: dict[str, Item], latent: dict[str, float], *, factors: int = 2) -> FitResult:
    """A fit with every parameter fixed; ``factors=1`` keeps the first factor only."""
    models = {
        i: TwoPL() if len(d) == 1 else GRM(n_categories=len(d) + 1) for i, (_, d) in items.items()
    }
    spec = Model.from_items(models)
    if factors == 2:
        # A slope of 0 is a slope fixed at 0 (not in the factor's item list).
        names = list(items)
        spec = spec.with_factors(
            {f"f{m + 1}": [i for i in names if items[i][0][m] != 0.0] for m in range(2)},
            correlated=latent.get("cor_12") is not None,
        )
    rng = np.random.default_rng(206)
    data = pd.DataFrame(
        {i: rng.permutation(np.arange(300) % (len(d) + 1)) for i, (_, d) in items.items()}
    )
    table = spec.parameter_table(data)
    values = []
    for item, param in zip(table["item"], table["param"], strict=True):
        if item == "__latent__":
            values.append(latent.get(str(param), 0.0))  # no cor_12: independent factors
            continue
        slopes, intercepts = items[item]
        lookup = {"a": slopes[0], "a1": slopes[0], "a2": slopes[1], "d": intercepts[0]}
        lookup |= {f"d{k + 1}": v for k, v in enumerate(intercepts)}
        values.append(lookup[str(param)])
    table["value"] = np.asarray(values, dtype=np.float64)
    table["free"] = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit(spec, data, table=table, quadrature=QUAD, se=None)


def _link_of(
    res_new: FitResult, res_old: FitResult, a: Any, b: Any, items: Sequence[str]
) -> LinkResult:
    """A ``LinkResult`` with given constants (as made by ``link()``, without derivatives)."""
    names = res_new._model.factor_names if res_new._model.n_factors > 1 else ()
    return LinkResult(
        A=a,
        B=b,
        A_se=np.nan,
        B_se=np.nan,
        vcov=None,
        criterion=np.nan,
        method="haebara",
        symmetric=False,
        transformation="oblique" if names else "diagonal",
        converged=True,
        n_iter=0,
        grad_norm=0.0,
        common_items=(),
        items=pd.DataFrame({"item": list(items)}),
        _source_group="all",
        _target_group="all",
        _factor_names=names,
    )


# ---- (b) brute-force enumeration ----------------------------------------------------------------


def _grid_and_weights(latent: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    axis = np.linspace(-5.0, 5.0, 13)
    nodes = np.array(list(itertools.product(axis, axis)))
    mean = np.array([latent["mean_1"], latent["mean_2"]])
    sd = np.sqrt([latent["var_1"], latent["var_2"]])
    corr = np.array([[1.0, latent["cor_12"]], [latent["cor_12"], 1.0]])
    precision = np.linalg.inv(corr * np.outer(sd, sd))
    z = nodes - mean
    w = np.exp(-0.5 * np.einsum("qi,ij,qj->q", z, precision, z))
    return nodes, w / w.sum()


def _enumerate(items: dict[str, Item], theta: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Summed-score distribution from the probability of every response pattern."""
    probs = []
    for slopes, intercepts in items.values():
        eta = theta @ np.asarray(slopes)
        cumulative = [np.ones_like(eta)]
        cumulative += [1.0 / (1.0 + np.exp(-(eta + d))) for d in intercepts]
        cumulative.append(np.zeros_like(eta))
        probs.append([cumulative[k] - cumulative[k + 1] for k in range(len(intercepts) + 1)])
    out = np.zeros(sum(len(p) - 1 for p in probs) + 1)
    for pattern in itertools.product(*(range(len(p)) for p in probs)):
        likelihood = np.prod([p[k] for p, k in zip(probs, pattern, strict=True)], axis=0)
        out[sum(pattern)] += weights @ likelihood
    return out


@pytest.mark.slow
def test_distributions_equal_enumeration_of_response_patterns() -> None:
    new, old = _fixed(NEW_ITEMS, NEW_LATENT), _fixed(OLD_ITEMS, OLD_LATENT)
    a = np.array([[1.1, 0.2], [-0.1, 0.9]])
    b = np.array([0.25, -0.4])
    own_new, w_new = _grid_and_weights(NEW_LATENT)
    nodes_old, w_old = _grid_and_weights(OLD_LATENT)

    np.testing.assert_allclose(
        score_distribution(new)["probability"],
        _enumerate(NEW_ITEMS, own_new, w_new),
        rtol=1e-12,
    )

    weight = 0.3
    got = irt_equate(
        new,
        old,
        method="observed_score",
        link=_link_of(new, old, a, b, list(NEW_ITEMS)),
        population="synthetic",
        synthetic_weight=weight,
    )
    # On the old scale: the new population sits at A theta + B, and the new form's items are
    # evaluated at A^{-1}(theta - B).
    inverse = np.linalg.inv(a)
    f = weight * _enumerate(NEW_ITEMS, own_new, w_new) + (1 - weight) * _enumerate(
        NEW_ITEMS, (nodes_old - b) @ inverse.T, w_old
    )
    g = weight * _enumerate(OLD_ITEMS, own_new @ a.T + b, w_new) + (1 - weight) * _enumerate(
        OLD_ITEMS, nodes_old, w_old
    )
    assert got.new_distribution is not None and got.old_distribution is not None
    np.testing.assert_allclose(got.new_distribution["probability"], f, rtol=1e-12)
    np.testing.assert_allclose(got.old_distribution["probability"], g, rtol=1e-12)
    assert np.all(np.isnan(got.new_range)) and np.all(np.isnan(got.old_range))
    assert np.all(np.diff(got.table["equated"]) > 0)


# ---- (c) one factor of two independent factors --------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("population", ["new", "old", "synthetic"])
def test_forms_on_one_of_two_independent_factors(population: str) -> None:
    """The product grid factorizes, so the result is the unidimensional one on factor 1."""
    # n3 / o2 keep the second factor in the model but are not in the forms.
    new_items = {k: NEW_ITEMS[k] for k in ("n3",)} | {
        "n1": NEW_ITEMS["n1"],
        "u1": ((0.7, 0.0), (-0.6,)),
        "u2": ((1.6, 0.0), (0.7, -0.5)),
    }
    old_items = {
        "o1": OLD_ITEMS["o1"],
        "o2": OLD_ITEMS["o2"],
        "u3": ((1.3, 0.0), (0.4,)),
        "u4": ((0.9, 0.0), (1.2, 0.1)),
    }
    new_form, old_form = ["n1", "u1", "u2"], ["o1", "u3", "u4"]
    latent = [{k: v for k, v in full.items() if k != "cor_12"} for full in (NEW_LATENT, OLD_LATENT)]
    new2, old2 = _fixed(new_items, latent[0]), _fixed(old_items, latent[1])
    one = [{"mean": v["mean_1"], "var": v["var_1"]} for v in latent]
    new1 = _fixed({k: new_items[k] for k in new_form}, one[0], factors=1)
    old1 = _fixed({k: old_items[k] for k in old_form}, one[1], factors=1)
    kwargs: dict[str, Any] = {"method": "observed_score", "population": population}
    if population == "synthetic":
        kwargs["synthetic_weight"] = 0.4
    got = irt_equate(
        new2,
        old2,
        new_items=new_form,
        old_items=old_form,
        link=_link_of(new2, old2, np.diag([1.2, 0.7]), np.array([-0.3, 0.6]), new_form),
        **kwargs,
    )
    want = irt_equate(new1, old1, link=_link_of(new1, old1, 1.2, -0.3, new_form), **kwargs)
    assert got.new_distribution is not None and want.new_distribution is not None
    assert got.old_distribution is not None and want.old_distribution is not None
    np.testing.assert_allclose(got.new_distribution, want.new_distribution, rtol=1e-12)
    np.testing.assert_allclose(got.old_distribution, want.old_distribution, rtol=1e-12)
    np.testing.assert_allclose(got.table["equated"], want.table["equated"], atol=1e-11)


# ---- (d) standard errors -------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("direction", ["link", "inverse"])
def test_standard_errors_equal_central_differences(direction: str) -> None:
    """Whole pipeline: fits -> (oblique) link -> equating, without implicit derivatives."""
    f1, f2, _ = md._fits()

    def make_link(a: FitResult, b: FitResult) -> LinkResult:
        if direction == "link":
            return md._link(a, b, "oblique")
        return md._link(b, a, "oblique").inverse()

    def equate(a: FitResult, b: FitResult, *, se: bool = False) -> pd.DataFrame:
        return irt_equate(
            a,
            b,
            method="observed_score",
            link=make_link(a, b),
            population="synthetic",
            synthetic_weight=0.5,
            se=se,
        ).table

    got = equate(f1, f2, se=True)
    var = np.zeros(len(got))
    step = 1e-5
    for idx, res in enumerate((f1, f2)):
        table = res.parameters
        # Item parameters only: the populations' weights are held fixed by definition.
        fids = sorted(
            {int(k) for k in table.loc[table["item"] != "__latent__", "free_id"] if int(k) >= 0}
        )
        grad = np.zeros((len(got), res._eta.shape[0]))
        for k in fids:
            plus, minus = [f1, f2], [f1, f2]
            plus[idx], minus[idx] = md._shifted(res, k, step), md._shifted(res, k, -step)
            high = equate(*plus)["equated"].to_numpy()
            low = equate(*minus)["equated"].to_numpy()
            grad[:, k] = (high - low) / (2 * step)
        assert res.vcov is not None
        var += np.einsum("si,ij,sj->s", grad, res.vcov, grad)
    assert np.all(got["equated_se"] > 0)
    np.testing.assert_allclose(got["equated_se"], np.sqrt(var), rtol=1e-4)


# ---- what is refused -----------------------------------------------------------------------------


@pytest.mark.slow
def test_multidimensional_errors() -> None:
    new, old = _fixed(NEW_ITEMS, NEW_LATENT), _fixed(OLD_ITEMS, OLD_LATENT)
    one = _fixed({"o1": OLD_ITEMS["o1"]}, {"mean": 0.0, "var": 1.0}, factors=1)
    names = list(NEW_ITEMS)
    observed: dict[str, Any] = {"method": "observed_score"}
    with pytest.raises(SpecificationError, match="true-score equating"):
        irt_equate(new, old)
    with pytest.raises(SpecificationError, match="same number of factors"):
        irt_equate(new, one, **observed)
    with pytest.raises(SpecificationError, match="unidimensional LinkResult"):
        irt_equate(one, one, link=_link_of(new, old, np.eye(2), np.zeros(2), ["o1"]), **observed)
    with pytest.raises(SpecificationError, match="pass a link with new as its source"):
        irt_equate(new, old, link=_link_of(one, one, 1.0, 0.0, names), **observed)
    assert old._model.factors is not None
    renamed = dataclasses.replace(
        old,
        _model=dataclasses.replace(
            old._model,
            factors=(
                ("g", old._model.factors[0][1]),
                ("h", old._model.factors[1][1]),
            ),
        ),
    )
    with pytest.raises(SpecificationError, match="without a link="):
        irt_equate(new, renamed, **observed)
    with pytest.raises(SpecificationError, match="unidimensional"):
        scale_table(new, slope=1.0, intercept=0.0)


@pytest.mark.slow
def test_bifactor_is_refused() -> None:
    res = _fixed(NEW_ITEMS, NEW_LATENT)
    items = list(NEW_ITEMS)
    model = Model.uniform(TwoPL(), items=items).with_bifactor(
        specific={"s1": items[:3], "s2": items[3:]}
    )
    res = dataclasses.replace(res, _model=model)  # refused before any parameter is read
    with pytest.raises(SpecificationError, match="bifactor"):
        score_distribution(res)
    with pytest.raises(SpecificationError, match="bifactor"):
        irt_equate(res, res, method="observed_score")


@pytest.mark.slow
def test_rotated_exploratory_fit() -> None:
    """The equated scores do not depend on the rotation; the SEs need the unrotated fit."""
    rng = np.random.default_rng(35)
    items = [f"e{k}" for k in range(8)]
    eta = rng.normal(size=(400, 2)) @ rng.uniform(0.4, 1.4, (2, 8)) + rng.normal(0, 0.5, 8)
    data = pd.DataFrame(
        (rng.random(eta.shape) < 1 / (1 + np.exp(-eta))).astype(float), columns=items
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = fit(
            Model.uniform(TwoPL(), items=items).with_exploratory_factors(2),
            data,
            quadrature=Quadrature.equispaced(31, bounds=(-7, 7)),
            method=BAEM(max_iter=20),
            se=None,
        )
        rotated = res.rotate("oblimin", se=False)
    # The two integrate the same function over differently rotated grids, so they agree up to the
    # quadrature error: 1.6e-4 with 31 points per axis (one slope is 5.6), 3e-12 with 121.
    fine = Quadrature.equispaced(121, bounds=(-7, 7))
    res, rotated = (dataclasses.replace(r, _quadrature=fine) for r in (res, rotated))
    kwargs: dict[str, Any] = {
        "method": "observed_score",
        "new_items": items[:4],
        "old_items": items[4:],
    }
    plain = irt_equate(res, res, **kwargs).table
    turned = irt_equate(rotated, rotated, **kwargs).table
    np.testing.assert_allclose(turned["equated"], plain["equated"], atol=1e-10)
    with pytest.raises(SpecificationError, match="rotated exploratory fit"):
        irt_equate(rotated, rotated, se=True, **kwargs)
