r"""``GibbsResult.person_loglik``: log marginal likelihood per draw and person (DESIGN.md §54.5).

The matrix is compared with a quadrature written here in NumPy from the arrays of the result
(SciPy's ``norm.cdf`` / ``expit``, a normal density normalized on the grid), which shares no code
with the Core. Results built by hand cover every model, link and option on every push; runs of
the samplers (slow tier) check that the arrays they return are read as the samplers define them.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import jax
import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

import flexpyirt as fp
from flexpyirt.errors import SpecificationError
from flexpyirt.experimental import (
    ExperimentalWarning,
    GibbsPriors,
    GibbsResult,
    _loglik,
    gibbs_logistic_2pl,
    gibbs_logistic_3pl,
    gibbs_logistic_rasch,
    gibbs_probit_2pl,
    gibbs_probit_3pl,
    gibbs_probit_graded,
)

TOL = 1e-10
N_CHAINS, N_DRAWS, N_PERSONS, N_ITEMS = 2, 3, 40, 5
FAST = {"n_chains": 2, "n_warmup": 30, "n_draws": 12, "progress": False}
FACTOR_NAMES = ("F1", "F2")
MASK = np.array([[1, 0], [1, 0], [1, 1], [0, 1], [0, 1]], dtype=bool)
FACTORS = {"F1": ["item1", "item2", "item3"], "F2": ["item3", "item4", "item5"]}
LABELS = np.array(["r", "f1", "f2"])[np.arange(N_PERSONS) % 3]


# ---- the reference quadrature -------------------------------------------------------------------


def _grid(quadrature: fp.Quadrature, n_factors: int) -> tuple[np.ndarray, np.ndarray]:
    return quadrature.grid(n_factors), quadrature.base_log_weights(n_factors)


def _category_probs(result: GibbsResult, c: int, s: int, item: int, nodes: np.ndarray) -> Any:
    """``(Q, K)`` category probabilities of one item at one draw, from the model's definition."""
    cdf = stats.norm.cdf if result.settings["link"] == "probit" else special.expit
    slopes = np.atleast_1d(result.a[c, s, item])
    linear = nodes @ slopes
    if result.n_categories is None:
        p = cdf(linear + result.d[c, s, item])
        if result.g is not None:
            p = result.g[c, s, item] + (1.0 - result.g[c, s, item]) * p
        return np.stack([1.0 - p, p], axis=1)
    thresholds = result.d[c, s, item, : result.n_categories[item] - 1]
    cumulative = cdf(linear[:, None] + thresholds[None, :])  # P(y >= k), k = 1..K-1
    upper = np.concatenate([np.ones((nodes.shape[0], 1)), cumulative], axis=1)
    lower = np.concatenate([cumulative, np.zeros((nodes.shape[0], 1))], axis=1)
    return upper - lower


def _latent_weights(
    result: GibbsResult, c: int, s: int, group: int, nodes: np.ndarray, base: np.ndarray
) -> Any:
    """``(Q,)`` weights of one group at one draw: the normal density on the grid, normalized."""
    n_factors = nodes.shape[1]
    mean = np.zeros(n_factors)
    sd = np.ones(n_factors)
    if result.group_mean is not None and result.group_sd is not None:
        mean = np.atleast_1d(result.group_mean[c, s, group])
        sd = np.atleast_1d(result.group_sd[c, s, group])
    elif result.latent_sd is not None:
        sd = np.atleast_1d(result.latent_sd[c, s])
    correlation = np.eye(n_factors)
    if result.factor_correlation is not None:
        phi = result.factor_correlation[c, s]
        correlation = phi if phi.ndim == 2 else phi[group]
    covariance = correlation * np.outer(sd, sd)
    log_density = stats.multivariate_normal(mean, covariance).logpdf(nodes) + base
    weights = np.exp(log_density - log_density.max())
    return weights / weights.sum()


def _reference(
    result: GibbsResult,
    y: np.ndarray,
    codes: np.ndarray | None = None,
    quadrature: fp.Quadrature | None = None,
) -> np.ndarray:
    n_factors = 1 if result.factor_names is None else len(result.factor_names)
    nodes, base = _grid(quadrature or fp.Quadrature.default(n_factors), n_factors)
    codes = np.zeros(y.shape[0], dtype=int) if codes is None else codes
    observed = ~np.isnan(y)
    out = np.zeros((result.n_chains, result.n_draws, y.shape[0]))
    for c in range(result.n_chains):
        for s in range(result.n_draws):
            likelihood = np.ones((y.shape[0], nodes.shape[0]))
            for item in range(y.shape[1]):
                probs = _category_probs(result, c, s, item, nodes)
                rows = np.flatnonzero(observed[:, item])
                likelihood[rows] *= probs[:, y[rows, item].astype(int)].T
            for g in np.unique(codes):
                weights = _latent_weights(result, c, s, int(g), nodes, base)
                out[c, s, codes == g] = np.log(likelihood[codes == g] @ weights)
    return out


# ---- results built by hand ----------------------------------------------------------------------


def _responses(rng: np.random.Generator, n_categories: tuple[int, ...] | None = None) -> np.ndarray:
    top = np.array([2] * N_ITEMS if n_categories is None else n_categories)
    y = rng.integers(0, top, size=(N_PERSONS, N_ITEMS)).astype(float)
    y[rng.uniform(size=y.shape) < 0.1] = np.nan
    y[3] = np.nan  # a row that is all missing
    return y


def _handmade(
    rng: np.random.Generator,
    *,
    model: str,
    link: str,
    n_groups: int = 1,
    factors: bool = False,
    correlated: bool = True,
    n_categories: tuple[int, ...] | None = None,
) -> GibbsResult:
    """A ``GibbsResult`` with arbitrary draws in the layout the samplers return."""
    shape = (N_CHAINS, N_DRAWS, N_ITEMS)
    n_factors = 2 if factors else 1
    a = rng.uniform(0.5, 1.8, size=(*shape, n_factors) if factors else shape)
    if factors:
        a = a * MASK
    if model == "rasch":
        a = np.ones(shape)
    if n_categories is None:
        d = rng.normal(0.0, 0.8, size=shape)
    else:
        widest = max(n_categories) - 1
        d = -np.sort(rng.normal(0.0, 1.0, size=(*shape, widest)), axis=-1)  # decreasing
        for item, k in enumerate(n_categories):
            d[:, :, item, k - 1 :] = np.nan
    latent_shape = (
        (N_CHAINS, N_DRAWS, n_groups, n_factors) if factors else (N_CHAINS, N_DRAWS, n_groups)
    )
    group_mean = group_sd = latent_sd = None
    if model == "rasch":
        latent_sd = rng.uniform(0.7, 1.4, size=(N_CHAINS, N_DRAWS))
    if n_groups > 1:
        group_mean = rng.normal(0.0, 0.4, size=latent_shape)
        group_sd = rng.uniform(0.7, 1.3, size=latent_shape)
        group_mean[:, :, 0] = 0.0
        group_sd[:, :, 0] = 1.0 if latent_sd is None else latent_sd
    factor_correlation = None
    if factors and correlated:
        rho = rng.uniform(-0.5, 0.7, size=(N_CHAINS, N_DRAWS, n_groups))
        factor_correlation = np.ones((N_CHAINS, N_DRAWS, n_groups, 2, 2))
        factor_correlation[..., 0, 1] = factor_correlation[..., 1, 0] = rho
        if n_groups == 1:
            factor_correlation = factor_correlation[:, :, 0]
    return GibbsResult(
        item_names=tuple(f"item{j + 1}" for j in range(N_ITEMS)),
        a=a,
        d=d,
        theta_mean=np.zeros(N_PERSONS),
        theta_sd=np.ones(N_PERSONS),
        theta=None,
        scale_acceptance=np.zeros(N_CHAINS),
        item_acceptance=np.zeros(N_CHAINS),
        priors=GibbsPriors(),
        settings={"model": model, "link": link},
        latent_sd=latent_sd,
        group_names=None if n_groups == 1 else ("r", "f1", "f2")[:n_groups],
        group_mean=group_mean,
        group_sd=group_sd,
        n_categories=n_categories,
        g=rng.uniform(0.05, 0.3, size=shape) if model == "3pl" else None,
        factor_names=FACTOR_NAMES if factors else None,
        slope_mask=MASK if factors else None,
        factor_correlation=factor_correlation,
    )


GRADED = (2, 3, 4, 3, 4)

HANDMADE: dict[str, dict[str, Any]] = {
    "logistic_2pl": {"model": "2pl", "link": "logit"},
    "probit_2pl": {"model": "2pl", "link": "probit"},
    "logistic_rasch": {"model": "rasch", "link": "logit"},
    "logistic_3pl": {"model": "3pl", "link": "logit"},
    "probit_3pl": {"model": "3pl", "link": "probit"},
    "probit_graded": {"model": "graded", "link": "probit", "n_categories": GRADED},
    "logistic_2pl_groups": {"model": "2pl", "link": "logit", "n_groups": 3},
    "rasch_groups": {"model": "rasch", "link": "logit", "n_groups": 2},
    "probit_2pl_factors": {"model": "2pl", "link": "probit", "factors": True},
    "logistic_3pl_factors_orthogonal": {
        "model": "3pl",
        "link": "logit",
        "factors": True,
        "correlated": False,
    },
    "graded_factors_groups": {
        "model": "graded",
        "link": "probit",
        "n_categories": GRADED,
        "factors": True,
        "n_groups": 3,
    },
    "logistic_2pl_factors_groups_orthogonal": {
        "model": "2pl",
        "link": "logit",
        "factors": True,
        "correlated": False,
        "n_groups": 2,
    },
}


def _case(name: str) -> tuple[GibbsResult, np.ndarray, np.ndarray | None, np.ndarray | None]:
    rng = np.random.default_rng(sorted(HANDMADE).index(name))
    spec = HANDMADE[name]
    result = _handmade(rng, **spec)
    y = _responses(rng, spec.get("n_categories"))
    n_groups = spec.get("n_groups", 1)
    if n_groups == 1:
        return result, y, None, None
    codes = np.arange(N_PERSONS) % n_groups
    return result, y, codes, np.array(["r", "f1", "f2"])[codes]


@pytest.mark.parametrize("name", sorted(HANDMADE))
def test_matrix_equals_numpy_quadrature(name: str) -> None:
    result, y, codes, labels = _case(name)
    matrix = result.person_loglik(y, group=labels)
    assert matrix.shape == (N_CHAINS, N_DRAWS, N_PERSONS)
    np.testing.assert_allclose(matrix, _reference(result, y, codes), rtol=0, atol=TOL)
    # The row that is all missing: log of the weights' sum.
    np.testing.assert_allclose(matrix[:, :, 3], 0.0, rtol=0, atol=1e-14)


@pytest.mark.parametrize(
    "quadrature",
    [
        fp.Quadrature.gauss_hermite(21),
        fp.Quadrature.equispaced(41, bounds=(-5.0, 5.0)),
    ],
    ids=["gauss_hermite", "equispaced_41"],
)
@pytest.mark.parametrize("name", ["logistic_2pl_groups", "probit_2pl_factors"])
def test_other_grids(name: str, quadrature: fp.Quadrature) -> None:
    result, y, codes, labels = _case(name)
    matrix = result.person_loglik(y, group=labels, quadrature=quadrature)
    reference = _reference(result, y, codes, quadrature)
    np.testing.assert_allclose(matrix, reference, rtol=0, atol=TOL)


def test_accuracy_of_the_grids() -> None:
    """The default grid against a much finer one, and Gauss-Hermite rules (DESIGN.md §54.5).

    The error of the default (61 points on [-6, 6]) is the mass of the latent density outside the
    bounds. A fixed Gauss-Hermite rule needs many points for steep items.
    """
    result, y, _, _ = _case("probit_2pl")
    fine = result.person_loglik(y, quadrature=fp.Quadrature.equispaced(401, bounds=(-9.0, 9.0)))
    np.testing.assert_allclose(result.person_loglik(y), fine, rtol=0, atol=1e-7)
    few = result.person_loglik(y, quadrature=fp.Quadrature.gauss_hermite(21))
    many = result.person_loglik(y, quadrature=fp.Quadrature.gauss_hermite(61))
    assert np.abs(few - fine).max() > 1e-3
    np.testing.assert_allclose(many, fine, rtol=0, atol=1e-5)


@pytest.mark.parametrize(
    "name", ["probit_graded", pytest.param("graded_factors_groups", marks=pytest.mark.slow)]
)
def test_batch_size_does_not_change_the_result(name: str) -> None:
    result, y, _, labels = _case(name)
    whole = result.person_loglik(y, group=labels)
    for batch_size in (1, 4):
        batched = result.person_loglik(y, group=labels, batch_size=batch_size)
        np.testing.assert_allclose(batched, whole, rtol=0, atol=1e-12)


def test_default_batch_keeps_the_memory_bound() -> None:
    """The documented example: N = P = 2000, Q = 61, float64 gives 68 draws per batch."""
    result, _, _, _ = _case("logistic_2pl")
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=(2000, 40)).astype(float)  # 2000 distinct patterns
    wide = GibbsResult(
        **{
            **{f: getattr(result, f) for f in result.__dataclass_fields__},
            "item_names": tuple(f"item{j + 1}" for j in range(40)),
            "a": np.ones((1, 1, 40)),
            "d": np.zeros((1, 1, 40)),
        }
    )
    problem, inverse, eta = _loglik._compile(wide, y, None, None)
    assert len(np.unique(inverse)) == 2000
    n_patterns, n_nodes = problem.y.shape[0], problem.nodes.shape[0]
    assert n_nodes == 61
    size = _loglik.default_batch_size(problem, 4000)
    assert size == _loglik.BATCH_BYTES // (4 * n_patterns * 61 * 8)
    assert 4 * size * n_patterns * n_nodes * 8 <= _loglik.BATCH_BYTES
    assert _loglik.default_batch_size(problem, 5) == 5
    assert eta.shape == (1, 82)  # 40 slopes, 40 intercepts, the latent mean and variance


def test_dataframe_columns_are_matched_by_name() -> None:
    result, y, _, _ = _case("probit_2pl")
    frame = pd.DataFrame(y, columns=list(result.item_names))
    shuffled = frame[list(reversed(result.item_names))]
    np.testing.assert_array_equal(result.person_loglik(shuffled), result.person_loglik(y))


def test_other_persons_and_absent_groups() -> None:
    """Rows are independent: a subset of the persons (one group absent) gives the same rows."""
    result, y, _, labels = _case("logistic_2pl_groups")
    assert labels is not None
    keep = labels != "f1"
    whole = result.person_loglik(y, group=labels)
    part = result.person_loglik(y[keep], group=labels[keep])
    np.testing.assert_allclose(part, whole[:, :, keep], rtol=0, atol=1e-12)


@pytest.mark.parametrize("grouped", [False, pytest.param(True, marks=pytest.mark.slow)])
def test_equals_fit_result_at_the_same_parameters(grouped: bool) -> None:
    """One draw equal to the MML estimates reproduces ``FitResult.person_loglik``."""
    rng = np.random.default_rng(5)
    n_persons, n_items = 200, 5
    names = [f"item{j + 1}" for j in range(n_items)]
    labels = np.where(np.arange(n_persons) % 2 == 0, "ref", "focal")
    theta = rng.normal(size=(n_persons, 1))
    if grouped:
        theta[labels == "focal"] = 0.5 + 1.2 * theta[labels == "focal"]
    slopes, intercepts = rng.uniform(0.8, 1.6, n_items), rng.normal(0.0, 0.7, n_items)
    prob = special.expit(theta * slopes + intercepts)
    y = (rng.uniform(size=prob.shape) < prob).astype(float)
    y[rng.uniform(size=y.shape) < 0.05] = np.nan
    frame = pd.DataFrame(y, columns=names)
    model = fp.Model.uniform(fp.TwoPL(), items=names)
    if grouped:
        model = model.with_groups(
            ref=fp.Normal.standard(), focal=fp.Normal.free()
        ).equal_across_groups(items=None)
    group = labels if grouped else None
    fit = fp.fit(model, frame, group=group)
    table = fit.parameters.set_index(["group", "item", "param"])["estimate"]
    first = table.index[0][0]  # the item parameters are the same in every group
    latent: dict[str, Any] = {}
    if grouped:
        focal_mean = table[("focal", "__latent__", "mean")]
        focal_var = table[("focal", "__latent__", "var")]
        latent = {
            "group_names": ("ref", "focal"),
            "group_mean": np.array([[[0.0, focal_mean]]]),
            "group_sd": np.array([[[1.0, np.sqrt(focal_var)]]]),
        }
    result = GibbsResult(
        item_names=tuple(names),
        a=np.array([table[(first, name, "a")] for name in names])[None, None],
        d=np.array([table[(first, name, "d")] for name in names])[None, None],
        theta_mean=np.zeros(n_persons),
        theta_sd=np.ones(n_persons),
        theta=None,
        scale_acceptance=np.zeros(1),
        item_acceptance=np.zeros(1),
        priors=GibbsPriors(),
        settings={"model": "2pl", "link": "logit"},
        **latent,
    )
    matrix = result.person_loglik(y, group=group)
    expected = fit.person_loglik(frame, group=group)
    np.testing.assert_allclose(matrix[0, 0], expected, rtol=0, atol=1e-9)
    assert matrix.sum() == pytest.approx(fit.loglik, abs=1e-8)


def test_errors() -> None:
    result, y, _, _ = _case("logistic_2pl")
    grouped, y_grouped, _, labels = _case("logistic_2pl_groups")
    assert labels is not None
    with pytest.raises(SpecificationError, match="one group"):
        result.person_loglik(y, group=np.zeros(N_PERSONS))
    with pytest.raises(SpecificationError, match="pass group="):
        grouped.person_loglik(y_grouped)
    with pytest.raises(SpecificationError, match="not declared"):
        grouped.person_loglik(y_grouped, group=np.where(labels == "f1", "other", labels))
    with pytest.raises(SpecificationError, match="Quadrature"):
        result.person_loglik(y, quadrature=fp.Quadrature.qmc(2000))
    with pytest.raises(SpecificationError, match="Quadrature"):
        result.person_loglik(y, quadrature=61)  # type: ignore[arg-type]
    for bad in (0, -3, 2.5, True):
        with pytest.raises(SpecificationError, match="batch_size"):
            result.person_loglik(y, batch_size=bad)  # type: ignore[arg-type]
    with pytest.raises(SpecificationError):
        result.person_loglik(y[:, :4])
    with pytest.raises(SpecificationError):
        result.person_loglik(np.where(y == 1.0, 2.0, y))  # a code outside 0/1
    four = GibbsResult(
        **{
            **{f: getattr(result, f) for f in result.__dataclass_fields__},
            "a": np.ones((N_CHAINS, N_DRAWS, N_ITEMS, 4)),
            "factor_names": ("F1", "F2", "F3", "F4"),
        }
    )
    with pytest.raises(SpecificationError, match="up to 3 factors"):
        four.person_loglik(y)
    unknown = GibbsResult(
        **{
            **{f: getattr(result, f) for f in result.__dataclass_fields__},
            "settings": {"model": "graded", "link": "logit"},
        }
    )
    with pytest.raises(SpecificationError, match="does not support"):
        unknown.person_loglik(y)


def test_no_function_uses_stored_theta() -> None:
    """The matrix is the same with and without stored person draws (DESIGN.md §54.1)."""
    result, y, _, _ = _case("probit_2pl")
    with_theta = GibbsResult(
        **{
            **{f: getattr(result, f) for f in result.__dataclass_fields__},
            "theta": np.random.default_rng(0).normal(size=(N_CHAINS, N_DRAWS, N_PERSONS)),
        }
    )
    np.testing.assert_array_equal(with_theta.person_loglik(y), result.person_loglik(y))


# ---- runs of the samplers (slow tier) -----------------------------------------------------------


def _binary(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=(N_PERSONS, 1))
    prob = stats.norm.cdf(theta * rng.uniform(0.7, 1.6, N_ITEMS) + rng.normal(0, 0.7, N_ITEMS))
    y: np.ndarray = (rng.uniform(size=prob.shape) < prob).astype(float)
    y[rng.uniform(size=y.shape) < 0.08] = np.nan
    return y


def _ordinal(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(N_PERSONS, 1)) + rng.normal(size=(N_PERSONS, N_ITEMS))
    y = (latent[..., None] > np.array([-0.8, 0.0, 0.8])).sum(axis=-1).astype(float)
    y[:, 0] = np.minimum(y[:, 0], 1.0)  # a binary item
    y[:, 1] = np.minimum(y[:, 1], 2.0)
    y[rng.uniform(size=y.shape) < 0.08] = np.nan
    return y


def _run(sampler: Callable[..., GibbsResult], y: np.ndarray, **kwargs: Any) -> GibbsResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        warnings.simplefilter("ignore", fp.errors.ConvergenceWarning)
        return sampler(y, key=jax.random.key(1), **FAST, **kwargs)


def _covariates() -> pd.DataFrame:
    names = [f"item{j + 1}" for j in range(N_ITEMS)]
    return pd.DataFrame({"x": np.linspace(-1.0, 1.0, N_ITEMS)}, index=names)


SAMPLED: dict[str, tuple[Callable[[], np.ndarray], Callable[[np.ndarray], GibbsResult], bool]] = {
    # name: (data, run, whether the run has groups)
    "probit_2pl": (lambda: _binary(0), lambda y: _run(gibbs_probit_2pl, y), False),
    "logistic_2pl": (lambda: _binary(1), lambda y: _run(gibbs_logistic_2pl, y), False),
    "logistic_rasch": (lambda: _binary(2), lambda y: _run(gibbs_logistic_rasch, y), False),
    "probit_3pl": (lambda: _binary(3), lambda y: _run(gibbs_probit_3pl, y), False),
    "logistic_3pl": (lambda: _binary(4), lambda y: _run(gibbs_logistic_3pl, y), False),
    "probit_graded": (lambda: _ordinal(5), lambda y: _run(gibbs_probit_graded, y), False),
    "logistic_2pl_groups": (
        lambda: _binary(6),
        lambda y: _run(gibbs_logistic_2pl, y, group=LABELS, reference_group="r"),
        True,
    ),
    "rasch_groups": (
        lambda: _binary(7),
        lambda y: _run(gibbs_logistic_rasch, y, group=LABELS, reference_group="r"),
        True,
    ),
    "probit_2pl_factors": (
        lambda: _binary(8),
        lambda y: _run(gibbs_probit_2pl, y, factors=FACTORS),
        False,
    ),
    "graded_factors_orthogonal_groups": (
        lambda: _ordinal(9),
        lambda y: _run(
            gibbs_probit_graded,
            y,
            factors=FACTORS,
            correlated=False,
            group=LABELS,
            reference_group="r",
        ),
        True,
    ),
    "probit_2pl_factors_groups": (
        lambda: _binary(10),
        lambda y: _run(gibbs_probit_2pl, y, factors=FACTORS, group=LABELS, reference_group="r"),
        True,
    ),
    "logistic_3pl_factors": (
        lambda: _binary(11),
        lambda y: _run(gibbs_logistic_3pl, y, factors=FACTORS),
        False,
    ),
    "hierarchical": (
        lambda: _binary(12),
        lambda y: _run(gibbs_logistic_2pl, y, item_covariates=_covariates()),
        False,
    ),
    "exploratory_oblimin": (
        lambda: _binary(13),
        lambda y: _run(gibbs_probit_2pl, y, factors=2, rotation="oblimin"),
        False,
    ),
}


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(SAMPLED))
def test_sampler_runs_equal_numpy_quadrature(name: str) -> None:
    data, run, grouped = SAMPLED[name]
    y = data()
    result = run(y)
    codes = np.arange(N_PERSONS) % 3 if grouped else None
    matrix = result.person_loglik(y, group=LABELS if grouped else None)
    assert matrix.shape == (result.n_chains, result.n_draws, N_PERSONS)
    assert np.all(np.isfinite(matrix)) and np.all(matrix <= 0.0)
    np.testing.assert_allclose(matrix, _reference(result, y, codes), rtol=0, atol=TOL)


@pytest.mark.slow
def test_exploratory_rotation_leaves_the_matrix_unchanged() -> None:
    """The same key gives the same chains; only the reported orientation differs (§54.5)."""
    y = _binary(13)
    unrotated = _run(gibbs_probit_2pl, y, factors=2, rotation="none")
    oblique = _run(gibbs_probit_2pl, y, factors=2, rotation="oblimin")
    orthogonal = _run(gibbs_probit_2pl, y, factors=2, rotation="varimax")
    assert unrotated.factor_correlation is None and oblique.factor_correlation is not None
    assert not np.allclose(unrotated.a, oblique.a)
    # The product grid is not invariant to a rotation, so the matrices differ by its error: about
    # 1e-4 on the default 31 points per dimension, and the accuracy of the rotation on 61.
    coarse = unrotated.person_loglik(y)
    assert 1e-7 < np.abs(oblique.person_loglik(y) - coarse).max() < 1e-3
    fine = fp.Quadrature.equispaced(61)
    base = unrotated.person_loglik(y, quadrature=fine)
    np.testing.assert_allclose(oblique.person_loglik(y, quadrature=fine), base, rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        orthogonal.person_loglik(y, quadrature=fine), base, rtol=0, atol=1e-6
    )
