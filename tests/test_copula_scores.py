"""Scores, sum-score tables and information with testlet copulas (DESIGN.md §40.6).

Everything is compared with an enumeration of all response patterns or with an independent
one-dimensional optimization, using the cell tables checked against sirt (V71).
"""

from __future__ import annotations

import itertools
from functools import cache

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy import optimize

from flexpyirt import (
    BAEM,
    FitResult,
    Model,
    Quadrature,
    TwoPL,
    _core,
    fit,
    reliability,
    summed_score_table,
    test_information,
)
from flexpyirt._compile import compile_problem, prepare
from flexpyirt._copula import cell_probabilities
from flexpyirt.copulas import Frank
from flexpyirt.errors import SpecificationError
from flexpyirt.information import item_information
from tests.test_copula_fit import CLUSTER, ITEMS, TESTLETS, _data

pytestmark = pytest.mark.slow


@cache
def _fit() -> FitResult:
    spec = Model.uniform(TwoPL(), items=ITEMS).with_copula(testlets=TESTLETS, copula=Frank())
    return fit(spec, _data("frank", True), method=BAEM(tol=1e-9, max_iter=2000))


def _likelihood(res: FitResult, rows: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """``(R, T)`` likelihood of response rows (NaN = missing) at ``theta``, computed directly."""
    items = res.items.set_index("item")
    p1 = 1 / (1 + np.exp(-(items["a"].to_numpy() * theta[:, None] + items["d"].to_numpy())))
    like = np.ones((len(rows), len(theta)))
    for j in np.flatnonzero(CLUSTER == 0):
        observed = ~np.isnan(rows[:, j])
        like[observed] *= np.where(rows[observed, j][:, None] == 1, p1[:, j], 1 - p1[:, j])
    copulas = res.copulas
    assert copulas is not None
    for c, delta in enumerate(copulas["delta"], start=1):
        members = np.flatnonzero(c == CLUSTER)
        probs = [jnp.asarray(np.stack([1 - p1[:, j], p1[:, j]], axis=-1)) for j in members]
        table = np.asarray(cell_probabilities(Frank(), probs, jnp.asarray(delta)))
        for i, row in enumerate(rows[:, members]):
            index: tuple[slice | int, ...] = tuple(
                slice(None) if np.isnan(v) else int(v) for v in row
            )
            like[i] *= table[(slice(None), *index)].reshape(len(theta), -1).sum(axis=1)
    return like


def _rows() -> pd.DataFrame:
    """A few response rows, with and without missing responses, and the extreme patterns."""
    data = _data("frank", True)
    extremes = pd.DataFrame([[0.0] * 8, [1.0] * 8], columns=ITEMS)
    return pd.concat([data.iloc[:25], extremes], ignore_index=True)


def _maximize(objective, lower: float = -12.0, upper: float = 12.0) -> float:  # type: ignore[no-untyped-def]
    result = optimize.minimize_scalar(
        lambda t: -objective(t), bounds=(lower, upper), method="bounded", options={"xatol": 1e-10}
    )
    return float(result.x)


def test_map_and_ml_scores_maximize_the_direct_likelihood() -> None:
    res, rows = _fit(), _rows()
    values = rows.to_numpy()
    map_scores = res.score(rows, method="MAP")
    ml_scores = res.score(rows, method="ML")
    for i in range(len(rows)):
        row = values[i : i + 1]

        def loglik(t: float, row: np.ndarray = row) -> float:
            return float(np.log(_likelihood(res, row, np.array([t]))[0, 0]))

        np.testing.assert_allclose(
            map_scores["theta"].iloc[i], _maximize(lambda t: loglik(t) - 0.5 * t * t), atol=1e-5
        )
        step = 1e-3
        mode = float(map_scores["theta"].iloc[i])
        curvature = (loglik(mode + step) - 2 * loglik(mode) + loglik(mode - step)) / step**2 - 1.0
        np.testing.assert_allclose(map_scores["se"].iloc[i], 1 / np.sqrt(-curvature), rtol=1e-4)
        reference = _maximize(loglik)
        if abs(reference) > 11.9:
            # The likelihood is monotone (all lowest or all highest observed responses).
            assert ml_scores["theta"].iloc[i] == np.sign(reference) * np.inf
        else:
            np.testing.assert_allclose(ml_scores["theta"].iloc[i], reference, atol=1e-4)
    # All lowest / all highest responses, testlet items included: no finite ML estimate.
    assert ml_scores["theta"].iloc[25] == -np.inf and ml_scores["theta"].iloc[26] == np.inf


def _fisher_information(res: FitResult, theta: np.ndarray, columns: list[int]) -> np.ndarray:
    """Fisher information of the responses to ``columns`` by enumerating their patterns."""
    patterns = np.full((2 ** len(columns), 8), np.nan)
    patterns[:, columns] = np.array(list(itertools.product((0.0, 1.0), repeat=len(columns))))
    step = 1e-5
    center = _likelihood(res, patterns, theta)
    slope = (
        np.log(_likelihood(res, patterns, theta + step))
        - np.log(_likelihood(res, patterns, theta - step))
    ) / (2 * step)
    return np.asarray((center * slope**2).sum(axis=0))


def test_test_information_is_the_fisher_information_of_all_patterns() -> None:
    res = _fit()
    theta = np.linspace(-3.0, 3.0, 13)
    got = test_information(res, theta)
    want = _fisher_information(res, theta, list(range(8)))
    np.testing.assert_allclose(got["information"], want, rtol=1e-6)
    np.testing.assert_allclose(got["se"], 1 / np.sqrt(want), rtol=1e-6)
    # Less than the sum of the item informations, which ignores the dependence.
    independent = fit(Model.uniform(TwoPL(), items=ITEMS), _data("frank", True))
    assert np.all(got["information"] < test_information(independent, theta)["information"] + 0.3)
    with pytest.raises(SpecificationError, match="testlet copulas"):
        item_information(res, theta)
    table = reliability(res, _data("frank", True))
    assert 0.3 < float(table["marginal"].iloc[0]) < 0.95
    assert 0.3 < float(table["empirical"].iloc[0]) < 0.95


def test_wle_scores_solve_the_penalized_likelihood() -> None:
    r"""Warm (1989): maximize :math:`\log L+\tfrac12\log I`, :math:`I` of the observed items."""
    res, rows = _fit(), _rows()
    values = rows.to_numpy()
    scores = res.score(rows, method="WLE")
    for i in (0, 3, 7, 11, 25, 26):
        row = values[i : i + 1]
        observed = [j for j in range(8) if not np.isnan(row[0, j])]

        def objective(t: float, row: np.ndarray = row, observed: list[int] = observed) -> float:
            info = _fisher_information(res, np.array([t]), observed)[0]
            return float(np.log(_likelihood(res, row, np.array([t]))[0, 0]) + 0.5 * np.log(info))

        np.testing.assert_allclose(scores["theta"].iloc[i], _maximize(objective), atol=2e-4)
    assert np.all(np.isfinite(scores["theta"]))


def test_summed_score_table_and_eapsum_match_the_enumeration() -> None:
    res = _fit()
    theta = np.asarray(Quadrature().grid(1))[:, 0]
    weights = np.exp(-0.5 * theta**2)
    weights /= weights.sum()
    patterns = np.array(list(itertools.product((0.0, 1.0), repeat=8)))
    joint = _likelihood(res, patterns, theta) * weights  # (256, Q)
    sums = patterns.sum(axis=1).astype(int)
    table = summed_score_table(res)
    assert list(table["score"]) == list(range(9))
    for s in range(9):
        mass = joint[sums == s].sum(axis=0)
        np.testing.assert_allclose(table["probability"].iloc[s], mass.sum(), rtol=1e-10)
        mean = (theta * mass).sum() / mass.sum()
        np.testing.assert_allclose(table["theta"].iloc[s], mean, rtol=1e-9, atol=1e-10)
        sd = np.sqrt(((theta - mean) ** 2 * mass).sum() / mass.sum())
        np.testing.assert_allclose(table["se"].iloc[s], sd, rtol=1e-9)
    np.testing.assert_allclose(table["probability"].sum(), 1.0, rtol=1e-12)
    complete = pd.DataFrame(patterns[::17], columns=ITEMS)
    scores = res.score(complete, method="EAPsum")
    np.testing.assert_allclose(scores["theta"], table["theta"].to_numpy()[sums[::17]], rtol=1e-12)


def test_plausible_values_follow_the_posterior() -> None:
    res, rows = _fit(), _rows()
    eap = res.score(rows, method="EAP")
    draws = res.score(rows, method="PV", key=jax.random.key(3), n_draws=4000)
    np.testing.assert_allclose(draws.mean(axis=1), eap["theta"], atol=0.06)
    np.testing.assert_allclose(draws.std(axis=1), eap["se"], rtol=0.08)


def test_bootstrap_and_multiple_starts() -> None:
    """Replicates are fitted one by one: their sub-pattern tables differ (DESIGN.md §40.6)."""
    res, data = _fit(), _data("frank", True)
    for kind in ("nonparametric", "parametric"):
        boot = res.bootstrap(data, n_replicates=40, key=jax.random.key(7), kind=kind)
        assert boot.n_converged == 40
        table = boot.parameters.set_index("parameter")
        deltas = table.loc[["latent.delta_t1", "latent.delta_t2"]]
        ratio = (deltas["boot_se"] / deltas["se"]).to_numpy(dtype=float)
        assert np.all((ratio > 0.6) & (ratio < 1.6))
        assert np.all(
            np.abs(deltas["bias"].to_numpy(dtype=float)) < deltas["se"].to_numpy(dtype=float)
        )
    spec = Model.uniform(TwoPL(), items=ITEMS).with_copula(testlets=TESTLETS, copula=Frank())
    several = fit(
        spec, data, n_starts=3, key=jax.random.key(0), method=BAEM(tol=1e-9, max_iter=2000)
    )
    np.testing.assert_allclose(several.loglik, res.loglik, rtol=1e-9)


def _fixed_delta_fit(value: float, param: str = "delta_t2") -> tuple[FitResult, pd.DataFrame]:
    """The model with one dependence parameter fixed at ``value``."""
    data = _data("frank", True)
    spec = Model.uniform(TwoPL(), items=ITEMS).with_copula(testlets=TESTLETS, copula=Frank())
    table = spec.parameter_table(data)
    row = table["param"] == param
    table.loc[row, ["value", "free", "free_id"]] = [value, False, -1]
    free = table["free"].to_numpy()
    table.loc[free, "free_id"] = np.arange(int(free.sum()))
    return fit(spec, data, table=table, method=BAEM(tol=1e-10, max_iter=3000)), table


def test_profile_interval_endpoints_drop_the_likelihood_by_the_chi_square_quantile() -> None:
    res, data = _fit(), _data("frank", True)
    interval = res.profile_ci(data, params=["latent.delta_t2"])
    assert not bool(interval["lower_at_bound"].iloc[0])
    for end in ("lower", "upper"):
        restricted, _ = _fixed_delta_fit(float(interval[end].iloc[0]))
        np.testing.assert_allclose(2 * (res.loglik - restricted.loglik), 3.841459, atol=5e-3)
    wald = res.wald({"latent.delta_t1": 1.0, "latent.delta_t2": -1.0})
    copulas = res.copulas
    assert copulas is not None and res.vcov is not None
    names = res.free_parameter_names
    i, j = names.index("latent.delta_t1"), names.index("latent.delta_t2")
    variance = res.vcov[i, i] + res.vcov[j, j] - 2 * res.vcov[i, j]
    difference = float(copulas["delta"].iloc[0] - copulas["delta"].iloc[1])
    np.testing.assert_allclose(wald["W"].iloc[0], difference**2 / variance, rtol=1e-8)


def test_lagrange_test_of_releasing_a_dependence_parameter() -> None:
    r"""Score statistic :math:`g^\top I^{-1}g` of the full model at the restricted estimate."""
    restricted, _ = _fixed_delta_fit(1e-3)
    data = _data("frank", True)
    got = restricted.lagrange(data, ["latent.delta_t2"])
    spec = Model.uniform(TwoPL(), items=ITEMS).with_copula(testlets=TESTLETS, copula=Frank())
    prep = prepare(spec, data, group=None, item_names=None, table=None)
    comp = compile_problem(spec, prep.y, prep.group, prep.table, Quadrature())
    full_table = prep.table
    estimates = restricted.parameters.set_index(["item", "param"])["estimate"]
    eta = np.zeros(len(comp.eta0))
    for (item, param), fid in zip(
        zip(full_table["item"], full_table["param"], strict=True),
        full_table["free_id"],
        strict=True,
    ):
        if fid >= 0:
            eta[fid] = float(estimates.loc[(item, param)])
    point = jnp.asarray(eta)
    gradient = np.asarray(jax.grad(lambda e: _core.marginal_loglik(comp.problem, e))(point))
    information = -np.asarray(jax.hessian(lambda e: _core.marginal_loglik(comp.problem, e))(point))
    want = float(gradient @ np.linalg.solve(information, gradient))
    np.testing.assert_allclose(got["X2"].iloc[0], want, rtol=1e-4)
    assert got["df"].iloc[0] == 1 and got["p"].iloc[0] < 0.01


def _pair_x2(res: FitResult, data: pd.DataFrame) -> dict[tuple[str, str], float]:
    pairs = res.local_dependence(data).pairs
    values = pairs["x2"].to_numpy(dtype=float)
    keys = zip(pairs["item_i"], pairs["item_j"], strict=True)
    return {(str(a), str(b)): float(v) for (a, b), v in zip(keys, values, strict=True)}


def test_local_dependence_uses_the_testlet_tables() -> None:
    """LD X2 of every pair against expected tables from the enumeration of all patterns."""
    res, data = _fit(), _data("frank", True)
    got = _pair_x2(res, data)
    theta = np.asarray(Quadrature().grid(1))[:, 0]
    weights = np.exp(-0.5 * theta**2)
    weights /= weights.sum()
    patterns = np.array(list(itertools.product((0.0, 1.0), repeat=8)))
    mass = _likelihood(res, patterns, theta) @ weights  # (256,)
    y = data.to_numpy()
    for i, j in [(0, 1), (0, 2), (1, 2), (4, 5), (0, 3), (2, 4), (6, 7)]:
        expected = np.array(
            [
                [mass[(patterns[:, i] == a) & (patterns[:, j] == b)].sum() for b in (0, 1)]
                for a in (0, 1)
            ]
        )
        both = ~np.isnan(y[:, i]) & ~np.isnan(y[:, j])
        observed = np.array(
            [[np.sum((y[both, i] == a) & (y[both, j] == b)) for b in (0, 1)] for a in (0, 1)]
        )
        x2 = np.sum((observed - both.sum() * expected) ** 2 / (both.sum() * expected))
        np.testing.assert_allclose(got[(ITEMS[i], ITEMS[j])], float(x2), rtol=1e-8)
    # The copulas absorb dependence that an independence model leaves in the testlets.
    independent = fit(Model.uniform(TwoPL(), items=ITEMS), data)
    plain = _pair_x2(independent, data)
    inside = [("q0", "q1"), ("q0", "q2"), ("q1", "q2"), ("q4", "q5")]
    assert sum(got[pair] for pair in inside) < sum(plain[pair] for pair in inside)


def test_s_x2_expected_proportions_match_the_enumeration() -> None:
    """E[s, k] = P(Y_j = k | S = s) from all 2^8 patterns; then the statistic itself."""
    from flexpyirt import _itemfit

    res = _fit()
    complete = _data("frank")  # S-X2 needs complete responses; parameters from the other fit
    theta = np.asarray(Quadrature().grid(1))[:, 0]
    weights = np.exp(-0.5 * theta**2)
    weights /= weights.sum()
    patterns = np.array(list(itertools.product((0.0, 1.0), repeat=8)))
    mass = _likelihood(res, patterns, theta) @ weights
    sums = patterns.sum(axis=1).astype(int)
    table = res.item_fit(complete).set_index("item")
    y = complete.to_numpy().astype(int)
    observed = _itemfit.observed_tables(y, [2] * 8)
    for j in range(8):
        expected = np.full((7, 2), np.nan)
        for s in range(1, 8):
            total = mass[sums == s].sum()
            for k in (0, 1):
                cell = mass[(sums == s) & (patterns[:, j] == k)].sum()
                expected[s - 1, k] = cell / total if cell > 0 else np.nan
        n_s = observed[j].sum(axis=1)
        o, e = _itemfit.collapse_cells(observed[j], expected * n_s[:, None], 1.0)
        kept = ~np.isnan(e)
        want = float(np.sum(((o - e) ** 2 / np.where(kept, e, 1.0))[kept]))
        np.testing.assert_allclose(float(table["s_x2"].iloc[j]), want, rtol=1e-8)
    assert np.all(table["df"].to_numpy() > 0)
    # Items in a testlet lose one more degree of freedom (their dependence parameter).
    assert int(table["df"].iloc[3]) == int(table["df"].iloc[0]) + 1


def test_person_fit_and_residual_item_fit() -> None:
    """l_z and l_z* from the enumeration of the answered items' patterns; item infit / outfit."""
    res, rows = _fit(), _rows().iloc[:12]
    values = rows.to_numpy()
    step = 1e-5
    for method in ("ML", "MAP"):
        table = res.person_fit(rows, method=method, statistics=("lz", "lz_star"))
        for i in range(len(rows)):
            theta = float(table["theta"].iloc[i])
            if not np.isfinite(theta):
                assert np.isnan(table["lz"].iloc[i])
                continue
            answered = [j for j in range(8) if not np.isnan(values[i, j])]
            patterns = np.full((2 ** len(answered), 8), np.nan)
            patterns[:, answered] = np.array(
                list(itertools.product((0.0, 1.0), repeat=len(answered)))
            )
            at = np.array([theta])
            prob = _likelihood(res, patterns, at)[:, 0]
            slope = (
                _likelihood(res, patterns, at + step)[:, 0]
                - _likelihood(res, patterns, at - step)[:, 0]
            ) / (2 * step)
            observed = float(np.log(_likelihood(res, values[i : i + 1], at)[0, 0]))
            mean = float(np.sum(prob * np.log(prob)))
            variance = float(np.sum(prob * np.log(prob) ** 2) - mean**2)
            np.testing.assert_allclose(
                table["lz"].iloc[i], (observed - mean) / np.sqrt(variance), rtol=1e-7
            )
            covariance = float(np.sum(slope * np.log(prob)))
            information = float(np.sum(slope**2 / prob))
            c = covariance / information
            r0 = 0.0 if method == "ML" else -theta
            tau2 = variance - 2 * c * covariance + c**2 * information
            np.testing.assert_allclose(
                table["lz_star"].iloc[i], (observed - mean + c * r0) / np.sqrt(tau2), rtol=1e-5
            )
    data = _data("frank", True)
    item_table = res.item_fit(data, statistics=("infit", "outfit")).set_index("item")
    theta_hat = res.score(data)["theta"].to_numpy()
    items = res.items.set_index("item")
    y = data.to_numpy()
    for j, name in enumerate(ITEMS):
        p = 1 / (1 + np.exp(-(float(items["a"].iloc[j]) * theta_hat + float(items["d"].iloc[j]))))
        answered_j = ~np.isnan(y[:, j])
        residual2 = (y[answered_j, j] - p[answered_j]) ** 2
        spread = p[answered_j] * (1 - p[answered_j])
        np.testing.assert_allclose(
            float(item_table["outfit"].iloc[j]), np.mean(residual2 / spread), rtol=1e-8
        )
        np.testing.assert_allclose(
            float(item_table["infit"].iloc[j]), residual2.sum() / spread.sum(), rtol=1e-8
        )
        assert name in item_table.index
    persons = res.person_fit(data)
    assert np.isfinite(persons["lz"]).mean() > 0.95
    assert abs(float(persons["lz"].mean())) < 0.5


def test_m2_margins_and_covariance_match_the_enumeration() -> None:
    """The mean and covariance of the M2 margins from all 2^8 patterns; then the statistic."""
    from flexpyirt import _m2

    res = _fit()
    data = _data("frank")
    spec = Model.uniform(TwoPL(), items=ITEMS).with_copula(testlets=TESTLETS, copula=Frank())
    y = data.to_numpy().astype(int)
    prep = prepare(spec, data, group=None, item_names=None, table=None)
    comp = compile_problem(spec, prep.y, prep.group, res.parameters, Quadrature())
    prob, eta = comp.problem, jnp.asarray(res._eta)

    theta = np.asarray(Quadrature().grid(1))[:, 0]
    weights = np.exp(-0.5 * theta**2)
    weights /= weights.sum()
    patterns = np.array(list(itertools.product((0.0, 1.0), repeat=8)))
    mass = _likelihood(res, patterns, theta) @ weights
    ii, jj = _m2._pairs(8)
    statistics = np.column_stack([patterns, patterns[:, ii] * patterns[:, jj]])  # (256, 36)
    mean = mass @ statistics
    covariance = (statistics * mass[:, None]).T @ statistics - np.outer(mean, mean)

    margins = np.asarray(_m2.model_margins(prob, eta))
    np.testing.assert_allclose(margins, mean, atol=1e-12)
    m1, m2 = (np.asarray(a, dtype=float) for a in _m2.conditional_moments(prob, eta))
    w = np.exp(np.asarray(_core._latent_log_weights(prob, eta))[0])
    tables = _core._copula_cell_tables(prob, eta, _core._item_log_probs(prob, eta))
    testlets = [
        (np.asarray(block.member_columns), np.asarray(tab[0], dtype=float))
        for block, tab in zip(prob.copulas, tables, strict=True)
    ]
    plain = _m2._xi(m1, m2, w, margins)
    xi = _m2._xi_with_testlets(plain, m1, m2, w, margins, testlets)
    np.testing.assert_allclose(xi, covariance, atol=1e-12)
    assert np.max(np.abs(plain - covariance)) > 1e-3  # local independence is not enough

    result = res.m2(data)
    jacobian = np.asarray(jax.jacfwd(lambda e: _m2.model_margins(prob, e))(eta))
    complement = np.linalg.svd(jacobian, full_matrices=True)[0][:, jacobian.shape[1] :]
    residual = np.concatenate([y.mean(axis=0), (y[:, ii] * y[:, jj]).mean(axis=0)]) - mean
    projected = complement.T @ residual
    want = len(y) * projected @ np.linalg.solve(complement.T @ covariance @ complement, projected)
    np.testing.assert_allclose(result["m2"].to_numpy(dtype=float)[0], want, rtol=1e-8)
    assert int(result["df"].to_numpy()[0]) == 36 - res.n_params


def test_score_distribution_equating_and_classification() -> None:
    """Score distributions use the testlet blocks: against the enumeration of all patterns."""
    from flexpyirt import classification_accuracy, irt_equate, scale_table, score_distribution

    res = _fit()
    theta = np.asarray(Quadrature().grid(1))[:, 0]
    weights = np.exp(-0.5 * theta**2)
    weights /= weights.sum()
    patterns = np.array(list(itertools.product((0.0, 1.0), repeat=8)))
    conditional = _likelihood(res, patterns, theta)  # (256, Q)
    sums = patterns.sum(axis=1).astype(int)
    mass = np.array([(conditional[sums == s] @ weights).sum() for s in range(9)])

    distribution = score_distribution(res)
    np.testing.assert_allclose(distribution["probability"], mass, rtol=1e-10)
    # A sub-form with one item of a testlet and both of the other: the margin keeps the copula.
    subset = ["q0", "q3", "q4", "q5", "q7"]
    columns = [ITEMS.index(name) for name in subset]
    sub_patterns = np.full((2**5, 8), np.nan)
    sub_patterns[:, columns] = np.array(list(itertools.product((0.0, 1.0), repeat=5)))
    sub_mass = _likelihood(res, sub_patterns, theta) @ weights
    sub_sums = np.nansum(sub_patterns, axis=1).astype(int)
    want = np.array([sub_mass[sub_sums == s].sum() for s in range(6)])
    np.testing.assert_allclose(
        score_distribution(res, items=subset)["probability"], want, rtol=1e-10
    )

    table = scale_table(res, slope=10.0, intercept=50.0, method="EAPsum")
    eap_table = summed_score_table(res)
    np.testing.assert_allclose(table["scale_score"], 10.0 * eap_table["theta"] + 50.0, rtol=1e-10)
    for method in ("true_score", "observed_score"):
        equated = irt_equate(res, res, method=method)
        scores = equated.table
        inside = scores["score"].between(1, 7)
        np.testing.assert_allclose(
            scores.loc[inside, "equated"], scores.loc[inside, "score"], atol=1e-6
        )
    with pytest.raises(SpecificationError, match="testlet copulas"):
        irt_equate(res, res, method="observed_score", se=True)

    # Lee (2010): P(summed score at or above the cut | theta) from the enumeration.
    lee = classification_accuracy(res, cut_scores=[4], method="lee", scale="summed_score")
    at_or_above = conditional[sums >= 4].sum(axis=0)  # (Q,)
    true_above = lee.conditional["true_category"].to_numpy() == 1
    accuracy = np.where(true_above, at_or_above, 1 - at_or_above)
    np.testing.assert_allclose(lee.conditional["accuracy"], accuracy, rtol=1e-9)
    np.testing.assert_allclose(lee.summary["accuracy"].iloc[0], accuracy @ weights, rtol=1e-9)
    rudner = classification_accuracy(res, cut_scores=[0.0], method="rudner", scale="theta")
    information = test_information(res, theta)["information"].to_numpy()
    np.testing.assert_allclose(rudner.conditional["se"], 1 / np.sqrt(information), rtol=1e-10)


def test_pattern_scores_and_robust_standard_errors() -> None:
    """The chunked per-pattern scores sum to the gradient; sandwich and cross-product SEs."""
    from flexpyirt import _robust_se

    res, data = _fit(), _data("frank", True)
    spec = Model.uniform(TwoPL(), items=ITEMS).with_copula(testlets=TESTLETS, copula=Frank())
    prep = prepare(spec, data, group=None, item_names=None, table=None)
    comp = compile_problem(spec, prep.y, prep.group, prep.table, Quadrature())
    eta = jnp.asarray(comp.eta0)
    gradient = jax.grad(lambda e: _core.marginal_loglik(comp.problem, e))(eta)
    np.testing.assert_allclose(_robust_se.score_sum(comp.problem, eta), gradient, rtol=1e-9)
    # Row by row: the outer product of the scores of the single-row problems.
    few = data.iloc[:40]
    prep_few = prepare(spec, few, group=None, item_names=None, table=None)
    small = compile_problem(spec, prep_few.y, prep_few.group, prep_few.table, Quadrature())
    want = np.zeros((eta.shape[0], eta.shape[0]))
    for i in range(len(few)):
        single = compile_problem(
            spec, prep_few.y[[i]], prep_few.group[[i]], prep_few.table, Quadrature()
        ).problem
        score = np.asarray(jax.grad(lambda e, p=single: _core.marginal_loglik(p, e))(eta))
        want += np.outer(score, score)
    np.testing.assert_allclose(
        _robust_se.score_cross_product(small.problem, eta), want, rtol=1e-8, atol=1e-10
    )
    method = BAEM(tol=1e-9, max_iter=2000)
    oakes = res.parameters["se"].to_numpy(dtype=float)
    for kind in ("sandwich", "crossprod"):
        robust = fit(spec, data, method=method, se=kind)
        ratio = robust.parameters["se"].to_numpy(dtype=float) / oakes
        free = res.parameters["free"].to_numpy(dtype=bool)
        assert np.all((ratio[free] > 0.7) & (ratio[free] < 1.4))


def test_dif_parallel_analysis_and_empirical_curves() -> None:
    """Features that refit or simulate the model go through the copula-aware paths."""
    from flexpyirt import Normal, empirical_item_curve, model_parallel_analysis
    from tests.test_copula_fit import _two_groups

    data, group = _two_groups()
    method = BAEM(tol=1e-8, max_iter=3000)
    grouped = Model.uniform(TwoPL(), items=ITEMS).with_groups(a=Normal.standard(), b=Normal.free())
    anchored = fit(
        grouped.equal_across_groups(items=ITEMS).with_copula(testlets=TESTLETS),
        data,
        group=group,
        method=method,
    )
    table = anchored.dif(data, group=group, items=["q0"], scheme="drop")
    released = fit(
        grouped.equal_across_groups(items=ITEMS[1:]).with_copula(testlets=TESTLETS),
        data,
        group=group,
        method=method,
    )
    np.testing.assert_allclose(
        table["x2"].to_numpy(dtype=float)[0], 2 * (released.loglik - anchored.loglik), rtol=1e-4
    )

    res, complete = _fit(), _data("frank")
    analysis = model_parallel_analysis(res, complete, key=jax.random.key(5), n_replications=20)
    assert 0.0 <= float(analysis.p_value) <= 1.0
    curve = empirical_item_curve(res, complete, items=["q0"], n_bins=5)
    endorsed = curve[curve["category"] == 1]
    assert np.all(np.diff(endorsed["observed"].to_numpy(dtype=float)) > 0)
    assert np.max(np.abs(endorsed["observed"] - endorsed["expected"])) < 0.12


def test_weighted_and_cluster_sandwich() -> None:
    """Unit weights and one-row clusters reduce to the plain sandwich (DESIGN.md §17.6, §40.5)."""
    data = _data("frank", True)
    spec = Model.uniform(TwoPL(), items=ITEMS).with_copula(testlets=TESTLETS, copula=Frank())
    method = BAEM(tol=1e-9, max_iter=2000)
    plain = fit(spec, data, method=method, se="sandwich")
    n = len(data)
    free = plain.parameters["free"].to_numpy(dtype=bool)
    reference = plain.parameters["se"].to_numpy(dtype=float)[free]
    for weights in (np.ones(n), np.full(n, 2.0)):
        weighted = fit(spec, data, method=method, se="sandwich", weights=weights)
        np.testing.assert_allclose(
            weighted.parameters["se"].to_numpy(dtype=float)[free], reference, rtol=1e-6
        )
    alone = fit(spec, data, method=method, se="sandwich", cluster=np.arange(n))
    np.testing.assert_allclose(
        alone.parameters["se"].to_numpy(dtype=float)[free],
        reference * np.sqrt(n / (n - 1)),
        rtol=1e-6,
    )
    # Real clusters: positive standard errors of the same order.
    clustered = fit(spec, data, method=method, se="sandwich", cluster=np.arange(n) // 10)
    ratio = clustered.parameters["se"].to_numpy(dtype=float)[free] / reference
    assert np.all((ratio > 0.5) & (ratio < 2.0))
