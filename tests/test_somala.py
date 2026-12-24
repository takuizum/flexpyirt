"""V97: stochastic optimisation by MALA with minibatches (DESIGN.md §46).

mirt has neither MALA nor minibatches, so the estimates are compared, not the algorithm: with
BA-EM on product grids, with an exact factorization into unidimensional fits, and with the
existing mirt references of V74c and V78c. The MALA kernel is checked on its own (against the
formulas and against the posterior on a grid) and as the sampler of MH-RM.
"""

from __future__ import annotations

import itertools
import json
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy.stats import multivariate_normal

from flexpyirt import (
    BAEM,
    GRM,
    MHRM,
    SOMALA,
    FitResult,
    Model,
    TwoPL,
    _mhrm,
    _somala,
    compare_fits,
    fit,
)
from flexpyirt._compile import prepare
from flexpyirt.errors import ConvergenceWarning, FlexpyirtWarning, SpecificationError
from tests.test_mhrm import (
    REFERENCE,
    _align,
    _confirmatory,
    _mirt_order,
    _polytomous_data,
    _reference_data,
    _static,
    _two_factor_data,
    _two_group_data,
    _two_group_model,
    _v74,
    _v74_model,
)

# Short runs for the quick tests: they check the plumbing, not the accuracy.
QUICK = SOMALA(
    n_burn_in=5,
    max_epochs=20,
    window=5,
    n_consecutive=3,
    n_average=10,
    n_se_cycles=10,
    stopping="relative",
    tol=10.0,
    loglik="quadrature",
)


def _mala_static(model: Model, data: pd.DataFrame, n_steps: int = 1) -> tuple[Any, np.ndarray]:
    st, eta = _static(model, data)
    return replace(st, sampler="mala", n_mh_steps=n_steps), eta


# ---- settings and specification (V96f) --------------------------------------------------------


def test_tol_without_stopping_warns() -> None:
    """The unit of ``tol`` changed with the default rule (DESIGN §46.7)."""
    with pytest.warns(FlexpyirtWarning, match=r"default 0\.5\).*stopping='absolute'") as record:
        method = SOMALA(tol=0.05)
    assert (method.stopping, method.tol, method.n_average) == ("relative", 0.05, 500)
    assert record[0].filename == __file__  # points at the caller
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert SOMALA().stopping == "relative"
        chosen = SOMALA(stopping="relative", tol=0.3)
        SOMALA(stopping="absolute", tol=0.05)
        assert replace(chosen, loglik=None).tol == 0.3  # as bootstrap() does


def test_settings_are_validated() -> None:
    s = SOMALA()
    assert (s.batch_size, s.window, s.n_average, s.gain) == (None, 50, 500, (1.0, 0.51))
    assert s.target_acceptance == 0.574
    assert (s.stopping, s.tol, s.n_consecutive) == ("relative", 0.5, 1)
    absolute = SOMALA(stopping="absolute")  # the rule of the paper
    assert (absolute.tol, absolute.n_consecutive, absolute.n_average) == (0.05, 10, 500)
    assert SOMALA(stopping="absolute", window=20, n_consecutive=3).n_average == 60
    assert SOMALA(window=20, n_consecutive=3).n_average == 500
    with pytest.raises(SpecificationError, match="stopping"):
        SOMALA(stopping="paper")  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="n_average >= 2"):
        SOMALA(n_average=1)
    with pytest.raises(SpecificationError, match="tol"):
        SOMALA(tol=0.0)
    with pytest.raises(SpecificationError, match="window"):
        SOMALA(stopping="absolute", window=0)
    with pytest.raises(SpecificationError, match="batch_size"):
        SOMALA(batch_size=0)
    with pytest.raises(SpecificationError, match="gain"):
        SOMALA(gain=(1.0, 0.5))
    with pytest.raises(SpecificationError, match="step_size"):
        SOMALA(step_size=0.0)
    with pytest.raises(SpecificationError, match="target_acceptance"):
        SOMALA(target_acceptance=1.0)
    # The sampler option of MH-RM and its acceptance default.
    assert MHRM().sampler == "random_walk"
    assert MHRM().target_acceptance == 0.3
    assert MHRM(sampler="mala").target_acceptance == 0.574
    assert MHRM(sampler="mala", target_acceptance=0.4).target_acceptance == 0.4
    assert MHRM() == MHRM(target_acceptance=0.3)
    with pytest.raises(SpecificationError, match="sampler"):
        MHRM(sampler="hmc")  # type: ignore[arg-type]


def test_unsupported_options_raise() -> None:
    data = _two_factor_data().iloc[:300]
    items = list(data.columns)
    model = _confirmatory(items)
    key = jax.random.key(0)
    with pytest.raises(SpecificationError, match="PRNG key"):
        fit(model, data, method=QUICK)
    with pytest.raises(SpecificationError, match="SOMALA is for"):
        fit(Model.uniform(TwoPL(), items=items), data, method=QUICK, key=key)
    with pytest.raises(SpecificationError, match="se="):
        fit(model, data, method=QUICK, key=key, se="hessian")
    with pytest.raises(SpecificationError, match="batch_size"):
        fit(model, data, method=replace(QUICK, batch_size=301), key=key)


@pytest.mark.slow
def test_track_params_keeps_the_iterate_of_every_epoch() -> None:
    data = _two_factor_data().iloc[:300]
    model = _confirmatory(list(data.columns))
    key = jax.random.key(3)
    method = replace(QUICK, loglik=None)
    plain = fit(model, data, method=method, key=key, se=None)
    traced = fit(model, data, method=method, key=key, se=None, track="params")
    assert plain.trace is None
    trace = traced.trace
    assert trace is not None
    assert list(trace["iter"]) == list(traced.history["iter"])
    free = traced.parameters[traced.parameters["free"]].drop_duplicates("free_id")
    assert trace.shape == (traced.n_iter, 1 + len(free))
    # The reported estimate is the Polyak-Ruppert average of the last epochs, not the last row.
    values = trace.iloc[:, 1:].to_numpy(dtype=float)
    steps = np.abs(np.diff(values, axis=0)).max(axis=1)
    np.testing.assert_allclose(steps, traced.history["max_change"].to_numpy()[1:])
    assert np.isfinite(values).all()
    pd.testing.assert_frame_equal(plain.parameters, traced.parameters)
    pd.testing.assert_frame_equal(plain.history, traced.history)


# ---- the MALA kernel (V96a) -------------------------------------------------------------------


@pytest.mark.slow
def test_one_mala_step_follows_the_formulas() -> None:
    """One step against the proposal and the acceptance ratio written with scipy densities."""
    data = _polytomous_data("GRM").iloc[:40].copy()
    data.iloc[::5, 1] = np.nan
    items = list(data.columns)
    model = Model.uniform(GRM(4), items=items).with_factors({"F1": items[:5], "F2": items[3:]})
    st, eta0 = _mala_static(model, data)
    eta = jnp.asarray(eta0)
    rng = np.random.default_rng(0)
    theta = jnp.asarray(rng.standard_normal((40, 2)))
    h = 0.3
    key = jax.random.key(11)
    out, rate, step = _mhrm._mala(st, key, theta, eta, jnp.asarray(h), jnp.asarray(False), 0.5, 1)
    assert float(step) == h

    def logjoint(th: jax.Array) -> jax.Array:
        return _mhrm._person_logjoint(st, th, eta)

    grad = jax.jacfwd(lambda th: jnp.sum(logjoint(th)))
    k_prop, k_acc = jax.random.split(jax.random.fold_in(key, 0))
    z = np.asarray(jax.random.normal(k_prop, theta.shape, dtype=theta.dtype))
    u = np.asarray(jax.random.uniform(k_acc, (40,), dtype=theta.dtype))
    th = np.asarray(theta)
    drift = th + h * np.asarray(grad(theta))
    cand = drift + np.sqrt(2 * h) * z
    back = cand + h * np.asarray(grad(jnp.asarray(cand)))
    cov = 2 * h * np.eye(2)
    log_alpha = (
        np.asarray(logjoint(jnp.asarray(cand)))
        - np.asarray(logjoint(theta))
        + np.array([multivariate_normal.logpdf(th[i], back[i], cov) for i in range(40)])
        - np.array([multivariate_normal.logpdf(cand[i], drift[i], cov) for i in range(40)])
    )
    accept = np.log(u) < log_alpha
    assert 0 < accept.sum() < 40
    np.testing.assert_allclose(out, np.where(accept[:, None], cand, th), atol=1e-12)
    assert float(rate) == pytest.approx(accept.mean())
    # A vanishing step size is always accepted.
    _, rate0, _ = _mhrm._mala(st, key, theta, eta, jnp.asarray(1e-8), jnp.asarray(False), 0.5, 1)
    assert float(rate0) == 1.0


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["2PL", "GRM"])
def test_mala_draws_have_the_posterior_moments_of_the_grid(kind: str) -> None:
    """At fixed parameters the chains' means and SDs are the EAP scores and their SEs."""
    if kind == "2PL":
        data = _two_factor_data().iloc[:300]
        model = _confirmatory(list(data.columns))
    else:
        data = _polytomous_data("GRM").iloc[:300]
        items = list(data.columns)
        model = Model.uniform(GRM(4), items=items).with_factors({"F1": items[:5], "F2": items[3:]})
    em = fit(model, data, method=BAEM(tol=1e-7), se=None)
    scores = em.score(data).to_numpy()
    st, _ = _mala_static(model, data)
    eta = jnp.asarray(em._eta)
    theta = jnp.zeros((300, 2))
    yes, no = jnp.asarray(True), jnp.asarray(False)
    theta, _, h = _mhrm._warmup(
        st, jax.random.key(0), theta, eta, jnp.asarray(0.1), yes, target=0.574, n_steps=200
    )

    @jax.jit
    def run(key: jax.Array, start: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        def body(th: jax.Array, k: jax.Array) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
            th, rate, _ = _mhrm._mala(st, k, th, eta, h, no, 0.0, 1)
            return th, (th, rate)

        _, (draws, rates) = jax.lax.scan(body, start, jax.random.split(key, 20000))
        return draws.mean(axis=0), draws.std(axis=0), rates.mean()

    mean, sd, rate = run(jax.random.key(1), theta)
    # 2026-12-14 (20,000 steps, tuned h 0.36 for the 2PL): largest |mean - EAP| 0.021, SD within
    # 3.1% of the posterior SD (the random walk of §42 with the same draws: 0.043 and 5.6%).
    assert 0.45 < float(rate) < 0.70
    np.testing.assert_allclose(mean, scores[:, :2], atol=0.05)
    np.testing.assert_allclose(sd, scores[:, 2:4], rtol=0.07)


# ---- the epoch kernel (V96f) ------------------------------------------------------------------


@pytest.mark.slow
def test_batch_gradient_is_the_mean_of_the_person_scores() -> None:
    data = _polytomous_data("GRM").iloc[:120].copy()
    data.iloc[::7, 2] = np.nan
    items = list(data.columns)
    model = (
        Model.uniform(GRM(4), items=items)
        .with_factors({"F1": items[:5], "F2": items[3:]})
        .equal_across_items(items=items[:2], params=["a1"])
    )
    st, eta0 = _mala_static(model, data)
    rng = np.random.default_rng(1)
    eta = jnp.asarray(eta0 + 0.05 * rng.standard_normal(eta0.shape))
    theta = jnp.asarray(rng.standard_normal((120, 2)))
    value, grad = _somala.batch_gradient(st, theta, eta)
    scores = _mhrm.person_scores(st, theta, eta)
    np.testing.assert_allclose(grad, scores.mean(axis=0), atol=1e-10)
    assert float(value) == pytest.approx(float(jnp.mean(_mhrm._person_logjoint(st, theta, eta))))
    # The curvature is the complete-data information per person: its diagonal, and the whole
    # block of the latent distribution (here one correlation, so the block is its diagonal).
    _, _, neg_hess = _mhrm.complete_derivatives(st, theta, eta)
    np.testing.assert_allclose(
        _somala.curvature(st, theta, eta), np.diag(np.diag(neg_hess)) / 120, atol=1e-14
    )


@pytest.mark.slow
def test_an_epoch_is_its_updates_in_turn() -> None:
    """The kernel against the same draws and steps composed by hand (two batches of 60)."""
    data = _two_factor_data().iloc[:130]
    model = _confirmatory(list(data.columns))
    st, eta0 = _mala_static(model, data)
    rng = np.random.default_rng(2)
    eta = jnp.asarray(eta0)
    theta = jnp.asarray(rng.standard_normal((130, 2)))
    h, gain = jnp.asarray(0.2), jnp.asarray(0.7)
    precond = _somala.curvature(st, theta, eta)
    key = jax.random.key(5)
    no = jnp.asarray(False)
    out = _somala._epoch(st, key, theta, eta, h, gain, precond, no, batch_size=60, target=0.574)
    new, mean_eta, new_theta, new_h, new_precond, _, _, n_halved = out

    k_order, k_draw = jax.random.split(key)
    order = np.asarray(jax.random.permutation(k_order, 130))[:120].reshape(2, 60)
    keys = jax.random.split(k_draw, 2)
    par, th, iterates = eta, theta, []
    scale = _somala.scaled_direction(st, precond)
    for rows, k in zip(order, keys, strict=True):
        batch = replace(st, y=st.y[rows], group=st.group[rows])
        drawn, _, _ = _mhrm._mala(batch, k, th[rows], par, h, no, 0.574, 1)
        _, grad = _somala.batch_gradient(batch, drawn, par)
        target = par + (gain / 2) * jnp.clip(scale(grad), -1.0, 1.0)
        par = _somala.retract_correlations(st.latent, par, target)
        th = th.at[rows].set(drawn)
        iterates.append(par)
    np.testing.assert_allclose(new, par, atol=1e-12)
    np.testing.assert_allclose(mean_eta, jnp.mean(jnp.stack(iterates), axis=0), atol=1e-12)
    np.testing.assert_allclose(new_theta, th, atol=1e-12)
    # The persons left out of the epoch keep their draws; the step size is not tuned.
    left_out = np.setdiff1d(np.arange(130), order.ravel())
    assert left_out.size == 10
    np.testing.assert_array_equal(new_theta[left_out], theta[left_out])
    assert float(new_h) == 0.2
    assert int(n_halved) == 0
    last = replace(st, y=st.y[order[1]], group=st.group[order[1]])
    np.testing.assert_allclose(
        new_precond,
        precond + gain * (_somala.curvature(last, th[order[1]], par) - precond),
        atol=1e-12,
    )


def test_an_infeasible_step_is_halved() -> None:
    """A step that would leave the bounds is halved on the batch (DESIGN.md §46.6)."""
    data = _two_factor_data().iloc[:100]
    model = _confirmatory(list(data.columns))
    st, eta0 = _mala_static(model, data)
    eta = jnp.asarray(eta0)
    # A correlation bound just above the start: the clipped step (at most 1) overshoots it.
    upper = np.asarray(st.upper).copy()
    upper[-1] = float(eta[-1]) + 1e-3
    tight = replace(st, upper=jnp.asarray(upper))
    theta = jnp.asarray(np.random.default_rng(3).standard_normal((100, 2)))
    theta = theta.at[:, 1].set(theta[:, 0])  # perfectly correlated draws push the correlation up
    precond = 1e-2 * jnp.eye(eta.shape[0])
    out = _somala._epoch(
        tight,
        jax.random.key(0),
        theta,
        eta,
        jnp.asarray(1e-6),
        jnp.asarray(1.0),
        precond,
        jnp.asarray(False),
        batch_size=100,
        target=0.574,
    )
    assert int(out[7]) == 1
    assert float(out[0][-1]) <= upper[-1]


def test_batches_of_an_epoch() -> None:
    """The two ways of drawing the batches (DESIGN.md §46.5)."""
    key = jax.random.key(3)
    cut = np.asarray(_somala.draw_batches(key, 130, 60, "permutation"))
    np.testing.assert_array_equal(
        cut, np.asarray(jax.random.permutation(key, 130))[:120].reshape(2, 60)
    )
    assert np.unique(cut).size == 120  # nobody twice in an epoch
    fresh = np.asarray(_somala.draw_batches(key, 130, 60, "independent"))
    assert fresh.shape == (2, 60)
    for row, k in zip(fresh, jax.random.split(key, 2), strict=True):
        np.testing.assert_array_equal(row, np.asarray(jax.random.permutation(k, 130))[:60])
        assert np.unique(row).size == 60  # without replacement within a batch
    assert np.unique(fresh).size < 120  # persons shared between the batches
    # Every person is equally likely to be in a batch: n / N.
    counts = np.zeros(20)
    for seed in range(500):
        drawn = np.asarray(_somala.draw_batches(jax.random.key(seed), 20, 5, "independent"))
        assert drawn.shape == (4, 5)
        np.add.at(counts, drawn.ravel(), 1)
    np.testing.assert_allclose(counts / (500 * 4), 0.25, atol=0.03)
    with pytest.raises(SpecificationError, match="batch_sampling"):
        SOMALA(batch_sampling="bootstrap")  # type: ignore[arg-type]
    assert SOMALA().batch_sampling == "permutation"


@pytest.mark.slow
def test_independent_batches_fit() -> None:
    """A fit with batches drawn afresh: same estimates within Monte Carlo error; round trip."""
    data = _two_factor_data()
    model = _confirmatory(list(data.columns))
    settings = SOMALA(batch_size=250, loglik="quadrature")
    cut = fit(model, data, method=settings, key=jax.random.key(1))
    fresh = fit(
        model, data, method=replace(settings, batch_sampling="independent"), key=jax.random.key(1)
    )
    assert cut.converged and fresh.converged
    difference = fresh.parameters["estimate"] - cut.parameters["estimate"]
    assert float(np.max(np.abs(difference))) < 0.1
    assert abs(fresh.loglik - cut.loglik) < 1.0
    loaded = FitResult.from_json(fresh.to_json())
    assert loaded._method == replace(settings, batch_sampling="independent")
    assert json.loads(fresh.to_json())["method"]["batch_sampling"] == "independent"


def test_correlations_move_along_cholesky_rows() -> None:
    """The update of a free correlation matrix (DESIGN.md §46.6)."""
    rng = np.random.default_rng(0)
    items = [f"i{j}" for j in range(12)]
    data = pd.DataFrame(rng.integers(0, 2, (50, 12)), columns=items)
    blocks = {"A": items[:4], "B": items[4:8], "C": items[8:]}
    model = Model.uniform(TwoPL(), items=items).with_factors(blocks)
    st, eta0 = _static(model, data)
    lat = st.latent
    upper = np.triu_indices(3, 1)
    idx = np.asarray(lat.safe_index[0, lat.cor_idx[upper]])
    eta = jnp.asarray(eta0).at[idx].set(jnp.asarray([0.3, -0.2, 0.5]))
    direction = jnp.asarray([1.0, -2.0, 0.7])

    def matrix(values: Any) -> np.ndarray:
        out = np.eye(3)
        out[upper] = np.asarray(values)
        return out + out.T - np.eye(3)

    errors = []
    for scale in (1e-3, 1e-2, 3.0):
        target = eta.at[idx].add(scale * direction).at[0].add(0.1)
        moved = _somala.retract_correlations(lat, eta, target)
        # Only the correlations change, and the result is a correlation matrix whatever the step.
        np.testing.assert_array_equal(np.delete(moved, idx), np.delete(target, idx))
        assert np.linalg.eigvalsh(matrix(moved[idx])).min() > 0
        errors.append(float(jnp.max(jnp.abs(moved[idx] - target[idx]))))
    # First-order agreement with the plain step: the error is quadratic in the step.
    assert errors[0] < 1e-5 and errors[1] / errors[0] == pytest.approx(100.0, rel=0.1)
    # The formula, written out for the largest step.
    old, new = matrix(eta[idx]), matrix(eta[idx] + 3.0 * direction)
    chol = np.linalg.cholesky(old)
    inner = np.linalg.solve(chol, np.linalg.solve(chol, new - old).T).T
    star = chol + chol @ (np.tril(inner, -1) + 0.5 * np.diag(np.diag(inner)))
    star /= np.linalg.norm(star, axis=1, keepdims=True)
    np.testing.assert_allclose(moved[idx], (star @ star.T)[upper], atol=1e-12)
    # A group with a fixed correlation keeps the plain step.
    fixed = Model.uniform(TwoPL(), items=items).with_factors(blocks, correlated=False)
    st_fixed, eta_fixed = _static(fixed, data)
    target = jnp.asarray(eta_fixed) + 0.3
    np.testing.assert_array_equal(
        _somala.retract_correlations(st_fixed.latent, jnp.asarray(eta_fixed), target), target
    )


# ---- fits: plumbing ---------------------------------------------------------------------------


@pytest.mark.slow
def test_same_key_same_fit_and_round_trip() -> None:
    data = _two_factor_data().iloc[:300]
    model = _confirmatory(list(data.columns))
    method = replace(QUICK, batch_size=100)
    a = fit(model, data, method=method, key=jax.random.key(7))
    b = fit(model, data, method=method, key=jax.random.key(7))
    c = fit(model, data, method=method, key=jax.random.key(8))
    pd.testing.assert_frame_equal(a.parameters, b.parameters)
    assert not np.allclose(a.parameters["estimate"], c.parameters["estimate"])
    assert a.converged
    assert a.se_method == "louis"
    # Three adjacent pairs of windows of 5 epochs: 20 epochs after the burn-in.
    assert a.n_iter == len(a.history) == 5 + 20
    assert list(a.history["stage"]) == [1] * 5 + [2] * 20
    assert a.history["gain"].iloc[1] == pytest.approx(2.0**-0.51)
    # The step size keeps being tuned after the burn-in, with the decaying gain.
    assert a.history["step_size"].iloc[4:].nunique() > 1
    assert a.history["step_size"].iloc[:5].nunique() > 1
    assert "SOMALA converged after 25 epochs" in a.summary()
    loaded = FitResult.from_json(a.to_json())
    assert loaded._method == method
    pd.testing.assert_frame_equal(loaded.parameters, a.parameters)
    assert loaded.loglik == a.loglik
    payload = json.loads(a.to_json())
    assert payload["method"]["type"] == "SOMALA"
    assert payload["method"]["batch_size"] == 100
    assert payload["method"]["step_size"] is None
    assert payload["method"]["stopping"] == "relative"
    assert a.score(data.iloc[:5]).shape == (5, 4)
    # A fixed step size is used as given.
    fixed = fit(model, data, method=replace(QUICK, step_size=0.2), key=jax.random.key(7), se=None)
    assert (fixed.history["step_size"] == 0.2).all()
    assert json.loads(fixed.to_json())["method"]["step_size"] == 0.2


@pytest.mark.slow
def test_mhrm_sampler_round_trip_and_older_files() -> None:
    data = _two_factor_data().iloc[:300]
    model = _confirmatory(list(data.columns))
    method = MHRM(
        n_burn_in=20,
        n_sem_cycles=10,
        max_cycles=40,
        n_se_cycles=10,
        stopping="absolute",
        tol=0.5,
        sampler="mala",
    )
    res = fit(model, data, method=method, key=jax.random.key(7))
    payload = json.loads(res.to_json())
    assert payload["method"]["sampler"] == "mala"
    assert FitResult.from_json(res.to_json())._method == method
    assert res.history["acceptance"].iloc[-1] > 0.4
    # A file of schema 18 or older has no sampler or loglik keys (random walk, quadrature).
    payload["schema_version"] = 18
    del payload["model"]["latent_priors"]  # added in version 22
    for key in ("sampler", "loglik", "n_loglik_points", "stopping"):
        del payload["method"][key]
    old = FitResult.from_json(json.dumps(payload))
    assert old._method == replace(method, sampler="random_walk", target_acceptance=0.574)
    payload["method"] = json.loads(fit(model, data, method=QUICK, key=jax.random.key(1)).to_json())[
        "method"
    ]
    with pytest.raises(SpecificationError, match="schema version >= 19"):
        FitResult.from_json(json.dumps(payload))
    # A SOMALA file of schema 19 has no stopping key: the absolute rule was the only one.
    payload["schema_version"] = 19
    del payload["method"]["stopping"]
    old_somala = FitResult.from_json(json.dumps(payload))._method
    assert old_somala == replace(QUICK, stopping="absolute")


# ---- V96b: MH-RM with the MALA sampler against BA-EM ------------------------------------------


@pytest.mark.slow
def test_mhrm_with_mala_agrees_with_baem() -> None:
    data = _two_factor_data()
    model = _confirmatory(list(data.columns))
    em = fit(model, data, method=BAEM(tol=1e-7))
    mh = fit(model, data, method=MHRM(sampler="mala"), key=jax.random.key(0))
    assert mh.converged
    a = em.parameters[em.parameters["free"]]
    b = mh.parameters[mh.parameters["free"]]
    # Seeds 0-2 (2026-12-14): largest |difference| 0.022, 0.036, 0.033 (RMS 0.009-0.015); Louis
    # SEs within 1.4%, 2.8%, 3.0% of Oakes; the tolerances are V74a's.
    np.testing.assert_allclose(b["estimate"], a["estimate"], atol=0.06)
    np.testing.assert_allclose(b["se"], a["se"], rtol=0.04)
    assert mh.loglik <= em.loglik + 1e-6
    assert mh.loglik == pytest.approx(em.loglik, abs=0.5)
    assert mh.history["acceptance"].iloc[-50:].mean() == pytest.approx(0.574, abs=0.08)


# ---- V97n: the stopping rule ------------------------------------------------------------------


def test_complete_data_se_and_drift() -> None:
    """The unit of the rule is sqrt(diag(C^-1) / N); the drift compares the two halves."""
    data, model = _correlated_factors(150)
    st, _ = _mala_static(model, data)
    # A preconditioner of the form of `curvature`: a diagonal and the block of the latent part.
    latent = np.flatnonzero(np.asarray(_somala._latent_parameters(st)))
    assert latent.size == 28
    rng = np.random.default_rng(0)
    precond = np.diag(rng.uniform(0.05, 0.3, st.n_free))
    root = rng.standard_normal((latent.size, 2 * latent.size))
    precond[np.ix_(latent, latent)] = root @ root.T / (2 * latent.size)
    item = int(np.flatnonzero(~np.asarray(_somala._latent_parameters(st)))[0])
    precond[item, item] = 1e-5  # below the floor
    floored = precond.copy()
    floored[item, item] = _somala._MIN_CURVATURE
    expected = np.sqrt(np.diag(np.linalg.inv(floored)) / 150)
    np.testing.assert_allclose(_somala.complete_data_se(st, precond), expected, rtol=1e-10)
    # A latent block that is not positive definite falls back to the floored diagonal.
    broken = precond.copy()
    broken[latent, latent] = -1.0
    fallback = _somala.complete_data_se(st, broken)
    np.testing.assert_allclose(fallback[latent], np.sqrt(1 / (_somala._MIN_CURVATURE * 150)))

    iterates = np.arange(14.0).reshape(7, 2)  # rows 0-2 against rows 4-6
    np.testing.assert_allclose(
        _somala.relative_drift(iterates, np.array([1.0, 4.0])), [8.0, 2.0], atol=1e-14
    )


def _stop_epoch(n_persons: int, method: SOMALA) -> tuple[int, bool]:
    data = _two_factor_data().iloc[:n_persons]
    model = _confirmatory(list(data.columns))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        res = fit(model, data, method=method, key=jax.random.key(1), se=None)
    return res.n_iter, res.converged


def test_the_rule_stops_at_the_first_check_that_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    data = _two_factor_data().iloc[:300]
    model = _confirmatory(list(data.columns))
    checks: list[tuple[np.ndarray, float]] = []
    original = _somala.relative_drift

    def spy(iterates: np.ndarray, se: np.ndarray) -> np.ndarray:
        drift = original(iterates, se)
        checks.append((iterates, float(np.sqrt(np.mean(drift**2)))))
        return drift

    monkeypatch.setattr(_somala, "relative_drift", spy)
    method = SOMALA(
        n_burn_in=5,
        max_epochs=200,
        window=5,
        n_average=20,
        stopping="relative",
        tol=0.4,
        n_consecutive=2,
    )
    res = fit(model, data, method=method, key=jax.random.key(1), se=None, track="params")
    assert res.converged
    # Checked every window from n_average epochs after the burn-in on.
    assert res.n_iter == 5 + 20 + 5 * (len(checks) - 1)
    passed = [value < 0.4 for _, value in checks]
    assert passed[-2:] == [True, True]
    assert not any(x and y for x, y in itertools.pairwise(passed[:-1]))
    # One batch per epoch: the traced iterate is the mean of its epoch. The rule looks at the
    # epochs the estimate averages.
    assert res.trace is not None
    iterates = res.trace.drop(columns="iter").to_numpy()[-20:]
    np.testing.assert_allclose(checks[-1][0], iterates, rtol=1e-12)
    np.testing.assert_allclose(res._eta, iterates.mean(axis=0), rtol=1e-10)


@pytest.mark.slow
def test_the_relative_rule_does_not_depend_on_the_sample_size() -> None:
    """At N=200 the absolute rule cannot stop; the relative one does (V97n)."""
    absolute = SOMALA(stopping="absolute", max_epochs=600)
    assert _stop_epoch(200, absolute) == (650, False)
    assert _stop_epoch(200, SOMALA(max_epochs=600)) == (550, True)


def test_the_warning_says_what_is_missing() -> None:
    data = _two_factor_data().iloc[:200]
    model = _confirmatory(list(data.columns))
    short = SOMALA(
        n_burn_in=2, max_epochs=10, window=5, n_average=10, stopping="relative", tol=1e-6
    )
    with pytest.warns(ConvergenceWarning, match="drifted by .* standard errors"):
        fit(model, data, method=short, key=jax.random.key(0), se=None)
    with pytest.warns(ConvergenceWarning, match="never checked"):
        fit(model, data, method=replace(short, n_average=20), key=jax.random.key(0), se=None)
    with pytest.warns(ConvergenceWarning, match="adjacent windows"):
        paper = replace(short, stopping="absolute")
        fit(model, data, method=paper, key=jax.random.key(0), se=None)


# ---- V96c: SOMALA and D-SOMALA against BA-EM --------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("batch_size", [None, 500])
def test_confirmatory_2pl_agrees_with_baem(batch_size: int | None) -> None:
    data = _two_factor_data()
    model = _confirmatory(list(data.columns))
    em = fit(model, data, method=BAEM(tol=1e-7))
    res = fit(
        model,
        data,
        method=SOMALA(batch_size=batch_size, loglik="quadrature"),
        key=jax.random.key(0),
    )
    assert res.converged
    a = em.parameters[em.parameters["free"]]
    b = res.parameters[res.parameters["free"]]
    # Seeds 0-2 (2026-12-14). All persons: largest |difference| 0.024, 0.056, 0.046 (RMS in SE
    # units 0.09-0.17), SEs within 1.8%, 4.8%, 4.7% of Oakes, 250-300 epochs. Batches of 500:
    # 0.018, 0.032, 0.054 (0.07-0.14 SE), SEs within 1.8%, 3.2%, 4.8%, 250-700 epochs. Batches of
    # 250: 0.017, 0.019, 0.039.
    np.testing.assert_allclose(b["estimate"], a["estimate"], atol=0.06)
    z = (b["estimate"] - a["estimate"]) / a["se"]
    assert float(np.sqrt(np.mean(z**2))) < 0.3
    np.testing.assert_allclose(b["se"], a["se"], rtol=0.07)
    assert res.loglik <= em.loglik + 1e-6
    assert res.loglik == pytest.approx(em.loglik, abs=0.5)
    assert int(res.history["safeguard"].sum()) == 0


@pytest.mark.slow
@pytest.mark.parametrize("batch_size", [None, 500])
def test_confirmatory_grm_agrees_with_baem(batch_size: int | None) -> None:
    """Thresholds and cross-loadings: parameters on different scales share one gain."""
    data = _polytomous_data("GRM")
    items = list(data.columns)
    model = Model.uniform(GRM(4), items=items).with_factors({"F1": items[:5], "F2": items[3:]})
    em = fit(model, data, method=BAEM(tol=1e-7))
    res = fit(
        model,
        data,
        method=SOMALA(batch_size=batch_size, loglik="quadrature"),
        key=jax.random.key(0),
    )
    assert res.converged
    a = em.parameters[em.parameters["free"]]
    b = res.parameters[res.parameters["free"]]
    # Seeds 0-1 (2026-12-14). All persons: largest |difference| 0.025, 0.025 (0.12 SE RMS), SEs
    # within 2.2%. Batches of 500: 0.044, 0.034 (0.16-0.18 SE RMS), SEs within 4.4%.
    np.testing.assert_allclose(b["estimate"], a["estimate"], atol=0.07)
    z = (b["estimate"] - a["estimate"]) / a["se"]
    assert float(np.sqrt(np.mean(z**2))) < 0.3
    np.testing.assert_allclose(b["se"], a["se"], rtol=0.07)
    assert res.loglik == pytest.approx(em.loglik, abs=0.5)


# ---- V97l: the block of the latent distribution in the preconditioner (#313) -------------------


def _correlated_factors(n_persons: int) -> tuple[pd.DataFrame, Model]:
    """Eight factors with every correlation 0.6, six 2PL items each (simple structure)."""
    n_factors, per_factor, rho = 8, 6, 0.6
    rng = np.random.default_rng(97)
    sigma = np.full((n_factors, n_factors), rho) + (1 - rho) * np.eye(n_factors)
    theta = rng.multivariate_normal(np.zeros(n_factors), sigma, size=n_persons)
    slope = rng.uniform(1.0, 2.0, n_factors * per_factor)
    intercept = rng.normal(0.0, 1.0, n_factors * per_factor)
    factor = np.repeat(np.arange(n_factors), per_factor)
    prob = 1 / (1 + np.exp(-(slope * theta[:, factor] + intercept)))
    items = [f"i{j + 1}" for j in range(n_factors * per_factor)]
    data = pd.DataFrame((rng.random(prob.shape) < prob).astype(int), columns=items)
    model = Model.uniform(TwoPL(), items=items).with_factors(
        {f"F{k + 1}": [items[j] for j in np.flatnonzero(factor == k)] for k in range(n_factors)}
    )
    return data, model


@pytest.mark.slow
def test_the_latent_block_scales_a_step_as_a_whole() -> None:
    """The preconditioner keeps the block of the correlations; a step solves with it."""
    data, model = _correlated_factors(150)
    st, eta0 = _mala_static(model, data)
    rng = np.random.default_rng(4)
    eta = jnp.asarray(eta0)
    theta = jnp.asarray(rng.standard_normal((150, 8)))
    _, _, neg_hess = _mhrm.complete_derivatives(st, theta, eta)
    latent = np.asarray(_somala._latent_parameters(st))
    assert latent.sum() == 28  # the correlations of eight factors
    expected = np.diag(np.diag(neg_hess))
    expected[np.ix_(latent, latent)] = np.asarray(neg_hess)[np.ix_(latent, latent)]
    precond = _somala.curvature(st, theta, eta)
    np.testing.assert_allclose(precond, expected / 150, atol=1e-14)
    assert np.abs(expected[np.ix_(latent, latent)] - np.diag(np.diag(expected)[latent])).max() > 0

    grad = jnp.asarray(rng.standard_normal(eta.shape))
    floored = np.asarray(precond).copy()
    items = np.flatnonzero(~latent)
    floored[items, items] = np.maximum(floored[items, items], 1e-2)
    np.testing.assert_allclose(
        _somala.scaled_direction(st, precond)(grad), np.linalg.solve(floored, grad), rtol=1e-9
    )
    # A block that is not positive definite: every parameter is divided by its floored diagonal.
    first = np.flatnonzero(latent)[0]
    indefinite = precond.at[first, first].set(-1.0)
    np.testing.assert_allclose(
        _somala.scaled_direction(st, indefinite)(grad),
        grad / jnp.maximum(jnp.diag(indefinite), 1e-2),
        rtol=1e-12,
    )


@pytest.mark.slow
def test_correlations_of_many_factors_are_recovered() -> None:
    """Eight factors with correlation 0.6: the correlations reach their values in 300 epochs.

    With the diagonal of the correlations alone as the preconditioner they stayed short (#313).
    """
    data, model = _correlated_factors(2000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        res = fit(model, data, method=SOMALA(max_epochs=300), key=jax.random.key(1), se=None)
    table = res.parameters
    cor = table[table["param"].str.startswith("cor_")]["estimate"].to_numpy()
    assert cor.shape == (28,)
    # 2026-12-15, seed 1: mean 0.581, 0.520 to 0.659; with the diagonal alone mean 0.489,
    # 0.426 to 0.570.
    assert abs(float(cor.mean()) - 0.6) < 0.04
    assert float(cor.min()) > 0.48


# ---- V96d: exact factorization ----------------------------------------------------------------


def _linear_loadings(pattern: np.ndarray, phi: np.ndarray, rng: np.random.Generator) -> Any:
    """Loadings on ``pattern`` and the correlation matrix they imply."""
    lam = np.where(pattern, rng.uniform(0.35, 0.6, pattern.shape), 0.0)
    cor = lam @ phi @ lam.T
    np.fill_diagonal(cor, 1.0)
    return lam, cor


def test_the_linear_factor_model_recovers_its_loadings() -> None:
    """From an exact correlation matrix: cross-loadings, a general factor, fixed correlations."""
    rng = np.random.default_rng(1)
    home = np.repeat(np.arange(3), 6)
    crossed = np.eye(3, dtype=bool)[home]
    crossed[[0, 6, 12], [1, 2, 0]] = True
    general = np.column_stack([np.ones(18, dtype=bool), np.eye(3, dtype=bool)[home]])
    correlated = np.full((3, 3), 0.4) + 0.6 * np.eye(3)
    for pattern, phi, free in (
        (crossed, correlated, ~np.eye(3, dtype=bool)),
        (crossed, correlated, np.zeros((3, 3), dtype=bool)),  # correlations fixed at 0.4
        (general, np.eye(4), np.zeros((4, 4), dtype=bool)),
    ):
        lam, cor = _linear_loadings(pattern, phi, rng)
        start = phi if not free.any() else np.eye(3)
        fitted = _somala.linear_factor_model(cor, pattern, 0.4 * pattern, start, free)
        assert fitted is not None
        assert np.all(fitted[0][~pattern] == 0)
        np.testing.assert_allclose(fitted[0], lam, atol=0.02)
        np.testing.assert_allclose(fitted[1], phi, atol=0.02)


def test_the_linear_draws_follow_the_traits() -> None:
    """The draws are standardised, keep the keying and take missing responses."""
    rng = np.random.default_rng(3)
    trait = rng.multivariate_normal(np.zeros(2), [[1.0, 0.5], [0.5, 1.0]], size=2000)
    slope = np.repeat(np.eye(2), 8, axis=0) * 1.7
    slope[0, 1] = 1.0  # a cross-loading
    slope[2] *= -1  # reverse-keyed
    y = (rng.random((2000, 16)) < 1 / (1 + np.exp(-trait @ slope.T))).astype(int)
    names = [f"i{j + 1}" for j in range(16)]
    model = Model.uniform(TwoPL(), items=names).with_factors(
        {"A": names[:8], "B": [names[0], *names[8:]]}
    )
    data = pd.DataFrame(y, columns=names)
    table = prepare(model, data, group=None, item_names=None, table=None).table
    pattern, _ = _somala.loading_pattern(model, table)
    np.testing.assert_array_equal(pattern, slope != 0)
    key = jax.random.key(0)
    draws = _somala.linear_draws(y, model, table, key)
    assert draws is not None
    np.testing.assert_allclose(draws.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(draws.std(axis=0), 1.0, atol=1e-12)
    for k in range(2):
        assert np.corrcoef(draws[:, k], trait[:, k])[0, 1] > 0.6
    # Draws, unlike regression scores, have about the correlation of the traits.
    assert abs(np.corrcoef(draws.T)[0, 1] - 0.5) < 0.08
    # The person-by-person posteriors agree with the common one where nothing is missing.
    holes = y.copy()
    holes[0, :3] = -1
    some = _somala.linear_draws(holes, model, table, key)
    assert some is not None and np.all(np.isfinite(some))
    np.testing.assert_allclose(some[1:], draws[1:], atol=0.02)
    # Items without variance give no start.
    constant = y.copy()
    constant[:, 8:] = 1
    constant[:, 0] = 1
    degenerate = _somala.linear_draws(constant, model, table, key)
    assert degenerate is None or np.all(np.isfinite(degenerate))


@pytest.mark.slow
def test_the_linear_start_needs_a_confirmatory_model_and_no_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _two_factor_data().iloc[:300]
    model = _confirmatory(list(data.columns))
    table = prepare(model, data, group=None, item_names=None, table=None).table
    calls: list[int] = []
    original = _somala.linear_start

    def counted(*args: Any) -> Any:
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(_somala, "linear_start", counted)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        fit(model, data, method=QUICK, key=jax.random.key(7), se=None)
        assert len(calls) == 1
        # A table carries the user's starting values: they are used as they are.
        fit(model, data, table=table, method=QUICK, key=jax.random.key(7), se=None)
    assert len(calls) == 1
    # An exploratory model keeps its starts from the factor analysis of the polychorics.
    free = Model.uniform(TwoPL(), items=list(data.columns)).with_exploratory_factors(2)
    prep = prepare(free, data, group=None, item_names=None, table=None)
    st, eta0 = _mala_static(free, data)
    assert original(free, prep, st, jnp.asarray(eta0), jax.random.key(0)) is None


@pytest.mark.slow
def test_the_start_is_the_complete_data_fit_to_the_draws() -> None:
    data, model = _correlated_factors(500)
    prep = prepare(model, data, group=None, item_names=None, table=None)
    st, eta0 = _mala_static(model, data)
    key = jax.random.key(0)
    start = _somala.linear_start(model, prep, st, jnp.asarray(eta0), key)
    assert start is not None
    theta, eta = start
    scores = _somala.linear_draws(np.asarray(prep.y), model, prep.table, key)
    assert scores is not None
    np.testing.assert_allclose(np.asarray(theta), scores)
    # Close to a stationary point of the complete-data log-likelihood given the draws.
    _, grad = _somala.batch_gradient(st, theta, eta)
    step = _somala.scaled_direction(st, _somala.curvature(st, theta, eta))(grad)
    assert float(jnp.max(jnp.abs(step))) < 1e-2
    # With unit variances and draws of variance 1, the correlations are those of the draws.
    latent = np.asarray(_somala._latent_parameters(st))
    expected = np.corrcoef(scores.T)[np.triu_indices(scores.shape[1], 1)]
    np.testing.assert_allclose(np.sort(np.asarray(eta)[latent]), np.sort(expected), atol=1e-8)
    assert not np.allclose(np.asarray(eta), eta0)


@pytest.mark.slow
def test_the_latent_start_is_the_moments_of_the_scores() -> None:
    data, model = _correlated_factors(150)
    prep = prepare(model, data, group=None, item_names=None, table=None)
    st, eta0 = _mala_static(model, data)
    scores = _somala.linear_draws(np.asarray(prep.y), model, prep.table, jax.random.key(0))
    assert scores is not None
    moved = np.asarray(_somala.score_moments(st, scores, jnp.asarray(eta0)))
    latent = np.asarray(_somala._latent_parameters(st))
    expected = np.corrcoef(scores.T)[np.triu_indices(scores.shape[1], 1)]
    np.testing.assert_allclose(np.sort(moved[latent]), np.sort(expected), atol=1e-12)
    np.testing.assert_array_equal(moved[~latent], np.asarray(eta0)[~latent])
    # The gradient of the latent parameters is zero there (the complete-data estimate).
    _, grad = _somala.batch_gradient(st, jnp.asarray(scores), jnp.asarray(moved))
    assert float(np.max(np.abs(np.asarray(grad)[latent]))) < 1e-10


@pytest.mark.slow
def test_the_start_reaches_the_score_correlations_of_many_factors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Newton steps alone left the 435 correlations of 30 factors off (0.55 on these data)."""
    import flexpyirt.latent
    import flexpyirt.model
    import flexpyirt.quadrature

    # Above the supported number of factors, as the experiment of DESIGN.md §46.9 (g).
    for module in (flexpyirt.latent, flexpyirt.model, flexpyirt.quadrature):
        monkeypatch.setattr(module, "MAX_ADAPTIVE_FACTORS", 30)
    n_factors, per_factor, n_persons = 30, 3, 400
    rng = np.random.default_rng(11)
    mix = rng.standard_normal((n_factors, 1))  # one common factor; four left the old start right
    sigma = mix @ mix.T + np.eye(n_factors)
    scale = np.sqrt(np.diag(sigma))
    theta = rng.multivariate_normal(np.zeros(n_factors), sigma / np.outer(scale, scale), n_persons)
    factor = np.repeat(np.arange(n_factors), per_factor)
    slope = rng.uniform(1.0, 2.0, factor.size)
    prob = 1 / (1 + np.exp(-(slope * theta[:, factor] + rng.normal(0.0, 0.7, factor.size))))
    names = [f"i{j + 1}" for j in range(factor.size)]
    data = pd.DataFrame((rng.random(prob.shape) < prob).astype(int), columns=names)
    model = Model.uniform(TwoPL(), items=names).with_factors(
        {f"F{k + 1}": [names[j] for j in np.flatnonzero(factor == k)] for k in range(n_factors)}
    )
    prep = prepare(model, data, group=None, item_names=None, table=None)
    st, eta0 = _mala_static(model, data)
    start = _somala.linear_start(model, prep, st, jnp.asarray(eta0), jax.random.key(0))
    assert start is not None
    theta_start, eta = start
    scores = np.asarray(theta_start)
    cor = np.corrcoef(scores.T)
    assert np.abs(cor[np.triu_indices(n_factors, 1)]).max() > 0.3  # measured 0.45
    latent = np.asarray(_somala._latent_parameters(st))
    assert latent.sum() == n_factors * (n_factors - 1) // 2
    expected = cor[np.triu_indices(n_factors, 1)]
    np.testing.assert_allclose(np.sort(np.asarray(eta)[latent]), np.sort(expected), atol=1e-8)


@pytest.mark.slow
def test_six_independent_clusters_reproduce_separate_fits() -> None:
    from tests.test_adaptive_qmc import _cluster_data, _separate_fits

    data, blocks = _cluster_data()
    model = Model.uniform(TwoPL(), items=list(data.columns)).with_factors(
        {f"F{m + 1}": b for m, b in enumerate(blocks)}, correlated=False
    )
    method = SOMALA(batch_size=500, loglik="quadrature")
    res = fit(model, data, method=method, key=jax.random.key(2))
    assert res.converged
    params = res.parameters.set_index(["item", "param"])
    z, ratio = [], []
    for m, one in enumerate(_separate_fits()):
        for item, row in one.parameters.set_index("item").iterrows():
            if item == "__latent__":
                continue
            name = "d" if row["param"] == "d" else f"a{m + 1}"
            got = params.loc[[(str(item), name)]].iloc[0]
            z.append((float(got["estimate"]) - float(row["estimate"])) / float(row["se"]))
            ratio.append(float(got["se"]) / float(row["se"]))
    z_arr, ratio_arr = np.abs(np.array(z)), np.array(ratio)
    # 2026-12-14, batches of 500, seeds 2-3: largest 0.25 and 0.53 SE (RMS 0.10 and 0.15), SE
    # ratios 0.89-1.09 (median within 0.3%). All persons: 0.36 and 0.61 SE, ratios 0.78-1.12.
    # The bounds are V74b's.
    assert float(z_arr.max()) < 1.0
    assert float(np.sqrt(np.mean(z_arr**2))) < 0.3
    assert abs(float(np.median(ratio_arr)) - 1.0) < 0.03
    total = sum(f.loglik for f in _separate_fits())
    assert total - 3.0 < res.loglik < total + 0.5


# ---- V96e: the mirt references of V74c and V78c -----------------------------------------------


@pytest.mark.slow
def test_confirmatory_grm_against_mirt_em() -> None:
    from tests._reference import check_reference_meta

    ref = _v74()
    check_reference_meta(ref["meta"])
    data = _reference_data(ref)
    method = SOMALA(batch_size=500, loglik="quadrature")
    res = fit(_v74_model(ref["items"]), data, method=method, key=jax.random.key(4))
    assert res.converged
    em = ref["em"]
    ours = _mirt_order(res, em["labels"])
    # 2026-12-14, seeds 4-5: largest |difference| from mirt EM 0.035 (all persons: 0.030, 0.021);
    # Louis SEs within 2.7% of mirt's Oakes SEs. The tolerances are V74c's.
    np.testing.assert_allclose(ours["estimate"], np.asarray(em["estimate"]), atol=0.06)
    np.testing.assert_allclose(ours["se"], np.asarray(em["se"]), rtol=0.06)
    assert res.loglik == pytest.approx(em["loglik"], abs=1.0)


@pytest.mark.slow
def test_six_factor_exploratory_against_mirt_mhrm() -> None:
    from tests._reference import check_reference_meta

    ref = json.loads((REFERENCE / "v78_mhrm.json").read_text())
    check_reference_meta(ref["meta"])
    data = _reference_data(ref)
    model = Model.uniform(TwoPL(), items=ref["items"]).with_exploratory_factors(6)
    res = fit(model, data, method=SOMALA(), key=jax.random.key(3), se=None)
    assert res.converged
    fits = ref["fits"]
    d_mhrm = np.array([f["d"] for f in fits])
    h2_mhrm = np.array([f["h2"] for f in fits])
    # 2026-12-14, seed 3: intercepts within 0.041, communalities 0.039, oblimin loadings 0.049
    # (batches of 500: 0.059, 0.037, 0.050). The tolerances are V78c's.
    tol_d = max(0.04, 4.0 * float(d_mhrm.std(axis=0).max()))
    tol_h2 = max(0.04, 4.0 * float(h2_mhrm.std(axis=0).max()))
    np.testing.assert_allclose(res.items["d"].to_numpy(), d_mhrm.mean(axis=0), atol=tol_d)
    lo = res.loadings(rotation="oblimin")
    np.testing.assert_allclose(lo.communality.to_numpy(), h2_mhrm.mean(axis=0), atol=tol_h2)
    for f in fits:
        ob_ref = np.asarray(f["oblimin"])
        np.testing.assert_allclose(_align(ob_ref, lo.pattern.to_numpy()), ob_ref, atol=0.08)


# ---- the log-likelihood of a stochastic fit (DESIGN §46.13, V96h) ------------------------------


@pytest.mark.slow
def test_loglik_is_not_evaluated_by_default() -> None:
    data = _two_factor_data().iloc[:300]
    model = _confirmatory(list(data.columns))
    assert SOMALA().loglik is None and MHRM().loglik == "quadrature"
    with pytest.raises(SpecificationError, match="loglik"):
        SOMALA(loglik="laplace")  # type: ignore[arg-type]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        res = fit(model, data, method=replace(QUICK, loglik=None), key=jax.random.key(7), se=None)
        ref = fit(model, data, method=QUICK, key=jax.random.key(7), se=None)
    assert np.isnan(res.loglik) and np.isnan(res.aic) and np.isfinite(ref.loglik)
    np.testing.assert_array_equal(res._eta, ref._eta)
    assert "Log-likelihood: not evaluated" in res.summary()
    # The result still carries its quadrature: scoring works.
    np.testing.assert_allclose(
        res.score(data.iloc[:5]).to_numpy(float), ref.score(data.iloc[:5]).to_numpy(float)
    )
    loaded = FitResult.from_json(res.to_json())
    assert np.isnan(loaded.loglik) and loaded._method == res._method
    with pytest.raises(SpecificationError, match="not evaluated"):
        compare_fits(res, ref)


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["2pl", "grm"])
def test_importance_loglik_agrees_with_the_grid(kind: str) -> None:
    """At the BA-EM estimate, against the log-likelihood on the product grid."""
    if kind == "2pl":
        data = _two_factor_data()
        model = _confirmatory(list(data.columns))
    else:
        data = _polytomous_data("GRM")
        items = list(data.columns)
        model = Model.uniform(GRM(4), items=items).with_factors({"F1": items[:5], "F2": items[3:]})
    em = fit(model, data, method=BAEM(tol=1e-7), se=None)
    st, _ = _mala_static(model, data)
    eta = jnp.asarray(em._eta)
    theta, _, h = _mhrm._warmup(
        st,
        jax.random.key(0),
        jnp.zeros((len(data), 2)),
        eta,
        jnp.asarray(0.1),
        jnp.asarray(True),
        target=0.574,
        n_steps=200,
    )
    diffs, errors = [], []
    for seed in range(8):
        value, se, min_ess = _mhrm._importance_loglik(
            st, jax.random.key(seed), theta, eta, h, n_points=1000
        )
        diffs.append(float(value) - em.loglik)
        errors.append(float(se))
        assert float(min_ess) > 300
    # Measured 2026-12-14: see VALIDATION.md, V96h.
    assert max(errors) < 0.5
    assert max(abs(d) for d in diffs) < 4 * max(errors)
    assert abs(np.mean(diffs)) < 3 * max(errors) / np.sqrt(8)


@pytest.mark.slow
def test_fit_with_importance_loglik() -> None:
    data = _two_factor_data()
    model = _confirmatory(list(data.columns))
    grid = fit(model, data, method=SOMALA(loglik="quadrature"), key=jax.random.key(0), se=None)
    res = fit(model, data, method=SOMALA(loglik="importance"), key=jax.random.key(0), se=None)
    np.testing.assert_array_equal(res._eta, grid._eta)
    assert res.loglik == pytest.approx(grid.loglik, abs=1.5)
    assert np.isfinite(res.aic)
    mh = fit(model, data, method=MHRM(loglik="importance"), key=jax.random.key(0), se=None)
    ref = fit(model, data, method=MHRM(), key=jax.random.key(0), se=None)
    assert mh.loglik == pytest.approx(ref.loglik, abs=1.5)


# ---- V97g: bootstrap and profile intervals of SOMALA fits (DESIGN.md §46.15) ------------------


def _refit(res: FitResult, data: np.ndarray, key: Any) -> FitResult:
    """The fit of one replicate: from the estimates, with the settings of ``res``."""
    table = res.parameters.assign(value=res.parameters["estimate"])
    prep = prepare(
        res._model,
        data,
        group=None,
        item_names=list(res._model.item_names),
        table=table.drop(columns=["estimate", "se"]),
    )
    assert isinstance(res._method, SOMALA)
    return _somala.fit_somala(
        res._model,
        prep,
        method=res._method,
        quadrature=res._quadrature,
        se=None,
        eta0=res._eta,
        key=key,
        data_start=False,
    )


@pytest.mark.slow
def test_bootstrap_refits_by_somala() -> None:
    """A replicate is fit_somala on its rows with its key, from the estimates; keys reproduce."""
    data = _two_factor_data().iloc[:300]
    model = _confirmatory(list(data.columns))
    res = fit(model, data, method=replace(QUICK, batch_size=100), key=jax.random.key(7), se=None)
    key = jax.random.key(12)
    boot = res.bootstrap(data, n_replicates=2, key=key, kind="nonparametric")
    assert boot.n_converged == 2
    again = res.bootstrap(data, n_replicates=2, key=key, kind="nonparametric")
    pd.testing.assert_frame_equal(boot.replicates, again.replicates)
    k_draw, k_fit = jax.random.split(jax.random.split(key, 2)[1])
    rows = np.asarray(jax.random.randint(k_draw, (300,), 0, 300))
    direct = _refit(res, data.iloc[rows].to_numpy(float), k_fit)
    np.testing.assert_allclose(boot.replicates.iloc[1], direct._eta, atol=1e-12)
    # With a statistic the replicates carry the log-likelihood the fit has; the estimates are
    # the same without it.
    with_statistic = res.bootstrap(
        data, n_replicates=2, key=key, kind="nonparametric", statistic=lambda f, x: f.loglik
    )
    pd.testing.assert_frame_equal(boot.replicates, with_statistic.replicates)
    assert with_statistic.statistics is not None
    assert with_statistic.statistics[1] == pytest.approx(direct.loglik, abs=1e-9)
    parametric = res.bootstrap(data, n_replicates=2, key=key)
    assert parametric.n_converged == 2
    with pytest.raises(SpecificationError, match="SOMALA fit does not support clusters"):
        res.bootstrap(
            data, n_replicates=2, key=key, kind="nonparametric", cluster=np.arange(300) // 10
        )


@pytest.mark.slow
@pytest.mark.parametrize("name", ["SOMALA", "MHRM"])
def test_bootstrap_of_a_multiple_group_fit_resamples_within_groups(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each group keeps its size, its respondents and its missing cells."""
    full, labels = _two_group_data()
    keep = np.random.default_rng(3).permutation(np.r_[0:300, 1200:1400])  # groups interleaved
    data, labels = full.iloc[keep].reset_index(drop=True).astype(float), labels[keep]
    data.iloc[0, 0] = np.nan
    method = (
        QUICK
        if name == "SOMALA"
        else MHRM(n_burn_in=5, n_sem_cycles=5, max_cycles=20, stopping="absolute", tol=10.0)
    )
    model = _two_group_model(list(data.columns))
    res = fit(model, data, group=labels, method=method, key=jax.random.key(1), se=None)
    seen = []

    def spy(spec: Model, y: np.ndarray, **kwargs: Any) -> Any:
        seen.append((np.array(y), np.asarray(kwargs["group"])))
        return prepare(spec, y, **kwargs)

    monkeypatch.setattr("flexpyirt.bootstrap.prepare", spy)
    key = jax.random.key(2)
    for kind in ("nonparametric", "parametric"):
        boot = res.bootstrap(data, group=labels, n_replicates=2, key=key, kind=kind)
        assert boot.n_converged == 2
        assert np.isfinite(boot.replicates.to_numpy()).all()
    assert len(seen) == 4
    y = data.to_numpy()
    for _, group_b in seen:
        np.testing.assert_array_equal(group_b, labels)
    for y_b, _ in seen[:2]:
        for g in ("ref", "foc"):
            own = {row.tobytes() for row in y[labels == g]}
            assert {row.tobytes() for row in y_b[labels == g]} <= own
    for y_b, _ in seen[2:]:
        np.testing.assert_array_equal(np.isnan(y_b), np.isnan(y))
    with pytest.raises(SpecificationError, match="group"):
        res.bootstrap(data, n_replicates=2, key=key)


@pytest.mark.slow
def test_profile_ci_of_somala_fit_is_the_baem_profile() -> None:
    """Profiled by BA-EM on the result's quadrature: the BA-EM fit's interval."""
    data = _two_factor_data().iloc[:1000]
    model = _confirmatory(list(data.columns))
    res = fit(model, data, method=SOMALA(), key=jax.random.key(1), se=None)
    em = fit(model, data, quadrature=res._quadrature, method=BAEM(tol=1e-9), se=None)
    params = ["i0.a1", "i7.d", "latent.cor_12"]
    columns = ["estimate", "lower", "upper"]
    got = res.profile_ci(data, params=params)
    expected = em.profile_ci(data, params=params)
    np.testing.assert_allclose(got[columns], expected[columns], atol=1e-6)


def test_somala_bootstrap_study() -> None:
    """The committed study (validation/simulation/somala_bootstrap.py, B = 200)."""
    path = Path(__file__).parents[1] / "validation" / "simulation" / "somala_bootstrap.json"
    out = json.loads(path.read_text(encoding="utf-8"))
    assert out["n_boot"] == 200
    for name in ("full", "batch"):
        assert out[name]["n_converged"] >= 0.95 * out["n_boot"]
        summary = out[name]["summary"]
        assert summary["replicate_diff_over_se_max"] < 0.3
        lo, hi = summary["boot_se_ratio_em"]
        assert lo > 0.95 and hi < 1.08
        lo, hi = summary["slope_on_em"]
        assert lo > 0.95 and hi < 1.05
    eight = out["eight_factors"]
    assert eight["n_converged"] == eight["n_boot"] == 16
    for kind in ("a", "d", "cor"):
        assert eight["summary"][kind]["slope"] > 0.9
        assert 0.95 < eight["summary"][kind]["se_ratio"] < 1.05
