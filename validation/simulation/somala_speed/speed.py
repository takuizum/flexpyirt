r"""Error against work for MH-RM, MH-RM with MALA, SOMALA and D-SOMALA (DESIGN.md §46.9 (g)).

python speed.py reference D N OUT.npz [SEED]           the maximum of the marginal likelihood
python speed.py run D N METHOD SEED ITERATIONS OUT.npz the estimate after every iteration
python speed.py time D N OUT.json [ROUNDS]             seconds of an iteration, every method

The data are 2PL, simple structure, six items per factor, every correlation 0.5. METHOD: rw
(``MHRM()``), mala (``MHRM(sampler="mala")``), full (``SOMALA()``), batch
(``SOMALA(batch_size=200)``), or full-library / batch-library (SOMALA from the starting values of
the parameter table, which are those of MH-RM). The iterations and their time are measured apart,
so that the errors do not depend on the load of the machine; the times are taken in turn, round
by round. The reference shares nothing with the four methods: traits drawn by an independence
sampler at the Laplace approximation, the marginal score by Fisher's identity, steps scaled by the
outer products of the persons' scores (Berndt et al., 1974), the mean of the points of the last
steps. It also gives the standard errors that the errors are measured in.
"""

import json
import os
import sys
import time
import warnings
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from flexpyirt import BAEM, MHRM, SOMALA, Model, TwoPL, _mhrm, _somala, fit
from flexpyirt._compile import prepare

PER, RHO, BATCH, DF, BURN, DRAWS = 6, 0.5, 200, 100.0, 20, 400
METHODS = ("rw", "mala", "full", "batch")


def simulate(d: int, n: int) -> tuple[Model, pd.DataFrame]:
    """Return the model and the data of a condition."""
    rng = np.random.default_rng(46_000 + d)
    a = rng.uniform(0.8, 2.0, d * PER)
    b = rng.normal(0.0, 1.0, d * PER)
    sigma = np.full((d, d), RHO) + (1 - RHO) * np.eye(d)
    home = np.repeat(np.arange(d), PER)
    theta = rng.multivariate_normal(np.zeros(d), sigma, size=n)
    y = (rng.random((n, d * PER)) < 1 / (1 + np.exp(-(a * theta[:, home] + b)))).astype(int)
    items = [f"i{j + 1}" for j in range(d * PER)]
    facets = {f"F{k + 1}": [items[j] for j in np.flatnonzero(home == k)] for k in range(d)}
    model = Model.uniform(TwoPL(), items=items).with_factors(facets)
    return model, pd.DataFrame(y, columns=items)


def positions(model: Model, data: pd.DataFrame) -> tuple[np.ndarray, ...]:
    """Return where the slopes, intercepts and correlations are in the free parameters."""
    prep = prepare(model, data, group=None, item_names=None, table=None)
    free = prep.table[prep.table["free"].astype(bool)]
    name, where = free["param"].astype(str), free["free_id"].to_numpy(dtype=int)
    slope = where[name.str.fullmatch(r"a\d+").to_numpy()]
    intercept = where[(name == "d").to_numpy()]
    cor = name.str.extract(r"^cor_(\d+?)_?(\d+)$") if model.n_factors > 9 else None
    if cor is None:
        cor = name.str.extract(r"^cor_(\d)(\d)$")
    is_cor = cor[0].notna().to_numpy()
    pairs = cor[is_cor].to_numpy(dtype=int) - 1
    assert slope.size == intercept.size == len(model.items)
    assert is_cor.sum() == model.n_factors * (model.n_factors - 1) // 2
    return slope, intercept, where[is_cor], pairs[:, 0], pairs[:, 1]


def reference(d: int, n: int, out: str, seed: int) -> None:
    """Find the maximum of the marginal likelihood and its standard errors."""
    model, data = simulate(d, n)
    slope, intercept, cor, row, col = positions(model, data)
    y = jnp.asarray(data.to_numpy(dtype=float)).reshape(n, d, PER)
    size = slope.size + intercept.size + cor.size

    def logjoint(theta: Any, v: Any, eta: Any) -> Any:
        """Log joint density of ``(..., d)`` traits and one person's responses."""
        a, b = eta[slope].reshape(d, PER), eta[intercept].reshape(d, PER)
        sigma = jnp.eye(d).at[row, col].set(eta[cor]).at[col, row].set(eta[cor])
        chol = jnp.linalg.cholesky(sigma)
        z = a * theta[..., None] + b
        white = jax.scipy.linalg.solve_triangular(chol, theta.reshape(-1, d).T, lower=True)
        prior = -0.5 * jnp.sum(white**2, axis=0) - jnp.sum(jnp.log(jnp.diag(chol)))
        items = jnp.sum(v * z - jnp.logaddexp(0.0, z), axis=(-2, -1))
        return items + prior.reshape(theta.shape[:-1])

    def person(v: Any, key: Any, eta: Any) -> Any:
        """Return the marginal score of a person from independent draws of the traits."""

        def newton(theta: Any, _: Any) -> Any:
            grad = jax.grad(logjoint)(theta, v, eta)
            info = -jax.hessian(logjoint)(theta, v, eta)
            return theta + jnp.linalg.solve(info, grad), info

        mode, info = jax.lax.scan(newton, jnp.zeros(d), None, length=12)
        chol = jnp.linalg.cholesky(info[-1])
        k1, k2, k3 = jax.random.split(key, 3)
        total = DRAWS + BURN
        t = jax.random.normal(k1, (total, d))
        t = t / jnp.sqrt(jax.random.chisquare(k2, DF, (total,)) / DF)[:, None]
        proposal = mode + jax.scipy.linalg.solve_triangular(chol.T, t.T, lower=False).T
        logq = -0.5 * (DF + d) * jnp.log1p(jnp.sum(t**2, axis=1) / DF)
        weight = logjoint(proposal, v, eta) - logq
        log_u = jnp.log(jax.random.uniform(k3, (total,)))

        def move(state: Any, inputs: Any) -> Any:
            i, u = inputs
            new = jnp.where(u < weight[i] - weight[state], i, state)
            return new, new

        _, index = jax.lax.scan(move, 0, (jnp.arange(total), log_u))
        theta = proposal[index[BURN:]]
        return jax.grad(lambda x: jnp.mean(logjoint(theta, v, x)))(eta)

    @jax.jit
    def total_score(key: Any, eta: Any) -> Any:
        def one(args: Any) -> Any:
            return person(*args, eta)

        s = jax.lax.map(one, (y, jax.random.split(key, n)), batch_size=250)
        return s.sum(axis=0), s.T @ s

    eta = jnp.zeros(size).at[slope].set(1.0).at[cor].set(0.3)
    points, steps = [], []
    se = np.zeros(size)
    for k in range(18):
        score, info = total_score(jax.random.fold_in(jax.random.key(seed), k), eta)
        cov = np.linalg.inv(np.asarray(info))
        step, se = cov @ np.asarray(score), np.sqrt(np.diag(cov))
        steps.append(float(np.sqrt(np.mean((step / se) ** 2))))
        scale = min(1.0, 0.5 / float(np.abs(step).max()))
        eta = eta + scale * step
        points.append(np.asarray(eta))
    first, second = np.mean(points[-8:-4], axis=0), np.mean(points[-4:], axis=0)
    extra = {}
    if d == 2:
        extra["baem"] = np.asarray(fit(model, data, method=BAEM(tol=1e-7), se=None)._eta)
        extra["baem_error"] = np.sqrt(np.mean(((first + second) / 2 - extra["baem"]) ** 2 / se**2))
    np.savez(out, mle=(first + second) / 2, se=se, steps=steps, **extra)
    print(
        f"d{d} n{n}: steps/SE {np.round(steps, 3).tolist()}; halves differ by "
        f"{np.sqrt(np.mean(((first - second) / se) ** 2)):.3f} SE; against BA-EM "
        f"{extra.get('baem_error', float('nan')):.3f}",
        flush=True,
    )


def settings(name: str, iterations: int, short: bool) -> Any:
    """Return the method, set to run ``iterations`` without stopping."""
    if name in ("rw", "mala"):
        stages = {"n_burn_in": 10, "n_sem_cycles": 10} if short else {}
        return MHRM(
            sampler="mala" if name == "mala" else "random_walk",
            max_cycles=iterations,
            stopping="relative",
            tol=1e-300,
            loglik=None,
            **stages,  # type: ignore[arg-type]
        )
    return SOMALA(
        batch_size=BATCH if name.startswith("batch") else None,
        max_epochs=iterations,
        stopping="relative",
        tol=1e-300,
        n_burn_in=10 if short else 50,
    )


def quiet_fit(model: Model, data: pd.DataFrame, method: Any, seed: int, **kwargs: Any) -> Any:
    """Fit without the warning about the iterations."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit(model, data, method=method, key=jax.random.key(seed), se=None, **kwargs)


def run(d: int, n: int, name: str, seed: int, iterations: int, out: str) -> None:
    """Save the parameters after every cycle (MH-RM) or their mean over every epoch (SOMALA)."""
    model, data = simulate(d, n)
    means: list[np.ndarray] = []
    precond: list[np.ndarray] = []
    original, start = _somala._epoch, _somala.linear_start

    def epoch(*args: Any, **kwargs: Any) -> Any:
        res = original(*args, **kwargs)
        means.append(np.asarray(res[1]))
        if len(means) % 50 == 0:
            precond.append(_somala.complete_data_se(args[0], np.asarray(res[4])))
        return res

    _somala._epoch = epoch
    if name.endswith("-library"):
        _somala.linear_start = lambda *args: None  # type: ignore[assignment]
    res = quiet_fit(model, data, settings(name, iterations, False), seed, track="params")
    _somala._epoch, _somala.linear_start = original, start
    iterates = np.stack(means) if means else res.trace.drop(columns="iter").to_numpy(dtype=float)
    np.savez_compressed(
        out,
        iterates=iterates,
        s=np.stack(precond) if precond else np.empty(0),
        change=res.history["max_change"].to_numpy(),
    )
    print(out.rsplit("/", 1)[-1], iterates.shape, flush=True)


def timing(d: int, n: int, out: str, rounds: int) -> None:
    """Time the iterations of short fits, the methods in turn; the first two calls compile."""
    model, data = simulate(d, n)
    record: dict[str, Any] = {m: {"wall": [], "cpu": [], "start": []} for m in METHODS}
    record["load"] = []
    kernels = {"mhrm": (_mhrm, "_cycle"), "somala": (_somala, "_epoch")}
    for _ in range(rounds):
        for name in METHODS:
            wall: list[float] = []
            cpu: list[float] = []
            module, attribute = kernels["mhrm" if name in ("rw", "mala") else "somala"]
            original = getattr(module, attribute)

            def timed(
                *args: Any, _f: Any = original, _w: Any = wall, _c: Any = cpu, **k: Any
            ) -> Any:
                w, c = time.perf_counter(), time.process_time()
                res = jax.block_until_ready(_f(*args, **k))
                _w.append(time.perf_counter() - w)
                _c.append(time.process_time() - c)
                return res

            setattr(module, attribute, timed)
            begin = time.perf_counter()
            quiet_fit(model, data, settings(name, 12, True), 1)
            total = time.perf_counter() - begin
            setattr(module, attribute, original)
            record[name]["wall"].append(float(np.median(wall[2:])))
            record[name]["cpu"].append(float(np.median(cpu[2:])))
            record[name]["start"].append(total - sum(wall))
        record["load"].append(os.getloadavg()[0])
    with open(out, "w") as handle:
        json.dump(record, handle, indent=1)
    show = {m: [round(1000 * min(record[m][k])) for k in ("wall", "cpu")] for m in METHODS}
    print(f"d{d} n{n}: ms per iteration (wall, cpu) {show}, load {record['load']}", flush=True)


def main() -> None:
    """Dispatch."""
    jax.config.update("jax_enable_x64", True)
    what, d, n, *rest = sys.argv[1:]
    if what == "reference":
        reference(int(d), int(n), rest[0], int(rest[1]) if len(rest) > 1 else 0)
    elif what == "run":
        run(int(d), int(n), rest[0], int(rest[1]), int(rest[2]), rest[3])
    else:
        timing(int(d), int(n), rest[0], int(rest[1]) if len(rest) > 1 else 3)


if __name__ == "__main__":
    main()
