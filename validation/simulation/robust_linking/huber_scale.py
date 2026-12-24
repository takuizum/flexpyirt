"""V98i: the default ``huber_scale`` of the pseudo-Huber Haebara link (DESIGN.md §47).

The criteria, the conditions and the rule of choice were written in DESIGN.md §47 before the
computation. Run from the repository root:

    uv run python validation/simulation/robust_linking/huber_scale.py run 1 DIR [n_workers]
    uv run python validation/simulation/robust_linking/huber_scale.py run 2 DIR [n_workers]
    uv run python validation/simulation/robust_linking/huber_scale.py summary DIR

``run`` writes one ``.npz`` file per task into ``DIR`` and skips the files that exist, so an
interrupted run continues. ``summary`` writes ``huber_scale.json`` next to this file (committed).

Stage 1 puts noise on the parameters: draws from N(eta, V_N), where V_N comes from the ``vcov`` of
a fit to 5,000 persons with its information scaled to N persons (the prior's part is not scaled).
Stage 2 simulates both forms and calibrates them with ``fit()``. The links and their standard errors
come from the kernels and continuation stages of ``link()``, over arrays of replications; in stage 2
one replication of every condition is compared with ``link()`` itself.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any

# One thread per worker; read when JAX starts, in this process and in the spawned ones.
os.environ.setdefault(
    "XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import jax

jax.config.update("jax_enable_x64", True)
# The workers share one compilation cache.
jax.config.update(
    "jax_compilation_cache_dir", str(Path(tempfile.gettempdir()) / f"huber-scale-{os.getuid()}")
)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.5)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import expit  # noqa: E402

import flexpyirt as fx  # noqa: E402
from flexpyirt._linking import (  # noqa: E402
    LinkingFamily,
    LinkingProblem,
    linking_vcov,
    solve_linking,
)
from flexpyirt.linking import _continuation_stages, _fitted_grid  # noqa: E402

DELTAS = (0.01, 0.015, 0.02, 0.03, 0.05)
LINKS = ("squared", *(f"{d:g}" for d in DELTAS))
DRIFTS = ("none", "both", "one")
TRUE_A, TRUE_B, N_FORM, N_LARGE = 1.2, 0.4, 40, 5000
SEED = {1: 98091, 2: 98092}
N_SETS, SETS_PER_TASK, DRAWS = 100, 5, {1: 40, 2: 20}
BETA = (5.0, 17.0)  # the prior of the lower asymptotes
MODELS = {
    "2PL": (fx.TwoPL(), ("a", "d")),
    "3PL": (fx.ThreePL(), ("a", "d", "g")),
    "graded": (fx.GRM(n_categories=4), ("a", "d1", "d2", "d3")),
}
ITEMS = [f"i{j:02d}" for j in range(N_FORM)]
Task = tuple[int, str, int, tuple[int, ...], int]


def designs(stage: int) -> list[tuple[str, int, tuple[int, ...]]]:
    """Return ``(item type, common items, sample sizes)``."""
    sizes = (300, 1000, 5000)
    if stage == 1:
        out = [("2PL", n, sizes) for n in (10, 20, 40)]
        for kind in ("3PL", "graded"):
            out += [(kind, 20, sizes), (kind, 10, (1000,)), (kind, 40, (1000,))]
        return out
    return [(kind, 20, sizes) for kind in MODELS] + [("2PL", n, (1000,)) for n in (10, 40)]


# ---- Items, responses and calibrations -----------------------------------------------------------


def new_items(rng: np.random.Generator, kind: str) -> np.ndarray:
    """Return ``(40, P)`` rows of slope, location(s) and, for 3PL, the lower asymptote."""
    a = np.exp(rng.normal(0.0, 0.3, N_FORM))
    b = rng.normal(0.0, 1.0, N_FORM)
    if kind == "graded":
        gap = 0.9 * np.exp(rng.normal(0.0, 0.2, (2, N_FORM)))
        return np.stack([a, 0.7 * b - gap[0], 0.7 * b, 0.7 * b + gap[1]], axis=1)
    if kind == "3PL":
        return np.stack([a, b, rng.uniform(0.1, 0.25, N_FORM)], axis=1)
    return np.stack([a, b], axis=1)


def n_locations(kind: str) -> int:
    """Return the number of locations of an item."""
    return 3 if kind == "graded" else 1


def slope_intercept(items: np.ndarray, kind: str) -> np.ndarray:
    """Return the parameters of the library (a, d or d1..d3, g)."""
    out = items.copy()
    k = n_locations(kind)
    out[:, 1 : 1 + k] = -items[:, :1] * items[:, 1 : 1 + k]
    return out


def make_forms(rng: np.random.Generator, kind: str, n_common: int) -> dict[str, np.ndarray]:
    """Return the target form and the source form of every drift condition."""
    k = n_locations(kind)
    target, source = new_items(rng, kind), new_items(rng, kind)
    source[:n_common] = target[:n_common]
    source[:n_common, 0] = TRUE_A * target[:n_common, 0]
    source[:n_common, 1 : 1 + k] = (target[:n_common, 1 : 1 + k] - TRUE_B) / TRUE_A
    n_drift = n_common // 5
    size = rng.uniform(0.3, 1.0, n_drift)
    out = {"target": slope_intercept(target, kind)}
    for drift in DRIFTS:
        moved = source.copy()
        if drift != "none":
            sign = (-1.0) ** np.arange(n_drift) if drift == "both" else np.ones(n_drift)
            moved[:n_drift, 1 : 1 + k] += (sign * size)[:, None]
        out[drift] = slope_intercept(moved, kind)
    return out


def respond(rng: np.random.Generator, params: np.ndarray, kind: str, n: int) -> pd.DataFrame:
    """Simulate ``n`` persons from N(0, 1)."""
    theta, u = rng.normal(size=n), rng.random((n, N_FORM))
    if kind == "graded":
        z = theta[:, None, None] * params[:, :1] + params[:, 1:]
        y = np.sum(u[..., None] < expit(z), axis=2)
    else:
        g = params[:, 2] if kind == "3PL" else 0.0
        y = (u < g + (1.0 - g) * expit(theta[:, None] * params[:, 0] + params[:, 1])).astype(int)
    return pd.DataFrame(y, columns=ITEMS)


def calibrate(data: pd.DataFrame, kind: str) -> fx.FitResult:
    """Fit the generating model."""
    model = fx.Model.uniform(MODELS[kind][0], items=ITEMS)
    if kind == "3PL":
        model = model.prior(param="g", dist=fx.BetaPrior(*BETA))
    return fx.fit(model, data, progress=False)


def common_estimates(res: fx.FitResult, kind: str, n_common: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the common items' estimates and the positions of their free parameters."""
    table = res.parameters.set_index(["item", "param"])
    cells = [(item, p) for item in ITEMS[:n_common] for p in MODELS[kind][1]]
    return (
        table.loc[cells, "estimate"].to_numpy(dtype=float),
        table.loc[cells, "free_id"].to_numpy(dtype=int),
    )


# ---- Links ---------------------------------------------------------------------------------------


def make_problem(eta_s: Any, eta_t: Any, nodes: Any, weights: Any, kernel: Any, p: int) -> Any:
    """Return the problem of ``link()``; the parameter of a fixed upper asymptote is 1."""
    n_items, n_params = eta_s.shape[0] // p, len(kernel.param_names)
    index = np.full((n_items, n_params), -1, dtype=np.int32)
    index[:, :p] = np.arange(n_items * p).reshape(n_items, p)

    def full(eta: Any) -> Any:
        rest = jnp.ones((n_items, n_params - p))
        return jnp.concatenate([eta.reshape(n_items, p), rest], axis=1)

    family = LinkingFamily(kernel, full(eta_s), full(eta_t), jnp.asarray(index), jnp.asarray(index))
    return LinkingProblem((family,), nodes, weights, nodes, weights)


@partial(jax.jit, static_argnames=("kernel", "p", "loss"))
def solve_batch(
    eta_s: Any, eta_t: Any, start: Any, nodes: Any, weights: Any, params: Any, *,
    kernel: Any, p: int, loss: str,
) -> Any:  # fmt: skip
    """Solve one continuation stage for every replication."""

    def one(es: Any, et: Any, ab: Any) -> Any:
        prob = make_problem(es, et, nodes, weights, kernel, p)
        out = solve_linking(
            prob, es, et, ab, method="haebara", symmetric=False, loss=loss, loss_params=params
        )
        return out[0], out[4]

    return jax.vmap(one)(eta_s, eta_t, start)


@partial(jax.jit, static_argnames=("kernel", "p", "loss"))
def variance_batch(
    ab: Any, eta_s: Any, eta_t: Any, cov_s: Any, cov_t: Any, nodes: Any, weights: Any,
    params: Any, *, kernel: Any, p: int, loss: str,
) -> Any:  # fmt: skip
    """Return the delta-method variances of (A, B) of every replication."""

    def one(c: Any, es: Any, et: Any, vs: Any, vt: Any) -> Any:
        prob = make_problem(es, et, nodes, weights, kernel, p)
        cov, _ = linking_vcov(
            c, es, et, vs, vt, prob, method="haebara", symmetric=False, loss=loss,
            loss_params=params,
        )  # fmt: skip
        return jnp.diag(cov)

    return jax.vmap(one)(ab, eta_s, eta_t, cov_s, cov_t)


def link_all(
    kind: str,
    eta: list[np.ndarray],
    cov: list[np.ndarray],
    grid: tuple[np.ndarray, np.ndarray],
    chained: bool = True,
) -> np.ndarray:
    """Return ``(link, replication, 4)``: A, B and their variances (NaN if not converged)."""
    kernel, p = MODELS[kind][0].kernel, len(MODELS[kind][1])
    static = {"kernel": kernel, "p": p}
    nodes, weights = jnp.asarray(grid[0]), jnp.asarray(grid[1])
    es, et = jnp.asarray(eta[0]), jnp.asarray(eta[1])
    vs, vt = jnp.asarray(cov[0]), jnp.asarray(cov[1])
    start = jnp.tile(jnp.asarray([1.0, 0.0]), (es.shape[0], 1))
    base, ok = solve_batch(es, et, start, nodes, weights, None, loss="squared", **static)
    out: dict[float | None, np.ndarray] = {}
    ab, good, params, loss = base, ok, None, "squared"
    # link() starts the stages of every delta from the squared solution. Here the stages lead to
    # the largest delta and each smaller one starts from the last solution: one chain of tightening
    # scales, which is faster; the first item set of every condition compares the two ways.
    for delta in (None, *sorted(DELTAS, reverse=True)):
        if delta is not None:
            loss = "pseudo_huber"
            stages = _continuation_stages(loss, {"huber_scale": delta})
            if chained and delta != max(DELTAS):
                stages = stages[-1:]
            elif not chained:
                ab = base
            for params in stages:
                ab, good = solve_batch(es, et, ab, nodes, weights, params, loss=loss, **static)
        var = variance_batch(ab, es, et, vs, vt, nodes, weights, params, loss=loss, **static)
        values = np.concatenate([np.asarray(ab), np.asarray(var)], axis=1)
        out[delta] = np.where(np.asarray(good)[:, None], values, np.nan)
    return np.stack([out[delta] for delta in (None, *DELTAS)])


# ---- The two stages ------------------------------------------------------------------------------


def scaled_covariance(res: fx.FitResult, kind: str, n_common: int, n: int) -> np.ndarray:
    """Return the common items' covariance for ``n`` persons from a fit to ``N_LARGE``."""
    assert res.vcov is not None and np.all(np.isfinite(res.vcov))
    information = np.linalg.inv(np.asarray(res.vcov, dtype=float))
    prior = np.zeros(information.shape[0])
    if kind == "3PL":
        table = res.parameters.query("param == 'g'")
        g = table["estimate"].to_numpy(dtype=float)
        ids = table["free_id"].to_numpy(dtype=int)
        prior[ids] = (BETA[0] - 1.0) / g**2 + (BETA[1] - 1.0) / (1.0 - g) ** 2
    information = (information - np.diag(prior)) * n / N_LARGE + np.diag(prior)
    ids = common_estimates(res, kind, n_common)[1]
    full = np.linalg.inv(information)
    np.linalg.cholesky(full)  # fails unless it is a covariance matrix
    return np.asarray(full[np.ix_(ids, ids)])


def draw(truth: np.ndarray, cov: np.ndarray, z: np.ndarray, kind: str) -> tuple[np.ndarray, int]:
    """Return ``truth`` plus noise with covariance ``cov``, and the number of draws changed.

    The noise of a lower asymptote is put on its logit (to first order the same covariance), so it
    stays in (0, 1). Slopes are kept above 0.1 and thresholds in order.
    """
    p = len(MODELS[kind][1])
    scale = np.ones(truth.size)
    if kind == "3PL":
        g = truth[2::p]
        scale[2::p] = 1.0 / (g * (1.0 - g))
    noise = z @ np.linalg.cholesky(cov * np.outer(scale, scale)).T
    out = truth + noise
    if kind == "3PL":
        out[:, 2::p] = expit(np.log(g / (1.0 - g)) + noise[:, 2::p])
    x = out.reshape(out.shape[0], -1, p).copy()
    x[..., 0] = np.maximum(x[..., 0], 0.1)
    if kind == "graded":
        x[..., 1:] = -np.sort(-x[..., 1:], axis=-1)
    x = x.reshape(out.shape)
    return x, int(np.sum(np.any(x != out, axis=1)))


def stage_one(task: Task) -> dict[str, np.ndarray]:
    """Links on parameters with noise, for some item sets of one design."""
    stage, kind, n_common, sizes, first = task
    code = [stage, list(MODELS).index(kind), n_common]
    out: dict[str, Any] = {f"{n}_{d}": [] for n in sizes for d in DRIFTS}
    changed = {key: 0 for key in out}
    checks: dict[str, float] = {}
    for item_set in range(first, first + SETS_PER_TASK):
        rng = np.random.default_rng([SEED[stage], *code, item_set])
        forms = make_forms(rng, kind, n_common)
        fits = {name: calibrate(respond(rng, x, kind, N_LARGE), kind) for name, x in forms.items()}
        grid = _fitted_grid(fits["target"], "all", 0)
        truth = {name: x[:n_common].ravel() for name, x in forms.items()}
        z = rng.normal(size=(2, DRAWS[stage], truth["target"].size))
        for n in sizes:
            cov = {name: scaled_covariance(f, kind, n_common, n) for name, f in fits.items()}
            draws = {}
            for name in forms:
                draws[name], count = draw(truth[name], cov[name], z[int(name == "target")], kind)
                for drift in DRIFTS:
                    changed[f"{n}_{drift}"] += count * (name in ("target", drift))
            for drift in DRIFTS:
                tiled = [np.tile(cov[k], (DRAWS[stage], 1, 1)) for k in (drift, "target")]
                pair = [draws[drift], draws["target"]]
                links = link_all(kind, pair, tiled, grid)
                out[f"{n}_{drift}"].append(links)
                if item_set == 0:
                    apart = link_all(kind, pair, tiled, grid, chained=False)
                    checks[f"{n}_{drift}"] = float(np.max(np.abs(links - apart)))
    arrays = {key: np.stack(value, axis=1) for key, value in out.items()}
    arrays |= {f"changed_{key}": np.asarray(value) for key, value in changed.items()}
    return arrays | {f"check_{key}": np.asarray(value) for key, value in checks.items()}


def stage_two(task: Task) -> dict[str, np.ndarray]:
    """Links between calibrations of simulated responses, for some item sets of one design."""
    stage, kind, n_common, sizes, first = task
    code = [stage, list(MODELS).index(kind), n_common]
    n_draws = DRAWS[stage]
    out: dict[str, Any] = {f"{n}_{d}": [] for n in sizes for d in DRIFTS}
    failed = {key: 0 for key in out}
    checks: dict[str, float] = {}
    for item_set in range(first, first + SETS_PER_TASK):
        forms = make_forms(np.random.default_rng([SEED[stage], *code, item_set]), kind, n_common)
        for n in sizes:
            size = n_common * len(MODELS[kind][1])
            eta = {name: np.full((n_draws, size), np.nan) for name in forms}
            cov = {name: np.full((n_draws, size, size), np.nan) for name in forms}
            fits: dict[str, Any] = {}
            for rep in range(n_draws):
                for j, (name, params) in enumerate(forms.items()):
                    rng = np.random.default_rng([SEED[stage], *code, item_set, n, rep, j])
                    try:
                        res = calibrate(respond(rng, params, kind, n), kind)
                    except fx.errors.SpecificationError:  # a category nobody chose
                        continue
                    if not res.converged or res.vcov is None or not np.all(np.isfinite(res.vcov)):
                        continue
                    values, ids = common_estimates(res, kind, n_common)
                    eta[name][rep] = values
                    cov[name][rep] = np.asarray(res.vcov)[np.ix_(ids, ids)]
                    if rep == 0:
                        fits[name] = res
                    grid = _fitted_grid(res, "all", 0)  # N(0, 1) in every fit
            for drift in DRIFTS:
                key = f"{n}_{drift}"
                good = np.isfinite(eta[drift][:, 0]) & np.isfinite(eta["target"][:, 0])
                failed[key] += int(np.sum(~good))
                rows = np.where(good, np.arange(n_draws), np.argmax(good))  # keeps the shape
                pair = (drift, "target")
                links = link_all(
                    kind, [eta[k][rows] for k in pair], [cov[k][rows] for k in pair], grid
                )
                links[:, ~good] = np.nan
                out[key].append(links)
                if first == 0 and item_set == 0 and good[0]:
                    checks[key] = compare(fits[drift], fits["target"], n_common, links[:, 0])
    arrays = {key: np.stack(value, axis=1) for key, value in out.items()}
    arrays |= {f"failed_{key}": np.asarray(value) for key, value in failed.items()}
    return arrays | {f"check_{key}": np.asarray(value) for key, value in checks.items()}


def compare(source: Any, target: Any, n_common: int, links: np.ndarray) -> float:
    """Return the largest difference of the constants and standard errors from ``link()``."""
    worst = 0.0
    for row, delta in enumerate((None, *DELTAS)):
        options = {} if delta is None else {"loss": "pseudo_huber", "huber_scale": delta}
        res = fx.link(source, target, method="haebara", items=ITEMS[:n_common], **options)
        got = np.concatenate([links[row, :2], np.sqrt(links[row, 2:])])
        worst = max(worst, float(np.max(np.abs(got - [res.A, res.B, res.A_se, res.B_se]))))
    if not worst < 1e-6:
        raise AssertionError(f"the links differ from link() by {worst}")
    return worst


def work(job: tuple[Task, str]) -> str:
    """Run one task and write its file."""
    task, path = job
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arrays = stage_one(task) if task[0] == 1 else stage_two(task)
    np.savez_compressed(path + ".tmp.npz", **arrays)
    os.replace(path + ".tmp.npz", path)
    return path


def run(stage: int, folder: Path, n_workers: int, n_sets: int = N_SETS) -> None:
    """Run the tasks whose file does not exist."""
    folder.mkdir(parents=True, exist_ok=True)
    jobs = []
    for first in range(0, n_sets, SETS_PER_TASK):
        for kind, n_common, sizes in designs(stage):
            path = folder / f"s{stage}_{kind}_{n_common}_{first:03d}.npz"
            if not path.exists():
                jobs.append(((stage, kind, n_common, sizes, first), str(path)))
    start = time.time()
    with ProcessPoolExecutor(n_workers, mp_context=get_context("spawn")) as pool:
        for k, path in enumerate(pool.map(work, jobs), 1):
            print(f"{k}/{len(jobs)} {Path(path).name} {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        extra = [int(x) for x in sys.argv[4:]]
        run(int(sys.argv[2]), Path(sys.argv[3]), *(extra or [6]))
