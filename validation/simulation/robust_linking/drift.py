"""V98e: robust Haebara losses against screening, when common items drift (DESIGN.md §47.8 (e)).

Run from the repository root:

    uv run python validation/simulation/robust_linking/drift.py [n_reps] [n_fitted] [n_workers]

Writes ``drift.json`` next to this file (committed). Two parts:

- ``parameters``: the design of DESIGN.md §47.8 (e). 20 2PL common items, A = 1.2, B = 0.4; the
  log slopes and difficulties of both forms carry noise of SD 0.05 or 0.15 (it stands for the
  sampling error of the calibrations), and a share of the items has its source difficulty
  shifted, with random signs or all in one direction.
- ``fitted``: the same drift in data. Both forms are simulated (1,000 persons each) and calibrated
  with ``fit()``, so the errors are those of real estimates.

Compared on the same replications: the squared Haebara link on all items; the pseudo-Huber link
with ``huber_scale`` 0.01, 0.03 (the default) and 0.1; the power link with p = 0.5; the squared link
on the items that did not drift (``oracle``, not available in practice); and the squared Haebara
link on the items kept by the rule of ``screen_common_items()`` with each of its statistics at the
default threshold and ``max_iter``. The screening is also run on the robust link
(``screen_common_items(loss="pseudo_huber")``, ``robust_screen_*``), and the squared link is
computed on the items that it keeps (``robust_screen_*_squared``).

``link()`` and ``screen_common_items()`` take one pair of forms at a time and compile for every
number of items, which is too slow for the number of links needed here. The same criterion,
continuation stages and purification rule are therefore written over arrays of replications in
NumPy, and ``check()`` runs the public functions on some replications of every condition of both
parts: the constants must agree to 1e-7 and the removed items exactly.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import cache
from multiprocessing import get_context
from pathlib import Path
from typing import Any

# One thread per worker; read when JAX starts, in this process and in the spawned ones.
os.environ.setdefault(
    "XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
)
os.environ.setdefault("OMP_NUM_THREADS", "1")

import jax

jax.config.update("jax_enable_x64", True)
# The workers share one compilation cache.
jax.config.update(
    "jax_compilation_cache_dir", str(Path(tempfile.gettempdir()) / f"robust-drift-{os.getuid()}")
)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import expit  # noqa: E402

import flexpyirt as fx  # noqa: E402
from flexpyirt._screening import robust_z  # noqa: E402
from flexpyirt.errors import FlexpyirtWarning  # noqa: E402
from flexpyirt.linking import _continuation_stages, _fitted_grid  # noqa: E402

N_ITEMS, TRUE_A, TRUE_B, N_PERSONS = 20, 1.2, 0.4, 1000
ITEMS = [f"i{j:02d}" for j in range(N_ITEMS)]
MODEL = fx.Model.uniform(fx.TwoPL(), items=ITEMS)
SEED = 20261224

LINKS: dict[str, dict[str, Any]] = {
    "squared": {},
    "pseudo_huber_0.01": {"loss": "pseudo_huber", "huber_scale": 0.01},
    "pseudo_huber_0.03": {"loss": "pseudo_huber", "huber_scale": 0.03},
    "pseudo_huber_0.1": {"loss": "pseudo_huber", "huber_scale": 0.1},
    "power_0.5": {"loss": "power", "power": 0.5},
}
STATISTICS = ("robust_z", "displacement", "rmsd")
THRESHOLDS = {"robust_z": 1.645, "displacement": 0.3, "rmsd": 0.1}  # the library's defaults
MAX_ITER, MIN_ITEMS = 10, 2  # the defaults of screen_common_items()
# The screenings: name -> (loss of the links, statistic).
SCREENINGS = {
    f"{prefix}{s}": (loss, s)
    for prefix, loss in (("", "squared"), ("robust_", "pseudo_huber"))
    for s in STATISTICS
}
VARIANTS = (
    *LINKS,
    "oracle",
    *(f"screen_{s}" for s in STATISTICS),
    *(f"robust_screen_{s}{end}" for s in STATISTICS for end in ("", "_squared")),
)

Condition = dict[str, Any]


def conditions() -> tuple[list[Condition], list[Condition]]:
    """Return the conditions of the ``parameters`` and of the ``fitted`` part."""
    drifts: list[Condition] = [{"n_drift": 0, "direction": "none", "size": [0.0, 0.0]}]
    drifts += [
        {"n_drift": n, "direction": direction, "size": [0.5, 1.0]}
        for direction in ("both", "one")
        for n in (2, 4, 6, 8)
    ]
    drifts += [
        {"n_drift": 4, "direction": direction, "size": [0.2, 0.5]} for direction in ("both", "one")
    ]
    parameters = [{"noise": noise, **drift} for noise in (0.05, 0.15) for drift in drifts]
    fitted = [d for d in drifts if d["n_drift"] in (0, 4, 8) and d["size"][1] != 0.5]
    return parameters, fitted


def shifts(rng: np.random.Generator, cond: Condition) -> np.ndarray:
    """Difficulty shift of every item; the first ``n_drift`` items drift."""
    n = cond["n_drift"]
    out = np.zeros(N_ITEMS)
    sign = rng.choice([-1.0, 1.0], n) if cond["direction"] == "both" else np.ones(n)
    out[:n] = sign * rng.uniform(*cond["size"], n)
    return out


def generate(cond: Condition, rep: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the ``(20, 2)`` source and target parameters ``(a, d)`` of one replication."""
    # The seed depends on the replication only: the conditions share items, noise and responses.
    rng = np.random.default_rng([SEED, rep])
    a_t = np.exp(rng.normal(0.0, 0.3, N_ITEMS))
    b_t = rng.normal(0.0, 1.0, N_ITEMS)
    z = cond.get("noise", 0.0) * rng.normal(size=(4, N_ITEMS))
    a_s = TRUE_A * a_t * np.exp(z[0])
    b_s = (b_t - TRUE_B) / TRUE_A + z[1] + shifts(rng, cond)
    a_t, b_t = a_t * np.exp(z[2]), b_t + z[3]
    return np.stack([a_s, -a_s * b_s], axis=1), np.stack([a_t, -a_t * b_t], axis=1)


def calibrate(params: np.ndarray, seed: list[int]) -> np.ndarray:
    """Simulate ``N_PERSONS`` responses of a N(0, 1) population and return the 2PL estimates."""
    rng = np.random.default_rng(seed)
    prob = 1.0 / (
        1.0 + np.exp(-(np.outer(rng.normal(size=N_PERSONS), params[:, 0]) + params[:, 1]))
    )
    data = pd.DataFrame((rng.random(prob.shape) < prob).astype(int), columns=ITEMS)
    result = fx.fit(MODEL, data, se=None, progress=False)
    table = result.parameters.set_index(["item", "param"])["estimate"]
    return np.array([[table[item, p] for p in ("a", "d")] for item in ITEMS])


@cache
def template() -> fx.FitResult:
    """Return a 2PL fit whose parameters :func:`with_parameters` replaces; it gives the grid."""
    rng = np.random.default_rng(1)
    data = pd.DataFrame(rng.integers(0, 2, (200, N_ITEMS)), columns=ITEMS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FlexpyirtWarning)
        return fx.fit(MODEL, data, se=None, method=fx.BAEM(max_iter=2), progress=False)


def with_parameters(params: np.ndarray) -> fx.FitResult:
    """Return the template with the item parameters ``params`` (what the links read)."""
    res = template()
    table = res.parameters.copy()
    eta = np.array(res._eta, dtype=float)
    for row, item, param, fid in zip(
        table.index, table["item"], table["param"], table["free_id"], strict=True
    ):
        if item in ITEMS:
            value = float(params[ITEMS.index(item), ("a", "d").index(param)])
            table.loc[row, "estimate"] = value
            eta[int(fid)] = value
    return replace(res, parameters=table, _eta=eta)


def rho(diff: np.ndarray, loss: str, first: float, second: float) -> tuple[np.ndarray, ...]:
    """Return the loss of DESIGN.md §47.2 and its two derivatives at ``diff``."""
    if loss == "squared":
        return diff**2, 2.0 * diff, np.full_like(diff, 2.0)
    if loss == "power":
        base = diff**2 + second
        value = base ** (0.5 * first)
        slope = first * diff * value / base
        return value, slope, first * value / base * (1.0 + (first - 2.0) * diff**2 / base)
    root = np.sqrt(1.0 + (diff / first) ** 2)
    return 2.0 * diff**2 / (root + 1.0), 2.0 * diff / root, 2.0 / root**3


def solve(
    src: np.ndarray,
    tgt: np.ndarray,
    kept: np.ndarray,
    start: np.ndarray,
    grid: tuple[np.ndarray, np.ndarray],
    loss: str = "squared",
    first: float = 0.0,
    second: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Minimize the one-direction Haebara criterion of every replication by Newton's method.

    Returns the ``(replication, 2)`` constants and whether the gradient is below 1e-9. The Newton
    step uses the exact Hessian where it is positive definite and the reweighted Gauss-Newton one
    elsewhere, halved until the criterion does not increase.
    """
    nodes, weights = grid
    target = expit(tgt[..., :1] * nodes + tgt[..., 1:])
    out, done = start.copy(), np.zeros(src.shape[0], dtype=bool)

    def parts(rows: np.ndarray, ab: np.ndarray) -> tuple[np.ndarray, ...]:
        a_const = ab[:, 0][:, None, None]
        point = (nodes - ab[:, 1][:, None, None]) / a_const
        slope = src[rows][..., :1]
        curve = expit(slope * point + src[rows][..., 1:])
        value, d1, d2 = rho(target[rows] - curve, loss, first, second)
        w = 2.0 * weights * kept[rows][..., None]  # both categories of a 2PL item
        return np.sum(w * value, axis=(1, 2)), a_const, point, slope, curve, d1, d2, w

    for _ in range(100):
        rows = np.flatnonzero(~done)
        if rows.size == 0:
            break
        ab = out[rows]
        value, a_const, point, slope, curve, d1, d2, w = parts(rows, ab)
        p1 = curve * (1.0 - curve)
        p2 = p1 * (1.0 - 2.0 * curve)
        lp = (-slope * point / a_const, -slope / a_const)
        second_lp = (2.0 * slope * point / a_const**2, slope / a_const**2, 0.0)
        grad = np.stack([np.sum(-w * d1 * p1 * x, axis=(1, 2)) for x in lp], axis=1)
        diff = target[rows] - curve
        ratio = np.where(np.abs(diff) > 1e-12, d1 / np.where(diff == 0.0, 1.0, diff), d2)
        exact, gauss = [], []
        for (r, c), curvature in zip(((0, 0), (0, 1), (1, 1)), second_lp, strict=True):
            product = lp[r] * lp[c]
            exact.append(
                np.sum(w * (d2 * p1**2 * product - d1 * (p2 * product + p1 * curvature)), (1, 2))
            )
            gauss.append(np.sum(w * ratio * p1**2 * product, axis=(1, 2)))
        h = np.stack(exact)
        positive = (h[0] > 0.0) & (h[0] * h[2] - h[1] ** 2 > 1e-12)
        h = np.where(positive, h, np.stack(gauss))
        det = h[0] * h[2] - h[1] ** 2
        step = (
            -np.stack(
                [h[2] * grad[:, 0] - h[1] * grad[:, 1], h[0] * grad[:, 1] - h[1] * grad[:, 0]],
                axis=1,
            )
            / det[:, None]
        )
        finished = np.max(np.abs(grad), axis=1) <= 1e-9
        scale = np.ones(rows.size)
        for _ in range(30):
            trial = ab + scale[:, None] * step
            good = trial[:, 0] > 0.0
            safe = np.where(good[:, None], trial, ab)
            good &= parts(rows, safe)[0] <= value * (1.0 + 1e-14)
            if np.all(good | finished):
                break
            scale = np.where(good, scale, 0.5 * scale)
        move = good & ~finished
        out[rows[move]] = trial[move]
        done[rows[finished]] = True
        if not np.any(move):
            break
    return out, done


def statistics(
    src: np.ndarray, tgt: np.ndarray, ab: np.ndarray, nodes: np.ndarray, weights: np.ndarray
) -> dict[str, np.ndarray]:
    """Return the three screening statistics (DESIGN.md §22), each ``(replication, item)``."""
    a_const, b_const = ab[:, :1], ab[:, 1:]
    slope = src[..., 0] / a_const
    intercept = src[..., 1] - slope * b_const
    log_ratio = np.log(np.abs(slope)) - np.log(np.abs(tgt[..., 0]))
    difference = -intercept / slope + tgt[..., 1] / tgt[..., 0]
    z = [np.apply_along_axis(robust_z, 1, x) for x in (log_ratio, difference)]

    gap = expit(slope[..., None] * nodes + intercept[..., None])
    gap -= expit(tgt[..., :1] * nodes + tgt[..., 1:])
    return {
        "robust_z": np.maximum(np.abs(z[0]), np.abs(z[1])),
        "displacement": np.abs(difference),
        "rmsd": np.sqrt(np.sum(weights * gap**2, axis=-1)),
    }


def link_from(
    src: np.ndarray,
    tgt: np.ndarray,
    kept: np.ndarray,
    start: np.ndarray,
    grid: tuple[np.ndarray, np.ndarray],
    options: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Squared link from ``start``, then the stages of the robust loss, as ``link()`` does."""
    ab, ok = solve(src, tgt, kept, start, grid)
    if options:
        loss = options["loss"]
        values = {"power": 1.0, "smoothing": 1e-3, "huber_scale": 0.03, **options}
        for stage in _continuation_stages(loss, values):
            ab, ok = solve(src, tgt, kept, ab, grid, loss, *np.asarray(stage))
    return ab, ok


def link_all(cond: Condition, src: np.ndarray, tgt: np.ndarray) -> dict[str, Any]:
    """Constants of every variant and the items each screening keeps, for a batch."""
    n_reps = src.shape[0]
    nodes, weights = _fitted_grid(template(), "all", 0)
    grid = (nodes, weights)
    everything = np.ones((n_reps, N_ITEMS), dtype=bool)
    links: dict[str, np.ndarray] = {}
    converged: dict[str, np.ndarray] = {}
    base, _ = solve(src, tgt, everything, np.tile([1.0, 0.0], (n_reps, 1)), grid)
    for name, options in LINKS.items():
        links[name], converged[name] = link_from(src, tgt, everything, base, grid, options)
    stable = everything.copy()
    stable[:, : cond["n_drift"]] = False
    links["oracle"], converged["oracle"] = solve(src, tgt, stable, base, grid)

    kept_items: dict[str, np.ndarray] = {}
    for name, (loss, statistic) in SCREENINGS.items():
        first = "squared" if loss == "squared" else "pseudo_huber_0.03"
        kept, ab, ok = everything.copy(), links[first], converged[first]
        for _ in range(MAX_ITER):
            value = statistics(src, tgt, ab, nodes, weights)[statistic]
            flagged = kept & (value > THRESHOLDS[statistic])
            active = flagged.any(axis=1) & (kept.sum(axis=1) > MIN_ITEMS)
            if not active.any():
                break
            worst = np.argmax(np.where(flagged, value, -np.inf), axis=1)
            kept[active, worst[active]] = False
            ab, ok = link_from(src, tgt, kept, ab, grid, LINKS[first])
        kept_items[name] = kept
        full = f"screen_{statistic}" if loss == "squared" else f"robust_screen_{statistic}"
        links[full], converged[full] = ab, ok
        if loss != "squared":
            full += "_squared"
            links[full], converged[full] = solve(src, tgt, kept, ab, grid)
    return {"links": links, "converged": converged, "kept": kept_items}


def check(src: np.ndarray, tgt: np.ndarray, batch: dict[str, Any], row: int) -> float:
    """Compare one replication with ``link()`` and ``screen_common_items()``."""
    source, target = with_parameters(src[row]), with_parameters(tgt[row])
    got: dict[str, fx.LinkResult] = {
        name: fx.link(source, target, method="haebara", **options)
        for name, options in LINKS.items()
    }
    for name, (loss, statistic) in SCREENINGS.items():
        screened = fx.screen_common_items(
            source, target, method="haebara", loss=loss, statistic=statistic, progress=False
        )
        robust = "" if loss == "squared" else "robust_"
        got[f"{robust}screen_{statistic}"] = screened.link
        kept = tuple(np.asarray(ITEMS)[batch["kept"][name][row]])
        if set(kept) != set(screened.kept_items):
            raise AssertionError(f"{name}: kept {kept}, not {screened.kept_items}")
    worst = max(
        float(np.max(np.abs(batch["links"][name][row] - [res.A, res.B])))
        for name, res in got.items()
    )
    if worst > 1e-7:
        raise AssertionError(f"constants differ by {worst}")
    return worst


def work(task: tuple[Condition, bool, list[int], int]) -> dict[str, Any]:
    """Run some replications of one condition; the first ``n_check`` through the public API too."""
    cond, fitted, reps, n_check = task
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FlexpyirtWarning)
        pairs = [generate(cond, rep) for rep in reps]
        if fitted:
            pairs = [
                (calibrate(s, [SEED, rep, 1]), calibrate(t, [SEED, rep, 2]))
                for rep, (s, t) in zip(reps, pairs, strict=True)
            ]
        src, tgt = np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs])
        batch = link_all(cond, src, tgt)
        batch["check"] = [check(src, tgt, batch, row) for row in range(n_check)]
    return batch


def summarize(cond: Condition, batches: list[dict[str, Any]]) -> Condition:
    """Bias and RMSE of (A, B) per variant, and what each screening removed."""
    n = cond["n_drift"]
    bias, rmse, squared_error, not_converged = {}, {}, {}, 0
    n_reps = 0
    for name in VARIANTS:
        error = np.concatenate([b["links"][name] for b in batches]) - np.array([TRUE_A, TRUE_B])
        n_reps = error.shape[0]
        bias[name] = np.round(error.mean(axis=0), 5).tolist()
        rmse[name] = np.round(np.sqrt((error**2).mean(axis=0)), 5).tolist()
        squared_error[name] = (error**2).sum(axis=1)
        not_converged += int(sum((~b["converged"][name]).sum() for b in batches))
    removed = {s: ~np.concatenate([b["kept"][s] for b in batches]) for s in SCREENINGS}
    # Paired comparison with the default robust loss: mean difference of the squared error of
    # (A, B) over its standard error; positive where the variant is worse than the default.
    versus = {}
    for name in VARIANTS:
        gap = squared_error[name] - squared_error["pseudo_huber_0.03"]
        se = gap.std(ddof=1) / np.sqrt(n_reps)
        versus[name] = round(float(gap.mean() / se), 1) if se > 0 else 0.0
    return {
        **cond,
        "n_reps": n_reps,
        "bias": bias,
        "rmse": rmse,
        "z_versus_default": versus,
        "drifted_removed": {s: round(float(r[:, :n].mean()), 4) for s, r in removed.items()}
        if n
        else None,
        "stable_removed": {s: round(float(r[:, n:].mean()), 4) for s, r in removed.items()},
        "not_converged": not_converged,
        "checked": sum(len(b["check"]) for b in batches),
        "largest_check_difference": max(x for b in batches for x in b["check"]),
    }


def main() -> None:
    """Run both parts and write ``drift.json``."""
    arguments = [int(x) for x in sys.argv[1:]]
    n_reps, n_fitted, n_workers = (*arguments, *(400, 200, 6)[len(arguments) :])
    parameters, fitted = conditions()
    jobs = [
        (cond, is_fitted, list(range(lo, min(lo + chunk, n))), int(lo <= chunk))
        for conds, is_fitted, n, chunk in (
            (fitted, True, n_fitted, 25),
            (parameters, False, n_reps, 200),
        )
        for cond in conds
        for lo in range(0, n, chunk)
    ]
    start = time.time()
    with ProcessPoolExecutor(n_workers, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(work, jobs))
    parts: dict[str, list[Condition]] = {"parameters": [], "fitted": []}
    for name, conds in (("parameters", parameters), ("fitted", fitted)):
        for cond in conds:
            mine = [
                r
                for job, r in zip(jobs, results, strict=True)
                if job[0] is cond and job[1] is (name == "fitted")
            ]
            if mine:
                parts[name].append(summarize(cond, mine))
    meta = {
        "script": "validation/simulation/robust_linking/drift.py",
        "flexpyirt": fx.__version__,
        "seed": SEED,
        "n_items": N_ITEMS,
        "true": [TRUE_A, TRUE_B],
        "n_persons_fitted": N_PERSONS,
        "seconds": round(time.time() - start),
        "n_workers": n_workers,
    }
    Path(__file__).with_name("drift.json").write_text(
        json.dumps({"meta": meta, **parts}, indent=1) + "\n"
    )
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
