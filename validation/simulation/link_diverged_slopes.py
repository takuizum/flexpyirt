"""Warnings of a link about common items whose slope has diverged (DESIGN.md §47.26, #403).

Run from the repository root (about 10 minutes with 4 workers):

    uv run python validation/simulation/link_diverged_slopes.py [n_reps] [n_workers]

Writes ``link_diverged_slopes.json`` next to this file (committed). Each replication calibrates two
forms with the same items (true A = 1.1, B = 0.3) and links them with the moment methods and the
curve methods, with and without the rule for steps (``_step_items``), and again without the items
that the rule names. ``pairs`` lists every pair in which the rule finds an item that matters to the
method (moment methods, and curve methods that did not converge); ``slopes`` counts all estimated
slopes by size and by whether the rule finds them. ``search`` looks through more pairs of one
condition for the case of #403: moment links that gave no warning without the rule.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import tempfile
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from multiprocessing import get_context
from pathlib import Path
from typing import Any
from unittest import mock

# One thread per worker; read when JAX starts, in this process and in the spawned ones.
os.environ.setdefault(
    "XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
)
os.environ.setdefault("OMP_NUM_THREADS", "1")

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update(
    "jax_compilation_cache_dir", str(Path(tempfile.gettempdir()) / f"link-steps-{os.getuid()}")
)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from flexpyirt import (  # noqa: E402
    GRM,
    FitResult,
    Model,
    ThreePL,
    TwoPL,
    fit,
    link,
    link_multiple,
)
from flexpyirt.errors import FlexpyirtWarning, SpecificationError  # noqa: E402
from flexpyirt.linking import _extract_item_table, _fitted_grid, _step_items  # noqa: E402
from flexpyirt.priors import LogitNormalPrior  # noqa: E402

SEED = 50711
A_TRUE, B_TRUE = 1.1, 0.3
MOMENT = ("mean_mean", "mean_geometric_mean")
CURVE = ("haebara", "stocking_lord")
CONDITIONS = (
    ("3PL", 12, 300),
    ("3PL", 20, 300),
    ("3PL with a prior on g", 12, 200),
    ("3PL with a prior on g", 12, 300),
    ("3PL with a prior on g", 20, 300),
    ("3PL", 20, 1000),
    ("2PL", 12, 200),
    ("GRM", 12, 200),
)
SEARCH_CONDITION = 3
SEARCH_REPS = range(1000, 1800)
SIZES = (0.0, 5.0, 20.0, 100.0, 150.0, 200.0, 1e3, 1e6, math.inf)


def _calibrate(kind: str, n_items: int, n_persons: int, rng: np.random.Generator) -> list[Any]:
    a, b = rng.lognormal(0.2, 0.35, n_items), rng.normal(0.0, 1.1, n_items)
    items = [f"i{j}" for j in range(n_items)]
    g = 0.2 if kind.startswith("3PL") else 0.0
    item_model = {"2PL": TwoPL(), "GRM": GRM(n_categories=3)}.get(kind, ThreePL())
    model = Model.uniform(item_model, items=items)
    if "prior" in kind:
        model = model.prior(param="g", dist=LogitNormalPrior(-1.4, 0.5))
    fits = []
    for mean, sd in ((0.0, 1.0), (B_TRUE, A_TRUE)):
        theta = rng.normal(mean, sd, n_persons)[:, None]
        u = rng.random((n_persons, n_items))
        steps = (-0.7, 0.7) if kind == "GRM" else (0.0,)
        y = sum((u < g + (1 - g) / (1 + np.exp(-a * (theta - b - s)))).astype(int) for s in steps)
        fits.append(fit(model, pd.DataFrame(np.asarray(y), columns=items), progress=False))
    return fits


def _link(fits: list[FitResult], method: str, items: list[str]) -> dict[str, Any]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res: Any
        if method in MOMENT:
            forms = {"old": fits[0], "new": fits[1]}
            res = link_multiple(forms, method=method, items=items).links["new"]  # type: ignore[arg-type]
        else:
            res = link(fits[1], fits[0], method=method, items=items)  # type: ignore[arg-type]
    texts = [str(w.message) for w in caught if w.category is FlexpyirtWarning]
    return {"A": res.A, "A_se": res.A_se, "converged": res.converged, "warnings": texts}


def replicate(task: tuple[int, int]) -> dict[str, Any]:
    """Calibrate and link one pair of forms."""
    condition, rep = task
    kind, n_items, n_persons = CONDITIONS[condition]
    out: dict[str, Any] = {"condition": condition, "rep": rep, "slopes": [], "links": {}}
    warnings.simplefilter("ignore")
    try:
        fits = _calibrate(kind, n_items, n_persons, np.random.default_rng([SEED, condition, rep]))
    except SpecificationError:
        return {**out, "skipped": True}  # a category that nobody chose
    items = list(fits[0]._model.item_names)
    found = set()
    for res in fits:
        est, fid = _extract_item_table(res, "all")
        steps = _step_items(res, est, fid, items, _fitted_grid(res, "all", 0))
        found |= set(steps)
        out["slopes"] += [(abs(float(est[i][0])), i in steps) for i in items]
    out["steps"] = sorted(found)
    for method in CURVE if kind == "GRM" else MOMENT + CURVE:
        entry = {"with": _link(fits, method, items)}
        with mock.patch("flexpyirt.linking._step_items", lambda *_: []):
            entry["before"] = _link(fits, method, items)
        if found:
            entry["left_out"] = _link(fits, method, [i for i in items if i not in found])
        out["links"][method] = entry
    return out


def search(rep: int) -> dict[str, Any]:
    """Find moment links of one pair that gave no warning before although a slope diverged."""
    kind, n_items, n_persons = CONDITIONS[SEARCH_CONDITION]
    warnings.simplefilter("ignore")
    rng = np.random.default_rng([SEED, SEARCH_CONDITION, rep])
    try:
        fits = _calibrate(kind, n_items, n_persons, rng)
    except SpecificationError:
        return {"skipped": True, "links": []}
    slopes = [f.parameters.query("param == 'a'")["estimate"].abs().max() for f in fits]
    finite = all(np.all(np.isfinite(np.asarray(f.vcov))) for f in fits)
    links: list[dict[str, Any]] = []
    # A covariance matrix that is not finite gives a warning anyway.
    for method in MOMENT if finite and max(slopes) > 100.0 else ():
        items = list(fits[0]._model.item_names)
        with mock.patch("flexpyirt.linking._step_items", lambda *_: []):
            before = _link(fits, method, items)
        if not before["warnings"]:
            now = _link(fits, method, items)
            links.append({"rep": rep, "method": method, "largest_slope": max(slopes), **now})
    return {"links": links}


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Count the slopes and links, and list the pairs that the rule concerns."""
    done = [r for r in results if "skipped" not in r]
    slopes = [s for r in done for s in r["slopes"]]
    counts = []
    for low, high in pairwise(SIZES):
        inside = Counter(step for a, step in slopes if low <= a < high)
        counts.append({"from": low, "to": str(high), "all": inside.total(), "steps": inside[True]})
    pairs, table = [], []
    for method in MOMENT + CURVE:
        links = [(r, r["links"][method]) for r in done if method in r["links"]]
        moment = method in MOMENT
        named = [(r, x) for r, x in links if r["steps"] and (moment or not x["with"]["converged"])]
        silent = [x for _, x in named if not x["before"]["warnings"]]
        left_out = [abs(math.log(x["left_out"]["A"] / A_TRUE)) for _, x in named]
        table.append(
            {
                "method": method,
                "links": len(links),
                "not_converged": sum(not x["with"]["converged"] for _, x in links),
                "not_converged_without_a_step": sum(
                    not x["with"]["converged"] and not r["steps"] for r, x in links
                ),
                "step_matters": len(named),
                "no_warning_before": len(silent),
                "no_warning_now": sum(not x["with"]["warnings"] for _, x in named),
                "every_step_named_now": sum(
                    all(f"'{i}'" in " ".join(x["with"]["warnings"]) for i in r["steps"])
                    for r, x in named
                ),
                "max_abs_log_A_error_without_the_steps": max(left_out, default=0.0),
                "new_warning_without_a_step": sum(
                    len(x["with"]["warnings"]) != len(x["before"]["warnings"])
                    for r, x in links
                    if not r["steps"]
                ),
                "silent_and_A_off_by_a_factor_of_2": sum(
                    not x["with"]["warnings"]
                    and not abs(math.log(max(x["with"]["A"], 1e-300) / A_TRUE)) < math.log(2.0)
                    for _, x in links
                ),
            }
        )
        for r, x in named:
            row = {
                "condition": " ".join(map(str, CONDITIONS[r["condition"]])),
                "rep": r["rep"],
                "method": method,
                "steps": r["steps"],
                "largest_slope": max(a for a, _ in r["slopes"]),
                "warned_before": bool(x["before"]["warnings"]),
            }
            for key in ("with", "left_out"):
                row[key] = {k: x[key][k] for k in ("A", "A_se")}
            pairs.append(row)
    return {"skipped": len(results) - len(done), "slopes": counts, "links": table, "pairs": pairs}


def main() -> None:
    """Run every condition and write the summary."""
    n_reps = int(sys.argv[1]) if len(sys.argv) > 1 else 80
    n_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    tasks = [(c, r) for r in range(n_reps) for c in range(len(CONDITIONS))]
    with ProcessPoolExecutor(n_workers, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(replicate, tasks, chunksize=4))
        searched = list(pool.map(search, SEARCH_REPS, chunksize=4))
    summary = {"seed": SEED, "n_reps": n_reps, "conditions": CONDITIONS, **summarize(results)}
    summary["search"] = {
        "condition": CONDITIONS[SEARCH_CONDITION],
        "pairs": sum("skipped" not in r for r in searched),
        "links": [x for r in searched for x in r["links"]],
    }
    path = Path(__file__).with_suffix(".json")
    text = re.sub(r"-?Infinity|NaN", "null", json.dumps(summary, indent=1))
    path.write_text(text + "\n")
    print(json.dumps({k: summary[k] for k in ("skipped", "slopes", "links", "search")}, indent=1))


if __name__ == "__main__":
    main()
