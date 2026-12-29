r"""Design study: EM without the expected-count table (DESIGN.md §4.2, #283).

Not a benchmark of flexpyirt. For item models linear in :math:`\boldsymbol\theta` (2PL, GPCM) and
complete responses, times one EM iteration (E-step, item and latent M-step) with the table
:math:`\bar r_{jkq}` and with the moments :math:`\sum_pc_p1[y_{pj}=k]\bar{\boldsymbol\theta}_p`, on
the same data and nodes. The two programs run alternately in one process, so a change of load
hits both; the script prints the load average before and after each case. ``temp`` is the size of
XLA's temporary buffers (``memory_analysis``), ``diff`` the largest difference between the two
estimates after the same number of iterations.

Usage (one process per core set; pin with taskset on a shared machine)::

    taskset -c 0-7 uv run python studies/table_free_em.py --cases small
    taskset -c 0-7 uv run python studies/table_free_em.py --cases large
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from flexpyirt import GPCM, Model, Normal, Quadrature, TwoPL, _core  # noqa: E402
from flexpyirt._compile import compile_problem, prepare  # noqa: E402

# (factors, items, persons, points (None = the default product grid), categories, EM iterations,
# groups)
Case = tuple[int, int, int, int | None, int, int, int]
CASES: dict[str, list[Case]] = {
    "small": [
        (1, 40, 20_000, None, 2, 30, 1),
        (1, 40, 5_000, None, 2, 60, 1),
        (1, 20, 5_000, None, 5, 60, 1),
        (2, 20, 5_000, None, 2, 10, 1),
        (2, 20, 5_000, None, 5, 10, 1),
        (3, 15, 2_000, None, 2, 5, 1),
        (3, 30, 2_000, None, 2, 5, 1),
        (3, 60, 5_000, None, 5, 3, 1),
    ],
    "other": [
        (1, 10, 500, None, 2, 200, 1),
        (2, 10, 500, None, 2, 40, 1),
        (1, 40, 5_000, None, 2, 40, 2),
        (1, 40, 20_000, None, 2, 10, 50),
        (3, 30, 4_000, None, 2, 4, 2),
        (5, 15, 2_000, 5_000, 2, 4, 1),
    ],
    "large": [
        (4, 20, 2_000, 5_000, 2, 4, 1),
        (4, 40, 2_000, 5_000, 5, 4, 1),
        (5, 25, 2_000, 5_000, 2, 4, 1),
        (5, 50, 2_000, 5_000, 2, 4, 1),
        (5, 50, 2_000, 20_000, 2, 2, 1),
        (5, 50, 2_000, 20_000, 5, 2, 1),
        (5, 100, 5_000, 20_000, 2, 1, 1),
    ],
}


def _problem(
    d: int, j: int, n: int, points: int | None, k: int, groups: int = 1
) -> tuple[_core.CompiledProblem, jax.Array]:
    """Independent-cluster test with ``j`` items on ``d`` factors, correlations free."""
    rng = np.random.default_rng(283)
    own = np.arange(j) % d
    slopes = np.zeros((j, d))
    slopes[np.arange(j), own] = rng.uniform(0.8, 2.0, j)
    steps = np.concatenate([[0.0], np.linspace(0.5, -0.5, k - 1)])
    z = rng.standard_normal((n, d)) @ slopes.T + (rng.normal(0, 1, j) if k == 2 else 0.0)
    logits = np.arange(k) * z[..., None] + (steps if k > 2 else 0.0)
    y = np.argmax(logits + rng.gumbel(size=logits.shape), axis=-1)
    items = [f"i{i:03d}" for i in range(j)]
    model = Model.uniform(TwoPL() if k == 2 else GPCM(n_categories=k), items=items)
    if d > 1:
        factors = {f"F{m + 1}": [items[i] for i in range(j) if own[i] == m] for m in range(d)}
        model = model.with_factors(factors, correlated=True)
    labels = None
    if groups > 1:
        labels = np.array([f"g{g}" for g in range(groups)])[np.arange(n) % groups]
        latents = {f"g{g}": Normal.free() if g else Normal.standard() for g in range(groups)}
        model = model.with_groups(latents).equal_across_groups(items=None)
    quadrature = Quadrature.default(d) if points is None else Quadrature.qmc(points)
    prep = prepare(model, pd.DataFrame(y, columns=items), group=labels, item_names=None, table=None)
    comp = compile_problem(model, prep.y, prep.group, prep.table, quadrature)
    return comp.problem, jnp.asarray(comp.eta0)


def _compile(prob: _core.CompiledProblem, eta: jax.Array, n_iter: int) -> Any:
    """Compile ``n_iter`` EM iterations."""

    def run(p: _core.CompiledProblem, e: jax.Array) -> _core.EMResult:
        return _core.em(p, e, tol=0.0, max_iter=n_iter, n_newton=3)

    return jax.jit(run).lower(prob, eta).compile()


def _time(fn: Callable[..., Any], *args: Any) -> float:
    start = time.perf_counter()
    jax.block_until_ready(fn(*args))
    return time.perf_counter() - start


def main() -> None:
    """Time both programs on every case and print one JSON line per case."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", choices=sorted(CASES), default="small")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    for case in CASES[args.cases]:
        d, j, n, points, k, n_iter, groups = case
        prob, eta = _problem(d, j, n, points, k, groups)
        load = os.getloadavg()[0]
        compiled, compile_s = {}, {}
        problems = {"table": prob, "moments": replace(prob, moments=True)}
        for name, problem in problems.items():
            start = time.perf_counter()
            compiled[name] = _compile(problem, eta, n_iter)
            compile_s[name] = time.perf_counter() - start
            _time(compiled[name], problem, eta)
        times: dict[str, list[float]] = {"table": [], "moments": []}
        for _ in range(args.repeats):
            for name, fn in compiled.items():
                times[name].append(_time(fn, problems[name], eta))
        ms = {name: 1e3 * min(t) / n_iter for name, t in times.items()}
        a, b = (compiled[name](problems[name], eta) for name in ("table", "moments"))
        temp = {k: c.memory_analysis().temp_size_in_bytes / 2**20 for k, c in compiled.items()}
        row = {
            "D": d,
            "J": j,
            "K": k,
            "G": groups,
            "P": int(prob.y.shape[0]),
            "Q": int(prob.nodes.shape[0]),
            "ms_table": round(ms["table"], 2),
            "ms_moments": round(ms["moments"], 2),
            "ratio": round(ms["moments"] / ms["table"], 2),
            "temp_mib_table": round(temp["table"]),
            "temp_mib_moments": round(temp["moments"]),
            "compile_s": [round(compile_s["table"], 2), round(compile_s["moments"], 2)],
            "diff": float(jnp.max(jnp.abs(a.eta - b.eta))),
            "diff_loglik": float(jnp.abs(a.loglik - b.loglik)),
            "load": [round(load, 1), round(os.getloadavg()[0], 1)],
            "cpus": len(os.sched_getaffinity(0)),
        }
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
