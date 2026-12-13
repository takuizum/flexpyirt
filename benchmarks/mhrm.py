"""Wall time of MH-RM (``fit(method=MHRM())``) against R mirt's ``method = "MHRM"``.

Both run their defaults, which are the same (150 burn-in cycles, 100 SEM cycles, at most 2000
stage-III cycles, ``tol = 1e-3``, 5 Metropolis steps per cycle), without standard errors, on
identical simulated response matrices. MH-RM is stochastic, so each case is fitted with several
keys (flexpyirt) and seeds (mirt) and the medians are reported.

A fit has two parts that are timed separately:

- the estimation (the MH-RM cycles), and
- the marginal log-likelihood of the result: quadrature in flexpyirt, a Monte Carlo estimate
  with 5000 draws in mirt (``Post`` in ``extract.mirt(m, "time")``).

Usage (from the repository root)::

    uv run python benchmarks/mhrm.py data
    uv run python benchmarks/mhrm.py run           # one fresh process per case
    Rscript benchmarks/mhrm_mirt.R                 # about 35 minutes; --cases <name>... for some
    uv run python benchmarks/mhrm.py report --stem 2026-12-12-mhrm

Raw CSV and JSON go to ``benchmarks/data/mhrm/`` (git-ignored); ``report`` writes
``benchmarks/results/<stem>.{json,md}``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "mhrm"
RESULTS = ROOT / "results"
# mirt's `iterations` counts stage III only; stages I and II add BURNIN + SEMCYCLES cycles.
N_STAGE12 = 250


@dataclass(frozen=True)
class Case:
    """One simulated dataset: ``n_factors`` factors with ``n_items / n_factors`` items each."""

    name: str
    label: str
    kind: Literal["confirmatory", "exploratory"]
    n_factors: int
    n_persons: int
    n_items: int
    n_categories: int
    seed: int


CASES = (
    Case("conf3_2pl_n2000", "3-factor 2PL", "confirmatory", 3, 2000, 30, 2, 20261212),
    Case("conf3_grm4_n2000", "3-factor GRM (K=4)", "confirmatory", 3, 2000, 30, 4, 20261215),
    Case("expl6_2pl_n2000", "exploratory 6-factor 2PL", "exploratory", 6, 2000, 24, 2, 20261216),
    Case("conf3_2pl_n10000", "3-factor 2PL", "confirmatory", 3, 10000, 30, 2, 20261213),
    Case("conf3_2pl_n50000", "3-factor 2PL", "confirmatory", 3, 50000, 30, 2, 20261214),
)


def simulate(case: Case) -> pd.DataFrame:
    """Simulate the responses of ``case`` (simple structure, slopes from U(1, 2)).

    Confirmatory cases have factor correlations 0.4. The exploratory case has independent
    factors and 0.3 added to every slope on the first factor.
    """
    rng = np.random.default_rng(case.seed)
    d, n, j = case.n_factors, case.n_persons, case.n_items
    per = j // d
    slopes = np.zeros((j, d))
    for m in range(d):
        slopes[m * per : (m + 1) * per, m] = rng.uniform(1.0, 2.0, per)
    if case.kind == "exploratory":
        slopes[:, 0] += 0.3
        cov = np.eye(d)
    else:
        cov = np.full((d, d), 0.4) + 0.6 * np.eye(d)
    theta = rng.multivariate_normal(np.zeros(d), cov, n)
    linear = theta @ slopes.T
    if case.n_categories == 2:
        intercepts = rng.normal(0.0, 1.0, j)
        y = (rng.random((n, j)) < 1.0 / (1.0 + np.exp(-(linear + intercepts)))).astype(int)
    else:
        steps = np.linspace(1.2, -1.2, case.n_categories - 1)
        intercepts = rng.normal(0.0, 0.5, j)[:, None] + steps[None, :]
        at_least = 1.0 / (1.0 + np.exp(-(linear[:, :, None] + intercepts[None])))
        y = (rng.random((n, j, 1)) < at_least).sum(axis=2)
    return pd.DataFrame(y, columns=[f"q{c:02d}" for c in range(1, j + 1)])


def write_data() -> None:
    """Write one CSV per case and ``manifest.json`` to ``benchmarks/data/mhrm/``."""
    DATA.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        simulate(case).to_csv(DATA / f"{case.name}.csv", index=False)
    (DATA / "manifest.json").write_text(json.dumps([asdict(c) for c in CASES], indent=1))
    print(f"wrote {len(CASES)} cases to {DATA}")


def run_case(case: Case, keys: list[int]) -> None:
    """Fit ``case`` in this process: the first fit is cold, then one warm fit per key."""
    import jax

    jax.config.update("jax_enable_x64", True)

    from flexpyirt import GRM, MHRM, Model, TwoPL, _mhrm, fit
    from flexpyirt.errors import FlexpyirtWarning

    data = pd.read_csv(DATA / f"{case.name}.csv")
    items = list(data.columns)
    item_model = TwoPL() if case.n_categories == 2 else GRM(case.n_categories)
    base = Model.uniform(item_model, items=items)
    if case.kind == "exploratory":
        model = base.with_exploratory_factors(case.n_factors)
    else:
        per = case.n_items // case.n_factors
        model = base.with_factors(
            {f"F{m + 1}": items[m * per : (m + 1) * per] for m in range(case.n_factors)}
        )

    # Time the log-likelihood of the result apart from the cycles.
    loglik_seconds = [0.0]
    result_loglik = _mhrm.result_loglik

    def timed_loglik(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        out = result_loglik(*args, **kwargs)
        loglik_seconds[0] = time.perf_counter() - start
        return out

    _mhrm.result_loglik = timed_loglik  # type: ignore[assignment]

    def one_fit(key: int, phase: str) -> dict[str, Any]:
        start = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FlexpyirtWarning)
            res = fit(model, data, method=MHRM(), key=jax.random.key(key), se=None)
        total = time.perf_counter() - start
        row = {
            "phase": phase,
            "key": key,
            "total_s": total,
            "loglik_s": loglik_seconds[0],
            "cycles": int(res.n_iter),
            "converged": bool(res.converged),
            "loglik": float(res.loglik),
        }
        print(case.name, row, flush=True)
        return row

    rows = [one_fit(keys[0], "cold")] + [one_fit(key, "warm") for key in keys]
    import flexpyirt

    out = {
        "flexpyirt_version": flexpyirt.__version__,
        "jax_version": jax.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "load_average": os.getloadavg()[0],
        "fits": rows,
    }
    (DATA / f"flexpyirt_{case.name}.json").write_text(json.dumps(out, indent=1))


def run(names: list[str], keys: list[int]) -> None:
    """Run each case in a fresh Python process (``JAX_PLATFORMS=cpu``)."""
    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    for name in names:
        cmd = [sys.executable, __file__, "run", "--cases", name, "--in-process"]
        subprocess.run([*cmd, "--keys", *map(str, keys)], check=True, env=env)


def _markdown(frame: pd.DataFrame) -> str:
    """Return ``frame`` as a GitHub Markdown table (no ``tabulate`` dependency)."""
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += [
        "| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)
    ]
    return "\n".join(lines)


def _summary(case: Case) -> dict[str, Any] | None:
    """Medians of one case over keys / seeds, or ``None`` if a raw file is missing."""
    flex_path = DATA / f"flexpyirt_{case.name}.json"
    mirt_path = DATA / f"mirt_{case.name}.json"
    if not (flex_path.exists() and mirt_path.exists()):
        return None
    flex = json.loads(flex_path.read_text())
    mirt = json.loads(mirt_path.read_text())
    cold = next(f for f in flex["fits"] if f["phase"] == "cold")
    warm = [f for f in flex["fits"] if f["phase"] == "warm"]
    fits = mirt["fits"]
    med = statistics.median
    flex_est = [f["total_s"] - f["loglik_s"] for f in warm]
    mirt_est = [f["mh_draws_s"] + f["mstep_s"] for f in fits]
    mirt_cycles = [f["iterations"] + N_STAGE12 for f in fits]
    return {
        "case": case.name,
        "label": case.label,
        "n_persons": case.n_persons,
        "n_items": case.n_items,
        "flexpyirt": {
            "cold_s": cold["total_s"],
            "warm_s": med(f["total_s"] for f in warm),
            "estimation_s": med(flex_est),
            "loglik_s": med(f["loglik_s"] for f in warm),
            "cycles": med(f["cycles"] for f in warm),
            "ms_per_cycle": 1e3 * med(s / f["cycles"] for s, f in zip(flex_est, warm, strict=True)),
            "converged": sum(f["converged"] for f in warm),
            "n_fits": len(warm),
            "load_average": flex["load_average"],
        },
        "mirt": {
            "total_s": med(f["total_s"] for f in fits),
            "estimation_s": med(mirt_est),
            "loglik_s": med(f["post_s"] for f in fits),
            "cycles": med(mirt_cycles),
            "ms_per_cycle": 1e3 * med(s / c for s, c in zip(mirt_est, mirt_cycles, strict=True)),
            "converged": sum(f["converged"] for f in fits),
            "n_fits": len(fits),
            "load_average": mirt["load_average"],
        },
        "versions": {
            "flexpyirt": flex["flexpyirt_version"],
            "jax": flex["jax_version"],
            "python": flex["python"],
            "platform": flex["platform"],
            "mirt": mirt["mirt_version"],
            "mirt_sha": mirt["mirt_sha"],
            "r": mirt["r_version"],
        },
    }


def report(stem: str) -> None:
    """Merge the raw JSON files into ``benchmarks/results/<stem>.{json,md}``."""
    rows = [s for s in map(_summary, CASES) if s is not None]
    if not rows:
        raise SystemExit(f"no raw results in {DATA}; run `mhrm.py run` and `mhrm_mirt.R` first")
    total, parts = [], []
    for r in rows:
        f, m = r["flexpyirt"], r["mirt"]
        head = {"case": r["case"], "model": r["label"], "N": r["n_persons"], "J": r["n_items"]}
        total.append(
            {
                **head,
                "flexpyirt cold (s)": f"{f['cold_s']:.1f}",
                "flexpyirt warm (s)": f"{f['warm_s']:.1f}",
                "mirt (s)": f"{m['total_s']:.1f}",
                "mirt / cold": f"{m['total_s'] / f['cold_s']:.1f}×",
                "mirt / warm": f"{m['total_s'] / f['warm_s']:.1f}×",
            }
        )
        parts.append(
            {
                "case": r["case"],
                "flexpyirt cycles (s)": f"{f['estimation_s']:.1f}",
                "mirt cycles (s)": f"{m['estimation_s']:.1f}",
                "ratio": f"{m['estimation_s'] / f['estimation_s']:.1f}×",
                "flexpyirt ms / cycle": f"{f['ms_per_cycle']:.1f}",
                "mirt ms / cycle": f"{m['ms_per_cycle']:.1f}",
                "flexpyirt n cycles": f"{f['cycles']:.0f}",
                "mirt n cycles": f"{m['cycles']:.0f}",
                "flexpyirt logLik (s)": f"{f['loglik_s']:.2f}",
                "mirt logLik (s)": f"{m['loglik_s']:.1f}",
                "converged": f"{f['converged']}/{f['n_fits']}, {m['converged']}/{m['n_fits']}",
                "load average": f"{f['load_average']:.0f}, {m['load_average']:.0f}",
            }
        )
    v = rows[0]["versions"]
    sha = f" ({v['mirt_sha'][:7]})" if v["mirt_sha"] else " (CRAN)"
    text = "\n".join(
        [
            "# MH-RM: flexpyirt vs. R `mirt`",
            "",
            f"flexpyirt {v['flexpyirt']} (JAX {v['jax']}, Python {v['python']}, CPU) and mirt "
            f"{v['mirt']}{sha} ({v['r']}) on {v['platform']}, by `benchmarks/mhrm.py` and "
            "`benchmarks/mhrm_mirt.R`. Both with their defaults (150 + 100 + at most 2000 "
            "cycles, `tol = 1e-3`, 5 Metropolis steps), no standard errors. Medians over the "
            "keys / seeds.",
            "",
            "## Total wall time of a fit",
            "",
            "Cold is the first fit of a fresh process (includes JAX compilation); warm is a "
            "later fit of the same process.",
            "",
            _markdown(pd.DataFrame(total)),
            "",
            "## Parts",
            "",
            "Cycles: all three stages (flexpyirt warm; mirt `MH_draws + Mstep`). logLik: the "
            "marginal log-likelihood of the result (quadrature in flexpyirt; Monte Carlo with "
            "5000 draws in mirt, `Post`). Converged and load average (1 minute, at the end of "
            "the case) are flexpyirt, mirt.",
            "",
            _markdown(pd.DataFrame(parts)),
            "",
        ]
    )
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{stem}.json").write_text(json.dumps(rows, indent=1) + "\n")
    (RESULTS / f"{stem}.md").write_text(text)
    print(text)


def main() -> None:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("data")
    rn = sub.add_parser("run")
    rn.add_argument("--cases", nargs="+", default=[c.name for c in CASES])
    rn.add_argument("--keys", nargs="+", type=int, default=[0, 1, 2])
    rn.add_argument("--in-process", action="store_true", help=argparse.SUPPRESS)
    rp = sub.add_parser("report")
    rp.add_argument("--stem", default=f"{time.strftime('%Y-%m-%d')}-mhrm")
    args = parser.parse_args()
    if args.command == "data":
        write_data()
    elif args.command == "report":
        report(args.stem)
    elif args.in_process:
        by_name = {c.name: c for c in CASES}
        for name in args.cases:
            run_case(by_name[name], args.keys)
    else:
        run(args.cases, args.keys)


if __name__ == "__main__":
    main()
