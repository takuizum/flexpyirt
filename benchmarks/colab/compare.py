r"""Compare two raw ``run_flexpyirt.py`` outputs (e.g. a GPU run with its same-VM CPU baseline).

Prints a Markdown table per ``(case, se, mode)``: warm and cold seconds on both runs, the warm
speedup (baseline / candidate), iteration counts and :math:`|\Delta\log L|`. The fits must agree
to about the convergence tolerance whatever the backend (float64 everywhere), so a large
:math:`|\Delta\log L|` or a different iteration count points at a numerical problem on the
candidate backend, not at speed. See ``benchmarks/GPU.md``.

Run from the repository root::

    uv run python benchmarks/colab/compare.py BASELINE.json CANDIDATE.json [--out table.md]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _mode(rec: dict[str, Any]) -> str:
    if rec.get("anderson"):
        return "anderson"
    return "squarem" if rec["squarem"] else "plain"


def _label(meta: dict[str, Any]) -> str:
    kind = meta.get("device_kind") or meta.get("machine_label", "?")
    return f"{meta.get('jax_platforms', 'cpu')}: {kind}"


def _index(payload: dict[str, Any]) -> dict[tuple[str, str, str], dict[str, Any]]:
    return {(r["case"], r["se"], _mode(r)): r for r in payload["runs"]}


def compare(baseline: dict[str, Any], candidate: dict[str, Any]) -> str:
    """Return the Markdown comparison of ``candidate`` against ``baseline``."""
    base, cand = _index(baseline), _index(candidate)
    lines = [
        f"Baseline: `{_label(baseline['meta'])}`; candidate: `{_label(candidate['meta'])}`"
        + (
            f" (`warmup_dtype={candidate['meta']['settings']['warmup_dtype']}`)"
            if candidate["meta"]["settings"].get("warmup_dtype")
            else ""
        )
        + ".",
        "",
        "| case | SE | mode | base warm (s) | cand warm (s) | warm speedup | base cold (s) "
        "| cand cold (s) | iter base / cand | cand device peak (MiB) | abs dlogL |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for key in [k for k in base if k in cand]:
        b, c = base[key], cand[key]
        dev = c.get("device_peak_mb")
        iters = f"{b['n_iter']} / {c['n_iter']}"
        if c.get("n_warmup_iter"):
            iters = f"{b['n_iter']} / {c['n_warmup_iter']}+{c['n_iter']}"
        lines.append(
            "| "
            + " | ".join(
                [
                    key[0],
                    key[1],
                    key[2],
                    f"{b['warm_s']:.3f}",
                    f"{c['warm_s']:.3f}",
                    f"{b['warm_s'] / c['warm_s']:.2f}x",
                    f"{b['cold_s']:.2f}",
                    f"{c['cold_s']:.2f}",
                    iters,
                    "-" if dev is None else f"{dev:.0f}",
                    f"{abs(b['loglik'] - c['loglik']):.1e}",
                ]
            )
            + " |"
        )
    missing = sorted(set(base) ^ set(cand))
    if missing:
        lines += ["", f"Only in one file: {missing}"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    table = compare(
        json.loads(args.baseline.read_text(encoding="utf-8")),
        json.loads(args.candidate.read_text(encoding="utf-8")),
    )
    print(table, end="")
    if args.out is not None:
        args.out.write_text(table, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
