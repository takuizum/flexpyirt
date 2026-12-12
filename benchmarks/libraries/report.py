"""Merge the library timings into benchmarks/results/<stem>.{json,md,png}.

Inputs are the JSON files written by ``run_flexpyirt.py``, ``benchmarks/run_mirt.R``, ``run_r.R``
and ``run_python.py`` (all in this folder except ``run_mirt.R``)::

    uv run python benchmarks/libraries/report.py --stem 2026-12-12-apple-m3-libraries \
        --flexpyirt benchmarks/data/libraries_flexpyirt.json --mirt benchmarks/data/mirt_raw.json \
        --r benchmarks/data/libraries_r.json --mirt-py benchmarks/data/libraries_mirt_py.json \
        --irtorch benchmarks/data/libraries_irtorch.json --machine "Apple M3 (8 cores, 16 GB)"

All timings are without standard errors. A result is flagged when the package reports that it did
not converge or when its log-likelihood is more than ``LOGLIK_GAP`` below flexpyirt's.
"""

import argparse
import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LOGLIK_GAP = 0.5
CASES = [
    ("2pl_n1000_j20", "2PL (1000 × 20)"),
    ("2pl_n5000_j40", "2PL (5000 × 40)"),
    ("2pl_n20000_j40", "2PL (20000 × 40)"),
    ("grm4_n2000_j20", "GRM K=4 (2000 × 20)"),
    ("3pl_n5000_j30", "3PL (5000 × 30)"),
    ("twogroup_2pl_n6000_j30", "2-group 2PL (2×3000 × 30)"),
]
COLORS = {
    "flexpyirt": "#2a6fdb",
    "flexpyirt_squarem": "#86b2f0",
    "mirt_py": "#e0832b",
    "irtorch": "#c9a227",
    "mirt_r": "#2b9a66",
    "TAM": "#8e5bd0",
    "ltm": "#d0507a",
}


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text())


def collect(args: argparse.Namespace) -> tuple[list[dict], dict[str, dict[str, dict]], str]:
    """Return the libraries, their records by library and case, and the environment line."""
    flex = _load(args.flexpyirt)
    mirt = _load(args.mirt)
    r_libs = _load(args.r)
    mirt_py = _load(args.mirt_py)
    irtorch = _load(args.irtorch)
    records: dict[str, dict[str, dict]] = {key: {} for key in COLORS}
    for run in flex["runs"]:
        if run["se"] == "none":
            key = "flexpyirt_squarem" if run["squarem"] else "flexpyirt"
            records[key][run["case"]] = {**run, "converged": True}
    for run in mirt["runs"]:
        if run["se"] == "none" and run["algo"] == "default":
            records["mirt_r"][run["case"]] = {**run, "wall_s": run["elapsed_s"]}
    for run in r_libs["runs"] + mirt_py["runs"] + irtorch["runs"]:
        key = {"pymirt": "mirt_py"}.get(run["lib"], run["lib"])
        if "error" not in run:
            records[key][run["case"]] = run
    environment = (
        f"JAX {flex['meta']['jax']}; {mirt['meta']['r_version']}; "
        f"PyTorch {irtorch['meta'].get('torch', 'unknown')}"
    )
    libraries = [
        {"key": "flexpyirt", "label": f"flexpyirt {flex['meta']['flexpyirt']}"},
        {"key": "flexpyirt_squarem", "label": "flexpyirt (SQUAREM)"},
        {"key": "mirt_py", "label": f"mirt (Python) {mirt_py['meta']['mirt']}"},
        {"key": "irtorch", "label": f"IRTorch {irtorch['meta']['irtorch']}"},
        {"key": "mirt_r", "label": f"mirt (R) {mirt['meta']['mirt_version']}"},
        {"key": "TAM", "label": f"TAM {r_libs['meta']['TAM']}"},
        {"key": "ltm", "label": f"ltm {r_libs['meta']['ltm']}"},
    ]
    return libraries, records, environment


def flagged(record: dict, reference: float) -> bool:
    """Whether the run did not converge or stopped short of flexpyirt's log-likelihood."""
    return record.get("converged") is False or record["loglik"] < reference - LOGLIK_GAP


def cell(record: dict | None, field: str, reference: float) -> str:
    """Format one table cell; '—' when the package has no such model."""
    if record is None:
        return "—"
    return f"{record[field]:.3g}" + (" *" if flagged(record, reference) else "")


def write_markdown(
    path: Path, libraries: list[dict], records: dict, machine: str, environment: str
) -> None:
    """Write the results table."""
    reference = {case: records["flexpyirt"][case]["loglik"] for case, _ in CASES}
    header = "| Case | " + " | ".join(lib["label"] for lib in libraries) + " |"
    rule = "|---|" + "---:|" * len(libraries)
    lines = [
        f"# Benchmark results: IRT libraries ({machine})",
        "",
        f"Measured on {machine}. Without standard errors; the median of repeated warm runs "
        "(after a first call that imports, compiles and caches). `—`: the package has no such "
        f"model. `*`: did not converge, or the log-likelihood is more than {LOGLIK_GAP} below "
        "flexpyirt's (the fit did not reach the maximum).",
        "",
        "Settings: `TOL = 1e-4` and 61 quadrature points. flexpyirt, R mirt and TAM use 61 "
        "equally spaced points on `[-6, 6]`; mirt (Python), ltm and IRTorch take Gauss–Hermite "
        "points only. "
        "IRTorch has no tolerance (Adam with a learning-rate schedule) and uses quasi-Monte Carlo "
        "integration for the GRM and the 3PL, since it diverges with Gauss–Hermite points there. "
        "ltm runs with its default iterations. TAM has no graded response model; ltm and IRTorch "
        "have no multiple-group model. The two-group model in TAM splits the non-anchor items into "
        "group-specific items.",
        "",
        f"Environment: {environment}.",
        "",
        "## Wall time (seconds)",
        "",
        header,
        rule,
    ]
    for field, title in [("wall_s", None), ("cpu_s", "## CPU time (seconds, all threads)")]:
        if title:
            lines += ["", title, "", header, rule]
        for case, label in CASES:
            cells = [
                cell(records[lib["key"]].get(case), field, reference[case]) for lib in libraries
            ]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "## Log-likelihood minus flexpyirt's", "", header, rule]
    for case, label in CASES:
        cells = []
        for lib in libraries:
            record = records[lib["key"]].get(case)
            cells.append("—" if record is None else f"{record['loglik'] - reference[case]:+.2g}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n")


def plot(path: Path, libraries: list[dict], records: dict, machine: str) -> None:
    """Draw wall time and CPU time per case on a log scale."""
    reference = {case: records["flexpyirt"][case]["loglik"] for case, _ in CASES}
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    fig, axes = plt.subplots(1, 2, figsize=(14, 9), sharey=True)
    height = 0.115
    rows = np.arange(len(CASES))
    panels = [(axes[0], "wall_s", "Wall time (s)"), (axes[1], "cpu_s", "CPU time (s, all threads)")]
    for ax, field, title in panels:
        for i, lib in enumerate(libraries):
            for j, (case, _) in enumerate(CASES):
                y = rows[j] + (i - (len(libraries) - 1) / 2) * height
                record = records[lib["key"]].get(case)
                if record is None:
                    ax.text(1.2e-3, y, "not available", va="center", fontsize=7, color="#999")
                    continue
                bad = flagged(record, reference[case])
                color = COLORS[lib["key"]]
                ax.barh(
                    y,
                    record[field],
                    height=height * 0.9,
                    color=color,
                    hatch="///" if bad else None,
                    edgecolor="white" if bad else color,
                    linewidth=0,
                    label=lib["label"] if j == 0 else None,
                )
                text = f"{record[field]:.3g}" + (" *" if bad else "")
                ax.text(record[field] * 1.08, y, text, va="center", fontsize=6.5, color="#333")
        ax.set_xscale("log")
        ax.set_xlim(1e-3, 3e3)
        ax.set_title(title, fontsize=12, loc="left")
        ax.grid(axis="x", color="#ddd", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(rows, [label.replace(" (", "\n(") for _, label in CASES])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(
        f"IRT libraries: estimation time without SEs, warm runs ({machine})",
        fontsize=14,
        x=0.01,
        ha="left",
    )
    fig.text(
        0.01,
        0.075,
        f"* hatched: did not converge, or log-likelihood more than {LOGLIK_GAP} below "
        "flexpyirt's. IRTorch fits the GRM and the 3PL with quasi-Monte Carlo integration.",
        fontsize=8,
        color="#555",
    )
    fig.tight_layout(rect=(0, 0.09, 1, 0.96))
    fig.savefig(path, dpi=150)


def main() -> None:
    """Parse arguments and write the JSON, Markdown and PNG results."""
    parser = argparse.ArgumentParser()
    for name in ["flexpyirt", "mirt", "r", "mirt-py", "irtorch"]:
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--stem", default=f"{date.today().isoformat()}-libraries")
    parser.add_argument("--machine", required=True)
    parser.add_argument("--out-dir", default="benchmarks/results")
    args = parser.parse_args()
    libraries, records, environment = collect(args)
    out = Path(args.out_dir)
    merged = {
        "machine": args.machine,
        "environment": environment,
        "libraries": libraries,
        "records": records,
    }
    (out / f"{args.stem}.json").write_text(json.dumps(merged, indent=1))
    write_markdown(out / f"{args.stem}.md", libraries, records, args.machine, environment)
    plot(out / f"{args.stem}.png", libraries, records, args.machine)


if __name__ == "__main__":
    main()
