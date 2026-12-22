"""Compare regenerated mirt references with the committed ones (VALIDATION.md, mirt versions).

Walks two directories of reference JSON (``tests/reference/*.json``) leaf by leaf and reports every
number that moved by more than the drift tolerance of its kind, every structural change (keys or
array lengths added / removed, a number that became ``null`` or ``"Inf"``) and every file added or
removed. ``meta`` blocks (versions, SHAs) and run diagnostics (timings, iteration counts, optimizer
exit codes: keys matching ``seconds``, ``iterations``, ``nlm_code``) are not compared.

Drift tolerances, from the tolerance table of VALIDATION.md (the strictest entry of each kind, so a
change that could move a comparison test is always reported):

- standard errors, variances of estimators (key contains ``se`` as a word, ``vcov``):
  ``1e-3`` relative;
- log-likelihoods and fit statistics (key contains ``loglik``, ``log_lik``, ``logpost``,
  ``log_post``, ``log_prior``, ``aic``, ``bic``, ``m2``, ``deviance``): ``1e-6`` relative;
- everything else (parameters, latent moments, scores, probabilities, information):
  ``1e-5`` absolute plus ``1e-6`` relative.

Triage. With ``--baseline`` (references regenerated with the *committed* mirt on the same machine
as ``--new``), every difference from the committed JSON is split by cause: ``mirt`` when the
baseline and new regenerations differ too, ``machine`` (BLAS, random starts, optimizer bounds) when
they agree. With ``--logs`` (the ``LOG_DIR`` of ``run_references.sh``) the failed scripts are
listed with their R error: a failed script leaves its committed files in place, which would
otherwise read as "no drift".

Usage::

    uv run python scripts/compare_references.py --base <committed dir> --new tests/reference \
        [--baseline <dir>] [--logs <dir>] [--report drift.md]

Exits with status 1 when anything drifted (with ``--baseline``: anything caused by mirt) or a file
was added or removed, 0 otherwise. Failed scripts do not change the status; ``run_references.sh``
reports them with its own.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SE_KEY = re.compile(r"(^|[_.])se($|[_.\d])|vcov|^se\d", re.IGNORECASE)
FIT_KEY = re.compile(
    r"loglik|log_lik|logpost|log_post|log_prior|logprior|aic|bic|(^|_)m2|deviance", re.IGNORECASE
)
SKIP_KEYS = {"meta"}
NOISE_KEY = re.compile(r"seconds|iterations|nlm_code", re.IGNORECASE)

SE_RTOL = 1e-3
FIT_RTOL = 1e-6
ATOL = 1e-5
RTOL = 1e-6


@dataclass
class FileReport:
    """Differences found in one reference file."""

    name: str
    compared: int = 0
    drifts: list[tuple[str, Any, Any, float]] = field(default_factory=list)
    structural: list[str] = field(default_factory=list)
    #: Paths that differ from the committed file but not between the baseline and new runs.
    machine: set[str] = field(default_factory=set)

    @property
    def changed(self) -> bool:
        """Whether anything in this file drifted."""
        return bool(self.drifts or self.structural)

    def paths(self) -> list[str]:
        """Paths of every difference, numeric and structural."""
        return [d[0] for d in self.drifts] + [_structural_path(item) for item in self.structural]

    @property
    def n_mirt(self) -> int:
        """Differences not explained by the machine (all of them without a baseline)."""
        return sum(path not in self.machine for path in self.paths())

    def kinds(self) -> Counter[str]:
        """Count the numeric drifts by kind (``se``, ``fit``, ``value``)."""
        return Counter(_tolerance(d[0])[2] for d in self.drifts)


def _structural_path(item: str) -> str:
    return item.split(": ", 1)[0]


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if value in ("Inf", "-Inf", "NaN", "NA"):
        return float(value.replace("NA", "nan").replace("Inf", "inf"))
    return None


def _tolerance(path: str) -> tuple[float, float, str]:
    keys = [k for k in path.split("/") if k and not k.isdigit()]
    last = keys[-1] if keys else ""
    if any(SE_KEY.search(k) for k in keys[-2:]):
        return 0.0, SE_RTOL, "se"
    if FIT_KEY.search(last):
        return 0.0, FIT_RTOL, "fit"
    return ATOL, RTOL, "value"


def _compare(base: Any, new: Any, path: str, report: FileReport) -> None:
    if isinstance(base, dict) and isinstance(new, dict):
        for key in sorted(set(base) | set(new)):
            if key in SKIP_KEYS or NOISE_KEY.search(key):
                continue
            sub = f"{path}/{key}"
            if key not in new:
                report.structural.append(f"{sub}: removed")
            elif key not in base:
                report.structural.append(f"{sub}: added")
            else:
                _compare(base[key], new[key], sub, report)
        return
    if isinstance(base, list) and isinstance(new, list):
        if len(base) != len(new):
            report.structural.append(f"{path}: length {len(base)} -> {len(new)}")
            return
        for i, (b, n) in enumerate(zip(base, new, strict=True)):
            _compare(b, n, f"{path}/{i}", report)
        return
    b_num, n_num = _as_number(base), _as_number(new)
    if b_num is None or n_num is None:
        if base != new:
            report.structural.append(f"{path}: {base!r} -> {new!r}")
        return
    report.compared += 1
    if math.isnan(b_num) and math.isnan(n_num):
        return
    if math.isinf(b_num) or math.isinf(n_num) or math.isnan(b_num) or math.isnan(n_num):
        if b_num != n_num:
            report.structural.append(f"{path}: {base!r} -> {new!r}")
        return
    diff = abs(n_num - b_num)
    if diff == 0.0:  # most numbers: skip the pattern matching of the path
        return
    atol, rtol, _ = _tolerance(path)
    if diff > atol + rtol * abs(b_num):
        report.drifts.append((path, base, new, diff / max(abs(b_num), 1e-300)))


def compare_dirs(base_dir: Path, new_dir: Path) -> tuple[list[FileReport], list[str], list[str]]:
    """Compare every ``*.json`` of two reference directories.

    Parameters
    ----------
    base_dir : Path
        Committed references.
    new_dir : Path
        Regenerated references.

    Returns
    -------
    reports : list of FileReport
        One report per file present in both directories.
    added, removed : list of str
        Files only in ``new_dir`` / only in ``base_dir``.
    """
    base = {p.name: p for p in base_dir.glob("*.json")}
    new = {p.name: p for p in new_dir.glob("*.json")}
    reports = []
    for name in sorted(set(base) & set(new)):
        report = FileReport(name)
        _compare(json.loads(base[name].read_text()), json.loads(new[name].read_text()), "", report)
        reports.append(report)
    return reports, sorted(set(new) - set(base)), sorted(set(base) - set(new))


def attribute_causes(reports: list[FileReport], baseline_dir: Path, new_dir: Path) -> None:
    """Mark in each report the differences that the baseline regeneration reproduces.

    Parameters
    ----------
    reports : list of FileReport
        Comparison of the committed references with the new ones, updated in place.
    baseline_dir : Path
        References regenerated with the committed mirt on the machine that wrote ``new_dir``.
    new_dir : Path
        References regenerated with the new mirt.
    """
    for report in reports:
        baseline, new = baseline_dir / report.name, new_dir / report.name
        if not report.changed or not baseline.exists():
            continue
        between = FileReport(report.name)
        _compare(json.loads(baseline.read_text()), json.loads(new.read_text()), "", between)
        report.machine = set(report.paths()) - set(between.paths())


def _provenance(directory: Path) -> str:
    """Versions of mirt recorded in the files of a directory, with the number of files of each."""
    count: Counter[str] = Counter()
    for path in directory.glob("*.json"):
        meta = json.loads(path.read_text()).get("meta", {})
        if meta.get("mirt_sha"):
            count[f"mirt {meta.get('mirt_version')} ({str(meta['mirt_sha'])[:7]})"] += 1
    return ", ".join(f"{key}: {n} files" for key, n in count.most_common()) or "unknown"


def failed_scripts(log_dir: Path, *, max_lines: int = 6) -> list[tuple[str, str]]:
    """Name and R error of every script that ``status.tsv`` of ``log_dir`` records as failed."""
    failed = []
    for line in (log_dir / "status.tsv").read_text().splitlines():
        name, status = line.split("\t")[:2]
        if status != "failed":
            continue
        log = log_dir / f"{name}.log"
        lines = log.read_text(errors="replace").splitlines() if log.exists() else []
        start = next((i for i, text in enumerate(lines) if text.startswith("Error")), None)
        excerpt = lines[start : start + max_lines] if start is not None else lines[-max_lines:]
        failed.append((name, "\n".join(excerpt)))
    return sorted(failed)


def _summary(changed: list[FileReport], *, with_baseline: bool) -> list[str]:
    head = "| file | parameters / values | SE | fit | structural | max rel. |"
    rule = "|---|---|---|---|---|---|"
    if with_baseline:
        head += " from mirt | from machine |"
        rule += "---|---|"
    lines = ["", "### Summary", "", head, rule]
    for r in sorted(changed, key=lambda r: (-r.n_mirt, r.name)):
        kinds = r.kinds()
        worst = max((d[3] for d in r.drifts), default=0.0)
        row = (
            f"| `{r.name}` | {kinds['value']} | {kinds['se']} | {kinds['fit']} "
            f"| {len(r.structural)} | {worst:.3g} |"
        )
        if with_baseline:
            row += f" {r.n_mirt} | {len(r.machine)} |"
        lines.append(row)
    return lines


def format_report(
    reports: list[FileReport],
    added: list[str],
    removed: list[str],
    *,
    base_dir: Path,
    new_dir: Path,
    log_dir: Path | None = None,
    with_baseline: bool = False,
    max_rows: int = 15,
) -> str:
    """Format the comparison as Markdown."""
    changed = [r for r in reports if r.changed]
    lines = ["## mirt reference drift", ""]
    lines += [
        f"- committed: {_provenance(base_dir)}",
        f"- after regeneration: {_provenance(new_dir)} (a file still at the committed commit was "
        "not rewritten)",
    ]
    lines += [
        f"- files compared: {len(reports)}; changed: {len(changed)}; "
        f"added: {len(added)}; removed: {len(removed)}",
        f"- tolerances: SE {SE_RTOL:g} rel., log-likelihood / fit {FIT_RTOL:g} rel., "
        f"other values {ATOL:g} abs. + {RTOL:g} rel.",
        "",
    ]
    for name in added:
        lines.append(f"- added: `{name}`")
    for name in removed:
        lines.append(f"- removed: `{name}`")
    failed = failed_scripts(log_dir) if log_dir is not None else []
    if failed:
        lines += ["", f"### {len(failed)} failed script(s) (their files are not compared)", ""]
        for name, excerpt in failed:
            lines += [f"`{name}`:", "", "```", excerpt, "```", ""]
    if changed:
        lines += _summary(changed, with_baseline=with_baseline)
        # Files mirt changed come first, so a truncated report keeps them.
        changed = sorted(changed, key=lambda r: (-r.n_mirt, r.name))
    for report in changed:
        worst = max((d[3] for d in report.drifts), default=0.0)
        lines += [
            "",
            f"### `{report.name}`: {len(report.drifts)} of {report.compared} numbers drifted "
            f"(max rel. {worst:.3g}), {len(report.structural)} structural",
            "",
        ]
        if report.drifts:
            lines += ["| path | committed | regenerated | rel. diff |", "|---|---|---|---|"]
            ordered = sorted(report.drifts, key=lambda d: (d[0] in report.machine, -d[3]))
            for path, b, n, rel in ordered[:max_rows]:
                mark = " (machine)" if path in report.machine else ""
                lines.append(f"| `{path}`{mark} | {b!r} | {n!r} | {rel:.3g} |")
            if len(report.drifts) > max_rows:
                lines.append(f"| ... {len(report.drifts) - max_rows} more | | | |")
        for item in report.structural[:max_rows]:
            lines.append(f"- `{item}`")
        if len(report.structural) > max_rows:
            lines.append(f"- ... {len(report.structural) - max_rows} more")
    if not changed and not added and not removed and not failed:
        lines.append("No drift.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Run the comparison from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", type=Path, required=True, help="committed references")
    parser.add_argument("--new", type=Path, required=True, help="regenerated references")
    parser.add_argument(
        "--baseline", type=Path, help="references regenerated with the committed mirt"
    )
    parser.add_argument("--logs", type=Path, help="LOG_DIR of run_references.sh")
    parser.add_argument("--report", type=Path, help="write the Markdown report here")
    args = parser.parse_args(argv)
    reports, added, removed = compare_dirs(args.base, args.new)
    if args.baseline is not None:
        attribute_causes(reports, args.baseline, args.new)
    text = format_report(
        reports,
        added,
        removed,
        base_dir=args.base,
        new_dir=args.new,
        log_dir=args.logs,
        with_baseline=args.baseline is not None,
    )
    if args.report is not None:
        args.report.write_text(text)
    sys.stdout.write(text)
    drifted = any(r.n_mirt for r in reports) or bool(added or removed)
    return 1 if drifted else 0


if __name__ == "__main__":
    raise SystemExit(main())
