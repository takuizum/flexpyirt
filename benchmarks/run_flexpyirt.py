"""Benchmark flexpyirt wall time (cold and warm) across models, SQUAREM, and SE options.

Each ``(case, squarem, se)`` combination is executed in a fresh Python subprocess with
``JAX_PLATFORMS`` set to ``--platform`` (default ``cpu``; ``cuda`` or ``tpu`` on an accelerator,
see ``benchmarks/GPU.md``) so that the **cold** call genuinely includes first-time JAX/XLA
compilation and cannot reuse another configuration's in-process JIT cache. Subsequent calls in
the same subprocess measure **warm** wall time (median of ``--repeats``, default 3).

Run from the repository root::

    uv run python benchmarks/run_flexpyirt.py
    uv run python benchmarks/run_flexpyirt.py --quick
    uv run python benchmarks/run_flexpyirt.py --warmup-dtype float32  # BAEM(warmup_dtype=...)
    uv run python benchmarks/run_flexpyirt.py --platform cuda  # on a CUDA GPU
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
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any, Literal

# Allow both `python benchmarks/run_flexpyirt.py` and `python -m benchmarks.run_flexpyirt`.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.data import (  # noqa: E402
    CASES_BY_NAME,
    DEFAULT_DATA_DIR,
    BenchmarkCase,
    generate_datasets,
    mirt_blocks,
    resolve_cases,
)

DEFAULT_OUT_PATH = DEFAULT_DATA_DIR / "flexpyirt_raw.json"
DEFAULT_TOL = 1e-4
DEFAULT_MAX_ITER = 2000
DEFAULT_N_POINTS = 61
DEFAULT_THETA_LIM = (-6.0, 6.0)
DEFAULT_WARM_REPEATS = 3

SEArg = Literal["none", "oakes"]


def _cpu_model() -> str:
    """Return a human-readable CPU model string."""
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            if out:
                return out
        except OSError:
            pass
    elif sys.platform.startswith("linux"):
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    _, _, value = line.partition(":")
                    if value.strip():
                        return value.strip()
    return platform.processor() or platform.machine()


def _ram_gb() -> float | None:
    """Return installed physical RAM in GiB if available."""
    if sys.platform == "darwin":
        try:
            raw = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
            return round(int(raw) / (1024**3), 2)
        except (OSError, ValueError):
            return None
    if sys.platform.startswith("linux"):
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(int(parts[1]) / (1024**2), 2)
    return None


def _machine_label() -> str:
    """Return a short label for the result file name, derived from the CPU model.

    The hostname is deliberately not recorded: results are committed to a public repository.
    """
    raw = _cpu_model().lower()
    for noise in ("(r)", "(tm)", "cpu", "processor", "@"):
        raw = raw.replace(noise, " ")
    words = [w for w in raw.replace("-", " ").split() if w.isalnum() and "ghz" not in w]
    label = "-".join(words[:4])
    return label or platform.machine().lower() or "machine"


def _build_spec(case: BenchmarkCase) -> Any:
    from flexpyirt import GRM, Model, Normal, ThreePL, TwoPL

    items = case.item_names
    if case.model == "2pl":
        return Model.uniform(TwoPL(), items=items)
    if case.model == "grm":
        return Model.uniform(GRM(n_categories=case.n_categories), items=items)
    if case.model == "3pl":
        return Model.uniform(ThreePL(), items=items)
    if case.model == "twogroup_2pl":
        return (
            Model.uniform(TwoPL(), items=items)
            .with_groups(ref=Normal.standard(), focal=Normal.free())
            .equal_across_groups(items=case.anchors)
        )
    if case.model == "manygroups_2pl":
        groups = case.group_names
        latents = {groups[0]: Normal.standard()} | {g: Normal.free() for g in groups[1:]}
        return (
            Model.uniform(TwoPL(), items=items)
            .with_groups(latents)
            .equal_across_groups(items=case.anchors)
        )
    if case.model == "mirt_2pl":
        return Model.uniform(TwoPL(), items=items).with_factors(mirt_blocks(case))
    raise ValueError(f"Unknown model kind: {case.model}")


def _peak_rss_mb() -> float:
    """Return this process's peak resident set size in MiB (``ru_maxrss``)."""
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is in bytes on macOS and in KiB on Linux.
    return float(peak) / (1024.0**2 if sys.platform == "darwin" else 1024.0)


PLATFORMS = ("cpu", "cuda", "tpu")
"""Values of ``--platform`` (passed to JAX as ``JAX_PLATFORMS``)."""


def _device_peak_mb() -> float | None:
    """Return the peak bytes in use on the first JAX device in MiB, if the backend reports it.

    GPU and TPU backends report ``peak_bytes_in_use`` through ``Device.memory_stats()``; the CPU
    backend returns ``None`` (its memory is in ``peak_rss_mb``).
    """
    import jax

    stats = jax.devices()[0].memory_stats()
    if not stats or "peak_bytes_in_use" not in stats:
        return None
    return float(stats["peak_bytes_in_use"]) / 1024.0**2


def _run_worker(
    case_name: str,
    *,
    data_dir: Path,
    squarem: bool,
    se_arg: SEArg,
    warm_repeats: int,
    anderson: bool = False,
    tol: float,
    max_iter: int,
    quadpts: int,
    theta_lim: tuple[float, float],
    warmup_dtype: str | None = None,
    jax_platform: str = "cpu",
) -> dict[str, Any]:
    """Execute one cold + ``warm_repeats`` warm fits inside the current (fresh) process."""
    os.environ["JAX_PLATFORMS"] = jax_platform
    import jax

    jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]

    import numpy as np
    import pandas as pd

    from flexpyirt import BAEM, Quadrature, fit

    case = CASES_BY_NAME[case_name]
    df = pd.read_csv(data_dir / f"{case.name}.csv")
    if case.n_groups > 1:
        group: Any = df["group"].to_numpy()
        resp = df.drop(columns=["group"])
    else:
        group = None
        resp = df

    spec = _build_spec(case)
    method = BAEM(
        tol=tol,
        max_iter=max_iter,
        squarem=squarem and not anderson,
        anderson=anderson,
        warmup_dtype=warmup_dtype,  # type: ignore[arg-type]
    )
    # Multidimensional cases keep the default product grid (31 points per dimension for 2 factors,
    # 15 for 3 on [-6, 6], as mirt's select_quadpts); 61 points per dimension would be 61^D nodes.
    quad = Quadrature.equispaced(quadpts, bounds=theta_lim) if case.n_factors == 1 else None
    se_opt: Literal["oakes"] | None = None if se_arg == "none" else "oakes"

    def _one_call() -> tuple[float, Any, list[str]]:
        captured: list[str] = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            t0 = time.perf_counter()
            res = fit(spec, resp, group=group, method=method, quadrature=quad, se=se_opt)
            # FitResult materializes numpy arrays (blocking JAX execution); ensure host floats
            # are read before stopping the timer.
            _ = float(res.loglik)
            if res.vcov is not None:
                _ = float(res.vcov[0, 0])
            t1 = time.perf_counter()
        assert isinstance(res._eta, np.ndarray)
        for w in caught:
            captured.append(f"{w.category.__name__}: {w.message}")
        return t1 - t0, res, captured

    cold_s, cold_res, cold_warnings = _one_call()
    warm_runs_s: list[float] = []
    loglik_spread = 0.0
    # CPU runs repeat bit for bit; GPU reductions are not deterministic, so repeated fits there can
    # differ in the last digits (and a float32 warmup can then switch to float64 one iteration
    # earlier or later). The spread is recorded, and only a difference no rounding explains fails.
    tolerance = (1e-10 if jax_platform == "cpu" else 1e-6) * max(1.0, abs(cold_res.loglik))
    for _ in range(warm_repeats):
        dt, warm_res, _ = _one_call()
        warm_runs_s.append(dt)
        loglik_spread = max(loglik_spread, abs(warm_res.loglik - cold_res.loglik))
        if loglik_spread > tolerance:
            raise RuntimeError(
                f"Cold/warm loglik mismatch for {case_name}: {cold_res.loglik} vs {warm_res.loglik}"
            )

    return {
        "case": case_name,
        "squarem": squarem,
        "anderson": anderson,
        "se": se_arg,
        "cold_s": cold_s,
        "warm_s": statistics.median(warm_runs_s),
        "warm_min_s": min(warm_runs_s),
        "warm_max_s": max(warm_runs_s),
        "warm_runs_s": warm_runs_s,
        "compile_s": cold_s - statistics.median(warm_runs_s),
        "peak_rss_mb": _peak_rss_mb(),
        "device_peak_mb": _device_peak_mb(),
        "n_iter": int(cold_res.n_iter),
        "warmup_dtype": warmup_dtype,
        "n_warmup_iter": int(getattr(cold_res, "n_warmup_iter", 0)),
        "n_em_evaluations": int(cold_res.n_em_evaluations),
        "n_safeguards": int(cold_res.n_safeguards),
        "converged": bool(cold_res.converged),
        "loglik": float(cold_res.loglik),
        "loglik_spread": loglik_spread,
        "n_params": int(cold_res.n_params),
        "n_obs": int(cold_res.n_obs),
        "warnings": cold_warnings,
        "jax_devices": [repr(d) for d in jax.devices()],
    }


def _collect_meta(
    *,
    tol: float,
    max_iter: int,
    quadpts: int,
    theta_lim: tuple[float, float],
    warm_repeats: int,
    quick: bool,
    jax_devices: list[str],
    warmup_dtype: str | None = None,
    jax_platform: str = "cpu",
) -> dict[str, Any]:
    os.environ["JAX_PLATFORMS"] = jax_platform
    import jax
    import numpy as np
    import pandas as pd
    import scipy

    import flexpyirt

    return {
        "date": date.today().isoformat(),
        "machine_label": _machine_label(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "python_version": platform.python_version(),
        "flexpyirt_version": flexpyirt.__version__,
        "jax_version": jax.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "pandas_version": pd.__version__,
        "jax_platforms": jax_platform,
        "jax_devices": jax_devices or [repr(d) for d in jax.devices()],
        "device_kind": jax.devices()[0].device_kind,
        "settings": {
            "tol": tol,
            "max_iter": max_iter,
            "quadpts": quadpts,
            "theta_lim": list(theta_lim),
            "warm_repeats": warm_repeats,
            "quick": quick,
            "warmup_dtype": warmup_dtype,
        },
    }


def run_benchmark(
    cases: Sequence[BenchmarkCase],
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    out_path: Path = DEFAULT_OUT_PATH,
    warm_repeats: int = DEFAULT_WARM_REPEATS,
    tol: float = DEFAULT_TOL,
    max_iter: int = DEFAULT_MAX_ITER,
    quadpts: int = DEFAULT_N_POINTS,
    theta_lim: tuple[float, float] = DEFAULT_THETA_LIM,
    quick: bool = False,
    verbose: bool = True,
    modes: Sequence[str] = ("plain", "squarem"),
    se_list: Sequence[SEArg] = ("none", "oakes"),
    warmup_dtype: str | None = None,
    jax_platform: str = "cpu",
) -> dict[str, Any]:
    """Run all flexpyirt benchmark configurations and write raw JSON output."""
    manifest_path = data_dir / "manifest.json"
    missing_csv = [c for c in cases if not (data_dir / f"{c.name}.csv").exists()]
    if not manifest_path.exists() or missing_csv:
        generate_datasets(cases, data_dir=data_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_by_name = {entry["name"]: entry for entry in manifest["cases"]}

    script_path = Path(__file__).resolve()
    env = {**os.environ, "JAX_PLATFORMS": jax_platform}
    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    jax_devices: list[str] = []

    for case in cases:
        for se_arg in se_list:
            for mode in modes:
                squarem = mode == "squarem"
                cmd = [
                    sys.executable,
                    str(script_path),
                    "--worker",
                    "--case",
                    case.name,
                    "--data-dir",
                    str(data_dir),
                    "--squarem",
                    "true" if squarem else "false",
                    *(["--anderson"] if mode == "anderson" else []),
                    "--se",
                    se_arg,
                    "--repeats",
                    str(warm_repeats),
                    "--tol",
                    str(tol),
                    "--max-iter",
                    str(max_iter),
                    "--quadpts",
                    str(quadpts),
                    "--theta-lim",
                    str(theta_lim[0]),
                    str(theta_lim[1]),
                    "--platform",
                    jax_platform,
                ]
                if warmup_dtype is not None:
                    cmd += ["--warmup-dtype", warmup_dtype]
                proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
                if proc.returncode != 0:
                    # Keep the other configurations: record the failure and its error, go on.
                    tail = proc.stderr.strip().splitlines()[-20:]
                    print(f"{case.name:24s} se={se_arg:5s} {mode:8s} FAILED", flush=True)
                    print("\n".join(tail), file=sys.stderr, flush=True)
                    failures.append(
                        {"case": case.name, "mode": mode, "se": se_arg, "error": "\n".join(tail)}
                    )
                    continue
                # Take the last non-empty line in case JAX prints startup notes to stdout.
                lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
                rec = json.loads(lines[-1])
                if not jax_devices and rec.get("jax_devices"):
                    jax_devices = list(rec["jax_devices"])
                records.append(rec)
                if verbose:
                    warn_tag = f" [warnings={len(rec['warnings'])}]" if rec["warnings"] else ""
                    if rec.get("device_peak_mb") is not None:
                        warn_tag = f" dev={rec['device_peak_mb']:.0f}MB" + warn_tag
                    print(
                        f"{case.name:24s} se={se_arg:5s} {mode:8s} "
                        f"cold={rec['cold_s']:6.3f}s warm={rec['warm_s']:6.3f}s "
                        f"iter={rec['n_iter']:4d} em_evals={rec['n_em_evaluations']:4d} "
                        f"ll={rec['loglik']:.4f} conv={rec['converged']} "
                        f"rss={rec['peak_rss_mb']:.0f}MB{warn_tag}",
                        flush=True,
                    )

    payload: dict[str, Any] = {
        "meta": _collect_meta(
            tol=tol,
            max_iter=max_iter,
            quadpts=quadpts,
            theta_lim=theta_lim,
            warm_repeats=warm_repeats,
            quick=quick,
            jax_devices=jax_devices,
            warmup_dtype=warmup_dtype,
            jax_platform=jax_platform,
        ),
        "cases": [manifest_by_name[c.name] for c in cases if c.name in manifest_by_name],
        "runs": records,
        "failures": failures,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=list(CASES_BY_NAME.keys()),
        help="Subset of benchmark cases to run.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick mode: fewer cases (unless --cases is given) and 1 warm repeat.",
    )
    parser.add_argument(
        "--many-groups",
        action="store_true",
        help="Run only the many-group cases (G = 10, 50, 200; DESIGN.md §26).",
    )
    parser.add_argument(
        "--scaling",
        action="store_true",
        help="Run only the larger and multidimensional cases (benchmarks/GPU.md).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="Number of warm repeats after the cold call (default: 3; 1 in --quick).",
    )
    parser.add_argument("--tol", type=float, default=DEFAULT_TOL)
    parser.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER)
    parser.add_argument("--quadpts", type=int, default=DEFAULT_N_POINTS)
    parser.add_argument(
        "--theta-lim",
        type=float,
        nargs=2,
        default=list(DEFAULT_THETA_LIM),
        metavar=("LOW", "HIGH"),
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("plain", "squarem", "anderson"),
        default=["plain", "squarem"],
        help="EM accelerations to run (default: plain squarem; anderson is BAEM(anderson=True)).",
    )
    parser.add_argument(
        "--se-list",
        nargs="+",
        choices=("none", "oakes"),
        default=["none", "oakes"],
        help="Standard-error settings to run (default: none oakes).",
    )
    parser.add_argument(
        "--warmup-dtype",
        choices=("float32",),
        default=None,
        help="Run every fit with BAEM(warmup_dtype=...) (float32 warmup, then float64).",
    )
    parser.add_argument(
        "--platform",
        choices=PLATFORMS,
        default="cpu",
        help="JAX backend (JAX_PLATFORMS) of every worker (default: cpu).",
    )
    # Internal worker flags
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--case", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--squarem", choices=("true", "false"), default=None, help=argparse.SUPPRESS
    )
    parser.add_argument("--se", choices=("none", "oakes"), default=None, help=argparse.SUPPRESS)
    parser.add_argument("--anderson", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    args = _parse_args(argv)
    theta_lim = (float(args.theta_lim[0]), float(args.theta_lim[1]))
    if args.worker:
        if args.case is None or args.squarem is None or args.se is None:
            raise SystemExit("--worker requires --case, --squarem, and --se.")
        rec = _run_worker(
            args.case,
            data_dir=args.data_dir,
            squarem=(args.squarem == "true"),
            anderson=args.anderson,
            se_arg=args.se,
            warm_repeats=1 if args.repeats is None else args.repeats,
            tol=args.tol,
            max_iter=args.max_iter,
            quadpts=args.quadpts,
            theta_lim=theta_lim,
            warmup_dtype=args.warmup_dtype,
            jax_platform=args.platform,
        )
        print(json.dumps(rec))
        return

    repeats = (1 if args.quick else DEFAULT_WARM_REPEATS) if args.repeats is None else args.repeats
    if not args.quick and repeats < 3:
        raise SystemExit("Full benchmark requires --repeats >= 3 (use --quick for 1 repeat).")
    cases = resolve_cases(
        args.cases, quick=args.quick, many_groups=args.many_groups, scaling=args.scaling
    )
    payload = run_benchmark(
        cases,
        data_dir=args.data_dir,
        out_path=args.out,
        warm_repeats=repeats,
        tol=args.tol,
        max_iter=args.max_iter,
        quadpts=args.quadpts,
        theta_lim=theta_lim,
        quick=args.quick,
        modes=args.modes,
        se_list=args.se_list,
        warmup_dtype=args.warmup_dtype,
        jax_platform=args.platform,
    )
    if payload["failures"]:
        raise SystemExit(f"{len(payload['failures'])} configuration(s) failed; see 'failures'.")


if __name__ == "__main__":
    main()
