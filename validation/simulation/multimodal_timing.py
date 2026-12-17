"""Time of ``score(method=..., multimodal=True)`` in 1-D (DESIGN.md §15.55, #340).

Run on the compute machine, not a laptop, once per branch, and compare::

    uv run python validation/simulation/multimodal_timing.py --model 3PL --n-items 20 \
        --n-obs 5000 --save /tmp/new_3pl.npz
    uv run python validation/simulation/multimodal_timing.py --model 2PL --n-items 40 \
        --n-obs 20000 --save /tmp/new_2pl.npz

Simulates dichotomous responses from fixed item parameters (slopes 0.8–2.0, intercepts N(0, 1),
guessing 0.1–0.3 for 3PL), fits only the latent mean and variance (``Model.fix_from``), and for
each of MAP, ML and WLE scores twice with ``multimodal=True``: the first call includes the
compilation, the second is the warm time. Prints one JSON line per method with both times and
the peak resident set size. With ``--save`` the scores go to an ``.npz`` file; ``--compare``
reads another one and adds, per method, how many patterns differ by more than 1e-6 and the
largest objective-free difference, so two branches can be compared on the same data.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time

import jax
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

import flexpyirt as fx  # noqa: E402


def _peak_mib() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1024.0 if sys.platform != "darwin" else peak / 2**20  # KiB on Linux


def main() -> None:
    """Simulate, fit the latent distribution, time the three mode scores and print them."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["2PL", "3PL"], default="3PL")
    parser.add_argument("--n-items", type=int, default=20)
    parser.add_argument("--n-obs", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=340)
    parser.add_argument("--methods", default="MAP,ML,WLE")
    parser.add_argument("--save", default=None)
    parser.add_argument("--compare", default=None)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    items = [f"i{j:02d}" for j in range(args.n_items)]
    bank = pd.DataFrame(
        {
            "item": items,
            "a": rng.uniform(0.8, 2.0, args.n_items),
            "d": rng.normal(0.0, 1.0, args.n_items),
        }
    )
    kind = fx.ThreePL() if args.model == "3PL" else fx.TwoPL()
    if args.model == "3PL":
        bank["g"] = rng.uniform(0.1, 0.3, args.n_items)
    model = fx.Model.uniform(kind, items=items).fix_from(bank)
    data = fx.simulate_responses(
        model, n_obs=args.n_obs, key=jax.random.key(args.seed), parameters=bank
    ).responses
    result = fx.fit(model, data, se=None, progress=False)
    other = np.load(args.compare) if args.compare else None
    saved: dict[str, np.ndarray] = {}
    for method in args.methods.split(","):
        start = time.perf_counter()
        result.score(data, method=method, multimodal=True, progress=False)
        cold = time.perf_counter() - start
        start = time.perf_counter()
        scores = result.score(data, method=method, multimodal=True, progress=False)
        warm = time.perf_counter() - start
        theta = scores["theta"].to_numpy(dtype=float)
        saved[method] = theta
        record: dict[str, object] = {
            "model": args.model,
            "method": method,
            "n_items": args.n_items,
            "n_obs": args.n_obs,
            "unique_patterns": int(data.drop_duplicates().shape[0]),
            "seconds_first": round(cold, 2),
            "seconds_warm": round(warm, 2),
            "peak_mib": round(_peak_mib(), 1),
            "finite_theta": int(np.isfinite(theta).sum()),
            "flexpyirt_version": fx.__version__,
        }
        if other is not None and method in other:
            before = other[method]
            same_inf = (before == theta) | (np.isnan(before) & np.isnan(theta))
            both = np.isfinite(before) & np.isfinite(theta)
            with np.errstate(invalid="ignore"):  # inf - inf, outside the `both` entries
                diff = np.where(both, np.abs(before - theta), np.where(same_inf, 0.0, np.inf))
            record["n_differ_1e-6"] = int((diff > 1e-6).sum())
            record["max_abs_diff_finite"] = float(np.max(np.where(both, diff, 0.0)))
        print(json.dumps(record), flush=True)
    if args.save:
        np.savez(args.save, **saved)


if __name__ == "__main__":
    main()
