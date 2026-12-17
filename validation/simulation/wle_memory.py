"""Peak memory of 1-D ``score(method=...)`` for many respondents (DESIGN.md §15.54, #334).

Run one method per process, so each peak is the method's own (not on a laptop: on the
compute machine)::

    for m in EAP MAP ML WLE; do
        uv run python validation/simulation/wle_memory.py --method $m --n-obs 30000
    done

Simulates graded responses (40 items, 4 categories) from fixed item parameters, fits only the
latent mean and variance (the items are fixed with ``Model.fix_from``), and prints one JSON line
with the peak resident set size before and after scoring and the scoring time. Compare the
``wle`` peak with ``ml`` / ``map``, and before / after a change by running the script on both
branches.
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
    """Simulate, fit the latent distribution, score with one method and print the peaks."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["EAP", "MAP", "ML", "WLE"], default="WLE")
    parser.add_argument("--n-obs", type=int, default=30000)
    parser.add_argument("--n-items", type=int, default=40)
    parser.add_argument("--seed", type=int, default=334)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    items = [f"i{j:02d}" for j in range(args.n_items)]
    slopes = rng.uniform(0.8, 2.0, args.n_items)
    locations = np.sort(rng.normal(0.0, 1.0, (args.n_items, 3)), axis=1)
    bank = pd.DataFrame({"item": items, "a": slopes})
    for k in range(3):
        bank[f"d{k + 1}"] = -slopes * locations[:, k]
    model = fx.Model.uniform(fx.GRM(n_categories=4), items=items)
    data = fx.simulate_responses(
        model.fix_from(bank), n_obs=args.n_obs, key=jax.random.key(args.seed), parameters=bank
    ).responses
    result = fx.fit(model.fix_from(bank), data, se=None)
    before = _peak_mib()

    start = time.perf_counter()
    scores = result.score(data, method=args.method)
    seconds = time.perf_counter() - start
    record = {
        "method": args.method,
        "n_obs": args.n_obs,
        "n_items": args.n_items,
        "unique_patterns": int(data.drop_duplicates().shape[0]),
        "peak_mib_before_scoring": round(before, 1),
        "peak_mib_after_scoring": round(_peak_mib(), 1),
        "seconds": round(seconds, 2),
        "finite_theta": int(np.isfinite(scores["theta"]).sum()),
        "flexpyirt_version": fx.__version__,
    }
    print(json.dumps(record))


if __name__ == "__main__":
    main()
