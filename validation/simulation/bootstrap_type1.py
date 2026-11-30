"""V64 (part 2): type I error of the parametric bootstrap goodness-of-fit test (DESIGN.md §36).

Run from the repository root:  uv run python validation/simulation/bootstrap_type1.py
Writes validation/simulation/bootstrap_type1.json (committed; CI reruns a small version in
tests/test_mirt_v64_bootstrap.py).

For each of ``N_DATA`` data sets drawn from a 2PL (8 items, N = 500), the model is fitted and
the parametric bootstrap p-value of M2 (B = 99 replicates) is computed. Under the true model the
p-values should be uniform: the rejection rate at level alpha should be close to alpha
(Tollenaar & Mooijaart, 2003). Reported: rejection rates at 0.05 and 0.10 with their binomial
standard errors, and the Kolmogorov-Smirnov distance to the uniform distribution.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

import flexpyirt as fx  # noqa: E402

N_DATA = int(sys.argv[1]) if len(sys.argv) > 1 else 200
N_BOOT = 99
N_OBS = 500
N_ITEMS = 8
SEED = 20261130


def one(rng: np.random.Generator, key: jax.Array, a: np.ndarray, d: np.ndarray) -> float:
    """Return the bootstrap M2 p-value of one data set drawn from the true 2PL."""
    theta = rng.normal(size=N_OBS)
    p = 1 / (1 + np.exp(-(np.outer(theta, a) + d)))
    data = pd.DataFrame(
        (rng.random(p.shape) < p).astype(float), columns=[f"i{j}" for j in range(N_ITEMS)]
    )
    res = fx.fit(fx.Model.uniform(fx.TwoPL(), items=data.columns), data, se=None)
    boot = res.bootstrap(
        data,
        n_replicates=N_BOOT,
        key=key,
        statistic=lambda f, x: f.m2(x)["m2"].iloc[0],
    )
    return float(boot.p_value())


def main() -> None:
    """Run the study and write ``bootstrap_type1.json``."""
    rng = np.random.default_rng(SEED)
    a = rng.lognormal(0, 0.25, N_ITEMS)
    d = rng.normal(size=N_ITEMS)
    keys = jax.random.split(jax.random.key(SEED), N_DATA)
    start = time.time()
    p_values = [one(rng, keys[r], a, d) for r in range(N_DATA)]
    p = np.asarray(p_values)
    out = {
        "n_data": N_DATA,
        "n_boot": N_BOOT,
        "n_obs": N_OBS,
        "n_items": N_ITEMS,
        "seed": SEED,
        "statistic": "M2",
        "rejection_05": float(np.mean(p <= 0.05)),
        "rejection_10": float(np.mean(p <= 0.10)),
        "se_05": float(np.sqrt(0.05 * 0.95 / N_DATA)),
        "se_10": float(np.sqrt(0.10 * 0.90 / N_DATA)),
        "ks_distance": float(stats.kstest(p, "uniform").statistic),
        "ks_p": float(stats.kstest(p, "uniform").pvalue),
        "seconds": time.time() - start,
        "flexpyirt_version": fx.__version__,
        "p_values": p.tolist(),
    }
    path = Path(__file__).with_name("bootstrap_type1.json")
    path.write_text(json.dumps(out, indent=2) + "\n")
    print({k: v for k, v in out.items() if k != "p_values"})


if __name__ == "__main__":
    main()
