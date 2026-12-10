"""V91 (part 2): repeated sampling of the design-based bootstrap under weights and clusters.

Run from the repository root:  uv run python validation/simulation/weighted_bootstrap.py [n]
Writes validation/simulation/weighted_bootstrap.json (committed).

A finite population of 1000 schools of 40 students has a school effect in theta and a 2PL with
8 items. Each sample is two-stage and informative (DESIGN.md §36.8): 40 schools by simple random
sampling (first-stage fraction 0.04, so the with-replacement approximation is close), then
students with probability proportional to exp(0.5 theta) (about 20 per school), each with weight
1 / (first-stage probability x second-stage probability). For every sample the model is fitted
with weights and clusters, with the cluster-robust sandwich, and bootstrapped with
``kind="nonparametric", weights=, cluster=`` (B = 200). The target is the census estimate (the
unweighted fit to the whole population).

Reported per parameter and averaged: the empirical SD of the estimates over samples, the mean
bootstrap SE and sandwich SE relative to it, and the coverage of the 95% percentile interval and
of the Wald interval with the sandwich SE.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import flexpyirt as fx  # noqa: E402
from flexpyirt.errors import FlexpyirtWarning  # noqa: E402

N_SAMPLES = int(sys.argv[1]) if len(sys.argv) > 1 else 200
N_BOOT = 200
N_SCHOOLS, SCHOOL_SIZE, N_SAMPLED_SCHOOLS, PER_SCHOOL = 1000, 40, 40, 20
N_ITEMS = 8
SEED = 20261202
ITEMS = [f"i{j}" for j in range(N_ITEMS)]


def population(rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Responses, school and theta of every member of the population."""
    school = np.repeat(np.arange(N_SCHOOLS), SCHOOL_SIZE)
    theta = rng.normal(0, 0.6, N_SCHOOLS)[school] + rng.normal(0, 0.8, school.size)
    a = rng.lognormal(0, 0.25, N_ITEMS)
    d = rng.normal(size=N_ITEMS)
    p = 1 / (1 + np.exp(-(np.outer(theta, a) + d)))
    y = (rng.random(p.shape) < p).astype(float)
    return pd.DataFrame(y, columns=ITEMS), school, theta


def main() -> None:
    """Run the study and write ``weighted_bootstrap.json``."""
    rng = np.random.default_rng(SEED)
    data, school, theta = population(rng)
    spec = fx.Model.uniform(fx.TwoPL(), items=ITEMS)
    census = fx.fit(spec, data, se=None, method=fx.BAEM(tol=1e-8))
    target = np.asarray(census._eta)
    # Second-stage inclusion probabilities, about PER_SCHOOL per school on average.
    size = np.exp(0.5 * theta)
    keys = jax.random.split(jax.random.key(SEED), N_SAMPLES)
    est, boot_se, sand_se, cover_pct, cover_wald = [], [], [], [], []
    start = time.time()
    for r in range(N_SAMPLES):
        schools = rng.choice(N_SCHOOLS, N_SAMPLED_SCHOOLS, replace=False)
        rows, weights = [], []
        for s in schools:
            members = np.flatnonzero(school == s)
            pi = np.minimum(1.0, PER_SCHOOL * size[members] / size[members].sum())
            take = rng.random(members.size) < pi
            rows.append(members[take])
            weights.append(N_SCHOOLS / N_SAMPLED_SCHOOLS / pi[take])
        idx = np.concatenate(rows)
        w = np.concatenate(weights)
        sample = data.iloc[idx].reset_index(drop=True)
        cluster = school[idx]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FlexpyirtWarning)
            res = fx.fit(spec, sample, weights=w, cluster=cluster, se="sandwich")
            boot = res.bootstrap(
                sample,
                n_replicates=N_BOOT,
                key=keys[r],
                kind="nonparametric",
                weights=w,
                cluster=cluster,
            )
        eta = np.asarray(res._eta)
        se = boot.parameters["se"].to_numpy()
        est.append(eta)
        boot_se.append(boot.parameters["boot_se"].to_numpy())
        sand_se.append(se)
        lower, upper = boot.parameters["lower"].to_numpy(), boot.parameters["upper"].to_numpy()
        cover_pct.append((lower <= target) & (target <= upper))
        cover_wald.append(np.abs(eta - target) <= 1.959964 * se)
        if (r + 1) % 20 == 0:
            print(f"{r + 1}/{N_SAMPLES} samples, {time.time() - start:.0f} s", flush=True)
    est_a = np.asarray(est)
    sd = est_a.std(axis=0, ddof=1)
    boot_ratio = np.asarray(boot_se).mean(axis=0) / sd
    sand_ratio = np.asarray(sand_se).mean(axis=0) / sd
    pct = np.asarray(cover_pct).mean(axis=0)
    wald = np.asarray(cover_wald).mean(axis=0)
    out = {
        "n_samples": N_SAMPLES,
        "n_boot": N_BOOT,
        "population": {"schools": N_SCHOOLS, "school_size": SCHOOL_SIZE},
        "sample": {"schools": N_SAMPLED_SCHOOLS, "expected_per_school": PER_SCHOOL},
        "n_items": N_ITEMS,
        "seed": SEED,
        "parameters": census.free_parameter_names,
        "census": target.tolist(),
        "bias": (est_a.mean(axis=0) - target).tolist(),
        "empirical_sd": sd.tolist(),
        "boot_se_ratio": boot_ratio.tolist(),
        "sandwich_se_ratio": sand_ratio.tolist(),
        "coverage_percentile": pct.tolist(),
        "coverage_wald_sandwich": wald.tolist(),
        "summary": {
            "boot_se_ratio_mean": float(boot_ratio.mean()),
            "boot_se_ratio_range": [float(boot_ratio.min()), float(boot_ratio.max())],
            "sandwich_se_ratio_mean": float(sand_ratio.mean()),
            "coverage_percentile_mean": float(pct.mean()),
            "coverage_percentile_range": [float(pct.min()), float(pct.max())],
            "coverage_wald_mean": float(wald.mean()),
            "coverage_se": float(np.sqrt(0.95 * 0.05 / N_SAMPLES)),
        },
        "seconds": time.time() - start,
        "flexpyirt_version": fx.__version__,
    }
    path = Path(__file__).with_suffix(".json")
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
