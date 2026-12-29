"""V97 (part g): the bootstrap of a SOMALA fit against BA-EM refits of the same replicates.

Run from the repository root:
    uv run python validation/simulation/somala_bootstrap.py [B]
    uv run python validation/simulation/somala_bootstrap.py eight
Both write to validation/simulation/somala_bootstrap.json (committed).

The data and the comparison are those of ``mhrm_bootstrap.py`` (V93b): a confirmatory 2PL with two
correlated factors (10 items, N = 1000), fitted by SOMALA with its default settings (every person
in the batch) and by D-SOMALA (``batch_size=200``), and bootstrapped nonparametrically by refits
with the same method (DESIGN.md §46.15). Every replicate's resampled rows are also fitted by
BA-EM on the same quadrature. The replicates start from the estimates of the original data, so a
refit that stops too early would stay near them: its bootstrap SE would be too small, and the
slope of its replicate estimates on those of BA-EM below 1. Both are reported.

The B replicates are cut into parts of 25, each a call of ``bootstrap()`` with its own key; the
parts run in parallel processes, each on its own cores.

``eight`` asks the same question where BA-EM cannot answer it: eight factors (correlations 0.5, six
items each, N = 1000, default settings), 16 replicates, against SOMALA fits of the same rows that
start from the data and not from the estimates, and average 2000 epochs after 1000. Their Monte
Carlo error is part of the difference, and lowers the slope a little.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

PART = 25
WORKERS = max(1, min(8, (os.cpu_count() or 2) // 2))
SEED = 20261203
METHODS = {"full": None, "batch": 200}


def pin() -> None:
    """Give each worker two cores of its own."""
    worker = multiprocessing.current_process()._identity[0] - 1
    cores = sorted(os.sched_getaffinity(0))
    if len(cores) >= 2 * WORKERS:
        os.sched_setaffinity(0, cores[2 * (worker % WORKERS) :][:2])


def run_part(job: tuple[str, int]) -> dict[str, Any]:
    """Bootstrap one part of the replicates and refit them by BA-EM."""
    name, part = job

    import jax

    jax.config.update("jax_enable_x64", True)
    import numpy as np
    from mhrm_bootstrap import N_OBS, data

    import flexpyirt as fx

    warnings.simplefilter("ignore")
    df = data()
    items = list(df.columns)
    spec = fx.Model.uniform(fx.TwoPL(), items=items).with_factors(
        {"F1": items[:5], "F2": items[5:]}
    )
    method = fx.SOMALA(batch_size=METHODS[name])
    res = fx.fit(spec, df, method=method, key=jax.random.key(SEED), se=None, progress=False)
    key = jax.random.fold_in(jax.random.key(SEED + 1), part)
    start = time.time()
    boot = res.bootstrap(df, n_replicates=PART, key=key, kind="nonparametric", progress=False)
    seconds = time.time() - start
    table = res.parameters.assign(value=res.parameters["estimate"])
    table = table.drop(columns=["estimate", "se"])
    em_reps = []
    for b, key_b in enumerate(jax.random.split(key, PART)):
        rows = np.asarray(jax.random.randint(jax.random.split(key_b)[0], (N_OBS,), 0, N_OBS))
        em = fx.fit(
            spec,
            df.iloc[rows].reset_index(drop=True),
            quadrature=res._quadrature,
            method=fx.BAEM(tol=1e-8),
            se=None,
            table=table,
            progress=False,
        )
        assert em.converged, b
        em_reps.append(em._eta)
    out: dict[str, Any] = {
        "name": name,
        "estimate": res._eta,
        "labels": res.free_parameter_names,
        "replicates": boot.replicates.to_numpy(),
        "converged": boot.converged,
        "em": np.array(em_reps),
        "seconds": seconds,
    }
    if part == 0:
        em = fx.fit(spec, df, quadrature=res._quadrature, method=fx.BAEM(tol=1e-8), progress=False)
        free = em.parameters[em.parameters["free"]].drop_duplicates("free_id")
        out["oakes"] = free.sort_values("free_id")["se"].to_numpy(dtype=float)
    return out


def run_eight(part: int) -> dict[str, Any]:
    """Two replicates with eight factors, and the long fits of their rows."""
    import jax

    jax.config.update("jax_enable_x64", True)
    import numpy as np
    import pandas as pd

    import flexpyirt as fx

    warnings.simplefilter("ignore")
    rng = np.random.default_rng(SEED)
    n_obs, n_factors, per_factor = 1000, 8, 6
    slopes = np.zeros((n_factors * per_factor, n_factors))
    for k in range(n_factors):
        slopes[k * per_factor : (k + 1) * per_factor, k] = rng.uniform(1, 2, per_factor)
    cov = np.full((n_factors, n_factors), 0.5) + 0.5 * np.eye(n_factors)
    theta = rng.multivariate_normal(np.zeros(n_factors), cov, n_obs)
    prob = 1 / (1 + np.exp(-(theta @ slopes.T + rng.normal(0, 1, len(slopes)))))
    items = [f"i{j}" for j in range(len(slopes))]
    df = pd.DataFrame((rng.random(prob.shape) < prob).astype(float), columns=items)
    spec = fx.Model.uniform(fx.TwoPL(), items=items).with_factors(
        {f"F{k + 1}": items[k * per_factor : (k + 1) * per_factor] for k in range(n_factors)}
    )
    key = jax.random.key(SEED)
    res = fx.fit(spec, df, method=fx.SOMALA(), key=key, se=None, progress=False)
    key = jax.random.fold_in(jax.random.key(SEED + 2), part)
    boot = res.bootstrap(df, n_replicates=2, key=key, kind="nonparametric", progress=False)
    long = []
    for key_b in jax.random.split(key, 2):
        rows = np.asarray(jax.random.randint(jax.random.split(key_b)[0], (n_obs,), 0, n_obs))
        settings = fx.SOMALA(  # never met: runs all
            stopping="relative", tol=1e-12, max_epochs=3000, n_average=2000
        )
        again = fx.fit(
            spec,
            df.iloc[rows].reset_index(drop=True),
            method=settings,
            key=jax.random.fold_in(key_b, 1),
            se=None,
            progress=False,
        )
        long.append(again._eta)
    return {
        "estimate": res._eta,
        "labels": res.free_parameter_names,
        "replicates": boot.replicates.to_numpy(),
        "converged": boot.converged,
        "long": np.array(long),
    }


def eight() -> None:
    """Run the eight-factor part and add it to ``somala_bootstrap.json``."""
    import numpy as np

    with multiprocessing.get_context("spawn").Pool(WORKERS, initializer=pin) as pool:
        parts = pool.map(run_eight, range(8), chunksize=1)
    ok = np.concatenate([p["converged"] for p in parts])
    estimate = parts[0]["estimate"]
    reps = np.concatenate([p["replicates"] for p in parts])[ok] - estimate
    long = np.concatenate([p["long"] for p in parts])[ok] - estimate
    sd = long.std(axis=0, ddof=1)
    a, b = reps / sd, long / sd
    kinds = np.array(["cor" if "cor_" in n else n.split(".")[-1][0] for n in parts[0]["labels"]])
    summary = {
        kind: {
            "diff_over_se": float(np.sqrt(np.mean((a - b)[:, own] ** 2))),
            "slope": float(np.sum(a[:, own] * b[:, own]) / np.sum(b[:, own] ** 2)),
            "se_ratio": float(
                np.sqrt(np.mean(a[:, own].var(0, ddof=1) / b[:, own].var(0, ddof=1)))
            ),
        }
        for kind in np.unique(kinds)
        for own in [kinds == kind]
    }
    path = Path(__file__).with_suffix(".json")
    out = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    out["eight_factors"] = {"n_boot": len(ok), "n_converged": int(ok.sum()), "summary": summary}
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(int(ok.sum()), json.dumps(summary))


def main() -> None:
    """Run the study and write ``somala_bootstrap.json``."""
    import numpy as np

    n_boot = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    jobs = [(name, part) for name in METHODS for part in range(-(-n_boot // PART))]
    with multiprocessing.get_context("spawn").Pool(WORKERS, initializer=pin) as pool:
        parts = pool.map(run_part, jobs, chunksize=1)
    out: dict[str, Any] = {"n_boot": len(jobs) // len(METHODS) * PART, "seed": SEED}
    for name in METHODS:
        own = [p for p in parts if p["name"] == name]
        ok = np.concatenate([p["converged"] for p in own])
        reps = np.concatenate([p["replicates"] for p in own])[ok]
        em = np.concatenate([p["em"] for p in own])[ok]
        oakes = own[0]["oakes"]
        rms = np.sqrt(np.mean((reps - em) ** 2, axis=0))
        se, se_em = reps.std(axis=0, ddof=1), em.std(axis=0, ddof=1)
        slope = np.sum((reps - reps.mean(0)) * (em - em.mean(0)), 0) / np.sum(
            (em - em.mean(0)) ** 2, 0
        )
        out["parameters"] = own[0]["labels"]
        out[name] = {
            "batch_size": METHODS[name],
            "n_converged": int(ok.sum()),
            "estimate": own[0]["estimate"].tolist(),
            "replicate_diff_rms": rms.tolist(),
            "boot_se": se.tolist(),
            "boot_se_em": se_em.tolist(),
            "oakes_se": oakes.tolist(),
            "slope_on_em": slope.tolist(),
            "seconds_per_replicate": float(np.mean([p["seconds"] for p in own]) / PART),
            "summary": {
                "replicate_diff_over_se_max": float((rms / se_em).max()),
                "boot_se_ratio_em": [float((se / se_em).min()), float((se / se_em).max())],
                "boot_se_over_oakes": [float((se / oakes).min()), float((se / oakes).max())],
                "slope_on_em": [float(slope.min()), float(slope.max())],
            },
        }
        print(name, int(ok.sum()), json.dumps(out[name]["summary"]), flush=True)
    path = Path(__file__).with_suffix(".json")
    before = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    path.write_text(json.dumps({**before, **out}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:] == ["eight"]:
        eight()
    else:
        main()
