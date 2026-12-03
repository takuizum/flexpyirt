"""V93 (part b): the bootstrap of an MH-RM fit against BA-EM refits of the same replicates.

Run from the repository root:  uv run python validation/simulation/mhrm_bootstrap.py [B]
Writes validation/simulation/mhrm_bootstrap.json (committed).

A confirmatory 2PL with two correlated factors (10 items, N = 1000) is fitted by MH-RM (default
settings) and bootstrapped nonparametrically by MH-RM refits (DESIGN.md §42.9). Every replicate's
resampled rows are also fitted by BA-EM on the same quadrature, so the comparison separates the
bootstrap from MH-RM's own Monte Carlo error. Reported: per parameter the RMS difference between
the MH-RM and BA-EM replicate estimates, the ratio of the two bootstrap SEs, and the ratio of the
MH-RM bootstrap SE to the BA-EM Oakes SE.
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

N_BOOT = int(sys.argv[1]) if len(sys.argv) > 1 else 200
N_OBS = 1000
SEED = 20261203


def data() -> pd.DataFrame:
    """Two correlated factors (0.4), five items each."""
    rng = np.random.default_rng(SEED)
    slopes = np.zeros((10, 2))
    slopes[:5, 0] = rng.uniform(1, 2, 5)
    slopes[5:, 1] = rng.uniform(1, 2, 5)
    d = rng.normal(0, 1, 10)
    theta = rng.multivariate_normal([0, 0], [[1, 0.4], [0.4, 1]], N_OBS)
    y = (rng.random((N_OBS, 10)) < 1 / (1 + np.exp(-(theta @ slopes.T + d)))).astype(float)
    return pd.DataFrame(y, columns=[f"i{k}" for k in range(10)])


def main() -> None:
    """Run the study and write ``mhrm_bootstrap.json``."""
    df = data()
    items = list(df.columns)
    spec = fx.Model.uniform(fx.TwoPL(), items=items).with_factors(
        {"F1": items[:5], "F2": items[5:]}
    )
    warnings.simplefilter("ignore")
    start = time.time()
    res = fx.fit(spec, df, method=fx.MHRM(), key=jax.random.key(SEED), se=None)
    em = fx.fit(spec, df, quadrature=res._quadrature, method=fx.BAEM(tol=1e-8))
    key = jax.random.key(SEED + 1)
    boot = res.bootstrap(df, n_replicates=N_BOOT, key=key, kind="nonparametric")
    em_reps = np.full_like(boot.replicates.to_numpy(), np.nan)
    table = res.parameters.copy()
    table["value"] = table["estimate"]
    keys = jax.random.split(key, N_BOOT)
    for b in range(N_BOOT):
        k_draw, _ = jax.random.split(keys[b])  # the rows of MH-RM replicate b
        rows = np.asarray(jax.random.randint(k_draw, (N_OBS,), 0, N_OBS))
        fit_b = fx.fit(
            spec,
            df.iloc[rows].reset_index(drop=True),
            quadrature=res._quadrature,
            method=fx.BAEM(tol=1e-8),
            se=None,
            table=table.drop(columns=["estimate", "se"]),
        )
        em_reps[b] = fit_b._eta
    mh = boot.replicates.to_numpy()
    ok = boot.converged
    diff_rms = np.sqrt(np.mean((mh[ok] - em_reps[ok]) ** 2, axis=0))
    se_mh = mh[ok].std(axis=0, ddof=1)
    se_em = em_reps[ok].std(axis=0, ddof=1)
    oakes = np.full(res._eta.shape[0], np.nan)
    free = em.parameters[em.parameters["free"]].drop_duplicates("free_id")
    oakes[free["free_id"].to_numpy(dtype=int)] = free["se"].to_numpy(dtype=float)
    out = {
        "n_boot": N_BOOT,
        "n_converged": int(ok.sum()),
        "n_obs": N_OBS,
        "seed": SEED,
        "parameters": res.free_parameter_names,
        "mhrm_estimate": res._eta.tolist(),
        "em_estimate": em._eta.tolist(),
        "replicate_diff_rms": diff_rms.tolist(),
        "boot_se_mhrm": se_mh.tolist(),
        "boot_se_em": se_em.tolist(),
        "oakes_se": oakes.tolist(),
        "summary": {
            "replicate_diff_rms_max": float(diff_rms.max()),
            "replicate_diff_over_se_max": float((diff_rms / se_em).max()),
            "boot_se_ratio_mhrm_em": [float((se_mh / se_em).min()), float((se_mh / se_em).max())],
            "boot_se_over_oakes": [float((se_mh / oakes).min()), float((se_mh / oakes).max())],
        },
        "seconds": time.time() - start,
        "flexpyirt_version": fx.__version__,
    }
    path = Path(__file__).with_suffix(".json")
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
