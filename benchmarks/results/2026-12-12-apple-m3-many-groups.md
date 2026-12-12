# Benchmark results: 2026-12-12 (apple-m3)

## Environment

- **Machine**: `apple-m3` (macOS-26.7.3-arm64-arm-64bit)
- **CPU**: Apple M3 (8 logical cores, 16.0 GiB RAM)
- **Python / flexpyirt**: Python 3.12.8, flexpyirt `0.1.1.dev491+gb5342d154`, JAX `0.12.1` (`JAX_PLATFORMS=cpu`, devices: `CpuDevice(id=0)`), NumPy `2.5.5`, SciPy `1.18.1`, pandas `3.1.1`
- **R / mirt**: not run
- **Settings**: `TOL = 0.0001`, quadrature `61` points on `[-6, 6]`, max iterations `2000`, flexpyirt warm repeats: 1 *(quick mode)*

## Wall time (seconds)

Cold time is the first `fit()` call in a fresh Python process (includes JAX/XLA compilation). Warm time is the median of repeated calls after the first. Ratios `< 1.00×` mean flexpyirt (or SQUAREM) is faster; `> 1.00×` means slower.

| Case | SE | plain cold (s) | plain warm (s) | SQUAREM cold (s) | SQUAREM warm (s) | mirt default (s) | mirt NR/none (s) | plain cold / mirt def | plain warm / mirt def | SQUAREM warm / mirt def | SQUAREM / plain (warm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10-group 2PL (10×200 × 20) | None | 2.539 | 0.468 | 2.474 | 0.155 | — | — | — | — | — | 0.33× |
| 50-group 2PL (50×200 × 20) | None | 7.775 | 5.321 | 3.673 | 1.443 | — | — | — | — | — | 0.27× |
| 200-group 2PL (200×200 × 20) | None | 47.202 | 41.872 | 9.206 | 6.291 | — | — | — | — | — | 0.15× |

## Iterations and log-likelihood sanity check

SQUAREM reports `iter (EM evals, safeguards)`. `|Δ ll|` is the absolute difference in marginal log-likelihood against mirt default (at `TOL = 1e-4`).

| Case | SE | Patterns | Params | plain iter | SQUAREM iter (evals, sg) | mirt def iter | mirt NR/none iter | |Δ ll| plain vs mirt | |Δ ll| SQUAREM vs mirt | Status / notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 10-group 2PL (10×200 × 20) | None | 1956 | 58 | 200 | 18 (54, 8) | — | — | — | — | ok |
| 50-group 2PL (50×200 × 20) | None | 9594 | 138 | 777 | 58 (174, 22) | — | — | — | — | ok |
| 200-group 2PL (200×200 × 20) | None | 38952 | 438 | 1440 | 107 (321, 38) | — | — | — | — | ok |

## Compile time and peak memory

flexpyirt compile time is cold minus warm time; peak memory is the worker process's peak resident set size (`ru_maxrss`, includes the JAX runtime). mirt memory is R's `gc()` "max used" since a reset before the fit (R heap only).

| Case | SE | plain compile (s) | plain peak RSS (MiB) | SQUAREM compile (s) | SQUAREM peak RSS (MiB) | mirt default R heap (MiB) |
|---|---|---:|---:|---:|---:|---:|
| 10-group 2PL (10×200 × 20) | None | 2.071 | 466 | 2.319 | 476 | — |
| 50-group 2PL (50×200 × 20) | None | 2.454 | 512 | 2.230 | 544 | — |
| 200-group 2PL (200×200 × 20) | None | 5.331 | 567 | 2.914 | 655 | — |
