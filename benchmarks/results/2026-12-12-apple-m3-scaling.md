# Benchmark results: 2026-12-12 (apple-m3)

## Environment

- **Machine**: `apple-m3` (macOS-26.7.3-arm64-arm-64bit)
- **CPU**: Apple M3 (8 logical cores, 16.0 GiB RAM)
- **Python / flexpyirt**: Python 3.12.8, flexpyirt `0.1.1.dev491+gb5342d154`, JAX `0.12.1` (`JAX_PLATFORMS=cpu`, devices: `CpuDevice(id=0)`), NumPy `2.5.5`, SciPy `1.18.1`, pandas `3.1.1`
- **R / mirt**: not run
- **Settings**: `TOL = 0.0001`, quadrature `61` points on `[-6, 6]`, max iterations `2000`, flexpyirt warm repeats: 3

## Wall time (seconds)

Cold time is the first `fit()` call in a fresh Python process (includes JAX/XLA compilation). Warm time is the median of repeated calls after the first. Ratios `< 1.00×` mean flexpyirt (or SQUAREM) is faster; `> 1.00×` means slower.

| Case | SE | plain cold (s) | plain warm (s) | SQUAREM cold (s) | SQUAREM warm (s) | mirt default (s) | mirt NR/none (s) | plain cold / mirt def | plain warm / mirt def | SQUAREM warm / mirt def | SQUAREM / plain (warm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2PL (100000 × 50) | None | 3.749 | 2.572 | 3.435 | 2.052 | — | — | — | — | — | 0.80× |
| 2PL (100000 × 50) | Oakes | 4.384 | 2.686 | 4.046 | 2.454 | — | — | — | — | — | 0.91× |
| 2-factor 2PL (10000 × 30) | None | 3.088 | 1.049 | 3.536 | 1.046 | — | — | — | — | — | 1.00× |
| 2-factor 2PL (10000 × 30) | Oakes | 4.815 | 1.509 | 5.152 | 1.456 | — | — | — | — | — | 0.97× |
| 3-factor 2PL (10000 × 30) | None | 6.526 | 3.852 | 5.913 | 2.931 | — | — | — | — | — | 0.76× |
| 3-factor 2PL (10000 × 30) | Oakes | 10.443 | 5.296 | 7.597 | 3.090 | — | — | — | — | — | 0.58× |

## Iterations and log-likelihood sanity check

SQUAREM reports `iter (EM evals, safeguards)`. `|Δ ll|` is the absolute difference in marginal log-likelihood against mirt default (at `TOL = 1e-4`).

| Case | SE | Patterns | Params | plain iter | SQUAREM iter (evals, sg) | mirt def iter | mirt NR/none iter | |Δ ll| plain vs mirt | |Δ ll| SQUAREM vs mirt | Status / notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2PL (100000 × 50) | None | 99855 | 100 | 30 | 8 (24, 0) | — | — | — | — | ok |
| 2PL (100000 × 50) | Oakes | 99855 | 100 | 30 | 8 (24, 0) | — | — | — | — | ok |
| 2-factor 2PL (10000 × 30) | None | 9966 | 62 | 20 | 5 (15, 0) | — | — | — | — | ok |
| 2-factor 2PL (10000 × 30) | Oakes | 9966 | 62 | 20 | 5 (15, 0) | — | — | — | — | ok |
| 3-factor 2PL (10000 × 30) | None | 9986 | 65 | 21 | 4 (12, 0) | — | — | — | — | ok |
| 3-factor 2PL (10000 × 30) | Oakes | 9986 | 65 | 21 | 4 (12, 0) | — | — | — | — | ok |

## Compile time and peak memory

flexpyirt compile time is cold minus warm time; peak memory is the worker process's peak resident set size (`ru_maxrss`, includes the JAX runtime). mirt memory is R's `gc()` "max used" since a reset before the fit (R heap only).

| Case | SE | plain compile (s) | plain peak RSS (MiB) | SQUAREM compile (s) | SQUAREM peak RSS (MiB) | mirt default R heap (MiB) |
|---|---|---:|---:|---:|---:|---:|
| 2PL (100000 × 50) | None | 1.177 | 923 | 1.384 | 846 | — |
| 2PL (100000 × 50) | Oakes | 1.698 | 1050 | 1.592 | 955 | — |
| 2-factor 2PL (10000 × 30) | None | 2.038 | 771 | 2.490 | 755 | — |
| 2-factor 2PL (10000 × 30) | Oakes | 3.306 | 877 | 3.696 | 869 | — |
| 3-factor 2PL (10000 × 30) | None | 2.674 | 1155 | 2.982 | 1148 | — |
| 3-factor 2PL (10000 × 30) | Oakes | 5.147 | 1594 | 4.507 | 1292 | — |
