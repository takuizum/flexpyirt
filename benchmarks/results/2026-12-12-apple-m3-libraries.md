# Benchmark results: IRT libraries (Apple M3, 8 cores, 16 GB)

Measured on Apple M3, 8 cores, 16 GB. Without standard errors; the median of repeated warm runs (after a first call that imports, compiles and caches). `—`: the package has no such model. `*`: did not converge, or the log-likelihood is more than 0.5 below flexpyirt's (the fit did not reach the maximum).

Settings: `TOL = 1e-4` and 61 quadrature points. flexpyirt, R mirt and TAM use 61 equally spaced points on `[-6, 6]`; mirt (Python), ltm and IRTorch take Gauss–Hermite points only. IRTorch has no tolerance (Adam with a learning-rate schedule) and uses quasi-Monte Carlo integration for the GRM and the 3PL, since it diverges with Gauss–Hermite points there. ltm runs with its default iterations. TAM has no graded response model; ltm and IRTorch have no multiple-group model. The two-group model in TAM splits the non-anchor items into group-specific items.

Environment: JAX 0.12.1; R version 4.5.2 (2025-10-31); PyTorch 2.15.0.

## Wall time (seconds)

| Case | flexpyirt 0.3.0 | flexpyirt (SQUAREM) | mirt (Python) 1.2.0 | IRTorch 0.5.7 | mirt (R) 1.46.1 | TAM 4.3.25 | ltm 1.2.0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2PL (1000 × 20) | 0.0167 | 0.0147 | 0.00616 | 1.56 | 0.065 | 0.033 | 0.879 |
| 2PL (5000 × 40) | 0.0709 | 0.0548 | 0.0503 | 19.4 * | 0.477 | 0.496 | 12.8 |
| 2PL (20000 × 40) | 0.216 | 0.15 | 0.337 | 73.6 * | 1.08 | 1.78 | 62.6 |
| GRM K=4 (2000 × 20) | 0.0554 | 0.0408 | 0.0935 | 1.17 * | 0.207 | — | 5.61 |
| 3PL (5000 × 30) | 0.111 | 0.0678 | 0.102 | 2.21 * | 1.2 | 34.3 * | 13.4 |
| 2-group 2PL (2×3000 × 30) | 0.135 | 0.0651 | 0.301 | — | 1.05 | 2.31 | — |

## CPU time (seconds, all threads)

| Case | flexpyirt 0.3.0 | flexpyirt (SQUAREM) | mirt (Python) 1.2.0 | IRTorch 0.5.7 | mirt (R) 1.46.1 | TAM 4.3.25 | ltm 1.2.0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2PL (1000 × 20) | 0.0207 | 0.0176 | 0.0385 | 5.78 | 0.064 | 0.034 | 0.879 |
| 2PL (5000 × 40) | 0.121 | 0.0887 | 0.359 | 74.7 * | 0.477 | 0.496 | 12.8 |
| 2PL (20000 × 40) | 0.42 | 0.271 | 2.46 | 284 * | 1.08 | 1.78 | 61.4 |
| GRM K=4 (2000 × 20) | 0.0811 | 0.0566 | 0.13 | 3.87 * | 0.206 | — | 5.46 |
| 3PL (5000 × 30) | 0.191 | 0.11 | 0.572 | 7.46 * | 1.2 | 34.2 * | 13.4 |
| 2-group 2PL (2×3000 × 30) | 0.339 | 0.143 | 1.08 | — | 1.05 | 2.3 | — |

## Log-likelihood minus flexpyirt's

| Case | flexpyirt 0.3.0 | flexpyirt (SQUAREM) | mirt (Python) 1.2.0 | IRTorch 0.5.7 | mirt (R) 1.46.1 | TAM 4.3.25 | ltm 1.2.0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2PL (1000 × 20) | +0 | +1.2e-06 | -0.00019 | -0.19 | -1.4e-07 | -2.2e-05 | +3.1e-06 |
| 2PL (5000 × 40) | +0 | +0.00061 | +0.00094 | -0.61 | +0.00045 | +0.00041 | +0.0016 |
| 2PL (20000 × 40) | +0 | +0.00049 | -0.0022 | -7.2 | -0.00096 | +0.00027 | -0.0061 |
| GRM K=4 (2000 × 20) | +0 | +2.2e-05 | -0.00013 | -1.1 | -0.00015 | — | -0.0011 |
| 3PL (5000 × 30) | +0 | +0.00019 | +0.0029 | -3.4 | -0.00064 | -38 | +0.00038 |
| 2-group 2PL (2×3000 × 30) | +0 | +0.00085 | -0.00041 | — | +7e-05 | +0.00011 | — |
