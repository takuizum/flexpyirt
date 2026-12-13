# Benchmarks (flexpyirt vs. R `mirt`)

English | [日本語](README.ja.md)

Wall-time comparison between **flexpyirt** (JAX on CPU) and R **`mirt`** on identical deterministic
simulated datasets at `TOL = 1e-4` with 61 quadrature points on `[-6, 6]`.

Latest committed results: [results/2026-11-21-apple-m5.md](results/2026-11-21-apple-m5.md)
([JSON](results/2026-11-21-apple-m5.json)), measured with no other workload running.

## How to run

Manage Python with `uv` only (never `pip`). R benchmarks require R 4.4+ with `mirt` and `jsonlite`
installed.

### Full suite (~4 minutes on Apple M5; under ~15 minutes on a typical laptop)

```bash
uv run python benchmarks/data.py
uv run python benchmarks/run_flexpyirt.py
Rscript benchmarks/run_mirt.R
uv run python benchmarks/report.py
```

### Quick mode (< 1 minute)

Runs a smaller subset (`2pl_n1000_j20` and `grm4_n2000_j20`) with 1 warm repeat:

```bash
uv run python benchmarks/data.py --quick
uv run python benchmarks/run_flexpyirt.py --quick
Rscript benchmarks/run_mirt.R --quick
uv run python benchmarks/report.py --stem quick-check
```

To run flexpyirt only (without R), pass `--no-mirt` to `report.py`. To select specific cases, pass
`--cases <name>...` to `data.py`, `run_flexpyirt.py`, and `run_mirt.R`.

Simulated CSV files and raw per-engine JSON files are written to `benchmarks/data/` (git-ignored).
Merged reports are written to `benchmarks/results/<date>-<host-short>.{json,md}`.

## What is measured

### Datasets (`benchmarks/data.py`)

All datasets are simulated with fixed NumPy seeds so Python and R fit identical response matrices:

| Case | Model | Size `(N, J)` | Notes |
|---|---|---:|---|
| `2pl_n1000_j20` | 2PL | `(1000, 20)` | Single group, $N(0, 1)$ |
| `2pl_n5000_j40` | 2PL | `(5000, 40)` | Single group, $N(0, 1)$ |
| `2pl_n20000_j40` | 2PL | `(20000, 40)` | Single group, $N(0, 1)$ |
| `grm4_n2000_j20` | GRM ($K=4$) | `(2000, 20)` | Single group, $N(0, 1)$ |
| `3pl_n5000_j30` | 3PL | `(5000, 30)` | Single group, interior asymptotes ($g \in [0.12, 0.25]$) |
| `twogroup_2pl_n6000_j30` | 2-group 2PL | `(2 × 3000, 30)` | 10 anchors (`q01`–`q10`), focal $N(0.5, 1.2)$ free |

### Estimators and timing

- **flexpyirt** (`benchmarks/run_flexpyirt.py`):
  - `BAEM(tol=1e-4, max_iter=2000, squarem=False)` and `BAEM(tol=1e-4, max_iter=2000, squarem=True)`.
  - `se=None` and `se="oakes"`.
  - **Cold time**: first `fit()` call in a fresh Python subprocess (`JAX_PLATFORMS=cpu`), so it
    genuinely includes JAX/XLA compilation and cannot reuse another configuration's JIT cache.
  - **Warm time**: median of 3 repeated `fit()` calls after the cold call in the same process,
    timed with `time.perf_counter()` after results are materialized on the host as NumPy arrays.
- **R `mirt`** (`benchmarks/run_mirt.R`):
  - **Default settings** (`TOL = 1e-4`, default acceleration `"Ramsay"` and default optimizer
    `"BFGS"` / `"nlminb"`), and **validation settings** (`optimizer = "NR"`, `accelerate = "none"`).
  - `SE = FALSE` and `SE = TRUE, SE.type = "Oakes"`.
  - Same grid: `quadpts = 61` and `theta_lim = c(-6, 6)` passed inside `technical = list(...)`
    (verified against `m@Model$Theta`).
  - Median elapsed time of 3 runs via `system.time()`.
- **Sanity check** (`benchmarks/report.py`):
  - Reports iterations, flexpyirt EM map evaluations and SQUAREM safeguard counts, convergence
    status, and $|\Delta \log L|$ between flexpyirt and `mirt`.

## Many groups (#79)

Three cases with every item invariant across groups and free focal means and variances
(`manygroups_2pl_g10`, `_g50`, `_g200`: 200 respondents per group, 20 2PL items), run separately
from the default suite (mirt needs about 10–40 minutes per fit at 50 groups):

```bash
uv run python benchmarks/data.py --many-groups
uv run python benchmarks/run_flexpyirt.py --quick --many-groups
Rscript benchmarks/run_mirt.R --quick --cases manygroups_2pl_g10
Rscript benchmarks/run_mirt.R --quick --cases manygroups_2pl_g50 --algos default
Rscript benchmarks/run_mirt.R --quick --cases manygroups_2pl_g200 --algos default --se none
```

`report.py` adds compile time (cold minus warm) and peak memory (`ru_maxrss` for flexpyirt; R's
`gc()` "max used" for mirt) when the raw files have them. Results:
[results/2026-11-26-many-groups.md](results/2026-11-26-many-groups.md), measured in quick mode
(one warm repeat) on a shared 16-core Xeon that other jobs loaded heavily, so treat the times as
rough. With SQUAREM, flexpyirt's warm fit is 0.5 s, 7 s and 91 s for 10, 50 and 200 groups against
31 s and 626 s for mirt's default at 10 and 50 groups; compile time stays at 1–5 s and peak
memory below 1 GiB at 200 groups. For comparison, the E-step before #79 (every pattern under every
group) took 86 s warm for a 50-group plain-EM fit that the group-blocked E-step ran in 23 s on the
same machine at the time (DESIGN §26).

## Mixture (EMM) M-step for 3PL / 4PL (#165)

`benchmarks/emm_3pl.py` compares `BAEM(asymptote_m_step="mixture")` with the default `"joint"`
M-step (flexpyirt only, no R):

```bash
uv run python benchmarks/emm_3pl.py speed
uv run python benchmarks/emm_3pl.py small --n-persons 500 --n-items 10 --reps 25 [--squarem]
uv run python benchmarks/emm_3pl.py report
```

Results: [results/2026-11-28-emm-3pl.md](results/2026-11-28-emm-3pl.md). The mixture M-step
reaches the same maximum but needs 4–60× the iterations and 3–40× the wall time, and it does not
converge more often in small samples (DESIGN §15.49).

### Batched fits (DIF refits, multi-start)

`run_batched.py` compares fitting many models of one design one by one with fitting them in one
batch (DESIGN §30): the 30 likelihood-ratio refits of `FitResult.dif(scheme="drop")` on a
two-group 2PL, and 16 starts of a `NormalMixture(2)` 2PL. Each workload runs in a fresh process
(cold includes compilation; warm is the median of `--repeats` further calls). On a revision
without the batch code only the one-by-one variants run, so the same script measures a base
checkout:

```bash
uv run python benchmarks/run_batched.py --out batched.json
```

## Other IRT libraries

`benchmarks/libraries/` times flexpyirt against R `mirt`, TAM and ltm, and the Python packages mirt
and IRTorch, without standard errors, on the same CSV files. It records CPU time summed over all
threads besides wall time, since the packages use different numbers of cores. Latest results:
[results/2026-12-12-apple-m3-libraries.md](results/2026-12-12-apple-m3-libraries.md).

```bash
uv run python benchmarks/data.py
uv run python benchmarks/libraries/run_flexpyirt.py benchmarks/data/libraries_flexpyirt.json
Rscript benchmarks/run_mirt.R --algos default --se none --out benchmarks/data/libraries_mirt_r.json
Rscript benchmarks/libraries/run_r.R benchmarks/data benchmarks/data/libraries_r.json 3
```

The Python packages are not dependencies of flexpyirt; install them in a separate environment and
run `benchmarks/libraries/run_python.py` there (its docstring has the commands), then merge:

```bash
uv run python benchmarks/libraries/report.py --stem <date>-<host>-libraries --machine "<machine>" \
    --flexpyirt benchmarks/data/libraries_flexpyirt.json \
    --mirt benchmarks/data/libraries_mirt_r.json --r benchmarks/data/libraries_r.json \
    --mirt-py benchmarks/data/libraries_mirt_py.json --irtorch benchmarks/data/libraries_irtorch.json
```

## MH-RM

`benchmarks/mhrm.py` and `benchmarks/mhrm_mirt.R` compare `fit(method=MHRM())` with mirt's
`method = "MHRM"` on five simulated multidimensional cases (three correlated factors with 2PL or
GRM items for 2,000 to 50,000 persons, and an exploratory six-factor 2PL). Both run their defaults,
which are the same (150 burn-in, 100 SEM and at most 2000 stage-III cycles, `tol = 1e-3`, 5
Metropolis steps), without standard errors, with three keys / seeds per case. The report gives the
total wall time and its two parts: the cycles, and the marginal log-likelihood of the result
(quadrature in flexpyirt; a Monte Carlo estimate with 5000 draws in mirt, which is most of mirt's
total time).

```bash
uv run python benchmarks/mhrm.py data
uv run python benchmarks/mhrm.py run
Rscript benchmarks/mhrm_mirt.R
uv run python benchmarks/mhrm.py report
```

`--cases <name>...` restricts `run` and `mhrm_mirt.R` to some cases (the 50,000-person case takes
mirt about 6 minutes per fit). Each flexpyirt case runs in a fresh process: the first fit is cold
(with compilation), the following ones warm.

Results: [results/2026-12-13-mhrm.md](results/2026-12-13-mhrm.md) (Apple M3, mirt 1.46.1 from
CRAN). A warm flexpyirt fit takes 1/3.4 to 1/13 of mirt's total time and a cold one 1/2.6 to 1/12.
The cycles alone are 1.3× (GRM) to 5.7× (six factors) faster, with about the same number of cycles; the
rest of the difference is mirt's Monte Carlo log-likelihood.

## Caveats

- **Compile time vs. warm time**: JAX compiles each `(model family, padded pattern bucket, se)`
  computation on the first call (a cold EM fit takes ~0.8–1.1 s on CPU, more with Oakes SE on large
  problems).
  For a single one-off fit of a small dataset, R `mirt` (precompiled C++) is faster than a cold
  flexpyirt call. Within a long-lived session (notebooks, simulations, repeated fits), only warm
  time is paid after the first call.
- **CPU only and threading**: `run_flexpyirt.py` forces `JAX_PLATFORMS=cpu`. XLA CPU may use
  multiple threads internally, whereas R `mirt` runs single-threaded by default unless
  `mirtCluster()` is configured. GPU acceleration is not measured here; see
  [DESIGN §9](../docs/dev/DESIGN.md#9-performance). To measure on a GPU / TPU (Google Colab), see
  [GPU.md](GPU.md) (`--platform cuda|tpu`).
- **Machine dependence**: Absolute times and ratios depend strongly on CPU architecture, memory
  bandwidth, OS, BLAS/XLA backend, and library versions. Treat the committed table as one hardware
  data point and rerun on your own machine when making performance decisions.
- **Oakes SE at large `(N, J)`**: `se="oakes"` differentiates $Q(\eta \mid \eta')$ via forward-over-reverse
  autodiff (`jacfwd(grad)`). At `N = 20000, J = 40` (19,859 unique patterns padded to 32,768),
  Oakes SE dominates total wall time (~3.1–3.5 s vs. ~0.3–0.4 s for EM).

## Note on the SQUAREM default

`BAEM(squarem=False)` is kept as the default; this benchmark does not change it. In the
[2026-11-21 Apple M5 results](results/2026-11-21-apple-m5.md):

- **Warm runs**: `squarem=True` cuts EM evaluations by 33–69% across all 6 cases and reduces warm
  wall time on every case (`0.38×–0.87×` of plain EM with `se=None`, `0.38×–0.90×` overall; up to
  2.6× faster on two-group 2PL and 1.8× faster on 3PL), with at most 1 safeguard intervention per
  case.
- **Cold runs**: `squarem=True` adds ~0.05–0.4 s of extra JIT compilation time with `se=None`,
  making plain EM faster for a single cold call on all 6 cases (by only 0.05 s on two-group 2PL).

Whether to flip the default therefore depends on the expected workload (one-off scripts vs.
repeated/slow-converging fits) and is left to the maintainer.
