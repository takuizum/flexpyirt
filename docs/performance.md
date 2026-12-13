# Performance

English | [日本語](performance.ja.md)

Measured wall times of `fit()` on a CPU, GPUs and a TPU, and what to set to run on a GPU or a TPU.
The comparison with R `mirt` and other IRT libraries is on the
[comparison](comparison.md#performance) page.

## Summary

- On a laptop CPU, a typical unidimensional fit (up to 20,000 respondents and 40 items) takes
  0.02–0.3 s once compiled. Compilation adds about 1–2.5 s to the first call in a Python process.
- On the CPU, SQUAREM (`BAEM(squarem=True)`) was as fast as or faster than plain EM in every case,
  up to 6.7 times faster with 200 groups.
- A GPU pays off when one EM iteration does a lot of work. Against the CPU of the same machine,
  NVIDIA T4, L4 and A100 GPUs fitted large samples, multidimensional models and many groups
  2.5–17 times faster, and unidimensional models of 1,000–20,000 respondents 0.6–2.2 times as fast.
  The first call, which compiles, is slower on a GPU, and very slow on a TPU (6.5–12 minutes).
- CPU and GPU give the same estimates up to rounding (log-likelihoods within $10^{-7}$ but in one
  case; see [GPU](#gpu)).

## How the times were measured

- Fits use `BAEM(tol=1e-4)`, 61 equally spaced quadrature points on $[-6, 6]$ (for one
  dimension) and float64. Data are simulated with fixed seeds.
- **Cold**: the first `fit()` in a new Python process, so it includes JAX/XLA compilation.
- **Warm**: the median of three further `fit()` calls in the same process. Each time stops after
  the results have been copied back to NumPy.
- The benchmarks are notebooks in the
  [flexpyirt-tutorials](https://github.com/takuizum/flexpyirt-tutorials#benchmarks) repository: open one on Google Colab to
  measure on that machine, or run it on your own. The raw results behind this page are in its
  [`benchmarks/results`](https://github.com/takuizum/flexpyirt-tutorials/tree/main/benchmarks/results) folder; they were measured with the
  scripts that the notebooks replace.

## CPU

Apple M3 (8 cores, 16 GiB), macOS, Python 3.12, JAX 0.12.1, measured on 2026-12-12
([full report](https://github.com/takuizum/flexpyirt-tutorials/blob/main/benchmarks/results/2026-12-12-apple-m3.md)).

### Unidimensional models

| Model (respondents × items) | Plain EM, warm (s) | SQUAREM, warm (s) | SQUAREM with Oakes SE, warm (s) | SQUAREM, cold (s) |
|---|---:|---:|---:|---:|
| 2PL (1,000 × 20) | 0.019 | 0.016 | 0.020 | 1.17 |
| 2PL (5,000 × 40) | 0.080 | 0.065 | 0.073 | 1.30 |
| 2PL (20,000 × 40) | 0.254 | 0.178 | 0.256 | 1.54 |
| GRM, 4 categories (2,000 × 20) | 0.068 | 0.050 | 0.057 | 1.77 |
| 3PL (5,000 × 30) | 0.170 | 0.087 | 0.103 | 2.40 |
| Two-group 2PL (2 × 3,000 × 30) | 0.193 | 0.102 | 0.121 | 1.92 |

### Larger and multidimensional models

The multidimensional models use the default product grid: 31 points per dimension for two factors
(961 nodes) and 15 for three factors (3,375 nodes)
([full report](https://github.com/takuizum/flexpyirt-tutorials/blob/main/benchmarks/results/2026-12-12-apple-m3-scaling.md)).

| Model (respondents × items) | Plain EM, warm (s) | SQUAREM, warm (s) | SQUAREM with Oakes SE, warm (s) | SQUAREM, cold (s) |
|---|---:|---:|---:|---:|
| 2PL (100,000 × 50) | 2.57 | 2.05 | 2.45 | 3.44 |
| Two-factor 2PL (10,000 × 30) | 1.05 | 1.05 | 1.46 | 3.54 |
| Three-factor 2PL (10,000 × 30) | 3.85 | 2.93 | 3.09 | 5.91 |

### Many groups

2PL with 20 items invariant across groups, 200 respondents per group, and a free mean and variance
in every group but the first; estimates only
([full report](https://github.com/takuizum/flexpyirt-tutorials/blob/main/benchmarks/results/2026-12-12-apple-m3-many-groups.md)).

| Groups | Plain EM, warm (s) | SQUAREM, warm (s) | SQUAREM, cold (s) |
|---:|---:|---:|---:|
| 10 | 0.47 | 0.16 | 2.47 |
| 50 | 5.32 | 1.44 | 3.67 |
| 200 | 41.87 | 6.29 | 9.21 |

### Fitting many models at once

Some tasks fit many models of the same shape: likelihood-ratio DIF tests refit the model once per
item, and `fit(n_starts=...)` fits one model per start. flexpyirt fits them together in one
compiled computation
([raw results](https://github.com/takuizum/flexpyirt-tutorials/blob/main/benchmarks/results/2026-12-12-apple-m3-batched.json)).

| Task | Warm (s) | Cold (s) |
|---|---:|---:|
| DIF likelihood-ratio tests of all 30 items (two-group 2PL, 2 × 2,000 respondents): 30 refits | 1.33 | 2.62 |
| 16 starts of a 2PL with a two-component normal-mixture latent density (2,000 × 20), one by one | 1.15 | 2.94 |
| The same 16 starts, together (default) | 0.74 | 3.02 |

## GPU

Three Google Colab machines, measured on 2026-12-12 and 2026-12-13 with `jax[cuda12]` 0.12.1,
each against the CPU of the same machine:

- **NVIDIA T4** (16 GB), with 2 vCPUs (Intel Xeon 2.0 GHz)
  ([comparison tables](https://github.com/takuizum/flexpyirt-tutorials/tree/main/benchmarks/results/colab/2026-12-12-tesla-t4)).
- **NVIDIA L4** (24 GB), with 12 vCPUs (Intel Xeon 2.2 GHz)
  ([comparison tables](https://github.com/takuizum/flexpyirt-tutorials/tree/main/benchmarks/results/colab/2026-12-12-nvidia-l4)).
- **NVIDIA A100** (40 GB), with the same CPU as the L4 machine
  ([comparison tables](https://github.com/takuizum/flexpyirt-tutorials/tree/main/benchmarks/results/colab/2026-12-13-nvidia-a100)).

The T4 and L4 run float64 at a small fraction of their float32 speed; the A100 runs it at half
speed. The table shows SQUAREM without standard errors: the warm time on each GPU, and the
speed-up, which is the time on the same machine's CPU divided by the time on the GPU (above 1 means
the GPU is faster; the CPU times are in the comparison tables). Plain EM and fits with Oakes
standard errors give similar speed-ups.

| Model (respondents × items) | T4 (s) | Speed-up | L4 (s) | Speed-up | A100 (s) | Speed-up |
|---|---:|---:|---:|---:|---:|---:|
| 2PL (1,000 × 20) | 0.091 | 0.64 | 0.065 | 0.93 | 0.070 | 0.87 |
| 2PL (5,000 × 40) | 0.182 | 1.11 | 0.120 | 1.43 | 0.122 | 1.46 |
| 2PL (20,000 × 40) | 0.266 | 2.18 | 0.216 | 1.86 | 0.213 | 1.94 |
| GRM, 4 categories (2,000 × 20) | 0.132 | 1.20 | 0.092 | 1.55 | 0.099 | 1.46 |
| 3PL (5,000 × 30) | 0.197 | 1.86 | 0.135 | 1.56 | 0.137 | 1.55 |
| Two-group 2PL (2 × 3,000 × 30) | 0.224 | 1.34 | 0.164 | 1.38 | 0.174 | 1.36 |
| 2PL (100,000 × 50) | 1.22 | 3.86 | 1.02 | 2.74 | 0.96 | 2.97 |
| Two-factor 2PL (10,000 × 30) | 0.29 | 7.66 | 0.23 | 4.01 | 0.15 | 6.01 |
| Three-factor 2PL (10,000 × 30) | 0.63 | 12.33 | 0.42 | 7.93 | 0.20 | 17.18 |
| 10 groups (10 × 200 × 20) | 0.195 | 1.12 | 0.139 | 1.32 | 0.152 | 1.21 |
| 50 groups (50 × 200 × 20) | 0.71 | 3.17 | 0.46 | 2.51 | 0.37 | 3.20 |
| 200 groups (200 × 200 × 20) | 4.22 | 5.84 | 1.88 | 5.44 | 1.14 | 9.25 |

Fitting many models at once (the same tasks as on the CPU above), warm times in seconds:

| Task | T4 machine CPU | T4 | L4 machine CPU | L4 | A100 machine CPU | A100 |
|---|---:|---:|---:|---:|---:|---:|
| DIF likelihood-ratio tests of all 30 items: 30 refits | 5.05 | 4.05 | 4.01 | 3.06 | 4.13 | 2.93 |
| 16 starts, one by one | 3.07 | 2.78 | 2.26 | 2.37 | 2.29 | 2.40 |
| 16 starts, together (default) | 2.48 | 1.74 | 2.28 | 1.32 | 2.30 | 1.32 |

- **Where a GPU helps**: the more work one EM iteration does, the larger the gain. Small
  unidimensional models run at about the CPU's speed or slower; large samples, multidimensional
  models and many groups run 2.5–17 times faster. Fitting many models together gains more on a GPU
  than on a CPU.
- **Fast float64 matters for the heaviest fits**: the L4 and A100 machines have the same CPU, and
  the two GPUs are about equally fast up to 20,000 respondents. On the three-factor model and with
  200 groups the A100 is 1.6–2.1 times as fast as the L4 (17 and 9 times the CPU's speed).
- **The first call is slower on a GPU**: compiling for the GPU takes longer. On the L4, cold fits
  of the unidimensional and multidimensional models took 6–13 s without standard errors and
  14–28 s with Oakes standard errors, against 2.4–9 s and 3.7–11 s on its CPU; the A100 took
  5.7–11 s and 11–20 s. On the T4 the cold times were close to, or below, those of its slower CPU.
- **Same estimates**: every fit took the same number of iterations on the CPU and the GPU, and the
  log-likelihoods differ by at most $10^{-7}$, with one exception. The 200-group SQUAREM fit
  stopped after 118 iterations on the CPU and after 108–113 on the GPUs, and the log-likelihoods
  differ by up to $1.3 \times 10^{-3}$ (relative $3 \times 10^{-9}$). All of them converged; on a
  GPU the sums are rounded in a different order, so the SQUAREM steps differ slightly and the
  stopping rule fires at another iteration. For the same reason, repeating a fit on a GPU can
  change the last digits of the result.
- **Memory**: GPU memory in use peaked at about 100–730 MiB.
- **float32 warmup**: `BAEM(warmup_dtype="float32")` did not make these fits consistently faster on
  any of the GPUs (some ran faster, others slower), and it about doubled the cold time (the model
  is compiled in both precisions).

## TPU

A TPU v5e on Google Colab (2026-12-12), `jax[tpu]` 0.12.1, single fits without standard errors.
TPUs have no native float64 arithmetic. The run was cut short, so there is no CPU of the
same machine to compare with and no larger models
([log](https://github.com/takuizum/flexpyirt-tutorials/tree/main/benchmarks/results/colab/2026-12-12-tpu-v5e-partial)).

| Model (respondents × items) | Plain EM, warm (s) | SQUAREM, warm (s) | SQUAREM, cold (s) |
|---|---:|---:|---:|
| 2PL (1,000 × 20) | 0.099 | 0.073 | 579 |
| 2PL (5,000 × 40) | 0.247 | 0.175 | 536 |
| 2PL (20,000 × 40) | 0.459 | 0.303 | 538 |
| GRM, 4 categories (2,000 × 20) | 0.152 | 0.113 | 628 |
| 3PL (5,000 × 30) | 0.336 | 0.204 | 714 |

- Once compiled, the TPU fits about as fast as the GPUs above or somewhat slower, with the same
  iterations and log-likelihoods as the CPU.
- Compiling takes 6.5–12 minutes per fit (plain EM 6.5–8.5 minutes), and the Python process used
  18–24 GB of host memory while compiling. In float64 the compilation outweighs the fit itself
  unless the same compiled model is reused many times in one process.

H100 has not been measured.

## Running on a GPU or a TPU

No option of `fit()` selects the device: flexpyirt runs on the device JAX uses by default, which
is a GPU or a TPU when the matching JAX is installed.

1. Install a JAX build for the accelerator, at the version you already have, for example
   `jax[cuda12]` for an NVIDIA GPU (it also works with a CUDA 13 driver) or `jax[tpu]` for a TPU.
   See the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html).
2. Choose the precision (float64 below; leave `jax_enable_x64` off for float32) and check which
   device JAX uses:

```python
import jax

jax.config.update("jax_enable_x64", True)
print(jax.default_backend())  # "gpu" or "tpu" when the accelerator is used, "cpu" otherwise
```

- Set the environment variable `JAX_PLATFORMS=cuda` (or `tpu`) before starting Python to make JAX
  fail if the accelerator is missing, instead of falling back to the CPU; `JAX_PLATFORMS=cpu` keeps
  a run on the CPU.
- JAX reserves 75% of the GPU memory when it starts. When other processes share the GPU, set
  `XLA_PYTHON_CLIENT_PREALLOCATE=false`.
- flexpyirt computes in float64 when `jax_enable_x64` is on and in float32 otherwise
  ([setup](guide.md#1-setup)); the timings on this page are float64. Most consumer and workstation
  GPUs run float64 at 1/32 to 1/64 of their float32 speed, while data-centre GPUs such as the A100
  and H100 run it at half speed. TPUs have no native float64 arithmetic, so expect float64 to be
  slow there; the first fit in float64 on a GPU or TPU emits a `PrecisionWarning` that recommends
  float32. In float32, flexpyirt computes its matrix products in full float32 precision, not in
  the TF32 or bfloat16 that JAX uses by default on some GPUs and on TPUs.
- Only one device is used: a machine with several GPUs fits on the first.

### On Google Colab

A Colab GPU is the quickest way to try flexpyirt on a GPU without owning one.

1. Choose a GPU runtime (Runtime → Change runtime type). The T4 is the GPU of the free plan; the
   L4 and the A100 use compute units of a paid plan.
2. Install flexpyirt, then check the device as above. If `jax.default_backend()` prints `"cpu"`
   on a GPU runtime, the installed JAX is the CPU build. Install the CUDA build at the same
   version and restart the runtime:

```python
import jax

%pip install -q "jax[cuda12]=={jax.__version__}"
```

The CUDA libraries are a download of several hundred megabytes, so this takes a few minutes.

The same runtime can be rented from a terminal with the
[Colab CLI](https://pypi.org/project/google-colab-cli/), which runs a notebook on it and returns
the executed copy:

```bash
uv tool install google-colab-cli
colab new -s gpu-run --gpu L4          # signs in with a Google account the first time
colab exec -s gpu-run -f notebook.ipynb --timeout 0
colab stop -s gpu-run
```

- `--timeout` is the time allowed without output (30 seconds by default); `0` removes the limit,
  which long fits need.
- Stop the session when you are done. A running session keeps using compute units; `colab usage`
  shows what is left.

When you compare a GPU with a CPU there:

- The first fit includes compilation, which takes longer on a GPU. Compare the later fits to see
  the speed of the device, and the first fit to see what a single interactive fit costs.
- The CPU of a Colab VM is small (2 vCPUs with the T4), so a speed-up measured against it is not
  the speed-up against your own machine.
- Colab VMs are shared and their times vary more than a local machine's. Repeat a measurement in
  the same session before drawing a conclusion from a difference.
- Because JAX reserves most of the GPU memory when it starts, `nvidia-smi` does not show what a
  fit needs. Read `jax.devices()[0].memory_stats()["peak_bytes_in_use"]` after the fit instead.

The notebook
[GPU against the CPU of the same machine](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/perf_gpu.ipynb)
does all of this: opened on a GPU runtime, it installs what is needed, fits the same models on
both devices and shows the times and the speed-up.
