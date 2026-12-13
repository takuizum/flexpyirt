# GPU / TPU benchmarks (Google Colab CLI)

English | [日本語](GPU.ja.md)

flexpyirt runs unchanged on the CUDA and TPU builds of JAX, but whether it is faster there has not
been measured. This page describes how to rent a GPU / TPU runtime with the
[Google Colab CLI](https://github.com/googlecolab/google-colab-cli) and run the existing benchmarks
against the CPU of the same VM.

## What is measured

`benchmarks/colab/run_remote.sh PLATFORM [quick|full]` runs the following on the chosen backend and
on the CPU of the same VM (`JAX_PLATFORMS=cpu`). The CPU baseline comes from the same VM because a
Colab VM's CPU differs from a local Mac's.

| # | Suite | Script | Question |
|---|---|---|---|
| 1 | Single fits (2PL, GRM, 3PL, two groups; plain EM and SQUAREM; no SE and Oakes) | `run_flexpyirt.py --platform` | Does one small-to-medium fit get faster? |
| 2 | float32 warmup (`BAEM(warmup_dtype="float32")`) | `run_flexpyirt.py --warmup-dtype float32` | Does it pay off on a GPU with slow float64? (DESIGN §29; never measured on a GPU) |
| 3 | Batched fits (30 DIF refits, 16 starts) | `run_batched.py --platform` | `vmap` (the GPU / TPU default) vs `lax.map` vs one by one (§30) |
| 4 | Many groups (G = 10, 50, 200; `full` only) | `run_flexpyirt.py --many-groups` | Does the group-blocked E-step (§26) get faster? |

`--platform` takes `cpu` (default), `cuda` or `tpu` and becomes each worker's `JAX_PLATFORMS`. The raw
JSON also records:

- `jax_devices` and `device_kind`
- the GPU / TPU peak memory `device_peak_mb` (`peak_bytes_in_use` from `Device.memory_stats()`)

`run_batched.py` gained a `batched_map` variant that forces `lax.map`, so `vmap` can be compared with
it on an accelerator too.

At the end, `benchmarks/colab/compare.py` lines up the CPU and accelerator results per case:

- the warm-time ratio (CPU / accelerator; above 1 means the accelerator is faster)
- cold times
- iteration counts
- $|\Delta\log L|$

Every backend computes in float64, so $\log L$ should agree to about the convergence tolerance. If
the difference is large or the iteration counts differ, suspect the backend's numerics before
looking at speed.

## Before you start

1. **Colab plan.** Accelerators other than T4 (L4, A100, H100, TPU) and `--high-mem` most likely need
   Colab Pro / Pro+ (the CLI docs only say that T4 is the free-tier GPU). Check the remaining compute
   units with `colab usage`.
2. **Install the Colab CLI** (macOS / Linux).
   ```bash
   uv tool install google-colab-cli
   ```
   The first command starts an OAuth copy-and-paste sign-in. The token is stored in the OS keyring.
3. **Pick the commit to measure.** `bundle.sh` packs `git archive HEAD`, so commit the changes you
   want to measure (it warns when there are uncommitted changes). The tarball carries a `REVISION`
   file (the commit SHA), which is recorded in `environment.txt`.

## Steps (one accelerator)

An example with L4. The `-s` session name is up to you.

```bash
bash benchmarks/colab/bundle.sh
```

```bash
colab new -s fpb-l4 --gpu L4
```

```bash
colab upload -s fpb-l4 benchmarks/data/flexpyirt-src.tgz /content/flexpyirt-src.tgz
```

```bash
colab exec -s fpb-l4 --timeout 0 <<'EOF'
%%bash
set -e
mkdir -p /content/flexpyirt
tar -xzf /content/flexpyirt-src.tgz -C /content/flexpyirt
bash /content/flexpyirt/benchmarks/colab/run_remote.sh cuda full
EOF
```

```bash
mkdir -p benchmarks/data/colab && colab download -s fpb-l4 /content/flexpyirt-bench-cuda.tgz benchmarks/data/colab/l4.tgz
```

```bash
colab stop -s fpb-l4
```

- For a TPU, use `colab new -s fpb-v6e --tpu v6e1`, run `run_remote.sh tpu full`, and download
  `flexpyirt-bench-tpu.tgz`.
- Start with `quick` (two cases, one warm repeat) to check that everything works; it takes a few
  minutes on an L4. `full` covers many case and SE combinations plus the many-group cases, so expect
  tens of minutes.
- On the VM, `run_remote.sh` does the following:
  1. Installs uv if it is missing.
  2. Builds the locked environment with `uv sync --frozen --no-dev` (no development dependencies).
  3. Adds `jax[cuda12]` (change it with `JAX_CUDA_EXTRA=cuda13`) or `jax[tpu]` at the locked JAX
     version.
  4. Checks with `jax.devices()` that the accelerator is visible before measuring, and stops at
     once if it is not.
- **Always run `colab stop` when you are done.** A running session keeps using compute units.

### Several accelerators in one go

```bash
bash benchmarks/colab/bundle.sh
for spec in "t4 --gpu T4 cuda" "l4 --gpu L4 cuda" "a100 --gpu A100 cuda" "v6e --tpu v6e1 tpu"; do
  set -- $spec; name="fpb-$1"; platform="$4"
  colab new -s "$name" "$2" "$3"
  colab upload -s "$name" benchmarks/data/flexpyirt-src.tgz /content/flexpyirt-src.tgz
  printf '%%%%bash\nset -e\nmkdir -p /content/flexpyirt\ntar -xzf /content/flexpyirt-src.tgz -C /content/flexpyirt\nbash /content/flexpyirt/benchmarks/colab/run_remote.sh %s full\n' "$platform" \
    | colab exec -s "$name" --timeout 0
  mkdir -p benchmarks/data/colab
  colab download -s "$name" "/content/flexpyirt-bench-$platform.tgz" "benchmarks/data/colab/$1.tgz"
  colab stop -s "$name"
done
```

## Reading the results

Unpack with `tar -xzf benchmarks/data/colab/l4.tgz -C benchmarks/data/colab`. The folder
`<device_kind>/` (for example `nvidia-l4/`) then holds:

| File | Contents |
|---|---|
| `compare.md` | Single fits, CPU vs accelerator (speed ratio, cold, iterations, $\lvert\Delta\log L\rvert$, device peak memory) |
| `compare-warmup.md` | CPU (float64 only) vs accelerator with the float32 warmup |
| `compare-manygroups.md` | Many groups, CPU vs accelerator (`full` only) |
| `raw-batched-cuda.json` / `raw-batched-cpu.json` | Batched fits: cold / warm of `loop` (one by one), `batched` (default), `batched_vmap`, `batched_map` |
| `flex-*.{md,json}` / `manygroups-*.{md,json}` | The usual `report.py` tables and their JSON (without mirt) |
| `raw-*.json` | Raw output of `run_flexpyirt.py` and `run_batched.py`, which can be passed to `report.py` or `compare.py` again |
| `environment.txt`, `nvidia-smi.txt`, `lscpu.txt`, `free.txt`, `*.log` | Versions, hardware, run logs |

What to look for:

- **The warm ratio is the main measure.** Cold time includes compilation and tends to be longer on
  an accelerator. For one-off interactive fits, cold time is what you pay.
- **Dependence on problem size.** The existing cases are small (at most 20000×40), so the expected
  pattern is slower on small cases and faster on large ones and with many groups. Check whether that
  holds as the cases grow.
- **Batched fits.** How much larger the `batched` / one-by-one ratio is on a GPU than on the CPU. The
  gap between `batched_vmap` and `batched_map` tests the decision to make `vmap` the GPU default
  (§30.4).
- **float64 throughput.** Published figures: T4 runs float64 at about 1/32 of its float32 rate, L4 at
  about 1/64, A100 and H100 at about 1/2. The warmup should help more on T4 / L4 than on A100.
- **TPU.** TPUs have no float64 units. The run may be extremely slow or stop with an error; record
  that as a result too.

## Caveats

- **Noise.** Colab VMs are shared, so the spread is larger than on a local machine. Confirm any
  difference you draw a conclusion from with a second run in the same session.
- **The CPU baseline is the VM's CPU.** A T4 VM, for example, has few vCPUs. "Is the GPU faster than
  my Mac?" is a separate comparison against the local results in `benchmarks/results/`.
- **GPU memory preallocation.** By default JAX reserves 75% of GPU memory up front, so the usage shown
  by `nvidia-smi` is not what is actually used. Read `device_peak_mb` instead.
- **Colab CLI behaviour (checked with 0.8.1).**
  - `colab exec --timeout` limits the time without output, default 30 s, with `0` for no limit. The
    benchmarks go quiet for long stretches, so use `0`.
  - `colab upload` sends one file at a time, which is why the source goes as a tarball.
  - The kernel's working directory is not documented, so the steps use absolute `/content` paths.
- **Colab's Python environment.** Colab configures uv to use the system Python (`/usr`, 3.13), so a
  bare `uv pip install` installs there instead of into `.venv`. `run_remote.sh` names the target with
  `--python .venv/bin/python`. The project environment follows `.python-version` and is built on the
  VM's Python 3.12.
- **First run (2026-12-11, T4, quick).** The VM had 2 vCPUs (Xeon 2.0 GHz) and a driver for CUDA
  13.0; `jax[cuda12]` worked. The CUDA libraries (`nvidia-nvshmem-cu12` alone is 650 MB) are
  downloaded on every run, so setup takes a few minutes before measuring starts.
- **Committing results.** Put the unpacked `compare*.md` and `raw-*.json` in
  `benchmarks/results/<date>-colab-<device>/` and add a one-line summary with a link to `README.md` /
  `README.ja.md`. Do not commit the tarballs or the source tarball (`benchmarks/data/`).
