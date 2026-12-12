#!/usr/bin/env bash
# Run the flexpyirt benchmarks on a Colab runtime (or any Linux machine); see benchmarks/GPU.md.
#
#   bash benchmarks/colab/run_remote.sh PLATFORM [MODE]
#
# PLATFORM: cuda, tpu or cpu (the JAX backend under test).
# MODE:     quick (two small cases, one warm repeat; a few minutes) or full (default).
#
# Every suite also runs with JAX_PLATFORMS=cpu on the same machine, so each accelerator result
# has a CPU baseline from the same VM. Results (raw JSON, Markdown reports, nvidia-smi / lscpu
# output, logs) go to $BENCH_OUT_DIR/<label>/ (default benchmarks/results/colab/<label>/) and are packed into
# /content/flexpyirt-bench-<platform>.tgz (or $BENCH_ARCHIVE_DIR) for `colab download`.
#
# Environment:
#   JAX_CUDA_EXTRA     jax extra for CUDA (default: cuda12; cuda13 on a CUDA 13 driver)
#   BENCH_OUT_DIR      parent of the result folder (default: benchmarks/results/colab)
#   BENCH_ARCHIVE_DIR  where the result tarball is written (default: /content)
set -euo pipefail

platform="${1:?usage: run_remote.sh cuda|tpu|cpu [quick|full]}"
mode="${2:-full}"
case "$platform" in cuda | tpu | cpu) ;; *) echo "unknown platform: $platform" >&2; exit 2 ;; esac
case "$mode" in quick | full) ;; *) echo "unknown mode: $mode" >&2; exit 2 ;; esac

root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"

# --- uv and the locked environment ------------------------------------------------------------
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv sync --frozen --no-dev
# Name the project venv explicitly: Colab sets UV_SYSTEM_PYTHON, so a bare `uv pip` would install
# into the system Python (/usr) instead of .venv.
venv_python="$root/.venv/bin/python"
jax_version="$(uv run --no-sync python -c 'import jax; print(jax.__version__)')"
case "$platform" in
    cuda) uv pip install --python "$venv_python" "jax[${JAX_CUDA_EXTRA:-cuda12}]==${jax_version}" ;;
    tpu) uv pip install --python "$venv_python" "jax[tpu]==${jax_version}" ;;
esac

# Fail now (not after the first suite) if the accelerator is not visible to JAX.
kind="$(JAX_PLATFORMS="$platform" uv run --no-sync python -c \
    'import jax; d = jax.devices(); print(d[0].device_kind, flush=True)')"
label="$(printf '%s' "$kind" | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9' '-' | sed 's/-$//')"
[ "$platform" = cpu ] && label="cpu"
results="${BENCH_OUT_DIR:-benchmarks/results/colab}"
out="${results}/${label}"
mkdir -p "$out"
echo "platform=$platform device_kind=$kind mode=$mode -> $out"

# --- environment record ---------------------------------------------------------------------
{
    echo "revision: $(cat REVISION 2>/dev/null || git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "platform: $platform"
    echo "device_kind: $kind"
    echo "mode: $mode"
    echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "jax: $jax_version"
    uv pip list --python "$venv_python" 2>/dev/null | grep -Ei '^(jax|jaxlib|libtpu|nvidia-|numpy|scipy|pandas|flexpy)' || true
} >"$out/environment.txt"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >"$out/nvidia-smi.txt" 2>&1 || true
command -v lscpu >/dev/null 2>&1 && lscpu >"$out/lscpu.txt" 2>&1 || true
free -g >"$out/free.txt" 2>&1 || true

# --- suites -----------------------------------------------------------------------------------
platforms=("$platform")
[ "$platform" != cpu ] && platforms+=(cpu)
quick=()
[ "$mode" = quick ] && quick=(--quick)

failed=()
run() { # name, command...: run, tee the log; a failed suite is logged and the others still run
    local name="$1"
    shift
    echo "== $name: $*"
    if ! "$@" 2>&1 | tee "$out/$name.log"; then
        echo "!! $name failed (see $name.log)"
        failed+=("$name")
    fi
}
report() { # stem: Markdown report of raw-<stem>.json, if the suite produced it
    [ -f "$out/raw-$1.json" ] || return 0
    uv run --no-sync python benchmarks/report.py --flex "$out/raw-$1.json" --no-mirt \
        --results-dir "$out" --stem "$1"
}

for p in "${platforms[@]}"; do
    # 1. Single fits: 2PL / GRM / 3PL / two-group, plain EM and SQUAREM, se none and Oakes.
    run "flex-$p" uv run --no-sync python benchmarks/run_flexpyirt.py ${quick[@]+"${quick[@]}"} \
        --platform "$p" --out "$out/raw-flex-$p.json"
    report "flex-$p"
done

if [ "$platform" != cpu ]; then
    # 2. float32 warmup (BAEM(warmup_dtype="float32"), DESIGN.md §29): meant for slow-float64
    #    hardware, never measured on one.
    run "flex-$platform-warmup" uv run --no-sync python benchmarks/run_flexpyirt.py ${quick[@]+"${quick[@]}"} \
        --platform "$platform" --warmup-dtype float32 --out "$out/raw-flex-$platform-warmup.json"
    report "flex-$platform-warmup"
fi

for p in "${platforms[@]}"; do
    # 3. Batched fits (DESIGN.md §30): vmap is the default on accelerators.
    run "batched-$p" uv run --no-sync python benchmarks/run_batched.py \
        --platform "$p" --out "$out/raw-batched-$p.json"
done

if [ "$mode" = full ]; then
    for p in "${platforms[@]}"; do
        # 4. Many groups (group-blocked E-step, DESIGN.md §26), estimates only.
        run "manygroups-$p" uv run --no-sync python benchmarks/run_flexpyirt.py --quick \
            --many-groups --se-list none --platform "$p" --out "$out/raw-manygroups-$p.json"
        report "manygroups-$p"
        # 5. Larger and multidimensional fits (2PL 100000 x 50; 2- and 3-factor 2PL).
        run "scaling-$p" uv run --no-sync python benchmarks/run_flexpyirt.py --scaling \
            --data-dir benchmarks/data/scaling --platform "$p" --out "$out/raw-scaling-$p.json"
        report "scaling-$p"
    done
fi

if [ "$platform" != cpu ]; then
    # 6. Accelerator against the same-VM CPU: speedup, iterations and |dlogL| per fit.
    compare() { # baseline, candidate, output stem: only when both suites wrote their JSON
        [ -f "$out/raw-$1.json" ] && [ -f "$out/raw-$2.json" ] || return 0
        uv run --no-sync python benchmarks/colab/compare.py "$out/raw-$1.json" "$out/raw-$2.json" \
            --out "$out/$3.md" || failed+=("$3")
    }
    compare flex-cpu "flex-$platform" compare
    compare flex-cpu "flex-$platform-warmup" compare-warmup
    if [ "$mode" = full ]; then
        compare manygroups-cpu "manygroups-$platform" compare-manygroups
        compare scaling-cpu "scaling-$platform" compare-scaling
    fi
fi

archive="${BENCH_ARCHIVE_DIR:-/content}/flexpyirt-bench-${platform}.tgz"
mkdir -p "$(dirname "$archive")"
tar -czf "$archive" -C "$results" "$label"
echo "wrote $archive"
if [ "${#failed[@]}" -gt 0 ]; then
    echo "failed: ${failed[*]}" >&2
    exit 1
fi
