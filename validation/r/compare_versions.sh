#!/usr/bin/env bash
# Regenerate the references with the committed mirt and with another one, on this machine, and
# report what mirt changed (VALIDATION.md, "Updating the references"). Run from the repository root:
#
#   validation/r/compare_versions.sh <new ref>                 # every script
#   validation/r/compare_versions.sh <new ref> m3_eh m5_linking  # only these
#
# <new ref> is a commit, tag or branch of philchalmers/mirt. Each mirt goes into its own library,
# $MIRT_LIBS/mirt-gh-<sha7> (default $HOME/R), installed only if missing, so no library in use is
# overwritten. The scripts run on copies under $WORK_DIR (default validation/r/work, git-ignored):
# tests/reference/ is not touched. The report is $WORK_DIR/drift.md; copy the references to adopt
# from $WORK_DIR/new/tests/reference/. Other variables: JOBS (per version, default 4), BASE_REF
# (default: the commit most references record).
set -euo pipefail

[ "$#" -ge 1 ] || { echo "usage: $0 <mirt ref> [script...]" >&2; exit 2; }
NEW_REF=$1
shift
MIRT_LIBS="${MIRT_LIBS:-$HOME/R}"
WORK_DIR="$(mkdir -p "${WORK_DIR:-validation/r/work}" && cd "${WORK_DIR:-validation/r/work}" && pwd)"
export JOBS="${JOBS:-4}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

BASE_REF="${BASE_REF:-$(grep -ho '"mirt_sha": *"[0-9a-f]\{40\}"' tests/reference/*.json \
  | grep -o '[0-9a-f]\{40\}' | sort | uniq -c | sort -rn | awk 'NR == 1 { print $2 }')}"

# Full SHA of a ref, so that a branch name does not name a library.
resolve() {
  git ls-remote https://github.com/philchalmers/mirt "$1" | awk 'NR == 1 { print $1 }'
}
if [[ ! $NEW_REF =~ ^[0-9a-f]{40}$ ]]; then
  sha=$(resolve "$NEW_REF")
  [ -n "$sha" ] || { echo "cannot resolve '$NEW_REF': give the 40-hex commit" >&2; exit 2; }
  NEW_REF=$sha
fi

install() {
  local lib="$MIRT_LIBS/mirt-gh-${1:0:7}"
  [ -f "$lib/mirt/DESCRIPTION" ] || FLEXPYIRT_R_LIB="$lib" Rscript validation/r/install_mirt.R "$1"
}

run() {  # version (base / new), mirt commit, scripts...
  local tree="$WORK_DIR/$1" sha=$2
  shift 2
  rm -rf "$tree"
  mkdir -p "$tree"
  # The default WORK_DIR is inside validation/, hence tar with excludes rather than cp -r.
  tar --exclude=validation/r/work --exclude=validation/r/logs --exclude=validation/r/lib \
    -cf - validation tests/reference | tar -xf - -C "$tree"
  (cd "$tree" && FLEXPYIRT_R_LIB="$MIRT_LIBS/mirt-gh-${sha:0:7}" LOG_DIR="$tree/logs" \
    validation/r/run_references.sh "$@") >"$WORK_DIR/$(basename "$tree").out" 2>&1 || true
}

install "$BASE_REF"
install "$NEW_REF"
echo "running ${BASE_REF:0:7} (baseline) and ${NEW_REF:0:7}; progress in $WORK_DIR/{base,new}.out"
run base "$BASE_REF" "$@" &
run new "$NEW_REF" "$@" &
wait
uv run python scripts/compare_references.py --base tests/reference \
  --new "$WORK_DIR/new/tests/reference" --baseline "$WORK_DIR/base/tests/reference" \
  --logs "$WORK_DIR/new/logs" --report "$WORK_DIR/drift.md" >/dev/null || true
# A script adapted to the new mirt can fail with the old one; its files then have no baseline, and the
# report cannot tell mirt's changes from the machine's for them.
failed=$(awk -F'\t' '$2 == "failed" { print $1 }' "$WORK_DIR/base/logs/status.tsv")
[ -z "$failed" ] || echo "failed with the baseline mirt (no baseline for their files):" $failed
echo "report: $WORK_DIR/drift.md"
