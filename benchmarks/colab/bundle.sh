#!/usr/bin/env bash
# Pack the committed HEAD into a tarball to upload to a Colab runtime (benchmarks/GPU.md).
#
#   bash benchmarks/colab/bundle.sh [OUT]   # default OUT: benchmarks/data/flexpyirt-src.tgz
#
# The tarball holds `git archive HEAD` plus a REVISION file with the commit SHA, so every result
# can be traced to a commit. Uncommitted changes are not included (a warning says so).
set -euo pipefail

root="$(git rev-parse --show-toplevel)"
cd "$root"
out="${1:-benchmarks/data/flexpyirt-src.tgz}"
mkdir -p "$(dirname "$out")"

if ! git diff --quiet HEAD || [ -n "$(git ls-files --others --exclude-standard)" ]; then
    echo "warning: uncommitted or untracked changes are NOT in the bundle (it packs HEAD)" >&2
fi

revision="$(git rev-parse HEAD)"
git archive --format=tar.gz --add-virtual-file="REVISION:${revision}"$'\n' -o "$out" HEAD
echo "wrote $out (HEAD ${revision:0:7})"
