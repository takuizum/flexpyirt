"""Delete the oldest entries of a JAX compilation cache until it fits a size limit.

CI runs this once after the tests, instead of setting ``JAX_COMPILATION_CACHE_MAX_SIZE``: with
that limit JAX scans the whole cache under a file lock at every write, and the pytest-xdist
workers that share the cache wait for each other (#344).

Usage: ``python scripts/prune_jax_cache.py DIRECTORY MAX_BYTES``
"""

from __future__ import annotations

import sys
from pathlib import Path


def prune(directory: Path, max_bytes: int) -> tuple[int, int]:
    """Delete entries, oldest written first; return the bytes kept and the number deleted."""
    if not directory.is_dir():
        return 0, 0
    # Left by runs that used JAX's own size limit.
    for leftover in [*directory.glob("*-atime"), directory / ".lockfile"]:
        leftover.unlink(missing_ok=True)
    entries = sorted(
        (s.st_mtime_ns, p.name, s.st_size, p) for p in directory.glob("*-cache") for s in [p.stat()]
    )
    total = sum(size for _, _, size, _ in entries)
    deleted = 0
    for _, _, size, path in entries:
        if total <= max_bytes:
            break
        path.unlink()
        total -= size
        deleted += 1
    return total, deleted


if __name__ == "__main__":
    kept, n_deleted = prune(Path(sys.argv[1]), int(sys.argv[2]))
    print(f"JAX cache: {kept / 1e6:.0f} MB kept, {n_deleted} entries deleted")
