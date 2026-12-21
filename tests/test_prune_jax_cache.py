"""scripts/prune_jax_cache.py: CI's size limit on the JAX compilation cache (#344)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "prune_jax_cache.py"


def _prune(directory: Path, max_bytes: int) -> str:
    command = [sys.executable, str(SCRIPT), str(directory), str(max_bytes)]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def test_oldest_entries_go_first(tmp_path: Path) -> None:
    for age, name in enumerate(["new", "middle", "old"]):
        path = tmp_path / f"{name}-cache"
        path.write_bytes(b"x" * 100)
        os.utime(path, (1000 - age, 1000 - age))
    (tmp_path / "old-atime").write_bytes(b"x" * 8)
    (tmp_path / ".lockfile").touch()
    assert "1 entries deleted" in _prune(tmp_path, 200)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["middle-cache", "new-cache"]


def test_nothing_to_prune(tmp_path: Path) -> None:
    (tmp_path / "a-cache").write_bytes(b"x")
    assert "0 entries deleted" in _prune(tmp_path, 1)
    assert "0 entries deleted" in _prune(tmp_path / "missing", 1)
