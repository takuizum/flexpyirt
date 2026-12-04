"""Regenerate the figures shown in the README (docs/images/readme/*.png).

Runs the ```python blocks of README.md top to bottom (as tests/test_docs.py does) and saves the
figures they draw, so the pictures are exactly what the README's code draws. Run from the
repository root after changing the plotting code or the README example::

    uv run python scripts/readme_figures.py
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
OUT = ROOT / "docs" / "images" / "readme"
BLOCK_RE = re.compile(r"^```python\n(.*?)^```", re.M | re.S)
FIGURES = {
    "item_curves": "fig_curves",
    "information": "ax_information",
    "parameter_ellipses": "ax_ellipses",
}
"""File stem -> name of the Figure or Axes in the README's namespace."""


def main() -> None:
    """Run the README's code blocks and save its figures."""
    namespace: dict[str, Any] = {"__name__": "readme_figures"}
    for i, code in enumerate(BLOCK_RE.findall(README.read_text(encoding="utf-8"))):
        exec(compile(code, f"README.md[block {i}]", "exec"), namespace)
    missing = [name for name in FIGURES.values() if name not in namespace]
    if missing:
        raise SystemExit(f"README.md does not define {missing}")
    OUT.mkdir(parents=True, exist_ok=True)
    for stem, name in FIGURES.items():
        obj = namespace[name]
        figure = getattr(obj, "figure", obj)
        figure.tight_layout()
        path = OUT / f"{stem}.png"
        figure.savefig(path, dpi=80)
        print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
