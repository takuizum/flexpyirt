"""Warm wall time and CPU time (all threads) of flexpyirt on the benchmark cases.

Run from the repository root after ``benchmarks/data.py``::

    uv run python benchmarks/libraries/run_flexpyirt.py benchmarks/data/libraries_flexpyirt.json
"""

import json
import os
import statistics
import sys
import time
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.run_flexpyirt import CASES_BY_NAME, _build_spec  # noqa: E402

CASES = [
    "2pl_n1000_j20",
    "2pl_n5000_j40",
    "2pl_n20000_j40",
    "grm4_n2000_j20",
    "3pl_n5000_j30",
    "twogroup_2pl_n6000_j30",
]
REPEATS = 5


def main(out_path: str) -> None:
    """Time each case with and without SQUAREM and write the medians to ``out_path``."""
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax

    jax.config.update("jax_enable_x64", True)
    import flexpyirt
    from flexpyirt import BAEM, Quadrature, fit

    runs = []
    for name in CASES:
        case = CASES_BY_NAME[name]
        responses = pd.read_csv(f"benchmarks/data/{name}.csv")
        group = responses.pop("group").to_numpy() if case.n_groups > 1 else None
        spec = _build_spec(case)
        for squarem in (False, True):
            for se in (None, "oakes"):
                options = dict(
                    group=group,
                    method=BAEM(tol=1e-4, max_iter=2000, squarem=squarem),
                    quadrature=Quadrature.equispaced(61, bounds=(-6, 6)),
                    se=se,
                )
                result = fit(spec, responses, **options)  # compiles
                walls, cpus = [], []
                for _ in range(REPEATS):
                    wall0, cpu0 = time.perf_counter(), time.process_time()
                    result = fit(spec, responses, **options)
                    loglik = float(result.loglik)
                    walls.append(time.perf_counter() - wall0)
                    cpus.append(time.process_time() - cpu0)
                record = dict(
                    case=name,
                    squarem=squarem,
                    se=se or "none",
                    wall_s=statistics.median(walls),
                    cpu_s=statistics.median(cpus),
                    loglik=loglik,
                )
                print(record, flush=True)
                runs.append(record)
    meta = {"jax": jax.__version__, "flexpyirt": flexpyirt.__version__}
    Path(out_path).write_text(json.dumps({"meta": meta, "runs": runs}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
