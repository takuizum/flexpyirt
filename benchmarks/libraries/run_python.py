"""Warm wall time and CPU time of the Python packages mirt and IRTorch on the benchmark cases.

They are not flexpyirt dependencies; run this in a separate environment::

    uv venv /tmp/irt-libs && uv pip install --python /tmp/irt-libs/bin/python mirt irtorch pandas
    /tmp/irt-libs/bin/python benchmarks/libraries/run_python.py benchmarks/data \
        benchmarks/data/libraries_mirt_py.json 5 pymirt
    /tmp/irt-libs/bin/python benchmarks/libraries/run_python.py benchmarks/data \
        benchmarks/data/libraries_irtorch.json 1 irtorch

mirt takes Gauss-Hermite points only (61 points), with its tolerance on the log-likelihood change
set to 1e-4. IRTorch maximizes the marginal likelihood by Adam and stops on its learning-rate
schedule; it has no tolerance. IRTorch 0.5.7 diverges to NaN with Gauss-Hermite points for the GRM
and the 3PL, so those two use its default quasi-Monte Carlo integration. IRTorch reports only a
float32 loss, so its log-likelihood is evaluated here on the 61 equally spaced points on [-6, 6].
"""

import json
import statistics
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

GRID = np.linspace(-6, 6, 61)
WEIGHTS = np.exp(-(GRID**2) / 2) / np.exp(-(GRID**2) / 2).sum()


def loglik_on_grid(probabilities: np.ndarray, responses: np.ndarray) -> float:
    """Marginal log-likelihood from category probabilities of shape (points, items, categories)."""
    n_categories = probabilities.shape[2]
    onehot = np.eye(n_categories)[responses]
    log_p = np.einsum("njk,qjk->nq", onehot, np.log(np.clip(probabilities, 1e-300, 1)))
    top = log_p.max(axis=1, keepdims=True)
    return float((top[:, 0] + np.log(np.exp(log_p - top) @ WEIGHTS)).sum())


def fit_mirt_py(case: dict, responses: np.ndarray, group: np.ndarray | None):
    """Fit with the Python package mirt; returns (loglik, iterations, converged)."""
    import mirt

    options = dict(n_quadpts=61, tol=1e-4, max_iter=2000)
    if case["model"] == "twogroup_2pl":
        free = list(range(case["n_anchors"], case["n_items"]))
        result = mirt.fit_multigroup(
            responses,
            group,
            model="2PL",
            invariance="scalar",
            reference_group="ref",
            free_items={"discrimination": free, "difficulty": free},
            **options,
        )
    else:
        family = {"2pl": "2PL", "3pl": "3PL", "grm": "GRM"}[case["model"]]
        result = mirt.fit_mirt(responses, model=family, compute_standard_errors=False, **options)
    return float(result.log_likelihood), int(result.n_iterations), bool(result.converged)


def fit_irtorch(case: dict, responses: np.ndarray, group: np.ndarray | None):
    """Fit with IRTorch; returns (loglik, None, None), or None for an unsupported model."""
    import torch
    from irtorch.estimation_algorithms import MML
    from irtorch.models import GradedResponse, ThreeParameterLogistic, TwoParameterLogistic

    if case["model"] == "twogroup_2pl":
        return None
    data = torch.tensor(responses, dtype=torch.float32)
    n_items = responses.shape[1]
    builders = {
        "2pl": lambda: TwoParameterLogistic(items=n_items),
        "3pl": lambda: ThreeParameterLogistic(items=n_items),
        "grm": lambda: GradedResponse(data=data),
    }
    model = builders[case["model"]]()
    if case["model"] == "2pl":
        MML().fit(model, data, integration_method="gauss_hermite", quadrature_points=61)
    else:
        torch.manual_seed(0)
        MML().fit(model, data)
    with torch.no_grad():
        theta = torch.tensor(GRID, dtype=torch.float32)[:, None]
        probabilities = model.item_probabilities(theta).double().numpy()
    return loglik_on_grid(probabilities, responses), None, None


def main(data_dir: str, out_path: str, repeats: int, library: str) -> None:
    """Time every case for one library and write the medians to ``out_path``."""
    if library == "irtorch":
        import irtorch

        irtorch.set_verbosity(1)
    fitter = {"pymirt": fit_mirt_py, "irtorch": fit_irtorch}[library]
    cases = json.loads(Path(data_dir, "manifest.json").read_text())["cases"]
    runs = []
    for case in cases:
        frame = pd.read_csv(Path(data_dir, case["csv"]))
        group = frame.pop("group").to_numpy() if "group" in frame else None
        responses = frame.to_numpy().astype(int)
        if fitter(case, responses, group) is None:  # warm-up (imports, caches)
            continue
        walls, cpus = [], []
        for _ in range(repeats):
            wall0, cpu0 = time.perf_counter(), time.process_time()
            loglik, iterations, converged = fitter(case, responses, group)
            walls.append(time.perf_counter() - wall0)
            cpus.append(time.process_time() - cpu0)
        record = dict(
            case=case["name"],
            lib=library,
            wall_s=statistics.median(walls),
            cpu_s=statistics.median(cpus),
            loglik=loglik,
            iterations=iterations,
            converged=converged,
        )
        print(record, flush=True)
        runs.append(record)
    from importlib.metadata import version

    package = {"pymirt": "mirt", "irtorch": "irtorch"}[library]
    meta = {package: version(package)}
    if library == "irtorch":
        meta["torch"] = version("torch")
    Path(out_path).write_text(json.dumps({"meta": meta, "runs": runs}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4])
