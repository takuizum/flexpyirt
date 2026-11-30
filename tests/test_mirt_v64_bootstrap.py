"""V64: bootstrap SEs against mirt ``boot.mirt()``, and the bootstrap test's type I error.

Reference values come from ``validation/r/v64_bootstrap_reference.R`` (DESIGN.md §36, #181):
``boot.mirt()`` with 2000 replicates for a 2PL with 5% MCAR and a 4-category GRM. flexpyirt's
nonparametric bootstrap uses other random draws, so the comparison allows for Monte Carlo error:
with 2000 replicates on each side the relative error of a bootstrap SE is about 1.6% per side,
so a difference of up to 12% per parameter is more than five times its standard deviation, and the
average ratio over the parameters must be within 4% of 1.

``validation/simulation/bootstrap_type1.py`` estimated the type I error of the parametric
bootstrap M2 test (200 data sets from a 2PL, B = 99); its stored rejection rates are checked here,
and a small rerun (10 data sets) checks that the code still behaves.
"""

from __future__ import annotations

import importlib.util
import json
from functools import cache
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pandas as pd
import pytest

from flexpyirt import BAEM, GRM, BootstrapResult, FitResult, Model, Quadrature, TwoPL, fit
from flexpyirt.items import ItemModel
from tests._reference import check_reference_meta

# mirt reference comparison: nightly and release-PR CI only (CONTRIBUTING.md, "Tests").
pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "tests" / "reference" / "v64_bootstrap.json"
TYPE1 = ROOT / "validation" / "simulation" / "bootstrap_type1.json"
QUAD = Quadrature.equispaced(81, bounds=(-8, 8))
N_BOOT = 2000
TOL_SE_REL = 0.12
TOL_MEAN_RATIO = 0.04
_ITEM_MODELS: dict[str, ItemModel] = {"2PL": TwoPL(), "graded": GRM(n_categories=4)}


@cache
def _raw() -> dict[str, Any]:
    raw = dict(json.loads(REFERENCE.read_text()))
    check_reference_meta(raw["meta"], require_grid_check=True)
    return raw


def _data(name: str) -> pd.DataFrame:
    case = _raw()["cases"][name]
    rows = [[np.nan if v is None else v for v in row] for row in case["responses"]]
    return pd.DataFrame(np.asarray(rows, dtype=float), columns=case["items"])


@cache
def _fit(name: str) -> FitResult:
    case = _raw()["cases"][name]
    spec = Model.uniform(_ITEM_MODELS[case["itemtype"]], items=case["items"])
    return fit(spec, _data(name), quadrature=QUAD, method=BAEM(tol=1e-8))


@cache
def _boot(name: str) -> BootstrapResult:
    return _fit(name).bootstrap(
        _data(name), n_replicates=N_BOOT, key=jax.random.key(64), kind="nonparametric"
    )


@pytest.mark.parametrize("name", ["2pl", "grm"])
def test_bootstrap_se_matches_boot_mirt(name: str) -> None:
    case = _raw()["cases"][name]
    boot = _boot(name)
    assert boot.n_converged >= N_BOOT - 5
    got = boot.parameters.set_index("parameter")["boot_se"]
    ratios = []
    for item, values in case["boot"].items():
        for param, se in values.items():
            if not param.endswith("_se") or se is None:
                continue
            label = f"{item}.{param.removesuffix('_se')}"
            ratios.append(float(got[label]) / float(se))
    ratio = np.asarray(ratios)
    assert ratio.size == len(got)
    assert np.all(np.abs(ratio - 1.0) < TOL_SE_REL), ratio
    assert abs(float(np.mean(ratio)) - 1.0) < TOL_MEAN_RATIO


def test_stored_type1_rates() -> None:
    raw = json.loads(TYPE1.read_text())
    assert raw["n_data"] >= 200 and raw["n_boot"] == 99
    for level, key, se in ((0.05, "rejection_05", "se_05"), (0.10, "rejection_10", "se_10")):
        assert abs(raw[key] - level) <= 3.0 * raw[se], (key, raw[key])


def test_small_rerun_of_the_type1_study() -> None:
    path = ROOT / "validation" / "simulation" / "bootstrap_type1.py"
    spec = importlib.util.spec_from_file_location("bootstrap_type1", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rng = np.random.default_rng(module.SEED)
    a = rng.lognormal(0, 0.25, module.N_ITEMS)
    d = rng.normal(size=module.N_ITEMS)
    keys = jax.random.split(jax.random.key(module.SEED + 1), 10)
    p = np.array([module.one(rng, keys[r], a, d) for r in range(10)])
    assert np.all((p > 0) & (p <= 1))
    assert int(np.sum(p <= 0.05)) <= 3
