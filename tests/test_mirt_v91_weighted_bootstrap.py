"""V91: the design-based bootstrap under weights and clusters vs an R recomputation (§36.8).

Reference values come from ``validation/r/v91_weighted_bootstrap_reference.R`` (VALIDATION.md V91).
mirt has no design-based bootstrap, so R builds it from independent pieces: the replicate weights of
the survey package (``subbootweights()``, Rao-Wu-Yue with ``n_h - 1`` draws) and a mirt refit with
``survey.weights`` for every replicate. Here survey's multipliers replace flexpyirt's own draws, so
the comparison checks the strata, the rescaling factor and every replicate estimate, and the SEs
(survey's replicate variance with ``scale = 1 / (B - 1)``).
"""

from __future__ import annotations

import importlib
import json
import warnings
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pandas as pd
import pytest

from flexpyirt import BAEM, FitResult, Model, Normal, Quadrature, TwoPL, fit
from flexpyirt._compile import LATENT_ITEM
from flexpyirt.errors import FlexpyirtWarning
from tests._reference import check_reference_meta

# mirt reference comparison: nightly and release-PR CI only (CONTRIBUTING.md, "Tests").
pytestmark = pytest.mark.slow

_bootstrap_module = importlib.import_module("flexpyirt.bootstrap")
REFERENCE_DIR = Path(__file__).parent / "reference"
CASES = ["school_2pl", "twogroup_rows"]
_PARAM_NAMES = {"a1": "a", "MEAN_1": "mean", "COV_11": "var"}

TOL_PARAM = 1e-6
"""Estimates of the full fit and of every replicate (TOL = 1e-10 on both sides)."""
TOL_FIT = 1e-10
"""EM tolerance of the fit and the replicates."""
TOL_SE_REL = 1e-5
"""Bootstrap SEs, relative."""


@dataclass(frozen=True)
class Case:
    name: str
    raw: dict[str, Any]
    spec: Model
    quadrature: Quadrature

    @property
    def data(self) -> pd.DataFrame:
        return pd.DataFrame(
            np.asarray(self.raw["responses"], dtype=float), columns=self.raw["items"]
        )

    @property
    def group(self) -> np.ndarray | None:
        raw_group = self.raw.get("group")
        return np.asarray(raw_group) if raw_group else None  # R writes NULL as {}

    @property
    def weights(self) -> np.ndarray:
        return np.asarray(self.raw["weights"], dtype=float)

    @property
    def cluster(self) -> np.ndarray | None:
        # Without clusters the PSUs are the respondents (R's psu = row ids).
        return np.asarray(self.raw["cluster"]) if self.name == "school_2pl" else None


@cache
def load(name: str) -> Case:
    raw = dict(json.loads((REFERENCE_DIR / f"v91_{name}.json").read_text(encoding="utf-8")))
    check_reference_meta(raw["meta"], require_grid_check=True)
    lower, upper = raw["meta"]["theta_lim"]
    quadrature = Quadrature.equispaced(int(raw["meta"]["quadpts"]), bounds=(lower, upper))
    spec = Model.uniform(TwoPL(), items=raw["items"])
    if name == "twogroup_rows":
        spec = spec.with_groups(
            ref=Normal.standard(), focal=Normal(mean=0.0, var=1.0, free_mean=True)
        ).equal_across_groups(items=raw["items"])
    return Case(name, raw, spec, quadrature)


@cache
def fitted(name: str) -> FitResult:
    case = load(name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FlexpyirtWarning)
        return fit(
            case.spec,
            case.data,
            group=case.group,
            weights=case.weights,
            se=None,
            quadrature=case.quadrature,
            method=BAEM(tol=TOL_FIT),
        )


def free_ids(case: Case, res: FitResult) -> np.ndarray:
    """flexpyirt ``free_id`` of each column of R's ``replicates`` (its ``estimated`` rows)."""
    table = res.parameters
    out = []
    for row in case.raw["estimated"]:
        item = LATENT_ITEM if row["item"] == "GROUP" else row["item"]
        param = _PARAM_NAMES.get(row["name"], row["name"])
        sel = (table["group"] == row["group"]) & (table["item"] == item) & (table["param"] == param)
        assert sel.sum() == 1 and bool(table.loc[sel, "free"].iloc[0]), row
        out.append(int(table.loc[sel, "free_id"].iloc[0]))
    assert sorted(set(out)) == list(range(res._eta.shape[0])), "free sets differ"
    return np.asarray(out)


@pytest.mark.parametrize("name", CASES)
def test_full_fit_matches_mirt(name: str) -> None:
    case, res = load(name), fitted(name)
    est = {(r["group"], r["item"], r["name"]): r["value"] for r in case.raw["values"] if r["est"]}
    ids = free_ids(case, res)
    expected = np.asarray(
        [est[(r["group"], r["item"], r["name"])] for r in case.raw["estimated"]], dtype=float
    )
    np.testing.assert_allclose(res._eta[ids], expected, atol=TOL_PARAM)
    assert res.loglik == pytest.approx(case.raw["loglik"], abs=1e-6)


@pytest.mark.parametrize("name", CASES)
def test_replicates_with_surveys_weights(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every replicate and the SEs, with survey's replicate multipliers in place of the draws."""
    case, res = load(name), fitted(name)
    multipliers = np.asarray(case.raw["multipliers"], dtype=float)  # B x N
    n_rep = multipliers.shape[0]
    original = _bootstrap_module._design_draws

    def surveys_draws(
        key: jax.Array, strata: np.ndarray, psu: np.ndarray, n_replicates: int
    ) -> tuple[np.ndarray, np.ndarray]:
        # flexpyirt's strata and factor n_h / (n_h - 1); survey's counts r = multiplier / factor.
        _, factor = original(key, strata, psu, 1)
        counts = multipliers / factor
        np.testing.assert_allclose(counts, np.rint(counts), atol=1e-9)
        assert n_replicates == n_rep
        return np.rint(counts).astype(np.int64), factor

    monkeypatch.setattr(_bootstrap_module, "_design_draws", surveys_draws)
    boot = res.bootstrap(
        case.data,
        group=case.group,
        n_replicates=n_rep,
        key=jax.random.key(0),
        kind="nonparametric",
        weights=case.weights,
        cluster=case.cluster,
    )
    assert boot.n_converged == n_rep
    ids = free_ids(case, res)
    expected = np.asarray(case.raw["replicates"], dtype=float)
    np.testing.assert_allclose(boot.replicates.to_numpy()[:, ids], expected, atol=TOL_PARAM)
    np.testing.assert_allclose(
        boot.parameters["boot_se"].to_numpy()[ids],
        np.asarray(case.raw["boot_se"], dtype=float),
        rtol=TOL_SE_REL,
    )
