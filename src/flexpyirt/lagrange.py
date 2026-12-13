r"""Lagrange multiplier (score) tests for freeing constraints (DESIGN.md §38).

Result / Python shell layer behind :meth:`FitResult.lagrange`. A score test evaluates, at the
restricted estimates, whether releasing fixed parameters or equality constraints would improve
the fit, without estimating the released model (Rao, 1948; Glas, 1998).
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import scipy.stats

from flexpyirt import _core
from flexpyirt._compile import LATENT_ITEM, TABLE_COLUMNS, compile_problem
from flexpyirt._dif import PAdjust, adjust_p
from flexpyirt._precision import check_precision, full_precision
from flexpyirt.errors import FlexpyirtWarning, SpecificationError
from flexpyirt.result import FitResult

__all__ = ["lagrange", "parameter_row_labels"]

_information = jax.jit(_core.information_oakes)
_score = jax.jit(jax.grad(_core.log_posterior, argnums=1))


def parameter_row_labels(res: FitResult) -> dict[str, int]:
    """Map the label of every parameter-table row to its position (DESIGN.md §38).

    ``item.param`` (``latent.param`` for the latent distribution), with the group first
    (``group.item.param``) in a multiple-group model; fixed and free rows alike.
    """
    multigroup = res._model.is_multigroup
    out: dict[str, int] = {}
    for pos, (g, item, param) in enumerate(
        zip(res.parameters["group"], res.parameters["item"], res.parameters["param"], strict=True)
    ):
        base = f"{'latent' if item == LATENT_ITEM else item}.{param}"
        out[f"{g}.{base}" if multigroup else base] = pos
    return out


def _release(
    table: pd.DataFrame, rows: Sequence[int], labels: Sequence[str]
) -> tuple[pd.DataFrame, np.ndarray]:
    r"""Return ``table`` with each of ``rows`` given a new free parameter of its own.

    Also returns the constraint matrix :math:`\mathbf C` of the restriction in the released
    model's free parameters: one row per released parameter, :math:`\mathbf e_k` for a fixed
    parameter (:math:`\eta_k` = its fixed value) and :math:`\mathbf e_k-\mathbf e_j` for a
    parameter split from the shared parameter :math:`j` (DESIGN.md §38.8).
    """
    out = table.copy()
    next_id = int(out["free_id"].max()) + 1 if bool(out["free"].any()) else 0
    free_ids = out["free_id"].to_numpy()
    counts = pd.Series(free_ids[free_ids >= 0]).value_counts()
    constraint_rows: list[tuple[int, int]] = []
    for pos, label in zip(rows, labels, strict=True):
        fid = int(free_ids[pos])
        if fid >= 0 and int(counts.get(fid, 0)) <= 1:
            raise SpecificationError(
                f"{label} is already a free parameter of its own; lagrange() tests fixed "
                "parameters and parameters that share their value with others."
            )
        if fid >= 0:
            counts[fid] -= 1
        out.at[out.index[pos], "free"] = True
        out.at[out.index[pos], "free_id"] = next_id
        constraint_rows.append((next_id, fid))
        next_id += 1
    constraint = np.zeros((len(constraint_rows), next_id))
    for r, (new, parent) in enumerate(constraint_rows):
        constraint[r, new] = 1.0
        if parent >= 0:
            constraint[r, parent] = -1.0
    return out, constraint


@full_precision
def lagrange(
    res: FitResult,
    data: Any,
    free: Iterable[str | Sequence[str]],
    *,
    group: Any = None,
    item_names: list[str] | None = None,
    p_adjust: PAdjust = "none",
    weights: Any = None,
    cluster: Any = None,
) -> pd.DataFrame:
    r"""Lagrange multiplier tests (see :meth:`FitResult.lagrange`).

    With ``weights`` or ``cluster`` the statistic is the generalized (robust) score statistic
    (Boos, 1992; Rao, Scott & Skinner, 1998; DESIGN.md §38.8)

    .. math::
        X^2=\mathbf s^\top\mathbf H^{-1}\mathbf C^\top
        \big(\mathbf C\mathbf H^{-1}\mathbf B\mathbf H^{-1}\mathbf C^\top\big)^{-1}
        \mathbf C\mathbf H^{-1}\mathbf s

    with the weighted score :math:`\mathbf s`, the weighted Oakes information :math:`\mathbf H`
    and the design-based middle matrix :math:`\mathbf B` of the released model at the restricted
    estimates, and :math:`\mathbf C` the restriction.
    """
    from flexpyirt.inference import design_matrices, prepare_design

    check_precision()
    if res._model.is_empirical_histogram:
        raise SpecificationError(
            "lagrange() is not available with an EmpiricalHistogram latent distribution."
        )
    tests = [[t] if isinstance(t, str) else list(t) for t in free]
    if not tests or any(not t for t in tests):
        raise SpecificationError("free must list one or more parameters (or groups of them).")
    lookup = parameter_row_labels(res)
    unknown = sorted({name for t in tests for name in t if name not in lookup})
    if unknown:
        raise SpecificationError(f"Unknown parameters {unknown} (labels as item.param).")
    if any(len(set(t)) != len(t) for t in tests):
        raise SpecificationError("A test lists the same parameter twice.")
    spec = res._model
    if spec.exploratory:
        # The echelon zeros identify the rotation; they are not restrictions (DESIGN.md §41.7).
        echelon = {
            f"{anchor}.a{m}"
            for i, anchor in enumerate(spec.anchor_items)
            for m in range(i + 2, spec.n_factors + 1)
        }
        bad = sorted({name for t in tests for name in t if name in echelon})
        if bad:
            raise SpecificationError(
                f"{bad} are the echelon zeros that identify the rotation of the exploratory "
                "model, not restrictions; releasing them gives no test."
            )
    table = res.parameters[list(TABLE_COLUMNS)].copy()
    table["value"] = res.parameters["estimate"].to_numpy()
    design = weights is not None or cluster is not None
    rows_out = []
    for k, names in enumerate(tests):
        released, constraint = _release(table, [lookup[n] for n in names], names)
        with warnings.catch_warnings():
            if k > 0:  # warn about a missing cluster= once
                warnings.simplefilter("ignore", FlexpyirtWarning)
            prep = prepare_design(
                res,
                "lagrange()",
                data,
                group=group,
                item_names=item_names,
                table=released,
                weights=weights,
                cluster=cluster,
            )
        compiled = compile_problem(
            spec, prep.y, prep.group, prep.table, res._quadrature, weights=prep.weights
        )
        eta = jnp.asarray(compiled.eta0)
        score = np.asarray(_score(compiled.problem, eta), dtype=np.float64)
        try:
            if design:
                inverse, vcov = design_matrices(compiled.problem, np.asarray(eta), prep)
                tested = constraint @ inverse @ score
                middle = constraint @ vcov @ constraint.T
                stat = float(tested @ np.linalg.solve(middle, tested))
            else:
                info = np.asarray(_information(compiled.problem, eta), dtype=np.float64)
                stat = float(score @ np.linalg.solve(0.5 * (info + info.T), score))
        except np.linalg.LinAlgError:
            stat = float("nan")
        df = len(names)
        rows_out.append(
            {
                "parameters": ", ".join(names),
                "X2": stat,
                "df": df,
                "p": float(scipy.stats.chi2.sf(stat, df)) if np.isfinite(stat) else float("nan"),
            }
        )
    out = pd.DataFrame(rows_out)
    out["p_adjusted"] = adjust_p(out["p"].to_numpy(dtype=float), p_adjust)
    return out
