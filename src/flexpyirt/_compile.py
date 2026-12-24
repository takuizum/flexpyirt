"""Compile layer: Spec + data -> ParameterTable -> CompiledProblem (DESIGN.md §2 ②, §5, §14).

All validation happens here, before anything is jit-compiled, with messages naming the offending
group / item / parameter.
"""

from __future__ import annotations

import functools
import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, NamedTuple

import jax.numpy as jnp
import numpy as np
import pandas as pd

from flexpyirt._core import (
    BifactorBlock,
    CompiledProblem,
    CopulaBlock,
    CoupledBlock,
    CoupledMember,
    FamilyBlock,
    GroupBlocks,
    LatentBlock,
    PriorBlock,
)
from flexpyirt._names import encode_labels, label_array, names_of, require_str_names
from flexpyirt._values import as_cells, to_float_array, to_frame
from flexpyirt.errors import FlexpyirtWarning, IdentificationError, SpecificationError
from flexpyirt.items import (
    GPCM,
    GRM,
    PCM,
    DichotomousKernel,
    FourPL,
    FourPLKernel,
    GPCMKernel,
    GradedKernel,
    ItemKernel,
    ItemModel,
    Nominal,
    Rasch,
    ThreePL,
    _asymptote_starts,
    _gpcm_intercept_starts,
    _intercept_start,
    _slope_start,
    has_rotational_indeterminacy,
    is_builtin_item_model,
)
from flexpyirt.latent import (
    DavidianCurve,
    EmpiricalHistogram,
    Normal,
    NormalMixture,
    correlation_matrix_is_positive_definite,
    davidian_param_names,
    eh_project_floor,
    mixture_param_names,
)
from flexpyirt.model import LATENT_ITEM
from flexpyirt.priors import (
    PRIOR_TYPES,
    BetaPrior,
    InverseWishartPrior,
    LogitNormalPrior,
    LogNormalPrior,
    NormalPrior,
    Prior,
    encode_prior,
)
from flexpyirt.quadrature import MAX_QMC_FACTORS, MIN_QMC_POINTS_SIX_FACTORS, Quadrature

if TYPE_CHECKING:
    from jax import Array

    from flexpyirt.model import Model

__all__ = [
    "LATENT_ITEM",
    "TABLE_COLUMNS",
    "Compiled",
    "Prepared",
    "build_group_blocks",
    "build_table",
    "coerce_groups",
    "coerce_responses",
    "compile_problem",
    "eh_param_count",
    "eh_standardization_flags",
    "model_parameter_schema",
    "prepare",
    "validate_table",
    "validate_table_constraints",
]

TABLE_COLUMNS = (
    "group",
    "item",
    "model",
    "param",
    "value",
    "free",
    "lower",
    "upper",
    "prior",
    "free_id",
)


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------


def coerce_responses(
    data: Any,
    model: Model,
    *,
    item_names: Sequence[str] | None = None,
) -> np.ndarray:
    """Return an ``(N, J)`` int array ordered like the model's items, missing coded ``-1``.

    Accepts a pandas DataFrame, a polars DataFrame, or a 2-D array-like with
    ``item_names``. Responses are integers ``0..K-1`` (``K = n_categories``); NaN, None and NA
    are missing (MAR, DESIGN.md §14.8), and numeric strings are read as numbers (§15.58).

    Raises
    ------
    SpecificationError
        Non-``str`` column labels or ``item_names``, missing or extra item columns, or
        non-numeric, out-of-range or non-integer values.
    """
    items = model.item_names
    data = to_frame(data)
    if isinstance(data, pd.DataFrame):
        columns = require_str_names(
            data.columns, what="Response data column labels", hint="df.rename(columns=str)"
        )
        frame = data
    else:
        arr = as_cells(data)
        if arr.ndim != 2:
            raise SpecificationError(f"Response data must be 2-D, got shape {arr.shape}.")
        if item_names is None:
            if arr.shape[1] != len(items):
                raise SpecificationError(
                    f"Response array has {arr.shape[1]} columns but the model has {len(items)} "
                    "items; pass item_names= to map columns to items."
                )
            item_names = list(items)
        if len(item_names) != arr.shape[1]:
            raise SpecificationError(
                f"item_names has {len(item_names)} entries but the data has {arr.shape[1]} columns."
            )
        columns = require_str_names(
            item_names, what="item_names", hint="item_names=[str(c) for c in item_names]"
        )
        frame = pd.DataFrame(arr, columns=columns)

    if len(set(columns)) != len(columns):
        raise SpecificationError("Response data has duplicated column names.")
    missing = [i for i in items if i not in columns]
    if missing:
        raise SpecificationError(f"Items in the model but not in the data: {missing}.")
    extra = [c for c in columns if c not in set(items)]
    if extra:
        raise SpecificationError(
            f"Columns in the data but not in the model: {extra}. Drop them before fitting."
        )

    values = to_float_array(
        frame[list(items)], what="Response data", columns=[f"Item {name!r}" for name in items]
    )
    if values.shape[0] == 0:
        raise SpecificationError("Response data has no rows.")
    out = np.full(values.shape, -1, dtype=np.int32)
    for j, (name, item_model) in enumerate(model.items):
        col = values[:, j]
        obs = ~np.isnan(col)
        k = item_model.kernel.n_categories
        ok = np.isin(col[obs], np.arange(k, dtype=float))
        if not ok.all():
            bad = sorted(set(col[obs][~ok].tolist()))[:5]
            raise SpecificationError(
                f"Item {name!r} ({item_model.name}) must have values 0..{k - 1} or NaN; "
                f"found {bad}, first in row {np.flatnonzero(obs)[~ok][0]} (counting from 0)."
            )
        out[obs, j] = col[obs].astype(np.int32)
    return out


def coerce_groups(
    group: Any, model: Model, n: int, *, require_all: bool = True
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Return integer group codes (``(N,)``) and group names in the model's order.

    A label belongs to the group named ``str(label)``; different labels with one name (``1`` and
    ``"1"``) and missing labels raise :class:`SpecificationError` (DESIGN.md §15.57).
    ``require_all`` (estimation) demands that every declared group appears in the data.
    """
    names = tuple(name for name, _ in model.resolved_groups())
    if not model.is_multigroup:
        if group is not None:
            raise SpecificationError(
                "group= was given but the model has no groups; declare them with with_groups()."
            )
        return np.zeros(n, dtype=np.int32), names
    if group is None:
        raise SpecificationError(f"The model has groups {list(names)}; pass group= labels.")
    labels = label_array(group)
    if labels.shape != (n,):
        raise SpecificationError(f"group= must have one label per row ({n}), got {labels.shape}.")
    # Map the distinct labels once, then broadcast (DESIGN.md §28.4).
    label_codes, distinct, _ = encode_labels(labels, what="group=", noun="group")
    present = set(distinct)
    unknown = sorted(present - set(names))
    if unknown:
        raise SpecificationError(f"group= has labels not declared in with_groups(): {unknown}.")
    absent = [g for g in names if g not in present]
    if absent and require_all:
        raise SpecificationError(f"Groups declared but absent from the data: {absent}.")
    lookup = {g: i for i, g in enumerate(names)}
    code_of = np.array([lookup[v] for v in distinct], dtype=np.int32)
    return code_of[label_codes], names


def coerce_weights(weights: Any, n: int) -> np.ndarray | None:
    """Return sampling weights as an ``(N,)`` float array, or ``None`` when not given (§17.4).

    Raises
    ------
    SpecificationError
        Wrong length or shape, non-numeric, non-finite or negative values, or a zero total.
    """
    if weights is None:
        return None
    w = to_float_array(weights, what="weights=")
    if w.ndim != 1 or w.shape[0] != n:
        raise SpecificationError(f"weights= must have one weight per row ({n}), got {w.shape}.")
    if not np.isfinite(w).all():
        raise SpecificationError("weights= must be finite (no NaN or infinite values).")
    if (w < 0).any():
        raise SpecificationError("weights= must be non-negative.")
    if not w.sum() > 0:
        raise SpecificationError("weights= must have a positive total.")
    return w


def coerce_covariates(covariates: Any, model: Model, n: int) -> np.ndarray | None:
    """Return latent-regression covariates as an ``(N, C)`` float array (DESIGN.md §34).

    ``covariates`` is a DataFrame (or mapping of columns) holding at least the model's covariate
    columns, which are taken in the model's order, or an ``(N, C)`` array in that order.

    Raises
    ------
    SpecificationError
        Covariates given without a latent regression (or missing for one), missing columns,
        wrong shape, non-numeric or non-finite values, or a constant covariate.
    """
    names = model.latent_regression
    if not names:
        if covariates is not None:
            raise SpecificationError(
                "covariates= was given but the model has no latent regression; declare it with "
                "with_latent_regression()."
            )
        return None
    if covariates is None:
        raise SpecificationError(
            f"The model regresses the latent trait on {list(names)}; pass covariates=."
        )
    covariates = to_frame(covariates)
    if isinstance(covariates, (pd.DataFrame, Mapping)):
        # Only the model's covariates matter; other columns may have any labels.
        used = [c for c in covariates if str(c) in names]
        found = names_of(used, what="covariates= columns", noun="covariate")
        missing = [c for c in names if c not in found]
        if missing:
            raise SpecificationError(f"covariates= is missing the columns {missing}.")
        if len(set(found)) != len(found):
            raise SpecificationError("covariates= has duplicated column names.")
        label_of = dict(zip(found, used, strict=True))
        columns = [to_float_array(covariates[label_of[c]], what=f"Covariate {c!r}") for c in names]
        if len({column.shape for column in columns}) > 1:
            raise SpecificationError("covariates= has columns of different lengths.")
        x = np.column_stack(columns)
    else:
        x = to_float_array(covariates, what="covariates=")
        if x.ndim == 1 and len(names) == 1:
            x = x[:, None]
    if x.shape != (n, len(names)):
        raise SpecificationError(
            f"covariates= must have one row per response row and the columns {list(names)} "
            f"(shape ({n}, {len(names)})), got {x.shape}."
        )
    if not np.isfinite(x).all():
        raise SpecificationError(
            "covariates= must be finite (no NaN or infinite values); persons with missing "
            "covariates must be removed or imputed first."
        )
    return x


def check_covariates_vary(x: np.ndarray, names: Sequence[str]) -> None:
    """Raise when a covariate is constant: its coefficient would duplicate the intercept."""
    constant = [name for name, col in zip(names, x.T, strict=True) if np.ptp(col) == 0.0]
    if constant:
        raise IdentificationError(
            f"Latent-regression covariates {constant} are constant over the persons; their "
            "coefficients are not identified next to the intercept (the latent mean)."
        )


def check_regression_identified(
    table: pd.DataFrame,
    x: np.ndarray,
    group: np.ndarray,
    group_names: Sequence[str],
    covariate_names: Sequence[str],
    n_factors: int = 1,
) -> None:
    r"""Raise when the free intercepts and coefficients of a latent regression are collinear.

    Each free ``mean`` or ``beta_<name>`` row (merged by ``free_id``) contributes the column
    :math:`\partial(\mu_{g(i)}+\mathbf x_i^\top\boldsymbol\beta_{g(i)})/\partial\eta_s` of the
    persons' prior means: the indicator of its groups, or the covariate within its groups. The
    parameters are identified only if these columns have full rank (DESIGN.md §34.11); for
    example a covariate that is constant within every group duplicates the free group means.

    With several factors the check is made factor by factor (the ``mean_m`` and
    ``beta_<name>_<m>`` rows of factor ``m``; §34.12): a slot shared by two factors would make
    the stacked design block-diagonal per factor, so the per-factor ranks are what matters.
    """
    lat_all = table[(table["item"] == LATENT_ITEM) & table["free"]]
    names = [str(g) for g in group_names]
    for factor in range(1, n_factors + 1):
        roles: dict[str, int | None] = {}
        if n_factors == 1:
            roles["mean"] = None
            roles.update({f"beta_{c}": k for k, c in enumerate(covariate_names)})
        else:
            roles[f"mean_{factor}"] = None
            roles.update({f"beta_{c}_{factor}": k for k, c in enumerate(covariate_names)})
        lat = lat_all[lat_all["param"].astype(str).isin(roles).to_numpy()]
        if lat.empty:
            continue
        fids = sorted(set(lat["free_id"].astype(int).tolist()))
        col_of = {fid: k for k, fid in enumerate(fids)}
        design = np.zeros((x.shape[0], len(fids)))
        for g_name, param, fid in zip(lat["group"], lat["param"], lat["free_id"], strict=True):
            in_group = group == names.index(str(g_name))
            column = roles[str(param)]
            values = 1.0 if column is None else x[:, column]
            design[:, col_of[int(fid)]] += np.where(in_group, values, 0.0)
        rank = int(np.linalg.matrix_rank(design))
        if rank < len(fids):
            labels = sorted({f"{g}.{p}" for g, p in zip(lat["group"], lat["param"], strict=True)})
            raise IdentificationError(
                f"The free latent-regression intercepts and coefficients {labels} are not "
                f"identified: their design has rank {rank} < {len(fids)} (for example a "
                "covariate that is constant within every group duplicates free group means; "
                "DESIGN.md §34.11)."
            )


def item_side(model: Model, table: pd.DataFrame) -> tuple[Model, pd.DataFrame]:
    r"""Return ``model`` and ``table`` without the latent regression, for item-only computations.

    Item information, expected scores, true-score equating and the category probabilities of a
    simulation use the item parameters only (DESIGN.md §34.14). They compile this view, whose
    latent distribution is the residual :math:`N(\boldsymbol\mu,\Sigma)` of the intercepts,
    not the population; it must not be used for anything that integrates over the latent
    distribution. ``free_id`` values are kept, so the fit's ``eta`` indexes the view.
    """
    if not model.has_latent_regression:
        return model, table
    betas = set(model.regression_parameter_names())
    keep = ~((table["item"] == LATENT_ITEM) & table["param"].astype(str).isin(betas))
    return replace(model, latent_regression=()), table[keep.to_numpy()].reset_index(drop=True)


def coerce_clusters(cluster: Any, n: int) -> tuple[np.ndarray, int] | None:
    """Return integer cluster codes (``(N,)``, ``0..G-1``) and ``G``, or ``None`` (§17.6).

    Labels can be any hashable values (array-like with one label per row, like ``group=``).
    Labels that may or may not be one cluster (``1`` and ``"1"``, ``1`` and ``1.0``) raise
    (DESIGN.md §15.58).

    Raises
    ------
    SpecificationError
        Wrong length or shape, a missing label (NaN / None), or labels of mixed types that
        collide.
    """
    if cluster is None:
        return None
    if isinstance(cluster, str):
        raise SpecificationError(
            "cluster= must be an array-like with one label per row, not a column name."
        )
    labels = label_array(cluster)
    if labels.shape != (n,):
        raise SpecificationError(f"cluster= must have one label per row ({n}), got {labels.shape}.")
    codes, names, _ = encode_labels(labels, what="cluster=", noun="cluster", reject_equal=True)
    return codes.astype(np.int32), len(names)


def _pack_rows(keyed: np.ndarray) -> np.ndarray:
    r"""Pack integer rows into ``uint64`` words whose lexicographic order is the rows' (§28.3).

    Column :math:`c` is shifted to :math:`x_c-\min_c x_c\in[0,2^{b_c})` and the shifted columns
    are concatenated as bit fields, most significant first, starting a new word when the next
    field does not fit in 64 bits. The map is injective and order preserving, so equal rows have
    equal words and the lexicographic order of the words is that of the rows.
    """
    n_rows = keyed.shape[0]
    low = keyed.min(axis=0).astype(np.int64)
    span = keyed.max(axis=0).astype(np.int64) - low
    widths = [max(1, int(v).bit_length()) for v in span.tolist()]
    words: list[np.ndarray] = []
    word = np.zeros(n_rows, dtype=np.uint64)
    used = 0
    for col, width in enumerate(widths):
        if used + width > 64:
            words.append(word)
            word = np.zeros(n_rows, dtype=np.uint64)
            used = 0
        field = (keyed[:, col].astype(np.int64) - low[col]).astype(np.uint64)
        word = (word << np.uint64(width)) | field
        used += width
    words.append(word)
    return np.stack(words, axis=1)


def _unique_rows(keyed: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``np.unique(keyed, axis=0, return_inverse=True, return_counts=True)`` (§28.3).

    Same output (sorted unique rows, each row's index, counts), computed on the packed words of
    :func:`_pack_rows` instead of on the full rows.
    """
    packed = _pack_rows(keyed)
    if packed.shape[1] == 1:
        _, first, inverse, n_rows = np.unique(
            packed[:, 0], return_index=True, return_inverse=True, return_counts=True
        )
        return keyed[first], inverse.reshape(-1), n_rows
    order = np.lexsort(packed.T[::-1])
    ordered = packed[order]
    starts_new = np.empty(ordered.shape[0], dtype=bool)
    starts_new[:1] = True
    np.any(ordered[1:] != ordered[:-1], axis=1, out=starts_new[1:])
    starts = np.flatnonzero(starts_new)
    inverse = np.empty(ordered.shape[0], dtype=np.intp)
    inverse[order] = np.cumsum(starts_new) - 1
    n_rows = np.diff(np.append(starts, ordered.shape[0]))
    return keyed[order[starts]], inverse, n_rows


def compress_patterns(
    y: np.ndarray,
    group: np.ndarray,
    weights: np.ndarray | None = None,
    covariates: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return unique (group, pattern) rows, their groups, counts and each row's index (§4.1).

    With ``weights``, a pattern's count is the sum of its rows' weights (§17.4). With
    ``covariates``, rows are merged only when their covariate rows are equal too (§34); the
    covariates of each unique row are ``covariates[first]`` for any row of it (see
    :func:`pattern_covariates`).
    """
    columns = [group]
    if covariates is not None:
        _, cov_codes = np.unique(covariates, axis=0, return_inverse=True)
        columns.append(cov_codes.reshape(-1))
    keyed = np.column_stack([*columns, y])
    uniq, inverse, n_rows = _unique_rows(keyed)
    counts: np.ndarray = (
        n_rows.astype(float)
        if weights is None
        else np.bincount(inverse, weights=weights, minlength=uniq.shape[0]).astype(float)
    )
    return uniq[:, len(columns) :], uniq[:, 0], counts, inverse


def pattern_covariates(covariates: np.ndarray, inverse: np.ndarray, n_rows: int) -> np.ndarray:
    """``(n_rows, C)`` covariates of each unique pattern (padding rows 0; DESIGN.md §34)."""
    out = np.zeros((n_rows, covariates.shape[1]))
    out[inverse] = covariates
    return out


def pattern_bucket(n: int) -> int:
    """Smallest bucket ``{1, 1.5} * 2**k`` (at least 8) holding ``n`` rows (DESIGN.md §4.1).

    The buckets are 8, 12, 16, 24, 32, 48, ...: a padded size is at most 1.5 times (and on
    average about 1.2 times) the number of rows, against 2 (about 1.4) with powers of two.
    """
    if n <= 8:
        return 8
    power = 1 << (n - 1).bit_length()
    three_quarters = 3 * power // 4
    return three_quarters if n <= three_quarters else power


def pad_patterns(
    patterns: np.ndarray, groups: np.ndarray, counts: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pad to the next bucket of :func:`pattern_bucket` with zero-count rows (DESIGN.md §4.1)."""
    n = patterns.shape[0]
    bucket = pattern_bucket(n)
    pad = bucket - n
    return (
        np.vstack([patterns, np.zeros((pad, patterns.shape[1]), dtype=patterns.dtype)]),
        np.concatenate([groups, np.zeros(pad, dtype=groups.dtype)]),
        np.concatenate([counts, np.zeros(pad)]),
    )


@dataclass(frozen=True)
class MeatPatterns:
    """Padded patterns of the sandwich's middle matrix (DESIGN.md §17.6).

    Without clusters, one row per (group, pattern) with ``counts`` the sum of the squared weights
    of its rows; with clusters, one row per (group, cluster, pattern) with ``counts`` the sum of
    the weights and ``cluster`` the cluster code of each row (0 on padding rows).
    """

    y: np.ndarray
    group: np.ndarray
    counts: np.ndarray
    cluster: np.ndarray | None = None
    n_clusters: int | None = None


def meat_patterns(
    y: np.ndarray,
    group: np.ndarray,
    weights: np.ndarray | None,
    cluster: np.ndarray | None = None,
    n_clusters: int | None = None,
) -> MeatPatterns:
    """Compress the rows for the middle matrix of the weighted / cluster sandwich (§17.6)."""
    w = np.ones(y.shape[0]) if weights is None else np.asarray(weights, dtype=float)
    if cluster is None:
        patterns, pat_groups, _, inverse = compress_patterns(y, group)
        counts = np.bincount(inverse, weights=w**2, minlength=patterns.shape[0]).astype(float)
        patterns, pat_groups, counts = pad_patterns(patterns, pat_groups, counts)
        return MeatPatterns(y=patterns, group=pat_groups, counts=counts)
    keyed = np.column_stack([group, cluster, y])
    uniq, inverse = np.unique(keyed, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    counts = np.bincount(inverse, weights=w, minlength=uniq.shape[0]).astype(float)
    n_real = uniq.shape[0]
    patterns, pat_groups, counts = pad_patterns(uniq[:, 2:], uniq[:, 0], counts)
    codes = np.zeros(patterns.shape[0], dtype=np.int32)
    codes[:n_real] = uniq[:, 1]
    return MeatPatterns(
        y=patterns, group=pat_groups, counts=counts, cluster=codes, n_clusters=n_clusters
    )


def invariant_items(local_index: np.ndarray, fixed_values: np.ndarray) -> tuple[bool, ...]:
    """Flag the items whose parameters are the same in every group (DESIGN.md §26.9).

    ``local_index`` and ``fixed_values`` are ``(G, J_f, P_f)``. An item is invariant when every
    group maps each parameter to the same local slot and, where the parameter is fixed, to the
    same value. With one group nothing is flagged (pooling would change nothing).
    """
    if local_index.shape[0] < 2:
        return ()
    same_slot = np.all(local_index == local_index[:1], axis=(0, 2))
    fixed = local_index < 0
    same_fixed = np.all(~fixed | (fixed_values == fixed_values[:1]), axis=(0, 2))
    return tuple(bool(v) for v in same_slot & same_fixed)


GROUP_BLOCK_MIN_GROUPS = 2
"""Smallest number of groups that uses the group-blocked E-step (DESIGN.md §26)."""
_BLOCK_SIZES = tuple(1 << k for k in range(3, 11))
"""Candidate group-block sizes ``B`` (8 to 1024; DESIGN.md §26)."""
_BLOCK_OVERHEAD_ROWS = 64
"""Per-block overhead, in rows, of the block-size cost (DESIGN.md §26)."""


def build_group_blocks(pattern_groups: np.ndarray, n_groups: int, n_rows: int) -> GroupBlocks:
    """Split each group's pattern rows into equal-size blocks, group-major (DESIGN.md §26).

    ``pattern_groups`` are the groups of the real (unpadded) pattern rows ``0..n_real-1``;
    ``n_rows`` is the padded number of rows ``P``, used as the sentinel row index. The block
    size minimizes the padded rows plus a per-block overhead.
    """
    sizes = np.bincount(pattern_groups, minlength=n_groups)

    def cost(b: int) -> int:
        n_blocks = int(np.sum(-(-sizes // b)))
        return n_blocks * b + _BLOCK_OVERHEAD_ROWS * n_blocks

    block = min(_BLOCK_SIZES, key=lambda b: (cost(b), -b))
    rows: list[np.ndarray] = []
    groups: list[int] = []
    last: list[bool] = []
    for g in range(n_groups):
        idx = np.flatnonzero(pattern_groups == g)
        n_blocks = -(-idx.size // block)
        padded = np.full(n_blocks * block, n_rows, dtype=np.int32)
        padded[: idx.size] = idx
        rows.extend(padded.reshape(n_blocks, block))
        groups.extend([g] * n_blocks)
        last.extend([False] * (n_blocks - 1) + [True] * (n_blocks > 0))
    return GroupBlocks(
        rows=jnp.asarray(np.stack(rows), dtype=jnp.int32),
        group=jnp.asarray(groups, dtype=jnp.int32),
        last=jnp.asarray(last, dtype=jnp.bool_),
    )


# --------------------------------------------------------------------------------------------
# Parameter table
# --------------------------------------------------------------------------------------------


def _non_slope_starts(
    item_model: ItemModel, item: np.ndarray, rest: np.ndarray, a_eff: float
) -> list[float]:
    """Return classical starting values for non-slope parameters given effective slope ``a_eff``.

    A user-defined item model (DESIGN.md §20) uses its own ``start_values(item, rest)[1:]``
    computed from the rest score on all items, ignoring ``a_eff``.
    """
    if not is_builtin_item_model(item_model):
        return [float(v) for v in np.asarray(item_model.start_values(item, rest))[1:]]
    p = float(item.mean())
    if isinstance(item_model, (ThreePL, FourPL)):
        g, u = _asymptote_starts(p, free_upper=isinstance(item_model, FourPL))
        return [_intercept_start((p - g) / (u - g), a_eff), g, u]
    if isinstance(item_model, GRM):
        cum = [float((item >= k).mean()) for k in range(1, item_model.n_categories)]
        d = [_intercept_start(prob, a_eff) for prob in cum]
        for k in range(1, len(d)):
            d[k] = min(d[k], d[k - 1] - 0.05)
        return d
    if isinstance(item_model, (GPCM, PCM)):
        return _gpcm_intercept_starts(item, item_model.n_categories, a_eff)
    if isinstance(item_model, Nominal):
        return [
            *(float(k) for k in range(1, item_model.n_categories - 1)),
            *_gpcm_intercept_starts(item, item_model.n_categories, a_eff),
        ]
    return [_intercept_start(p, a_eff)]


def _start_values(model: Model, y: np.ndarray) -> dict[str, np.ndarray]:
    obs = y >= 0
    scores = np.where(obs, y, 0)
    if not model.is_multidimensional:
        total = scores.sum(axis=1)
        out = {}
        for j, (name, item_model) in enumerate(model.items):
            rows = obs[:, j]
            if rows.sum() < 2:
                # Not estimable (reported later by _check_estimable); finite placeholder values
                # (starts for p = 0.5) keep the table valid when the user fixes this item.
                out[name] = item_model.start_values(np.array([0.0, 1.0]), np.zeros(2))
                continue
            item = y[rows, j].astype(float)
            rest = (total - scores[:, j])[rows].astype(float)
            out[name] = item_model.start_values(item, rest)
        return out

    # Multidimensional confirmatory starts (DESIGN.md §4.10, §15.31): positive slopes on loaded
    # factors (from factor-specific item-rest correlations, scaled by 1/sqrt(n_loaded)) and 0 on
    # unloaded factors; intercepts/asymptotes use the effective slope norm ||a||.
    n_factors = model.n_factors
    col_of = {name: j for j, (name, _) in enumerate(model.items)}
    assert model.factors is not None
    factor_totals = [
        scores[:, [col_of[item_name] for item_name in assigned]].sum(axis=1)
        for _, assigned in model.factors
    ]
    total_all = scores.sum(axis=1)
    out = {}
    for j, (name, item_model) in enumerate(model.items):
        rows = obs[:, j]
        loaded = model.item_factors(name)
        slopes = np.zeros(n_factors, dtype=float)
        builtin = is_builtin_item_model(item_model)
        fixed_slope = not item_model.default_free()[0]
        if rows.sum() < 2:
            placeholder = np.array([0.0, 1.0])
            placeholder_rest = np.zeros(2)
            for m in loaded:
                if builtin:
                    slopes[m] = (
                        1.0
                        if isinstance(item_model, (Rasch, PCM))
                        else 1.0 / math.sqrt(len(loaded))
                    )
                else:
                    slopes[m] = (
                        float(item_model.start_values(placeholder, placeholder_rest)[0])
                        if fixed_slope
                        else 1.0 / math.sqrt(len(loaded))
                    )
            a_eff = max(float(np.linalg.norm(slopes)), 0.25)
            out[name] = np.array(
                [*slopes, *_non_slope_starts(item_model, placeholder, placeholder_rest, a_eff)]
            )
            continue
        item = y[rows, j].astype(float)
        rest = (total_all - scores[:, j])[rows].astype(float)
        for m in loaded:
            if builtin and isinstance(item_model, (Rasch, PCM)):
                slopes[m] = 1.0
            elif not builtin and fixed_slope:
                # A fixed slope keeps the model's own starting (fixed) value on every factor.
                slopes[m] = float(item_model.start_values(item, rest)[0])
            else:
                rest_m = (factor_totals[m] - scores[:, j])[rows].astype(float)
                slopes[m] = float(
                    np.clip(_slope_start(item, rest_m) / math.sqrt(len(loaded)), 0.25, 3.0)
                )
        a_eff = max(float(np.linalg.norm(slopes)), 0.25)
        out[name] = np.array([*slopes, *_non_slope_starts(item_model, item, rest, a_eff)])
    if model.exploratory:
        _apply_exploratory_starts(model, y, out)
    return out


# Communalities of the EFA starting loadings are capped here so that the slopes
# a = 1.702 lambda / sqrt(1 - h^2) stay finite (Heywood cases; DESIGN.md §41.4).
_EXPLORATORY_MAX_COMMUNALITY = 0.95


def exploratory_slope_starts(model: Model, y: np.ndarray) -> np.ndarray | None:
    r"""Return echelon-form starting slopes ``(J, D)`` of an exploratory model, or ``None``.

    Polychoric correlations (flexpyctt's NumPy :func:`flexpyctt.polychoric`, which needs no
    compilation, unlike the JAX :func:`flexpyirt.polychoric`) are factored by unrotated ULS EFA
    (:func:`flexpyctt.efa`), giving loadings :math:`\mathbf L`. The full QR factorization
    :math:`\mathbf L_{\text{anchors}}^\top=\mathbf Q\mathbf R` of the :math:`D-1` anchor rows
    makes :math:`\mathbf L_{\text{anchors}}\mathbf Q=\mathbf R^\top` lower triangular, so
    :math:`\mathbf L\mathbf Q` is in echelon form; columns are reflected for a positive
    diagonal (and, for the last column, a positive sum). The slopes are the normal-ogive to
    logistic conversion

    .. math::
        a_{jm}=1.702\,\lambda_{jm}/\sqrt{1-h_j^2},\qquad h_j^2=\min\big(\textstyle\sum_m
        \lambda_{jm}^2,\ 0.95\big)

    (DESIGN.md §41.4; Bock, Gibbons & Muraki, 1988). ``None`` when the correlations or the EFA
    fail (e.g. a matrix that is not positive definite, or too many factors for the items).
    """
    from flexpyctt import efa, polychoric

    data = np.where(y >= 0, y, np.nan).astype(float)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            loadings = efa(polychoric(data), n_factors=model.n_factors, method="uls").loadings
    except (SpecificationError, np.linalg.LinAlgError, ValueError, FloatingPointError):
        return None
    lam = np.asarray(loadings, dtype=float)
    if not np.all(np.isfinite(lam)):
        return None
    col_of = {name: j for j, name in enumerate(model.item_names)}
    anchor_rows = [col_of[name] for name in model.anchor_items]
    q, _ = np.linalg.qr(lam[anchor_rows].T, mode="complete")
    lam = lam @ q
    for m, row in enumerate(anchor_rows):
        if lam[row, m] < 0.0:
            lam[:, m] = -lam[:, m]
    if lam[:, -1].sum() < 0.0:
        lam[:, -1] = -lam[:, -1]
    for m, row in enumerate(anchor_rows):
        lam[row, m + 1 :] = 0.0
    h2 = np.minimum((lam**2).sum(axis=1), _EXPLORATORY_MAX_COMMUNALITY)
    slopes: np.ndarray = 1.702 * lam / np.sqrt(1.0 - h2)[:, None]
    return slopes


def _apply_exploratory_starts(model: Model, y: np.ndarray, out: dict[str, np.ndarray]) -> None:
    """Replace the confirmatory starts in ``out`` by EFA-based starts (DESIGN.md §41.4)."""
    slopes = exploratory_slope_starts(model, y)
    if slopes is None:
        warnings.warn(
            "Starting values of the exploratory model could not be computed from polychoric "
            "correlations and EFA; using the confirmatory default starts.",
            FlexpyirtWarning,
            stacklevel=4,
        )
        return
    obs = y >= 0
    scores = np.where(obs, y, 0)
    total = scores.sum(axis=1)
    for j, (name, item_model) in enumerate(model.items):
        rows = obs[:, j]
        if rows.sum() < 2:
            continue
        item = y[rows, j].astype(float)
        rest = (total - scores[:, j])[rows].astype(float)
        a_eff = max(float(np.linalg.norm(slopes[j])), 0.25)
        out[name] = np.array([*slopes[j], *_non_slope_starts(item_model, item, rest, a_eff)])


def _prior_center(pri: Prior) -> float | None:
    """Return a representative interior point for ``pri``, or ``None`` if it overflows."""
    if isinstance(pri, NormalPrior):
        return pri.mean
    if isinstance(pri, LogNormalPrior):
        try:
            return math.exp(pri.mean_log)
        except OverflowError:
            return None
    if isinstance(pri, BetaPrior):
        return pri.a / (pri.a + pri.b)
    if isinstance(pri, LogitNormalPrior):
        return 1.0 / (1.0 + math.exp(-pri.mean_logit)) if pri.mean_logit > -700 else None
    return None


def _interior_point(lo: float, hi: float, candidate: float | None = None) -> float:
    """Return a finite point strictly inside ``(lo, hi)`` (assuming ``lo < hi``)."""
    if candidate is not None and math.isfinite(candidate) and lo < candidate < hi:
        return candidate
    if math.isfinite(lo) and math.isfinite(hi):
        return 0.5 * (lo + hi)
    if math.isfinite(lo):
        return lo + 1.0
    if math.isfinite(hi):
        return hi - 1.0
    return 0.0


def _order_grm_intercepts(
    d: np.ndarray,
    is_free: Sequence[bool],
    eff_lo: Sequence[float],
    eff_hi: Sequence[float],
) -> np.ndarray:
    """Ensure GRM intercepts are strictly decreasing inside each free parameter's open bounds."""
    m = len(d)
    if m < 2 or all(float(d[j]) > float(d[j + 1]) for j in range(m - 1)):
        return d
    lb = [eff_lo[j] if is_free[j] else float(d[j]) for j in range(m)]
    ub = [eff_hi[j] if is_free[j] else float(d[j]) for j in range(m)]
    for j in range(m - 2, -1, -1):
        if is_free[j]:
            lb[j] = max(lb[j], lb[j + 1])
    for j in range(1, m):
        if is_free[j]:
            ub[j] = min(ub[j], ub[j - 1])
    if any(is_free[j] and not (lb[j] < ub[j]) for j in range(m)):
        return d
    out = d.copy()
    j = 0
    while j < m:
        if not is_free[j]:
            j += 1
            continue
        s = j
        while j < m and is_free[j]:
            j += 1
        e = j - 1
        for idx in range(s, e + 1):
            rem = e - idx + 1
            lo = lb[idx]
            hi = ub[idx] if idx == 0 else min(ub[idx], float(out[idx - 1]))
            if math.isfinite(lo) and math.isfinite(hi):
                out[idx] = lo + (hi - lo) * (rem / (rem + 1.0))
            elif math.isfinite(lo):
                out[idx] = lo + 0.5 * rem
            elif math.isfinite(hi):
                out[idx] = hi - 0.5
            else:
                out[idx] = 0.5 * (rem - 0.5 * (e - s + 2))
    return out


def _mixture_latent_rows(dist: NormalMixture) -> list[tuple[str, float, bool, float, float]]:
    """Latent ``(param, value, free, lower, upper)`` rows of a ``NormalMixture`` (DESIGN §16.7).

    ``mean`` and ``var`` behave as for ``Normal``; the raw shape parameters ``rmean_c``,
    ``rvar_c`` and ``logit_c`` (``c >= 2``) are free, starting at
    :meth:`~flexpyirt.NormalMixture.raw_starts`.
    """
    rows: list[tuple[str, float, bool, float, float]] = [
        ("mean", dist.mean, dist.free_mean, -np.inf, np.inf),
        ("var", dist.var, dist.free_var, 0.0, np.inf),
    ]
    starts = dist.raw_starts()
    for c in range(2, dist.n_components + 1):
        rmean, rvar, logit = starts[3 * (c - 2) : 3 * (c - 1)]
        rows.append((f"rmean_{c}", rmean, True, -np.inf, np.inf))
        rows.append((f"rvar_{c}", rvar, True, 0.0, np.inf))
        rows.append((f"logit_{c}", logit, True, -np.inf, np.inf))
    return rows


def _davidian_phi_starts(degree: int, y: np.ndarray) -> list[float]:
    """Return small skewness-aligned starting angles for ``DavidianCurve`` (DESIGN.md §16.4).

    ``phi = 0`` is a stationary point of the standardized likelihood (the scores in ``phi_1`` and
    ``phi_2`` vanish there), so the start is moved off it. The sign is chosen so that the
    standardized start density has a third standardized moment with the same sign as the
    total-score skewness: to leading order ``+4 phi_1**3`` for ``degree == 1`` (``+0.0039`` at
    ``phi_1 = 0.1``) and ``-8.3 phi_1 phi_2`` for ``degree >= 2`` (``+0.083`` at
    ``(phi_1, phi_2) = (-0.1, 0.1)``).
    """
    obs = y >= 0
    has_obs = obs.any(axis=1)
    sign = 1.0
    if int(has_obs.sum()) >= 3:
        totals = np.where(obs, y, 0).sum(axis=1)[has_obs].astype(float)
        sd = float(np.std(totals))
        if sd > 0.0:
            skew = float(np.mean(((totals - float(np.mean(totals))) / sd) ** 3))
            sign = 1.0 if skew >= 0.0 else -1.0
    if degree == 1:
        return [0.1 * sign]
    return [-0.1 * sign, 0.1, *([0.0] * (degree - 2))]


def build_table(model: Model, y: np.ndarray) -> pd.DataFrame:
    """Build the default ParameterTable (DESIGN.md §5.1, §14.1) from the spec and responses."""
    starts = _start_values(model, y)
    fixed = {(item, param): value for item, param, value in model.fixed}
    priors = {(item, param): dist for item, param, dist in model.priors}
    n_factors = model.n_factors
    all_fixed_slope = all(isinstance(m, (Rasch, PCM)) for _, m in model.items)
    # The item rows do not depend on the group (fixed values, priors and starting values are
    # keyed by item and parameter): build them once and repeat them per group (§28.4).
    item_columns: dict[str, list[Any]] = {
        name: [] for name in ("item", "model", "param", "value", "free", "lower", "upper", "prior")
    }
    for name, item_model in model.items:
        kernel = model.item_kernel(item_model)
        base_lo, base_hi = item_model.bounds()
        base_free = item_model.default_free()
        lower = (base_lo[0],) * n_factors + base_lo[1:]
        upper = (base_hi[0],) * n_factors + base_hi[1:]
        loaded_set = set(model.item_factors(name))
        free_default = (
            tuple(m in loaded_set and base_free[0] for m in range(n_factors)) + base_free[1:]
        )
        param_names = kernel.param_names
        item_starts = starts[name].copy()
        is_free = [
            free_default[k] and (name, param) not in fixed for k, param in enumerate(param_names)
        ]
        eff_lo = [float(v) for v in lower]
        eff_hi = [float(v) for v in upper]
        for k, param in enumerate(param_names):
            if not is_free[k]:
                item_starts[k] = fixed.get((name, param), float(item_starts[k]))
                continue
            pri = priors.get((name, param))
            if pri is not None:
                p_lo, p_hi = pri.support
                eff_lo[k] = max(eff_lo[k], p_lo)
                eff_hi[k] = min(eff_hi[k], p_hi)
            lo_k, hi_k = eff_lo[k], eff_hi[k]
            if lo_k < hi_k and not (lo_k < float(item_starts[k]) < hi_k):
                candidate = _prior_center(pri) if pri is not None else None
                item_starts[k] = _interior_point(lo_k, hi_k, candidate)
        if isinstance(kernel, FourPLKernel):
            g_idx = n_factors + 1
            u_idx = n_factors + 2
            g_free = is_free[g_idx]
            u_free = is_free[u_idx]
            if g_free and not u_free:
                hi_g = min(eff_hi[g_idx], float(item_starts[u_idx]))
                if eff_lo[g_idx] < hi_g and not (eff_lo[g_idx] < float(item_starts[g_idx]) < hi_g):
                    item_starts[g_idx] = _interior_point(eff_lo[g_idx], hi_g)
            elif u_free and not g_free:
                lo_u = max(eff_lo[u_idx], float(item_starts[g_idx]))
                if lo_u < eff_hi[u_idx] and not (lo_u < float(item_starts[u_idx]) < eff_hi[u_idx]):
                    item_starts[u_idx] = _interior_point(lo_u, eff_hi[u_idx])
            elif g_free and u_free and not (float(item_starts[g_idx]) < float(item_starts[u_idx])):
                ov_lo = max(eff_lo[g_idx], eff_lo[u_idx])
                ov_hi = min(eff_hi[g_idx], eff_hi[u_idx])
                if ov_lo < ov_hi and math.isfinite(ov_lo) and math.isfinite(ov_hi):
                    item_starts[g_idx] = ov_lo + (ov_hi - ov_lo) / 3.0
                    item_starts[u_idx] = ov_lo + 2.0 * (ov_hi - ov_lo) / 3.0
        elif isinstance(kernel, GradedKernel):
            item_starts[n_factors:] = _order_grm_intercepts(
                item_starts[n_factors:],
                is_free[n_factors:],
                eff_lo[n_factors:],
                eff_hi[n_factors:],
            )
        for k, param in enumerate(param_names):
            item_columns["item"].append(name)
            item_columns["model"].append(item_model.name)
            item_columns["param"].append(param)
            item_columns["value"].append(float(item_starts[k]))
            item_columns["free"].append(is_free[k])
            item_columns["lower"].append(float(lower[k]))
            item_columns["upper"].append(float(upper[k]))
            item_columns["prior"].append(priors.get((name, param)))
    columns: dict[str, list[Any]] = {name: [] for name in ("group", *item_columns)}
    n_item_rows = len(item_columns["item"])
    for group_name, latent in model.resolved_groups():
        columns["group"].extend([group_name] * n_item_rows)
        for name, column_values in item_columns.items():
            columns[name].extend(column_values)
        latent_rows: list[tuple[str, float, bool, float, float]]
        if isinstance(latent, EmpiricalHistogram):
            # The histogram weights are not table rows; a testlet's dependence parameter is.
            latent_rows = []
            lat_model = "EH"
        elif isinstance(latent, DavidianCurve):
            phi_starts = _davidian_phi_starts(latent.degree, y)
            latent_rows = [
                ("mean", latent.mean, latent.free_mean, -np.inf, np.inf),
                ("var", latent.var, latent.free_var, 0.0, np.inf),
                *(
                    (f"phi_{j}", phi_starts[j - 1], True, -np.inf, np.inf)
                    for j in range(1, latent.degree + 1)
                ),
            ]
            lat_model = "Davidian"
        elif isinstance(latent, NormalMixture):
            latent_rows = _mixture_latent_rows(latent)
            lat_model = "Mixture"
        elif not model.is_multidimensional:
            latent_rows = [
                ("mean", latent.mean, latent.free_mean, -np.inf, np.inf),
                ("var", latent.var, latent.free_var, 0.0, np.inf),
                # Latent-regression coefficients start at 0 (DESIGN.md §34).
                *(
                    (beta, 0.0, True, -np.inf, np.inf)
                    for beta in model.regression_parameter_names()
                ),
            ]
            lat_model = "Normal"
        else:
            # Single group: means 0 and variances 1 (free for all-Rasch/PCM). Multiple groups:
            # each group's Normal spec applies to every factor (DESIGN.md §15.43).
            if model.is_multigroup:
                assert isinstance(latent, Normal)
                mean0, free_mean = latent.mean, latent.free_mean
                var0, free_var = latent.var, latent.free_var
            else:
                mean0, free_mean, var0, free_var = 0.0, False, 1.0, all_fixed_slope
            latent_rows = [
                *(
                    (f"mean_{m}", mean0, free_mean, -np.inf, np.inf)
                    for m in range(1, n_factors + 1)
                ),
                *((f"var_{m}", var0, free_var, 0.0, np.inf) for m in range(1, n_factors + 1)),
                # Bifactor factors are orthogonal: no correlation rows (DESIGN.md §17.1).
                # Two-tier models correlate the primary factors only (§17.2).
                *(
                    (f"cor_{i}{j}", 0.0, model.correlated_factors, -1.0, 1.0)
                    for i in range(1, n_factors + 1)
                    for j in range(i + 1, n_factors + 1)
                    if not model.is_reduced or j <= model.n_primary
                ),
                # Latent-regression coefficients of each factor start at 0 (DESIGN.md §34.12).
                *(
                    (beta, 0.0, True, -np.inf, np.inf)
                    for beta in model.regression_parameter_names()
                ),
            ]
            lat_model = "MVN"
        latent_priors = model.latent_priors_of(group_name)
        for param, value, free, lat_lower, lat_upper in latent_rows:
            columns["group"].append(group_name)
            columns["item"].append(LATENT_ITEM)
            columns["model"].append(lat_model)
            columns["param"].append(param)
            columns["value"].append(float(value))
            columns["free"].append(bool(free))
            columns["lower"].append(lat_lower)
            columns["upper"].append(lat_upper)
            columns["prior"].append(latent_priors.get(param))
        # Residual-dependence copulas: one dependence parameter per testlet (DESIGN.md §40.3).
        for param, (_, _, family) in zip(
            model.copula_parameter_names(), model.copulas, strict=True
        ):
            columns["group"].append(group_name)
            columns["item"].append(LATENT_ITEM)
            columns["model"].append(family.name)
            columns["param"].append(param)
            columns["value"].append(float(family.start))
            columns["free"].append(True)
            columns["lower"].append(float(family.lower))
            columns["upper"].append(float(family.upper))
            columns["prior"].append(None)
    table = pd.DataFrame(columns)
    table["prior"] = table["prior"].astype(object)
    free_mask = table["free"].to_numpy(dtype=bool)
    item_col = table["item"].to_numpy(dtype=object)
    param_col = table["param"].to_numpy(dtype=object)
    group_col = table["group"].to_numpy(dtype=object)
    # Equalities (across groups, §14.1, and across items, §16.1) merge free rows by union-find.
    parent = np.arange(len(table))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    def union(rows_eq: np.ndarray) -> None:
        if rows_eq.size < 2:
            return
        root = find(int(rows_eq[0]))
        for r in rows_eq[1:].tolist():
            other = find(int(r))
            if other != root:
                parent[max(root, other)] = min(root, other)
                root = min(root, other)

    for items, params in model.equal:
        for item in items:
            mask = (item_col == item) & free_mask
            if params is not None:
                mask &= np.isin(param_col, list(params))
            for param in set(param_col[mask].tolist()):
                union(np.flatnonzero(mask & (param_col == param)))
    # Latent-regression coefficients are shared across groups by default (DESIGN.md §34.11).
    for beta in model.regression_parameter_names():
        union(np.flatnonzero((item_col == LATENT_ITEM) & (param_col == beta) & free_mask))
    # An item design gives a parameter the same value in every group (one beta, §39.9).
    for item, param, _ in model.item_design:
        union(np.flatnonzero((item_col == item) & (param_col == param) & free_mask))
    for items, params in model.equal_items:
        in_items = np.isin(item_col, list(items)) & free_mask
        for group_name in dict.fromkeys(group_col.tolist()):
            for param in params:
                union(np.flatnonzero(in_items & (group_col == group_name) & (param_col == param)))

    roots = np.array([find(i) for i in range(len(table))])
    # Number the merged rows in order of first appearance (default ids follow the row order).
    ids = np.full(len(table), -1)
    order: dict[int, int] = {}
    for i in np.flatnonzero(free_mask).tolist():
        ids[i] = order.setdefault(int(roots[i]), len(order))
    # A parameter shared across items starts at the mean of its rows' default starting values.
    if model.equal_items:
        values = table["value"].to_numpy(dtype=float).copy()
        for fid in range(len(order)):
            rows_f = np.flatnonzero(ids == fid)
            if np.unique(item_col[rows_f]).size > 1:
                values[rows_f] = float(np.mean(values[rows_f]))
        table["value"] = values
    table["free_id"] = ids
    return table[list(TABLE_COLUMNS)].astype({"free": bool, "free_id": int})


def model_parameter_schema(model: Model) -> pd.DataFrame:
    """Return canonical ``(group, item, param, model, lower, upper)`` bounds for ``model``."""
    rows: list[tuple[str, str, str, str, float, float]] = []
    for group_name, latent in model.resolved_groups():
        for name, item_model in model.items:
            lower, upper = item_model.bounds()
            n_slopes = model.n_factors
            # Multidimensional items repeat the slope bounds for a1..aD (as in build_table).
            lower = (lower[0],) * n_slopes + tuple(lower[1:])
            upper = (upper[0],) * n_slopes + tuple(upper[1:])
            names = model.item_kernel(item_model).param_names
            for param, lo, hi in zip(names, lower, upper, strict=True):
                rows.append((group_name, name, param, item_model.name, float(lo), float(hi)))
        if isinstance(latent, EmpiricalHistogram):
            pass
        elif isinstance(latent, DavidianCurve):
            rows.append((group_name, LATENT_ITEM, "mean", "Davidian", -np.inf, np.inf))
            rows.append((group_name, LATENT_ITEM, "var", "Davidian", 0.0, np.inf))
            for j in range(1, latent.degree + 1):
                rows.append((group_name, LATENT_ITEM, f"phi_{j}", "Davidian", -np.inf, np.inf))
        elif isinstance(latent, NormalMixture):
            for lat_param in mixture_param_names(latent.n_components):
                positive = lat_param == "var" or lat_param.startswith("rvar_")
                lo_hi = (0.0, np.inf) if positive else (-np.inf, np.inf)
                rows.append((group_name, LATENT_ITEM, lat_param, "Mixture", *lo_hi))
        elif not model.is_multidimensional:
            rows.append((group_name, LATENT_ITEM, "mean", "Normal", -np.inf, np.inf))
            rows.append((group_name, LATENT_ITEM, "var", "Normal", 0.0, np.inf))
            for beta in model.regression_parameter_names():
                rows.append((group_name, LATENT_ITEM, beta, "Normal", -np.inf, np.inf))
        else:
            for lat_param in model.latent_parameter_names():
                if lat_param.startswith("var_"):
                    lo_hi = (0.0, np.inf)
                elif lat_param.startswith("cor_"):
                    lo_hi = (-1.0, 1.0)
                else:
                    lo_hi = (-np.inf, np.inf)
                rows.append((group_name, LATENT_ITEM, lat_param, "MVN", *lo_hi))
        # Dependence parameters of testlets, with every latent distribution (DESIGN.md §40.3).
        for delta, (_, _, family) in zip(
            model.copula_parameter_names(), model.copulas, strict=True
        ):
            rows.append((group_name, LATENT_ITEM, delta, family.name, family.lower, family.upper))
    return pd.DataFrame(rows, columns=["group", "item", "param", "model", "lower", "upper"])


def _validate_value_column(
    t: pd.DataFrame,
    model: Model,
    *,
    value_col: str,
    free_label: str,
    fixed_label: str,
) -> None:
    """Validate finiteness, bounds, prior support, and model ordering for one value column."""
    group_col = t["group"].to_numpy(dtype=object)
    item_col = t["item"].to_numpy(dtype=object)
    param_col = t["param"].to_numpy(dtype=object)
    value = t[value_col].to_numpy(dtype=float)
    lower = t["lower"].to_numpy(dtype=float)
    upper = t["upper"].to_numpy(dtype=float)
    free = t["free"].to_numpy(dtype=bool)
    prior_col = t["prior"].to_numpy(dtype=object)
    for i in range(len(t)):
        where = f"(group={group_col[i]!r}, item={item_col[i]!r}, param={param_col[i]!r})"
        if not np.isfinite(value[i]):
            raise SpecificationError(f"Non-finite {value_col} {value[i]} at {where}.")
        if free[i] and not (lower[i] < value[i] < upper[i]):
            raise SpecificationError(
                f"{free_label} {value[i]} is not strictly inside ({lower[i]}, {upper[i]}) "
                f"at {where}."
            )
        if not free[i] and not (lower[i] <= value[i] <= upper[i]):
            raise SpecificationError(
                f"{fixed_label} {value[i]} is outside [{lower[i]}, {upper[i]}] at {where}."
            )
        if (
            item_col[i] == LATENT_ITEM
            and (param_col[i] == "var" or str(param_col[i]).startswith(("var_", "rvar_")))
            and not value[i] > 0
        ):
            raise SpecificationError(f"Latent variance must be positive at {where}.")
        if (
            item_col[i] == LATENT_ITEM
            and str(param_col[i]).startswith("cor_")
            and not (-1.0 < value[i] < 1.0)
        ):
            raise SpecificationError(
                f"Latent correlation must lie strictly in (-1, 1), got {value[i]} at {where}."
            )
        pri = prior_col[i]
        if pri is not None and free[i]:
            p_lo, p_hi = pri.support
            if not (p_lo < value[i] < p_hi):
                raise SpecificationError(
                    f"{free_label} {value[i]} is outside the support ({p_lo}, {p_hi}) "
                    f"of {pri!r} at {where}."
                )

    # Asymptote ordering g < u for 3PL / 4PL items.
    fourpl_items = {name for name, m in model.items if isinstance(m.kernel, FourPLKernel)}
    if fourpl_items:
        sub = t[t["item"].isin(fourpl_items) & t["param"].isin(["g", "u"])]
        for (grp, itm), rows in sub.groupby(["group", "item"], sort=False):
            vals = dict(zip(rows["param"], rows[value_col], strict=True))
            if not vals["g"] < vals["u"]:
                raise SpecificationError(
                    f"Lower asymptote g ({vals['g']}) must be < upper asymptote u ({vals['u']}) "
                    f"at (group={grp!r}, item={itm!r})."
                )

    # Intercept ordering d1 > d2 > ... > d_{K-1} for GRM items.
    grm_items = {
        name: m.kernel.intercept_params
        for name, m in model.items
        if isinstance(m.kernel, GradedKernel) and m.kernel.n_categories > 2
    }
    if grm_items:
        sub = t[t["item"].isin(grm_items)]
        for (grp, itm), rows in sub.groupby(["group", "item"], sort=False):
            vals = dict(zip(rows["param"], rows[value_col], strict=True))
            intercepts = grm_items[str(itm)]
            ds = [float(vals[p]) for p in intercepts]
            if not all(ds[k] > ds[k + 1] for k in range(len(ds) - 1)):
                raise SpecificationError(
                    f"GRM intercepts ({value_col}) must satisfy "
                    f"{' > '.join(intercepts)} at (group={grp!r}, item={itm!r}), got {ds}."
                )


def _check_latent_prior(prior: object, param: str, model: Model, where: str) -> None:
    """Raise unless ``prior`` is supported for the latent parameter ``param`` (DESIGN.md §53)."""
    obstacle = model.latent_prior_obstacle()
    if obstacle is not None:
        raise SpecificationError(
            f"Priors on latent-distribution parameters are not supported with {obstacle} "
            f"at {where}."
        )
    if param == "mean" or param.startswith("mean_"):
        if not isinstance(prior, NormalPrior):
            raise SpecificationError(
                f"The prior of a latent mean must be a NormalPrior, got {prior!r} at {where}."
            )
    elif param == "var":
        if not isinstance(prior, InverseWishartPrior):
            raise SpecificationError(
                "The prior of a latent variance must be an InverseWishartPrior, got "
                f"{prior!r} at {where}."
            )
    else:
        raise SpecificationError(
            "Priors on latent variances and correlations are supported for unidimensional models "
            f"only so far, got {prior!r} at {where}."
        )


def _with_shared_groups(latent: LatentBlock) -> LatentBlock:
    """Record the groups that share a free latent parameter, for the joint M-step (DESIGN §4.4)."""
    index = np.asarray(latent.free_index)
    ids, n_rows = np.unique(index[index >= 0], return_counts=True)
    if latent.n_covariates > 0 or not np.any(n_rows > 1):
        return latent  # a latent regression solves every group jointly already
    groups = np.flatnonzero(np.isin(index, ids[n_rows > 1]).any(axis=1))
    sub = index[groups]
    slots, first = np.unique(sub, return_index=True)
    slots, first = slots[slots >= 0], first[slots >= 0]
    return replace(
        latent,
        shared_groups=jnp.asarray(groups, dtype=jnp.int32),
        shared_slots=jnp.asarray(slots, dtype=jnp.int32),
        shared_lower=latent.lower[groups].ravel()[first],
        shared_upper=latent.upper[groups].ravel()[first],
    )


def _row_labels(rows: pd.DataFrame, *, limit: int = 6) -> str:
    """Name table rows in an error message, e.g. ``(group='g1', item='i1', param='a')``."""
    labels = [
        f"(group={g!r}, item={i!r}, param={p!r})"
        for g, i, p in zip(rows["group"], rows["item"], rows["param"], strict=True)
    ]
    more = f" and {len(labels) - limit} more" if len(labels) > limit else ""
    return ", ".join(labels[:limit]) + more


def _values_by_row(rows: pd.DataFrame, values: Sequence[str]) -> str:
    """One row for each distinct value, e.g. ``None at (group='g2', ...)``."""
    first = {v: k for k, v in reversed(list(enumerate(values)))}
    return "; ".join(
        f"{v} at {_row_labels(rows.iloc[[k]])}"
        for v, k in sorted(first.items(), key=lambda x: x[1])
    )


def _numeric_column(t: pd.DataFrame, col: str) -> pd.Series:
    """``t[col]`` as float; name the first entry that is not a number."""
    numbers = pd.to_numeric(t[col], errors="coerce").astype(float)
    bad = np.flatnonzero(numbers.isna().to_numpy() & t[col].notna().to_numpy())
    if bad.size:
        raise SpecificationError(
            f"Column {col!r} must hold numbers, got {t[col].iloc[bad[0]]!r} at "
            f"{_row_labels(t.iloc[bad[:1]])}."
        )
    return numbers


def _free_column(t: pd.DataFrame) -> pd.Series:
    """``t["free"]`` as bool; text such as ``"False"`` would silently count as true."""
    for k, value in enumerate(t["free"].tolist()):
        if not (isinstance(value, bool | int | float | np.number) and value in (0, 1)):
            raise SpecificationError(
                f"Column 'free' must be True or False, got {value!r} at "
                f"{_row_labels(t.iloc[k : k + 1])}."
            )
    return t["free"].astype(bool)


def _free_id_column(t: pd.DataFrame) -> np.ndarray:
    """``t["free_id"]`` as integers (missing: -1); reject fractions instead of cutting them off."""
    numbers = _numeric_column(t, "free_id").fillna(-1).to_numpy()
    bad = np.flatnonzero(~np.isfinite(numbers) | (numbers != np.floor(numbers)))
    if bad.size:
        raise SpecificationError(
            f"free_id must be an integer, got {numbers[bad[0]]} at {_row_labels(t.iloc[bad[:1]])}."
        )
    return numbers.astype(int)


def _warn_fixed_rows_with_shared_id(t: pd.DataFrame, given_ids: np.ndarray) -> None:
    """Warn when a fixed row carries the ``free_id`` of free rows: it is not held equal to them."""
    free = t["free"].to_numpy(dtype=bool)
    ignored = np.flatnonzero(~free & (given_ids >= 0) & np.isin(given_ids, given_ids[free]))
    if not ignored.size:
        return
    k = ignored[0]
    partners = t[free & (given_ids == given_ids[k])]
    others = f" ({ignored.size - 1} more fixed rows are like this.)" if ignored.size > 1 else ""
    warnings.warn(
        f"{_row_labels(t.iloc[[k]])} is fixed at {t['value'].iloc[k]:g}, so its free_id "
        f"{given_ids[k]} does not make it equal to {_row_labels(partners, limit=3)}, which is "
        "estimated. To hold them equal, fix them all at the same value or free them all; if this "
        f"is what you want, set the free_id of the fixed row to -1.{others}",
        FlexpyirtWarning,
        stacklevel=5,
    )


def _validate_shared_free_ids(t: pd.DataFrame) -> None:
    """Verify rows sharing a ``free_id`` agree in prior and ``(lower, upper)`` (DESIGN §16.1).

    A ``free_id`` may be shared across groups and across items (also of different item models),
    but within one item it maps to a single parameter. Latent-distribution parameters cannot share
    a ``free_id`` with item parameters. The dependence parameters ``delta_<testlet>`` of
    different testlets may share a ``free_id`` with each other (DESIGN.md §40.3), not with a
    parameter of the latent distribution.
    """
    free_rows = t[t["free"]]
    is_dependence = (free_rows["item"] == LATENT_ITEM) & free_rows["param"].astype(
        str
    ).str.startswith("delta_")
    within = free_rows[~is_dependence].groupby(["free_id", "item"])["param"].nunique()
    if (within > 1).any():
        fid, item = within[within > 1].index[0]
        rows_f = free_rows[(free_rows["free_id"] == fid) & (free_rows["item"] == item)]
        what = "the latent distribution" if item == LATENT_ITEM else f"item {item!r}"
        raise SpecificationError(
            f"free_id {int(fid)} is shared by different parameters of {what}: "
            f"{_row_labels(rows_f)}. Rows of one item can share a free_id only for the same "
            "parameter in different groups."
        )
    is_latent = (free_rows["item"] == LATENT_ITEM).to_numpy(dtype=bool)
    fid_col = free_rows["free_id"].to_numpy(dtype=int)
    both = np.intersect1d(fid_col[is_latent], fid_col[~is_latent])
    if both.size:
        rows_f = free_rows[fid_col == both[0]].sort_values(  # the latent rows first
            "item", key=lambda col: col != LATENT_ITEM, kind="stable"
        )
        raise SpecificationError(
            f"free_id {int(both[0])} is shared by item and latent-distribution parameters: "
            f"{_row_labels(rows_f)}. They cannot be constrained to be "
            "equal; give them different numbers (or -1 for a new one)."
        )
    # A testlet's dependence parameter is solved with its items (DESIGN.md §40.5): it can be
    # equal to other dependence parameters, not to a parameter of the latent distribution.
    is_delta = is_dependence.to_numpy(dtype=bool)
    mixed = np.intersect1d(fid_col[is_delta], fid_col[is_latent & ~is_delta])
    if mixed.size:
        raise SpecificationError(
            f"free_id {int(mixed[0])} is shared by a testlet's dependence parameter and a "
            f"latent-distribution parameter: {_row_labels(free_rows[fid_col == mixed[0]])}."
        )
    for fid_val, rows_f in free_rows.groupby("free_id"):
        priors_f = list(rows_f["prior"])
        first_p = priors_f[0]
        if any(p != first_p for p in priors_f[1:]):
            raise SpecificationError(
                f"Rows sharing free_id {fid_val} have conflicting priors: "
                f"{_values_by_row(rows_f, [repr(p) for p in priors_f])}. They are one parameter, "
                "so give all of them the same prior (latent_prior() must name all of these groups)."
            )
        lowers_f = rows_f["lower"].to_numpy(dtype=float)
        uppers_f = rows_f["upper"].to_numpy(dtype=float)
        if np.any(lowers_f != lowers_f[0]) or np.any(uppers_f != uppers_f[0]):
            bounds = [f"[{lo:g}, {hi:g}]" for lo, hi in zip(lowers_f, uppers_f, strict=True)]
            raise SpecificationError(
                f"Rows sharing free_id {fid_val} have conflicting bounds: "
                f"{_values_by_row(rows_f, bounds)}. Give all of them the same lower and upper."
            )


def validate_table_constraints(
    table: pd.DataFrame,
    reference: pd.DataFrame,
    model: Model,
    *,
    check_free_ids: bool = True,
    extra_value_cols: Sequence[tuple[str, str, str]] = (),
) -> pd.DataFrame:
    """Reorder ``table`` to canonical ``(group, item, param)`` order and check domain invariants."""
    keys = ["group", "item", "param"]
    orig_cols = list(table.columns)
    t = table.set_index(keys).loc[reference.set_index(keys).index].reset_index()[orig_cols]

    group_col = t["group"].to_numpy(dtype=object)
    item_col = t["item"].to_numpy(dtype=object)
    param_col = t["param"].to_numpy(dtype=object)
    lower = t["lower"].to_numpy(dtype=float)
    upper = t["upper"].to_numpy(dtype=float)
    ref_lower = reference["lower"].to_numpy(dtype=float)
    ref_upper = reference["upper"].to_numpy(dtype=float)
    free = t["free"].to_numpy(dtype=bool)
    prior_col = t["prior"].to_numpy(dtype=object)
    for i in range(len(t)):
        where = f"(group={group_col[i]!r}, item={item_col[i]!r}, param={param_col[i]!r})"
        if not lower[i] < upper[i]:
            raise SpecificationError(f"lower must be < upper at {where}.")
        if lower[i] < ref_lower[i] or upper[i] > ref_upper[i]:
            raise SpecificationError(
                f"Bounds [{lower[i]}, {upper[i]}] exceed model domain "
                f"[{ref_lower[i]}, {ref_upper[i]}] at {where}."
            )
        pri = prior_col[i]
        if pri is not None:
            if item_col[i] == LATENT_ITEM:
                _check_latent_prior(pri, str(param_col[i]), model, where)
            elif not isinstance(pri, PRIOR_TYPES):
                raise SpecificationError(
                    f"Invalid prior {pri!r} at {where}; "
                    "use NormalPrior, LogNormalPrior, BetaPrior, LogitNormalPrior or None."
                )
            if free[i]:
                p_lo, p_hi = pri.support
                if not (max(lower[i], p_lo) < min(upper[i], p_hi)):
                    raise SpecificationError(
                        f"Bounds [{lower[i]}, {upper[i]}] do not overlap the support "
                        f"({p_lo}, {p_hi}) of {pri!r} at {where}."
                    )

    _validate_value_column(
        t, model, value_col="value", free_label="Starting value", fixed_label="Fixed value"
    )
    for col, free_label, fixed_label in extra_value_cols:
        _validate_value_column(
            t, model, value_col=col, free_label=free_label, fixed_label=fixed_label
        )
    if check_free_ids:
        _validate_shared_free_ids(t)
    return t


def validate_table(
    table: pd.DataFrame, reference: pd.DataFrame, model: Model, y: np.ndarray, group: np.ndarray
) -> pd.DataFrame:
    """Validate a (possibly user-edited) table against the default one and normalize ``free_id``.

    Free rows with ``free_id < 0`` get fresh ids; ids are renumbered to ``0..n-1`` keeping any
    sharing, also across items (DESIGN.md §16.1).
    Also checks estimability from the data and identification (§4.5, §14.5).
    """
    missing_cols = [c for c in TABLE_COLUMNS if c not in table.columns]
    if missing_cols:
        raise SpecificationError(f"Parameter table is missing columns {missing_cols}.")
    t = table[list(TABLE_COLUMNS)].copy().reset_index(drop=True)
    keys = ["group", "item", "param"]
    if t.duplicated(keys).any():
        dup = t.loc[t.duplicated(keys, keep=False), keys].to_dict("records")
        raise SpecificationError(f"Parameter table has duplicated rows: {dup}.")
    got = set(map(tuple, t[keys].to_numpy().tolist()))
    reference_rows = list(map(tuple, reference[keys].to_numpy().tolist()))
    want = set(reference_rows)
    if got != want:
        hint = ""
        if any(item == LATENT_ITEM for _, item, _ in got - want):
            names = list(dict.fromkeys(p for _, item, p in reference_rows if item == LATENT_ITEM))
            kind = type(model.resolved_groups()[0][1]).__name__
            hint = (
                f" The table of this model has the {kind} parameters {names}."
                if names
                else f" {kind} has no parameters in the table, so its mean and variance cannot be "
                "fixed, shared or given a prior there; Normal has them."
            )
        raise SpecificationError(
            "Parameter table rows do not match the model: "
            f"unexpected {sorted(got - want)}, missing {sorted(want - got)}. "
            f"Edit values, free flags, bounds, priors or free_id only.{hint}"
        )
    t["free"] = _free_column(t)
    t["prior"] = t["prior"].astype(object)
    for col in ("value", "lower", "upper"):
        t[col] = _numeric_column(t, col)
    t["free_id"] = _free_id_column(t)
    t = validate_table_constraints(t, reference, model, check_free_ids=False)
    t["model"] = reference["model"].to_numpy()

    free = t["free"].to_numpy(dtype=bool)
    # Positive-definite latent correlation matrix and nonzero starting slopes per factor (D > 1).
    if model.is_multidimensional:
        # Reduced models correlate their primary factors only (DESIGN.md §17.1, §17.2).
        n_correlated = model.n_primary if model.is_reduced else model.n_factors
        cor_names = [
            f"cor_{i}{j}"
            for i in range(1, n_correlated + 1)
            for j in range(i + 1, n_correlated + 1)
        ]
        lat_sub = t[t["item"] == LATENT_ITEM] if cor_names else t.iloc[:0]
        for grp_lat, rows_g in lat_sub.groupby("group", sort=False):
            vals_g = dict(zip(rows_g["param"], rows_g["value"], strict=True))
            cors = [float(vals_g[c]) for c in cor_names]
            if not correlation_matrix_is_positive_definite(cors, n_correlated):
                raise SpecificationError(
                    f"Latent correlation matrix is not positive definite for group {grp_lat!r}: "
                    f"{dict(zip(cor_names, cors, strict=True))}."
                )
        items_sub = t[t["item"] != LATENT_ITEM]
        for m, fname in enumerate(model.factor_names, start=1):
            rows_m = items_sub[items_sub["param"] == f"a{m}"]
            slope_vals = rows_m["value"].to_numpy(dtype=float)
            # A factor whose loadings are all fixed at 0 is an identification problem, reported
            # as IdentificationError by _check_identification_mirt; here only starting values.
            if rows_m["free"].any() and not np.any(slope_vals != 0.0):
                raise SpecificationError(
                    f"Factor {fname!r} (a{m}) has all starting slopes equal to 0; at least one "
                    "loading must have a nonzero starting value."
                )

    given_ids = t["free_id"].to_numpy(dtype=int)
    ids = np.where(free, given_ids, -1)
    next_id = int(ids.max()) + 1 if (ids >= 0).any() else 0
    for i in np.flatnonzero(free & (ids < 0)).tolist():
        ids[i] = next_id
        next_id += 1
    t["free_id"] = ids
    _validate_shared_free_ids(t)  # before renumbering: messages give the user's numbers
    _warn_fixed_rows_with_shared_id(t, given_ids)
    _, ids_free = np.unique(ids[ids >= 0], return_inverse=True)
    ids[ids >= 0] = ids_free
    t["free_id"] = ids.astype(int)

    _check_estimable(t, model, y, group)
    _check_identification(t, model)
    return t


def _check_estimable(t: pd.DataFrame, model: Model, y: np.ndarray, group: np.ndarray) -> None:
    """Each free item parameter needs every category observed in the groups that use it."""
    names = [g for g, _ in model.resolved_groups()]
    col = {name: j for j, name in enumerate(model.item_names)}
    n_categories = {name: m.kernel.n_categories for name, m in model.items}
    free_items = t[t["free"] & (t["item"] != LATENT_ITEM)]
    for (item, _fid), rows in free_items.groupby(["item", "free_id"]):
        codes = [names.index(g) for g in rows["group"].unique()]
        resp = y[np.isin(group, codes), col[str(item)]]
        seen = set(np.unique(resp[resp >= 0]).tolist())
        absent = [k for k in range(n_categories[str(item)]) if k not in seen]
        if absent:
            where = (
                "" if not model.is_multigroup else f" in groups {sorted(rows['group'].unique())}"
            )
            raise SpecificationError(
                f"Item {item!r}: categories {absent} are never observed{where}, so its parameters "
                "are not estimable. Collapse categories, fix the item, or constrain it."
            )


def eh_standardization_flags(t: pd.DataFrame, model: Model) -> tuple[bool, bool]:
    """Return ``(standardize_mean, standardize_var)`` for an EH model (DESIGN.md §4.4, §15.34).

    The reference group's mean is standardized iff no intercept parameter is fixed in its connected
    component; its variance is standardized iff no nonzero slope parameter is fixed in its
    connected component. Under FIPC (fixed nonzero slopes and fixed intercepts), both are False.
    """
    if not model.is_empirical_histogram:
        return False, False
    lookup = dict(model.items)
    groups = [g for g, _ in model.resolved_groups()]
    ref = groups[0]
    items = t[t["item"] != LATENT_ITEM]
    role = np.array(
        [
            "slope"
            if p in lookup[i].kernel.slope_params
            else ("intercept" if p in lookup[i].kernel.intercept_params else "other")
            for i, p in zip(items["item"], items["param"], strict=True)
        ]
    )

    flags: dict[str, bool] = {}
    for key, kind in (("var", "slope"), ("mean", "intercept")):
        rows = items[role == kind]
        parent = {g: g for g in groups}

        def find(g: str, parent: dict[str, str] = parent) -> str:
            while parent[g] != g:
                g = parent[g]
            return g

        for _, shared in rows[rows["free"]].groupby("free_id"):
            gs = list(shared["group"].unique())
            for other in gs[1:]:
                parent[find(other)] = find(gs[0])
        fixed_rows = rows[~rows["free"]]
        if kind == "slope":
            fixed_rows = fixed_rows[fixed_rows["value"] != 0]
        fixed_roots = {find(g) for g in fixed_rows["group"]}
        flags[key] = find(ref) not in fixed_roots
    return flags["mean"], flags["var"]


def eh_param_count(t: pd.DataFrame, model: Model, quad: Quadrature) -> int:
    """Return the number of free EH latent-weight parameters for AIC/BIC (DESIGN.md §4.8, §15.35).

    Reference group: ``Q - 1 - int(standardize_mean) - int(standardize_var)`` (``Q - 3`` when both
    mean and variance are standardized, ``Q - 2`` for Rasch/PCM, ``Q - 1`` under FIPC). Every
    focal group: ``Q - 1``. Returns ``0`` for ``Normal`` models.
    """
    if not model.is_empirical_histogram:
        return 0
    std_mean, std_var = eh_standardization_flags(t, model)
    n_groups = len(model.resolved_groups())
    q = quad.n_points
    ref_params = q - 1 - int(std_mean) - int(std_var)
    focal_params = (n_groups - 1) * (q - 1)
    return ref_params + focal_params


def _design_fixes_location(t: pd.DataFrame, model: Model, factor: int) -> bool:
    r"""Whether the item design fixes the location of factor ``factor`` (0-based; DESIGN.md §39.9).

    Shifting the factor by :math:`c` shifts each structured intercept row by :math:`-v_rc`,
    :math:`v_r=m_r a_j` with :math:`a_j` the item's slope on the factor (a free slope counts as 1)
    and :math:`m_r` the category multiplier (:math:`k` for the :math:`d_k` of PCM / GPCM items, 1
    otherwise). The common coefficients :math:`\boldsymbol\beta` absorb the shift only if
    :math:`\mathbf v` lies in the column space of the rows' :math:`\mathbf Q`; otherwise the design
    anchors the location like a fixed intercept. Items of other kernels (nominal, custom) make the
    answer ``False`` (conservative).
    """
    if not model.item_design:
        return False
    lookup = {name: model.item_kernel(m) for name, m in model.items}
    first = t["group"].iloc[0]
    rows = t[(t["group"] == first) & (t["item"] != LATENT_ITEM)]
    slopes = {
        (i, p): (float(v), bool(f))
        for i, p, v, f in zip(rows["item"], rows["param"], rows["value"], rows["free"], strict=True)
    }
    q_rows: list[tuple[float, ...]] = []
    shift: list[float] = []
    for item, param, values in model.item_design:
        kernel = lookup[item]
        if param not in kernel.intercept_params:
            continue
        if isinstance(kernel, GPCMKernel):
            multiplier = float(param[1:])
        elif isinstance(kernel, (DichotomousKernel, FourPLKernel, GradedKernel)):
            multiplier = 1.0
        else:
            return False
        value, free = slopes[(item, kernel.slope_params[factor])]
        q_rows.append(values)
        shift.append(multiplier * (1.0 if free else value))
    v = np.asarray(shift)
    if not np.any(v != 0.0):
        return False
    q = np.asarray(q_rows, dtype=float)
    return bool(np.linalg.matrix_rank(np.column_stack([q, v])) > np.linalg.matrix_rank(q))


def _check_identification(t: pd.DataFrame, model: Model) -> None:
    """Scale identification rules of DESIGN.md §4.5, §14.5, and §15.31 (necessary conditions)."""
    if model.is_reduced:
        lat_rows = t[t["item"] == LATENT_ITEM]
        moments = lat_rows["param"].str.startswith(("mean_", "var_"))
        if bool(lat_rows.loc[moments, "free"].any()):
            raise SpecificationError(
                "Bifactor and two-tier models do not support free latent means or variances "
                "yet; keep every mean_m and var_m fixed (DESIGN.md §17.1, §17.2)."
            )
    if model.is_multidimensional:
        _check_identification_mirt(t, model)
        return
    lookup = dict(model.items)
    groups = [g for g, _ in model.resolved_groups()]
    items = t[t["item"] != LATENT_ITEM]
    role = np.array(
        [
            "slope"
            if p in lookup[i].kernel.slope_params
            else ("intercept" if p in lookup[i].kernel.intercept_params else "other")
            for i, p in zip(items["item"], items["param"], strict=True)
        ]
    )
    if model.is_empirical_histogram:
        std_mean, std_var = eh_standardization_flags(t, model)
        lat_free: dict[tuple[str, str], bool] = {}
        for idx, g in enumerate(groups):
            if idx == 0:
                lat_free[(g, "mean")] = not std_mean
                lat_free[(g, "var")] = not std_var
            else:
                lat_free[(g, "mean")] = True
                lat_free[(g, "var")] = True
    else:
        lat_free = {
            (g, p): bool(f)
            for g, i, p, f in zip(t["group"], t["item"], t["param"], t["free"], strict=True)
            if i == LATENT_ITEM
        }

    group_code = {g: k for k, g in enumerate(groups)}
    item_group = np.array([group_code[g] for g in items["group"].tolist()], dtype=np.int64)
    item_free = items["free"].to_numpy(dtype=bool)
    item_fid = items["free_id"].to_numpy(dtype=np.int64)
    item_value = items["value"].to_numpy(dtype=float)
    for latent_param, kind, what in (("var", "slope", "scale"), ("mean", "intercept", "location")):
        in_kind = role == kind
        # Groups sharing a free parameter are linked (union-find over group codes; the classes,
        # not the visiting order, decide the result).
        parent = list(range(len(groups)))

        def find(k: int, parent: list[int] = parent) -> int:
            while parent[k] != k:
                k = parent[k]
            return k

        shared = in_kind & item_free
        pairs = np.unique(np.column_stack([item_fid[shared], item_group[shared]]), axis=0)
        same_id = pairs[1:, 0] == pairs[:-1, 0]
        for first, other in zip(
            pairs[:-1][same_id, 1].tolist(), pairs[1:][same_id, 1].tolist(), strict=True
        ):
            parent[find(other)] = find(first)
        fixed_rows = in_kind & ~item_free
        if kind == "slope":
            fixed_rows &= item_value != 0
        anchored = {find(k) for k in np.unique(item_group[fixed_rows]).tolist()}
        anchored |= {find(k) for k, g in enumerate(groups) if not lat_free[(g, latent_param)]}
        if latent_param == "mean" and _design_fixes_location(t, model, 0):
            # The design's coefficients are common to the groups, so it anchors every group.
            anchored |= {find(k) for k in range(len(groups))}
        for k, g in enumerate(groups):
            if lat_free[(g, latent_param)] and find(k) not in anchored:
                where = "" if not model.is_multigroup else f" of group {g!r}"
                fix_hint = (
                    "fix at least one slope (e.g. Rasch or PCM items)"
                    if kind == "slope"
                    else "fix at least one intercept"
                )
                raise IdentificationError(
                    f"The latent {'variance' if latent_param == 'var' else 'mean'}{where} is free "
                    f"but nothing links it to a fixed {what}. "
                    + _link_hint(
                        [h for j, h in enumerate(groups) if find(j) == find(k)],
                        n_groups=len(groups),
                        param=latent_param,
                        fix_hint=fix_hint,
                    )
                )
        if model.is_multigroup and latent_param == "mean":
            # Anchor parameters of a group: its fixed rows and its free rows whose free_id is
            # shared with another group.
            n_groups_per_id = np.bincount(pairs[:, 0], minlength=max(1, int(item_fid.max()) + 1))
            linked = shared & (n_groups_per_id[np.where(shared, item_fid, 0)] > 1)
            n_anchor = np.bincount(
                item_group[in_kind & (linked | ~item_free)], minlength=len(groups)
            )
            for k, g in enumerate(groups):
                if lat_free[(g, "mean")] and n_anchor[k] == 1:
                    warnings.warn(
                        f"The latent mean of group {g!r} is linked by a single anchor parameter; "
                        "estimates may be unstable. Consider more anchor items.",
                        FlexpyirtWarning,
                        stacklevel=4,
                    )


def _link_hint(linked: list[str], *, n_groups: int, param: str, fix_hint: str) -> str:
    """How to identify a free latent ``param`` of the groups ``linked`` by equal items."""
    if n_groups == 1:
        return f"Fix it (e.g. Normal.standard()), or {fix_hint}."
    if len(linked) == 1:
        return f"Fix it, {fix_hint}, or make items equal across groups (anchors)."
    return (
        f"Its items are equal to those of other groups, but {param} is free in all of these "
        f"groups, {linked}; an equal {param} does not fix it either. Fix it in one of them (a "
        f"reference group, e.g. Normal.standard() in with_groups()), or {fix_hint}."
    )


def _check_identification_mirt(t: pd.DataFrame, model: Model) -> None:
    """Identification checks for D > 1 (DESIGN §15.31, §15.43).

    Single group: the per-group checks below. Multiple groups: rotational checks within each
    group, and scale/location linking per factor across groups (:func:`_check_mirt_group_links`).
    """
    if not model.is_multigroup:
        _check_identification_mirt_group(t, model, check_scale=True)
        return
    for g, _ in model.resolved_groups():
        _check_identification_mirt_group(t[t["group"] == g], model, check_scale=False)
    _check_mirt_group_links(t, model)


def _check_mirt_group_links(t: pd.DataFrame, model: Model) -> None:
    """Per factor, every free ``var_m`` / ``mean_m`` must be linked to a fixed scale / location.

    For factor :math:`m`, groups are connected when they share a free slope ``a{m}`` (scale) or a
    free intercept of an item loading on :math:`m` (location) through a common ``free_id`` (anchor
    items). A component is anchored by a fixed nonzero ``a{m}`` (scale), a fixed intercept of an
    item loading on :math:`m` (location), or a group whose ``var_m`` / ``mean_m`` is fixed
    (DESIGN.md §4.5, §15.43).
    """
    groups = [g for g, _ in model.resolved_groups()]
    kernels = {name: model.item_kernel(m) for name, m in model.items}
    items_df = t[t["item"] != LATENT_ITEM]
    lat = t[t["item"] == LATENT_ITEM]
    lat_free = {
        (g, p): bool(f) for g, p, f in zip(lat["group"], lat["param"], lat["free"], strict=True)
    }
    for m, fname in enumerate(model.factor_names, start=1):
        slope = f"a{m}"
        s_rows = items_df[items_df["param"] == slope]
        active = s_rows[s_rows["free"] | (s_rows["value"] != 0.0)]
        active_pairs = set(zip(active["group"], active["item"], strict=True))
        int_mask = np.array(
            [
                (g, i) in active_pairs and p in kernels[i].intercept_params
                for g, i, p in zip(
                    items_df["group"], items_df["item"], items_df["param"], strict=True
                )
            ],
            dtype=bool,
        )
        for latent_param, rows, what in (
            (f"var_{m}", s_rows, "scale"),
            (f"mean_{m}", items_df[int_mask], "location"),
        ):
            parent = {g: g for g in groups}

            def find(g: str, parent: dict[str, str] = parent) -> str:
                while parent[g] != g:
                    g = parent[g]
                return g

            for _, shared in rows[rows["free"]].groupby("free_id"):
                gs = list(shared["group"].unique())
                for other in gs[1:]:
                    parent[find(other)] = find(gs[0])
            fixed = rows[~rows["free"]]
            if what == "scale":
                fixed = fixed[fixed["value"] != 0.0]
            anchored = {find(g) for g in fixed["group"]}
            anchored |= {find(g) for g in groups if not lat_free[(g, latent_param)]}
            for g in groups:
                if lat_free[(g, latent_param)] and find(g) not in anchored:
                    raise IdentificationError(
                        f"The latent {latent_param} of group {g!r} (factor {fname!r}) is free but "
                        f"nothing links it to a fixed {what}. "
                        + _link_hint(
                            [h for h in groups if find(h) == find(g)],
                            n_groups=len(groups),
                            param=latent_param,
                            fix_hint=f"fix a {'slope' if what == 'scale' else 'intercept'} of an "
                            f"item loading on {fname!r}",
                        )
                    )


def _check_identification_mirt_group(t: pd.DataFrame, model: Model, *, check_scale: bool) -> None:
    """Necessary scale, location, and rotational identification checks for D > 1 (DESIGN §15.31)."""
    n_factors = model.n_factors
    fnames = model.factor_names
    lookup = {name: model.item_kernel(m) for name, m in model.items}
    lat_rows = t[t["item"] == LATENT_ITEM]
    lat_free = dict(zip(lat_rows["param"], lat_rows["free"].astype(bool), strict=True))
    items_df = t[t["item"] != LATENT_ITEM]

    free_sets: list[set[str]] = []
    fixed_nonzero_sets: list[set[str]] = []
    n_fixed_slopes: list[int] = []
    fixed_vectors: list[np.ndarray] = []
    all_items = list(model.item_names)

    for m, fname in enumerate(fnames, start=1):
        slope = f"a{m}"
        s_rows = items_df[items_df["param"] == slope]
        free_items = set(s_rows.loc[s_rows["free"], "item"].tolist())
        fixed_nz = set(s_rows.loc[(~s_rows["free"]) & (s_rows["value"] != 0.0), "item"].tolist())
        active_items = free_items | fixed_nz
        if not active_items:
            raise IdentificationError(
                f"Factor {fname!r} ({slope}) has no active loadings (all slopes are fixed at 0)."
            )
        if check_scale and lat_free[f"var_{m}"] and not fixed_nz:
            raise IdentificationError(
                f"The latent variance of factor {fname!r} (var_{m}) is free, but no slope "
                f"{slope} is fixed at a nonzero value."
            )
        if check_scale and lat_free[f"mean_{m}"]:
            has_fixed_int = False
            for itm in active_items:
                ints = lookup[itm].intercept_params
                itm_ints = items_df[(items_df["item"] == itm) & (items_df["param"].isin(ints))]
                if (~itm_ints["free"]).any():
                    has_fixed_int = True
                    break
            if not has_fixed_int and not _design_fixes_location(t, model, m - 1):
                raise IdentificationError(
                    f"The latent mean of factor {fname!r} (mean_{m}) is free, but no item "
                    "loading on it has a fixed intercept."
                )
        free_sets.append(free_items)
        fixed_nonzero_sets.append(fixed_nz)
        n_fixed_slopes.append(int((~s_rows["free"]).sum()))
        fixed_vals = dict(zip(s_rows["item"], s_rows["value"].astype(float), strict=True))
        fixed_vectors.append(np.array([fixed_vals.get(it, 0.0) for it in all_items]))

    if not any(has_rotational_indeterminacy(kernel) for kernel in lookup.values()):
        return
    # Necessary confirmatory rotational identification (Bollen, 1989; Reckase, 2009):
    # each factor involved in c_m free correlations needs at least c_m fixed slopes (typically 0s),
    # and no two factors may share an identical free-loading set with no fixed nonzero slopes.
    for m, fname in enumerate(fnames, start=1):
        free_cors = sum(
            1
            for other in range(1, n_factors + 1)
            if other != m and lat_free.get(f"cor_{min(m, other)}{max(m, other)}", False)
        )
        if n_fixed_slopes[m - 1] < free_cors:
            raise IdentificationError(
                f"Factor {fname!r} (a{m}) has {free_cors} free correlation(s) but only "
                f"{n_fixed_slopes[m - 1]} fixed slope(s); confirmatory models need at least "
                f"{free_cors} fixed loading(s) per correlated factor to prevent rotational "
                "indeterminacy."
            )
    for i in range(n_factors):
        for j in range(i + 1, n_factors):
            if (
                free_sets[i] == free_sets[j]
                and not fixed_nonzero_sets[i]
                and not fixed_nonzero_sets[j]
            ):
                raise IdentificationError(
                    f"Factors {fnames[i]!r} and {fnames[j]!r} have identical free loading "
                    "patterns with no fixed nonzero slopes, which is rotationally unidentified."
                )
            # With no free slopes on either factor, proportional fixed loading vectors make the
            # loading matrix rank deficient (e.g. Rasch/PCM items loading on both factors):
            # only a combination of the two factors is identified.
            if not free_sets[i] and not free_sets[j]:
                vi, vj = fixed_vectors[i], fixed_vectors[j]
                if np.linalg.matrix_rank(np.vstack([vi, vj])) < 2:
                    raise IdentificationError(
                        f"Factors {fnames[i]!r} and {fnames[j]!r} have proportional fixed loadings "
                        "and no free loadings, so only a combination of them is identified."
                    )


# --------------------------------------------------------------------------------------------
# Problem
# --------------------------------------------------------------------------------------------


class _TestletSlots(NamedTuple):
    """Where a testlet's parameters are: its items and its dependence parameters (§40.5)."""

    items: tuple[tuple[int, int], ...]  # (family, position within the family) of each item
    delta_free_ids: tuple[int, ...]  # free_id of each group's dependence parameter, -1 if fixed


def _coupled_blocks(
    free_index: Sequence[np.ndarray],
    slot_bounds: dict[int, tuple[float, float]],
    testlets: Sequence[_TestletSlots] = (),
) -> tuple[CoupledBlock, ...]:
    """Components of items connected by ``free_id``s shared across items (DESIGN.md §16.1).

    ``free_index[f]`` is family ``f``'s ``(G, J_f, P_f)`` free-index array and ``slot_bounds``
    maps each ``free_id`` to its bounds (intersected with its prior's support). Components with a
    single item are left to the item-wise M-step.

    A testlet with a copula is one unit: its items and its dependence parameters are always
    solved together (DESIGN.md §40.5). A testlet that shares no ``free_id`` with anything else
    is left to the per-testlet M-step; otherwise its component lists it in
    ``CoupledBlock.testlets`` and its items are not among the component's members.
    """
    item_keys = [(f, jj) for f, fi in enumerate(free_index) for jj in range(fi.shape[1])]
    n_items = len(item_keys)
    node_of = {key: idx for idx, key in enumerate(item_keys)}
    parent = list(range(n_items + len(testlets)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)

    owner: dict[int, int] = {}

    def claim(fid: int, node: int) -> None:
        if fid < 0:
            return
        if fid in owner:
            union(owner[fid], node)
        else:
            owner[fid] = node

    for idx, (f, jj) in enumerate(item_keys):
        for fid in np.unique(free_index[f][:, jj, :]).tolist():
            claim(fid, idx)
    testlet_of: dict[int, int] = {}
    for c, testlet in enumerate(testlets):
        for key in testlet.items:
            testlet_of[node_of[key]] = c
            union(node_of[key], n_items + c)
        for fid in testlet.delta_free_ids:
            claim(fid, n_items + c)
    components: dict[int, list[int]] = {}
    for idx in range(len(parent)):
        components.setdefault(find(idx), []).append(idx)

    blocks: list[CoupledBlock] = []
    for nodes in components.values():
        in_component = [idx - n_items for idx in nodes if idx >= n_items]
        item_nodes = [idx for idx in nodes if idx < n_items]
        outside = [idx for idx in item_nodes if idx not in testlet_of]
        if not in_component and len(outside) < 2:
            continue
        if len(in_component) == 1 and not outside:
            continue
        slot_of: dict[int, int] = {}
        by_family: dict[int, list[int]] = {}
        for idx in item_nodes:
            f, jj = item_keys[idx]
            if idx not in testlet_of:
                by_family.setdefault(f, []).append(jj)
            for fid in free_index[f][:, jj, :].ravel().tolist():
                if fid >= 0 and fid not in slot_of:
                    slot_of[fid] = len(slot_of)
        for c in in_component:
            for fid in testlets[c].delta_free_ids:
                if fid >= 0 and fid not in slot_of:
                    slot_of[fid] = len(slot_of)
        members = []
        for f, positions in by_family.items():
            sub = free_index[f][:, positions, :]
            local = np.array([slot_of.get(int(v), -1) for v in sub.ravel()], dtype=np.int32)
            local = local.reshape(sub.shape)
            members.append(
                CoupledMember(
                    positions=jnp.asarray(positions, dtype=jnp.int32),
                    local_index=jnp.asarray(local, dtype=jnp.int32),
                    family=f,
                )
            )
        fids = list(slot_of)
        blocks.append(
            CoupledBlock(
                slot_free_index=jnp.asarray(fids, dtype=jnp.int32),
                slot_lower=jnp.asarray([slot_bounds[v][0] for v in fids], dtype=float),
                slot_upper=jnp.asarray([slot_bounds[v][1] for v in fids], dtype=float),
                members=tuple(members),
                testlets=tuple(in_component),
            )
        )
    return tuple(blocks)


@dataclass(frozen=True)
class Prepared:
    """Coerced data and the validated table."""

    y: np.ndarray
    group: np.ndarray
    group_names: tuple[str, ...]
    table: pd.DataFrame
    weights: np.ndarray | None = None
    cluster: np.ndarray | None = None
    n_clusters: int | None = None
    covariates: np.ndarray | None = None


def prepare(
    model: Model,
    data: Any,
    *,
    group: Any,
    item_names: Sequence[str] | None,
    table: pd.DataFrame | None,
    weights: Any = None,
    cluster: Any = None,
    covariates: Any = None,
    require_covariates: bool = True,
) -> Prepared:
    """Coerce data and build/validate the parameter table.

    With ``weights``, rows of weight 0 are dropped first, so they affect nothing (starting values,
    estimability checks, ``y``); the returned ``y``, ``group``, ``weights`` and ``cluster`` hold
    the remaining rows (DESIGN.md §17.4). ``cluster`` labels are coded ``0..G-1`` over the
    remaining rows, and at least two clusters are required (§17.6). ``require_covariates=False``
    lets a latent-regression model be prepared without covariates, for its parameter table only
    (§34).
    """
    y = coerce_responses(data, model, item_names=item_names)
    codes, names = coerce_groups(group, model, y.shape[0])
    w = coerce_weights(weights, y.shape[0])
    clusters = coerce_clusters(cluster, y.shape[0])
    x = (
        coerce_covariates(covariates, model, y.shape[0])
        if require_covariates or covariates is not None
        else None
    )
    cl = None if clusters is None else clusters[0]
    if w is not None:
        keep = w > 0
        y, codes, w = y[keep], codes[keep], w[keep]
        cl = None if cl is None else cl[keep]
        x = None if x is None else x[keep]
        empty = [g for k, g in enumerate(names) if not np.any(codes == k)]
        if empty:
            raise SpecificationError(f"Groups whose weights are all zero: {empty}.")
    n_clusters = None
    if cl is not None:
        _, cl_codes = np.unique(cl, return_inverse=True)
        cl = cl_codes.reshape(-1).astype(np.int32)
        n_clusters = int(cl.max()) + 1
        if n_clusters < 2:
            raise SpecificationError(
                "cluster= needs at least two clusters (among the rows with a positive weight)."
            )
    if x is not None:
        check_covariates_vary(x, model.latent_regression)
    default = build_table(model, y)
    final = validate_table(default if table is None else table, default, model, y, codes)
    if x is not None:
        check_regression_identified(
            final, x, codes, names, model.latent_regression, model.n_factors
        )
    return Prepared(
        y=y,
        group=codes,
        group_names=names,
        table=final,
        weights=w,
        cluster=cl,
        n_clusters=n_clusters,
        covariates=x,
    )


@dataclass(frozen=True)
class Compiled:
    """Compiled problem plus what the Result layer needs to map back."""

    problem: CompiledProblem
    eta0: np.ndarray
    inverse: np.ndarray
    n_patterns: int


def _bifactor_block(
    model: Model, quad: Quadrature, families: Sequence[FamilyBlock]
) -> tuple[BifactorBlock, Array, Array]:
    r"""Build the dimension reduction of a bifactor or two-tier model (DESIGN.md §17.1, §17.2).

    The first :math:`P` factors are primary (the general factor of a bifactor model) and share
    a product grid of :math:`Q_p=n^P` nodes. Block :math:`s = 0..S-1` holds the items of specific
    factor :math:`s+1`; block :math:`S` holds the items without a specific factor. Each block's
    ``(Q_p n, D)`` nodes put the primary node in columns :math:`0..P-1` and the specific node in
    column :math:`P+s` (primary index major), so the item kernels evaluate
    :math:`P_j(\boldsymbol\theta_g, \theta_t)` unchanged.

    Returns the block, the primary grid embedded in ``D`` columns (``CompiledProblem.nodes``)
    and its base log weights.
    """
    assert model.factors is not None
    n_factors = model.n_factors
    n_primary = model.n_primary
    n_specific = n_factors - n_primary
    axis = np.asarray(quad.nodes(), dtype=float)
    n_pts = axis.shape[0]
    primary = np.asarray(quad.grid(n_primary), dtype=float)  # (Q_p, P)
    n_prim = primary.shape[0]
    block_nodes = np.zeros((n_specific + 1, n_prim * n_pts, n_factors))
    block_nodes[:, :, :n_primary] = np.repeat(primary, n_pts, axis=0)
    for s_idx in range(n_specific):
        block_nodes[s_idx, :, n_primary + s_idx] = np.tile(axis, n_prim)
    block_of: dict[str, int] = {}
    for s_idx, (_, assigned) in enumerate(model.factors[n_primary:]):
        for item in assigned:
            block_of[item] = s_idx
    family_block = tuple(
        jnp.asarray(
            [block_of.get(model.items[int(j)][0], n_specific) for j in np.asarray(fam.columns)],
            dtype=jnp.int32,
        )
        for fam in families
    )
    primary_base = quad.base_log_weights(n_primary)
    embedded = np.zeros((n_prim, n_factors))
    embedded[:, :n_primary] = primary
    block = BifactorBlock(
        block_nodes=jnp.asarray(block_nodes, dtype=float),
        primary_nodes=jnp.asarray(primary, dtype=float),
        primary_base=jnp.asarray(primary_base, dtype=float),
        nodes_1d=jnp.asarray(axis, dtype=float),
        base_1d=jnp.asarray(quad.base_log_weights(1), dtype=float),
        family_block=family_block,
        n_specific=n_specific,
        n_primary=n_primary,
    )
    return (
        block,
        jnp.asarray(embedded, dtype=float),
        jnp.asarray(primary_base, dtype=float),
    )


class _FamilySlots(NamedTuple):
    """Local Newton slots of one family's items (the arrays of its :class:`FamilyBlock`)."""

    free_index: np.ndarray  # (J_f, S) index into eta, -1 for unused slots
    lower: np.ndarray  # (J_f, S)
    upper: np.ndarray  # (J_f, S)
    local_index: np.ndarray  # (G, J_f, P_f) slot of each parameter, -1 if fixed


def _testlet_slots(
    model: Model,
    lookup: Mapping[tuple[str, str, str], tuple[float, int, float, float, Prior | None]],
    family_columns: Sequence[Sequence[int]],
    slot_bounds: dict[int, tuple[float, float]],
) -> tuple[_TestletSlots, ...]:
    """Locate every testlet's items and dependence parameters (DESIGN.md §40.5).

    The bounds of the free dependence parameters are added to ``slot_bounds``.
    """
    group_names = [g for g, _ in model.resolved_groups()]
    place = {col: (f, pos) for f, cols in enumerate(family_columns) for pos, col in enumerate(cols)}
    out = []
    for (_, items_c, _), param in zip(model.copulas, model.copula_parameter_names(), strict=True):
        fids = []
        for group_name in group_names:
            _, fid, lo, hi, _ = lookup[(group_name, LATENT_ITEM, param)]
            fids.append(fid)
            if fid >= 0:
                slot_bounds.setdefault(fid, (lo, hi))
        out.append(
            _TestletSlots(
                items=tuple(place[model.item_names.index(i)] for i in items_c),
                delta_free_ids=tuple(fids),
            )
        )
    return tuple(out)


def _testlet_grid_block(model: Model, name: str, items: Sequence[str]) -> int:
    """Block of the bifactor / two-tier reduction a testlet lives on (DESIGN.md §40.3).

    The specific factor its items load on, or the block of items without a specific factor; 0
    for a model without a reduction.
    """
    if not model.is_reduced:
        return 0
    assert model.factors is not None
    n_primary = model.n_primary
    n_specific = model.n_factors - n_primary
    specific = {
        s_idx
        for s_idx, (_, assigned) in enumerate(model.factors[n_primary:])
        if set(assigned) & set(items)
    }
    # Model._check_copulas rejects a testlet with items on two specific factors.
    assert len(specific) <= 1, name
    return specific.pop() if specific else n_specific


def _copula_blocks(
    model: Model,
    patterns: np.ndarray,
    lookup: Mapping[tuple[str, str, str], tuple[float, int, float, float, Prior | None]],
    family_slots: Sequence[_FamilySlots],
    testlet_slots: Sequence[_TestletSlots],
    slot_bounds: Mapping[int, tuple[float, float]],
) -> tuple[CopulaBlock, ...]:
    """Build the :class:`CopulaBlock` of every testlet (DESIGN.md §40.4, §40.5).

    ``patterns`` are the full (padded) response patterns. A testlet's vector for the joint
    M-step is the distinct free parameters of its items followed by its dependence parameters.
    """
    if not model.has_copulas:
        return ()
    group_names = [g for g, _ in model.resolved_groups()]
    n_categories = [m.kernel.n_categories for _, m in model.items]
    blocks = []
    for (name, items_c, family), param, located in zip(
        model.copulas, model.copula_parameter_names(), testlet_slots, strict=True
    ):
        cols = [model.item_names.index(i) for i in items_c]
        slot_fid: list[int] = []
        for f, pos in located.items:
            slots = family_slots[f]
            for fid in slots.free_index[pos][slots.free_index[pos] >= 0].tolist():
                if fid not in slot_fid:
                    slot_fid.append(fid)
        for fid in located.delta_free_ids:
            # A dependence parameter equal across groups (a shared free_id) is one slot.
            if fid >= 0 and fid not in slot_fid:
                slot_fid.append(fid)
        delta_values = [lookup[(g, LATENT_ITEM, param)][0] for g in group_names]
        sizes = [n_categories[col] for col in cols]
        sub = patterns[:, cols]
        if bool((sub >= 0).all()):
            # No missing response: every cell is a sub-pattern (a shape that depends on the
            # model only).
            pattern_index = np.ravel_multi_index(tuple(sub.T), sizes)
            incidence = np.eye(math.prod(sizes))
            unique = np.stack(np.unravel_index(np.arange(math.prod(sizes)), sizes), axis=1)
        else:
            unique, pattern_index = np.unique(sub, axis=0, return_inverse=True)
            incidence = np.stack(
                [
                    functools.reduce(
                        np.multiply.outer,
                        [
                            np.ones(k) if y < 0 else np.eye(k)[y]
                            for y, k in zip(row, sizes, strict=True)
                        ],
                    ).ravel()
                    for row in unique
                ]
            )
        blocks.append(
            CopulaBlock(
                incidence=jnp.asarray(incidence, dtype=float),
                pattern_index=jnp.asarray(np.ravel(pattern_index), dtype=jnp.int32),
                sub_patterns=jnp.asarray(unique, dtype=jnp.int32),
                member_columns=jnp.asarray(cols, dtype=jnp.int32),
                fixed_delta=jnp.asarray(delta_values, dtype=float),
                delta_free_index=jnp.asarray(located.delta_free_ids, dtype=jnp.int32),
                slot_free_index=jnp.asarray(slot_fid, dtype=jnp.int32),
                slot_lower=jnp.asarray([slot_bounds[v][0] for v in slot_fid], dtype=float),
                slot_upper=jnp.asarray([slot_bounds[v][1] for v in slot_fid], dtype=float),
                member_family=tuple(f for f, _ in located.items),
                member_position=tuple(pos for _, pos in located.items),
                copula=family,
                grid_block=_testlet_grid_block(model, name, items_c),
            )
        )
    return tuple(blocks)


def _family_complete(real_patterns: np.ndarray, columns: Sequence[int]) -> bool:
    """Whether no real pattern row has a missing response to ``columns`` (DESIGN.md §4.2)."""
    return bool(np.all(real_patterns[:, list(columns)] >= 0))


def compile_problem(
    model: Model,
    y: np.ndarray,
    group: np.ndarray,
    table: pd.DataFrame,
    quad: Quadrature,
    *,
    eh_weights: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    covariates: np.ndarray | None = None,
    nodes: np.ndarray | None = None,
) -> Compiled:
    """Turn a validated table and responses into a :class:`CompiledProblem` (§5.2, §14.1–14.2).

    ``weights`` are the rows' sampling weights (already validated; §17.4); ``covariates`` the
    rows' latent-regression covariates (already validated; §34).

    ``nodes`` ``(Q, D)`` are points at which to evaluate the item kernels in place of the grid of
    ``quad``, whose limits on the number of factors then do not apply; bifactor and two-tier
    models are compiled without their reduction. Such a problem gives item probabilities only: it
    has no integration weights (DESIGN.md §24).
    """
    if model.has_latent_regression and covariates is None:
        raise SpecificationError(
            "Latent-regression models are supported by fit() and FitResult.score() only; this "
            "function does not support them yet (DESIGN.md §34)."
        )
    patterns, pat_groups, counts, inverse = compress_patterns(y, group, weights, covariates)
    n_patterns = patterns.shape[0]
    patterns, pat_groups, counts = pad_patterns(patterns, pat_groups, counts)
    pat_covariates = (
        None
        if covariates is None
        else jnp.asarray(pattern_covariates(covariates, inverse, patterns.shape[0]), dtype=float)
    )
    n_free = int(table["free_id"].max()) + 1 if table["free"].any() else 0
    eta0 = np.zeros(n_free)
    prior_kind = np.zeros(n_free, dtype=np.int32)
    prior_p1 = np.zeros(n_free, dtype=float)
    prior_p2 = np.ones(n_free, dtype=float)
    free_rows = table[table["free"]].drop_duplicates("free_id")
    free_ids = free_rows["free_id"].to_numpy(dtype=int)
    eta0[free_ids] = free_rows["value"].to_numpy(dtype=float)
    for fid_val, pri in zip(free_ids.tolist(), free_rows["prior"].tolist(), strict=True):
        k_code, p1, p2 = encode_prior(pri)
        prior_kind[fid_val] = k_code
        prior_p1[fid_val] = p1
        prior_p2[fid_val] = p2

    groups = [g for g, _ in model.resolved_groups()]
    n_groups = len(groups)
    lookup: dict[tuple[str, str, str], tuple[float, int, float, float, Prior | None]] = {
        (g, i, p): (v, fid, lo, hi, pri)
        for g, i, p, v, fid, lo, hi, pri in zip(
            table["group"],
            table["item"],
            table["param"],
            table["value"].to_numpy(dtype=float),
            table["free_id"].to_numpy(dtype=int),
            table["lower"].to_numpy(dtype=float),
            table["upper"].to_numpy(dtype=float),
            table["prior"].tolist(),
            strict=True,
        )
    }

    kernels: list[ItemKernel] = []
    members: dict[ItemKernel, list[int]] = {}
    for j, (_, item_model) in enumerate(model.items):
        k = model.item_kernel(item_model)
        if k not in members:
            kernels.append(k)
            members[k] = []
        members[k].append(j)

    # Items of a testlet with a copula are missing in the responses the families see: the
    # testlet's CopulaBlock holds them (DESIGN.md §40.4).
    family_patterns = patterns
    if model.has_copulas:
        testlet_columns = [
            model.item_names.index(i) for _, names_c, _ in model.copulas for i in names_c
        ]
        family_patterns = patterns.copy()
        family_patterns[:, testlet_columns] = -1

    families = []
    family_free_index: list[np.ndarray] = []
    family_slots: list[_FamilySlots] = []
    slot_bounds: dict[int, tuple[float, float]] = {}
    for k in kernels:
        cols = members[k]
        names = [model.items[j][0] for j in cols]
        params = list(k.param_names)
        shape = (n_groups, len(cols), len(params))
        fixed = np.zeros(shape)
        free_index = np.full(shape, -1, dtype=np.int32)
        local_index = np.full(shape, -1, dtype=np.int32)
        slots: list[list[tuple[int, float, float]]] = []
        for jj, item in enumerate(names):
            seen: dict[int, int] = {}
            item_slots: list[tuple[int, float, float]] = []
            for gg, g in enumerate(groups):
                for pp, p in enumerate(params):
                    v, fid, lo, hi, pri = lookup[(g, item, p)]
                    fixed[gg, jj, pp] = v
                    free_index[gg, jj, pp] = fid
                    if fid >= 0:
                        if fid not in seen:
                            seen[fid] = len(item_slots)
                            if pri is not None:
                                p_lo, p_hi = pri.support
                                lo = max(lo, p_lo)
                                hi = min(hi, p_hi)
                            item_slots.append((fid, lo, hi))
                            slot_bounds.setdefault(fid, (lo, hi))
                        local_index[gg, jj, pp] = seen[fid]
            slots.append(item_slots)
        n_slots = max(1, max(len(s) for s in slots))
        slot_free = np.full((len(cols), n_slots), -1, dtype=np.int32)
        slot_lo = np.full((len(cols), n_slots), -np.inf)
        slot_hi = np.full((len(cols), n_slots), np.inf)
        for jj, item_slots in enumerate(slots):
            for ss, (fid, lo, hi) in enumerate(item_slots):
                slot_free[jj, ss], slot_lo[jj, ss], slot_hi[jj, ss] = fid, lo, hi
        family_free_index.append(free_index)
        family_slots.append(_FamilySlots(slot_free, slot_lo, slot_hi, local_index))
        families.append(
            FamilyBlock(
                columns=jnp.asarray(cols, dtype=jnp.int32),
                fixed_values=jnp.asarray(fixed, dtype=float),
                free_index=jnp.asarray(free_index),
                local_index=jnp.asarray(local_index),
                slot_free_index=jnp.asarray(slot_free),
                slot_lower=jnp.asarray(slot_lo, dtype=float),
                slot_upper=jnp.asarray(slot_hi, dtype=float),
                kernel=k,
                invariant=invariant_items(local_index, fixed),
                # Real pattern rows only: padding rows are category 0 with count 0.
                complete=_family_complete(family_patterns[:n_patterns], cols),
            )
        )

    if nodes is None and quad.kind == "qmc":
        if model.is_reduced:
            raise SpecificationError(
                "Quasi-Monte Carlo quadrature is not available for bifactor and two-tier models "
                "(their E-step uses low-dimensional product grids); use Quadrature.equispaced() or "
                "Quadrature.gauss_hermite()."
            )
        if model.n_factors < 2:
            raise SpecificationError(
                "Quasi-Monte Carlo quadrature is for multidimensional models (with_factors()); "
                "use Quadrature.equispaced() or Quadrature.gauss_hermite() for one factor."
            )
        if model.n_factors > MAX_QMC_FACTORS:
            raise SpecificationError(
                f"Quasi-Monte Carlo quadrature supports up to {MAX_QMC_FACTORS} factors, "
                f"got {model.n_factors}; use Quadrature.adaptive_qmc() for more."
            )
        if model.n_factors == 6 and quad.n_points < MIN_QMC_POINTS_SIX_FACTORS:
            raise SpecificationError(
                f"Quasi-Monte Carlo quadrature with 6 factors needs at least "
                f"{MIN_QMC_POINTS_SIX_FACTORS} points, got {quad.n_points}; use "
                f"Quadrature.qmc({MIN_QMC_POINTS_SIX_FACTORS}) or Quadrature.adaptive_qmc()."
            )
    reduction = None
    if nodes is not None:
        grid = jnp.asarray(nodes, dtype=float)
        node_log_base = jnp.zeros(grid.shape[0], dtype=float)
    elif model.is_reduced:
        reduction, grid, node_log_base = _bifactor_block(model, quad, families)
    else:
        grid = jnp.asarray(quad.grid(model.n_factors), dtype=float)
        node_log_base = jnp.asarray(quad.base_log_weights(model.n_factors), dtype=float)
    resolved = model.resolved_groups()
    if model.is_empirical_histogram and quad.kind != "equispaced":
        raise SpecificationError(
            "EmpiricalHistogram needs an equispaced quadrature grid (its weights are histogram "
            "bins); Gauss-Hermite quadrature is for Normal latent distributions."
        )
    if model.is_davidian and quad.kind != "equispaced":
        raise SpecificationError(
            "DavidianCurve is validated on equispaced quadrature grids only; Gauss-Hermite "
            "quadrature is for Normal latent distributions."
        )
    if model.is_empirical_histogram:
        min_w_list: list[float] = []
        for g_name, dist in resolved:
            assert isinstance(dist, EmpiricalHistogram)
            mw = float(dist.min_weight)
            if mw * quad.n_points >= 1.0:
                raise SpecificationError(
                    f"EmpiricalHistogram min_weight ({mw}) for group {g_name!r} must satisfy "
                    f"min_weight * n_points < 1 (n_points={quad.n_points})."
                )
            min_w_list.append(mw)
        min_w_arr = jnp.asarray(min_w_list, dtype=float)
        if eh_weights is not None:
            w_arr = np.asarray(eh_weights, dtype=np.float64)
            if w_arr.shape != (n_groups, quad.n_points):
                raise SpecificationError(
                    f"eh_weights must have shape ({n_groups}, {quad.n_points}), got {w_arr.shape}."
                )
            eh_w = jnp.asarray(w_arr, dtype=float)
        else:
            base = jnp.exp(-0.5 * grid[:, 0] ** 2)
            eh_w = jnp.stack([eh_project_floor(base, min_w_arr[g]) for g in range(n_groups)])
        std_mean, std_var = eh_standardization_flags(table, model)
        if std_var and not std_mean:
            raise IdentificationError(
                "EmpiricalHistogram with fixed intercepts but no fixed nonzero slope in the "
                "reference group's linked items is not supported: the variance-only constraint is "
                "not linear in the weights (DESIGN.md §15.34). Fix at least one slope as well, or "
                "use a Normal latent distribution."
            )
        latent = LatentBlock(
            fixed_values=jnp.zeros((n_groups, 2), dtype=float),
            free_index=jnp.full((n_groups, 2), -1, dtype=jnp.int32),
            lower=jnp.full((n_groups, 2), -jnp.inf, dtype=float),
            upper=jnp.full((n_groups, 2), jnp.inf, dtype=float),
            eh_weights=eh_w,
            eh_min_weight=min_w_arr,
            is_eh=True,
            standardize_mean=std_mean,
            standardize_var=std_var,
            davidian_degree=0,
        )
    elif model.is_mixture:
        n_comp = model.mixture_components
        lat_params = mixture_param_names(n_comp)
        lat_vals = np.array(
            [[lookup[(g, LATENT_ITEM, p)][:4] for p in lat_params] for g in groups], dtype=float
        )
        latent = LatentBlock(
            fixed_values=jnp.asarray(lat_vals[:, :, 0], dtype=float),
            free_index=jnp.asarray(lat_vals[:, :, 1].astype(np.int32)),
            lower=jnp.asarray(lat_vals[:, :, 2], dtype=float),
            upper=jnp.asarray(lat_vals[:, :, 3], dtype=float),
            eh_weights=jnp.ones((n_groups, 1), dtype=float),
            eh_min_weight=jnp.zeros((n_groups,), dtype=float),
            is_eh=False,
            standardize_mean=False,
            standardize_var=False,
            davidian_degree=0,
            mixture_components=n_comp,
        )
    elif model.is_davidian:
        degree = model.davidian_degree
        lat_params = davidian_param_names(degree)
        lat_vals = np.array(
            [[lookup[(g, LATENT_ITEM, p)][:4] for p in lat_params] for g in groups], dtype=float
        )
        latent = LatentBlock(
            fixed_values=jnp.asarray(lat_vals[:, :, 0], dtype=float),
            free_index=jnp.asarray(lat_vals[:, :, 1].astype(np.int32)),
            lower=jnp.asarray(lat_vals[:, :, 2], dtype=float),
            upper=jnp.asarray(lat_vals[:, :, 3], dtype=float),
            eh_weights=jnp.ones((n_groups, 1), dtype=float),
            eh_min_weight=jnp.zeros((n_groups,), dtype=float),
            is_eh=False,
            standardize_mean=False,
            standardize_var=False,
            davidian_degree=degree,
        )
    else:
        lat_params = model.latent_parameter_names()
        lat_vals = np.array(
            [[lookup[(g, LATENT_ITEM, p)][:4] for p in lat_params] for g in groups], dtype=float
        )
        regression: dict[str, Any] = {}
        if model.has_latent_regression:
            # Distinct free latent slots, solved jointly by the M-step (DESIGN.md §34.11).
            flat = lat_vals.reshape(-1, 4)
            first_row: dict[int, int] = {}
            for row, slot in enumerate(flat[:, 1].astype(int).tolist()):
                if slot >= 0:
                    first_row.setdefault(slot, row)
            reg_slots = sorted(first_row)
            reg_rows = [first_row[slot] for slot in reg_slots]
            lat_lower = flat[reg_rows, 2]
            lat_upper = flat[reg_rows, 3]
            regression = {
                "regression_slots": jnp.asarray(reg_slots, dtype=jnp.int32),
                "regression_lower": jnp.asarray(lat_lower, dtype=float),
                "regression_upper": jnp.asarray(lat_upper, dtype=float),
            }
        latent = LatentBlock(
            fixed_values=jnp.asarray(lat_vals[:, :, 0], dtype=float),
            free_index=jnp.asarray(lat_vals[:, :, 1].astype(np.int32)),
            lower=jnp.asarray(lat_vals[:, :, 2], dtype=float),
            upper=jnp.asarray(lat_vals[:, :, 3], dtype=float),
            eh_weights=jnp.ones((n_groups, 1), dtype=float),
            eh_min_weight=jnp.zeros((n_groups,), dtype=float),
            is_eh=False,
            standardize_mean=False,
            standardize_var=False,
            davidian_degree=0,
            n_covariates=len(model.latent_regression),
            **regression,
        )
    latent = _with_shared_groups(latent)
    priors_block = PriorBlock(
        kind=jnp.asarray(prior_kind, dtype=jnp.int32),
        param1=jnp.asarray(prior_p1, dtype=float),
        param2=jnp.asarray(prior_p2, dtype=float),
    )
    blocks = (
        build_group_blocks(pat_groups[:n_patterns], n_groups, patterns.shape[0])
        if n_groups >= GROUP_BLOCK_MIN_GROUPS
        and reduction is None
        and pat_covariates is None
        # Testlets with a copula take the flat multiple-group path (DESIGN.md §40.4).
        and not model.has_copulas
        else None
    )
    testlet_slots = _testlet_slots(model, lookup, [members[k] for k in kernels], slot_bounds)
    coupled = _coupled_blocks(family_free_index, slot_bounds, testlet_slots)
    copulas = _copula_blocks(model, patterns, lookup, family_slots, testlet_slots, slot_bounds)
    problem = CompiledProblem(
        y=jnp.asarray(family_patterns, dtype=jnp.int32),
        counts=jnp.asarray(counts, dtype=float),
        group=jnp.asarray(pat_groups, dtype=jnp.int32),
        nodes=grid,
        node_log_base=node_log_base,
        families=tuple(families),
        latent=latent,
        priors=priors_block,
        n_groups=n_groups,
        coupled=coupled,
        reduction=reduction,
        blocks=blocks,
        covariates=pat_covariates,
        copulas=copulas,
    )
    if model.is_reduced and bool(
        np.any(np.asarray(latent.free_index)[:, : 2 * model.n_factors] >= 0)
    ):
        raise SpecificationError(
            "Bifactor and two-tier models do not support free latent means or variances yet; "
            "keep every mean_m and var_m fixed (DESIGN.md §17.1, §17.2)."
        )
    return Compiled(problem=problem, eta0=eta0, inverse=inverse, n_patterns=n_patterns)
