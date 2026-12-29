"""Core layer: pure JAX functions on pytrees (DESIGN.md §2 ③, §4).

Nothing here knows about names, strings or DataFrames. All shapes are static; variable-length
data is padded and masked (zero-count pattern rows, ``-1`` free indices).

Notation (DESIGN.md §3): ``P`` patterns, ``J`` items, ``Q`` nodes, ``G`` groups, ``K`` categories,
``eta`` the free-parameter vector on the natural scale.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from flexpyirt._copula import cell_probabilities
from flexpyirt._newton import _to_natural, _to_unconstrained, _transform_kind, newton_ascent
from flexpyirt.copulas import Copula
from flexpyirt.items import (
    DichotomousKernel,
    FourPLKernel,
    GPCMKernel,
    ItemKernel,
    _linear_predictor,
)
from flexpyirt.latent import (
    davidian_log_weights,
    eh_constrained_weights,
    eh_project_floor,
    mixture_log_weights,
    mvn_log_weights,
)
from flexpyirt.priors import PRIOR_NONE, eval_log_prior

__all__ = [
    "BifactorBlock",
    "CompiledProblem",
    "CoupledBlock",
    "CoupledMember",
    "EMResult",
    "FamilyBlock",
    "GroupBlocks",
    "LatentBlock",
    "PriorBlock",
    "anderson",
    "eap",
    "em",
    "information_hessian",
    "information_oakes",
    "log_posterior",
    "log_prior",
    "marginal_loglik",
    "squarem",
]


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class FamilyBlock:
    """Items sharing one kernel, for all groups (DESIGN.md §5.2, §14.1–14.2).

    Attributes
    ----------
    columns : (J_f,) int
        Column of each item in the response matrix.
    fixed_values : (G, J_f, P_f) float
        Values of fixed parameters (and starting values of free ones).
    free_index : (G, J_f, P_f) int
        Index into ``eta``, or ``-1`` if fixed.
    local_index : (G, J_f, P_f) int
        Slot in the item's local vector ``u_j`` (length ``S``), or ``-1`` if fixed. Parameters
        equal across groups share a slot.
    slot_free_index : (J_f, S) int
        Index into ``eta`` of each local slot, or ``-1`` for unused (padding) slots.
    slot_lower, slot_upper : (J_f, S) float
        Bounds of each local slot.
    kernel : ItemKernel
        Static log-probability kernel.
    invariant : tuple[bool, ...]
        Static flag per item: its parameters are the same in every group (free parameters in the
        same local slots, fixed ones at the same values), so its expected counts can be summed
        over groups before its M-step and Oakes' own Hessian (DESIGN.md §26.9). Empty means no
        item is pooled (one group, or a block built without the flag).
    complete : bool
        Static: ``True`` only if no real (nonzero-count) pattern row has a missing response to
        an item of the family. The E-step then drops category 0 from the pattern contraction
        (DESIGN.md §4.2), and :func:`information_oakes` drops the category-0 indicator columns
        (§15.20). ``False`` is always safe; code that replaces ``y`` after compilation resets it
        with :func:`with_responses`.
    """

    columns: Array
    fixed_values: Array
    free_index: Array
    local_index: Array
    slot_free_index: Array
    slot_lower: Array
    slot_upper: Array
    kernel: ItemKernel = field(metadata={"static": True})
    invariant: tuple[bool, ...] = field(default=(), metadata={"static": True})
    complete: bool = field(default=False, metadata={"static": True})


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class LatentBlock:
    r"""Latent distribution of each group: multivariate normal or ``EmpiricalHistogram``.

    ``Normal`` parameter order matches :func:`~flexpyirt.latent.latent_param_names`:
    ``(mean, var)`` for ``D = 1`` (length 2) and ``(mean_1..D, var_1..D, cor_ij...)`` for
    ``D in {2, 3}`` (length 5 or 9). EH is unidimensional only (DESIGN.md §4.4, §5.2).

    Attributes
    ----------
    fixed_values, free_index, lower, upper : (G, L_D)
        ``Normal`` parameters (all ``free_index == -1`` for EH).
    eh_weights : (G, Q) float
        Empirical histogram weights per group (dummy ``(G, 1)`` for ``Normal``).
    eh_min_weight : (G,) float
        Strict positive floor per group for EH (dummy ``(G,)`` for ``Normal``).
    is_eh : bool
        Static flag distinguishing ``EmpiricalHistogram`` from ``Normal``.
    standardize_mean, standardize_var : bool
        Static flags selecting the reference-group moment constraints (DESIGN §4.4, §15.34).
    davidian_degree : int
        Static polynomial degree for :class:`~flexpyirt.DavidianCurve` (``0`` for Normal / EH).
    mixture_components : int
        Static number of components for :class:`~flexpyirt.NormalMixture` (``0`` otherwise);
        the parameters then follow :func:`~flexpyirt.latent.mixture_param_names`.
    n_covariates : int
        Static number of latent-regression coefficients :math:`C` (``0`` without a latent
        regression). With :math:`C>0` the ``Normal`` parameters of a group are
        ``(mean, var, beta_1..C)``: the intercept, the residual variance and the coefficients of
        :math:`\theta_i\sim N(\mu+\mathbf x_i^\top\boldsymbol\beta,\sigma^2)` (DESIGN.md §34).
    regression_slots : (S,) int32 or None
        Distinct positions in ``eta`` of the free latent parameters of a latent regression (every
        group's ``mean``, ``var`` and ``beta_*``, shared slots once), which the latent M-step
        solves jointly (§34.11); ``None`` without a latent regression.
    regression_lower, regression_upper : (S,) float or None
        Bounds of those slots.
    shared_groups : (K,) int32 or None
        Groups with a free latent parameter whose ``free_id`` another group also has; ``None``
        when no latent parameter is shared (and with a latent regression). The latent M-step
        solves these groups jointly (DESIGN.md §4.4).
    shared_slots : (S,) int32 or None
        Distinct positions in ``eta`` of all free latent parameters of ``shared_groups``.
    shared_lower, shared_upper : (S,) float or None
        Bounds of those slots.
    """

    fixed_values: Array
    free_index: Array
    lower: Array
    upper: Array
    eh_weights: Array
    eh_min_weight: Array
    is_eh: bool = field(default=False, metadata={"static": True})
    standardize_mean: bool = field(default=False, metadata={"static": True})
    standardize_var: bool = field(default=False, metadata={"static": True})
    davidian_degree: int = field(default=0, metadata={"static": True})
    mixture_components: int = field(default=0, metadata={"static": True})
    n_covariates: int = field(default=0, metadata={"static": True})
    regression_slots: Array | None = None
    regression_lower: Array | None = None
    regression_upper: Array | None = None
    shared_groups: Array | None = None
    shared_slots: Array | None = None
    shared_lower: Array | None = None
    shared_upper: Array | None = None


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PriorBlock:
    """Branch-free prior specification per free parameter ``eta`` (DESIGN.md §4.7).

    Attributes
    ----------
    kind : (n_free,) int32
        ``0`` none, ``1`` NormalPrior, ``2`` LogNormalPrior, ``3`` BetaPrior,
        ``4`` LogitNormalPrior, ``5`` LogitNormalPrior with ``mode_scale="logit"``,
        ``6`` InverseWishartPrior (a latent variance).
    param1, param2 : (n_free,) float64
        Distribution parameters (unused entries hold ``0.0`` and ``1.0``).
    """

    kind: Array
    param1: Array
    param2: Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class CoupledMember:
    """Items of one family inside a :class:`CoupledBlock` (DESIGN.md §16.1).

    Attributes
    ----------
    positions : (n,) int
        Positions of the member items within the family (indices into ``J_f``).
    local_index : (G, n, P_f) int
        Slot of each parameter in the component's vector ``u_c``, or ``-1`` if fixed.
    family : int
        Static index of the family in ``CompiledProblem.families``.
    """

    positions: Array
    local_index: Array
    family: int = field(metadata={"static": True})


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class CoupledBlock:
    """Items connected by equality constraints across items, solved jointly (DESIGN.md §16.1).

    Attributes
    ----------
    slot_free_index : (S,) int
        Index into ``eta`` of each slot of the component's vector ``u_c`` (all free).
    slot_lower, slot_upper : (S,) float
        Bounds of each slot (intersected with the prior's support).
    members : tuple[CoupledMember, ...]
        One entry per family with items in the component; the items of testlets are not listed
        here.
    testlets : tuple of int
        Static indices into ``CompiledProblem.copulas`` of the testlets in the component: those
        sharing a ``free_id`` with another testlet or with an item outside them (DESIGN.md
        §40.5). Their items' free parameters and dependence parameters are slots of ``u_c``.
    """

    slot_free_index: Array
    slot_lower: Array
    slot_upper: Array
    members: tuple[CoupledMember, ...]
    testlets: tuple[int, ...] = field(default=(), metadata={"static": True})


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class BifactorBlock:
    r"""Dimension reduction of a bifactor or two-tier model (DESIGN.md §17.1, §17.2).

    The first ``P`` factors are primary (``P = 1``, the general factor, for a bifactor model;
    Gibbons & Hedeker, 1992; Cai, 2010) and are integrated on their product grid of
    :math:`Q_p = n^P` nodes. Block :math:`b = 0..S-1` holds the items of specific factor
    :math:`b+1`; block :math:`S` holds the items without a specific factor, integrated with
    uniform "specific" weights (their log-probabilities do not depend on the specific node, so
    the inner sum is exact).

    Attributes
    ----------
    block_nodes : (B, Q_p n, D) float
        Nodes of each block (``B = S + 1``): columns ``0..P-1`` the primary node, column
        ``P + b`` the specific node, other columns 0; the primary index is major.
    primary_nodes : (Q_p, P) float
        Product grid of the primary factors.
    primary_base : (Q_p,) float
        Fixed log base weights of the primary nodes (§15.44).
    nodes_1d, base_1d : (n,) float
        One-dimensional nodes and their fixed log base weights (§15.44).
    family_block : tuple of (J_f,) int
        Block of each item, per family.
    n_specific : int
        Static number of specific factors ``S``.
    n_primary : int
        Static number of primary factors ``P``.
    """

    block_nodes: Array
    primary_nodes: Array
    primary_base: Array
    nodes_1d: Array
    base_1d: Array
    family_block: tuple[Array, ...]
    n_specific: int = field(metadata={"static": True})
    n_primary: int = field(default=1, metadata={"static": True})


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class CopulaBlock:
    r"""A testlet with residual dependence, treated as one pseudo-item (DESIGN.md §40.4).

    The cells of the pseudo-item are the :math:`\prod_jK_j` joint responses of its ``m`` items
    (the first item is the major axis). Its "categories" are the ``U`` distinct sub-patterns
    of the data, which may have missing responses: a sub-pattern is the set of cells it is
    compatible with.

    Attributes
    ----------
    incidence : (U, cells) float
        1 where a cell is compatible with a sub-pattern (every category of a missing item).
    pattern_index : (P,) int
        Sub-pattern of each response pattern.
    sub_patterns : (U, m) int
        Responses of the ``m`` items in each sub-pattern, missing as ``-1``.
    member_columns : (m,) int
        Column of each item in the response matrix.
    fixed_delta : (G,) float
        Value of each group's dependence parameter if fixed (and its starting value otherwise).
    delta_free_index : (G,) int
        Index into ``eta`` of each group's dependence parameter, or ``-1`` if fixed.
    slot_free_index : (S,) int
        Index into ``eta`` of each slot of the testlet's vector ``u_c``: the distinct free
        parameters of its items in every group, then the free dependence parameters.
        Parameters equal across groups or across the testlet's items share a slot.
    slot_lower, slot_upper : (S,) float
        Bounds of each slot.
    member_family, member_position : tuple of int
        Static family of each item and its position within the family.
    copula : Copula
        Static copula family.
    grid_block : int
        Static block of the bifactor / two-tier reduction whose grid the testlet lives on
        (DESIGN.md §40.3): the specific factor of its items, or the block of items without a
        specific factor. 0 without a reduction.
    """

    incidence: Array
    pattern_index: Array
    sub_patterns: Array
    member_columns: Array
    fixed_delta: Array
    delta_free_index: Array
    slot_free_index: Array
    slot_lower: Array
    slot_upper: Array
    member_family: tuple[int, ...] = field(metadata={"static": True})
    member_position: tuple[int, ...] = field(metadata={"static": True})
    copula: Copula = field(metadata={"static": True})
    grid_block: int = field(default=0, metadata={"static": True})


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class GroupBlocks:
    """Group-blocked view of the pattern rows for many groups (DESIGN.md §26).

    Each group's pattern rows are split into blocks of a common size ``B``, ordered group-major.
    The flat pattern arrays of :class:`CompiledProblem` are unchanged; this is an index into
    them, built by ``compile_problem`` only.

    Attributes
    ----------
    rows : (N_B, B) int
        Row of each block slot in the flat pattern arrays; padding slots hold the sentinel ``P``
        (a zero-count, all-missing row appended at run time).
    group : (N_B,) int
        Group of each block (0 for empty padding blocks).
    last : (N_B,) bool
        Whether the block is the last one of its group (``False`` for padding blocks).
    """

    rows: Array
    group: Array
    last: Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class CompiledProblem:
    r"""Everything the Core needs (DESIGN.md §5.2).

    Attributes
    ----------
    y : (P, J) int
        Unique response patterns, missing as ``-1``; padding rows have count 0.
    counts : (P,) float
        Pattern frequencies.
    group : (P,) int
        Group of each pattern.
    nodes : (Q, D) float
        Product quadrature nodes (``D in {1, 2, 3}``).
    node_log_base : (Q,) float
        Fixed log base weight of each node, added inside the normalization of the latent weights:
        0 for equispaced grids, :math:`\\log w^{GH}_q + \tfrac12\\|\theta_q\\|^2` for
        Gauss–Hermite (DESIGN.md §15.44).
    families : tuple[FamilyBlock, ...]
    latent : LatentBlock
    priors : PriorBlock
        Prior specification per free parameter (counted once per ``free_id``).
    n_groups : int
        Static number of groups.
    coupled : tuple[CoupledBlock, ...]
        Components of items connected by equality constraints across items (DESIGN.md §16.1);
        empty when every ``free_id`` stays within one item.
    reduction : BifactorBlock or None
        Bifactor / two-tier dimension reduction (DESIGN.md §17.1, §17.2). When set, ``nodes``
        is the primary grid embedded in ``D`` columns, item expected counts live on each item's
        block grid ``(Q_p n)``, and ``ExpectedCounts.n`` has shape ``(G, Q_p + B n)`` (primary
        marginal, then each block's specific marginal, flattened).
    blocks : GroupBlocks or None
        Group-blocked pattern index (DESIGN.md §26); set for non-reduced models with two or
        more groups, ``None`` otherwise (the flat path).
    covariates : (P, C) float or None
        Latent-regression covariates of each pattern (DESIGN.md §34); ``None`` without a latent
        regression. Patterns are then unique (group, response pattern, covariate row)
        combinations, every pattern has its own normal prior, and ``ExpectedCounts.n`` has shape
        ``(P, Q)`` (the weighted posterior :math:`c_ph_{pq}` of each pattern).
    copulas : tuple[CopulaBlock, ...]
        Testlets with residual dependence (DESIGN.md §40.4); empty without one. Their items'
        columns of ``y`` are all missing (``-1``), so the families contribute nothing for them;
        the responses are in each block's ``pattern_index``.
    e_step_dtype : str or None
        Static dtype name (``"bfloat16"`` or ``"float16"``) of the pattern × item × node
        products of the E-step (:func:`_item_part` and the expected counts of
        :func:`_e_step_details`), accumulated in the problem's own float dtype
        (``BAEM(e_step_dtype=...)``, DESIGN.md §44); ``None`` (default) computes them in that
        dtype.
    moments : bool
        Static: the E-step returns ``ExpectedCounts.m`` instead of the expected-count table for
        the item families linear in the node (DESIGN.md §4.2). Set by :func:`with_moments` on the
        copy that ``fit()`` passes to the EM loop; code that reads the table (Oakes'
        information, item fit, DIF, projection) gets the problem without it.
    """

    y: Array
    counts: Array
    group: Array
    nodes: Array
    families: tuple[FamilyBlock, ...]
    latent: LatentBlock
    priors: PriorBlock
    node_log_base: Array
    n_groups: int = field(metadata={"static": True})
    coupled: tuple[CoupledBlock, ...] = ()
    reduction: BifactorBlock | None = None
    blocks: GroupBlocks | None = None
    covariates: Array | None = None
    copulas: tuple[CopulaBlock, ...] = ()
    e_step_dtype: str | None = field(default=None, metadata={"static": True})
    moments: bool = field(default=False, metadata={"static": True})


def _contract(subscripts: str, prob: CompiledProblem, *operands: Array) -> Array:
    r"""``jnp.einsum`` of E-step operands, in ``prob.e_step_dtype`` when it is set (§44).

    The operands are rounded to the 16-bit dtype and the products are accumulated in the dtype of
    the operands (``preferred_element_type``), so the sums over items or patterns keep the
    precision of the fit. ``float16`` overflows above 65504: an operand whose largest magnitude
    :math:`m` exceeds :math:`2^{10}` (for example a pattern count) is divided by
    :math:`s=m/2^{10}` before the rounding and the result multiplied by :math:`s` (``bfloat16``
    has the range of ``float32``). Without ``e_step_dtype`` this is a plain ``einsum``.
    """
    if prob.e_step_dtype is None:
        return jnp.einsum(subscripts, *operands)
    out_dtype = jnp.result_type(*operands)
    low = jnp.dtype(prob.e_step_dtype)
    scale = jnp.ones((), dtype=out_dtype)
    rounded = []
    for op in operands:
        if low == jnp.float16:
            peak = jax.lax.stop_gradient(jnp.max(jnp.abs(op), initial=0.0))
            factor = jnp.maximum(peak / 1024.0, 1.0).astype(out_dtype)
            op = op / factor
            scale = scale * factor
        rounded.append(op.astype(low))
    out: Array = jnp.einsum(subscripts, *rounded, preferred_element_type=out_dtype) * scale
    return out


def cast_floats(prob: CompiledProblem, dtype: Any) -> CompiledProblem:
    """Return ``prob`` with every floating-point leaf cast to ``dtype`` (DESIGN.md §29).

    Integer leaves (patterns, indices, groups) and static fields are unchanged. Used to build
    the ``float32`` copy of a problem for the warmup stage of ``BAEM(warmup_dtype=...)``.
    """

    def cast(leaf: Any) -> Any:
        arr = jnp.asarray(leaf)
        return arr.astype(dtype) if jnp.issubdtype(arr.dtype, jnp.floating) else leaf

    out: CompiledProblem = jax.tree_util.tree_map(cast, prob)
    return out


def _expand(eta: Array, fixed: Array, free_index: Array) -> Array:
    """Return ``eta[free_index]`` where free and ``fixed`` elsewhere (DESIGN.md §13.2)."""
    if eta.shape[0] == 0:  # static: nothing is free
        return fixed
    return jnp.where(free_index >= 0, eta[jnp.maximum(free_index, 0)], fixed)


def _scatter(eta: Array, values: Array, free_index: Array) -> Array:
    """Write ``values`` of free slots back into ``eta`` (fixed slots are dropped)."""
    idx = jnp.where(free_index >= 0, free_index, eta.shape[0])
    return eta.at[idx.ravel()].set(values.ravel(), mode="drop")


def _family_nodes(prob: CompiledProblem, f: int) -> tuple[Array, int | None]:
    """Nodes of family ``f``'s items and their ``vmap`` axis over items.

    The shared ``(Q, D)`` grid (axis ``None``), or each item's bifactor block grid
    ``(J_f, n^2, D)`` (axis 0; DESIGN.md §17.1).
    """
    if prob.reduction is None:
        return prob.nodes, None
    return prob.reduction.block_nodes[prob.reduction.family_block[f]], 0


def _item_log_probs(prob: CompiledProblem, eta: Array) -> list[Array]:
    """Per family, ``(G, J_f, Q, K_f)`` log-probabilities on each item's nodes."""
    out = []
    for f, fam in enumerate(prob.families):
        xi = _expand(eta, fam.fixed_values, fam.free_index)  # (G, J_f, P_f)
        nodes, axis = _family_nodes(prob, f)

        def per_item(p: Array, x: Array, k: ItemKernel = fam.kernel) -> Array:
            return k.log_prob(x, p)

        per_group = jax.vmap(per_item, in_axes=(0, axis))
        out.append(jax.vmap(per_group, in_axes=(0, None))(xi, nodes))
    return out


def _one_hots(prob: CompiledProblem) -> list[Array]:
    """Per family, ``(P, J_f, K_f)`` one-hot responses; a missing response is an all-zero row."""
    return [
        jax.nn.one_hot(prob.y[:, fam.columns], fam.kernel.n_categories, dtype=prob.nodes.dtype)
        for fam in prob.families
    ]


def with_responses(prob: CompiledProblem, **changes: Any) -> CompiledProblem:
    """Return ``prob`` with response arrays replaced (``y``, ``group``, ``counts``, ``blocks``).

    Every family's static ``complete`` flag is reset to ``False``; with no ``changes`` this gives
    the same problem in its general (not complete) form.

    The ``complete`` flags were computed from the compiled responses; new responses may have
    missing values, so the E-step and Oakes' cross term fall back to the full one-hot form
    (DESIGN.md §4.2, §15.20). Use this instead of ``replace(prob, y=...)``.
    """
    families = tuple(replace(fam, complete=False) for fam in prob.families)
    return replace(prob, families=families, **changes)


def take_patterns(prob: CompiledProblem, index: Array, counts: Array) -> CompiledProblem:
    """Return ``prob`` with its pattern rows gathered at ``index`` and the given ``counts``.

    Row ``r`` of the result is pattern ``index[r]`` of ``prob`` (its responses, group and, for
    testlets with a copula, its sub-patterns; DESIGN.md §40.5) with count ``counts[r]``. A
    pattern may be repeated, e.g. once per cluster for the cluster-robust sandwich (§17.6). The
    group blocks are dropped and the ``complete`` flags reset, as in :func:`with_responses`.
    """
    copulas = tuple(
        replace(block, pattern_index=block.pattern_index[index]) for block in prob.copulas
    )
    covariates = None if prob.covariates is None else prob.covariates[index]
    return with_responses(
        prob,
        y=prob.y[index],
        group=prob.group[index],
        counts=counts,
        blocks=None,
        copulas=copulas,
        covariates=covariates,
    )


def _encode(fam: FamilyBlock, y_f: Array, dtype: Any) -> Array:
    r"""Responses of one family as the E-step's contraction operand (DESIGN.md §4.2).

    The one-hot :math:`\mathbf 1[y_{pj}=k]`, ``(..., J_f, K_f)``; for a complete family the
    categories :math:`k\ge 1` only, ``(..., J_f, K_f - 1)`` (category 0 is implied).
    """
    oh = jax.nn.one_hot(y_f, fam.kernel.n_categories, dtype=dtype)
    return oh[..., 1:] if fam.complete else oh


LOG_PROB_FLOOR = -1e4
r"""Floor of the E-step's item log-probabilities (issue #193, DESIGN.md §4.2).

The complete-family split adds :math:`\sum_j\log P_{j0}` and :math:`\log P_{jk}-\log P_{j0}`;
at extreme parameters both reach :math:`\pm10^{26}` and cancel catastrophically in float64. With
:math:`\log P` clamped at :math:`-10^4` the terms stay below :math:`10^4` in magnitude (rounding
error about :math:`J\cdot10^4\varepsilon`). A probability below :math:`e^{-10^4}` is 0 in float64
anyway, so ordinary models are unchanged."""

RANK_D_MAX_LOGIT = 1e3
r"""Largest :math:`|\mathbf a_j^\top\boldsymbol\theta_q+d_{jk}|` on the grid for the rank-``D``
split (issue #193). Beyond it the family takes the general split with the floored
log-probabilities; within it :math:`\log P\ge-10^3-\log K>` :data:`LOG_PROB_FLOOR`, so the
floor is inactive and both splits are the same function."""


class _ItemTables(NamedTuple):
    r"""Item tables of the pattern contraction at one ``eta`` (DESIGN.md §4.2).

    ``log_probs``: per family, ``(G, J_f, Q, K_f)`` :math:`\log P_{gjqk}` floored at
    :data:`LOG_PROB_FLOOR`; ``offset``: ``(G, Q)`` :math:`\sum_j\log P_{gj0q}` over the items of
    complete families; ``coefficients``: per family, ``(G, J_f, K_f - 1, D + 1)`` coefficients of
    the rank-``D`` split, or ``None``; ``rank_d_ok``: per rank-``D`` family, whether every
    linear predictor on the grid is within :data:`RANK_D_MAX_LOGIT` (a scalar bool), else ``None``.
    """

    log_probs: list[Array]
    offset: Array
    coefficients: list[Array | None]
    rank_d_ok: list[Array | None]


_RANK_D_KERNELS: tuple[type, ...] = (DichotomousKernel, GPCMKernel)
"""Kernels whose category contrasts are linear in the node (DESIGN.md §4.2)."""


def _is_rank_d(prob: CompiledProblem, fam: FamilyBlock) -> bool:
    """Whether family ``fam`` uses the rank-``D`` split (static; exact built-in types only)."""
    return (
        fam.complete
        and prob.reduction is None
        and type(fam.kernel) in _RANK_D_KERNELS
        and fam.kernel.n_factors == prob.nodes.shape[1]
    )


def _rank_d_coefficients(fam: FamilyBlock, xi: Array) -> Array:
    r"""``(..., J_f, K_f - 1, D + 1)`` coefficients :math:`(k\,\mathbf a_j, d_{jk})`.

    For the 2PL (Birnbaum, 1968) and the GPCM (Muraki, 1992) in slope–intercept form,

    .. math::
        \log P_{jk}(\boldsymbol\theta)-\log P_{j0}(\boldsymbol\theta)
        =k\,\mathbf a_j^\top\boldsymbol\theta+d_{jk},\qquad k=1..K-1

    (for the 2PL :math:`\log\sigma(z)-\log\sigma(-z)=z`), so the contrast is the coefficients
    times :math:`(\boldsymbol\theta_q, 1)`. ``xi`` is ``(..., J_f, P_f)`` with the slopes first.
    """
    n_factors = fam.kernel.n_factors
    k = jnp.arange(1, fam.kernel.n_categories, dtype=xi.dtype)
    slopes = k[:, None] * xi[..., None, :n_factors]
    return jnp.concatenate([slopes, xi[..., n_factors:, None]], axis=-1)


def _uses_moments(prob: CompiledProblem, fam: FamilyBlock) -> bool:
    """Whether the E-step gives the moments of ``fam`` instead of its expected counts (static).

    The rank-``D`` families of a problem with ``moments`` set (:func:`with_moments`; §4.2).
    """
    return prob.moments and _is_rank_d(prob, fam)


MOMENT_MIN_CONTRASTS = 5
r"""Fewest category contrasts :math:`\sum_j(K_j-1)` per factor for :func:`with_moments` (§4.2).

The moments replace a product over the contrasts by one over the :math:`D+1` moments, which does
not pay with very few items per factor."""

MOMENT_MAX_LOGIT = 1e2
r"""Bound on the adjacent-category logits
:math:`|\mathbf a_j^\top\boldsymbol\theta_q+d_{jk}-d_{j,k-1}|` up to which a fit from moments is
accepted (DESIGN.md §4.2). The M-step gradient from moments is a difference of sums over all
persons, so it is known to about :math:`\varepsilon N`; for a much steeper item the information
about the slope falls below that and its Newton step is round-off."""


def with_moments(prob: CompiledProblem) -> CompiledProblem | None:
    """Return ``prob`` with ``moments`` set if EM should run from moments, else ``None`` (§4.2).

    The rule is static: one group (the blocked E-step of several groups gains nothing from it),
    ``float64`` (the objective from moments is a difference of large terms), no 16-bit E-step,
    and at least :data:`MOMENT_MIN_CONTRASTS` category contrasts per factor in the complete
    families linear in the node.
    """
    if prob.n_groups > 1 or prob.nodes.dtype != jnp.float64 or prob.e_step_dtype is not None:
        return None
    n_contrasts = sum(
        fam.columns.shape[0] * (fam.kernel.n_categories - 1)
        for fam in prob.families
        if _is_rank_d(prob, fam)
    )
    if n_contrasts < MOMENT_MIN_CONTRASTS * _n_factors(prob):
        return None
    return replace(prob, moments=True)


def moments_reliable(prob: CompiledProblem, eta: Array) -> bool:
    """Whether every moment family is within :data:`MOMENT_MAX_LOGIT` on the grid at ``eta``.

    Runs on the host once per fit (NumPy, nothing to compile).
    """
    values = np.asarray(eta)
    if not np.all(np.isfinite(values)):
        return False
    design = np.abs(np.asarray(prob.nodes))
    for fam in prob.families:
        if not _uses_moments(prob, fam):
            continue
        n_factors = fam.kernel.n_factors
        index, xi = np.asarray(fam.free_index), np.asarray(fam.fixed_values)
        if values.size:
            xi = np.where(index >= 0, values[np.maximum(index, 0)], xi)
        # |a'theta_q + d_k - d_{k-1}| <= max_q sum_m |a_m theta_qm| + max_k |d_k - d_{k-1}|
        slopes = np.abs(xi[..., :n_factors]).reshape(-1, n_factors)
        reach = max((float((design @ a).max()) for a in np.unique(slopes, axis=0)), default=0.0)
        steps = np.diff(xi[..., n_factors:], axis=-1, prepend=0.0)
        if reach + float(np.abs(steps).max()) > MOMENT_MAX_LOGIT:
            return False
    return True


def _design(nodes: Array) -> Array:
    r"""``(Q, D + 1)`` rows :math:`(\boldsymbol\theta_q, 1)`."""
    return jnp.concatenate([nodes, jnp.ones((nodes.shape[0], 1), dtype=nodes.dtype)], axis=1)


def _item_tables(prob: CompiledProblem, eta: Array) -> _ItemTables:
    """Evaluate the :class:`_ItemTables` of every family at ``eta``."""
    log_probs = [jnp.maximum(lp, LOG_PROB_FLOOR) for lp in _item_log_probs(prob, eta)]
    offset = jnp.zeros((prob.n_groups, prob.nodes.shape[0]), dtype=prob.nodes.dtype)
    coefficients: list[Array | None] = []
    rank_d_ok: list[Array | None] = []
    for fam, logp in zip(prob.families, log_probs, strict=True):
        if fam.complete:
            offset = offset + jnp.sum(logp[..., 0], axis=1)
        if _is_rank_d(prob, fam):
            xi = _expand(eta, fam.fixed_values, fam.free_index)
            coef = _rank_d_coefficients(fam, xi)
            n_factors = fam.kernel.n_factors
            logits = coef[..., :n_factors] @ prob.nodes.T + coef[..., n_factors:]
            coefficients.append(coef)
            rank_d_ok.append(jnp.all(jnp.abs(logits) <= RANK_D_MAX_LOGIT))
        else:
            coefficients.append(None)
            rank_d_ok.append(None)
    return _ItemTables(log_probs, offset, coefficients, rank_d_ok)


def _item_part(
    prob: CompiledProblem, tables: _ItemTables, y: Array, g: Array | None
) -> tuple[Array, list[Array]]:
    r"""Item part of the log joint of response rows ``y`` and their per-family encodings.

    ``(P, G, Q)`` under every group when ``g`` is ``None``, else ``(P, Q)`` under group ``g``:

    .. math::
        \sum_j\log P_{jy_{pj}}(\theta_q)
        =\sum_{j\in\text{complete}}\log P_{j0}(\theta_q)+\sum_j\sum_k e_{pjk}\,C_{jkq}

    with :math:`e` the encoding of :func:`_encode` and :math:`C` the log-probabilities of an
    incomplete family or the contrasts :math:`\log P_{jk}-\log P_{j0}` (:math:`k\ge1`) of a
    complete one, which every item observes (DESIGN.md §4.2). For a rank-``D`` family
    (:func:`_rank_d_coefficients` :math:`B`),
    :math:`\sum_{jk}e_{pjk}C_{jkq}=\sum_{jk}e_{pjk}B_{jk}(\boldsymbol\theta_q,1)^\top`
    costs :math:`O(J_fK_fD)` per pattern plus an :math:`O(DQ)` product. A rank-``D`` family whose
    linear predictors exceed :data:`RANK_D_MAX_LOGIT` on the grid takes the general split with the
    floored log-probabilities instead (``lax.cond``; issue #193).
    """
    dtype = tables.offset.dtype
    grp = "g" if g is None else ""

    def at_group(a: Array) -> Array:
        return a if g is None else a[g]

    out = at_group(tables.offset)
    design = _design(prob.nodes)
    encodings = []
    for fam, logp, coef, ok in zip(
        prob.families, tables.log_probs, tables.coefficients, tables.rank_d_ok, strict=True
    ):
        enc = _encode(fam, y[:, fam.columns], dtype)
        encodings.append(enc)
        lp = at_group(logp)

        def general(enc: Array = enc, lp: Array = lp, complete: bool = fam.complete) -> Array:
            table = lp[..., 1:] - lp[..., :1] if complete else lp
            return _contract(f"pjk,{grp}jqk->p{grp}q", prob, enc, table)

        if coef is not None:
            assert ok is not None
            coef_g = at_group(coef)

            def rank_d(enc: Array = enc, coef: Array = coef_g) -> Array:
                linear = _contract(f"pjk,{grp}jkd->p{grp}d", prob, enc, coef)
                return jnp.einsum(f"p{grp}d,qd->p{grp}q", linear, design)

            out = out + jax.lax.cond(ok, rank_d, general)
        else:
            out = out + general()
    return out, encodings


def _softmax_lse(log_joint: Array) -> tuple[Array, Array]:
    r"""Return the posterior :math:`h_{pq}=\mathrm{softmax}_q\lambda_{pq}` and its log normalizer.

    One exponential per entry: :math:`e_{pq}=\exp(\lambda_{pq}-m_p)` with
    :math:`m_p=\max_q\lambda_{pq}` gives both :math:`h=e/\sum_qe` and
    :math:`m_p+\log\sum_qe_{pq}` (DESIGN.md §4.2).
    """
    peak = jax.lax.stop_gradient(jnp.max(log_joint, axis=1, keepdims=True))
    peak = jnp.where(jnp.isfinite(peak), peak, 0.0)
    scaled = jnp.exp(log_joint - peak)
    total = jnp.sum(scaled, axis=1, keepdims=True)
    return scaled / total, (peak + jnp.log(total))[:, 0]


def _with_reference(fam: FamilyBlock, r_enc: Array, n: Array) -> Array:
    r"""Return the ``(..., J_f, K_f, Q)`` expected counts from those of the encoded categories.

    For a complete family :math:`\bar r_{j0q}=\bar n_q-\sum_{k\ge1}\bar r_{jkq}`, with
    ``n`` the ``(..., Q)`` expected counts at the nodes (DESIGN.md §4.2).
    """
    if not fam.complete:
        return r_enc
    r0 = n[..., None, :] - jnp.sum(r_enc, axis=-2)
    return jnp.concatenate([r0[..., None, :], r_enc], axis=-2)


LatentKind = tuple[int, int]
"""Static ``(davidian_degree, mixture_components)`` of a parametric latent block."""


def _latent_kind(lat: LatentBlock) -> LatentKind:
    """Return the static :data:`LatentKind` of ``lat``."""
    return (lat.davidian_degree, lat.mixture_components)


def _latent_log_weights_group(
    nodes: Array, base: Array, params: Array, kind: LatentKind = (0, 0)
) -> Array:
    """``(Q,)`` log weights for one parametric group (Normal / MVN / Davidian / NormalMixture).

    ``base`` is the fixed node log base weight (§15.44). Davidian curves are restricted to
    equispaced grids (``base`` is 0 there; ``compile_problem`` rejects Gauss–Hermite), so their
    weights are the density normalized on the grid as validated in V19. Normal mixtures
    normalize each component with ``base`` like ``Normal`` (§16.7).
    """
    davidian_degree, mixture_components = kind
    if davidian_degree > 0:
        return davidian_log_weights(nodes, params)
    if mixture_components > 0:
        return mixture_log_weights(nodes, params, base)
    return _normal_logw(nodes, base, params)


def _latent_log_weights(prob: CompiledProblem, eta: Array) -> Array:
    """``(G, Q)`` log quadrature weights."""
    if prob.latent.is_eh:
        return jnp.log(prob.latent.eh_weights)
    lat = _expand(eta, prob.latent.fixed_values, prob.latent.free_index)
    deg = _latent_kind(prob.latent)
    return jax.vmap(lambda p: _latent_log_weights_group(prob.nodes, prob.node_log_base, p, deg))(
        lat
    )


def _n_factors(prob: CompiledProblem) -> int:
    """Return the static number of factors of the grid (1 for ``(Q,)`` nodes)."""
    return 1 if prob.nodes.ndim == 1 else int(prob.nodes.shape[1])


def latent_means(prob: CompiledProblem, eta: Array) -> Array:
    r"""Prior mean of each pattern's latent trait: ``(P,)`` for one factor, ``(P, D)`` otherwise.

    :math:`\boldsymbol\mu_{g(p)}+B_{g(p)}^\top\mathbf x_p` with a latent regression
    (DESIGN.md §34, §34.12), else the group mean :math:`\boldsymbol\mu_{g(p)}`. The group's
    latent vector is ``(mean_1..D, var_1..D, cor_ij..., beta)`` with the ``D * C`` coefficients
    factor by factor, so ``beta.reshape(D, C)`` is :math:`B^\top`.
    """
    lat = _expand(eta, prob.latent.fixed_values, prob.latent.free_index)[prob.group]
    n_factors = _n_factors(prob)
    if n_factors == 1:
        if prob.covariates is None:
            out: Array = lat[:, 0]
            return out
        return lat[:, 0] + jnp.sum(prob.covariates * lat[:, 2:], axis=1)
    means = lat[:, :n_factors]
    if prob.covariates is None:
        return means
    n_cov = prob.latent.n_covariates
    beta_t = lat[:, -n_factors * n_cov :].reshape(-1, n_factors, n_cov)  # (P, D, C)
    return means + jnp.einsum("pdc,pc->pd", beta_t, prob.covariates)


def pattern_regression_log_weights(
    nodes: Array, base: Array, lat: Array, x: Array, n_covariates: int
) -> Array:
    r"""``(Q,)`` normalized log prior weights of one person under a latent regression (§34).

    ``lat`` is the person's group latent vector ``(mean_1..D, var_1..D, cor_ij..., beta)`` and
    ``x`` the ``(C,)`` covariates; the coefficients are stored factor by factor (§34.12):

    .. math::
        \log w_q=\log\mathrm{softmax}_q\big(b_q+\log\phi_D(\boldsymbol\theta_q;\,
        \boldsymbol\mu+B^\top\mathbf x,\ \Sigma)\big)
    """
    n_factors = 1 if nodes.ndim == 1 else int(nodes.shape[1])
    n_normal = n_factors * (n_factors + 3) // 2
    beta_t = lat[n_normal : n_normal + n_factors * n_covariates].reshape(n_factors, n_covariates)
    means = lat[:n_factors] + beta_t @ x
    return _normal_logw(nodes, base, jnp.concatenate([means, lat[n_factors:n_normal]]))


def _regression_log_weights(prob: CompiledProblem, eta: Array) -> Array:
    r"""``(P, Q)`` normalized log prior weights of each pattern under a latent regression (§34).

    .. math::
        \log w_{pq}=\log\mathrm{softmax}_q\big(b_q+\log\phi_D(\boldsymbol\theta_q;\,
        \boldsymbol\mu+B^\top\mathbf x_p,\ \Sigma)\big)

    the per-pattern analogue of :func:`_normal_logw` (Mislevy, 1985), with :math:`D=1`
    :math:`\phi(\theta_q;\mu+\mathbf x_p^\top\boldsymbol\beta,\sigma^2)`. Each pattern's
    prior is normalized on the grid, as each group's is without covariates
    (:func:`pattern_regression_log_weights`).
    """
    assert prob.covariates is not None
    lat = _expand(eta, prob.latent.fixed_values, prob.latent.free_index)[prob.group]
    n_cov = prob.latent.n_covariates
    out: Array = jax.vmap(
        lambda row, x: pattern_regression_log_weights(prob.nodes, prob.node_log_base, row, x, n_cov)
    )(lat, prob.covariates)
    return out


def population_log_weights(prob: CompiledProblem, eta: Array) -> Array:
    r"""``(G, Q)`` log weights of each group's population distribution on the grid.

    Without covariates, the groups' latent weights (:func:`_latent_log_weights`). Under a latent
    regression (DESIGN.md §34.14) the population of group :math:`g` is the mixture of its
    persons' priors over the sample's covariates,

    .. math::
        \bar w_{gq}=\frac{\sum_{p:\,g(p)=g}c_p\,w_{pq}}{\sum_{p:\,g(p)=g}c_p},

    so that :math:`\sum_i\int f(\theta)\,g_i(\theta)\,d\theta=N_g\sum_qf(\theta_q)\bar w_{gq}`
    for any :math:`f`: expected tables, marginal moments and summed-score distributions that are
    linear in the prior are exact sums over the persons (Mislevy, 1985). Differentiable in
    :math:`\eta`, coefficients included.
    """
    if prob.covariates is None:
        return _latent_log_weights(prob, eta)
    log_w = _regression_log_weights(prob, eta)  # (P, Q), finite on the grid
    positive = prob.counts > 0
    log_c = jnp.where(positive, jnp.log(jnp.where(positive, prob.counts, 1.0)), -jnp.inf)
    in_group = prob.group[:, None] == jnp.arange(prob.n_groups)[None, :]  # (P, G)
    log_cg = jnp.where(in_group, log_c[:, None], -jnp.inf)  # (P, G)
    mixed = jax.scipy.special.logsumexp(log_cg[:, :, None] + log_w[:, None, :], axis=0)
    out: Array = jax.nn.log_softmax(mixed, axis=1)
    return out


def _reduced_log_weights_group(red: BifactorBlock, params: Array) -> tuple[Array, Array]:
    r"""Primary ``(Q_p,)`` and block ``(B, n)`` log weights of one group (§17.1, §17.2).

    ``params`` is ``(mean_1..D, var_1..D, cor_ij...)`` with correlations among the primary
    factors only. The primary factors have the normalized multivariate-normal weights
    :math:`\log w^{(0)}=\log\mathrm{softmax}(b+\log\phi_P(\cdot;\boldsymbol\mu,\boldsymbol\Sigma))`
    on their product grid; each specific factor :math:`m` has the one-dimensional weights
    :math:`\log w^{(m)}=\log\mathrm{softmax}(b+\log\phi(\cdot;\mu_m,\sigma^2_m))`; the block of
    items without a specific factor uses uniform weights.
    """
    n_primary = red.n_primary
    n_factors = n_primary + red.n_specific
    means = params[:n_factors]
    variances = params[n_factors : 2 * n_factors]
    primary_params = jnp.concatenate(
        [means[:n_primary], variances[:n_primary], params[2 * n_factors :]]
    )
    log_wp = _normal_logw(red.primary_nodes, red.primary_base, primary_params)
    pairs = jnp.stack([means[n_primary:], variances[n_primary:]], axis=-1)  # (S, 2)
    log_ws = jax.vmap(lambda pair: _normal_logw(red.nodes_1d, red.base_1d, pair))(pairs)
    n_pts = red.nodes_1d.shape[0]
    uniform = jnp.full((1, n_pts), -jnp.log(n_pts), dtype=log_ws.dtype)
    return log_wp, jnp.concatenate([log_ws, uniform], axis=0)


def _bifactor_log_weights(prob: CompiledProblem, eta: Array) -> tuple[Array, Array]:
    """Primary ``(G, Q_p)`` and block ``(G, B, n)`` log weights of a reduced model (§17.1)."""
    red = prob.reduction
    assert red is not None
    lat = _expand(eta, prob.latent.fixed_values, prob.latent.free_index)  # (G, L)
    log_wp, log_wb = jax.vmap(lambda params: _reduced_log_weights_group(red, params))(lat)
    return log_wp, log_wb


def _reduced_latent_q(red: BifactorBlock, n: Array, params: Array) -> Array:
    r"""Latent part of Q of a reduced model for one group (DESIGN.md §17.2).

    .. math::
        Q^{\mathrm{lat}}=\sum_g\bar n^{(0)}_g\log w^{(0)}_g+\sum_{b,t}\bar n^{(b)}_t\log w^{(b)}_t

    with ``n`` the flat ``(Q_p + B n,)`` expected counts.
    """
    log_wp, log_wb = _reduced_log_weights_group(red, params)
    return jnp.sum(n * jnp.concatenate([log_wp, log_wb.ravel()]))


def _bifactor_parts(prob: CompiledProblem, eta: Array) -> tuple[Array, Array, Array]:
    r"""Factorized log joint of a bifactor model (Gibbons & Hedeker, 1992; DESIGN.md §17.1).

    With :math:`\ell^{(b)}_{pgt}=\sum_{j\in b}\log P_j(y_{pj}\mid\theta_g,\theta_t)`,

    .. math::
        u_{pbgt}=\ell^{(b)}_{pgt}+\log w^{(b)}_t,\qquad
        L^{(b)}_{pg}=\operatorname{logsumexp}_t u_{pbgt},\qquad
        \lambda_{pg}=\log w^{(0)}_g+\sum_b L^{(b)}_{pg}.

    For a two-tier model :math:`g` runs over the :math:`Q_p` nodes of the primary product grid
    (Cai, 2010; §17.2). A testlet with a copula adds :math:`\log P_c(u_c(p)\mid\theta_g,
    \theta_t)` to :math:`\ell^{(b)}` of its block (§40.3). Returns
    ``(lambda (P, Q_p), u (P, B, Q_p, n), L (P, B, Q_p))``.
    """
    red = prob.reduction
    assert red is not None
    n_blocks = red.n_specific + 1
    n_pts = red.nodes_1d.shape[0]
    n_prim = red.primary_nodes.shape[0]
    n_pat = prob.y.shape[0]
    ell = jnp.zeros((n_pat, prob.n_groups, n_blocks, n_prim * n_pts), dtype=prob.nodes.dtype)
    log_probs = _item_log_probs(prob, eta)
    for f, (oh, logp) in enumerate(zip(_one_hots(prob), log_probs, strict=True)):
        blk = jax.nn.one_hot(red.family_block[f], n_blocks, dtype=oh.dtype)  # (J_f, B)
        # Mask the small (G, B, J_f, K, Q) table first so the pattern contraction is one matmul
        # per (group, block) without a (P, J_f, B, Q) intermediate.
        masked = jnp.einsum("gjqk,jb->gbjkq", logp, blk)
        ell = ell + jnp.einsum("pjk,gbjkq->pgbq", oh, masked)
    own = jnp.take_along_axis(ell, prob.group[:, None, None, None], axis=1)[:, 0]
    if prob.copulas:
        # A testlet lies on the grid of one block (DESIGN.md §40.3): its sub-pattern
        # log-probabilities join that block's item part.
        parts = _copula_parts(prob, eta, log_probs)
        for testlet, part in zip(prob.copulas, parts, strict=True):
            own = own.at[:, testlet.grid_block, :].add(part[prob.group, testlet.pattern_index])
    log_wg, log_wb = _bifactor_log_weights(prob, eta)
    inner = own.reshape(n_pat, n_blocks, n_prim, n_pts) + log_wb[prob.group][:, :, None, :]
    block_ll = jax.scipy.special.logsumexp(inner, axis=3)  # (P, B, Q_p)
    lam = log_wg[prob.group] + jnp.sum(block_ll, axis=1)
    return lam, inner, block_ll


def _copula_log_probs(block: CopulaBlock, member_log_probs: list[Array], delta: Array) -> Array:
    r"""``(U, Q)`` log-probabilities of a testlet's sub-patterns (DESIGN.md §40.4).

    The cell table of :func:`flexpyirt._copula.cell_probabilities` (Braeken, Tuerlinckx & De
    Boeck, 2007), summed over the cells compatible with each sub-pattern:
    :math:`\log P_c(u\mid\theta_q)=\log(\pi_c(\theta_q)\mathbf M_c^\top)_u`.
    ``member_log_probs`` are the items' ``(Q, K_j)`` log category probabilities.
    """
    table = cell_probabilities(block.copula, [jnp.exp(lp) for lp in member_log_probs], delta)
    cells = table.reshape(table.shape[0], -1)
    out: Array = jnp.log(cells @ block.incidence.T).T
    return out


def full_responses(prob: CompiledProblem) -> Array:
    """``(P, J)`` response patterns with the testlet items filled in (DESIGN.md §40.4).

    ``prob.y`` has the items of testlets with a copula as missing; their responses are in the
    testlets' sub-patterns.
    """
    y = prob.y
    for block in prob.copulas:
        y = y.at[:, block.member_columns].set(block.sub_patterns[block.pattern_index])
    return y


def _testlet_table(
    prob: CompiledProblem, eta: Array, block: CopulaBlock, theta: Array, g: Array
) -> Array:
    """``(K_1, ..., K_m)`` cell probabilities of one testlet at one ``theta``, group ``g``.

    ``theta`` is a scalar (one factor) or a ``(D,)`` vector.
    """
    node = jnp.reshape(theta, (1, -1))
    members = []
    for f, pos in zip(block.member_family, block.member_position, strict=True):
        fam = prob.families[f]
        xi = _expand(eta, fam.fixed_values, fam.free_index)[g, pos]
        members.append(jnp.exp(fam.kernel.log_prob(node, xi)))
    delta = _expand(eta, block.fixed_delta, block.delta_free_index)[g]
    return cell_probabilities(block.copula, members, delta)[0]


def testlet_pattern_loglik(
    prob: CompiledProblem, eta: Array, theta: Array, p: Array, g: Array
) -> Array:
    r""":math:`\sum_c\log P_c(u_c(p)\mid\theta)` of pattern ``p`` at one ``theta`` (§40.4).

    ``theta`` is a scalar (one factor) or a ``(D,)`` vector. 0 without testlets. Used by the
    scoring kernels, whose per-item likelihood skips the testlet
    items (they are missing in ``prob.y``).
    """
    total = jnp.zeros((), dtype=prob.nodes.dtype)
    for block in prob.copulas:
        cells = jnp.ravel(_testlet_table(prob, eta, block, theta, g))
        compatible = block.incidence[block.pattern_index[p]]
        total = total + jnp.log(jnp.sum(cells * compatible))
    return total


def _observed_margin(table: Array, observed: Array) -> Array:
    """Per cell, the probability of its class when the unobserved items are summed out."""
    out = table
    for axis in range(table.ndim):
        summed = jnp.broadcast_to(jnp.sum(out, axis=axis, keepdims=True), out.shape)
        out = jnp.where(observed[axis], out, summed)
    return out


def testlet_information(
    prob: CompiledProblem,
    eta: Array,
    theta: Array,
    g: Array,
    observed: tuple[Array, ...] | None = None,
) -> Array:
    r"""Fisher information about ``theta`` in the testlets' joint responses (§40.6).

    For testlet :math:`c` with cell probabilities :math:`\pi_{c\mathbf y}(\theta)`
    (Braeken, Tuerlinckx & De Boeck, 2007),

    .. math::
        I_c(\theta)=\sum_{\mathbf y}\pi_{c\mathbf y}(\theta)
        \Big(\frac{\partial\log\pi_{c\mathbf y}(\theta)}{\partial\theta}\Big)^2,

    the information of one categorical observation; it replaces the sum of the item informations,
    which holds under local independence only. With ``observed`` (per testlet, ``(m,)`` flags)
    the cells are those of the observed items, the others summed out. Returns the sum over the
    testlets. For a ``(D,)`` vector ``theta`` the result is the ``(D, D)`` matrix
    :math:`\sum_{\mathbf y}\pi_{c\mathbf y}\,\nabla\log\pi_{c\mathbf y}\,
    \nabla\log\pi_{c\mathbf y}^\top`.
    """
    total = jnp.zeros(theta.shape * 2, dtype=prob.nodes.dtype)
    for c, block in enumerate(prob.copulas):
        flags = (
            jnp.ones(len(block.member_family), dtype=jnp.bool_) if observed is None else observed[c]
        )

        def log_margin(t: Array, blk: CopulaBlock = block, obs: Array = flags) -> Array:
            return jnp.log(_observed_margin(_testlet_table(prob, eta, blk, t, g), obs))

        table = _testlet_table(prob, eta, block, theta, g)
        slope = jax.jacfwd(log_margin)(theta)
        if theta.ndim == 0:
            total = total + jnp.sum(table * slope * slope)
        else:
            total = total + jnp.einsum("...,...m,...n->mn", table, slope, slope)
    return total


def testlet_person_terms(
    prob: CompiledProblem, eta: Array, theta: Array, p: Array, g: Array
) -> tuple[Array, Array, Array, Array, Array]:
    r"""Testlet terms of the person-fit statistics of pattern ``p`` at ``theta`` (§40.6).

    A testlet is one categorical observation whose categories are the joint responses of its
    answered items, with probabilities :math:`\pi_u(\theta)` (the cell table, summed over the
    unanswered items). Its terms in :math:`l_z` and :math:`l_z^*` (Drasgow, Levine & Williams,
    1985; Snijders, 2001) are those of a polytomous item:

    .. math::
        \log\pi_{u_p},\quad \sum_u\pi_u\log\pi_u,\quad
        \sum_u\pi_u(\log\pi_u)^2-\Big(\sum_u\pi_u\log\pi_u\Big)^2,\quad
        \sum_u\pi_u'\log\pi_u,\quad \sum_u\pi_u'^2/\pi_u.

    Returns the sums over the testlets: ``(loglik, mean, variance, covariance, information)``.
    """
    zero = jnp.zeros((), dtype=prob.nodes.dtype)
    loglik, mean, variance, covariance, information = zero, zero, zero, zero, zero
    for block in prob.copulas:
        observed = block.sub_patterns[block.pattern_index[p]] >= 0

        def log_margin(t: Array, blk: CopulaBlock = block, obs: Array = observed) -> Array:
            return jnp.log(_observed_margin(_testlet_table(prob, eta, blk, t, g), obs))

        table = _testlet_table(prob, eta, block, theta, g)
        table = table / jnp.sum(table)
        log_class = log_margin(theta)
        slope = jax.jacfwd(log_margin)(theta)
        compatible = block.incidence[block.pattern_index[p]].reshape(table.shape)
        loglik = loglik + jnp.log(jnp.sum(table * compatible))
        mean_c = jnp.sum(table * log_class)
        mean = mean + mean_c
        variance = variance + jnp.sum(table * log_class**2) - mean_c**2
        covariance = covariance + jnp.sum(table * slope * log_class)
        information = information + jnp.sum(table * slope**2)
    return loglik, mean, variance, covariance, information


def testlet_observed(prob: CompiledProblem, p: Array) -> tuple[Array, ...]:
    """Per testlet, ``(m,)`` flags of the items pattern ``p`` responded to."""
    return tuple(block.sub_patterns[block.pattern_index[p]] >= 0 for block in prob.copulas)


def _copula_cell_tables(prob: CompiledProblem, eta: Array, log_probs: list[Array]) -> list[Array]:
    """Per testlet, the ``(G, Q, K_1, ..., K_m)`` cell probabilities at the nodes."""
    out = []
    for block in prob.copulas:
        delta = _expand(eta, block.fixed_delta, block.delta_free_index)
        per_group = []
        for g in range(prob.n_groups):
            members = [
                jnp.exp(log_probs[f][g, pos])
                for f, pos in zip(block.member_family, block.member_position, strict=True)
            ]
            per_group.append(cell_probabilities(block.copula, members, delta[g]))
        out.append(jnp.stack(per_group))
    return out


def _copula_parts(prob: CompiledProblem, eta: Array, log_probs: list[Array]) -> list[Array]:
    """Per testlet, the ``(G, U, Q)`` sub-pattern log-probabilities of every group at ``eta``."""
    out = []
    for block in prob.copulas:
        delta = _expand(eta, block.fixed_delta, block.delta_free_index)  # (G,)
        per_group = []
        for g in range(prob.n_groups):
            members = [
                log_probs[f][g, pos]
                for f, pos in zip(block.member_family, block.member_position, strict=True)
            ]
            per_group.append(_copula_log_probs(block, members, delta[g]))
        out.append(jnp.stack(per_group))
    return out


def _copula_pattern_part(prob: CompiledProblem, eta: Array, log_probs: list[Array]) -> Array:
    r"""``(P, Q)`` :math:`\sum_c\log P_c(u_c(p)\mid\theta_q)` over the testlets (§40.4)."""
    parts = _copula_parts(prob, eta, log_probs)
    total = parts[0][prob.group, prob.copulas[0].pattern_index]
    for block, part in zip(prob.copulas[1:], parts[1:], strict=True):
        total = total + part[prob.group, block.pattern_index]
    return total


def _log_joint(prob: CompiledProblem, eta: Array) -> Array:
    r"""``(P, Q)`` :math:`\ell_{pq}+\log w_{g(p)q}` (DESIGN.md §4.2, §14.3).

    The item part is computed for every group, ``(P, G, Q)``, and each pattern's own group is
    then selected, avoiding a ``(P, J, Q, K)`` intermediate. For a bifactor model this is the
    general-factor log joint :math:`\lambda_{pg}` of :func:`_bifactor_parts` (§17.1).
    """
    if prob.reduction is not None:
        return _bifactor_parts(prob, eta)[0]
    if prob.blocks is not None:
        return _blocked_log_joint(prob, eta)
    tables = _item_tables(prob, eta)
    ell, _ = _item_part(prob, tables, prob.y, None)
    if prob.copulas:
        ell = ell + _copula_pattern_part(prob, eta, tables.log_probs)[:, None, :]
    if prob.covariates is not None:
        own_reg = jnp.take_along_axis(ell, prob.group[:, None, None], axis=1)[:, 0, :]
        return own_reg + _regression_log_weights(prob, eta)
    if prob.n_groups == 1:
        return ell[:, 0, :] + _latent_log_weights(prob, eta)[0]
    own = jnp.take_along_axis(ell, prob.group[:, None, None], axis=1)[:, 0, :]
    return own + _latent_log_weights(prob, eta)[prob.group]


_BLOCK_MAP_ROWS = 512
"""Rows evaluated together per ``lax.map`` step of the blocked log joint (DESIGN.md §26)."""


def _padded_rows(prob: CompiledProblem) -> tuple[Array, Array]:
    """Return ``y`` and ``counts`` with the sentinel row ``P`` appended (all missing, count 0)."""
    y = jnp.concatenate([prob.y, jnp.full((1, prob.y.shape[1]), -1, dtype=prob.y.dtype)])
    counts = jnp.concatenate([prob.counts, jnp.zeros((1,), dtype=prob.counts.dtype)])
    return y, counts


def _block_log_joint(
    prob: CompiledProblem,
    tables: _ItemTables,
    log_w: Array,
    y_block: Array,
    g: Array,
) -> tuple[Array, list[Array]]:
    r"""``(B, Q)`` log joint of one single-group block and its per-family encodings (§26).

    .. math:: \lambda_{pq}=\log w_{gq}+\sum_f\sum_{j,k}\mathbf 1[y_{pj}=k]\log P^{(g)}_{jkq}

    evaluated by :func:`_item_part` (§4.2).
    """
    item, encodings = _item_part(prob, tables, y_block, g)
    return item + log_w[g], encodings


def _unblock(prob: CompiledProblem, per_block: Array) -> Array:
    """Scatter ``(N_B, B, Q)`` block rows back to the flat ``(P, Q)`` rows (sentinels dropped).

    Flat padding rows, which are in no block, are 0.
    """
    blk = prob.blocks
    assert blk is not None
    n_nodes = per_block.shape[-1]
    out = jnp.zeros((prob.y.shape[0], n_nodes), dtype=per_block.dtype)
    return out.at[blk.rows.ravel()].set(per_block.reshape(-1, n_nodes), mode="drop")


def _blocked_log_joint(prob: CompiledProblem, eta: Array) -> Array:
    r"""``(P, Q)`` log joint evaluated block by block, each block under its own group (§26).

    Costs :math:`O(N_B B\,JKQ)` instead of the flat path's :math:`O(PGJKQ)`; flat padding rows
    (count 0, in no block) get 0.
    """
    blk = prob.blocks
    assert blk is not None
    tables = _item_tables(prob, eta)
    log_w = _latent_log_weights(prob, eta)
    y_pad, _ = _padded_rows(prob)

    def one(xs: tuple[Array, Array]) -> Array:
        rows, g = xs
        return _block_log_joint(prob, tables, log_w, y_pad[rows], g)[0]

    batch = max(1, _BLOCK_MAP_ROWS // blk.rows.shape[1])
    per_block = jax.lax.map(one, (blk.rows, blk.group), batch_size=batch)
    return _unblock(prob, per_block)


def pattern_loglik(
    prob: CompiledProblem,
    eta: Array,
    *,
    nodes: Array | None = None,
    node_log_base: Array | None = None,
) -> Array:
    r"""``(P,)`` log marginal likelihood of each compiled pattern (DESIGN.md §54.2).

    .. math::
        \ell_p(\eta)=\log\sum_q w_{g(p)q}(\eta)\prod_j P_j(y_{pj}\mid\theta_q,\eta)

    (Bock & Aitkin, 1981), each pattern under the latent distribution of its own group (its own
    prior under a latent regression, §34). :func:`marginal_loglik` is
    :math:`\sum_pc_p\ell_p`. Padding rows (count 0) hold a finite value without meaning.

    No Python branch depends on ``eta``: ``jax.vmap(lambda e: pattern_loglik(prob, e))`` over a
    stack of parameter vectors gives the draws-by-patterns matrix of a posterior sample.

    Parameters
    ----------
    prob : CompiledProblem
    eta : (n_free,) Array
        Free parameters.
    nodes : Array, optional
        Quadrature nodes that replace ``prob.nodes`` (same layout, any number of points). The
        latent weights are evaluated and normalized on them, as on the grid of the fit (§4.9).
    node_log_base : (Q,) Array, optional
        Fixed log base weight of each node of ``nodes`` (§15.44; zeros for an equispaced grid).
        Required with ``nodes``.

    Raises
    ------
    ValueError
        If only one of ``nodes`` and ``node_log_base`` is given, or if they are given for an
        empirical histogram (its weights exist on the fitted grid only) or for a bifactor or
        two-tier problem (its grids are inside the reduction, §17.1).
    """
    if (nodes is None) != (node_log_base is None):
        raise ValueError("Give both nodes and node_log_base, or neither.")
    if nodes is not None and node_log_base is not None:
        if prob.latent.is_eh or prob.reduction is not None:
            raise ValueError(
                "Another grid is not available for empirical-histogram, bifactor or two-tier "
                "problems."
            )
        dtype = prob.nodes.dtype
        prob = replace(
            prob,
            nodes=jnp.asarray(nodes, dtype=dtype).reshape(-1, *prob.nodes.shape[1:]),
            node_log_base=jnp.asarray(node_log_base, dtype=dtype),
        )
    out: Array = jax.scipy.special.logsumexp(_log_joint(prob, eta), axis=1)
    return out


def marginal_loglik(prob: CompiledProblem, eta: Array) -> Array:
    r"""Marginal log-likelihood (Bock & Aitkin, 1981).

    .. math::
        \ell(\eta)=\sum_p c_p\log\sum_q w_{g(p)q}\prod_j P_j(y_{pj}\mid\theta_q)

    the sum of :func:`pattern_loglik` weighted by the pattern counts.
    """
    return jnp.sum(prob.counts * pattern_loglik(prob, eta))


def log_prior(prob: CompiledProblem, eta: Array) -> Array:
    r"""Sum of log priors over all free parameters on the natural scale (DESIGN.md §4.7).

    Returns ``0.0`` when no priors are present or ``eta`` is empty. Each free parameter
    (``free_id``) is counted once; fixed parameters are not in ``eta`` and contribute nothing.
    """
    if eta.shape[0] == 0:
        return jnp.zeros((), dtype=prob.nodes.dtype)
    return jnp.sum(eval_log_prior(eta, prob.priors.kind, prob.priors.param1, prob.priors.param2))


def log_posterior(prob: CompiledProblem, eta: Array) -> Array:
    r"""Log posterior :math:`\ell(\eta) + \log\pi(\eta)` (DESIGN.md §4.7).

    Equals :func:`marginal_loglik` when no priors are attached.
    """
    return marginal_loglik(prob, eta) + log_prior(prob, eta)


class ExpectedCounts(NamedTuple):
    r"""E-step output.

    ``r``: :math:`\bar r_{gjkq}` per family, shape ``(G, J_f, K_f, Q)``; ``n``: :math:`\bar n_{gq}`;
    ``c``: per testlet with a copula,
    :math:`\bar r_{gcuq}=\sum_{p\in g}c_ph_{pq}\mathbf 1[u_c(p)=u]`, shape ``(G, U, Q)``
    (DESIGN.md §40.4; empty without testlets).

    ``m`` is empty unless ``CompiledProblem.moments`` is set. It then has one entry per family:
    ``None``, or for a family of :func:`_uses_moments` the
    ``(G, J_f, K_f - 1, D + 1)`` moments

    .. math::
        \mathbf T_{gjk}=\sum_{p\in g}c_p\mathbf 1[y_{pj}=k]\sum_qh_{pq}(\boldsymbol\theta_q,1)
        =\sum_q\bar r_{gjkq}(\boldsymbol\theta_q,1),\qquad k\ge1,

    which with :math:`\bar n_{gq}` are all the M-step needs (DESIGN.md §4.2). Its ``r`` is then an
    empty ``(G, J_f, K_f, 0)`` array: the table is not computed, and code that needs it fails on
    the shape instead of reading wrong numbers.
    """

    r: tuple[Array, ...]
    n: Array
    c: tuple[Array, ...] = ()
    m: tuple[Array | None, ...] = ()


def _sub_pattern_counts(prob: CompiledProblem, block: CopulaBlock, weighted: Array) -> Array:
    r"""``(G, U, Q)`` expected counts of a testlet's sub-patterns (DESIGN.md §40.4).

    :math:`\bar r_{gcuq}=\sum_{p\in g}c_ph_{pq}\mathbf 1[u_c(p)=u]` with ``weighted`` the
    ``(P, Q)`` :math:`c_ph_{pq}` on the testlet's grid.
    """
    n_sub = block.incidence.shape[0]
    out: Array = jax.ops.segment_sum(
        weighted, prob.group * n_sub + block.pattern_index, num_segments=prob.n_groups * n_sub
    ).reshape(prob.n_groups, n_sub, -1)
    return out


def _bifactor_posterior(prob: CompiledProblem, eta: Array) -> tuple[Array, Array, Array]:
    r"""Posterior of a bifactor model (DESIGN.md §17.1).

    .. math::
        h_{pg}=\mathrm{softmax}_g\lambda_{pg},\qquad
        h^{(b)}_{pgt}=h_{pg}\exp(u_{pbgt}-L^{(b)}_{pg})

    Returns ``(h (P, Q_p), h_block (P, B, Q_p, n), log L_p (P,))``.
    """
    lam, inner, block_ll = _bifactor_parts(prob, eta)
    lse = jax.scipy.special.logsumexp(lam, axis=1)
    h = jnp.exp(lam - lse[:, None])
    h_block = h[:, None, :, None] * jnp.exp(inner - block_ll[..., None])
    return h, h_block, lse


def _bifactor_e_step(prob: CompiledProblem, eta: Array) -> tuple[ExpectedCounts, Array, Array]:
    r"""E-step of a bifactor model on the block grids (DESIGN.md §17.1).

    .. math::
        \bar r_{gjkq}=\sum_{p\in g}c_p h^{(b(j))}_{pq}\mathbf 1[y_{pj}=k],\qquad
        q=(g', t)

    ``n`` is the primary marginal followed by each block's specific marginal, flattened to
    ``(G, Q_p + B n)`` (§17.2). The expected counts of a testlet with a copula use the posterior
    of its block, :math:`\bar r_{gcuq}=\sum_{p\in g}c_ph^{(b(c))}_{pq}\mathbf 1[u_c(p)=u]`
    (§40.4).
    """
    red = prob.reduction
    assert red is not None
    n_blocks = red.n_specific + 1
    h, h_block, lse = _bifactor_posterior(prob, eta)
    n_pat = h.shape[0]
    group_one_hot = jax.nn.one_hot(prob.group, prob.n_groups, dtype=h.dtype)
    cg = prob.counts[:, None] * group_one_hot  # (P, G)
    weighted = h_block.reshape(n_pat, n_blocks, -1)
    r_list = []
    for f, oh in enumerate(_one_hots(prob)):
        blk = jax.nn.one_hot(red.family_block[f], n_blocks, dtype=h.dtype)  # (J_f, B)
        coh = jnp.einsum("pa,pjk->pajk", cg, oh)
        # One (A J_f K) x P x Q matmul per block, then keep each item's own block.
        per_block = jnp.einsum("pajk,pbq->bajkq", coh, weighted)
        r_list.append(jnp.einsum("bajkq,jb->ajkq", per_block, blk))
    r_bar = tuple(r_list)
    n_general = jnp.einsum("pa,pg->ag", cg, h)
    n_specific = jnp.einsum("pa,pbgt->abt", cg, h_block)
    n_bar = jnp.concatenate([n_general, n_specific.reshape(prob.n_groups, -1)], axis=1)
    loglik = jnp.sum(prob.counts * lse)
    c_bar = tuple(
        _sub_pattern_counts(prob, testlet, prob.counts[:, None] * weighted[:, testlet.grid_block])
        for testlet in prob.copulas
    )
    return ExpectedCounts(r_bar, n_bar, c_bar), loglik, h


def _e_step_details(prob: CompiledProblem, eta: Array) -> tuple[ExpectedCounts, Array, Array]:
    """Run one E-step and return ``(counts, loglik, h)`` with ``h`` of shape ``(P, Q)``.

    The families of :func:`_uses_moments` get ``ExpectedCounts.m`` instead of their
    expected-count tables.
    """
    if prob.reduction is not None:
        return _bifactor_e_step(prob, eta)
    if prob.blocks is not None:
        return _blocked_e_step(prob, eta)
    h, lse = _softmax_lse(_log_joint(prob, eta))  # softmax_q(log_joint), (P, Q)
    weighted = prob.counts[:, None] * h  # c_p h_pq, (P, Q)
    dtype = weighted.dtype
    encodings = [_encode(fam, prob.y[:, fam.columns], dtype) for fam in prob.families]
    if prob.moments:
        r_bar, n_bar, m_bar = _moment_statistics(prob, encodings, weighted)
    else:
        m_bar = ()
        if prob.n_groups == 1:
            # One group: a plain (J_f K_f, P) x (P, Q) product, without the group one-hot.
            n_bar = jnp.sum(weighted, axis=0)[None]
            r_enc = [_contract("pjk,pq->jkq", prob, enc, weighted)[None] for enc in encodings]
        else:
            group_one_hot = jax.nn.one_hot(prob.group, prob.n_groups, dtype=dtype)
            n_bar = jnp.einsum("pg,pq->gq", group_one_hot, weighted)
            r_enc = [
                _contract("pg,pjk,pq->gjkq", prob, group_one_hot, enc, weighted)
                for enc in encodings
            ]
        r_bar = tuple(
            _with_reference(fam, r, n_bar) for fam, r in zip(prob.families, r_enc, strict=True)
        )
    loglik = jnp.sum(prob.counts * lse)
    if prob.covariates is not None:
        # Every pattern has its own prior: keep the per-pattern posterior counts (§34).
        return ExpectedCounts(r_bar, weighted, (), m_bar), loglik, h
    c_bar = tuple(_sub_pattern_counts(prob, block, weighted) for block in prob.copulas)
    return ExpectedCounts(r_bar, n_bar, c_bar, m_bar), loglik, h


def _moment_statistics(
    prob: CompiledProblem, encodings: list[Array], weighted: Array
) -> tuple[tuple[Array, ...], Array, tuple[Array | None, ...]]:
    r"""``(r, n, m)`` of :class:`ExpectedCounts` for a (one-group) problem with ``moments`` set.

    With :math:`w_{pq}=c_ph_{pq}` (``weighted``), the pattern moments
    :math:`\sum_qw_{pq}(\boldsymbol\theta_q,1)` cost :math:`O(PQD)` once, and a moment family
    then :math:`O(PJ_fK_fD)` instead of the :math:`O(PJ_fK_fQ)` of its table (DESIGN.md §4.2).
    """
    n_bar = jnp.sum(weighted, axis=0)[None]
    pattern_moments = weighted @ _design(prob.nodes)  # (P, D + 1)
    r_bar: list[Array] = []
    m_bar: list[Array | None] = []
    for fam, enc in zip(prob.families, encodings, strict=True):
        if _uses_moments(prob, fam):
            r_bar.append(_no_table(prob, fam))
            m_bar.append(jnp.einsum("pjk,pd->jkd", enc, pattern_moments)[None])
        else:
            table = jnp.einsum("pjk,pq->jkq", enc, weighted)[None]
            r_bar.append(_with_reference(fam, table, n_bar))
            m_bar.append(None)
    return tuple(r_bar), n_bar, tuple(m_bar)


def _no_table(prob: CompiledProblem, fam: FamilyBlock) -> Array:
    """Return the empty ``(1, J_f, K_f, 0)`` stand-in for a table that is not computed."""
    return jnp.zeros((1, fam.columns.shape[0], fam.kernel.n_categories, 0), prob.nodes.dtype)


_MOMENT_CHUNK_BYTES = 16 * 2**20
"""Largest ``(B, Q)`` array of the pattern-chunked moment E-step (DESIGN.md §4.2)."""


def _moment_chunk_rows(prob: CompiledProblem) -> int | None:
    """Patterns per chunk of :func:`_moment_e_step`, or ``None`` for the flat E-step (static).

    Chunking needs that nothing of shape ``(P, Q)`` leaves the E-step: no covariates or
    testlets, and every family on :func:`_uses_moments`. It is used only when a ``(P, Q)`` array
    exceeds twice :data:`_MOMENT_CHUNK_BYTES`; smaller problems are faster in one piece.
    """
    if (
        prob.covariates is not None
        or prob.copulas
        or not all(_uses_moments(prob, fam) for fam in prob.families)
    ):
        return None
    n_patterns = prob.y.shape[0]
    row_bytes = prob.nodes.shape[0] * prob.nodes.dtype.itemsize
    if n_patterns * row_bytes <= 2 * _MOMENT_CHUNK_BYTES:
        return None
    return 1 << (max(1, _MOMENT_CHUNK_BYTES // row_bytes).bit_length() - 1)


def _moment_e_step(prob: CompiledProblem, eta: Array, n_rows: int) -> tuple[ExpectedCounts, Array]:
    r"""E-step by chunks of ``n_rows`` patterns, without any ``(P, Q)`` array (DESIGN.md §4.2).

    Each chunk adds its :math:`\bar n_q=\sum_pc_ph_{pq}` and
    :math:`\sum_pc_p\log\sum_qe^{\lambda_{pq}}` and returns the pattern moments
    :math:`c_p\sum_qh_{pq}(\boldsymbol\theta_q,1)`, which are aggregated over the patterns at the
    end. The working memory is :math:`O(BQ+PJK)` instead of :math:`O(PQ)`.
    """
    tables = _item_tables(prob, eta)
    log_w = _latent_log_weights(prob, eta)[0]
    design = _design(prob.nodes)
    n_patterns = prob.y.shape[0]
    n_chunks = -(-n_patterns // n_rows)
    pad = n_chunks * n_rows - n_patterns
    # Padding rows have count 0 and a valid response, so they add exactly nothing.
    y = jnp.concatenate([prob.y, jnp.zeros((pad, prob.y.shape[1]), prob.y.dtype)])
    c = jnp.concatenate([prob.counts, jnp.zeros((pad,), prob.counts.dtype)])

    def body(
        carry: tuple[Array, Array], xs: tuple[Array, Array]
    ) -> tuple[tuple[Array, Array], Array]:
        n_acc, ll = carry
        y_b, c_b = xs
        item, _ = _item_part(prob, tables, y_b, jnp.asarray(0))
        h, lse = _softmax_lse(item + log_w)
        weighted = c_b[:, None] * h
        return (n_acc + jnp.sum(weighted, axis=0), ll + jnp.sum(c_b * lse)), weighted @ design

    init = (jnp.zeros_like(log_w), jnp.zeros((), log_w.dtype))
    xs = (y.reshape(n_chunks, n_rows, -1), c.reshape(n_chunks, n_rows))
    (n_bar, loglik), chunks = jax.lax.scan(body, init, xs)
    pattern_moments = chunks.reshape(-1, design.shape[1])[:n_patterns]
    m_bar = tuple(
        jnp.einsum(
            "pjk,pd->jkd", _encode(fam, prob.y[:, fam.columns], log_w.dtype), pattern_moments
        )[None]
        for fam in prob.families
    )
    r_bar = tuple(_no_table(prob, fam) for fam in prob.families)
    return ExpectedCounts(r_bar, n_bar[None], (), m_bar), loglik


def _em_loglik(prob: CompiledProblem, eta: Array) -> Array:
    """:func:`marginal_loglik` at the end of EM, chunked over patterns if the E-step was."""
    n_rows = _moment_chunk_rows(prob)
    if n_rows is None:
        return marginal_loglik(prob, eta)
    return _moment_e_step(prob, eta, n_rows)[1]


_E_STEP_BATCH_BYTES = 32 * 2**20
"""Working-memory budget of one super-batch of the blocked E-step (DESIGN.md §26.10)."""


def _super_batch_size(prob: CompiledProblem, n_nodes: int, itemsize: int) -> int:
    """Return how many blocks ``M`` the blocked E-step evaluates together by ``vmap`` (§26.10).

    Per block: the one-hots ``(B, J_f K_f)``, the log joint and posterior ``(B, Q)`` twice, the
    gathered item tables ``(J_f, Q, K_f)`` and the expected-count contribution ``(J_f, K_f, Q)``.
    """
    blk = prob.blocks
    assert blk is not None
    n_blocks, size = blk.rows.shape
    jk = sum(fam.columns.shape[0] * fam.kernel.n_categories for fam in prob.families)
    per_block = itemsize * (size * (jk + 2 * n_nodes) + 2 * jk * n_nodes + n_nodes)
    return max(1, min(n_blocks, _E_STEP_BATCH_BYTES // per_block))


def _blocked_e_step(prob: CompiledProblem, eta: Array) -> tuple[ExpectedCounts, Array, Array]:
    r"""E-step over single-group blocks, ``vmap`` inside a short ``lax.scan`` (DESIGN.md §26).

    .. math::
        \bar n_{gq}=\sum_{b:g(b)=g}\sum_{p\in b}c_ph_{pq},\qquad
        \bar r_{gjkq}=\sum_{b:g(b)=g}\sum_{p\in b}c_ph_{pq}\mathbf 1[y_{pj}=k]

    The blocks are taken ``M`` at a time (a super-batch sized by :data:`_E_STEP_BATCH_BYTES`):
    the ``M`` blocks of a step are evaluated together by ``vmap`` and their counts added in
    place at each block's group, so peak memory does not grow with the number of blocks
    (§26.10). Returns ``(counts, loglik, h)`` with ``h`` on the flat rows.
    """
    blk = prob.blocks
    assert blk is not None
    tables = _item_tables(prob, eta)
    log_w = _latent_log_weights(prob, eta)
    y_pad, c_pad = _padded_rows(prob)
    dtype = log_w.dtype
    n_groups, n_nodes = log_w.shape
    n_blocks, size = blk.rows.shape
    batch = _super_batch_size(prob, n_nodes, jnp.dtype(dtype).itemsize)
    n_steps = -(-n_blocks // batch)
    n_extra = n_steps * batch - n_blocks
    # Padding blocks read only the sentinel row (count 0), so they add nothing.
    rows = jnp.concatenate([blk.rows, jnp.full((n_extra, size), y_pad.shape[0] - 1, jnp.int32)])
    groups = jnp.concatenate([blk.group, jnp.zeros((n_extra,), blk.group.dtype)])
    init = (
        jnp.zeros((n_groups, n_nodes), dtype=dtype),
        tuple(
            jnp.zeros((n_groups, fam.columns.shape[0], fam.kernel.n_categories, n_nodes), dtype)
            for fam in prob.families
        ),
        jnp.zeros((), dtype=dtype),
    )

    def one_block(rows_b: Array, g: Array) -> tuple[Array, tuple[Array, ...], Array, Array]:
        lam, encodings = _block_log_joint(prob, tables, log_w, y_pad[rows_b], g)
        c_b = c_pad[rows_b]
        h, lse = _softmax_lse(lam)
        weighted = c_b[:, None] * h
        n_b = jnp.sum(weighted, axis=0)
        r_parts = tuple(
            _with_reference(fam, _contract("pjk,pq->jkq", prob, enc, weighted), n_b)
            for fam, enc in zip(prob.families, encodings, strict=True)
        )
        return n_b, r_parts, jnp.sum(c_b * lse), h

    def body(
        carry: tuple[Array, tuple[Array, ...], Array], xs: tuple[Array, Array]
    ) -> tuple[tuple[Array, tuple[Array, ...], Array], Array]:
        n_acc, r_acc, ll = carry
        rows_m, g_m = xs
        n_parts, r_parts, ll_parts, h = jax.vmap(one_block)(rows_m, g_m)
        n_acc = n_acc.at[g_m].add(n_parts)
        r_acc = tuple(r.at[g_m].add(part) for r, part in zip(r_acc, r_parts, strict=True))
        return (n_acc, r_acc, ll + jnp.sum(ll_parts)), h

    xs = (rows.reshape(n_steps, batch, size), groups.reshape(n_steps, batch))
    (n_bar, r_bar, loglik), h_steps = jax.lax.scan(body, init, xs)
    h_blocks = h_steps.reshape(n_steps * batch, size, n_nodes)[:n_blocks]
    return ExpectedCounts(r_bar, n_bar), loglik, _unblock(prob, h_blocks)


def e_step(prob: CompiledProblem, eta: Array) -> tuple[ExpectedCounts, Array]:
    r"""E-step (DESIGN.md §4.2).

    .. math::
        h_{pq}=\mathrm{softmax}_q(\ell_{pq}+\log w_{g(p)q}),\quad
        \bar n_{gq}=\sum_{p\in g}c_ph_{pq},\quad
        \bar r_{gjkq}=\sum_{p\in g}c_ph_{pq}\mathbf 1[y_{pj}=k]

    Returns the expected counts and the marginal log-likelihood at ``eta``. With
    ``prob.moments``, item models linear in :math:`\boldsymbol\theta` get the moments that the
    M-step needs instead of the table :math:`\bar r` (:class:`ExpectedCounts`).
    """
    n_rows = _moment_chunk_rows(prob)
    if n_rows is not None:
        return _moment_e_step(prob, eta, n_rows)
    counts, loglik, _ = _e_step_details(prob, eta)
    return counts, loglik


def _item_q(kernel: ItemKernel, nodes: Array, r: Array, params: Array) -> Array:
    r""":math:`Q_{jg}(\xi)=\sum_q\sum_k\bar r_{gjkq}\log P_{jk}(\theta_q;\xi)` for one group (§4.3).

    Missing responses contribute nothing because their one-hot rows are zero.
    """
    return jnp.sum(r.T * kernel.log_prob(nodes, params))


def _moment_item_q(
    fam: FamilyBlock, nodes: Array, moments: Array, n: Array, params: Array
) -> Array:
    r""":func:`_item_q` of an item model linear in the node, from its moments (DESIGN.md §4.2).

    With :math:`\log P_{jk}=\log P_{j0}+k\,\mathbf a_j^\top\boldsymbol\theta+d_{jk}`
    (Birnbaum, 1968; Muraki, 1992) and :math:`\bar r_{gj0q}=\bar n_{gq}-\sum_{k\ge1}\bar r_{gjkq}`,

    .. math::
        Q_{jg}(\xi)=\sum_{k\ge1}(k\,\mathbf a_j,d_{jk})\,\mathbf T_{gjk}^\top
        +\sum_q\bar n_{gq}\log P_{j0}(\boldsymbol\theta_q;\xi).
    """
    linear = jnp.sum(moments * _rank_d_coefficients(fam, params))
    return linear + jnp.sum(n * fam.kernel.log_prob(nodes, params)[:, 0])


def _group_node_counts(prob: CompiledProblem, counts: ExpectedCounts) -> Array:
    r"""``(G, Q)`` :math:`\bar n_{gq}`, also when ``counts.n`` is kept per pattern (§34)."""
    if prob.covariates is None:
        return counts.n
    out: Array = jax.ops.segment_sum(counts.n, prob.group, num_segments=prob.n_groups)
    return out


def _normal_logw(nodes: Array, base: Array, params: Array) -> Array:
    r"""Return normalized log latent weights :math:`\log\mathrm{softmax}_q(b_q+\log\phi_q)`.

    ``base`` is the fixed node log base weight (0 on equispaced grids; Gauss–Hermite, §15.44).
    """
    out: Array = jax.nn.log_softmax(base + mvn_log_weights(nodes, params))
    return out


def _latent_q(
    nodes: Array, base: Array, n: Array, params: Array, kind: LatentKind = (0, 0)
) -> Array:
    r"""Latent part of Q (DESIGN.md §4.4, §16.4, §16.7).

    .. math:: Q_g^{\mathrm{lat}}=\sum_q\bar n_{gq}\log w_{gq}(\text{params}_g)
    """
    logw = _latent_log_weights_group(nodes, base, params, kind)
    if kind[0] > 0:
        # Guard 0 * (-inf) when a polynomial root coincides with a zero-count node.
        return jnp.sum(jnp.where(n > 0.0, n * logw, 0.0))
    return jnp.sum(n * logw)


def _local_to_xi(u: Array, local: Array, fixed: Array) -> Array:
    """Item parameters of every group, ``(G, P_f)``, from the item's local vector ``u``."""
    return jnp.where(local >= 0, u[jnp.maximum(local, 0)], fixed)


def expected_complete_loglik(prob: CompiledProblem, eta: Array, counts: ExpectedCounts) -> Array:
    r""":math:`Q(\eta\mid\eta')` with the expected counts computed at :math:`\eta'`."""
    total = jnp.zeros((), dtype=prob.nodes.dtype)
    for f, (fam, r) in enumerate(zip(prob.families, counts.r, strict=True)):
        xi = _expand(eta, fam.fixed_values, fam.free_index)  # (G, J_f, P_f)
        nodes, axis = _family_nodes(prob, f)

        def per_item(rj: Array, p: Array, x: Array, k: ItemKernel = fam.kernel) -> Array:
            return _item_q(k, x, rj, p)

        per_group = jax.vmap(per_item, in_axes=(0, 0, axis))
        total = total + jnp.sum(jax.vmap(per_group, in_axes=(0, 0, None))(r, xi, nodes))
    if prob.copulas:
        parts = _copula_parts(prob, eta, _item_log_probs(prob, eta))
        for c, part in zip(counts.c, parts, strict=True):
            total = total + jnp.sum(c * part)
    if prob.reduction is not None:
        # Primary factors jointly, each specific factor on its own (§17.1, §17.2).
        log_wp, log_wb = _bifactor_log_weights(prob, eta)
        log_w = jnp.concatenate([log_wp, log_wb.reshape(prob.n_groups, -1)], axis=1)
        return total + jnp.sum(counts.n * log_w)
    if prob.latent.is_eh:
        return total + jnp.sum(counts.n * jnp.log(prob.latent.eh_weights))
    if prob.covariates is not None:
        return total + jnp.sum(counts.n * _regression_log_weights(prob, eta))
    lat = _expand(eta, prob.latent.fixed_values, prob.latent.free_index)
    deg = _latent_kind(prob.latent)
    q_lat = jax.vmap(lambda n, p: _latent_q(prob.nodes, prob.node_log_base, n, p, deg))(
        counts.n, lat
    )
    return total + jnp.sum(q_lat)


def _n_log(n: Array, x: Array) -> Array:
    r""":math:`n\log x` with :math:`0\log x=0` and a NaN-free gradient where :math:`n=0`."""
    pos = n > 0
    return jnp.where(pos, n * jnp.log(jnp.where(pos, x, 1.0)), 0.0)


def _mixture_counts(
    kernel: FourPLKernel, nodes: Array, r: Array, old: Array
) -> tuple[Array, Array, Array, Array, Array]:
    r"""E-step of the mixture reformulation of a 3PL / 4PL item for one group (DESIGN.md §15.49).

    Each response comes from one of three latent states, chosen independently of
    :math:`\boldsymbol\theta`: a guess (correct, probability :math:`g`), a slip (incorrect,
    probability :math:`1-u`), or an ability-based response (probability :math:`u-g`, correct with
    probability :math:`P^*=\sigma(\mathbf a^\top\boldsymbol\theta+d)`). At the previous iterate
    :math:`\xi'`, the posterior state probabilities at node :math:`q` are

    .. math::
        \omega^{G}_q=\frac{g'}{P'_{1q}},\qquad \omega^{S}_q=\frac{1-u'}{P'_{0q}},

    and the expected state counts are :math:`n_G=\sum_q\bar r_{1q}\omega^G_q`,
    :math:`n_S=\sum_q\bar r_{0q}\omega^S_q`, :math:`s_{1q}=\bar r_{1q}(1-\omega^G_q)` and
    :math:`s_{0q}=\bar r_{0q}(1-\omega^S_q)` (correct / incorrect ability-based responses),
    :math:`n_A=\sum_q(s_{1q}+s_{0q})`. Zheng, Meng, Guo & Liu (2018) for the 3PL; the slip state
    extends it to the 4PL.

    Returns ``(n_G, n_S, n_A, s_1, s_0)``.
    """
    nf = kernel.n_factors
    g_old, u_old = old[nf + 1], old[nf + 2]
    log_p = kernel.log_prob(nodes, old)  # (Q, 2)
    has_g = g_old > 0
    has_s = u_old < 1
    w_guess = jnp.where(has_g, jnp.exp(jnp.log(jnp.where(has_g, g_old, 1.0)) - log_p[:, 1]), 0.0)
    w_slip = jnp.where(
        has_s, jnp.exp(jnp.log(jnp.where(has_s, 1.0 - u_old, 1.0)) - log_p[:, 0]), 0.0
    )
    s1 = r[1] * (1.0 - w_guess)
    s0 = r[0] * (1.0 - w_slip)
    n_g = jnp.sum(r[1] * w_guess)
    n_s = jnp.sum(r[0] * w_slip)
    return n_g, n_s, jnp.sum(s1 + s0), s1, s0


def _mixture_item_q(
    kernel: FourPLKernel, nodes: Array, r: Array, params: Array, old: Array
) -> Array:
    r"""Return the expected complete-data log-likelihood of the mixture reformulation (§15.49).

    .. math::
        Q^{\mathrm{mix}}(\xi\mid\xi') = n_G\log g + n_S\log(1-u) + n_A\log(u-g)
        + \sum_q\big[s_{1q}\log\sigma(z_q)+s_{0q}\log\sigma(-z_q)\big],
        \qquad z_q=\mathbf a^\top\boldsymbol\theta_q+d,

    with the counts of :func:`_mixture_counts` at :math:`\xi'`. The asymptote part and the
    weighted 2PL part are separate, and both are concave. At :math:`\xi=\xi'` its gradient equals
    that of :func:`_item_q`, so both M-steps have the same fixed points (Zheng et al., 2018).
    """
    n_g, n_s, n_a, s1, s0 = _mixture_counts(kernel, nodes, r, jax.lax.stop_gradient(old))
    nf = kernel.n_factors
    d, g, u = params[nf], params[nf + 1], params[nf + 2]
    z = _linear_predictor(nodes, params[:nf], nf) + d
    asym = _n_log(n_g, g) + _n_log(n_s, 1.0 - u) + _n_log(n_a, u - g)
    valid = (g >= 0) & (u <= 1) & (u > g)
    q = asym + jnp.sum(s1 * jax.nn.log_sigmoid(z) + s0 * jax.nn.log_sigmoid(-z))
    return jnp.where(valid, q, jnp.nan)


def _mixture_asymptote_start(
    kernel: FourPLKernel,
    nodes: Array,
    r: Array,
    xi_old: Array,
    loc: Array,
    u0: Array,
    free: Array,
    lo: Array,
    hi: Array,
) -> Array:
    r"""Closed-form asymptote update of the mixture M-step for one item (DESIGN.md §15.49).

    With the state counts summed over the groups that share a slot,
    :math:`\hat g=n_G/N` and :math:`\hat u=1-n_S/N` (:math:`N=n_G+n_S+n_A`) when both asymptotes
    are free; with :math:`u` fixed, :math:`\hat g=u\,n_G/(n_G+n_A)`; with :math:`g` fixed,
    :math:`\hat u=(n_A+g\,n_S)/(n_A+n_S)` (Zheng et al., 2018). Slopes and intercepts keep their
    previous values. When the groups sharing a slot have different fixed values of the other
    asymptote, their mean is used; the caller keeps this start only if it does not lower the
    item objective, and the Newton steps that follow finish the update.
    """
    nf = kernel.n_factors
    gi, ui = nf + 1, nf + 2
    counts = jax.vmap(lambda rg, pg: jnp.stack(_mixture_counts(kernel, nodes, rg, pg)[:3]))(
        r, xi_old
    )  # (G, 3): n_G, n_S, n_A
    n_slots = u0.shape[0]
    slots = jnp.arange(n_slots)

    def per_slot(col: int) -> tuple[Array, Array]:
        member = (loc[:, col][:, None] == slots[None, :]) & (loc[:, col] >= 0)[:, None]  # (G, S)
        return member.astype(counts.dtype).T @ counts, member.any(axis=0)

    tot_g, is_g = per_slot(gi)
    tot_u, is_u = per_slot(ui)
    g_free_any = jnp.any(loc[:, gi] >= 0)
    u_free_any = jnp.any(loc[:, ui] >= 0)
    # Mean over groups of the other asymptote, for slots whose partner is fixed.
    mean_u = jnp.mean(xi_old[:, ui])
    mean_g = jnp.mean(xi_old[:, gi])
    ng, ns, na = tot_g[:, 0], tot_g[:, 1], tot_g[:, 2]
    g_new = jnp.where(u_free_any, ng / (ng + ns + na), mean_u * ng / (ng + na))
    ng, ns, na = tot_u[:, 0], tot_u[:, 1], tot_u[:, 2]
    u_new = jnp.where(g_free_any, 1.0 - ns / (ng + ns + na), (na + mean_g * ns) / (na + ns))
    # Strictly inside the box so that the Newton steps (and their logit transform) are defined.
    margin = 1e-10 * (hi - lo)
    out = jnp.where(is_g & free, jnp.clip(g_new, lo + margin, hi - margin), u0)
    out = jnp.where(is_u & free, jnp.clip(u_new, lo + margin, hi - margin), out)
    return jnp.where(jnp.isfinite(out), out, u0)


ItemSubset = tuple[np.ndarray | None, bool]
"""Static ``(positions, pooled)`` of a family's items; ``None`` positions mean every item."""


def _item_subsets(fam: FamilyBlock) -> list[ItemSubset]:
    """Split a family's items into the invariant (pooled) and per-group subsets (§26.9).

    Positions are static NumPy arrays; a subset covering the whole family has ``None``
    positions so the common cases (no or every item invariant) need no gather.
    """
    flags = np.asarray(fam.invariant, dtype=bool)
    if not flags.any():
        return [(None, False)]
    if flags.all():
        return [(None, True)]
    return [(np.flatnonzero(flags), True), (np.flatnonzero(~flags), False)]


def _pool_groups(r_items: Array, local: Array, fixed: Array) -> tuple[Array, Array, Array]:
    r"""Sum invariant items' expected counts over groups and keep one group's layout (§26.9).

    For an item whose parameters :math:`\xi_j` are the same in every group,

    .. math::
        \sum_g\sum_{q,k}\bar r_{gjkq}\log P_{jk}(\theta_q;\xi_j)
        =\sum_{q,k}\Big(\sum_g\bar r_{gjkq}\Big)\log P_{jk}(\theta_q;\xi_j),

    so its objective is evaluated once instead of :math:`G` times. Inputs are item-major
    ``(J, G, ...)``; outputs keep a group axis of length 1.
    """
    return jnp.sum(r_items, axis=1, keepdims=True), local[:, :1], fixed[:, :1]


def _coupled_masks(prob: CompiledProblem) -> list[Array]:
    """Per family, ``(J_f,)`` mask of the items solved jointly, outside the item-wise ``vmap``.

    The items of a :class:`CoupledBlock` and those of a :class:`CopulaBlock` (DESIGN.md §40.5).
    """
    masks = [jnp.zeros(fam.columns.shape, dtype=jnp.bool_) for fam in prob.families]
    for block in prob.coupled:
        for mem in block.members:
            masks[mem.family] = masks[mem.family].at[mem.positions].set(True)
    for testlet in prob.copulas:
        for f, pos in zip(testlet.member_family, testlet.member_position, strict=True):
            masks[f] = masks[f].at[pos].set(True)
    return masks


def _testlet_nodes(prob: CompiledProblem, block: CopulaBlock) -> Array:
    """``(Q, D)`` nodes of a testlet: the shared grid, or the grid of its block (§17.1, §40.3)."""
    if prob.reduction is None:
        return prob.nodes
    return prob.reduction.block_nodes[block.grid_block]


def _testlet_q(prob: CompiledProblem, eta: Array, block: CopulaBlock, c_bar: Array) -> Array:
    r"""Return a testlet's part of :math:`Q(\eta\mid\eta')` (DESIGN.md §40.5).

    .. math::
        Q_c(\eta)=\sum_g\sum_q\sum_u\bar r_{gcuq}\log P_c(u\mid\boldsymbol\theta_q;\eta)

    with ``c_bar`` the ``(G, U, Q)`` expected counts of its sub-patterns (Braeken, Tuerlinckx &
    De Boeck, 2007, with the EM algorithm of Bock & Aitkin, 1981).
    """
    deltas = _expand(eta, block.fixed_delta, block.delta_free_index)  # (G,)
    nodes = _testlet_nodes(prob, block)
    total = jnp.zeros((), dtype=nodes.dtype)
    for g in range(prob.n_groups):
        members = []
        for f, pos in zip(block.member_family, block.member_position, strict=True):
            fam = prob.families[f]
            xi = _expand(eta, fam.fixed_values[g, pos], fam.free_index[g, pos])
            members.append(fam.kernel.log_prob(nodes, xi))
        total = total + jnp.sum(c_bar[g] * _copula_log_probs(block, members, deltas[g]))
    return total


def _m_step_copulas(
    prob: CompiledProblem,
    eta: Array,
    new_eta: Array,
    counts: ExpectedCounts,
    n_steps: int,
    unconstrained: bool = False,
) -> Array:
    r"""Joint masked Newton per testlet with a copula (DESIGN.md §40.5).

    For testlet :math:`c` with vector :math:`u_c` (the free parameters of its items and its
    dependence parameter), maximizes

    .. math::
        Q_c(u_c)=\sum_g\sum_q\sum_u\bar r_{gcuq}\log P_c(u\mid\theta_q;u_c^{(g)})
        +\sum_s\log\pi(u_{cs}),

    the part of :math:`Q(\eta\mid\eta')` that depends on :math:`u_c` (:func:`_testlet_q`).
    Reads ``u_c`` from ``eta`` and writes it into ``new_eta``. A testlet that shares a parameter
    with another testlet or with an item outside it is solved with them by
    :func:`_m_step_coupled` instead.
    """
    in_component = {t for block in prob.coupled for t in block.testlets}
    for index, (block, c) in enumerate(zip(prob.copulas, counts.c, strict=True)):
        fids = block.slot_free_index
        if index in in_component or fids.shape[0] == 0:  # static
            continue
        kind = prob.priors.kind[fids]
        p1 = prob.priors.param1[fids]
        p2 = prob.priors.param2[fids]

        def testlet_q(
            v: Array,
            blk: CopulaBlock = block,
            c_bar: Array = c,
            slots: Array = fids,
            sk: Array = kind,
            sp1: Array = p1,
            sp2: Array = p2,
        ) -> Array:
            q_lik = _testlet_q(prob, eta.at[slots].set(v), blk, c_bar)
            return q_lik + jnp.sum(eval_log_prior(v, sk, sp1, sp2))

        u_new = newton_ascent(
            testlet_q,
            eta[fids],
            jnp.ones(fids.shape, dtype=jnp.bool_),
            block.slot_lower,
            block.slot_upper,
            n_steps,
            unconstrained=unconstrained,
        )
        new_eta = new_eta.at[fids].set(u_new)
    return new_eta


def _m_step_coupled(
    prob: CompiledProblem,
    eta: Array,
    new_eta: Array,
    counts: ExpectedCounts,
    n_steps: int,
    unconstrained: bool = False,
) -> Array:
    r"""Joint masked Newton per component of items linked across items (DESIGN.md §16.1).

    For component :math:`c` with free vector :math:`u_c`, maximizes

    .. math::
        Q_c(u_c)=\sum_{j\in c}\sum_g\sum_q\sum_k\bar r_{gjkq}
        \log P_{jk}(\theta_q;\xi_j^{(g)}(u_c))+\sum_s\log\pi(u_{cs}),

    the part of :math:`Q(\eta\mid\eta')` (Bock & Aitkin, 1981; Dempster, Laird & Rubin, 1977)
    that depends on :math:`u_c`, with every prior counted once. Reads ``u_c`` from ``eta`` (the
    previous iterate) and writes it into ``new_eta``. A component may hold testlets with a
    copula (``CoupledBlock.testlets``): their parts :math:`Q_c` of :func:`_testlet_q` are added,
    so parameters shared between testlets, or between a testlet and other items, get one
    update from the sum of the contributions (DESIGN.md §40.5).
    """
    n_group = _group_node_counts(prob, counts)
    for block in prob.coupled:
        fids = block.slot_free_index
        u0 = eta[fids]
        kind = prob.priors.kind[fids]
        p1 = prob.priors.param1[fids]
        p2 = prob.priors.param2[fids]

        def coupled_q(
            v: Array,
            blk: CoupledBlock = block,
            slots: Array = fids,
            sk: Array = kind,
            sp1: Array = p1,
            sp2: Array = p2,
        ) -> Array:
            total = jnp.sum(eval_log_prior(v, sk, sp1, sp2))
            if blk.testlets:
                eta_v = eta.at[slots].set(v)
                for t in blk.testlets:
                    total = total + _testlet_q(prob, eta_v, prob.copulas[t], counts.c[t])
            for mem in blk.members:
                fam = prob.families[mem.family]
                fix_m = fam.fixed_values[:, mem.positions]  # (G, n, P_f)
                xi = _local_to_xi(v, mem.local_index, fix_m)  # (G, n, P_f)
                moments = counts.m[mem.family] if counts.m else None
                if moments is not None:

                    def by_moments(t: Array, n: Array, pj: Array, fam: FamilyBlock = fam) -> Array:
                        return _moment_item_q(fam, prob.nodes, t, n, pj)

                    over_items = jax.vmap(by_moments, in_axes=(0, None, 0))
                    total = total + jnp.sum(
                        jax.vmap(over_items)(moments[:, mem.positions], n_group, xi)
                    )
                    continue
                r_m = counts.r[mem.family][:, mem.positions]  # (G, n, K, Q)
                nodes, axis = _family_nodes(prob, mem.family)
                if axis is not None:
                    nodes = nodes[mem.positions]

                def per_item(rj: Array, pj: Array, x: Array, k: ItemKernel = fam.kernel) -> Array:
                    return _item_q(k, x, rj, pj)

                per_group = jax.vmap(per_item, in_axes=(0, 0, axis))
                total = total + jnp.sum(jax.vmap(per_group, in_axes=(0, 0, None))(r_m, xi, nodes))
            return total

        mask = jnp.ones(fids.shape, dtype=jnp.bool_)
        u_new = newton_ascent(
            coupled_q,
            u0,
            mask,
            block.slot_lower,
            block.slot_upper,
            n_steps,
            unconstrained=unconstrained,
        )
        new_eta = new_eta.at[fids].set(u_new)
    return new_eta


def _m_step_items(
    prob: CompiledProblem,
    eta: Array,
    counts: ExpectedCounts,
    n_steps: int,
    unconstrained: bool = False,
    mixture: bool = False,
) -> Array:
    """Item-wise masked Newton M-step, then the coupled components (DESIGN.md §4.3, §14.2, §16.1).

    Items in a :class:`CoupledBlock` are held in the item-wise ``vmap`` and solved jointly by
    :func:`_m_step_coupled`. With ``mixture=True`` (``BAEM(asymptote_m_step="mixture")``), the
    item-wise step of 3PL / 4PL items maximizes the mixture objective of :func:`_mixture_item_q`
    instead, starting from the closed-form asymptotes (DESIGN.md §15.49); coupled items keep
    the usual objective.
    """
    new_eta = eta
    n_group = _group_node_counts(prob, counts)
    coupled_masks = _coupled_masks(prob)
    for f, (fam, r, cmask) in enumerate(zip(prob.families, counts.r, coupled_masks, strict=True)):
        nodes, axis = _family_nodes(prob, f)
        u0 = _expand(eta, jnp.zeros(fam.slot_free_index.shape, eta.dtype), fam.slot_free_index)
        slot_free = fam.slot_free_index >= 0
        if eta.shape[0] == 0:
            slot_kind = jnp.full(fam.slot_free_index.shape, PRIOR_NONE, dtype=jnp.int32)
            slot_p1 = jnp.zeros(fam.slot_free_index.shape, dtype=eta.dtype)
            slot_p2 = jnp.ones(fam.slot_free_index.shape, dtype=eta.dtype)
        else:
            safe_fid = jnp.maximum(fam.slot_free_index, 0)
            slot_kind = jnp.where(slot_free, prob.priors.kind[safe_fid], PRIOR_NONE)
            slot_p1 = jnp.where(slot_free, prob.priors.param1[safe_fid], 0.0)
            slot_p2 = jnp.where(slot_free, prob.priors.param2[safe_fid], 1.0)
        use_mixture = mixture and isinstance(fam.kernel, FourPLKernel)
        moments = counts.m[f] if counts.m else None
        by_moments = moments is not None
        # (J_f, G, K, Q) expected counts, or (J_f, G, K - 1, D + 1) moments (§4.2)
        r_items = jnp.swapaxes(r if moments is None else moments, 0, 1)
        local = jnp.swapaxes(fam.local_index, 0, 1)  # (J_f, G, P_f)
        fixed = jnp.swapaxes(fam.fixed_values, 0, 1)

        def solve_item(
            rj: Array,
            loc: Array,
            fix: Array,
            u: Array,
            free: Array,
            lo: Array,
            hi: Array,
            sk: Array,
            sp1: Array,
            sp2: Array,
            x: Array,
            n: Array,
            fam: FamilyBlock = fam,
            use_mixture: bool = use_mixture,
            by_moments: bool = by_moments,
        ) -> Array:
            k = fam.kernel
            if not use_mixture:

                def q_item(v: Array) -> Array:
                    xi = _local_to_xi(v, loc, fix)  # (G, P_f)
                    if by_moments:
                        q_g = jax.vmap(lambda t, ng, pg: _moment_item_q(fam, x, t, ng, pg))(
                            rj, n, xi
                        )
                    else:
                        q_g = jax.vmap(lambda rg, pg: _item_q(k, x, rg, pg))(rj, xi)
                    return jnp.sum(q_g) + jnp.sum(eval_log_prior(v, sk, sp1, sp2))

                return newton_ascent(q_item, u, free, lo, hi, n_steps, unconstrained=unconstrained)

            # Mixture reformulation (DESIGN.md §15.49): closed-form asymptotes, then Newton on the
            # separable objective, which leaves an exact closed-form asymptote where it is.
            assert isinstance(k, FourPLKernel)
            kern: FourPLKernel = k
            xi_old = _local_to_xi(u, loc, fix)

            def q_mix(v: Array) -> Array:
                xi = _local_to_xi(v, loc, fix)
                q_lik = jnp.sum(
                    jax.vmap(lambda rg, pg, og: _mixture_item_q(kern, x, rg, pg, og))(
                        rj, xi, xi_old
                    )
                )
                return q_lik + jnp.sum(eval_log_prior(v, sk, sp1, sp2))

            start = _mixture_asymptote_start(kern, x, rj, xi_old, loc, u, free, lo, hi)
            # Keep the closed form only if it does not lower the objective (priors, unequal fixed
            # partners), so that the M-step stays a generalized EM step.
            start = jnp.where(q_mix(start) >= q_mix(u), start, u)
            return newton_ascent(q_mix, start, free, lo, hi, n_steps, unconstrained=unconstrained)

        item_args = (
            r_items,
            local,
            fixed,
            u0,
            slot_free & ~cmask[:, None],
            fam.slot_lower,
            fam.slot_upper,
            slot_kind,
            slot_p1,
            slot_p2,
        )
        solve_items: Callable[..., Array] = jax.vmap(solve_item, in_axes=(0,) * 10 + (axis, None))
        for idx, pooled in _item_subsets(fam):
            args: tuple[Array, ...] = item_args if idx is None else tuple(a[idx] for a in item_args)
            if pooled:
                args = _pool_groups(*args[:3]) + args[3:]
            x = nodes if axis is None or idx is None else nodes[idx]
            u_new = solve_items(*args, x, n_group)
            fids = fam.slot_free_index if idx is None else fam.slot_free_index[idx]
            new_eta = _scatter(new_eta, u_new, fids)
    if prob.coupled:
        new_eta = _m_step_coupled(prob, eta, new_eta, counts, n_steps, unconstrained)
    if prob.copulas:
        new_eta = _m_step_copulas(prob, eta, new_eta, counts, n_steps, unconstrained)
    return new_eta


def _nodes_1d(prob: CompiledProblem) -> Array:
    """``(Q,)`` nodes of a unidimensional problem (EH is unidimensional only)."""
    nodes: Array = prob.nodes[:, 0] if prob.nodes.ndim == 2 else prob.nodes
    return nodes


def _eh_n_moments(prob: CompiledProblem) -> int:
    """Return the number of reference-group moment constraints (0, 1 or 2; DESIGN §15.34)."""
    lat = prob.latent
    return 2 if lat.standardize_var else (1 if lat.standardize_mean else 0)


def _eh_weights_update(prob: CompiledProblem, counts_or_w: Array) -> Array:
    """Exact EH M-step (or I-projection) for every group: constrained reference, floored focal."""
    w = jax.vmap(eh_project_floor)(counts_or_w, prob.latent.eh_min_weight)
    n_mom = _eh_n_moments(prob)
    if n_mom == 0:
        return w
    w0 = eh_constrained_weights(
        counts_or_w[0], _nodes_1d(prob), prob.latent.eh_min_weight[0], n_mom
    )
    return w.at[0].set(w0)


def _m_step_eh(
    prob: CompiledProblem,
    eta: Array,
    counts: ExpectedCounts,
    n_steps: int,
    unconstrained: bool = False,
    mixture: bool = False,
) -> tuple[Array, Array]:
    """Item Newton M-step + exact (moment-constrained) EH M-step (DESIGN.md §4.4, §15.34)."""
    new_eta = _m_step_items(prob, eta, counts, n_steps, unconstrained, mixture)
    return new_eta, _eh_weights_update(prob, counts.n)


def m_step(
    prob: CompiledProblem,
    eta: Array,
    counts: ExpectedCounts,
    n_steps: int,
    unconstrained: bool = False,
    mixture: bool = False,
) -> Array:
    r"""M-step: item-wise and group-wise masked Newton, ``vmap``-ed (DESIGN.md §4.3, §4.4, §14.2).

    Each item is one Newton block over its local vector, which holds the parameters of all
    groups with across-group equalities merged into shared slots. Item-parameter priors are added
    directly to each item's local objective so the item-wise decomposition is preserved and every
    shared parameter's prior is counted once. Priors of a group's latent mean and variance are added
    to that group's objective, :math:`Q_g^{\mathrm{lat}}+\log\pi(\mu_g)+\log\pi(\sigma_g^2)`
    (DESIGN.md §53). Groups that share a latent parameter are one Newton block
    (:func:`_m_step_shared_latent`).
    """
    new_eta = _m_step_items(prob, eta, counts, n_steps, unconstrained, mixture)
    red = prob.reduction
    if prob.latent.is_eh or (red is not None and red.n_primary < 2):
        # Bifactor latent parameters are all fixed (compile_problem checks; DESIGN.md §17.1).
        return new_eta

    lat_block = prob.latent
    if prob.covariates is not None:
        return _m_step_regression(prob, new_eta, counts, n_steps, unconstrained)
    lat = _expand(eta, lat_block.fixed_values, lat_block.free_index)
    if red is not None:
        # Two-tier: only the correlations among primary factors can be free (§17.2).
        def solve_reduced(n: Array, x: Array, free: Array, lo: Array, hi: Array) -> Array:
            return newton_ascent(
                lambda p: _reduced_latent_q(red, n, p),
                x,
                free,
                lo,
                hi,
                n_steps,
                unconstrained=unconstrained,
            )

        lat_reduced = jax.vmap(solve_reduced)(
            counts.n, lat, lat_block.free_index >= 0, lat_block.lower, lat_block.upper
        )
        return _scatter(new_eta, lat_reduced, lat_block.free_index)
    deg = _latent_kind(lat_block)
    lat_index = lat_block.free_index
    if lat_block.shared_groups is not None:
        new_eta = _m_step_shared_latent(prob, new_eta, counts, n_steps, unconstrained)
        lat_index = lat_index.at[lat_block.shared_groups].set(-1)  # already solved

    lat_free = lat_index >= 0
    if eta.shape[0] == 0:
        return new_eta
    fids = jnp.where(lat_free, lat_index, 0)
    kind = jnp.where(lat_free, prob.priors.kind[fids], PRIOR_NONE)
    param1, param2 = prob.priors.param1[fids], prob.priors.param2[fids]

    def solve_group(
        n: Array, x: Array, free: Array, lo: Array, hi: Array, k: Array, p1: Array, p2: Array
    ) -> Array:
        return newton_ascent(
            lambda p: (
                _latent_q(prob.nodes, prob.node_log_base, n, p, deg)
                + jnp.sum(eval_log_prior(p, k, p1, p2))
            ),
            x,
            free,
            lo,
            hi,
            n_steps,
            unconstrained=unconstrained,
        )

    lat_new = jax.vmap(solve_group)(
        counts.n, lat, lat_free, lat_block.lower, lat_block.upper, kind, param1, param2
    )
    return _scatter(new_eta, lat_new, lat_index)


def _m_step_shared_latent(
    prob: CompiledProblem, eta: Array, counts: ExpectedCounts, n_steps: int, unconstrained: bool
) -> Array:
    r"""Latent M-step of the groups that share latent parameters: one joint Newton (§4.4).

    Maximizes :math:`\sum_{g\in S}Q_g^{\mathrm{lat}}(\eta)` over the distinct free latent
    parameters of the groups :math:`S` (``shared_groups``). Solving each group on its own would
    give one ``free_id`` several values, none of which maximizes the sum. The log prior of each
    distinct parameter is added once (§53).
    """
    lat_block = prob.latent
    groups, slots = lat_block.shared_groups, lat_block.shared_slots
    assert groups is not None and slots is not None
    assert lat_block.shared_lower is not None and lat_block.shared_upper is not None
    fixed, index, n = lat_block.fixed_values[groups], lat_block.free_index[groups], counts.n[groups]
    deg = _latent_kind(lat_block)
    priors = prob.priors
    kind, param1, param2 = priors.kind[slots], priors.param1[slots], priors.param2[slots]

    def objective(values: Array) -> Array:
        params = _expand(eta.at[slots].set(values), fixed, index)
        q_lat = jax.vmap(lambda n_g, p: _latent_q(prob.nodes, prob.node_log_base, n_g, p, deg))(
            n, params
        )
        return jnp.sum(q_lat) + jnp.sum(eval_log_prior(values, kind, param1, param2))

    new_values = newton_ascent(
        objective,
        eta[slots],
        jnp.ones(slots.shape, dtype=bool),
        lat_block.shared_lower,
        lat_block.shared_upper,
        n_steps,
        unconstrained=unconstrained,
    )
    return eta.at[slots].set(new_values)


def _m_step_regression(
    prob: CompiledProblem, eta: Array, counts: ExpectedCounts, n_steps: int, unconstrained: bool
) -> Array:
    r"""Latent-regression M-step: masked Newton on all free ``(mean, var, beta)`` jointly (§34).

    Maximizes :math:`\sum_p\sum_q c_ph_{pq}\log w_{pq}(\mu_{g(p)},\sigma^2_{g(p)},
    \boldsymbol\beta_{g(p)})` with :math:`w_{pq}` of :func:`_regression_log_weights` over the
    distinct free latent slots of every group, so coefficients shared across groups
    (§34.11) are one coordinate. Without the grid normalization this is the weighted
    least-squares update of Mislevy (1985); with it, the objective is the exact latent part of
    :math:`Q`, so EM stays monotone. ``eta`` holds the updated item parameters.
    """
    lat_block = prob.latent
    slots = lat_block.regression_slots
    assert slots is not None
    assert lat_block.regression_lower is not None and lat_block.regression_upper is not None
    if slots.shape[0] == 0:
        return eta

    def objective(values: Array) -> Array:
        return jnp.sum(counts.n * _regression_log_weights(prob, eta.at[slots].set(values)))

    new_values = newton_ascent(
        objective,
        eta[slots],
        jnp.ones(slots.shape, dtype=bool),
        lat_block.regression_lower,
        lat_block.regression_upper,
        n_steps,
        unconstrained=unconstrained,
    )
    return eta.at[slots].set(new_values)


class EMResult(NamedTuple):
    """Output of :func:`em` and :func:`squarem`.

    History arrays have length ``max_iter``; entries past ``n_iter`` are NaN (for float arrays),
    0 (for ``em_eval_history``), or False (for ``safeguard_history``).
    """

    eta: Array
    eh_weights: Array
    n_iter: Array
    converged: Array
    loglik: Array
    log_posterior: Array
    loglik_history: Array
    log_posterior_history: Array
    change_history: Array
    n_em_evaluations: Array
    em_eval_history: Array
    safeguard_history: Array
    n_safeguards: Array
    eta_history: Array | None = None
    """``(max_iter, n_free)`` free parameters per iteration with ``track=True``, else ``None``."""


_SQUAREM_MAX_BACKTRACK = 10
"""Maximum halvings of ``alpha`` towards ``-1`` before falling back to ``theta_2``."""


class _SquaremEHState(NamedTuple):
    """Loop state of :func:`_squarem_eh`: :class:`_SquaremState` plus the EH weights."""

    eta: Array
    eh_w: Array
    x: Array
    x_w: Array
    phase: Array
    theta1: Array
    w1: Array
    counts: ExpectedCounts
    ll0: Array
    lp0: Array
    fired: Array
    it: Array
    change: Array
    n_evals: Array
    n_safe: Array
    ll_hist: Array
    lp_hist: Array
    ch_hist: Array
    ev_hist: Array
    sf_hist: Array


_PhaseOut = tuple[Array, Array, Array, Array, Array, Array, Array, ExpectedCounts]
"""EH phase outputs: next ``(x, x_w, phase)``, ``fired``, accepted ``(eta, w)``, evaluations and
the expected counts for phase 2."""


_SquaremPhaseOut = tuple[Array, Array, Array, Array, Array, ExpectedCounts]
"""Phase outputs: next ``(x, phase)``, ``fired``, accepted ``eta``, evaluations, phase-2 counts."""


class _SquaremState(NamedTuple):
    r"""Loop state of :func:`squarem`: one M-step per pass (DESIGN.md §28.1, §15.12).

    ``phase`` 0, 1, 2 is the EM map evaluation about to run: :math:`F(\theta_0)`,
    :math:`F(\theta_1)` or the stabilizing :math:`F(\theta')`; ``x`` is its input and ``eta``
    the iterate :math:`\theta_0` of the current SQUAREM iteration. ``counts`` holds the expected
    counts of the E-step at an accepted :math:`\theta'`, so that phase 2 runs only the M-step.
    """

    eta: Array
    x: Array
    phase: Array
    theta1: Array
    counts: ExpectedCounts
    ll0: Array
    lp0: Array
    fired: Array
    it: Array
    change: Array
    n_evals: Array
    n_safe: Array
    ll_hist: Array
    lp_hist: Array
    ch_hist: Array
    ev_hist: Array
    sf_hist: Array
    eta_hist: Array | None = None


def _zero_counts(prob: CompiledProblem, eta: Array) -> ExpectedCounts:
    """Zero :class:`ExpectedCounts` of the shape the EM loops' E-step returns (not evaluated)."""
    shapes = jax.eval_shape(lambda e: e_step(prob, e)[0], eta)
    zeros: ExpectedCounts = jax.tree.map(lambda sd: jnp.zeros(sd.shape, sd.dtype), shapes)
    return zeros


def _eta_bounds(prob: CompiledProblem, eta: Array) -> tuple[Array, Array]:
    """Per-coordinate ``(lower, upper)`` bounds of ``eta`` from the M-step blocks (§15.12)."""
    lo = jnp.full_like(eta, -jnp.inf)
    hi = jnp.full_like(eta, jnp.inf)
    for fam in prob.families:
        lo = _scatter(lo, fam.slot_lower, fam.slot_free_index)
        hi = _scatter(hi, fam.slot_upper, fam.slot_free_index)
    lo = _scatter(lo, prob.latent.lower, prob.latent.free_index)
    hi = _scatter(hi, prob.latent.upper, prob.latent.free_index)
    return lo, hi


def _with_eh_weights(prob: CompiledProblem, eh_weights: Array) -> CompiledProblem:
    """Return ``prob`` with ``latent.eh_weights`` replaced (static fields unchanged)."""
    return replace(prob, latent=replace(prob.latent, eh_weights=eh_weights))


def _report(
    on_iteration: Callable[..., None] | None,
    it: Array,
    loglik: Array,
    log_posterior: Array,
    change: Array,
    n_evals: Array,
) -> None:
    """Send one EM iteration to the host (DESIGN.md §33); traces to nothing without a callback."""
    if on_iteration is not None:
        jax.debug.callback(on_iteration, it, loglik, log_posterior, change, n_evals, ordered=True)


def _nan_rows(max_iter: int, eta0: Array) -> Array:
    """Empty ``(max_iter, n_free)`` buffer of the parameter trace (DESIGN.md §51.7)."""
    return jnp.full((max_iter, eta0.shape[0]), jnp.nan, dtype=eta0.dtype)


def em(
    prob: CompiledProblem,
    eta0: Array,
    *,
    tol: float,
    max_iter: int,
    n_newton: int,
    unconstrained: bool = False,
    mixture: bool = False,
    on_iteration: Callable[..., None] | None = None,
    track: bool = False,
) -> EMResult:
    """Bock–Aitkin EM in a ``lax.while_loop`` (DESIGN.md §4.6, §4.7).

    ``loglik_history[t]`` and ``log_posterior_history[t]`` are evaluated at the parameters entering
    iteration ``t``; ``change_history[t]`` is the maximum absolute parameter change made by
    iteration ``t``. EM is monotone in the log posterior (which equals the log-likelihood without
    priors). ``on_iteration`` (static; a module-level function) receives
    ``(iteration, loglik, log_posterior, change, n_em_evaluations)`` after each iteration through
    ``jax.debug.callback`` (DESIGN.md §33). With the static ``track=True`` the loop state carries
    one more array, the free parameters produced by each iteration (``EMResult.eta_history``,
    DESIGN.md §51.7); without it the state and the compiled program are unchanged.
    """
    nan_hist = jnp.full((max_iter,), jnp.nan, dtype=eta0.dtype)
    eval_hist = jnp.zeros((max_iter,), dtype=jnp.int32)
    safe_hist = jnp.zeros((max_iter,), dtype=jnp.bool_)
    one = jnp.asarray(1, dtype=jnp.int32)
    is_eh = prob.latent.is_eh
    if track and is_eh:
        raise ValueError("track=True is not available for an empirical-histogram latent.")

    def cond(state: tuple[Array, ...]) -> Array:
        it, change = state[2], state[3]
        return (it < max_iter) & (change >= tol)

    def body(state: tuple[Array, ...]) -> tuple[Array, ...]:
        eta, eh_w, it, _, ll_hist, lp_hist, ch_hist, ev_hist = state[:8]
        prob_t = _with_eh_weights(prob, eh_w) if is_eh else prob
        counts, ll = e_step(prob_t, eta)
        lp = ll + log_prior(prob_t, eta)
        if is_eh:
            new_eta, new_w = _m_step_eh(prob_t, eta, counts, n_newton, unconstrained, mixture)
            change = jnp.maximum(
                jnp.max(jnp.abs(new_eta - eta), initial=0.0),
                jnp.max(jnp.abs(new_w - eh_w), initial=0.0),
            )
        else:
            new_eta = m_step(prob, eta, counts, n_newton, unconstrained, mixture)
            new_w = eh_w
            change = jnp.max(jnp.abs(new_eta - eta), initial=0.0)
        next_it = it + one
        _report(on_iteration, next_it, ll, lp, change, next_it)
        out = (
            new_eta,
            new_w,
            next_it,
            change,
            ll_hist.at[it].set(ll),
            lp_hist.at[it].set(lp),
            ch_hist.at[it].set(change),
            ev_hist.at[it].set(next_it),
        )
        return (*out, state[8].at[it].set(new_eta)) if track else out

    init: tuple[Array, ...] = (
        eta0,
        prob.latent.eh_weights,
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(jnp.inf, eta0.dtype),
        nan_hist,
        nan_hist,
        nan_hist,
        eval_hist,
    )
    if track:
        init = (*init, _nan_rows(max_iter, eta0))
    final = jax.lax.while_loop(cond, body, init)
    eta, eh_w, n_iter, change, ll_hist, lp_hist, ch_hist, ev_hist = final[:8]
    prob_fin = _with_eh_weights(prob, eh_w) if is_eh else prob
    final_ll = _em_loglik(prob_fin, eta)
    return EMResult(
        eta=eta,
        eh_weights=eh_w,
        n_iter=n_iter,
        converged=change < tol,
        loglik=final_ll,
        log_posterior=final_ll + log_prior(prob_fin, eta),
        loglik_history=ll_hist,
        log_posterior_history=lp_hist,
        change_history=ch_hist,
        n_em_evaluations=n_iter,
        em_eval_history=ev_hist,
        safeguard_history=safe_hist,
        n_safeguards=jnp.asarray(0, dtype=jnp.int32),
        eta_history=final[8] if track else None,
    )


def _eh_pack(eta: Array, eh_w: Array) -> Array:
    r"""Pack ``(eta, sqrt(eh_w))`` for SQUAREM on the square-root weight scale (DESIGN.md §15.36).

    :math:`z_{gq}=\sqrt{w_{gq}}` makes the multinomial Fisher information isotropic
    (:math:`4I`), so near-empty nodes, which barely affect the likelihood, do not dominate the
    SQUAREM step length as they do on the log scale.
    """
    return jnp.concatenate([eta, jnp.sqrt(eh_w).ravel()])


def _eh_unpack(
    prob: CompiledProblem, vec: Array, n_free: int, n_groups: int, n_nodes: int
) -> tuple[Array, Array]:
    r"""Unpack a SQUAREM vector: :math:`w\propto z^2`, then project onto the feasible weights."""
    eta = vec[:n_free]
    z = vec[n_free:].reshape((n_groups, n_nodes))
    w_sq = z * z
    w = _eh_weights_update(prob, w_sq / jnp.sum(w_sq, axis=1, keepdims=True))
    n_mom = _eh_n_moments(prob)
    if n_mom > 0:
        # A candidate whose I-projection misses the moment constraints (dual optimum on the
        # boundary, DESIGN.md §15.34) is made NaN so the SQUAREM safeguard rejects it.
        nodes = _nodes_1d(prob)
        moments = jnp.stack([jnp.ones_like(nodes), nodes, nodes**2])[: n_mom + 1] @ w[0]
        target = jnp.asarray([1.0, 0.0, 1.0], dtype=w.dtype)[: n_mom + 1]
        ok = jnp.max(jnp.abs(moments - target)) < 1e-10
        w = jnp.where(ok, w, jnp.nan)
    return eta, w


def _squarem_eh(
    prob: CompiledProblem,
    eta0: Array,
    *,
    tol: float,
    max_iter: int,
    n_newton: int,
    unconstrained: bool = False,
    mixture: bool = False,
    on_iteration: Callable[..., None] | None = None,
) -> EMResult:
    """SQUAREM scheme S3 on ``(eta, sqrt(w))`` for EH models (DESIGN.md §15.36)."""
    lower, upper = _eta_bounds(prob, eta0)
    n_free = eta0.shape[0]
    n_groups = prob.n_groups
    n_nodes = prob.nodes.shape[0]

    nan_hist = jnp.full((max_iter,), jnp.nan, dtype=eta0.dtype)
    eval_hist = jnp.zeros((max_iter,), dtype=jnp.int32)
    safe_hist = jnp.zeros((max_iter,), dtype=jnp.bool_)
    zero = jnp.asarray(0, dtype=jnp.int32)
    one = jnp.asarray(1, dtype=jnp.int32)
    two = jnp.asarray(2, dtype=jnp.int32)
    three = jnp.asarray(3, dtype=jnp.int32)
    nan_scalar = jnp.asarray(jnp.nan, eta0.dtype)

    def _in_bounds(cand: Array) -> Array:
        eta_c = cand[:n_free]
        z_c = cand[n_free:]
        items_ok = jnp.all(jnp.isfinite(eta_c) & (eta_c > lower) & (eta_c < upper))
        return items_ok & jnp.all(jnp.isfinite(z_c)) & jnp.any(z_c != 0.0)

    def cond(state: _SquaremEHState) -> Array:
        return (state.phase != 0) | ((state.it < max_iter) & (state.change >= tol))

    def body(state: _SquaremEHState) -> _SquaremEHState:
        # One M-step per pass, as in :func:`squarem` (DESIGN.md §28.1); phase 2 reuses the
        # E-step of the accepted candidate (§15.12).
        prob_x = _with_eh_weights(prob, state.x_w)

        def _fresh(x: Array) -> tuple[ExpectedCounts, Array, Array]:
            counts_x, ll_x = e_step(prob_x, x)
            return counts_x, ll_x, ll_x + log_prior(prob_x, x)

        def _stored(_x: Array) -> tuple[ExpectedCounts, Array, Array]:
            return state.counts, nan_scalar, nan_scalar

        counts, ll, lp = jax.lax.cond(state.phase == 2, _stored, _fresh, state.x)
        y_eta, y_w = _m_step_eh(prob_x, state.x, counts, n_newton, unconstrained, mixture)
        is_first = state.phase == 0
        eta1 = jnp.where(is_first, y_eta, state.theta1)
        w1 = jnp.where(is_first, y_w, state.w1)
        ll0 = jnp.where(is_first, ll, state.ll0)
        lp0 = jnp.where(is_first, lp, state.lp0)
        no = jnp.asarray(False)

        def _after_first(_unused: None) -> _PhaseOut:
            return y_eta, y_w, one, no, state.eta, state.eh_w, zero, state.counts

        def _after_second(_unused: None) -> _PhaseOut:
            eta2, w2 = y_eta, y_w
            lp1, counts1 = lp, counts
            v0 = _eh_pack(state.eta, state.eh_w)
            v1 = _eh_pack(eta1, w1)
            v2 = _eh_pack(eta2, w2)
            r = v1 - v0
            s = v2 - v1
            v = s - r
            r_norm = jnp.sqrt(jnp.sum(r * r))
            v_norm = jnp.sqrt(jnp.sum(v * v))
            has_v = v_norm > 0.0
            raw_alpha = jnp.where(has_v, -r_norm / jnp.where(has_v, v_norm, 1.0), -1.0)
            alpha = jnp.where(jnp.isfinite(raw_alpha), jnp.minimum(raw_alpha, -1.0), -1.0)

            def _trial(cand: Array, delta: Array) -> tuple[Array, Array, Array, ExpectedCounts]:
                """E-step at a candidate (``delta == 0`` is the EM image ``v2``, accepted)."""
                e_c, w_c = _eh_unpack(prob, cand, n_free, n_groups, n_nodes)
                ok_bounds = _in_bounds(cand) & jnp.all(jnp.isfinite(w_c))

                def _evaluate(ew: tuple[Array, Array]) -> tuple[Array, ExpectedCounts]:
                    prob_c = _with_eh_weights(prob, ew[1])
                    counts_c, ll_c = e_step(prob_c, ew[0])
                    lp_c = ll_c + log_prior(prob_c, ew[0])
                    return jnp.isfinite(lp_c) & (lp_c >= lp1), counts_c

                def _out_of_bounds(_ew: tuple[Array, Array]) -> tuple[Array, ExpectedCounts]:
                    return jnp.asarray(False), counts1

                ok, counts_c = jax.lax.cond(ok_bounds, _evaluate, _out_of_bounds, (e_c, w_c))
                return (delta == 0.0) | ok, e_c, w_c, counts_c

            def backtrack_cond(
                bt: tuple[Array, Array, Array, Array, Array, ExpectedCounts],
            ) -> Array:
                k, _, ok, _, _, _ = bt
                return (~ok) & (k <= _SQUAREM_MAX_BACKTRACK)

            def backtrack_body(
                bt: tuple[Array, Array, Array, Array, Array, ExpectedCounts],
            ) -> tuple[Array, Array, Array, Array, Array, ExpectedCounts]:
                k, delta, _, _, _, _ = bt
                cand = v2 - 2.0 * delta * s + (delta * delta) * v
                ok, e_c, w_c, counts_c = _trial(cand, delta)
                next_delta = jnp.where(ok, delta, 0.5 * delta)
                next_k = jnp.where(ok, k, k + one)
                return next_k, next_delta, ok, e_c, w_c, counts_c

            init_bt = (zero, alpha + 1.0, no, eta2, w2, counts1)
            k_out, _, accepted, e_p, w_p, counts_p = jax.lax.while_loop(
                backtrack_cond, backtrack_body, init_bt
            )
            fired = k_out > zero
            # Accepted: the stabilizing M-step F(theta') runs in the next pass (phase 2) from the
            # counts of the accepting E-step. Otherwise theta_2 is accepted directly.
            return (
                jnp.where(accepted, e_p, eta2),
                jnp.where(accepted, w_p, w2),
                jnp.where(accepted, two, zero),
                fired,
                jnp.where(accepted, state.eta, eta2),
                jnp.where(accepted, state.eh_w, w2),
                jnp.where(accepted, zero, two),
                counts_p,
            )

        def _after_third(_unused: None) -> _PhaseOut:
            return y_eta, y_w, zero, no, y_eta, y_w, three, state.counts

        (
            next_x,
            next_x_w,
            next_phase,
            fired_now,
            new_eta,
            new_w,
            evals_added,
            next_counts,
        ) = jax.lax.switch(state.phase, (_after_first, _after_second, _after_third), None)
        fired = state.fired | fired_now
        done = evals_added > zero  # this pass ends the SQUAREM iteration
        it = state.it
        change = jnp.where(
            done,
            jnp.maximum(
                jnp.max(jnp.abs(new_eta - state.eta), initial=0.0),
                jnp.max(jnp.abs(new_w - state.eh_w), initial=0.0),
            ),
            state.change,
        )
        next_evals = state.n_evals + evals_added
        record = jnp.where(done, it, max_iter)  # out-of-range index: dropped
        # Passes that do not end an iteration repeat the last iteration number; the host
        # reporter drops repeats (DESIGN.md §33).
        _report(on_iteration, jnp.where(done, it + one, it), ll0, lp0, change, next_evals)
        return _SquaremEHState(
            eta=new_eta,
            eh_w=new_w,
            x=next_x,
            x_w=next_x_w,
            phase=next_phase,
            theta1=eta1,
            w1=w1,
            counts=next_counts,
            ll0=ll0,
            lp0=lp0,
            fired=jnp.where(done, jnp.asarray(False), fired),
            it=jnp.where(done, it + one, it),
            change=change,
            n_evals=next_evals,
            n_safe=state.n_safe + (done & fired).astype(jnp.int32),
            ll_hist=state.ll_hist.at[record].set(ll0, mode="drop"),
            lp_hist=state.lp_hist.at[record].set(lp0, mode="drop"),
            ch_hist=state.ch_hist.at[record].set(change, mode="drop"),
            ev_hist=state.ev_hist.at[record].set(next_evals, mode="drop"),
            sf_hist=state.sf_hist.at[record].set(fired, mode="drop"),
        )

    w0 = prob.latent.eh_weights
    init = _SquaremEHState(
        eta=eta0,
        eh_w=w0,
        x=eta0,
        x_w=w0,
        phase=zero,
        theta1=eta0,
        w1=w0,
        counts=_zero_counts(prob, eta0),
        ll0=nan_scalar,
        lp0=nan_scalar,
        fired=jnp.asarray(False),
        it=zero,
        change=jnp.asarray(jnp.inf, eta0.dtype),
        n_evals=zero,
        n_safe=zero,
        ll_hist=nan_hist,
        lp_hist=nan_hist,
        ch_hist=nan_hist,
        ev_hist=eval_hist,
        sf_hist=safe_hist,
    )
    out = jax.lax.while_loop(cond, body, init)
    eta, eh_w = out.eta, out.eh_w
    prob_fin = _with_eh_weights(prob, eh_w)
    final_ll = _em_loglik(prob_fin, eta)
    return EMResult(
        eta=eta,
        eh_weights=eh_w,
        n_iter=out.it,
        converged=out.change < tol,
        loglik=final_ll,
        log_posterior=final_ll + log_prior(prob_fin, eta),
        loglik_history=out.ll_hist,
        log_posterior_history=out.lp_hist,
        change_history=out.ch_hist,
        n_em_evaluations=out.n_evals,
        em_eval_history=out.ev_hist,
        safeguard_history=out.sf_hist,
        n_safeguards=out.n_safe,
    )


def squarem(
    prob: CompiledProblem,
    eta0: Array,
    *,
    tol: float,
    max_iter: int,
    n_newton: int,
    unconstrained: bool = False,
    mixture: bool = False,
    on_iteration: Callable[..., None] | None = None,
    track: bool = False,
) -> EMResult:
    r"""SQUAREM-accelerated Bock–Aitkin EM (Varadhan & Roland, 2008, scheme S3; DESIGN §4.6, §4.7).

    Each iteration applies the EM map :math:`F` twice to obtain :math:`\theta_1=F(\theta_0)` and
    :math:`\theta_2=F(\theta_1)`, forms :math:`r=\theta_1-\theta_0`,
    :math:`s=\theta_2-\theta_1`, :math:`v=s-r`, and computes the S3 step length

    .. math::
        \alpha = \min\!\left(-\frac{\lVert r\rVert_2}{\lVert v\rVert_2},\,-1\right),
        \qquad
        \theta'(\alpha) = \theta_0 - 2\alpha r + \alpha^2 v
        = \theta_2 - 2\delta s + \delta^2 v \quad (\delta=\alpha+1\le 0).

    For ``EmpiricalHistogram`` models, EH weights are extrapolated on the square-root scale
    :math:`z=\sqrt w` and mapped back by :math:`w\propto z^2` plus the EH M-step projection
    (DESIGN.md §15.36).
    Monotonicity and feasibility safeguard: if :math:`\theta'(\alpha)` leaves the strict parameter
    bounds ``(lower, upper)`` or gives a non-finite or lower log posterior than
    :math:`\ell_{\mathrm{post}}(\theta_1)` (known from the E-step at :math:`\theta_1`; it is
    :math:`\ge\ell_{\mathrm{post}}(\theta_0)` because EM is monotone), :math:`\alpha` is
    stepped back towards :math:`-1` via :math:`\alpha\leftarrow(\alpha-1)/2` (i.e.
    :math:`\delta\leftarrow\delta/2`) up to ``_SQUAREM_MAX_BACKTRACK`` times. The log posterior of
    a candidate comes from a full E-step, whose expected counts are reused by the stabilizing EM
    step :math:`\theta_{\text{new}}=F(\theta')` of an accepted candidate (3 EM map evaluations;
    DESIGN.md §15.12); if no backtracked candidate is acceptable,
    :math:`\theta_{\text{new}}=\theta_2` is used directly (2 EM map evaluations). Runs entirely
    inside ``lax.while_loop``, one M-step per pass (DESIGN.md §28.1). With the static
    ``track=True`` the accepted iterate of each iteration is kept in ``EMResult.eta_history``
    (DESIGN.md §51.7); without it the loop state is unchanged.
    """
    if prob.latent.is_eh:
        if track:
            raise ValueError("track=True is not available for an empirical-histogram latent.")
        return _squarem_eh(
            prob,
            eta0,
            tol=tol,
            max_iter=max_iter,
            n_newton=n_newton,
            unconstrained=unconstrained,
            mixture=mixture,
            on_iteration=on_iteration,
        )
    lower, upper = _eta_bounds(prob, eta0)
    nan_hist = jnp.full((max_iter,), jnp.nan, dtype=eta0.dtype)
    eval_hist = jnp.zeros((max_iter,), dtype=jnp.int32)
    safe_hist = jnp.zeros((max_iter,), dtype=jnp.bool_)
    zero = jnp.asarray(0, dtype=jnp.int32)
    one = jnp.asarray(1, dtype=jnp.int32)
    two = jnp.asarray(2, dtype=jnp.int32)
    three = jnp.asarray(3, dtype=jnp.int32)
    nan_scalar = jnp.asarray(jnp.nan, eta0.dtype)

    def cond(state: _SquaremState) -> Array:
        # Mid-iteration phases always continue; a new iteration starts only if not converged.
        return (state.phase != 0) | ((state.it < max_iter) & (state.change >= tol))

    def body(state: _SquaremState) -> _SquaremState:
        # One M-step per pass; the phase says which EM map evaluation (DESIGN.md §28.1). Phase 2
        # reuses the E-step of the accepted candidate (§15.12).
        def _fresh(x: Array) -> tuple[ExpectedCounts, Array, Array]:
            counts_x, ll_x = e_step(prob, x)
            return counts_x, ll_x, ll_x + log_prior(prob, x)

        def _stored(_x: Array) -> tuple[ExpectedCounts, Array, Array]:
            return state.counts, nan_scalar, nan_scalar

        counts, ll, lp = jax.lax.cond(state.phase == 2, _stored, _fresh, state.x)
        y = m_step(prob, state.x, counts, n_newton, unconstrained, mixture)
        is_first = state.phase == 0
        theta1 = jnp.where(is_first, y, state.theta1)
        ll0 = jnp.where(is_first, ll, state.ll0)
        lp0 = jnp.where(is_first, lp, state.lp0)
        no = jnp.asarray(False)

        def _after_first(_unused: None) -> _SquaremPhaseOut:
            return y, one, no, state.eta, zero, state.counts

        def _after_second(_unused: None) -> _SquaremPhaseOut:
            eta = state.eta
            theta2 = y
            lp1, counts1 = lp, counts
            r = theta1 - eta
            s = theta2 - theta1
            v = s - r
            r_norm = jnp.sqrt(jnp.sum(r * r))
            v_norm = jnp.sqrt(jnp.sum(v * v))
            has_v = v_norm > 0.0
            raw_alpha = jnp.where(has_v, -r_norm / jnp.where(has_v, v_norm, 1.0), -1.0)
            alpha = jnp.where(jnp.isfinite(raw_alpha), jnp.minimum(raw_alpha, -1.0), -1.0)

            def _trial(cand: Array, delta: Array) -> tuple[Array, ExpectedCounts]:
                r"""E-step at a candidate; its log posterior decides acceptance (§15.12).

                ``delta == 0`` is :math:`\theta_2` itself, an EM image of :math:`\theta_1`, which
                is accepted without the comparison (so rounding cannot reject it).
                """
                in_bounds = jnp.all(jnp.isfinite(cand) & (cand > lower) & (cand < upper))

                def _evaluate(c: Array) -> tuple[Array, ExpectedCounts]:
                    counts_c, ll_c = e_step(prob, c)
                    lp_c = ll_c + log_prior(prob, c)
                    return jnp.isfinite(lp_c) & (lp_c >= lp1), counts_c

                def _out_of_bounds(_c: Array) -> tuple[Array, ExpectedCounts]:
                    return jnp.asarray(False), counts1

                ok, counts_c = jax.lax.cond(in_bounds, _evaluate, _out_of_bounds, cand)
                return (delta == 0.0) | ok, counts_c

            def backtrack_cond(bt: tuple[Array, Array, Array, Array, ExpectedCounts]) -> Array:
                k, _, ok, _, _ = bt
                return (~ok) & (k <= _SQUAREM_MAX_BACKTRACK)

            def backtrack_body(
                bt: tuple[Array, Array, Array, Array, ExpectedCounts],
            ) -> tuple[Array, Array, Array, Array, ExpectedCounts]:
                k, delta, _, _, _ = bt
                cand = theta2 - 2.0 * delta * s + (delta * delta) * v
                ok, counts_c = _trial(cand, delta)
                next_delta = jnp.where(ok, delta, 0.5 * delta)
                next_k = jnp.where(ok, k, k + one)
                return next_k, next_delta, ok, cand, counts_c

            init_bt = (zero, alpha + 1.0, no, theta2, counts1)
            k_out, _, accepted, theta_p, counts_p = jax.lax.while_loop(
                backtrack_cond, backtrack_body, init_bt
            )
            fired = k_out > zero
            # Accepted: the stabilizing M-step F(theta') runs in the next pass (phase 2) from the
            # counts of the accepting E-step. Otherwise theta_2 is accepted directly.
            return (
                jnp.where(accepted, theta_p, theta2),
                jnp.where(accepted, two, zero),
                fired,
                jnp.where(accepted, eta, theta2),
                jnp.where(accepted, zero, two),
                counts_p,
            )

        def _after_third(_unused: None) -> _SquaremPhaseOut:
            return y, zero, no, y, three, state.counts

        next_x, next_phase, fired_now, new, evals_added, next_counts = jax.lax.switch(
            state.phase, (_after_first, _after_second, _after_third), None
        )
        fired = state.fired | fired_now
        done = evals_added > zero  # this pass ends the SQUAREM iteration
        it = state.it
        change = jnp.where(done, jnp.max(jnp.abs(new - state.eta), initial=0.0), state.change)
        next_evals = state.n_evals + evals_added
        record = jnp.where(done, it, max_iter)  # out-of-range index: dropped
        # Passes that do not end an iteration repeat the last iteration number; the host
        # reporter drops repeats (DESIGN.md §33).
        _report(on_iteration, jnp.where(done, it + one, it), ll0, lp0, change, next_evals)
        return _SquaremState(
            eta=new,
            x=next_x,
            phase=next_phase,
            theta1=theta1,
            counts=next_counts,
            ll0=ll0,
            lp0=lp0,
            fired=jnp.where(done, jnp.asarray(False), fired),
            it=jnp.where(done, it + one, it),
            change=change,
            n_evals=next_evals,
            n_safe=state.n_safe + (done & fired).astype(jnp.int32),
            ll_hist=state.ll_hist.at[record].set(ll0, mode="drop"),
            lp_hist=state.lp_hist.at[record].set(lp0, mode="drop"),
            ch_hist=state.ch_hist.at[record].set(change, mode="drop"),
            ev_hist=state.ev_hist.at[record].set(next_evals, mode="drop"),
            sf_hist=state.sf_hist.at[record].set(fired, mode="drop"),
            eta_hist=(
                state.eta_hist.at[record].set(new, mode="drop")
                if state.eta_hist is not None
                else None
            ),
        )

    init = _SquaremState(
        eta=eta0,
        x=eta0,
        phase=zero,
        theta1=eta0,
        counts=_zero_counts(prob, eta0),
        ll0=nan_scalar,
        lp0=nan_scalar,
        fired=jnp.asarray(False),
        it=zero,
        change=jnp.asarray(jnp.inf, eta0.dtype),
        n_evals=zero,
        n_safe=zero,
        ll_hist=nan_hist,
        lp_hist=nan_hist,
        ch_hist=nan_hist,
        ev_hist=eval_hist,
        sf_hist=safe_hist,
        eta_hist=_nan_rows(max_iter, eta0) if track else None,
    )
    out = jax.lax.while_loop(cond, body, init)
    eta = out.eta
    final_ll = _em_loglik(prob, eta)
    return EMResult(
        eta=eta,
        eh_weights=prob.latent.eh_weights,
        n_iter=out.it,
        converged=out.change < tol,
        loglik=final_ll,
        log_posterior=final_ll + log_prior(prob, eta),
        loglik_history=out.ll_hist,
        log_posterior_history=out.lp_hist,
        change_history=out.ch_hist,
        n_em_evaluations=out.n_evals,
        em_eval_history=out.ev_hist,
        safeguard_history=out.sf_hist,
        n_safeguards=out.n_safe,
        eta_history=out.eta_hist,
    )


ANDERSON_MEMORY = 5
"""Number of secant pairs :math:`m` kept by :func:`anderson` (DESIGN.md §15.50)."""
_ANDERSON_STOP_RUN = 2
"""Anderson iterates below ``tol``, with no larger change in between, needed to stop (§15.50)."""
_ANDERSON_PLAIN_STOP_RUN = 20
"""Accepted iterates of any kind below ``tol`` in a row that also stop :func:`anderson` (§15.50)."""
_ANDERSON_LP_SLACK = 1e-13
"""Relative rounding slack of the log-posterior comparison in :func:`anderson` (§15.50)."""


def anderson(
    prob: CompiledProblem,
    eta0: Array,
    *,
    tol: float,
    max_iter: int,
    n_newton: int,
    unconstrained: bool = False,
    mixture: bool = False,
    on_iteration: Callable[..., None] | None = None,
    track: bool = False,
) -> EMResult:
    r"""Anderson-accelerated Bock–Aitkin EM with a monotone restart safeguard (DESIGN.md §15.50).

    Anderson acceleration (Anderson, 1965; type II in the notation of Fang & Saad, 2009; for EM,
    Henderson & Varadhan, 2019) of the EM map :math:`F`, on the coordinates :math:`z=T(\eta)`:
    the log transform of DESIGN.md §15.47 for a parameter with one bound, and the identity for
    the others, including parameters with two bounds such as the asymptotes :math:`g` and
    :math:`u` (§15.50; for ``EmpiricalHistogram`` the weights enter as :math:`\sqrt w`,
    §15.36). With
    residual :math:`g_k=T(F(\eta_k))-z_k` and the last :math:`m_k\le m` differences
    :math:`\Delta Z=[z_{i+1}-z_i]`, :math:`\Delta G=[g_{i+1}-g_i]`,

    .. math::
        \gamma_k=\arg\min_\gamma\lVert g_k-\Delta G\,\gamma\rVert_2,\qquad
        z_{k+1}=z_k+g_k-(\Delta Z+\Delta G)\,\gamma_k,\qquad \eta_{k+1}=T^{-1}(z_{k+1}).

    Each iteration costs one EM map evaluation (one E-step and one M-step). Safeguards: a
    candidate that is not finite or not strictly inside ``(lower, upper)`` is replaced by
    :math:`F(\eta_k)` and the history is cleared; a candidate whose log posterior (from the
    E-step of the next iteration) is below that of the last accepted iterate (less a relative
    rounding slack ``_ANDERSON_LP_SLACK``) is rejected, the history is cleared, and the iteration
    restarts from :math:`F(\eta_k)`, which is accepted without a check because EM is monotone.
    Hence the log posterior of the accepted iterates never decreases beyond rounding.
    Convergence: the largest absolute change of the accepted iterate and of the EM step from it,
    :math:`\max(\lVert\eta_k-\eta_{k-1}\rVert_\infty,\lVert F(\eta_k)-\eta_k\rVert_\infty)<`
    ``tol``, on ``_ANDERSON_STOP_RUN`` accepted Anderson iterates with no accepted iterate
    above ``tol`` in between (plain EM steps after a restart neither count nor reset), or on
    ``_ANDERSON_PLAIN_STOP_RUN`` accepted iterates of any kind in a row. The second rule is the
    plain-EM rule for fits where candidate after candidate is rejected, so that no Anderson
    iterate is accepted (#265); the estimate returned is :math:`F(\eta_k)`.
    ``n_em_evaluations`` counts every E-step, rejected candidates included; ``n_safeguards``
    counts accepted iterations preceded by a rejection or an infeasible candidate.
    ``on_iteration`` is as in :func:`em`. With the static ``track=True`` row ``t`` of
    ``EMResult.eta_history`` is the EM image :math:`F(\eta_k)` of the iterate accepted in
    iteration ``t`` (the last row is the estimate; DESIGN.md §51.7).
    """
    is_eh = prob.latent.is_eh
    n_free = eta0.shape[0]
    if track and is_eh:
        raise ValueError("track=True is not available for an empirical-histogram latent.")
    if n_free == 0 and not is_eh:
        return em(
            prob,
            eta0,
            tol=tol,
            max_iter=max_iter,
            n_newton=n_newton,
            unconstrained=unconstrained,
            mixture=mixture,
            on_iteration=on_iteration,
            track=track,
        )
    lower, upper = _eta_bounds(prob, eta0)
    kind = _transform_kind(jnp.ones_like(eta0, dtype=jnp.bool_), lower, upper)
    # Two-sided bounds (code 1, the asymptotes g and u): natural scale. On the logit scale an
    # estimate on a bound is at infinity and the map has no fixed point (#265).
    kind = jnp.where(kind == 1, 0, kind)
    n_groups = prob.n_groups
    n_nodes = prob.nodes.shape[0]
    w0 = prob.latent.eh_weights
    n_z = n_free + (n_groups * n_nodes if is_eh else 0)
    memory = ANDERSON_MEMORY
    dtype = eta0.dtype

    def pack(eta: Array, eh_w: Array) -> Array:
        z = _to_unconstrained(eta, kind, lower, upper)
        return jnp.concatenate([z, jnp.sqrt(eh_w).ravel()]) if is_eh else z

    def unpack(z: Array) -> tuple[Array, Array]:
        eta = _to_natural(z[:n_free], kind, lower, upper)
        if not is_eh:
            return eta, w0
        return _eh_unpack(prob, jnp.concatenate([eta, z[n_free:]]), n_free, n_groups, n_nodes)

    def feasible(eta: Array, eh_w: Array, z: Array) -> Array:
        ok = jnp.all(jnp.isfinite(eta) & (eta > lower) & (eta < upper))
        if is_eh:
            z_w = z[n_free:]
            ok = ok & jnp.all(jnp.isfinite(eh_w)) & jnp.any(z_w != 0.0)
        return ok

    def max_abs(a: Array, b: Array) -> Array:
        return jnp.max(jnp.abs(a - b), initial=0.0)

    nan_hist = jnp.full((max_iter,), jnp.nan, dtype=dtype)
    zero = jnp.asarray(0, dtype=jnp.int32)
    one = jnp.asarray(1, dtype=jnp.int32)
    false = jnp.asarray(False)
    inf = jnp.asarray(jnp.inf, dtype=dtype)

    class _State(NamedTuple):
        eta: Array
        w: Array
        is_aa: Array
        eta_acc: Array
        w_acc: Array
        f_eta_acc: Array
        f_w_acc: Array
        lp_acc: Array
        d_z: Array
        d_g: Array
        n_hist: Array
        head: Array
        prev_z: Array
        prev_g: Array
        has_prev: Array
        n_ok: Array
        n_run: Array
        pending: Array
        it: Array
        n_evals: Array
        n_safe: Array
        converged: Array
        ll_hist: Array
        lp_hist: Array
        ch_hist: Array
        ev_hist: Array
        sf_hist: Array
        eta_hist: Array | None = None

    def cond(st: _State) -> Array:
        return (~st.converged) & (st.it < max_iter) & (st.n_evals < 2 * max_iter)

    def body(st: _State) -> _State:
        prob_t = _with_eh_weights(prob, st.w) if is_eh else prob
        counts, ll = e_step(prob_t, st.eta)
        lp = ll + log_prior(prob_t, st.eta)
        if is_eh:
            f_eta, f_w = _m_step_eh(prob_t, st.eta, counts, n_newton, unconstrained, mixture)
        else:
            f_eta, f_w = m_step(prob, st.eta, counts, n_newton, unconstrained, mixture), st.w
        n_evals = st.n_evals + one
        slack = _ANDERSON_LP_SLACK * jnp.abs(st.lp_acc)
        accept = (~st.is_aa) | (jnp.isfinite(lp) & (lp >= st.lp_acc - slack))

        def rejected(_unused: None) -> _State:
            # Restart from F(eta_acc), already computed; it is an EM image, accepted unchecked.
            return st._replace(
                eta=st.f_eta_acc,
                w=st.f_w_acc,
                is_aa=false,
                n_hist=zero,
                head=zero,
                has_prev=false,
                pending=jnp.asarray(True),
                n_evals=n_evals,
            )

        def accepted(_unused: None) -> _State:
            step = jnp.where(
                st.it > 0,
                jnp.maximum(max_abs(st.eta, st.eta_acc), max_abs(st.w, st.w_acc)),
                inf,
            )
            stat = jnp.maximum(jnp.maximum(max_abs(f_eta, st.eta), max_abs(f_w, st.w)), step)
            # Only Anderson iterates count towards the stopping run, and only a large change resets
            # it: plain EM steps right after a restart are often tiny far from the optimum.
            n_ok = jnp.where(stat < tol, st.n_ok + st.is_aa.astype(jnp.int32), zero)
            # A run of accepted iterates of any kind below ``tol`` also stops: when every candidate
            # is rejected the accepted iterates are plain EM steps, and the plain-EM rule applies.
            n_run = jnp.where(stat < tol, st.n_run + one, zero)
            z = pack(st.eta, st.w)
            g = pack(f_eta, f_w) - z
            push = st.has_prev
            d_z = jnp.where(push, st.d_z.at[st.head].set(z - st.prev_z), st.d_z)
            d_g = jnp.where(push, st.d_g.at[st.head].set(g - st.prev_g), st.d_g)
            head = jnp.where(push, (st.head + one) % memory, st.head)
            n_hist = jnp.where(push, jnp.minimum(st.n_hist + one, memory), st.n_hist)
            valid = (jnp.arange(memory) < n_hist).astype(dtype)[:, None]
            mat_g = (d_g * valid).T
            mat_z = (d_z * valid).T
            gamma = jnp.linalg.lstsq(mat_g, g)[0]
            z_new = z + g - (mat_z + mat_g) @ gamma
            cand_eta, cand_w = unpack(z_new)
            use_aa = n_hist > 0
            ok = feasible(cand_eta, cand_w, z_new)
            next_aa = use_aa & ok
            reset = use_aa & ~ok
            it = st.it
            return _State(
                eta=jnp.where(next_aa, cand_eta, f_eta),
                w=jnp.where(next_aa, cand_w, f_w),
                is_aa=next_aa,
                eta_acc=st.eta,
                w_acc=st.w,
                f_eta_acc=f_eta,
                f_w_acc=f_w,
                lp_acc=lp,
                d_z=d_z,
                d_g=d_g,
                n_hist=jnp.where(reset, zero, n_hist),
                head=jnp.where(reset, zero, head),
                prev_z=z,
                prev_g=g,
                has_prev=~reset,
                n_ok=n_ok,
                n_run=n_run,
                pending=reset,
                it=it + one,
                n_evals=n_evals,
                n_safe=st.n_safe + st.pending.astype(jnp.int32),
                converged=(n_ok >= _ANDERSON_STOP_RUN) | (n_run >= _ANDERSON_PLAIN_STOP_RUN),
                ll_hist=st.ll_hist.at[it].set(ll),
                lp_hist=st.lp_hist.at[it].set(lp),
                ch_hist=st.ch_hist.at[it].set(stat),
                ev_hist=st.ev_hist.at[it].set(n_evals),
                sf_hist=st.sf_hist.at[it].set(st.pending),
                eta_hist=st.eta_hist.at[it].set(f_eta) if st.eta_hist is not None else None,
            )

        out: _State = jax.lax.cond(accept, accepted, rejected, None)
        # A rejected candidate does not advance ``it``; the host reporter drops the repeat (§33).
        last = jnp.maximum(out.it - one, zero)
        _report(
            on_iteration,
            out.it,
            out.ll_hist[last],
            out.lp_hist[last],
            out.ch_hist[last],
            out.n_evals,
        )
        return out

    init = _State(
        eta=eta0,
        w=w0,
        is_aa=false,
        eta_acc=eta0,
        w_acc=w0,
        f_eta_acc=eta0,
        f_w_acc=w0,
        lp_acc=-inf,
        d_z=jnp.zeros((memory, n_z), dtype=dtype),
        d_g=jnp.zeros((memory, n_z), dtype=dtype),
        n_hist=zero,
        head=zero,
        prev_z=jnp.zeros((n_z,), dtype=dtype),
        prev_g=jnp.zeros((n_z,), dtype=dtype),
        has_prev=false,
        n_ok=zero,
        n_run=zero,
        pending=false,
        it=zero,
        n_evals=zero,
        n_safe=zero,
        converged=false,
        ll_hist=nan_hist,
        lp_hist=nan_hist,
        ch_hist=nan_hist,
        ev_hist=jnp.zeros((max_iter,), dtype=jnp.int32),
        sf_hist=jnp.zeros((max_iter,), dtype=jnp.bool_),
        eta_hist=_nan_rows(max_iter, eta0) if track else None,
    )
    fin = jax.lax.while_loop(cond, body, init)
    eta, eh_w = fin.f_eta_acc, fin.f_w_acc
    prob_fin = _with_eh_weights(prob, eh_w) if is_eh else prob
    final_ll = _em_loglik(prob_fin, eta)
    return EMResult(
        eta=eta,
        eh_weights=eh_w,
        n_iter=fin.it,
        converged=fin.converged,
        loglik=final_ll,
        log_posterior=final_ll + log_prior(prob_fin, eta),
        loglik_history=fin.ll_hist,
        log_posterior_history=fin.lp_hist,
        change_history=fin.ch_hist,
        n_em_evaluations=fin.n_evals,
        em_eval_history=fin.ev_hist,
        safeguard_history=fin.sf_hist,
        n_safeguards=fin.n_safe,
        eta_history=fin.eta_hist,
    )


_HESSIAN_CHUNK_SIZE = 8
"""Number of basis directions differentiated together in :func:`information_hessian`."""
_OAKES_CHUNK_ELEMENTS = 4_000_000
"""Target element budget (~32 MB in float64) for the ``(Q, B, D)`` Oakes cross-term workspace."""
_OAKES_MAX_CHUNK = 1024
"""Maximum number of response patterns processed per chunk in :func:`information_oakes`."""


def information_hessian(prob: CompiledProblem, eta: Array) -> Array:
    r"""Observed posterior information :math:`-\nabla^2_\eta[\ell(\eta)+\log\pi(\eta)]` (§4.8).

    Evaluates Hessian-vector products of :func:`log_posterior` in fixed-size batches of standard
    basis vectors via ``jax.linearize`` and ``lax.scan`` so peak memory stays bounded on large
    problems (DESIGN.md §15.20). Reduces to :math:`-\nabla^2_\eta\ell(\eta)` when no priors are
    present.
    """
    if eta.shape[0] == 0:
        return jnp.zeros((0, 0), dtype=eta.dtype)
    return -_chunked_jacobian(jax.grad(lambda e: log_posterior(prob, e)), eta)


def _chunked_jacobian(fn: Callable[[Array], Array], eta: Array) -> Array:
    """Jacobian of ``fn: R^n -> R^n`` at ``eta`` by batched forward-mode JVPs (§15.20).

    ``jax.linearize`` is applied once and the standard basis is pushed through in fixed-size
    batches with ``lax.scan``, so peak memory stays bounded. Row ``i`` is the derivative along
    the ``i``-th basis vector (symmetric for the Hessian-like uses here).
    """
    n_free = eta.shape[0]
    _, hvp = jax.linearize(fn, eta)
    chunk = min(_HESSIAN_CHUNK_SIZE, n_free)
    n_chunks = (n_free + chunk - 1) // chunk
    pad = n_chunks * chunk - n_free
    eye = jnp.eye(n_free, dtype=eta.dtype)
    if pad:
        eye = jnp.concatenate([eye, jnp.zeros((pad, n_free), dtype=eta.dtype)], axis=0)
    chunks = eye.reshape(n_chunks, chunk, n_free)

    def _batch(_carry: None, basis: Array) -> tuple[None, Array]:
        return None, jax.vmap(hvp)(basis)

    _, cols = jax.lax.scan(_batch, None, chunks)
    jac: Array = cols.reshape(n_chunks * chunk, n_free)[:n_free]
    return jac


def _oakes_own_hessian(prob: CompiledProblem, eta: Array, counts: ExpectedCounts) -> Array:
    r"""Complete-data and prior Hessian block of Oakes' identity (DESIGN.md §15.20)."""
    n_free = eta.shape[0]
    h_own = jnp.zeros((n_free, n_free), dtype=eta.dtype)
    for fam, r in zip(prob.families, counts.r, strict=True):
        u0 = _expand(eta, jnp.zeros(fam.slot_free_index.shape, eta.dtype), fam.slot_free_index)
        r_items = jnp.swapaxes(r, 0, 1)  # (J_f, G, K_f, Q)
        local = jnp.swapaxes(fam.local_index, 0, 1)  # (J_f, G, P_f)
        fixed = jnp.swapaxes(fam.fixed_values, 0, 1)

        def item_hess(
            rj: Array, loc: Array, fix: Array, u: Array, k: ItemKernel = fam.kernel
        ) -> Array:
            def q_item(v: Array) -> Array:
                xi = _local_to_xi(v, loc, fix)
                return jnp.sum(jax.vmap(lambda rg, pg: _item_q(k, prob.nodes, rg, pg))(rj, xi))

            out: Array = jax.hessian(q_item)(u)
            return out

        hess_items: Callable[..., Array] = jax.vmap(item_hess)
        for sub, pooled in _item_subsets(fam):
            args: tuple[Array, ...] = (r_items, local, fixed, u0)
            if sub is not None:
                args = tuple(a[sub] for a in args)
            if pooled:
                args = _pool_groups(*args[:3]) + args[3:]
            h_items = hess_items(*args)  # (J_f, S_f, S_f)
            fids = fam.slot_free_index if sub is None else fam.slot_free_index[sub]
            idx = jnp.where(fids >= 0, fids, n_free)
            h_own = h_own.at[idx[:, :, None], idx[:, None, :]].add(h_items, mode="drop")

    lat_block = prob.latent
    if not lat_block.is_eh:
        lat = _expand(eta, lat_block.fixed_values, lat_block.free_index)
        deg = _latent_kind(lat_block)

        def group_hess(n: Array, x: Array) -> Array:
            out: Array = jax.hessian(
                lambda p: _latent_q(prob.nodes, prob.node_log_base, n, p, deg)
            )(x)
            return out

        h_lat = jax.vmap(group_hess)(counts.n, lat)  # (G, L, L)
        lat_idx = jnp.where(lat_block.free_index >= 0, lat_block.free_index, n_free)
        h_own = h_own.at[lat_idx[:, :, None], lat_idx[:, None, :]].add(h_lat, mode="drop")

    def prior_d2(x: Array, kind: Array, p1: Array, p2: Array) -> Array:
        out: Array = jax.grad(jax.grad(lambda v: eval_log_prior(v, kind, p1, p2)))(x)
        return out

    d2_prior = jax.vmap(prior_d2)(eta, prob.priors.kind, prob.priors.param1, prob.priors.param2)
    return h_own + jnp.diag(d2_prior)


class _OakesTables(NamedTuple):
    """Centered score tables shared by both forms of Oakes' cross term (§15.20, §26)."""

    fam_d: list[tuple[FamilyBlock, Array]]  # per family ``(G, J_f, K_f, Q, S_f)``
    fam_cols: list[Array]  # per family ``(G, J_f, K'_f, Q, S_f)`` columns of ``L_q``
    fam_const: list[Array | None]  # per complete family ``(G, J_f, Q, S_f)``, row 0 of ``L_q``
    fam_mean: list[Array]  # per family ``(G, J_f, K_f, S_f)`` centering subtracted from fam_d
    d_logw: Array  # ``(G, Q, L)``
    lat_mean: Array  # ``(G, L)`` centering subtracted from d_logw
    fam_fids: list[Array]  # per family ``(J_f, S_f)`` free index, ``n_free`` if fixed
    lat_fids: Array  # ``(G, L)`` free index, ``n_free`` if fixed
    n_cols: int  # ``D = 1 + sum_f J_f K'_f``, ``K'_f = K_f - 1`` for complete families


def _oakes_tables(prob: CompiledProblem, eta: Array, counts: ExpectedCounts) -> _OakesTables:
    r"""Kernel and latent score tables, centered at each group's expected-count weights.

    For a family with no missing response, :math:`\mathbb 1[y_{pj}=0]=1-\sum_{k>0}
    \mathbb 1[y_{pj}=k]`, so :math:`d_{j,y_{pj},q}=d_{j0q}+\sum_{k>0}\mathbb 1[y_{pj}=k]\,
    (d_{jkq}-d_{j0q})`: the category-0 column is dropped, :math:`d_{j0q}` moves to the constant
    row 0 of :math:`L_q` and the other columns become :math:`d_{jkq}-d_{j0q}` (§15.20).
    """
    n_free = eta.shape[0]
    G = prob.n_groups
    Q = prob.nodes.shape[0]
    # Normalize with a guarded positive denominator (a clamp at 1 would leave weights that do not
    # sum to 1 when a total is fractional); an empty group falls back to uniform weights.
    n_g_tot = jnp.sum(counts.n, axis=1, keepdims=True)
    q_w_g = jnp.where(
        n_g_tot > 0, counts.n / jnp.where(n_g_tot > 0, n_g_tot, 1.0), 1.0 / counts.n.shape[1]
    )  # (G, Q)

    fam_d: list[tuple[FamilyBlock, Array]] = []
    fam_cols: list[Array] = []
    fam_const: list[Array | None] = []
    fam_mean: list[Array] = []
    D = 1  # column 0 carries the per-group latent score (and d_{j0q} of complete families)
    for fam, r in zip(prob.families, counts.r, strict=True):
        u0 = _expand(eta, jnp.zeros(fam.slot_free_index.shape, eta.dtype), fam.slot_free_index)
        local = jnp.swapaxes(fam.local_index, 0, 1)
        fixed = jnp.swapaxes(fam.fixed_values, 0, 1)

        def item_jac(loc: Array, fix: Array, u: Array, k: ItemKernel = fam.kernel) -> Array:
            def log_prob_of_slots(v: Array) -> Array:
                xi = _local_to_xi(v, loc, fix)
                return jax.vmap(lambda p: k.log_prob(prob.nodes, p))(xi)

            out: Array = jax.jacfwd(log_prob_of_slots)(u)
            return out

        d_lp = jnp.transpose(jax.vmap(item_jac)(local, fixed, u0), (1, 0, 3, 2, 4))  # (G,J,K,Q,S)
        r_tot = jnp.sum(r, axis=-1, keepdims=True)  # (G, J, K, 1)
        r_w = jnp.where(r_tot > 0, r / jnp.where(r_tot > 0, r_tot, 1.0), q_w_g[:, None, None, :])
        d_mean = jnp.sum(d_lp * r_w[..., None], axis=3)  # (G, J, K, S)
        d_lp = d_lp - d_mean[:, :, :, None, :]
        fam_d.append((fam, d_lp))
        fam_mean.append(d_mean)
        if fam.complete:
            fam_const.append(d_lp[:, :, 0])
            fam_cols.append(d_lp[:, :, 1:] - d_lp[:, :, :1])
        else:
            fam_const.append(None)
            fam_cols.append(d_lp)
        D += fam.columns.shape[0] * fam_cols[-1].shape[2]

    lat_block = prob.latent
    if lat_block.is_eh:
        d_logw = jnp.zeros((G, Q, lat_block.fixed_values.shape[1]), dtype=eta.dtype)
        lat_mean = jnp.zeros((G, lat_block.fixed_values.shape[1]), dtype=eta.dtype)
    else:
        lat = _expand(eta, lat_block.fixed_values, lat_block.free_index)
        deg = _latent_kind(lat_block)

        def latent_jac(p: Array) -> Array:
            out: Array = jax.jacfwd(
                lambda x: _latent_log_weights_group(prob.nodes, prob.node_log_base, x, deg)
            )(p)
            return out

        d_logw = jax.vmap(latent_jac)(lat)  # (G, Q, L)
        lat_mean = jnp.sum(d_logw * q_w_g[:, :, None], axis=1)  # (G, L)
        d_logw = d_logw - lat_mean[:, None, :]

    return _OakesTables(
        fam_d=fam_d,
        fam_cols=fam_cols,
        fam_const=fam_const,
        fam_mean=fam_mean,
        d_logw=d_logw,
        lat_mean=lat_mean,
        fam_fids=[
            jnp.where(fam.slot_free_index >= 0, fam.slot_free_index, n_free) for fam, _ in fam_d
        ],
        lat_fids=jnp.where(lat_block.free_index >= 0, lat_block.free_index, n_free),
        n_cols=D,
    )


def _oakes_flat_tables(tabs: _OakesTables) -> list[Array]:
    """Per family, the score tables reshaped to ``(G, Q, J_f K_f S_f)`` for the chunk products."""
    out = []
    for _, d_lp in tabs.fam_d:
        n_groups, _, _, n_nodes, _ = d_lp.shape
        out.append(jnp.transpose(d_lp, (0, 3, 1, 2, 4)).reshape(n_groups, n_nodes, -1))
    return out


def _oakes_pairs(n_cols: int) -> tuple[np.ndarray, np.ndarray]:
    """Row and column indices of the upper triangle (with diagonal) of a ``(D, D)`` matrix."""
    rows, cols = np.triu_indices(n_cols)
    return rows.astype(np.int32), cols.astype(np.int32)


def _oakes_chunk_terms(
    tabs: _OakesTables,
    eta: Array,
    d_flats_g: list[Array],
    dlw_g: Array,
    lfids_g: Array,
    y_c: Array,
    c_c: Array,
    h_c: Array,
    g: Array | int,
    with_meat: bool,
) -> tuple[Array, Array]:
    r"""Category co-occurrences and the ``T_2`` term of one chunk of one group.

    The co-occurrences :math:`C_q=\sum_p c_p h_{pq}\,x_px_p^\top` are symmetric, so only their
    upper triangle is formed, as one ``(Q, B) @ (B, D(D+1)/2)`` product: shape
    ``(Q, D(D+1)/2)`` in the order of :func:`_oakes_pairs`. ``d_flats_g``, ``dlw_g`` and
    ``lfids_g`` are that group's slices of :func:`_oakes_flat_tables`, ``tabs.d_logw`` and
    ``tabs.lat_fids``; ``c_c`` must already be zero outside the group (and on padding rows).

    With ``with_meat`` the second output is ``(2, n_free, n_free)``: ``T_2`` and the score
    cross product :math:`\sum_p c_p s_ps_p^\top` with :math:`s_p=\nabla_\eta\log L_p` the
    uncentered :math:`\bar s_p` (the centering is :math:`q`-independent and
    :math:`\sum_q h_{pq}=1`, so adding it back gives the raw score exactly; §17.5).
    """
    n_free = eta.shape[0]
    B = y_c.shape[0]
    wg = c_c[:, None] * h_c  # (B, Q)
    x_parts = [jnp.ones((B, 1), dtype=eta.dtype)]
    s_bar = jnp.zeros((B, n_free), dtype=eta.dtype)
    shift = jnp.zeros((B, n_free), dtype=eta.dtype)  # centering of s_bar, with_meat only
    for (fam, _), fids, d_flat, d_mean in zip(
        tabs.fam_d, tabs.fam_fids, d_flats_g, tabs.fam_mean, strict=True
    ):
        K_f = fam.kernel.n_categories
        J_f = fam.columns.shape[0]
        S_f = fam.slot_free_index.shape[1]
        y_f = y_c[:, fam.columns]
        oh = jax.nn.one_hot(y_f, K_f, dtype=eta.dtype)
        if fam.complete:
            oh = oh[:, :, 1:]  # category 0 is implied by the constant column
        x_parts.append(oh.reshape(B, -1))
        hd = (h_c @ d_flat).reshape(B, J_f, K_f, S_f)
        y_safe = jnp.maximum(y_f, 0)
        picked = jnp.take_along_axis(hd, y_safe[:, :, None, None], axis=2)[:, :, 0, :]
        picked = jnp.where((y_f >= 0)[:, :, None], picked, 0.0)
        s_bar = s_bar.at[:, fids.ravel()].add(picked.reshape(B, -1), mode="drop")
        if with_meat:
            mean_j = d_mean[g][jnp.arange(J_f)[None, :], y_safe]  # (B, J_f, S_f)
            mean_j = jnp.where((y_f >= 0)[:, :, None], mean_j, 0.0)
            shift = shift.at[:, fids.ravel()].add(mean_j.reshape(B, -1), mode="drop")
    x_c = jnp.concatenate(x_parts, axis=1)  # (B, D)
    iu, ju = _oakes_pairs(tabs.n_cols)
    c_gq = wg.T @ (x_c[:, iu] * x_c[:, ju])  # (Q, D(D+1)/2)
    s_bar = s_bar.at[:, lfids_g].add(h_c @ dlw_g, mode="drop")
    t2_g = (s_bar * c_c[:, None]).T @ s_bar
    if not with_meat:
        return c_gq, t2_g
    s_raw = shift.at[:, lfids_g].add(tabs.lat_mean[g], mode="drop") + s_bar
    meat_g = (s_raw * c_c[:, None]).T @ s_raw
    return c_gq, jnp.stack([t2_g, meat_g])


def _oakes_t1(tabs: _OakesTables, eta: Array, g: Array | int, c_tri: Array) -> Array:
    r""":math:`T_1=\sum_q L_{gq}^\top C_{gq} L_{gq}` of group ``g`` from its co-occurrences.

    ``c_tri`` is the ``(Q, D(D+1)/2)`` upper triangle accumulated by :func:`_oakes_chunk_terms`.
    """
    n_free = eta.shape[0]
    D = tabs.n_cols
    Q = c_tri.shape[0]
    iu, ju = _oakes_pairs(D)
    c_mat = jnp.zeros((Q, D, D), dtype=eta.dtype).at[:, iu, ju].set(c_tri)
    c_mat = c_mat.at[:, ju, iu].set(c_tri)
    dlw_g = tabs.d_logw[g]
    lfids_g = tabs.lat_fids[g]

    def accumulate_t1(t1_acc: Array, q_idx: Array) -> tuple[Array, None]:
        l_q = jnp.zeros((D, n_free), dtype=eta.dtype)
        l_q = l_q.at[0, lfids_g].add(dlw_g[q_idx], mode="drop")
        col = 1
        for fam_cols, const, fids in zip(tabs.fam_cols, tabs.fam_const, tabs.fam_fids, strict=True):
            _, J_f, K_x, _, _ = fam_cols.shape
            n_cols = J_f * K_x
            if const is not None:
                l_q = l_q.at[0, fids].add(const[g, :, q_idx, :], mode="drop")
            d_idx = (col + jnp.arange(n_cols)).reshape(J_f, K_x)
            l_q = l_q.at[d_idx[:, :, None], fids[:, None, :]].add(
                fam_cols[g, :, :, q_idx, :], mode="drop"
            )
            col += n_cols
        return t1_acc + l_q.T @ (c_mat[q_idx] @ l_q), None

    t1, _ = jax.lax.scan(
        accumulate_t1,
        jnp.zeros((n_free, n_free), dtype=eta.dtype),
        jnp.arange(Q),
    )
    return t1


def _oakes_chunk_size(tabs: _OakesTables, n_nodes: int, n_rows: int) -> int:
    """Largest power of two not above ``n_rows`` that keeps a chunk's workspace bounded.

    The workspace is the ``(B, D(D+1)/2)`` pair products and the ``(B, Q)`` weights.
    """
    n_pairs = tabs.n_cols * (tabs.n_cols + 1) // 2
    target_b = max(1, _OAKES_CHUNK_ELEMENTS // max(1, n_pairs + n_nodes))
    return 1 << (min(n_rows, target_b, _OAKES_MAX_CHUNK).bit_length() - 1)


def _oakes_cross_hessian(
    prob: CompiledProblem, eta: Array, counts: ExpectedCounts, h: Array, *, with_meat: bool = False
) -> tuple[Array, Array | None]:
    r"""Oakes cross term :math:`\partial^2 Q(\eta\mid\eta')/\partial\eta\,\partial\eta'^\top`.

    Writing :math:`Q(\eta\mid\eta')=\sum_p c_p\sum_q h_{pq}(\eta')\,\psi_{pq}(\eta)` with
    :math:`h_{pq}(\eta')=\mathrm{softmax}_q(\psi_{pq}(\eta'))`, differentiating through the
    E-step gives (Oakes, 1999; Louis, 1982; DESIGN.md §15.20)

    .. math::
        \left.\frac{\partial^2 Q(\eta\mid\eta')}
            {\partial\eta\,\partial\eta'^\top}\right|_{\eta'=\eta}
        = \sum_{p=1}^P c_p\left[
            \sum_{q=1}^Q h_{pq}\,s_{pq}s_{pq}^\top - \bar s_p\bar s_p^\top
          \right], \qquad
        s_{pq}=\nabla_\eta\psi_{pq}(\eta),\quad \bar s_p=\sum_q h_{pq}s_{pq}.

    Every kernel and latent derivative comes from ``jax.jacfwd``. Subtracting a
    :math:`q`-independent weighted mean from each category's score table leaves
    :math:`s_{pq}-\bar s_p` algebraically invariant while preventing cancellation in the
    difference. Pattern chunks skip zero-count padding rows via ``lax.cond`` and never
    materialize ``(P, Q, n_free)`` or ``(G, Q, D, n_free)`` intermediates.

    Returns the cross term and, with ``with_meat``, the score cross product
    :math:`\sum_p c_p s_ps_p^\top` from the same pass (else ``None``).
    """
    if prob.blocks is not None:
        return _oakes_cross_hessian_blocked(prob, eta, counts, h, with_meat=with_meat)
    n_free = eta.shape[0]
    G = prob.n_groups
    Q = prob.nodes.shape[0]
    P = prob.y.shape[0]
    tabs = _oakes_tables(prob, eta, counts)
    n_pairs = tabs.n_cols * (tabs.n_cols + 1) // 2
    sq_shape = (2, n_free, n_free) if with_meat else (n_free, n_free)

    B = _oakes_chunk_size(tabs, Q, P)
    pad = (-P) % B
    if pad:
        y_pad = jnp.concatenate(
            [prob.y, jnp.zeros((pad, prob.y.shape[1]), dtype=prob.y.dtype)], axis=0
        )
        g_pad = jnp.concatenate([prob.group, jnp.zeros((pad,), dtype=prob.group.dtype)], axis=0)
        c_pad = jnp.concatenate([prob.counts, jnp.zeros((pad,), dtype=prob.counts.dtype)], axis=0)
        h_pad = jnp.concatenate([h, jnp.zeros((pad, Q), dtype=h.dtype)], axis=0)
    else:
        y_pad, g_pad, c_pad, h_pad = prob.y, prob.group, prob.counts, h

    n_chunks = y_pad.shape[0] // B
    y_chunks = y_pad.reshape(n_chunks, B, -1)
    g_chunks = g_pad.reshape(n_chunks, B)
    c_chunks = c_pad.reshape(n_chunks, B)
    h_chunks = h_pad.reshape(n_chunks, B, Q)

    h_cross = jnp.zeros((n_free, n_free), dtype=eta.dtype)
    meat = jnp.zeros((n_free, n_free), dtype=eta.dtype)
    d_flats = _oakes_flat_tables(tabs)
    for g in range(G):  # G is small here: many groups take the blocked path (§26)
        d_flats_g = [d[g] for d in d_flats]

        def scan_body(
            acc: tuple[Array, Array],
            xs: tuple[Array, Array, Array, Array],
            g_idx: int = g,
            tables_g: list[Array] = d_flats_g,
        ) -> tuple[tuple[Array, Array], None]:
            c_acc, t2_acc = acc
            y_c, g_c, c_c, h_c = xs
            mask_g = (g_c == g_idx) & (c_c > 0)

            def do_chunk(_unused: None) -> tuple[Array, Array]:
                cg = jnp.where(mask_g, c_c, 0.0)
                c_gq, t2_g = _oakes_chunk_terms(
                    tabs,
                    eta,
                    tables_g,
                    tabs.d_logw[g_idx],
                    tabs.lat_fids[g_idx],
                    y_c,
                    cg,
                    h_c,
                    g_idx,
                    with_meat,
                )
                return c_acc + c_gq, t2_acc + t2_g

            next_acc: tuple[Array, Array] = jax.lax.cond(
                jnp.any(mask_g), do_chunk, lambda _: acc, None
            )
            return next_acc, None

        init_acc = (
            jnp.zeros((Q, n_pairs), dtype=eta.dtype),
            jnp.zeros(sq_shape, dtype=eta.dtype),
        )
        (c_q, sq_g), _ = jax.lax.scan(scan_body, init_acc, (y_chunks, g_chunks, c_chunks, h_chunks))
        if with_meat:
            sq_g, meat_g = sq_g[0], sq_g[1]
            meat = meat + meat_g
        h_cross = h_cross + (_oakes_t1(tabs, eta, g, c_q) - sq_g)

    return h_cross, (meat if with_meat else None)


def _oakes_cross_hessian_blocked(
    prob: CompiledProblem, eta: Array, counts: ExpectedCounts, h: Array, *, with_meat: bool = False
) -> tuple[Array, Array | None]:
    r"""Oakes' cross term as one ``lax.scan`` over single-group blocks (DESIGN.md §26).

    Each block adds its co-occurrences to the running group's :math:`C_q` and its
    :math:`\bar s_p\bar s_p^\top` term to :math:`T_2`; the last block of a group adds
    :math:`T_1=\sum_q L_{gq}^\top C_q L_{gq}` and resets :math:`C`. Blocks larger than the
    chunk budget are processed in power-of-two sub-chunks. The traced program does not depend
    on the number of groups.
    """
    blk = prob.blocks
    assert blk is not None
    n_free = eta.shape[0]
    Q = prob.nodes.shape[0]
    tabs = _oakes_tables(prob, eta, counts)
    n_pairs = tabs.n_cols * (tabs.n_cols + 1) // 2
    sq_shape = (2, n_free, n_free) if with_meat else (n_free, n_free)
    y_pad, c_pad = _padded_rows(prob)
    h_pad = jnp.concatenate([h, jnp.zeros((1, Q), dtype=h.dtype)], axis=0)
    B = blk.rows.shape[1]
    sub = _oakes_chunk_size(tabs, Q, B)
    n_sub = B // sub
    zero_c = jnp.zeros((Q, n_pairs), dtype=eta.dtype)
    zero_t = jnp.zeros((n_free, n_free), dtype=eta.dtype)
    zero_sq = jnp.zeros(sq_shape, dtype=eta.dtype)
    d_flats = _oakes_flat_tables(tabs)

    def body(
        carry: tuple[Array, Array, Array], xs: tuple[Array, Array, Array]
    ) -> tuple[tuple[Array, Array, Array], None]:
        c_acc, t1_acc, t2_acc = carry
        rows, g, last = xs
        # The group's tables are gathered once per block, not per sub-chunk.
        d_flats_g = [d[g] for d in d_flats]
        dlw_g = tabs.d_logw[g]
        lfids_g = tabs.lat_fids[g]

        def sub_body(acc: tuple[Array, Array], sub_rows: Array) -> tuple[tuple[Array, Array], None]:
            c_c = c_pad[sub_rows]

            def do_chunk(state: tuple[Array, Array]) -> tuple[Array, Array]:
                c_gq, t2_g = _oakes_chunk_terms(
                    tabs,
                    eta,
                    d_flats_g,
                    dlw_g,
                    lfids_g,
                    y_pad[sub_rows],
                    c_c,
                    h_pad[sub_rows],
                    g,
                    with_meat,
                )
                return state[0] + c_gq, state[1] + t2_g

            # Sub-chunks of padding rows only (count 0) are skipped.
            out: tuple[Array, Array] = jax.lax.cond(
                jnp.any(c_c > 0), do_chunk, lambda state: state, acc
            )
            return out, None

        (c_acc, t2_acc), _ = jax.lax.scan(sub_body, (c_acc, t2_acc), rows.reshape(n_sub, sub))

        def flush(state: tuple[Array, Array]) -> tuple[Array, Array]:
            c_mat, t1 = state
            return zero_c, t1 + _oakes_t1(tabs, eta, g, c_mat)

        c_acc, t1_acc = jax.lax.cond(last, flush, lambda state: state, (c_acc, t1_acc))
        return (c_acc, t1_acc, t2_acc), None

    (_, t1, sq), _ = jax.lax.scan(body, (zero_c, zero_t, zero_sq), (blk.rows, blk.group, blk.last))
    if with_meat:
        return t1 - sq[0], sq[1]
    return t1 - sq, None


def information_oakes(prob: CompiledProblem, eta: Array) -> Array:
    r"""Observed (posterior) information by Oakes' identity (Oakes, 1999; DESIGN.md §4.8, §15.18).

    .. math::
        I(\hat\eta)=-\Big[\frac{\partial^2Q_{\mathrm{post}}(\eta\mid\eta')}{\partial\eta\,\partial\eta^\top}
        +\frac{\partial^2Q_{\mathrm{post}}(\eta\mid\eta')}{\partial\eta\,\partial\eta'^\top}\Big]_{\eta=\eta'=\hat\eta}

    where :math:`Q_{\mathrm{post}}(\eta\mid\eta')=Q(\eta\mid\eta')+\log\pi(\eta)`. Reuses a
    single E-step, exploits the item/latent/prior block structure of the first term, and evaluates
    the cross term via pattern-chunked category co-occurrences and quadrature-node contractions
    without materializing ``(P, Q, n_free)`` intermediates. Adding :math:`\log\pi(\eta)`
    contributes :math:`-\nabla^2_\eta\log\pi(\hat\eta)` and keeps the exact identity with
    :func:`information_hessian`.
    """
    if eta.shape[0] == 0:
        return jnp.zeros((0, 0), dtype=eta.dtype)
    if prob.reduction is not None or prob.covariates is not None or prob.copulas:
        return _information_oakes_total(prob, eta)
    counts, _, h = _e_step_details(prob, eta)
    h_own = _oakes_own_hessian(prob, eta, counts)
    h_cross, _ = _oakes_cross_hessian(prob, eta, counts, h)
    info: Array = -(h_own + h_cross)
    return info


def information_oakes_and_cross_product(prob: CompiledProblem, eta: Array) -> tuple[Array, Array]:
    r""":func:`information_oakes` and the cross-product information from one pattern pass.

    The second output is
    :math:`B_{\mathrm{post}}=\sum_p c_p\,s_ps_p^\top-\nabla^2_\eta\log\pi(\hat\eta)`, the
    same as :func:`flexpyirt._robust_se.information_cross_product`: the pattern scores
    :math:`s_p=\sum_q h_{pq}\nabla_\eta\psi_{pq}` are the uncentered :math:`\bar s_p` of
    Oakes' cross term (DESIGN.md §15.20, §17.5). This is the bread and meat of the unweighted,
    unclustered ``se="sandwich"``. Models with a dimension reduction (bifactor, two-tier), with
    testlet copulas (DESIGN.md §40.5) or with a latent regression (whose Oakes information takes
    the total-derivative form, §34.6) take the separate passes.
    """
    if (
        prob.reduction is not None
        or prob.copulas
        or prob.covariates is not None
        or eta.shape[0] == 0
    ):
        from flexpyirt._robust_se import information_cross_product

        return information_oakes(prob, eta), information_cross_product(prob, eta)
    counts, _, h = _e_step_details(prob, eta)
    h_own = _oakes_own_hessian(prob, eta, counts)
    h_cross, meat = _oakes_cross_hessian(prob, eta, counts, h, with_meat=True)
    assert meat is not None
    d2_prior = jax.vmap(
        lambda x, kind, p1, p2: jax.grad(jax.grad(lambda v: eval_log_prior(v, kind, p1, p2)))(x)
    )(eta, prob.priors.kind, prob.priors.param1, prob.priors.param2)
    info: Array = -(h_own + h_cross)
    cross: Array = meat - jnp.diag(d2_prior)
    return info, cross


def _information_oakes_total(prob: CompiledProblem, eta: Array) -> Array:
    r"""Oakes' identity as a total derivative through the E-step (DESIGN.md §17.1).

    With :math:`F(\eta)=\nabla_\eta Q_{\mathrm{post}}(\eta\mid\eta')|_{\eta'=\eta}` (the
    complete-data gradient with the E-step weights computed at the same point),

    .. math::
        \frac{\mathrm dF}{\mathrm d\eta}
        =\frac{\partial^2Q_{\mathrm{post}}}{\partial\eta\,\partial\eta^\top}
        +\frac{\partial^2Q_{\mathrm{post}}}{\partial\eta\,\partial\eta'^\top}
        =-I(\hat\eta)

    (Oakes, 1999), evaluated by chunked forward-mode autodiff. Used for bifactor models, whose
    posterior is factorized over block grids rather than one joint grid, so the structured
    cross term of :func:`_oakes_cross_hessian` does not apply, and for latent regressions,
    whose patterns each have their own prior (DESIGN.md §34).
    """

    def complete_grad(e: Array) -> Array:
        counts, _, _ = _e_step_details(prob, e)
        out: Array = jax.grad(
            lambda x: expected_complete_loglik(prob, x, counts) + log_prior(prob, x)
        )(e)
        return out

    jac = _chunked_jacobian(complete_grad, eta)
    info: Array = -0.5 * (jac + jac.T)
    return info


def _bifactor_eap(prob: CompiledProblem, eta: Array) -> tuple[Array, Array]:
    r"""EAP and posterior SD of every factor of a bifactor model (DESIGN.md §17.1).

    .. math::
        \hat\theta_{p0}=\sum_g\theta_g h_{pg},\qquad
        \hat\theta_{ps}=\sum_{g,t}\theta_t h^{(s)}_{pgt}
    """
    red = prob.reduction
    assert red is not None
    h, h_block, _ = _bifactor_posterior(prob, eta)
    x = red.nodes_1d
    spec = jnp.sum(h_block[:, : red.n_specific], axis=2)  # (P, S, n) specific marginals
    mean_p = h @ red.primary_nodes  # (P, n_primary); the primary grid for two-tier (§17.2)
    var_p = h @ (red.primary_nodes**2) - mean_p**2
    mean_s = spec @ x
    var_s = spec @ (x**2) - mean_s**2
    mean = jnp.concatenate([mean_p, mean_s], axis=1)
    var = jnp.concatenate([var_p, var_s], axis=1)
    return mean, jnp.sqrt(jnp.maximum(var, 0.0))


def eap(prob: CompiledProblem, eta: Array) -> tuple[Array, Array]:
    r"""EAP and posterior SD of each pattern, using its group's latent distribution as prior.

    .. math::
        \hat{\boldsymbol\theta}_p=\sum_q\boldsymbol\theta_q h_{pq},\qquad
        \mathrm{SD}_{pm}=\Big(\sum_q\theta_{qm}^2 h_{pq}-\hat\theta_{pm}^2\Big)^{1/2}

    Returns arrays of shape ``(P,)`` when ``D = 1`` and ``(P, D)`` when ``D > 1``. Bifactor
    models use the factorized posterior (:func:`_bifactor_eap`).
    """
    if prob.reduction is not None:
        return _bifactor_eap(prob, eta)
    h = jax.nn.softmax(_log_joint(prob, eta), axis=1)
    mean = h @ prob.nodes
    var = h @ (prob.nodes**2) - mean**2
    sd = jnp.sqrt(jnp.maximum(var, 0.0))
    if prob.nodes.ndim == 2 and prob.nodes.shape[1] == 1:
        return mean[:, 0], sd[:, 0]
    return mean, sd
