"""Ability scoring kernels (Core layer, DESIGN.md §8, §15.21–§15.25).

Pure JAX functions on :class:`~flexpyirt._core.CompiledProblem` pytrees. Every derivative (score,
observed information, Fisher test information, and its derivative for WLE) comes from JAX
automatic differentiation — no hand-written item-family derivatives. All shapes are static so
every kernel runs inside ``jit`` with compressed, bucket-padded response patterns (DESIGN.md §4.1).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from flexpyirt._core import (
    CompiledProblem,
    FamilyBlock,
    _expand,
    _log_joint,
    eap,
    full_responses,
    latent_means,
    testlet_information,
    testlet_observed,
    testlet_pattern_loglik,
)
from flexpyirt.items import (
    DichotomousKernel,
    FourPLKernel,
    GPCMKernel,
    GradedKernel,
    ItemKernel,
    NominalKernel,
)

__all__ = [
    "map_scores",
    "ml_scores",
    "plausible_values",
    "wle_scores",
]

_N_HALVINGS = 30
"""Number of backtracking step sizes ``2^-k`` evaluated together in 1-D safeguarded Newton."""
_MAX_STEP = 10.0
"""Cap on a single 1-D Newton or gradient-fallback step to avoid exponential overflow."""
_MAX_ITER = 80
"""Maximum Newton iterations per pattern in ``_newton_1d``."""
_GRAD_TOL = 1e-11
"""First-derivative convergence tolerance for 1-D safeguarded Newton."""
_STEP_TOL = 1e-12
"""Minimum step size below which 1-D safeguarded Newton stops."""
_MAX_THETA = 20.0
"""Absolute bound for ML and WLE optimization (matches mirt's default ``max_theta = 20``)."""
_ML_MAX_SE = 30.0
"""SE threshold above which a flat-tail ML solution is treated as diverging (mirt convention)."""
_START_GRID_SPACING = 0.5
"""Spacing of the start grid of the 1-D mode searches times the largest absolute slope."""
_START_GRID_SIZES = (161, 321, 641, 1281)
"""Allowed sizes of the start grid on ``[-20, 20]`` (spacings 0.25, 0.125, 0.0625, 0.03125)."""
_STEEP_STARTS = 81
"""Start points across the transition of an item too steep for the start grid (§15.52)."""
_STEEP_LOGIT = 20.0
"""Half-width, in logits, of the range around a steep item's location covered by those starts."""
_START_GAIN = 1e-9
"""Excess over the maximum found from EAP that a result of the 1-D or D-dimensional searches
needs to replace it."""
_BRACKETS = 8
"""Cells bracketing a local maximum refined by the 1-D multimodal search (DESIGN.md §15.55)."""
_GRAD_ELEMENTS = 2
"""Elements per point of the 1-D multimodal search relative to the objective alone: it
evaluates the value and the derivative together, in forward mode (§15.55)."""
_MAX_START_NODES = 4096
"""Largest number of quadrature nodes used as second starts of the D-dimensional searches."""
_START_MARGIN = 0.5
"""Distance kept between the start nodes and the bound of the ML and WLE searches."""
_START_BATCH = 64
"""Patterns searched together when the D-dimensional searches evaluate the start nodes."""
_CHUNK_ELEMENTS = 1 << 23
"""Budget, in ``(start, item, category)`` elements, of one chunk of WLE patterns (§15.54).

About 8.4 million elements, 64 MiB per float64 intermediate. The WLE searches evaluate the
objective, which holds the test information and its derivative, at every start point of every
pattern in a chunk at once; :func:`_pattern_batch_size` sizes the chunks to this budget.
"""
_PV_GRID_POINTS = 501
"""Number of equispaced nodes for continuous piecewise-linear inverse-CDF PV sampling."""
_PV_LATTICE_POINTS = {2: 61, 3: 25}
"""Points per dimension of the per-pattern PV lattice for ``D = 2, 3`` (DESIGN.md §15.42)."""
_PV_SPAN_SD = 6.0
"""Half-width of the per-pattern PV lattice in posterior SDs around EAP."""


def _expand_items(prob: CompiledProblem, eta: Array) -> tuple[Array, ...]:
    """Per family, ``(G, J_f, P_f)`` item parameters expanded from ``eta``."""
    return tuple(_expand(eta, fam.fixed_values, fam.free_index) for fam in prob.families)


def _expand_latent(prob: CompiledProblem, eta: Array) -> Array:
    """``(G, L_D)`` latent parameters (``(mean, var)`` for ``D = 1``) expanded from ``eta``."""
    return _expand(eta, prob.latent.fixed_values, prob.latent.free_index)


def _pattern_loglik(
    theta: Array,
    y_p: Array,
    g_p: Array,
    families: tuple[FamilyBlock, ...],
    xi_list: tuple[Array, ...],
) -> Array:
    r"""Log-likelihood :math:`\log L(\theta\mid y_p)` for one pattern, dropping missing items."""
    t1 = jnp.reshape(theta, (1, -1))  # (1, D): kernels always receive (Q, D) nodes (§20)
    total = jnp.zeros((), dtype=theta.dtype)
    for fam, xi in zip(families, xi_list, strict=True):
        y_f = y_p[fam.columns]  # (J_f,)
        xi_g = xi[g_p]  # (J_f, P_f)

        def _lp_item(p: Array, k: ItemKernel = fam.kernel) -> Array:
            return k.log_prob(t1, p)[0]

        lp = jax.vmap(_lp_item)(xi_g)  # (J_f, K_f)
        y_safe = jnp.maximum(y_f, 0)
        picked = lp[jnp.arange(y_f.shape[0]), y_safe]
        total = total + jnp.sum(jnp.where(y_f >= 0, picked, 0.0))
    return total


def _pattern_info(
    theta: Array,
    y_p: Array,
    g_p: Array,
    families: tuple[FamilyBlock, ...],
    xi_list: tuple[Array, ...],
) -> Array:
    r"""Observed-item Fisher test information :math:`I(\theta)` via JAX autodiff.

    .. math::
        I(\theta) = \sum_{j:\,y_{pj}\ge 0}\sum_{k=0}^{K_j-1}
            P_{jk}(\theta)\left(\frac{\partial\log P_{jk}(\theta)}{\partial\theta}\right)^2.
    """
    total = jnp.zeros((), dtype=theta.dtype)
    for fam, xi in zip(families, xi_list, strict=True):
        y_f = y_p[fam.columns]
        xi_g = xi[g_p]

        def _item_info(p: Array, k: ItemKernel = fam.kernel) -> Array:
            def lp_fn(t: Array) -> Array:
                return k.log_prob(jnp.reshape(t, (1, 1)), p)[0]

            lp = lp_fn(theta)
            dlp = jax.jacfwd(lp_fn)(theta)
            return jnp.sum(jnp.exp(lp) * (dlp * dlp))

        infos = jax.vmap(_item_info)(xi_g)
        total = total + jnp.sum(jnp.where(y_f >= 0, infos, 0.0))
    return total


def _pattern_numbers(prob: CompiledProblem) -> Array:
    """``(P,)`` row numbers of the patterns (the testlet terms look their sub-patterns up)."""
    return jnp.arange(prob.y.shape[0])


def _pattern_flags(
    y_p: Array,
    g_p: Array,
    families: tuple[FamilyBlock, ...],
    xi_list: tuple[Array, ...],
) -> tuple[Array, Array, Array]:
    """Return ``(all_missing, all_low, all_high)`` scalar booleans for one pattern."""
    n_obs = jnp.asarray(0, dtype=jnp.int32)
    n_low = jnp.asarray(0, dtype=jnp.int32)
    n_high = jnp.asarray(0, dtype=jnp.int32)
    for fam, xi in zip(families, xi_list, strict=True):
        y_f = y_p[fam.columns]
        # Every ItemKernel places the slope parameter "a" at index 0.
        # Items with a == 0 carry zero information about theta and are treated like missing.
        a = xi[g_p, :, 0]
        obs = (y_f >= 0) & (a != 0.0)
        if isinstance(fam.kernel, NominalKernel) and fam.kernel.n_categories > 2:
            # D = 1 only: on this branch ML / WLE scoring is unidimensional (FitResult.score), so
            # the slope is the single parameter at index 0 and ak1..ak{K-2} follow it. A
            # multidimensional ML / WLE path must not reuse this slicing (slopes a1..aD come
            # first, and extremes then depend on the direction in theta-space).
            n_ak = fam.kernel.n_categories - 2
            n_j = xi.shape[1]
            ak = jnp.concatenate(
                [
                    jnp.zeros((n_j, 1), dtype=xi.dtype),
                    xi[g_p, :, 1 : 1 + n_ak],
                    jnp.full((n_j, 1), float(fam.kernel.n_categories - 1), dtype=xi.dtype),
                ],
                axis=1,
            )
            s = a[:, None] * ak  # (J_f, K_f)
            y_safe = jnp.maximum(y_f, 0)
            s_obs = s[jnp.arange(n_j), y_safe]
            is_low = obs & (s_obs == jnp.min(s, axis=1))
            is_high = obs & (s_obs == jnp.max(s, axis=1))
        else:
            top = fam.kernel.n_categories - 1
            low_cat = jnp.where(a > 0.0, 0, top)
            high_cat = jnp.where(a > 0.0, top, 0)
            is_low = obs & (y_f == low_cat)
            is_high = obs & (y_f == high_cat)
        n_obs = n_obs + jnp.sum(obs, dtype=jnp.int32)
        n_low = n_low + jnp.sum(is_low, dtype=jnp.int32)
        n_high = n_high + jnp.sum(is_high, dtype=jnp.int32)
    all_missing = n_obs == 0
    all_low = (n_obs > 0) & (n_low == n_obs)
    all_high = (n_obs > 0) & (n_high == n_obs)
    return all_missing, all_low, all_high


def _newton_1d(f: Callable[[Array], Array], x0: Array, lo: Array, hi: Array) -> Array:
    r"""Safeguarded 1-D Newton ascent maximizing scalar ``f`` over ``(lo, hi)`` (§15.22).

    First and second derivatives come from JAX autodiff. Falls back to a capped gradient step
    when :math:`f''(x)\ge -10^{-12}` (non-concave regions, e.g. 3PL/4PL) and evaluates step sizes
    :math:`2^{-k}` (:math:`k=0,\dots,29`) in parallel with ``vmap`` so :math:`f` never decreases.
    """
    grad_fn = jax.grad(f)
    hess_fn = jax.grad(grad_fn)
    zero = jnp.asarray(0, dtype=jnp.int32)
    one = jnp.asarray(1, dtype=jnp.int32)
    steps = 0.5 ** jnp.arange(_N_HALVINGS, dtype=x0.dtype)

    def cond(state: tuple[Array, Array, Array]) -> Array:
        _, it, done = state
        return (~done) & (it < _MAX_ITER)

    def body(state: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        x, it, _ = state
        fx = f(x)
        g = grad_fn(x)
        h = hess_fn(x)
        concave = jnp.isfinite(h) & (h < -1e-12)
        newton_dir = jnp.where(concave, -g / jnp.where(concave, h, -1.0), g)
        is_ascent = jnp.isfinite(newton_dir) & (g * newton_dir > 0.0)
        direction = jnp.where(is_ascent, newton_dir, jnp.where(jnp.isfinite(g), g, 0.0))
        direction = jnp.clip(direction, -_MAX_STEP, _MAX_STEP)

        raw = x + steps * direction
        lo_val = jnp.where(jnp.isfinite(lo), lo, x)
        hi_val = jnp.where(jnp.isfinite(hi), hi, x)
        cands = jnp.where(
            raw <= lo,
            x + 0.5 * (lo_val - x),
            jnp.where(raw >= hi, x + 0.5 * (hi_val - x), raw),
        )
        vals = jax.vmap(f)(cands)
        inside = (cands > lo) & (cands < hi)
        ok = inside & jnp.isfinite(vals) & (vals >= fx)
        any_ok = jnp.any(ok)
        best = cands[jnp.argmax(ok)]
        # Near the mode, f(x) is flat to float64 rounding (~sqrt(eps) ~ 1e-8 in x); if strict
        # value ascent hits the 1-ULP floor on a strictly concave region, allow a single Newton
        # polish step when it strictly reduces |g| within 1-ULP objective noise.
        polish_x = cands[0]
        polish_val = vals[0]
        polish_ok = (
            (~ok[0])
            & concave
            & inside[0]
            & jnp.isfinite(polish_val)
            & (polish_val >= fx - 1e-14 * (1.0 + jnp.abs(fx)))
            & (jnp.abs(grad_fn(polish_x)) < 0.5 * jnp.abs(g))
        )
        moved = polish_ok | any_ok
        x_next = jnp.where(polish_ok, polish_x, jnp.where(any_ok, best, x))
        step_size = jnp.abs(x_next - x)
        done = (
            (~jnp.isfinite(fx))
            | (~jnp.isfinite(g))
            | (jnp.abs(g) < _GRAD_TOL)
            | (~moved)
            | (step_size < _STEP_TOL)
        )
        return x_next, it + one, done

    x_fin, _, _ = jax.lax.while_loop(cond, body, (x0, zero, jnp.asarray(False)))
    return x_fin


def start_grid_size(prob: CompiledProblem, eta: Array) -> int:
    r"""Return the number of start-grid points for this problem's 1-D mode searches (§15.52).

    The log-likelihood of an item changes over a range of :math:`\theta` of the order
    :math:`1/|a_j|`, so the grid on :math:`[-20, 20]` has a spacing of at most
    :math:`0.5/\max_j|a_j|`: the smallest of 161, 321, 641 and 1281 points that gives it (1281,
    a spacing of 0.03125, for slopes above 16). Called outside ``jit``: the size is a static
    argument of the scoring kernels.
    """
    slopes = [np.abs(np.asarray(xi[..., 0])) for xi in _expand_items(prob, eta)]
    largest = max((float(a.max()) for a in slopes if a.size), default=1.0)
    if not np.isfinite(largest):
        return _START_GRID_SIZES[-1]
    for size in _START_GRID_SIZES:
        if 2.0 * _MAX_THETA / (size - 1) * largest <= _START_GRID_SPACING:
            return size
    return _START_GRID_SIZES[-1]


def concave_kernels(kernels: Iterable[ItemKernel]) -> bool:
    r"""Whether every :math:`\log P_{jk}(\boldsymbol\theta)` of these kernels is concave.

    True for 2PL / Rasch, graded, (generalized) partial credit and nominal kernels: each
    :math:`\log P_{jk}` is a concave function of linear predictors
    :math:`\mathbf a_j^\top\boldsymbol\theta+d`, so it is concave in the vector
    :math:`\boldsymbol\theta` for any number of factors. 3PL / 4PL and custom kernels are
    not covered.
    """
    concave = (DichotomousKernel, GradedKernel, GPCMKernel, NominalKernel)
    return all(type(kernel) in concave for kernel in kernels)


def _steep(slope: Any) -> Any:
    """Whether the finest start grid is coarser than ``0.5 / |slope|`` (DESIGN.md §15.52)."""
    finest = 2.0 * _MAX_THETA / (_START_GRID_SIZES[-1] - 1)
    return finest * abs(slope) > _START_GRID_SPACING


def steep_item_count(prob: CompiledProblem, eta: Array) -> int:
    r"""Return the largest number of steep dichotomous items in a family (DESIGN.md §15.52).

    The start grid keeps a spacing of :math:`0.5/|a_j|` up to :math:`|a_j|=16`. For a steeper
    2PL / 3PL / 4PL item the same spacing is kept around its location only (see
    :func:`_steep_item_starts`). The count (the largest over families and groups) sizes those
    start points; it is 0 when no such item exists, so the scoring kernels of ordinary models
    are unchanged. Called outside ``jit``: the count is a static argument.
    """
    largest = 0
    for fam, xi in zip(prob.families, _expand_items(prob, eta), strict=True):
        if type(fam.kernel) in (DichotomousKernel, FourPLKernel):
            steep = np.asarray(_steep(np.asarray(xi[..., 0])))  # (G, J_f)
            largest = max(largest, int(steep.sum(axis=-1).max()) if steep.size else 0)
    return largest


def _steep_item_starts(
    y_p: Array,
    g_p: Array,
    families: tuple[FamilyBlock, ...],
    xi_list: tuple[Array, ...],
    n_steep_items: int,
    fill: Array,
) -> Array:
    r"""Start points around the locations of one pattern's steep items (DESIGN.md §15.52).

    The response probability of a 2PL / 3PL / 4PL item depends on :math:`\theta` through
    :math:`z_j=a_j\theta+d_j`, and its logarithm is within :math:`e^{-|z_j|}` (times a factor
    that depends on the asymptotes) of a constant or of a straight line once :math:`|z_j|` is
    large. For each observed item with :math:`|a_j|>16` the points are

    .. math::
        \theta=\frac{z-d_j}{a_j},\qquad z=-20,-19.5,\dots,20,

    81 of them, a spacing of :math:`0.5/|a_j|`, clipped to :math:`[-20, 20]`. The range is wider
    than the transition itself (about :math:`|z_j|\le 8`) because a maximum can sit on the flat
    side of a steep item, where the item's :math:`e^{-|z_j|}` balances a small slope from the
    other items.

    Each family contributes the points of its ``n_steep_items`` steepest items (fewer if it
    has fewer items), so the shape does not depend on the values; the entries of items that
    are not steep or not observed are ``fill``.
    """
    logits = jnp.linspace(-_STEEP_LOGIT, _STEEP_LOGIT, _STEEP_STARTS, dtype=fill.dtype)
    blocks = []
    for fam, xi in zip(families, xi_list, strict=True):
        if n_steep_items == 0 or type(fam.kernel) not in (DichotomousKernel, FourPLKernel):
            continue
        # Both kernels order their parameters (a, d, ...).
        slope_all = xi[g_p, :, 0]
        steepest = jnp.argsort(-jnp.abs(slope_all))[: min(n_steep_items, slope_all.shape[0])]
        slope = slope_all[steepest]
        intercept = xi[g_p, :, 1][steepest]
        steep = (y_p[fam.columns][steepest] >= 0) & _steep(slope)
        safe_slope = jnp.where(steep, slope, 1.0)
        points = (logits[None, :] - intercept[:, None]) / safe_slope[:, None]
        inside = _MAX_THETA * (1.0 - 1e-6)
        points = jnp.clip(points, -inside, inside)
        blocks.append(jnp.where(steep[:, None], points, fill).ravel())
    if not blocks:
        return jnp.zeros((0,), dtype=fill.dtype)
    return jnp.concatenate(blocks)


def _concave_in_theta(prob: CompiledProblem) -> bool:
    r"""Whether :math:`\log L(\theta\mid y)` is concave for every pattern (DESIGN.md §15.52).

    True when every item is a 2PL / Rasch, graded, (generalized) partial credit or nominal item
    and there are no testlets: each :math:`\log P_{jk}(\theta)` is then concave
    (:func:`concave_kernels`), for one factor or several (§15.52, §15.53). 3PL / 4PL items, testlets
    and custom item models are not covered. Decided from the problem's structure, so it is a
    Python value inside ``jit``.
    """
    return not prob.copulas and concave_kernels(fam.kernel for fam in prob.families)


def _global_newton_1d(
    f: Callable[[Array], Array],
    x0: Array,
    lo: Array,
    hi: Array,
    n_grid: int,
    extra_starts: Array | None = None,
) -> Array:
    r"""Maximize scalar ``f`` over ``(lo, hi)`` from ``x0`` and from grid brackets (§15.52, §15.55).

    ``f`` need not be concave (3PL / 4PL asymptotes, testlets, custom items), and
    :func:`_newton_1d` from one start finds the local maximum of that start's basin only. After
    the search from ``x0``, ``f`` and :math:`f'` are evaluated together (forward mode,
    ``jax.jvp``) on ``n_grid`` equispaced points of :math:`[-20, 20]` and on ``extra_starts`` (the
    transitions of steep items), sorted into :math:`x_1\le\dots\le x_n`. A cell with

    .. math::
        f'(x_i) > 0 \ge f'(x_{i+1})

    brackets a local maximum even when no point is near its top. The :data:`_BRACKETS` cells
    with the highest end-point value :math:`\max(f(x_i), f(x_{i+1}))` are each refined by
    :func:`_newton_1d` from that end point, bounded to the cell, and one more search starts from
    the point with the highest value (the earlier grid search, so every maximum it found is
    still found). A result replaces the one from ``x0`` only when its value is higher by more
    than :data:`_START_GAIN`; the highest such result is returned. Non-finite values and
    derivatives bracket nothing, and the cell holding the maximum found from ``x0`` is not
    searched again. Only the searches a pattern needs run, one after another, so under ``vmap``
    a batch runs as many as its pattern with the most (none for most patterns of most models).
    """
    from_x0 = _newton_1d(f, x0, lo, hi)
    f_x0 = f(from_x0)
    f_x0 = jnp.where(jnp.isfinite(f_x0), f_x0, -jnp.inf)
    grid = jnp.linspace(-_MAX_THETA, _MAX_THETA, n_grid, dtype=x0.dtype)[1:-1]
    if extra_starts is not None and extra_starts.shape[0] > 0:
        grid = jnp.sort(jnp.concatenate([grid, extra_starts]))
    # Forward mode: one pass gives f and f' of a scalar, with no reverse-mode tape.
    values, slopes = jax.vmap(lambda x: jax.jvp(f, (x,), (jnp.ones_like(x),)))(grid)
    finite = jnp.isfinite(values) & jnp.isfinite(slopes)
    values = jnp.where(finite, values, -jnp.inf)
    rising = finite & (slopes > 0.0)
    falling = finite & (slopes <= 0.0)
    bracket = rising[:-1] & falling[1:]
    left_higher = values[:-1] >= values[1:]
    score = jnp.where(bracket, jnp.maximum(values[:-1], values[1:]), -jnp.inf)
    n_brackets = min(_BRACKETS, int(score.shape[0]))
    top_score, cells = jax.lax.top_k(score, n_brackets)
    cell_lo = grid[cells]
    cell_hi = grid[cells + 1]
    # The cell holding the maximum found from x0 has been searched already.
    used = jnp.isfinite(top_score) & ~((cell_lo <= from_x0) & (from_x0 <= cell_hi))
    cell_x0 = jnp.where(left_higher[cells], cell_lo, cell_hi)
    best = jnp.argmax(values)
    higher = values[best] > f_x0 + _START_GAIN
    # Searches to run (the one from the best point, then the brackets), the used ones first.
    wanted = jnp.concatenate([higher[None], used])
    order = jnp.argsort(~wanted, stable=True)
    starts = jnp.concatenate([grid[best][None], cell_x0])[order]
    bounds_lo = jnp.concatenate([lo[None], cell_lo])[order]
    bounds_hi = jnp.concatenate([hi[None], cell_hi])[order]
    n_wanted = jnp.sum(wanted, dtype=jnp.int32)

    def cond(state: tuple[Array, Array, Array]) -> Array:
        return state[0] < n_wanted

    def body(state: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        k, x_best, f_best = state
        x = _newton_1d(f, starts[k], bounds_lo[k], bounds_hi[k])
        fx = f(x)
        better = jnp.isfinite(fx) & (fx > f_best)
        return k + 1, jnp.where(better, x, x_best), jnp.where(better, fx, f_best)

    k0 = jnp.asarray(0, dtype=jnp.int32)
    _, found, _ = jax.lax.while_loop(cond, body, (k0, from_x0, f_x0 + _START_GAIN))
    return found


def _mvn_mean_cov(params: Array, n_factors: int) -> tuple[Array, Array]:
    r"""Mean vector and covariance :math:`\Sigma_{ij}=\rho_{ij}\sqrt{v_iv_j}` from latent params.

    ``params`` follows :func:`~flexpyirt.latent.latent_param_names`:
    ``(mean_1..D, var_1..D, cor_12, cor_13, .., cor_{D-1,D})``.
    """
    means = params[:n_factors]
    sd = jnp.sqrt(params[n_factors : 2 * n_factors])
    corr = jnp.eye(n_factors, dtype=params.dtype)
    k = 2 * n_factors
    for i in range(n_factors):
        for j in range(i + 1, n_factors):
            corr = corr.at[i, j].set(params[k]).at[j, i].set(params[k])
            k += 1
    return means, corr * sd[:, None] * sd[None, :]


def _newton_nd(f: Callable[[Array], Array], x0: Array, bound: float | None = None) -> Array:
    r"""Safeguarded Newton ascent maximizing scalar ``f`` over :math:`\mathbb R^D` (§15.39).

    Gradient and Hessian come from JAX autodiff. The Newton direction
    :math:`-H^{-1}\nabla f` is used when :math:`H` is negative definite (all eigenvalues
    :math:`<-10^{-12}`), otherwise the gradient; the step is capped at norm ``_MAX_STEP`` and the
    step sizes :math:`2^{-k}` (:math:`k=0,\dots,29`) are evaluated in parallel so :math:`f`
    never decreases (the D-dimensional analogue of ``_newton_1d``). With ``bound``, candidates
    outside the open box :math:`|\theta_m| < \text{bound}` are rejected (mirt's ``max_theta``).
    """
    grad_fn = jax.grad(f)
    hess_fn = jax.hessian(f)

    def f_in_box(x: Array) -> Array:
        if bound is None:
            return f(x)
        inside = jnp.all(jnp.abs(x) < bound)
        return jnp.where(inside, f(jnp.where(inside, x, 0.0)), -jnp.inf)

    zero = jnp.asarray(0, dtype=jnp.int32)
    one = jnp.asarray(1, dtype=jnp.int32)
    steps = 0.5 ** jnp.arange(_N_HALVINGS, dtype=x0.dtype)

    def cond(state: tuple[Array, Array, Array]) -> Array:
        _, it, done = state
        return (~done) & (it < _MAX_ITER)

    def body(state: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        x, it, _ = state
        fx = f(x)
        g = grad_fn(x)
        h = hess_fn(x)
        finite_h = jnp.all(jnp.isfinite(h))
        h_safe = jnp.where(finite_h, h, -jnp.eye(x.shape[0], dtype=x.dtype))
        neg_def = finite_h & (jnp.max(jnp.linalg.eigvalsh(h_safe)) < -1e-12)
        newton_dir = -jnp.linalg.solve(
            jnp.where(neg_def, h_safe, -jnp.eye(x.shape[0], dtype=x.dtype)), g
        )
        direction = jnp.where(neg_def, newton_dir, g)
        direction = jnp.where(jnp.all(jnp.isfinite(direction)), direction, 0.0)
        norm = jnp.sqrt(jnp.sum(direction * direction))
        direction = direction * jnp.minimum(1.0, _MAX_STEP / jnp.where(norm > 0.0, norm, 1.0))

        cands = x[None, :] + steps[:, None] * direction[None, :]
        vals = jax.vmap(f_in_box)(cands)
        ok = jnp.isfinite(vals) & (vals >= fx)
        any_ok = jnp.any(ok)
        best = cands[jnp.argmax(ok)]
        # Newton polish near the mode, where f is flat to rounding (see _newton_1d).
        polish_ok = (
            (~ok[0])
            & neg_def
            & jnp.isfinite(vals[0])
            & (vals[0] >= fx - 1e-14 * (1.0 + jnp.abs(fx)))
            & (jnp.max(jnp.abs(grad_fn(cands[0]))) < 0.5 * jnp.max(jnp.abs(g)))
        )
        moved = polish_ok | any_ok
        x_next = jnp.where(polish_ok, cands[0], jnp.where(any_ok, best, x))
        step_size = jnp.max(jnp.abs(x_next - x))
        done = (
            (~jnp.isfinite(fx))
            | (~jnp.all(jnp.isfinite(g)))
            | (jnp.max(jnp.abs(g)) < _GRAD_TOL)
            | (~moved)
            | (step_size < _STEP_TOL)
        )
        return x_next, it + one, done

    x_fin, _, _ = jax.lax.while_loop(cond, body, (x0, zero, jnp.asarray(False)))
    return x_fin


def start_nodes(nodes: Array, bound: float | None = None) -> Array:
    r"""``(S, D)`` second starts of the D-dimensional mode searches (DESIGN.md §15.53).

    The quadrature nodes themselves, or :data:`_MAX_START_NODES` of them evenly spaced in node
    order when there are more. The ML and WLE objectives have no prior and are searched over
    the open box :math:`|\theta_m| < \text{bound}`, which the nodes (placed where the latent
    density is) do not fill: with ``bound`` the same nodes scaled about the origin until their
    largest coordinate is ``bound - 0.5`` are added, so ``S`` doubles.
    """
    n_nodes = int(nodes.shape[0])
    if n_nodes > _MAX_START_NODES:
        keep = np.round(np.linspace(0, n_nodes - 1, _MAX_START_NODES)).astype(np.int64)
        nodes = nodes[jnp.asarray(keep)]
    if bound is None:
        return nodes
    reach = jnp.max(jnp.abs(nodes))
    wide = nodes * ((bound - _START_MARGIN) / jnp.where(reach > 0.0, reach, 1.0))
    inside = jnp.clip(nodes, -bound + _START_MARGIN, bound - _START_MARGIN)
    return jnp.concatenate([inside, wide], axis=0)


def _axis_starts(x0: Array, spread: Array, bound: float | None = None) -> Array:
    r"""``(2D, D)`` starts :math:`\mathbf x_0\pm 2\,s_m\mathbf e_m` along each axis (§15.55).

    ``spread`` is the posterior SD of each coordinate at EAP. With ``bound`` the points are
    clipped to :math:`|\theta_m|\le\text{bound}-0.5`, like :func:`start_nodes`.
    """
    shift = jnp.diag(2.0 * jnp.where(jnp.isfinite(spread), spread, 0.0))
    points = jnp.concatenate([x0[None, :] + shift, x0[None, :] - shift], axis=0)
    if bound is not None:
        points = jnp.clip(points, -bound + _START_MARGIN, bound - _START_MARGIN)
    return points


def _global_newton_nd(
    f: Callable[[Array], Array],
    x0: Array,
    starts: Array,
    bound: float | None = None,
    spread: Array | None = None,
) -> Array:
    r"""Maximize scalar ``f`` from ``x0`` and from the best of ``starts`` (DESIGN.md §15.53).

    The D-dimensional analogue of :func:`_global_newton_1d`. After the search from ``x0``,
    ``f`` is evaluated at the ``(S, D)`` points ``starts`` and, with ``spread`` (the posterior
    SDs at EAP), at :math:`\mathbf x_0\pm 2\,s_m\mathbf e_m` (:func:`_axis_starts`, §15.55).
    If its largest value there exceeds the maximum found by more than :data:`_START_GAIN`, a
    second search starts from that point, and the higher of the two results is returned.
    Otherwise the second search starts at the maximum found and stops at once.
    """
    from_x0 = _newton_nd(f, x0, bound)
    f_x0 = f(from_x0)
    f_x0 = jnp.where(jnp.isfinite(f_x0), f_x0, -jnp.inf)
    if spread is not None:
        starts = jnp.concatenate([starts, _axis_starts(x0, spread, bound)], axis=0)
    values = jax.vmap(f)(starts)
    values = jnp.where(jnp.isfinite(values), values, -jnp.inf)
    best = jnp.argmax(values)
    higher = values[best] > f_x0 + _START_GAIN
    from_start = _newton_nd(f, jnp.where(higher, starts[best], from_x0), bound)
    f_start = f(from_start)
    return jnp.where(higher & jnp.isfinite(f_start) & (f_start > f_x0), from_start, from_x0)


def _pattern_batch_size(prob: CompiledProblem, n_points: int) -> int:
    r"""Patterns per chunk when each evaluates its objective at ``n_points`` points (§15.54).

    One evaluation of the objective at one point holds :math:`\sum_f J_f K_f` elements per
    intermediate (log-probabilities and, for WLE, their derivatives in :math:`\theta`), so a
    chunk of :math:`B` patterns holds :math:`B\cdot n_{\text{points}}\sum_f J_f K_f`. The
    largest :math:`B\ge 1` that keeps this within :data:`_CHUNK_ELEMENTS`. Static: it depends on
    shapes only.
    """
    per_point = sum(int(fam.columns.shape[0]) * fam.kernel.n_categories for fam in prob.families)
    per_pattern = max(1, n_points * max(1, per_point))
    return max(1, _CHUNK_ELEMENTS // per_pattern)


def _grid_batch_size(prob: CompiledProblem, n_grid: int, n_steep_items: int) -> int:
    r"""Patterns per chunk of the 1-D multimodal search (DESIGN.md §15.54, §15.55).

    Each pattern evaluates the objective and its derivative at the ``n_grid - 2`` interior grid
    points and the :data:`_STEEP_STARTS` points of up to ``n_steep_items`` steep items per
    family; :data:`_GRAD_ELEMENTS` counts the derivative's extra intermediates.
    """
    n_starts = n_grid + _STEEP_STARTS * n_steep_items * len(prob.families)
    return _pattern_batch_size(prob, _GRAD_ELEMENTS * n_starts)


def _map_patterns(
    solve_one: Callable[..., tuple[Array, Array]],
    *args: Array,
    batched: bool,
    batch_size: int = _START_BATCH,
) -> tuple[Array, Array]:
    """Apply ``solve_one`` to every pattern: ``vmap``, or chunks of patterns when ``batched``.

    The searches with start points hold an ``(S, J, K)`` array per pattern, so they run
    ``batch_size`` patterns at a time (``jax.lax.map``; each chunk is a ``vmap``). Every pattern
    is solved on its own, so the results do not depend on ``batch_size``; when it covers every
    pattern this is the plain ``vmap``.
    """
    out: tuple[Array, Array]
    if batched and batch_size < int(args[0].shape[0]):
        out = jax.lax.map(lambda row: solve_one(*row), args, batch_size=batch_size)
    else:
        out = jax.vmap(solve_one)(*args)
    return out


def _map_scores_multidim(
    prob: CompiledProblem, eta: Array, multimodal: bool = False
) -> tuple[Array, Array]:
    r"""MAP scores for :math:`D\in\{2,3\}` with the multivariate normal latent prior (§15.39).

    .. math::
        f(\boldsymbol\theta) = \log L(\boldsymbol\theta\mid y_p)
            - \tfrac12(\boldsymbol\theta-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}
              (\boldsymbol\theta-\boldsymbol\mu),
        \qquad \mathrm{SE}_m = \big[(-\nabla^2 f(\hat{\boldsymbol\theta}))^{-1}\big]_{mm}^{1/2}.

    Starts from EAP; with ``multimodal``, from the best quadrature node as well unless the
    objective is concave (DESIGN.md §15.53, §15.55). All-missing patterns return the prior mean and
    :math:`\sqrt{\Sigma_{mm}}`. Under a latent regression the prior mean is each pattern's
    :math:`\boldsymbol\mu+B^\top\mathbf x_p` (DESIGN.md §34.12). Testlets with a copula add
    their sub-pattern terms :math:`\log P_c(u\mid\boldsymbol\theta)` to :math:`\log L`
    (DESIGN.md §40.6).
    """
    n_factors = int(prob.nodes.shape[1])
    theta0, spread = eap(prob, eta)  # (P, D)
    xi_list = _expand_items(prob, eta)
    lat = _expand_latent(prob, eta)
    pattern_means = latent_means(prob, eta)  # (P, D)
    # With the normal prior, the objective is concave when log L is (§15.53).
    search = multimodal and not _concave_in_theta(prob)
    starts = start_nodes(prob.nodes)

    def solve_one(
        y_p: Array, g_p: Array, t0: Array, s_p: Array, mu: Array, p: Array
    ) -> tuple[Array, Array]:
        _, cov = _mvn_mean_cov(lat[g_p], n_factors)
        prec = jnp.linalg.inv(cov)

        def objective(t: Array) -> Array:
            dev = t - mu
            quad: Array = dev @ prec @ dev
            item_part = _pattern_loglik(t, y_p, g_p, prob.families, xi_list)
            return item_part + testlet_pattern_loglik(prob, eta, t, p, g_p) - 0.5 * quad

        if search:
            theta_hat = _global_newton_nd(objective, t0, starts, spread=s_p)
        else:
            theta_hat = _newton_nd(objective, t0)
        h = jax.hessian(objective)(theta_hat)
        finite = jnp.all(jnp.isfinite(h))
        h_safe = jnp.where(finite, h, -jnp.eye(n_factors, dtype=h.dtype))
        neg_def = finite & (jnp.max(jnp.linalg.eigvalsh(h_safe)) < 0.0)
        cov_hat = jnp.linalg.inv(-jnp.where(neg_def, h_safe, -jnp.eye(n_factors, dtype=h.dtype)))
        se = jnp.where(neg_def, jnp.sqrt(jnp.diag(cov_hat)), jnp.nan)
        return theta_hat, se

    return _map_patterns(
        solve_one,
        prob.y,
        prob.group,
        theta0,
        spread,
        pattern_means,
        _pattern_numbers(prob),
        batched=search,
    )


def map_scores(
    prob: CompiledProblem,
    eta: Array,
    n_grid: int = _START_GRID_SIZES[0],
    n_steep_items: int = 0,
    multimodal: bool = False,
) -> tuple[Array, Array]:
    r"""Bayes modal (MAP) ability estimates and SEs per unique pattern (DESIGN.md §8, §15.22).

    Maximizes

    .. math::
        f_{\mathrm{MAP}}(\theta)
        = \log L(\theta\mid y_p) - \frac{(\theta - \mu_{g(p)})^2}{2\sigma_{g(p)}^2}

    using each group's estimated normal latent distribution as a continuous prior (not the
    quadrature grid), by safeguarded Newton from EAP; with ``multimodal`` and an objective that
    can have several local maxima, also from the best point of a grid (DESIGN.md §15.52,
    §15.55). The standard error at the mode is
    :math:`\mathrm{SE} = (-f''_{\mathrm{MAP}}(\hat\theta))^{-1/2}`. Missing responses are dropped
    from :math:`\log L`; an all-missing pattern returns the prior mode :math:`\mu_g` and SD
    :math:`\sigma_g`. Multidimensional problems (:math:`D>1`) use the multivariate normal prior
    (:func:`_map_scores_multidim`).
    """
    if prob.nodes.ndim == 2 and prob.nodes.shape[1] > 1:
        return _map_scores_multidim(prob, eta, multimodal)
    theta0, _ = eap(prob, eta)
    xi_list = _expand_items(prob, eta)
    lat = _expand_latent(prob, eta)
    # Each pattern's prior mean: its group's, plus x_p'beta under a latent regression (§34).
    means = latent_means(prob, eta)
    neg_inf = jnp.asarray(-jnp.inf, dtype=theta0.dtype)
    pos_inf = jnp.asarray(jnp.inf, dtype=theta0.dtype)
    # With the normal prior, the objective is concave when log L is (§15.52).
    search = multimodal and not _concave_in_theta(prob)

    def solve_one(
        y_p: Array, g_p: Array, t0: Array, mu: Array, p: Array, full_p: Array
    ) -> tuple[Array, Array]:
        var = lat[g_p, 1]

        def objective(t: Array) -> Array:
            item_part = _pattern_loglik(t, y_p, g_p, prob.families, xi_list)
            testlets = testlet_pattern_loglik(prob, eta, t, p, g_p)
            return item_part + testlets - 0.5 * (t - mu) ** 2 / var

        if search:
            extra = _steep_item_starts(full_p, g_p, prob.families, xi_list, n_steep_items, t0)
            theta_hat = _global_newton_1d(objective, t0, neg_inf, pos_inf, n_grid, extra)
        else:
            theta_hat = _newton_1d(objective, t0, neg_inf, pos_inf)
        h = jax.grad(jax.grad(objective))(theta_hat)
        ok_h = jnp.isfinite(h) & (h < 0.0)
        se = jnp.where(ok_h, 1.0 / jnp.sqrt(jnp.where(ok_h, -h, 1.0)), jnp.nan)
        return theta_hat, se

    return _map_patterns(
        solve_one,
        prob.y,
        prob.group,
        theta0,
        means,
        _pattern_numbers(prob),
        full_responses(prob),
        batched=search,
        batch_size=_grid_batch_size(prob, n_grid, n_steep_items),
    )


def _pattern_info_matrix(
    theta: Array,
    y_p: Array,
    g_p: Array,
    families: tuple[FamilyBlock, ...],
    xi_list: tuple[Array, ...],
) -> Array:
    r"""Observed-item Fisher test information matrix :math:`\mathbf I(\boldsymbol\theta)` (D, D).

    .. math::
        \mathbf I(\boldsymbol\theta) = \sum_{j:\,y_{pj}\ge 0}\sum_{k}
            P_{jk}(\boldsymbol\theta)\,\nabla\log P_{jk}(\boldsymbol\theta)\,
            \nabla\log P_{jk}(\boldsymbol\theta)^\top,

    the multidimensional analogue of :func:`_pattern_info`, via JAX autodiff.
    """
    n_factors = theta.shape[0]
    total = jnp.zeros((n_factors, n_factors), dtype=theta.dtype)
    for fam, xi in zip(families, xi_list, strict=True):
        y_f = y_p[fam.columns]
        xi_g = xi[g_p]

        def _item_info(p: Array, k: ItemKernel = fam.kernel) -> Array:
            def lp_fn(t: Array) -> Array:
                return k.log_prob(t[None, :], p)[0]

            prob_k = jnp.exp(lp_fn(theta))  # (K,)
            jac = jax.jacfwd(lp_fn)(theta)  # (K, D)
            info: Array = jnp.einsum("k,km,kn->mn", prob_k, jac, jac)
            return info

        infos = jax.vmap(_item_info)(xi_g)  # (J_f, D, D)
        total = total + jnp.sum(jnp.where((y_f >= 0)[:, None, None], infos, 0.0), axis=0)
    return total


def _pattern_flags_multidim(
    y_p: Array, families: tuple[FamilyBlock, ...]
) -> tuple[Array, Array, Array]:
    """``(all_missing, all_low, all_high)`` on raw categories, as mirt does for ``D > 1``."""
    n_obs = jnp.asarray(0, dtype=jnp.int32)
    n_low = jnp.asarray(0, dtype=jnp.int32)
    n_high = jnp.asarray(0, dtype=jnp.int32)
    for fam in families:
        y_f = y_p[fam.columns]
        obs = y_f >= 0
        n_obs = n_obs + jnp.sum(obs, dtype=jnp.int32)
        n_low = n_low + jnp.sum(obs & (y_f == 0), dtype=jnp.int32)
        n_high = n_high + jnp.sum(obs & (y_f == fam.kernel.n_categories - 1), dtype=jnp.int32)
    return n_obs == 0, (n_obs > 0) & (n_low == n_obs), (n_obs > 0) & (n_high == n_obs)


def _inv_neg_hessian_se(h: Array, keep: Array) -> tuple[Array, Array]:
    """SEs from the inverse negative Hessian restricted to ``keep`` dims; ``(se, neg_def)``."""
    n = h.shape[0]
    eye = jnp.eye(n, dtype=h.dtype)
    mask = keep[:, None] & keep[None, :]
    h_sub = jnp.where(mask, h, -eye)
    finite = jnp.all(jnp.isfinite(h_sub))
    h_safe = jnp.where(finite, h_sub, -eye)
    neg_def = finite & (jnp.max(jnp.linalg.eigvalsh(h_safe)) < 0.0)
    cov = jnp.linalg.inv(-jnp.where(neg_def, h_safe, -eye))
    return jnp.sqrt(jnp.diag(cov)), neg_def


def _ml_scores_multidim(
    prob: CompiledProblem, eta: Array, multimodal: bool = False
) -> tuple[Array, Array]:
    r"""ML scores for :math:`D\in\{2,3\}` (DESIGN.md §15.41).

    Maximizes :math:`\log L(\boldsymbol\theta\mid y_p)` over :math:`|\theta_m|<20` from EAP;
    with ``multimodal``, from the best start node as well unless the log-likelihood is concave
    (§15.53, §15.55).
    Patterns whose observed responses are all in the lowest (highest) category return
    ``-inf`` (``+inf``) on every dimension; a dimension that reaches the bound or has
    :math:`\mathrm{SE}>30` diverges and returns :math:`\pm\infty` with SE ``NaN``, and the
    other dimensions take SEs from the inverse negative Hessian of their own block. All-missing
    patterns return ``NaN``.
    """
    theta0_raw, spread = eap(prob, eta)
    theta0 = jnp.clip(theta0_raw, -_MAX_THETA + 1e-3, _MAX_THETA - 1e-3)
    xi_list = _expand_items(prob, eta)
    n_factors = int(prob.nodes.shape[1])
    search = multimodal and not _concave_in_theta(prob)
    starts = start_nodes(prob.nodes, _MAX_THETA)

    def solve_one(
        y_p: Array, g_p: Array, t0: Array, s_p: Array, p: Array, full_p: Array
    ) -> tuple[Array, Array]:
        all_missing, all_low, all_high = _pattern_flags_multidim(full_p, prob.families)

        def objective(t: Array) -> Array:
            item_part = _pattern_loglik(t, y_p, g_p, prob.families, xi_list)
            return item_part + testlet_pattern_loglik(prob, eta, t, p, g_p)

        if search:
            theta_hat = _global_newton_nd(objective, t0, starts, _MAX_THETA, s_p)
        else:
            theta_hat = _newton_nd(objective, t0, bound=_MAX_THETA)
        h = jax.hessian(objective)(theta_hat)
        all_dims = jnp.ones((n_factors,), dtype=bool)
        se_full, nd_full = _inv_neg_hessian_se(h, all_dims)
        near = jnp.abs(theta_hat) >= _MAX_THETA - 1e-2
        diverged = near | (nd_full & (se_full > _ML_MAX_SE))
        se_kept, nd_kept = _inv_neg_hessian_se(h, ~diverged)
        sign = jnp.where(theta_hat < 0.0, -jnp.inf, jnp.inf)
        theta_out = jnp.where(diverged, sign, theta_hat)
        se_out = jnp.where(diverged | ~nd_kept, jnp.nan, se_kept)
        extreme = all_low | all_high
        ext_val = jnp.where(all_low, -jnp.inf, jnp.inf)
        theta_out = jnp.where(all_missing, jnp.nan, jnp.where(extreme, ext_val, theta_out))
        se_out = jnp.where(all_missing | extreme, jnp.nan, se_out)
        return theta_out, se_out

    return _map_patterns(
        solve_one,
        prob.y,
        prob.group,
        theta0,
        spread,
        _pattern_numbers(prob),
        full_responses(prob),
        batched=search,
    )


def _wle_scores_multidim(
    prob: CompiledProblem, eta: Array, multimodal: bool = False
) -> tuple[Array, Array]:
    r"""WLE scores for :math:`D\in\{2,3\}` (DESIGN.md §15.41; Warm, 1989; Wang, 2015).

    Maximizes the Jeffreys/Firth penalized log-likelihood
    :math:`\log L(\boldsymbol\theta\mid y_p)+\tfrac12\log\det\mathbf I(\boldsymbol\theta)`
    (``mirt:::WLE.mirt``) over :math:`|\theta_m|<20` from EAP and, with ``multimodal``, from the
    best start node (§15.53, §15.55); SEs are the square roots of the diagonal of the inverse
    negative Hessian of that objective. All-missing patterns return ``NaN``.
    """
    theta0_raw, spread = eap(prob, eta)
    theta0 = jnp.clip(theta0_raw, -_MAX_THETA + 1e-3, _MAX_THETA - 1e-3)
    xi_list = _expand_items(prob, eta)
    n_factors = int(prob.nodes.shape[1])
    starts = start_nodes(prob.nodes, _MAX_THETA)

    def solve_one(
        y_p: Array, g_p: Array, t0: Array, s_p: Array, p: Array, full_p: Array
    ) -> tuple[Array, Array]:
        all_missing, _, _ = _pattern_flags_multidim(full_p, prob.families)
        observed = testlet_observed(prob, p)

        def objective(t: Array) -> Array:
            # A testlet adds the information matrix of its joint response (DESIGN.md §40.6).
            info = _pattern_info_matrix(t, y_p, g_p, prob.families, xi_list)
            if prob.copulas:
                info = info + testlet_information(prob, eta, t, g_p, observed)
            sign, logdet = jnp.linalg.slogdet(info)
            log_det = jnp.where(sign > 0.0, logdet, jnp.nan)
            item_part = _pattern_loglik(t, y_p, g_p, prob.families, xi_list)
            return item_part + testlet_pattern_loglik(prob, eta, t, p, g_p) + 0.5 * log_det

        if multimodal:
            theta_hat = _global_newton_nd(objective, t0, starts, _MAX_THETA, s_p)
        else:
            theta_hat = _newton_nd(objective, t0, bound=_MAX_THETA)
        h = jax.hessian(objective)(theta_hat)
        se, nd = _inv_neg_hessian_se(h, jnp.ones((n_factors,), dtype=bool))
        ok = (~all_missing) & nd & jnp.all(jnp.isfinite(theta_hat))
        theta_out = jnp.where(all_missing, jnp.nan, theta_hat)
        return theta_out, jnp.where(ok, se, jnp.nan)

    # Each pattern evaluates the objective (with the D x D information matrix and its
    # derivatives) at every start node: chunks of at most _START_BATCH patterns (§15.54).
    n_starts = int(starts.shape[0]) + 2 * n_factors
    batch = min(_START_BATCH, _pattern_batch_size(prob, n_starts * n_factors))
    return _map_patterns(
        solve_one,
        prob.y,
        prob.group,
        theta0,
        spread,
        _pattern_numbers(prob),
        full_responses(prob),
        batched=multimodal,
        batch_size=batch,
    )


def ml_scores(
    prob: CompiledProblem,
    eta: Array,
    n_grid: int = _START_GRID_SIZES[0],
    n_steep_items: int = 0,
    multimodal: bool = False,
) -> tuple[Array, Array]:
    r"""Maximum likelihood (ML) ability estimates and SEs per unique pattern (DESIGN.md §8, §15.23).

    Maximizes :math:`\log L(\theta\mid y_p)` over :math:`(-\theta_{\max}, \theta_{\max})` with
    :math:`\theta_{\max}=20` by safeguarded Newton from EAP (with ``multimodal`` and an objective
    that can have several local maxima, also from the best point of a grid; DESIGN.md §15.52,
    §15.55), and computes the observed-information standard
    error :math:`\mathrm{SE} = (-\partial^2\log L/\partial\theta^2)^{-1/2}` (matching mirt's
    default ``expected.info = FALSE``). Patterns with no finite maximum (all lowest / all highest
    observed categories, or non-concave 3PL/4PL tails where the supremum lies at :math:`\pm\infty`)
    return ``-inf`` / ``+inf`` with SE ``NaN``; all-missing patterns return ``NaN`` with SE ``NaN``.
    Multidimensional problems use :func:`_ml_scores_multidim`.
    """
    if prob.nodes.ndim == 2 and prob.nodes.shape[1] > 1:
        return _ml_scores_multidim(prob, eta, multimodal)
    theta0_raw, _ = eap(prob, eta)
    theta0 = jnp.clip(theta0_raw, -_MAX_THETA + 1e-3, _MAX_THETA - 1e-3)
    xi_list = _expand_items(prob, eta)
    lo = jnp.asarray(-_MAX_THETA, dtype=theta0.dtype)
    hi = jnp.asarray(_MAX_THETA, dtype=theta0.dtype)
    search = multimodal and not _concave_in_theta(prob)

    def solve_one(
        y_p: Array, g_p: Array, t0: Array, p: Array, full_p: Array
    ) -> tuple[Array, Array]:
        all_missing, all_low, all_high = _pattern_flags(full_p, g_p, prob.families, xi_list)

        def objective(t: Array) -> Array:
            item_part = _pattern_loglik(t, y_p, g_p, prob.families, xi_list)
            return item_part + testlet_pattern_loglik(prob, eta, t, p, g_p)

        if search:
            extra = _steep_item_starts(full_p, g_p, prob.families, xi_list, n_steep_items, t0)
            theta_hat = _global_newton_1d(objective, t0, lo, hi, n_grid, extra)
        else:
            theta_hat = _newton_1d(objective, t0, lo, hi)
        h = jax.grad(jax.grad(objective))(theta_hat)
        ok_h = jnp.isfinite(h) & (h < 0.0)
        se_raw = jnp.where(ok_h, 1.0 / jnp.sqrt(jnp.where(ok_h, -h, 1.0)), jnp.inf)

        f_hat = objective(theta_hat)
        f_lo = objective(lo)
        f_hi = objective(hi)
        lo_beats_hat = f_lo > f_hat + 1e-12
        hi_beats_hat = f_hi > f_hat + 1e-12
        endpoint_beats_hat = lo_beats_hat | hi_beats_hat
        diverged = (
            (~ok_h)
            | (se_raw > _ML_MAX_SE)
            | (jnp.abs(theta_hat) >= _MAX_THETA - 1e-2)
            | endpoint_beats_hat
        )
        sign_hat = jnp.where(theta_hat < 0.0, -jnp.inf, jnp.inf)
        div_val = jnp.where(
            endpoint_beats_hat,
            jnp.where(f_lo > f_hi, -jnp.inf, jnp.where(f_hi > f_lo, jnp.inf, sign_hat)),
            sign_hat,
        )
        theta_out = jnp.where(
            all_missing,
            jnp.nan,
            jnp.where(
                all_low,
                -jnp.inf,
                jnp.where(all_high, jnp.inf, jnp.where(diverged, div_val, theta_hat)),
            ),
        )
        se_out = jnp.where(all_missing | all_low | all_high | diverged, jnp.nan, se_raw)
        return theta_out, se_out

    return _map_patterns(
        solve_one,
        prob.y,
        prob.group,
        theta0,
        _pattern_numbers(prob),
        full_responses(prob),
        batched=search,
        batch_size=_grid_batch_size(prob, n_grid, n_steep_items),
    )


def wle_scores(
    prob: CompiledProblem,
    eta: Array,
    n_grid: int = _START_GRID_SIZES[0],
    n_steep_items: int = 0,
    multimodal: bool = False,
) -> tuple[Array, Array]:
    r"""Weighted likelihood (WLE) ability estimates and SEs per unique pattern (Warm, 1989).

    Solves

    .. math::
        \frac{\partial\log L(\theta\mid y_p)}{\partial\theta}
        + \frac{J(\theta)}{2 I(\theta)} = 0, \qquad
        J(\theta) = \frac{\partial I(\theta)}{\partial\theta},

    by maximizing the equivalent Jeffreys/Firth (1993) penalized log-likelihood
    :math:`f_{\mathrm{WLE}}(\theta) = \log L(\theta\mid y_p) + \tfrac{1}{2}\log I(\theta)` over
    :math:`(-\theta_{\max}, \theta_{\max})` by safeguarded Newton from EAP (with ``multimodal``,
    also from the best point of a grid; DESIGN.md §15.52, §15.55), where :math:`I(\theta)` is the
    observed-item Fisher test information computed strictly via JAX autodiff (DESIGN.md §8, §15.24).
    Matches ``mirt:::WLE.mirt`` for every item family. Extreme patterns (all lowest / all highest
    categories) have finite estimates; all-missing patterns return ``NaN`` and SE ``NaN``. The
    standard error is :math:`(-f''_{\mathrm{WLE}}(\hat\theta))^{-1/2}`, matching mirt's default
    ``fscores(..., method="WLE", full.scores.SE=TRUE)``. Multidimensional problems use
    :func:`_wle_scores_multidim`.
    """
    if prob.nodes.ndim == 2 and prob.nodes.shape[1] > 1:
        return _wle_scores_multidim(prob, eta, multimodal)
    theta0_raw, _ = eap(prob, eta)
    theta0 = jnp.clip(theta0_raw, -_MAX_THETA + 1e-3, _MAX_THETA - 1e-3)
    xi_list = _expand_items(prob, eta)
    lo = jnp.asarray(-_MAX_THETA, dtype=theta0.dtype)
    hi = jnp.asarray(_MAX_THETA, dtype=theta0.dtype)

    def solve_one(
        y_p: Array, g_p: Array, t0: Array, p: Array, full_p: Array
    ) -> tuple[Array, Array]:
        all_missing, _, _ = _pattern_flags(full_p, g_p, prob.families, xi_list)
        observed = testlet_observed(prob, p)

        def objective(t: Array) -> Array:
            # Items outside testlets add their own information; a testlet adds the information
            # of its joint response (DESIGN.md §40.6).
            info = _pattern_info(t, y_p, g_p, prob.families, xi_list)
            info = info + testlet_information(prob, eta, t, g_p, observed)
            pos = info > 0.0
            log_info = jnp.where(pos, jnp.log(jnp.where(pos, info, 1.0)), jnp.nan)
            item_part = _pattern_loglik(t, y_p, g_p, prob.families, xi_list)
            return item_part + testlet_pattern_loglik(prob, eta, t, p, g_p) + 0.5 * log_info

        if multimodal:
            extra = _steep_item_starts(full_p, g_p, prob.families, xi_list, n_steep_items, t0)
            theta_hat = _global_newton_1d(objective, t0, lo, hi, n_grid, extra)
        else:
            theta_hat = _newton_1d(objective, t0, lo, hi)
        h = jax.grad(jax.grad(objective))(theta_hat)
        ok = (~all_missing) & jnp.isfinite(theta_hat) & jnp.isfinite(h) & (h < 0.0)
        theta_out = jnp.where(all_missing, jnp.nan, theta_hat)
        se_out = jnp.where(ok, 1.0 / jnp.sqrt(jnp.where(ok, -h, 1.0)), jnp.nan)
        return theta_out, se_out

    # The grid search evaluates the objective at every start point of every pattern at once:
    # under one vmap over all P patterns that is P x n_starts x sum_f J_f K_f elements per
    # intermediate, so the patterns run in chunks sized to _CHUNK_ELEMENTS (§15.54).
    return _map_patterns(
        solve_one,
        prob.y,
        prob.group,
        theta0,
        _pattern_numbers(prob),
        full_responses(prob),
        batched=multimodal,
        batch_size=_grid_batch_size(prob, n_grid, n_steep_items),
    )


def plausible_values(
    prob: CompiledProblem,
    eta: Array,
    inverse: Array,
    key: Array,
    *,
    n_draws: int,
) -> Array:
    r"""Draw ``n_draws`` plausible values per respondent from the posterior (Mislevy, 1991).

    Evaluates each unique pattern's posterior density on a fine equispaced grid of ``501`` points
    spanning ``[prob.nodes[0], prob.nodes[-1]]``, integrates via the trapezoidal rule to a
    piecewise-linear CDF on :math:`[0, 1]`, and draws continuous samples per respondent by
    inverse-CDF linear interpolation against ``jax.random.uniform(key, (N_pad, n_draws))``
    (DESIGN.md §8, §15.25). Respondents sharing a response pattern reuse the same CDF but draw
    independently. Deterministic given ``key``. Multidimensional problems use
    :func:`_plausible_values_multidim` and return shape ``(N, n_draws, D)``.
    """
    if prob.nodes.ndim == 2 and prob.nodes.shape[1] > 1:
        return _plausible_values_multidim(prob, eta, inverse, key, n_draws=n_draws)
    lo = prob.nodes[0, 0] if prob.nodes.ndim == 2 else prob.nodes[0]
    hi = prob.nodes[-1, 0] if prob.nodes.ndim == 2 else prob.nodes[-1]
    grid = jnp.linspace(lo, hi, _PV_GRID_POINTS, dtype=prob.nodes.dtype)
    fine_nodes = grid[:, None] if prob.nodes.ndim == 2 else grid
    if prob.latent.is_eh:
        nodes_1d = prob.nodes[:, 0] if prob.nodes.ndim == 2 else prob.nodes

        def interp_weights(w_g: Array) -> Array:
            w_fine = jnp.interp(grid, nodes_1d, w_g)
            return w_fine / jnp.sum(w_fine)

        eh_fine = jax.vmap(interp_weights)(prob.latent.eh_weights)
        prob_fine = replace(
            prob,
            nodes=fine_nodes,
            node_log_base=jnp.zeros(grid.shape[0], dtype=grid.dtype),
            latent=replace(prob.latent, eh_weights=eh_fine),
        )
    else:
        # The fine grid is equispaced: no Gauss-Hermite base weights (DESIGN.md §15.44).
        prob_fine = replace(
            prob, nodes=fine_nodes, node_log_base=jnp.zeros(grid.shape[0], dtype=grid.dtype)
        )
    post = jax.nn.softmax(_log_joint(prob_fine, eta), axis=1)  # (P_pad, Q_pv)

    seg = 0.5 * (post[:, :-1] + post[:, 1:])  # trapezoidal interval mass, (P_pad, Q_pv - 1)
    seg_sum = jnp.sum(seg, axis=1, keepdims=True)
    seg_norm = seg / jnp.where(seg_sum > 0.0, seg_sum, 1.0)
    cdf = jnp.concatenate(
        [jnp.zeros((post.shape[0], 1), dtype=post.dtype), jnp.cumsum(seg_norm, axis=1)],
        axis=1,
    )
    cdf = cdf.at[:, -1].set(1.0)

    u = jax.random.uniform(key, shape=(inverse.shape[0], n_draws), dtype=grid.dtype)
    u = jnp.clip(u, 0.0, 1.0 - 1e-15)

    def draw_one(pat_idx: Array, u_row: Array) -> Array:
        c = cdf[pat_idx]
        right = jnp.clip(jnp.searchsorted(c, u_row, side="right"), 1, _PV_GRID_POINTS - 1)
        left = right - 1
        c_lo = c[left]
        c_hi = c[right]
        dc = c_hi - c_lo
        frac = jnp.where(dc > 0.0, (u_row - c_lo) / jnp.where(dc > 0.0, dc, 1.0), 0.0)
        return grid[left] + frac * (grid[right] - grid[left])

    draws: Array = jax.vmap(draw_one)(inverse, u)
    return draws


def _plausible_values_multidim(
    prob: CompiledProblem,
    eta: Array,
    inverse: Array,
    key: Array,
    *,
    n_draws: int,
) -> Array:
    r"""Plausible values for :math:`D\in\{2,3\}` from a per-pattern posterior lattice (§15.42).

    For each unique pattern, an equispaced lattice of ``_PV_LATTICE_POINTS[D]`` points per
    dimension spans :math:`\mathrm{EAP}_m \pm 6\,\mathrm{SD}_m` (clipped to the fitted grid's
    range). The posterior
    :math:`\log L(\boldsymbol\theta\mid y_p)-\tfrac12(\boldsymbol\theta-\boldsymbol\mu)^\top
    \boldsymbol\Sigma^{-1}(\boldsymbol\theta-\boldsymbol\mu)` is evaluated on it, each draw
    picks a lattice cell from that discrete posterior and adds uniform jitter within the cell
    (width :math:`\Delta_m`), giving continuous draws whose variance exceeds the posterior's by
    :math:`\Delta_m^2/12` (about 0.2% in 2D and 0.6% in 3D of the posterior variance). Draws are
    independent across respondents and deterministic given ``key``.

    Returns
    -------
    Array, shape (N_pad, n_draws, D)
    """
    n_factors = int(prob.nodes.shape[1])
    n_pts = _PV_LATTICE_POINTS[n_factors]
    lo = jnp.min(prob.nodes)  # = nodes[0, 0] on product grids; QMC nodes are not sorted
    hi = jnp.max(prob.nodes)
    m_eap, sd_eap = eap(prob, eta)  # (P, D)
    a = jnp.clip(m_eap - _PV_SPAN_SD * sd_eap, lo, hi)
    b = jnp.clip(m_eap + _PV_SPAN_SD * sd_eap, lo, hi)
    b = jnp.maximum(b, a + 1e-6)
    xi_list = _expand_items(prob, eta)
    lat = _expand_latent(prob, eta)
    unit = jnp.linspace(0.0, 1.0, n_pts, dtype=prob.nodes.dtype)
    grids = jnp.meshgrid(*([jnp.arange(n_pts)] * n_factors), indexing="ij")
    cell_index = jnp.stack([g.ravel() for g in grids], axis=1)  # (n^D, D)

    def pattern_logits(args: tuple[Array, Array, Array, Array, Array]) -> Array:
        y_p, g_p, a_p, b_p, p = args
        mu, cov = _mvn_mean_cov(lat[g_p], n_factors)
        prec = jnp.linalg.inv(cov)
        nodes = a_p[None, :] + (b_p - a_p)[None, :] * unit[cell_index]  # (n^D, D)

        def log_post(t: Array) -> Array:
            dev = t - mu
            quad: Array = dev @ prec @ dev
            item_part = _pattern_loglik(t, y_p, g_p, prob.families, xi_list)
            return item_part + testlet_pattern_loglik(prob, eta, t, p, g_p) - 0.5 * quad

        out: Array = jax.vmap(log_post)(nodes)
        return out

    logits = jax.lax.map(
        pattern_logits, (prob.y, prob.group, a, b, _pattern_numbers(prob)), batch_size=8
    )
    keys = jax.random.split(key, inverse.shape[0])

    def draw_one(args: tuple[Array, Array]) -> Array:
        pat, k = args
        k_cell, k_jit = jax.random.split(k)
        cells = jax.random.categorical(k_cell, logits[pat], shape=(n_draws,))
        idx = cell_index[cells]  # (n_draws, D)
        width = (b[pat] - a[pat]) / (n_pts - 1)
        centers = a[pat][None, :] + width[None, :] * idx
        jitter = (jax.random.uniform(k_jit, (n_draws, n_factors), dtype=width.dtype) - 0.5) * width
        out: Array = centers + jitter
        return out

    draws: Array = jax.lax.map(draw_one, (inverse, keys), batch_size=256)
    return draws
