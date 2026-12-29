r"""Metropolis–Hastings Robbins–Monro estimation (Cai, 2010; DESIGN.md §42).

The latent traits :math:`\boldsymbol\Theta` are imputed by random-walk Metropolis (or MALA,
DESIGN.md §46), one chain per person, and the parameters move by stochastic Newton steps on the
complete-data log-likelihood

.. math::
    \ell(\boldsymbol\eta;\mathbf Y,\boldsymbol\Theta)=\sum_i\Big[\sum_j\log P_j(y_{ij}\mid
    \boldsymbol\theta_i;\boldsymbol\eta)+\log\phi(\boldsymbol\theta_i;\boldsymbol\mu,
    \boldsymbol\Sigma)\Big].

Its gradient and negative Hessian are taken per item (``vmap`` over the items of a kernel) and
scatter-added onto the free parameters, so parameters shared across items get the sums. The
kernels here are pure functions of arrays; :func:`fit_mhrm` drives the three stages from Python.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax import Array

from flexpyirt import _progress, _verbose
from flexpyirt._adaptive import _families
from flexpyirt._compile import Prepared
from flexpyirt._warnings import warn_user
from flexpyirt.errors import ConvergenceWarning, FlexpyirtWarning, SpecificationError

if TYPE_CHECKING:
    from flexpyirt.method import MHRM, SOMALA
    from flexpyirt.model import Model
    from flexpyirt.quadrature import Quadrature
    from flexpyirt.result import FitResult

__all__ = ["check_mhrm", "fit_mhrm"]

# Item models of the first stage (DESIGN.md §42.1).
_ITEM_MODELS = ("2PL", "GRM", "GPCM")
# Metropolis steps at the starting values before stage I, with proposal tuning.
_WARMUP_STEPS = 50
# Starting proposal scale of the random walk and step size of MALA, before tuning.
_INITIAL_SCALE = {"random_walk": 1.0, "mala": 0.1}
# Largest number of step halvings of an infeasible update.
_MAX_HALVINGS = 10
# Consecutive stage-III cycles below tol for convergence (mirt).
_N_CONVERGED = 3
# The relative rule (DESIGN.md §42.3): first check and cycles between checks of stage III.
_FIRST_CHECK = 100
_CHECK_EVERY = 50
# A relative rule needs the root mean square below tol and the largest value below this times tol.
LARGEST_FACTOR = 3.0
# Floor of the information of a parameter when the matrix is not positive definite.
_MIN_INFORMATION = 1e-8
# Importance-sampling log-likelihood (DESIGN.md §46.13): cycles for the centers, and the factor
# by which the Laplace scale of the proposal is widened.
_IMPORTANCE_CYCLES = 100
_IMPORTANCE_SCALE = 1.1
# A larger Monte Carlo standard error of the importance-sampling log-likelihood is warned about.
_MAX_LOGLIK_SE = 1.0


def _selection(free_index: np.ndarray, n_free: int) -> np.ndarray:
    """One-hot map ``(..., P, n_free)`` from parameter slots to free parameters (0 if fixed)."""
    sel = np.zeros((*free_index.shape, n_free))
    slots = np.nonzero(free_index >= 0)
    sel[(*slots, free_index[slots])] = 1.0
    return sel


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["columns", "free", "safe_index", "fixed", "select"],
    meta_fields=["kernel"],
)
@dataclass(frozen=True)
class _Block:
    """Items sharing one kernel: columns of ``y`` and the map of their parameters to ``eta``."""

    kernel: Any
    columns: Array  # (J_f,) int
    free: Array  # (G, J_f, P_f) bool
    safe_index: Array  # (G, J_f, P_f) int, 0 where fixed
    fixed: Array  # (G, J_f, P_f)
    select: Array  # (G, J_f, P_f, n_free) one-hot


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "free",
        "safe_index",
        "fixed",
        "select",
        "mean_idx",
        "var_idx",
        "cor_idx",
        "cor_mask",
    ],
    meta_fields=["any_free"],
)
@dataclass(frozen=True)
class _Latent:
    """The latent means, variances and correlations per group and their map to ``eta``."""

    any_free: bool
    free: Array  # (G, L) bool
    safe_index: Array  # (G, L) int
    fixed: Array  # (G, L)
    select: Array  # (G, L, n_free)
    mean_idx: Array  # (D,)
    var_idx: Array  # (D,)
    cor_idx: Array  # (D, D), 0 on the diagonal
    cor_mask: Array  # (D, D) bool, off-diagonal


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["blocks", "latent", "y", "group", "lower", "upper"],
    meta_fields=["n_free", "n_mh_steps", "sampler"],
)
@dataclass(frozen=True)
class _Static:
    """The problem: data, item blocks, latent map and bounds (a pytree; shapes are static)."""

    blocks: tuple[_Block, ...]
    latent: _Latent
    y: Array  # (N, J) int, -1 missing
    group: Array  # (N, G) one-hot group membership
    lower: Array  # (n_free,)
    upper: Array  # (n_free,)
    n_free: int
    n_mh_steps: int
    sampler: str = "random_walk"


def _build(
    model: Model, prep: Prepared, n_free: int, n_mh_steps: int, sampler: str = "random_walk"
) -> _Static:
    """Collect the arrays of :class:`_Static` from the parameter table."""
    table = prep.table
    blocks = []
    for fam in _families(model, table):
        fi = fam.free_index  # (G, J_f, P_f)
        blocks.append(
            _Block(
                kernel=fam.kernel,
                columns=jnp.asarray(fam.columns),
                free=jnp.asarray(fi >= 0),
                safe_index=jnp.asarray(np.where(fi >= 0, fi, 0)),
                fixed=jnp.asarray(fam.fixed),
                select=jnp.asarray(_selection(fi, n_free)),
            )
        )
    from flexpyirt._adaptive import _latent as latent_map
    from flexpyirt.latent import latent_param_names

    lm = latent_map(model, table)
    names = latent_param_names(model.n_factors)
    pos = {p: k for k, p in enumerate(names)}
    d = model.n_factors
    cor = np.zeros((d, d), dtype=int)
    for i in range(d):
        for k in range(i + 1, d):
            cor[i, k] = cor[k, i] = pos[f"cor_{i + 1}{k + 1}"]
    lfi = lm.free_index
    free = lfi >= 0
    latent = _Latent(
        any_free=bool(free.any()),
        free=jnp.asarray(free),
        safe_index=jnp.asarray(np.where(free, lfi, 0)),
        fixed=jnp.asarray(lm.fixed),
        select=jnp.asarray(_selection(lfi, n_free)),
        mean_idx=jnp.asarray([pos[f"mean_{m}"] for m in range(1, d + 1)]),
        var_idx=jnp.asarray([pos[f"var_{m}"] for m in range(1, d + 1)]),
        cor_idx=jnp.asarray(cor),
        cor_mask=jnp.asarray(~np.eye(d, dtype=bool)),
    )
    n_groups = lfi.shape[0]
    lower, upper = _bounds(table, n_free)
    return _Static(
        blocks=tuple(blocks),
        latent=latent,
        y=jnp.asarray(prep.y.astype(int)),
        group=jax.nn.one_hot(jnp.asarray(prep.group.astype(int)), n_groups, dtype=float),
        lower=jnp.asarray(lower),
        upper=jnp.asarray(upper),
        n_free=n_free,
        n_mh_steps=n_mh_steps,
        sampler=sampler,
    )


def _item_params(st: _Static, eta: Array) -> list[Array]:
    return [jnp.where(b.free, eta[b.safe_index], b.fixed) for b in st.blocks]


def _latent_values(lat: _Latent, eta: Array) -> Array:
    return jnp.where(lat.free, eta[lat.safe_index], lat.fixed)


def _moments(lat: _Latent, values: Array) -> tuple[Array, Array]:
    """Latent mean and Cholesky factor (NaN when the covariance is not positive definite)."""
    mean = values[lat.mean_idx]
    sd = jnp.sqrt(values[lat.var_idx])
    d = lat.mean_idx.shape[0]
    cor = jnp.where(lat.cor_mask, values[lat.cor_idx], 0.0) + jnp.eye(d, dtype=values.dtype)
    chol = jnp.linalg.cholesky(cor * jnp.outer(sd, sd))
    return mean, chol


def _group_moments(lat: _Latent, values: Array) -> tuple[Array, Array]:
    """Means ``(G, D)`` and Cholesky factors ``(G, D, D)`` of every group's latent distribution."""
    out: tuple[Array, Array] = jax.vmap(partial(_moments, lat))(values)
    return out


def _person_log_mvn(lat: _Latent, values: Array, theta: Array, group: Array) -> Array:
    r"""Return each person's latent log density under its group's distribution, ``(N,)``.

    :math:`\log\phi(\boldsymbol\theta_i;\boldsymbol\mu_{g(i)},\boldsymbol\Sigma_{g(i)})`.

    Every group's density is evaluated at every person and the person's own is kept (``group``
    one-hot), which costs ``G`` evaluations of a ``D``-variate density per person.
    """
    means, chols = _group_moments(lat, values)
    dens = jax.vmap(lambda m, c: _log_mvn(theta, m, c))(means, chols)  # (G, N)
    return jnp.sum(jnp.where(group.T > 0, dens, 0.0), axis=0)


def _log_mvn(theta: Array, mean: Array, chol: Array) -> Array:
    """Log density of ``N(mean, chol chol^T)`` at the rows of ``theta`` ``(N, D)``.

    The ``D x D`` inverse factor is formed once and applied by a product (a triangular solve
    against ``N`` right-hand sides is slow on CPU).
    """
    d = theta.shape[-1]
    inv = jax.scipy.linalg.solve_triangular(chol, jnp.eye(d, dtype=chol.dtype), lower=True)
    z = (theta - mean) @ inv.T
    log_det = jnp.sum(jnp.log(jnp.diag(chol)))
    return -0.5 * jnp.sum(z**2, axis=-1) - log_det - 0.5 * d * jnp.log(2.0 * jnp.pi)


def _person_logjoint(st: _Static, theta: Array, eta: Array) -> Array:
    r"""Return the per-person complete-data log-likelihood, ``(N,)``.

    :math:`\sum_j\log P_j(y_{ij}\mid\boldsymbol\theta_i)+\log\phi(\boldsymbol\theta_i;
    \boldsymbol\mu,\boldsymbol\Sigma)`; a missing response contributes nothing.
    """
    total = _person_log_mvn(st.latent, _latent_values(st.latent, eta), theta, st.group)
    for block, par in zip(st.blocks, _item_params(st, eta), strict=True):
        # Every group's parameters at every person (G, J_f, N, K); the person's group is kept.
        logp = jax.vmap(jax.vmap(block.kernel.log_prob, in_axes=(None, 0)), in_axes=(None, 0))(
            theta, par
        )
        logp = jnp.einsum("gjnk,ng->jnk", logp, st.group)
        # One-hot selection (a missing response, -1, selects nothing); faster than a gather.
        pick = jax.nn.one_hot(st.y[:, block.columns].T, logp.shape[-1], dtype=logp.dtype)
        total = total + jnp.sum(jnp.where(pick > 0, logp, 0.0), axis=(0, 2))
    return total


def _metropolis(
    st: _Static,
    key: Array,
    theta: Array,
    eta: Array,
    scale: Array,
    tune: Array,
    target: float,
    n_steps: int,
) -> tuple[Array, Array, Array]:
    r"""Random-walk Metropolis, one chain per person (Metropolis et al., 1953).

    :math:`\boldsymbol\theta^*=\boldsymbol\theta+c\,\boldsymbol\varepsilon`,
    :math:`\boldsymbol\varepsilon\sim N(\mathbf 0,\mathbf I)`, accepted with probability
    :math:`\min\{1,\exp(\ell_i(\boldsymbol\theta^*)-\ell_i(\boldsymbol\theta))\}`. With ``tune``,
    the scale is updated after every step by :math:`c\leftarrow c\exp(a-a^*)`. Returns
    ``(theta, acceptance of the last step, scale)``.
    """
    logp = _person_logjoint(st, theta, eta)

    def step(k: int, carry: tuple[Array, Array, Array, Array]) -> tuple[Array, Array, Array, Array]:
        th, lp, c, _ = carry
        k_prop, k_acc = jax.random.split(jax.random.fold_in(key, k))
        cand = th + c * jax.random.normal(k_prop, th.shape, dtype=th.dtype)
        lp_cand = _person_logjoint(st, cand, eta)
        log_u = jnp.log(jax.random.uniform(k_acc, lp.shape, dtype=lp.dtype))
        accept = jnp.isfinite(lp_cand) & (log_u < lp_cand - lp)
        rate = jnp.mean(accept.astype(th.dtype))
        th = jnp.where(accept[:, None], cand, th)
        lp = jnp.where(accept, lp_cand, lp)
        c = jnp.where(tune, c * jnp.exp(rate - target), c)
        return th, lp, c, rate

    theta, _, scale, rate = jax.lax.fori_loop(
        0, n_steps, step, (theta, logp, scale, jnp.asarray(0.0, dtype=theta.dtype))
    )
    return theta, rate, scale


def _mala(
    st: _Static,
    key: Array,
    theta: Array,
    eta: Array,
    scale: Array,
    tune: Array,
    target: float,
    n_steps: int,
) -> tuple[Array, Array, Array]:
    r"""Metropolis-adjusted Langevin algorithm, one chain per person (DESIGN.md §46.2).

    With :math:`\ell_i` the person's complete-data log-likelihood and step size :math:`h`
    (``scale``), the proposal is the Euler–Maruyama step of the Langevin diffusion (Roberts &
    Tweedie, 1996; Oka, Chen & Moustaki, 2025, equations 14–17)

    .. math::
        \boldsymbol\theta^*=\boldsymbol\theta+h\nabla\ell_i(\boldsymbol\theta)
        +\sqrt{2h}\,\mathbf z,\qquad \mathbf z\sim N(\mathbf 0,\mathbf I),

    accepted with probability :math:`\min(1,\alpha)`,

    .. math::
        \log\alpha=\ell_i(\boldsymbol\theta^*)-\ell_i(\boldsymbol\theta)
        -\frac{\lVert\boldsymbol\theta-\boldsymbol\theta^*-h\nabla\ell_i(\boldsymbol\theta^*)
        \rVert^2}{4h}+\frac{\lVert\boldsymbol\theta^*-\boldsymbol\theta-h\nabla\ell_i(
        \boldsymbol\theta)\rVert^2}{4h}.

    Persons are independent given ``eta``, so the gradient of :math:`\sum_i\ell_i` in
    ``theta`` holds every person's gradient. With ``tune``, the step size is updated after
    every step by :math:`h\leftarrow h\exp(a-a^*)`. Returns ``(theta, acceptance of the last
    step, step size)``, as :func:`_metropolis`.
    """

    def value_and_grad(th: Array) -> tuple[Array, Array]:
        def total(x: Array) -> tuple[Array, Array]:
            lp = _person_logjoint(st, x, eta)
            return jnp.sum(lp), lp

        (_, lp), grad = jax.value_and_grad(total, has_aux=True)(th)
        return lp, grad

    logp, grad = value_and_grad(theta)

    def step(
        k: int, carry: tuple[Array, Array, Array, Array, Array]
    ) -> tuple[Array, Array, Array, Array, Array]:
        th, lp, g, h, _ = carry
        k_prop, k_acc = jax.random.split(jax.random.fold_in(key, k))
        noise = jnp.sqrt(2.0 * h) * jax.random.normal(k_prop, th.shape, dtype=th.dtype)
        cand = th + h * g + noise
        lp_cand, g_cand = value_and_grad(cand)
        forward = -jnp.sum(noise**2, axis=-1) / (4.0 * h)
        backward = -jnp.sum((th - cand - h * g_cand) ** 2, axis=-1) / (4.0 * h)
        log_alpha = lp_cand - lp + backward - forward
        log_u = jnp.log(jax.random.uniform(k_acc, lp.shape, dtype=lp.dtype))
        finite = jnp.isfinite(lp_cand) & jnp.all(jnp.isfinite(g_cand), axis=-1)
        accept = finite & (log_u < log_alpha)
        rate = jnp.mean(accept.astype(th.dtype))
        th = jnp.where(accept[:, None], cand, th)
        lp = jnp.where(accept, lp_cand, lp)
        g = jnp.where(accept[:, None], g_cand, g)
        # ``tune`` is a flag or a weight in [0, 1] (a diminishing adaptation; DESIGN.md §46.3).
        h = h * jnp.exp(jnp.asarray(tune, dtype=h.dtype) * (rate - target))
        return th, lp, g, h, rate

    theta, _, _, scale, rate = jax.lax.fori_loop(
        0, n_steps, step, (theta, logp, grad, scale, jnp.asarray(0.0, dtype=theta.dtype))
    )
    return theta, rate, scale


def _draw(
    st: _Static,
    key: Array,
    theta: Array,
    eta: Array,
    scale: Array,
    tune: Array,
    target: float,
    n_steps: int,
) -> tuple[Array, Array, Array]:
    """Advance the person chains with the sampler of ``st`` (random walk or MALA)."""
    sampler = _mala if st.sampler == "mala" else _metropolis
    return sampler(st, key, theta, eta, scale, tune, target, n_steps)


def _item_loglik(kernel: Any, params: Array, y: Array, theta: Array, member: Array) -> Array:
    r"""Return :math:`\sum_{i\in g}\log P(y_i\mid\boldsymbol\theta_i)` of one item in one group.

    ``y`` is ``(N,)`` and ``member`` ``(N,)`` marks the group's persons.
    """
    logp = kernel.log_prob(theta, params)  # (N, K)
    pick = jax.nn.one_hot(y, logp.shape[-1], dtype=logp.dtype) * member[:, None]
    return jnp.sum(jnp.where(pick > 0, logp, 0.0))


def _latent_loglik(lat: _Latent, values: Array, theta: Array, group: Array) -> Array:
    return jnp.sum(_person_log_mvn(lat, values, theta, group))


_CHUNK_ELEMENTS = 2**26
"""Derivative values per pass over persons: :func:`_person_chunks` keeps (persons) x (the model's
derivative values per person) below this. The derivatives hold a few arrays of that size, so a
pass stays near 2 GB in float64 whatever the number of persons."""


def _person_chunks(st: _Static, theta: Array) -> tuple[_Static, Array] | None:
    """Split the persons into equal chunks, or return ``None`` when one pass is small enough.

    Returns ``(st, theta)`` with a leading chunk axis on ``st.y``, ``st.group`` and ``theta``.
    The last chunk is padded with persons that contribute nothing: every response missing and
    no group.
    """
    n = st.y.shape[0]
    per_person = sum(int(np.prod(b.free.shape)) for b in st.blocks)
    per_person += int(np.prod(st.latent.free.shape)) * theta.shape[1]
    size = max(1, _CHUNK_ELEMENTS // max(per_person, 1))
    if n <= size:
        return None
    n_chunks = -(-n // size)
    size = -(-n // n_chunks)
    pad = ((0, n_chunks * size - n), (0, 0))

    def split(values: Array, fill: int) -> Array:
        return jnp.pad(values, pad, constant_values=fill).reshape(n_chunks, size, -1)

    return replace(st, y=split(st.y, -1), group=split(st.group, 0)), split(theta, 0)


def complete_derivatives(st: _Static, theta: Array, eta: Array) -> tuple[Array, Array, Array]:
    r"""Return :math:`(\ell, \nabla\ell, -\nabla^2\ell)` of the complete-data log-likelihood.

    Per item, ``jax.grad`` / ``jax.hessian`` with respect to its parameter row (``vmap`` over the
    items of a block), mapped onto ``eta`` by the one-hot selection
    :math:`\nabla_{\boldsymbol\eta}\ell=\sum_j\mathbf S_j^\top\nabla_j\ell`,
    :math:`\nabla^2_{\boldsymbol\eta}\ell=\sum_j\mathbf S_j^\top\nabla^2_j\ell\,\mathbf S_j`
    (a product instead of a scatter, which is slow on CPU).

    The three are sums over persons. A large problem is summed over chunks of persons
    (:func:`_person_chunks`), because the derivatives of all persons at once need memory in
    proportion to (persons) x (parameters per item and of the latent distribution).
    """
    chunks = _person_chunks(st, theta)
    if chunks is None:
        return _complete_derivatives(st, theta, eta)
    st_chunks, theta_chunks = chunks

    def add(
        total: tuple[Array, Array, Array], chunk: tuple[Array, Array, Array]
    ) -> tuple[tuple[Array, Array, Array], None]:
        y, group, theta_c = chunk
        part = _complete_derivatives(replace(st, y=y, group=group), theta_c, eta)
        return (total[0] + part[0], total[1] + part[1], total[2] + part[2]), None

    zero = (
        jnp.zeros((), dtype=eta.dtype),
        jnp.zeros((st.n_free,), dtype=eta.dtype),
        jnp.zeros((st.n_free, st.n_free), dtype=eta.dtype),
    )
    out, _ = jax.lax.scan(add, zero, (st_chunks.y, st_chunks.group, theta_chunks))
    return out


def _complete_derivatives(st: _Static, theta: Array, eta: Array) -> tuple[Array, Array, Array]:
    """:func:`complete_derivatives` of all persons of ``st`` in one pass."""
    total = jnp.zeros((), dtype=eta.dtype)
    grad = jnp.zeros((st.n_free,), dtype=eta.dtype)
    hess = jnp.zeros((st.n_free, st.n_free), dtype=eta.dtype)
    members = st.group.T  # (G, N)
    for block, par in zip(st.blocks, _item_params(st, eta), strict=True):
        y_f = st.y[:, block.columns].T  # (J_f, N)
        one = partial(_item_loglik, block.kernel)

        def per_group(fn: Any, par_g: Array, member: Array, y_f: Array = y_f) -> Array:
            out: Array = jax.vmap(fn, in_axes=(0, 0, None, None))(par_g, y_f, theta, member)
            return out

        val = jax.vmap(partial(per_group, one))(par, members)  # (G, J_f)
        g = jax.vmap(partial(per_group, jax.grad(one)))(par, members)  # (G, J_f, P)
        h = jax.vmap(partial(per_group, jax.hessian(one)))(par, members)  # (G, J_f, P, P)
        total = total + jnp.sum(val)
        grad = grad + jnp.einsum("gja,gjaf->f", g, block.select)
        half = jnp.einsum("gjab,gjbh->gjah", h, block.select)
        hess = hess + jnp.einsum("gjaf,gjah->fh", block.select, half)
    lat = st.latent
    values = _latent_values(lat, eta)
    total = total + _latent_loglik(lat, values, theta, st.group)
    if lat.any_free:
        g_lat = jax.grad(_latent_loglik, argnums=1)(lat, values, theta, st.group)  # (G, L)
        h_lat = jax.hessian(_latent_loglik, argnums=1)(lat, values, theta, st.group)
        grad = grad + jnp.einsum("gl,glf->f", g_lat, lat.select)
        hess = hess + jnp.einsum("glf,glkm,kmh->fh", lat.select, h_lat, lat.select)
    return total, grad, -0.5 * (hess + hess.T)


def person_scores(st: _Static, theta: Array, eta: Array) -> Array:
    r"""Per-person complete-data scores :math:`\nabla_{\boldsymbol\eta}\ell_i`, ``(N, n_free)``.

    A large problem is evaluated in chunks of persons (:func:`_person_chunks`).
    """
    chunks = _person_chunks(st, theta)
    if chunks is None:
        return _person_scores(st, theta, eta)
    st_chunks, theta_chunks = chunks

    def one(chunk: tuple[Array, Array, Array]) -> Array:
        y, group, theta_c = chunk
        return _person_scores(replace(st, y=y, group=group), theta_c, eta)

    out: Array = jax.lax.map(one, (st_chunks.y, st_chunks.group, theta_chunks))
    return out.reshape(-1, st.n_free)[: st.y.shape[0]]


def _person_scores(st: _Static, theta: Array, eta: Array) -> Array:
    """:func:`person_scores` of all persons of ``st`` in one pass."""
    out = jnp.zeros((st.y.shape[0], st.n_free), dtype=eta.dtype)

    def item_terms(kernel: Any, par: Array, yj: Array) -> Array:
        logp = kernel.log_prob(theta, par)  # (N, K)
        pick = jax.nn.one_hot(yj, logp.shape[-1], dtype=logp.dtype)
        return jnp.sum(jnp.where(pick > 0, logp, 0.0), axis=1)

    for block, par in zip(st.blocks, _item_params(st, eta), strict=True):
        y_f = st.y[:, block.columns].T  # (J_f, N)
        # Forward mode: P_f passes over the item's N terms instead of N reverse passes; each
        # person's score is taken with respect to its own group's parameters.
        jac = jax.vmap(jax.jacfwd(partial(item_terms, block.kernel)))
        g = jax.vmap(lambda par_g, jac=jac, y_f=y_f: jac(par_g, y_f))(par)  # (G, J_f, N, P_f)
        out = out + jnp.einsum("gjna,ng,gjaf->nf", g, st.group, block.select)
    lat = st.latent
    if lat.any_free:
        values = _latent_values(lat, eta)

        def per_person(v: Array) -> Array:
            return _person_log_mvn(lat, v, theta, st.group)

        jac_lat = jax.jacfwd(per_person)(values)  # (N, G, L) forward mode
        out = out + jnp.einsum("ngl,glf->nf", jac_lat, lat.select)
    return out


def _feasible(st: _Static, theta: Array, eta: Array) -> Array:
    _, chol = _group_moments(st.latent, _latent_values(st.latent, eta))
    inside = jnp.all((eta >= st.lower) & (eta <= st.upper))
    ll = jnp.sum(_person_logjoint(st, theta, eta))
    return inside & jnp.all(jnp.isfinite(chol)) & jnp.isfinite(ll)


def _take_step(st: _Static, theta: Array, eta: Array, step: Array) -> tuple[Array, Array]:
    """Return ``(eta + 2^-h step, h)`` for the first feasible ``h <= 10``; ``eta`` otherwise."""

    def cond(h: Array) -> Array:
        cand = eta + 2.0 ** (-h.astype(eta.dtype)) * step
        return (h <= _MAX_HALVINGS) & ~_feasible(st, theta, cand)

    h = jax.lax.while_loop(cond, lambda h: h + 1, jnp.asarray(0))
    cand = eta + 2.0 ** (-h.astype(eta.dtype)) * step
    return jnp.where(h <= _MAX_HALVINGS, cand, eta), h


def _solve(mat: Array, vec: Array) -> Array:
    """Solve ``mat x = vec``; by the pseudo-inverse if ``mat`` is singular (computed only then)."""
    sol = jnp.linalg.solve(mat, vec)
    finite = jnp.all(jnp.isfinite(sol))
    out: Array = jax.lax.cond(finite, lambda: sol, lambda: jnp.linalg.pinv(mat) @ vec)
    return out


def relative_statistic(values: np.ndarray) -> tuple[float, float]:
    """Return the root mean square and the largest absolute value (0 without parameters)."""
    if not values.size:
        return 0.0, 0.0
    return float(np.sqrt(np.mean(values**2))), float(np.max(np.abs(values)))


def relative_rule_met(rms: float, largest: float, tol: float) -> bool:
    """Whether a relative stopping rule is met (DESIGN.md §42.3, §46.7)."""
    return rms < tol and largest < LARGEST_FACTOR * tol


def mean_newton_step(change: np.ndarray, total_gain: float, info: np.ndarray) -> np.ndarray:
    r"""Return the mean Newton step of a run of stage-III cycles in standard errors, ``(n_free,)``.

    With :math:`\boldsymbol\eta_k-\boldsymbol\eta_{k-1}=
    \gamma_k\boldsymbol\Gamma_k^{-1}\mathbf s_k`, the total ``change`` over cycles
    :math:`h+1,\dots,K` divided by :math:`\sum\gamma_k` is the gain-weighted mean of the Newton
    steps :math:`\boldsymbol\Gamma_k^{-1}\mathbf s_k`, which is zero in expectation at the
    maximum. It is divided by the complete-data standard errors
    :math:`\sqrt{[\boldsymbol\Gamma^{-1}]_{jj}}`, with ``info`` :math:`\boldsymbol\Gamma`; if
    that is not positive definite, by those of its diagonal.
    """
    try:
        np.linalg.cholesky(info)
        variance = np.diag(np.linalg.inv(info))
    except np.linalg.LinAlgError:
        variance = 1.0 / np.maximum(np.diag(info), _MIN_INFORMATION)
    out: np.ndarray = change / total_gain / np.sqrt(variance)
    return out


def _unmet(method: MHRM, statistic: tuple[float, float] | None) -> str:
    """Return the text of the convergence warning after the number of cycles."""
    if method.stopping == "absolute":
        return f"(tol={method.tol})."
    if statistic is None:
        return (
            f"and the relative stopping rule was never checked (first after {_FIRST_CHECK} "
            "cycles); raise max_cycles."
        )
    return (
        f"(at the last check the mean Newton step was {statistic[0]:.3g} standard errors, root "
        f"mean square, and {statistic[1]:.3g} at most; tol={method.tol:g} and "
        f"{LARGEST_FACTOR:g} times tol). More cycles, better starting values (table=) or "
        "method=SOMALA() may help."
    )


@partial(jax.jit, static_argnames=("target",))
def _cycle(
    st: _Static,
    key: Array,
    theta: Array,
    eta: Array,
    scale: Array,
    gamma_mat: Array,
    gain: Array,
    robbins_monro: Array,
    tune: Array,
    target: float,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    r"""Run one MH-RM cycle: draw, then update the parameters (one kernel for all stages).

    Stages I and II (``robbins_monro`` false) take the clipped Newton step
    :math:`\boldsymbol\eta\leftarrow\boldsymbol\eta+\gamma\operatorname{clip}(\mathbf H^{-1}
    \mathbf s,\pm1)` and return :math:`\mathbf H` in place of :math:`\boldsymbol\Gamma`;
    stage III (Cai, 2010) takes the Robbins–Monro step
    :math:`\boldsymbol\Gamma\leftarrow\boldsymbol\Gamma+\gamma(\mathbf H-\boldsymbol\Gamma)`,
    :math:`\boldsymbol\eta\leftarrow\boldsymbol\eta+\gamma\boldsymbol\Gamma^{-1}\mathbf s`.
    Returns ``(eta, theta, scale, Gamma, acceptance, complete loglik, halvings)``.
    """
    theta, rate, scale = _draw(st, key, theta, eta, scale, tune, target, st.n_mh_steps)
    cll, grad, hess = complete_derivatives(st, theta, eta)
    gamma_rm = gamma_mat + gain * (hess - gamma_mat)
    step = jnp.where(
        robbins_monro,
        gain * _solve(gamma_rm, grad),
        gain * jnp.clip(_solve(hess, grad), -1.0, 1.0),
    )
    new, h = _take_step(st, theta, eta, step)
    return new, theta, scale, jnp.where(robbins_monro, gamma_rm, hess), rate, cll, h


_warmup = jax.jit(_draw, static_argnames=("target", "n_steps"))
_feasible_jit = jax.jit(_feasible)


@partial(jax.jit, static_argnames=("n_cycles",))
def _louis(
    st: _Static, key: Array, theta: Array, eta: Array, scale: Array, n_cycles: int
) -> tuple[Array, Array]:
    r"""Louis (1982) information at a fixed ``eta`` from ``n_cycles`` further cycles.

    .. math::
        \hat{\mathbf I}=\frac1K\sum_k\mathbf H_k-\sum_i\Big[\frac1K\sum_k\mathbf s_{ik}
        \mathbf s_{ik}^\top-\bar{\mathbf s}_i\bar{\mathbf s}_i^\top\Big].

    Persons are independent given the responses, so the covariance of the total score is the sum
    of the per-person covariances. Returns ``(information, mean acceptance)``.
    """
    n, p = st.y.shape[0], st.n_free
    no = jnp.asarray(False)

    def body(
        k: int, carry: tuple[Array, Array, Array, Array, Array]
    ) -> tuple[Array, Array, Array, Array, Array]:
        th, h_sum, s_sum, ss_sum, acc = carry
        th, rate, _ = _draw(st, jax.random.fold_in(key, k), th, eta, scale, no, 0.0, st.n_mh_steps)
        _, _, hess = complete_derivatives(st, th, eta)
        s = person_scores(st, th, eta)
        return th, h_sum + hess, s_sum + s, ss_sum + s.T @ s, acc + rate

    zero = jnp.zeros((p, p), dtype=eta.dtype)
    init = (theta, zero, jnp.zeros((n, p), dtype=eta.dtype), zero, jnp.zeros((), eta.dtype))
    _, h_sum, s_sum, ss_sum, acc = jax.lax.fori_loop(0, n_cycles, body, init)
    s_bar = s_sum / n_cycles
    info = h_sum / n_cycles - (ss_sum / n_cycles - s_bar.T @ s_bar)
    return 0.5 * (info + info.T), acc / n_cycles


def _posterior_means(
    st: _Static, key: Array, theta: Array, eta: Array, scale: Array, n_cycles: int
) -> tuple[Array, Array]:
    """Return the chains after ``n_cycles`` further cycles at ``eta`` and their means ``(N, D)``."""
    no = jnp.asarray(False)

    def body(k: int, carry: tuple[Array, Array]) -> tuple[Array, Array]:
        th, total = carry
        th, _, _ = _draw(st, jax.random.fold_in(key, k), th, eta, scale, no, 0.0, st.n_mh_steps)
        return th, total + th

    theta, total = jax.lax.fori_loop(0, n_cycles, body, (theta, jnp.zeros_like(theta)))
    return theta, total / n_cycles


def _proposal_factors(st: _Static, center: Array, eta: Array) -> Array:
    r"""Return the Cholesky factors ``(N, D, D)`` of the Laplace covariances at ``center``.

    :math:`\mathbf S_i=\big[-\nabla^2_{\boldsymbol\theta}\ell_i(\mathbf m_i)\big]^{-1}`, the
    inverse curvature of the person's complete-data log-likelihood at the center
    (forward-over-reverse differentiation, one direction of :math:`\boldsymbol\theta` at a
    time). Where it is not positive definite the latent covariance is used.
    """
    n, d = center.shape

    def total(theta: Array) -> Array:
        return jnp.sum(_person_logjoint(st, theta, eta))

    def column(direction: Array) -> Array:
        tangent = jnp.broadcast_to(direction, (n, d))
        out: Array = jax.jvp(jax.grad(total), (center,), (tangent,))[1]
        return out

    neg_hess = -jnp.moveaxis(jax.lax.map(column, jnp.eye(d, dtype=center.dtype)), 0, 2)
    neg_hess = 0.5 * (neg_hess + jnp.swapaxes(neg_hess, 1, 2))
    chol = jnp.linalg.cholesky(neg_hess)  # H = C C^T, so S = C^{-T} C^{-1}
    eye = jnp.broadcast_to(jnp.eye(d, dtype=center.dtype), (n, d, d))
    factor = jnp.swapaxes(jax.scipy.linalg.solve_triangular(chol, eye, lower=True), 1, 2)
    _, chols = _group_moments(st.latent, _latent_values(st.latent, eta))
    fallback = jnp.einsum("ng,gde->nde", st.group, chols)
    ok = jnp.all(jnp.isfinite(factor), axis=(1, 2), keepdims=True)
    return jnp.where(ok, factor, fallback)


def importance_loglik(
    st: _Static,
    key: Array,
    theta: Array,
    eta: Array,
    scale: Array,
    *,
    n_points: int,
    n_cycles: int = _IMPORTANCE_CYCLES,
    proposal_scale: float = _IMPORTANCE_SCALE,
) -> tuple[Array, Array, Array]:
    r"""Estimate the marginal log-likelihood at ``eta`` by importance sampling (DESIGN.md §46.13).

    The proposal of person :math:`i` is :math:`q_i=N(\mathbf m_i,s^2\mathbf S_i)`:
    :math:`\mathbf m_i` is the mean of the person's chain over ``n_cycles`` further cycles at
    ``eta`` and :math:`\mathbf S_i` the Laplace covariance there (:func:`_proposal_factors`).
    With :math:`Q` independent draws per person and weights
    :math:`w_{iq}=\exp\ell_i(\boldsymbol\theta_{iq})/q_i(\boldsymbol\theta_{iq})`,

    .. math::
        \log\hat L=\sum_i\Big[\log\bar w_i+\frac{\widehat{cv}_i^2}{2Q}\Big],\qquad
        \widehat{se}^2=\sum_i\frac{\widehat{cv}_i^2}{Q},\qquad
        \widehat{cv}_i^2=\frac{\overline{w_i^2}}{\bar w_i^2}-1 .

    :math:`\bar w_i` is unbiased for :math:`L_i` whatever the proposal (Geweke, 1989); the second
    term removes the leading bias of its logarithm, :math:`-cv_i^2/(2Q)`. The chain only
    places the proposal, so its Monte Carlo error changes the efficiency, not the target.
    Returns ``(log-likelihood, its standard error, the smallest effective sample size)``,
    the effective sample size of a person being :math:`Q/(1+\widehat{cv}_i^2)` (Kong, 1992).
    """
    k_chain, k_points = jax.random.split(key)
    _, center = _posterior_means(st, k_chain, theta, eta, scale, n_cycles)
    factor = proposal_scale * _proposal_factors(st, center, eta)
    n, d = center.shape
    log_det = jnp.sum(jnp.log(jnp.abs(jnp.diagonal(factor, axis1=1, axis2=2))), axis=1)
    const = 0.5 * d * jnp.log(2.0 * jnp.pi)

    def body(q: int, carry: tuple[Array, Array]) -> tuple[Array, Array]:
        log_sum, log_sum_sq = carry
        z = jax.random.normal(jax.random.fold_in(k_points, q), (n, d), dtype=center.dtype)
        point = center + jnp.einsum("nde,ne->nd", factor, z)
        log_w = _person_logjoint(st, point, eta) + 0.5 * jnp.sum(z**2, axis=1) + log_det + const
        log_w = jnp.where(jnp.isfinite(log_w), log_w, -jnp.inf)
        return jnp.logaddexp(log_sum, log_w), jnp.logaddexp(log_sum_sq, 2.0 * log_w)

    start = jnp.full((n,), -jnp.inf, dtype=center.dtype)
    log_sum, log_sum_sq = jax.lax.fori_loop(0, n_points, body, (start, start))
    log_q = jnp.log(float(n_points))
    log_mean = log_sum - log_q
    cv2 = jnp.maximum(jnp.exp(log_sum_sq - log_q - 2.0 * log_mean) - 1.0, 0.0)
    loglik = jnp.sum(log_mean + cv2 / (2.0 * n_points))
    return loglik, jnp.sqrt(jnp.sum(cv2) / n_points), jnp.min(n_points / (1.0 + cv2))


_importance_loglik = jax.jit(
    importance_loglik, static_argnames=("n_points", "n_cycles", "proposal_scale")
)


def check_mhrm(
    model: Model,
    prep: Prepared,
    *,
    n_starts: int,
    se: str | None,
    key: Any,
    name: str = "MHRM",
) -> None:
    """Raise for options MH-RM (and SOMALA, ``name``) does not support (DESIGN.md §42.1)."""
    from flexpyirt.result import _is_prng_key

    if model.has_copulas:
        # First: BAEM() also fits the unidimensional and reduced models refused below.
        raise SpecificationError(
            f"{name} does not support testlet copulas (with_copula()): use method=BAEM()."
        )
    if not model.is_multidimensional or model.is_reduced:
        raise SpecificationError(
            f"{name} is for exploratory and confirmatory multidimensional models (not "
            "unidimensional, bifactor or two-tier models; DESIGN.md §42)."
        )
    if model.is_davidian or model.is_mixture or model.is_empirical_histogram:
        raise SpecificationError(f"{name} supports a normal latent distribution only.")
    if model.has_item_design or model.has_latent_regression:
        raise SpecificationError(f"{name} does not support item designs or latent regressions.")
    bad = sorted({m.name for _, m in model.items if m.name not in _ITEM_MODELS})
    if bad:
        raise SpecificationError(
            f"{name} supports the item models {', '.join(_ITEM_MODELS)}; got {', '.join(bad)}."
        )
    if prep.weights is not None or prep.cluster is not None:
        raise SpecificationError(f"{name} does not support weights or clusters.")
    if prep.covariates is not None:
        raise SpecificationError(f"{name} does not support covariates.")
    if n_starts != 1:
        raise SpecificationError(f"{name} does not support n_starts > 1.")
    if se not in (None, "louis"):
        raise SpecificationError(
            f"{name} supports se='louis' (the Louis information from the sampler) or None, "
            f"got se={se!r}."
        )
    if any(p is not None for p in prep.table.loc[prep.table["free"], "prior"]):
        raise SpecificationError(f"{name} does not support priors yet.")
    if not _is_prng_key(key):
        raise SpecificationError(
            f"fit(method={name}()) needs a JAX PRNG key for the sampler "
            "(e.g. key=jax.random.key(0))."
        )


def default_quadrature(model: Model) -> Quadrature:
    """Quadrature of an MH-RM result (DESIGN.md §42.5)."""
    from flexpyirt.quadrature import MAX_FACTORS, Quadrature

    d = model.n_factors
    if d <= MAX_FACTORS:
        return Quadrature.default(d)
    if d <= 5:
        return Quadrature.qmc()
    return Quadrature.adaptive_qmc()


def _bounds(table: pd.DataFrame, n_free: int) -> tuple[np.ndarray, np.ndarray]:
    rows = table[table["free"]].drop_duplicates("free_id")
    lower = np.full(n_free, -np.inf)
    upper = np.full(n_free, np.inf)
    fid = rows["free_id"].to_numpy(dtype=int)
    lower[fid] = rows["lower"].to_numpy(dtype=float)
    upper[fid] = rows["upper"].to_numpy(dtype=float)
    return lower, upper


def fit_mhrm(
    model: Model,
    prep: Prepared,
    *,
    method: MHRM,
    quadrature: Quadrature | None,
    se: str | None,
    eta0: np.ndarray,
    key: Array,
    progress: bool = False,
    track: bool = False,
) -> FitResult:
    """Fit ``model`` by MH-RM (DESIGN.md §42) and return a :class:`FitResult`."""
    n_free = int(eta0.shape[0])
    st = _build(model, prep, n_free, method.n_mh_steps, method.sampler)
    # Filled by MHRM.__post_init__.
    assert method.target_acceptance is not None and method.tol is not None
    target = float(method.target_acceptance)
    gain0 = float(method.initial_gain)

    k_warm, k_fit, k_se = jax.random.split(key, 3)
    eta = jnp.asarray(np.asarray(eta0, dtype=float))
    theta = jnp.zeros((st.y.shape[0], model.n_factors), dtype=eta.dtype)
    scale = jnp.asarray(_INITIAL_SCALE[method.sampler], dtype=eta.dtype)
    if not bool(_feasible_jit(st, theta, eta)):
        raise SpecificationError("The starting values give a non-finite complete-data likelihood.")
    theta, _, scale = _warmup(
        st, k_warm, theta, eta, scale, jnp.asarray(True), target=target, n_steps=_WARMUP_STEPS
    )
    if _verbose.enabled(_verbose.INFO):
        _verbose.info(
            f"MH-RM: {st.y.shape[0]} respondents, {n_free} free parameters, sampler "
            f"{method.sampler!r}, proposal scale {float(scale):.4g} after warmup "
            f"(target acceptance {target:.2f}); stage 1 {method.n_burn_in} cycles, stage 2 "
            f"{method.n_sem_cycles} cycles, stage 3 up to {method.max_cycles} cycles "
            f"({method.stopping} stopping rule, tol {method.tol:g})"
        )

    history: list[tuple[int, int, float, float, float, float, float, bool]] = []
    trace: list[np.ndarray] | None = [] if track else None
    n_stage12 = method.n_burn_in + method.n_sem_cycles
    sem_eta = []
    sem_hess = jnp.zeros((n_free, n_free), dtype=eta.dtype)
    dummy = sem_hess
    line_label = "MH-RM"
    with _progress.progress_line(line_label, enabled=progress) as line:
        for cycle in range(1, n_stage12 + 1):
            stage = 1 if cycle <= method.n_burn_in else 2
            new, theta, scale, hess, rate, cll, h = _cycle(
                st,
                jax.random.fold_in(k_fit, cycle),
                theta,
                eta,
                scale,
                dummy,
                jnp.asarray(gain0, dtype=eta.dtype),
                jnp.asarray(False),
                jnp.asarray(stage == 1),
                target=target,
            )
            change = float(jnp.max(jnp.abs(new - eta))) if n_free else 0.0
            eta = new
            if trace is not None:
                trace.append(np.asarray(eta))
            if stage == 2:
                sem_eta.append(eta)
                sem_hess = sem_hess + hess
            history.append(
                (
                    cycle,
                    stage,
                    method.initial_gain,
                    float(rate),
                    float(scale),
                    float(cll),
                    change,
                    int(h) > 0,
                )
            )
            line.update(f"stage {stage}, cycle {cycle}, acceptance {float(rate):.2f}")
            _log_cycle(history[-1])
        eta = jnp.mean(jnp.stack(sem_eta), axis=0)
        _verbose.info("MH-RM: stages 1-2 done; stage 3 starts from the stage-2 mean")
        gamma_mat = sem_hess / method.n_sem_cycles
        n_small = 0
        converged = False
        g1, g2 = method.gain
        relative = method.stopping == "relative"
        # The estimates and the summed gains after every cycle of stage III, from cycle 0 on.
        path, total_gain = [np.asarray(eta)], [0.0]
        statistic: tuple[float, float] | None = None
        for k in range(1, method.max_cycles + 1):
            gain = (g1 / k) ** g2
            cycle = n_stage12 + k
            new, theta, _, gamma_mat, rate, cll, h = _cycle(
                st,
                jax.random.fold_in(k_fit, cycle),
                theta,
                eta,
                scale,
                gamma_mat,
                jnp.asarray(gain, dtype=eta.dtype),
                jnp.asarray(True),
                jnp.asarray(False),
                target=target,
            )
            change = float(jnp.max(jnp.abs(new - eta))) if n_free else 0.0
            eta = new
            if trace is not None:
                trace.append(np.asarray(eta))
            history.append(
                (cycle, 3, gain, float(rate), float(scale), float(cll), change, int(h) > 0)
            )
            line.update(f"stage 3, cycle {k}, max change {change:.2e}")
            _log_cycle(history[-1])
            if not relative:
                n_small = n_small + 1 if change < method.tol else 0
                if n_small >= _N_CONVERGED:
                    converged = True
                    break
                continue
            path.append(np.asarray(eta))
            total_gain.append(total_gain[-1] + gain)
            if k < _FIRST_CHECK or k % _CHECK_EVERY:
                continue
            half = k // 2
            statistic = relative_statistic(
                mean_newton_step(
                    path[k] - path[half], total_gain[k] - total_gain[half], np.asarray(gamma_mat)
                )
            )
            _verbose.debug(
                f"MH-RM convergence check after stage-3 cycle {k}: mean Newton step "
                f"{statistic[0]:.3f} SE (root mean square), {statistic[1]:.2f} SE (largest)"
            )
            if relative_rule_met(*statistic, method.tol):
                converged = True
                break
        line.close(f"{'converged' if converged else 'NOT converged'} after {len(history)} cycles")
    if _verbose.enabled(_verbose.INFO):
        last = history[-1]
        _verbose.info(
            f"MH-RM: {'converged' if converged else 'did not converge'} after {len(history)} "
            f"cycles ({len(history) - n_stage12} in stage 3; {method.stopping} stopping rule, "
            f"tol {method.tol:g}), last gain {last[2]:.4g}, last acceptance {last[3]:.2f}, "
            f"{sum(h[7] for h in history)} safeguards"
        )
    if not converged:
        warn_user(
            f"MH-RM did not converge in {method.max_cycles} stage-III cycles "
            f"{_unmet(method, statistic)}",
            ConvergenceWarning,
        )
    hist = pd.DataFrame(
        history,
        columns=[
            "iter",
            "stage",
            "gain",
            "acceptance",
            "proposal_scale",
            "complete_loglik",
            "max_change",
            "safeguard",
        ],
    )
    return finish(
        model,
        prep,
        st,
        eta=eta,
        theta=theta,
        scale=scale,
        se=se,
        key=k_se,
        n_se_cycles=method.n_se_cycles,
        quadrature=quadrature,
        history=hist,
        converged=converged,
        method=method,
        progress=progress,
        trace=trace,
    )


def _log_cycle(row: tuple[int, int, float, float, float, float, float, bool]) -> None:
    """Report one MH-RM cycle at verbose level 2 (DESIGN.md §50); the values are the history's."""
    if _verbose.enabled(_verbose.DEBUG):
        cycle, stage, gain, rate, scale, cll, change, safeguard = row
        _verbose.debug(
            f"MH-RM cycle {cycle} (stage {stage}): gain {gain:.4g}, acceptance {rate:.3f}, "
            f"proposal scale {scale:.4g}, complete-data log-lik {cll:.4f}, max change "
            f"{change:.3e}{', safeguard' if safeguard else ''}"
        )


def finish(
    model: Model,
    prep: Prepared,
    st: _Static,
    *,
    eta: Array,
    theta: Array,
    scale: Array,
    se: str | None,
    key: Array,
    n_se_cycles: int,
    quadrature: Quadrature | None,
    history: pd.DataFrame,
    converged: bool,
    method: MHRM | SOMALA,
    progress: bool,
    trace: list[np.ndarray] | None = None,
) -> FitResult:
    """Build the result of a stochastic fit from its estimate (DESIGN.md §42.4–42.6).

    Reflects an exploratory solution (the chains with it), computes the Louis standard errors
    with the sampler of ``st`` at the fixed estimate, evaluates the log-likelihood on the
    result's quadrature and fills the common columns of ``history`` (which holds ``iter``,
    ``max_change``, ``safeguard`` and the method's own columns). ``trace`` holds the free-parameter
    vector after each iteration (``fit(track="params")``, DESIGN.md §51), one per ``history`` row.
    Shared by MH-RM and SOMALA.
    """
    from flexpyirt.result import FitResult

    table = prep.table
    n_free = st.n_free
    eta_np = np.asarray(eta)
    if model.exploratory:
        from flexpyirt._adaptive import _slope_signs
        from flexpyirt.fit import _reflect_exploratory, _warn_weak_anchors

        reflected = _reflect_exploratory(eta_np, table, model)
        _warn_weak_anchors(reflected, table, model)
        flip = np.where(
            _slope_signs(eta_np, table, model) * _slope_signs(reflected, table, model) < 0,
            -1.0,
            1.0,
        )
        theta = theta * jnp.asarray(flip)
        eta_np = reflected
        eta = jnp.asarray(eta_np)

    vcov = None
    se_values = np.full(n_free, np.nan)
    if se == "louis" and n_free > 0:
        with _progress.progress_line("Standard errors (louis)", enabled=progress) as se_line:
            se_line.update(f"{n_se_cycles} cycles", force=True)
            info, _ = _louis(st, key, theta, eta, scale, n_cycles=n_se_cycles)
            info_np = np.asarray(info)
            try:
                vcov = np.linalg.inv(info_np)
                vcov = 0.5 * (vcov + vcov.T)
                diag = np.diag(vcov)
                if np.any(diag <= 0) or not np.all(np.isfinite(diag)):
                    raise np.linalg.LinAlgError
                se_values = np.sqrt(diag)
            except np.linalg.LinAlgError:
                warn_user(
                    "The Louis information is not positive definite; standard errors are NaN.",
                    FlexpyirtWarning,
                )
                vcov = None
            se_line.close("done")
        if _verbose.enabled(_verbose.INFO):
            ok = np.isfinite(se_values)
            _verbose.info(
                f"standard errors (louis, {n_se_cycles} cycles): {int(ok.sum())}/{n_free} finite"
                + (
                    f", smallest {se_values[ok].min():.4g}, largest {se_values[ok].max():.4g}"
                    if ok.any()
                    else ""
                )
            )

    params = table.copy()
    free = params["free"].to_numpy(dtype=bool)
    fid = params["free_id"].to_numpy()
    est = params["value"].to_numpy(dtype=float).copy()
    se_col = np.full(len(params), np.nan)
    est[free] = eta_np[fid[free]]
    se_col[free] = se_values[fid[free]]
    params["estimate"] = est
    params["se"] = se_col

    quad = default_quadrature(model) if quadrature is None else quadrature
    quad, loglik = result_loglik(
        model, prep, params, eta_np, quad, evaluate=method.loglik == "quadrature"
    )
    if method.loglik == "importance":
        with _progress.progress_line("Log-likelihood (importance)", enabled=progress) as ll_line:
            ll_line.update(f"{method.n_loglik_points} points", force=True)
            value, ll_se, min_ess = _importance_loglik(
                st, jax.random.fold_in(key, 1), theta, eta, scale, n_points=method.n_loglik_points
            )
            loglik = float(value)
            ll_line.close(f"standard error {float(ll_se):.3f}")
        if _verbose.enabled(_verbose.INFO):
            _verbose.info(
                f"log-likelihood (importance, {method.n_loglik_points} points): {loglik:.4f}, "
                f"Monte Carlo SE {float(ll_se):.3f}, smallest ESS {float(min_ess):.0f}"
            )
        if not float(ll_se) <= _MAX_LOGLIK_SE:
            warn_user(
                f"The importance-sampling log-likelihood has a Monte Carlo standard error of "
                f"{float(ll_se):.2f} (smallest effective sample size {float(min_ess):.0f} of "
                f"{method.n_loglik_points}); increase n_loglik_points.",
                FlexpyirtWarning,
            )
    from flexpyirt.fit import _warn_heywood

    _warn_heywood(params, model)

    hist = history.copy()
    hist["loglik"] = np.nan
    hist["log_posterior"] = np.nan
    hist["em_evaluations"] = hist["iter"]
    common = ["iter", "loglik", "log_posterior", "max_change", "em_evaluations", "safeguard"]
    hist = hist[common + [c for c in history.columns if c not in common]]
    n_iter = len(hist)
    return FitResult(
        parameters=params,
        loglik=loglik,
        log_posterior=loglik,
        converged=converged,
        n_iter=n_iter,
        n_em_evaluations=n_iter,
        n_safeguards=int(hist["safeguard"].sum()),
        history=hist,
        vcov=vcov,
        se_method=se if vcov is not None else None,
        n_obs=int(prep.y.shape[0]),
        _model=model,
        _eta=eta_np,
        _quadrature=quad,
        _method=method,
        _trace=_trace_frame(trace, params, hist["iter"].to_numpy()),
    )


def _trace_frame(
    trace: list[np.ndarray] | None, params: pd.DataFrame, iters: np.ndarray
) -> pd.DataFrame | None:
    """Return the trace as a frame with ``iter`` and one labelled column per free parameter.

    The label of a free parameter is ``item:param`` of the first row of the parameter table with
    its ``free_id``, ``group:item:param`` when two labels coincide and ``...#free_id`` when they
    still do (DESIGN.md §51).
    """
    if trace is None:
        return None
    first = params[params["free"]].drop_duplicates("free_id").sort_values("free_id")
    labels = [f"{i}:{p}" for i, p in zip(first["item"], first["param"], strict=True)]
    if len(set(labels)) < len(labels):
        labels = [f"{g}:{label}" for g, label in zip(first["group"], labels, strict=True)]
    if len(set(labels)) < len(labels):
        labels = [f"{label}#{k}" for label, k in zip(labels, first["free_id"], strict=True)]
    values = np.vstack(trace) if trace else np.empty((0, len(labels)))
    frame = pd.DataFrame(values, columns=labels)
    frame.insert(0, "iter", iters)
    return frame


def result_loglik(
    model: Model,
    prep: Prepared,
    params: pd.DataFrame,
    eta: np.ndarray,
    quad: Quadrature,
    *,
    evaluate: bool = True,
) -> tuple[Quadrature, float]:
    """Marginal log-likelihood at ``eta`` on the result's quadrature (DESIGN.md §42.5).

    Returns the quadrature the result carries (QMC nodes moved to the estimated latent
    distribution for confirmatory models) and the log-likelihood, NaN when ``evaluate`` is
    false (the quadrature is still resolved; DESIGN.md §46.13).
    """
    from flexpyirt import _core
    from flexpyirt._compile import compile_problem

    table = params.copy()
    table["value"] = table["estimate"]
    if quad.kind == "adaptive_qmc":
        from flexpyirt._adaptive import adaptive_loglik, resolve_quadrature

        quad = resolve_quadrature(quad, model, table)
        if not evaluate:
            return quad, float("nan")
        return quad, adaptive_loglik(model, table, eta, quad, prep.y, prep.group)
    if quad.kind == "qmc" and quad.proposal_mean is None and not model.exploratory:
        # As the second QMC stage of BA-EM: the nodes follow the estimated latent distribution,
        # averaged over groups (DESIGN.md §31).
        from flexpyirt.fit import _qmc_proposal

        standard = compile_problem(model, prep.y, prep.group, table, quad).problem
        mean, cov = _qmc_proposal(standard, jnp.asarray(eta))
        quad = quad.with_proposal(mean, cov)
    if not evaluate:
        return quad, float("nan")
    compiled = compile_problem(model, prep.y, prep.group, table, quad)
    return quad, float(_core.marginal_loglik(compiled.problem, jnp.asarray(eta)))
