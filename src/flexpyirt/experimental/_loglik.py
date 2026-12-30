r"""Log marginal likelihood of each person at each posterior draw (DESIGN.md §54.5).

.. math::
    \ell_{si}=\log\sum_q w_{g(i)q}(\boldsymbol\eta^{(s)})\prod_jP_j(y_{ij}\mid\boldsymbol\theta_q,
    \boldsymbol\eta^{(s)})

for the draws :math:`\boldsymbol\eta^{(s)}` of the structural parameters of a
:class:`~flexpyirt.experimental.GibbsResult`: the item parameters and, where they are sampled, the
latent SD, the groups' means and SDs and the factor correlations. The person parameters are
integrated out on a quadrature grid, so the saved draws of :math:`\theta_i` are not used
(Merkle, Furr & Rabe-Hesketh, 2019).

The draws are written as the free parameter vector of a compiled problem of the Core in which
every sampled parameter is free, and :func:`flexpyirt._core.pattern_loglik` (the quadrature of
BA-EM) is mapped over them in batches. The samplers with the normal ogive get item kernels here,
since the Core's are logistic.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import log_ndtr

from flexpyirt import _core
from flexpyirt._compile import build_table, coerce_groups, coerce_responses, compile_problem
from flexpyirt._precision import full_precision
from flexpyirt.errors import SpecificationError
from flexpyirt.items import (
    GRM,
    DichotomousKernel,
    FourPLKernel,
    GradedKernel,
    ItemModel,
    ThreePL,
    TwoPL,
    _linear_predictor,
    _log1mexp,
)
from flexpyirt.latent import Normal, latent_param_names
from flexpyirt.model import LATENT_ITEM, Model
from flexpyirt.quadrature import MAX_FACTORS, Quadrature

if TYPE_CHECKING:
    from flexpyirt.experimental.gibbs import GibbsResult

Array = jax.Array

BATCH_BYTES = 256 * 2**20
"""Memory budget of one batch of draws: patterns x nodes x draws of the batch (DESIGN.md §54.5)."""

_BATCH_FACTOR = 4
"""Arrays of the size patterns x nodes that are alive at once per draw (the item part, the latent
weights added to it, and the temporaries of ``logsumexp``)."""


# ---- item kernels with the normal ogive --------------------------------------------------------


@dataclass(frozen=True)
class _ProbitDichotomousKernel(DichotomousKernel):
    r""":math:`P(y=1\mid\theta)=\Phi(\mathbf a^\top\boldsymbol\theta+d)` (Lord, 1952; Albert, 1992).

    The parameters of :class:`~flexpyirt.items.DichotomousKernel` with the normal ogive in place
    of the logistic function.
    """

    def with_factors(self, n_factors: int) -> _ProbitDichotomousKernel:
        """Return the kernel with ``n_factors`` slopes."""
        return _ProbitDichotomousKernel(n_factors=n_factors)

    def log_prob(self, theta: Array, params: Array) -> Array:
        """Return ``(Q, 2)`` log-probabilities of responses 0 and 1."""
        d = self.n_factors
        z = _linear_predictor(theta, params[:d], d) + params[d]
        return jnp.stack([log_ndtr(-z), log_ndtr(z)], axis=-1)


@dataclass(frozen=True)
class _ProbitGuessingKernel(FourPLKernel):
    r""":math:`P(y=1\mid\theta)=g+(1-g)\Phi(\mathbf a^\top\boldsymbol\theta+d)`.

    The normal-ogive 3PL (Béguin & Glas, 2001).

    The parameters of :class:`~flexpyirt.items.FourPLKernel` (``a``, ``d``, ``g``, ``u``) with the
    normal ogive; the upper asymptote ``u`` is not used (it is 1).
    """

    def with_factors(self, n_factors: int) -> _ProbitGuessingKernel:
        """Return the kernel with ``n_factors`` slopes."""
        return _ProbitGuessingKernel(n_factors=n_factors)

    def log_prob(self, theta: Array, params: Array) -> Array:
        """Return ``(Q, 2)`` log-probabilities of responses 0 and 1."""
        nf = self.n_factors
        d, g = params[nf], params[nf + 1]
        z = _linear_predictor(theta, params[:nf], nf) + d
        log_rest = jnp.log1p(-g)
        log_p1 = jnp.logaddexp(jnp.log(g), log_rest + log_ndtr(z))
        return jnp.stack([log_rest + log_ndtr(-z), log_p1], axis=-1)


@dataclass(frozen=True)
class _ProbitGradedKernel(GradedKernel):
    r""":math:`P(y\ge k\mid\theta)=\Phi(\mathbf a^\top\boldsymbol\theta+d_k)` (Samejima, 1969).

    The parameters of :class:`~flexpyirt.items.GradedKernel` with the normal ogive.
    """

    def with_factors(self, n_factors: int) -> _ProbitGradedKernel:
        """Return the kernel with ``n_factors`` slopes."""
        return _ProbitGradedKernel(n_categories=self.n_categories, n_factors=n_factors)

    def log_prob(self, theta: Array, params: Array) -> Array:
        """Return ``(Q, n_categories)`` category log-probabilities."""
        d = self.n_factors
        z = _linear_predictor(theta, params[:d], d)[:, None] + params[None, d:]  # (Q, K-1)
        log_cum = log_ndtr(z)  # log P(y >= k), k = 1..K-1
        first = log_ndtr(-z[:, :1])
        last = log_cum[:, -1:]
        middle = log_cum[:, :-1] + _log1mexp(log_cum[:, 1:] - log_cum[:, :-1])
        return jnp.concatenate([first, middle, last], axis=1)


@dataclass(frozen=True)
class _ProbitTwoPL(TwoPL):
    """The 2PL with the normal ogive (the item model of :func:`gibbs_probit_2pl`)."""

    name: ClassVar[str] = "probit_2pl"

    @property
    def kernel(self) -> _ProbitDichotomousKernel:
        """Return the unidimensional kernel."""
        return _ProbitDichotomousKernel()


@dataclass(frozen=True)
class _ProbitThreePL(ThreePL):
    """The 3PL with the normal ogive (the item model of :func:`gibbs_probit_3pl`)."""

    name: ClassVar[str] = "probit_3pl"

    @property
    def kernel(self) -> _ProbitGuessingKernel:
        """Return the unidimensional kernel."""
        return _ProbitGuessingKernel()


@dataclass(frozen=True)
class _ProbitGRM(GRM):
    """The graded model with the normal ogive (the item model of :func:`gibbs_probit_graded`)."""

    name: ClassVar[str] = "probit_graded"

    @property
    def kernel(self) -> _ProbitGradedKernel:
        """Return the unidimensional kernel."""
        return _ProbitGradedKernel(n_categories=self.n_categories)


# ---- from a GibbsResult to a compiled problem and its parameter vectors -------------------------


def _item_models(result: GibbsResult) -> list[ItemModel]:
    """Return the item model of each item, by the sampler's model and link."""
    model = result.settings.get("model")
    link = result.settings.get("link")
    if link not in ("probit", "logit"):
        raise SpecificationError(f"person_loglik() does not know the link {link!r} of this result.")
    probit = link == "probit"
    n_items = len(result.item_names)
    if model in ("2pl", "rasch"):
        # The Rasch model is the 2PL whose slopes are the constant 1 of ``result.a``; its latent
        # SD is a parameter of the latent distribution.
        return [_ProbitTwoPL() if probit else TwoPL()] * n_items
    if model == "3pl":
        return [_ProbitThreePL() if probit else ThreePL()] * n_items
    if model == "graded" and probit and result.n_categories is not None:
        return [_ProbitGRM(n_categories=k) for k in result.n_categories]
    raise SpecificationError(
        f"person_loglik() does not support the model {model!r} with the link {link!r} yet."
    )


def _latent_draws(result: GibbsResult, n_groups: int, n_factors: int) -> np.ndarray:
    """Return ``(n_chains, n_draws, n_groups, L)`` latent parameters in the Core's order.

    The order of :func:`~flexpyirt.latent.latent_param_names`: means, variances, then the
    correlations of the factor pairs ``i < j``.
    """
    shape = (result.n_chains, result.n_draws, n_groups, n_factors)
    mean = np.zeros(shape)
    sd = np.ones(shape)
    if result.group_mean is not None and result.group_sd is not None:
        mean[:] = np.asarray(result.group_mean).reshape(shape)
        sd[:] = np.asarray(result.group_sd).reshape(shape)
    elif result.latent_sd is not None:
        sd[:] = np.asarray(result.latent_sd)[:, :, None, None]
    rows, cols = np.triu_indices(n_factors, 1)
    cor = np.zeros((*shape[:3], rows.size))
    if result.factor_correlation is not None:
        phi = np.asarray(result.factor_correlation)
        if phi.ndim == 4:  # one matrix for the single group
            phi = phi[:, :, None]
        cor[:] = phi[..., rows, cols]
    return np.concatenate([mean, sd**2, cor], axis=-1)


def _item_draws(result: GibbsResult, item: int, n_params: int, n_factors: int) -> np.ndarray:
    """Return ``(n_chains, n_draws, n_params)`` draws of one item in the order of its kernel.

    Slopes first, then the intercept (or the thresholds), then for the 3PL the lower asymptote and
    the upper asymptote 1. Parameters beyond those of the item (padding thresholds) are left out.
    """
    a = np.asarray(result.a)[:, :, item].reshape(result.n_chains, result.n_draws, n_factors)
    d = np.asarray(result.d)[:, :, item].reshape(result.n_chains, result.n_draws, -1)
    parts = [a, d[..., : n_params - n_factors] if result.g is None else d]
    if result.g is not None:
        g = np.asarray(result.g)[:, :, item, None]
        parts += [g, np.ones_like(g)]
    out = np.concatenate(parts, axis=-1)
    assert out.shape[-1] == n_params, (out.shape, n_params)
    return out


def _compile(
    result: GibbsResult, data: Any, group: Any, quadrature: Quadrature | None
) -> tuple[_core.CompiledProblem, np.ndarray, np.ndarray]:
    """Return the compiled problem, the pattern of each row and the draws as ``(S, n_free)``.

    Every parameter the sampler draws (and the constants it reports as draws: the reference
    group's 0 and 1, the Rasch slopes, the slopes fixed at 0 by the pattern) is free in the
    problem, so that one rule writes all of them into the parameter vectors.
    """
    names = result.item_names
    n_factors = 1 if result.factor_names is None else len(result.factor_names)
    if n_factors > MAX_FACTORS:
        raise SpecificationError(
            f"person_loglik() integrates on a product grid, which is available for up to "
            f"{MAX_FACTORS} factors; this result has {n_factors}."
        )
    if quadrature is None:
        quadrature = Quadrature.default(n_factors)
    elif not isinstance(quadrature, Quadrature) or quadrature.kind not in (
        "equispaced",
        "gauss_hermite",
    ):
        raise SpecificationError(
            "quadrature must be Quadrature.equispaced() or Quadrature.gauss_hermite(); "
            "quasi-Monte Carlo grids are not supported by person_loglik() yet."
        )
    if (result.group_names is None) != (group is None):
        raise SpecificationError(
            "group= was given but the result has one group."
            if group is not None
            else f"The result has the groups {list(result.group_names or ())}; pass group= labels."
        )

    model = Model(items=tuple(zip(names, _item_models(result), strict=True)))
    if result.factor_names is not None:
        # Every slope is a parameter here (0 where the pattern fixes it), so the pattern of the
        # compiled model is full; nothing is estimated, so identification does not matter.
        model = model.with_factors({factor: list(names) for factor in result.factor_names})
    if result.group_names is not None:
        model = model.with_groups({str(name): Normal.free() for name in result.group_names})
    y = coerce_responses(data, model)
    codes, group_names = coerce_groups(group, model, y.shape[0], require_all=False)
    n_groups = len(group_names)

    table = build_table(model, y)
    is_latent = (table["item"] == LATENT_ITEM).to_numpy()
    sampled = is_latent | (table["param"] != "u").to_numpy()
    # One free parameter per (item, parameter), shared by the groups, and one per latent row.
    keys = [
        (g if latent else "", i, p)
        for g, i, p, latent in zip(
            table["group"], table["item"], table["param"], is_latent, strict=True
        )
    ]
    ids: dict[tuple[str, str, str], int] = {}
    free_id = np.full(len(table), -1, dtype=int)
    for row, key in enumerate(keys):
        if sampled[row]:
            free_id[row] = ids.setdefault(key, len(ids))
    table = table.assign(free=sampled, free_id=free_id, prior=None)
    table["lower"] = -np.inf
    table["upper"] = np.inf
    compiled = compile_problem(model, y, codes, table, quadrature)
    problem = compiled.problem

    n_sweeps = result.n_chains * result.n_draws
    eta = np.full((n_sweeps, len(ids)), np.nan)
    for family in problem.families:
        free_index = np.asarray(family.free_index)[0]  # the groups share the item parameters
        n_params = free_index.shape[1]
        for row, column in enumerate(np.asarray(family.columns)):
            draws = _item_draws(result, int(column), n_params, n_factors).reshape(n_sweeps, -1)
            used = free_index[row] >= 0
            eta[:, free_index[row][used]] = draws[:, used]
    latent_index = np.asarray(problem.latent.free_index)
    assert latent_index.shape == (n_groups, len(latent_param_names(n_factors)))
    latent = _latent_draws(result, n_groups, n_factors).reshape(n_sweeps, n_groups, -1)
    eta[:, latent_index.reshape(-1)] = latent.reshape(n_sweeps, -1)
    assert not np.isnan(eta).any()
    return problem, np.asarray(compiled.inverse), eta


def default_batch_size(problem: _core.CompiledProblem, n_sweeps: int) -> int:
    """Return the draws per batch that keep a batch within :data:`BATCH_BYTES` (at least 1)."""
    per_draw = (
        _BATCH_FACTOR
        * int(problem.y.shape[0])
        * int(problem.nodes.shape[0])
        * np.dtype(problem.nodes.dtype).itemsize
    )
    return int(np.clip(BATCH_BYTES // per_draw, 1, n_sweeps))


@partial(jax.jit, static_argnames="batch_size")
def _draws_loglik(problem: _core.CompiledProblem, eta: Array, *, batch_size: int) -> Array:
    """``(S, P)`` :func:`~flexpyirt._core.pattern_loglik` of each row of ``eta``, in batches.

    ``jax.lax.map`` evaluates ``batch_size`` rows at a time (a ``vmap`` within the batch), so the
    patterns x nodes arrays exist for one batch only (DESIGN.md §54.5).
    """

    def one_draw(parameters: Array) -> Array:
        return _core.pattern_loglik(problem, parameters)

    out: Array = jax.lax.map(one_draw, eta, batch_size=batch_size)
    return out


@full_precision
def person_loglik(
    result: GibbsResult,
    data: Any,
    *,
    group: Any = None,
    quadrature: Quadrature | None = None,
    batch_size: int | None = None,
) -> np.ndarray:
    """Return the ``(n_chains, n_draws, n_persons)`` matrix of :meth:`GibbsResult.person_loglik`."""
    if batch_size is not None and (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, (int, np.integer))
        or batch_size < 1
    ):
        raise SpecificationError(f"batch_size must be a positive integer; got {batch_size!r}")
    problem, inverse, eta = _compile(result, data, group, quadrature)
    n_sweeps = eta.shape[0]
    size = default_batch_size(problem, n_sweeps) if batch_size is None else int(batch_size)

    per_pattern = _draws_loglik(
        problem,
        jnp.asarray(eta, dtype=problem.nodes.dtype),
        batch_size=min(size, n_sweeps),
    )
    out: np.ndarray = np.asarray(per_pattern)[:, inverse]
    return out.reshape(result.n_chains, result.n_draws, -1)


_AVERAGED_FIELDS = ("a", "d", "g", "latent_sd", "group_mean", "group_sd", "factor_correlation")
"""Arrays of a :class:`GibbsResult` that enter the marginal likelihood, with axes (chain, draw)."""


def person_loglik_at_mean(
    result: GibbsResult,
    data: Any,
    *,
    group: Any = None,
    quadrature: Quadrature | None = None,
) -> np.ndarray:
    """Return the ``(n_persons,)`` vector of :meth:`GibbsResult.person_loglik_at_mean`."""
    if result.loadings is not None:
        raise SpecificationError(
            "person_loglik_at_mean() is not available for an exploratory model: the slopes of "
            "each draw are rotated and aligned draw by draw, so their mean is not a point of "
            "the posterior to plug in, and p_D and both DIC of dic() would be wrong. dic() without "
            "log_likelihood_at_mean gives the mean deviance and p_V; use waic() and psis_loo() "
            "to compare models."
        )
    averaged: dict[str, Any] = {
        name: np.mean(np.asarray(getattr(result, name)), axis=(0, 1), keepdims=True)
        for name in _AVERAGED_FIELDS
        if getattr(result, name) is not None
    }
    out: np.ndarray = person_loglik(
        replace(result, **averaged), data, group=group, quadrature=quadrature
    )[0, 0]
    return out
