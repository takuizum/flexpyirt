r"""Bayesian probit / logistic 2PL and logistic Rasch by Gibbs sampling (experimental; §43).

.. warning::
   Experimental: the API may change without a deprecation period. Calling
   :func:`gibbs_probit_2pl`, :func:`gibbs_logistic_2pl` or :func:`gibbs_logistic_rasch` emits
   :class:`~flexpyirt.experimental.ExperimentalWarning`.
"""

from __future__ import annotations

import warnings
from collections.abc import Hashable
from dataclasses import dataclass, field
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.special import logit, ndtri

from flexpyirt._precision import check_x64
from flexpyirt.errors import SpecificationError
from flexpyirt.experimental import _gibbs
from flexpyirt.experimental._warnings import ExperimentalWarning
from flexpyirt.experimental.diagnostics import ess_bulk, ess_tail, mcse_mean, rhat

__all__ = [
    "GibbsPriors",
    "GibbsResult",
    "gibbs_logistic_2pl",
    "gibbs_logistic_rasch",
    "gibbs_probit_2pl",
]


@dataclass(frozen=True)
class GibbsPriors:
    r"""Item priors of the 2PL Gibbs samplers (DESIGN.md §43.3).

    :math:`a_j\sim N(\mu_a,\sigma_a^2)` truncated to :math:`a_j>0` and
    :math:`d_j\sim N(\mu_d,\sigma_d^2)`, independent; :math:`\theta_i\sim N(0,1)` fixes the scale.
    For :func:`gibbs_logistic_rasch` the slope prior is the prior of the latent SD :math:`\tau`
    (truncated to :math:`\tau>0`; DESIGN.md §43.11). With several groups (``group=``; DESIGN.md
    §43.13) the reference group is :math:`N(0,1)` and each focal group's mean and SD have the
    priors :math:`\mu_g\sim N(m_\mu,s_\mu^2)` and :math:`\sigma_g\sim N(m_\sigma,s_\sigma^2)`
    truncated to :math:`\sigma_g>0` (a half-normal-type prior on an SD; Gelman, 2006).

    Parameters
    ----------
    slope_mean, slope_sd : float
        :math:`\mu_a` and :math:`\sigma_a>0` of the slope prior before truncation.
    intercept_mean, intercept_sd : float
        :math:`\mu_d` and :math:`\sigma_d>0` of the intercept prior.
    group_mean_mean, group_mean_sd : float
        :math:`m_\mu` and :math:`s_\mu>0` of the prior of the focal groups' means.
    group_sd_mean, group_sd_sd : float
        :math:`m_\sigma` and :math:`s_\sigma>0` of the prior of the focal groups' SDs before
        truncation.
    """

    slope_mean: float = 1.0
    slope_sd: float = 1.0
    intercept_mean: float = 0.0
    intercept_sd: float = 2.0
    group_mean_mean: float = 0.0
    group_mean_sd: float = 2.0
    group_sd_mean: float = 1.0
    group_sd_sd: float = 1.0

    def __post_init__(self) -> None:
        """Validate the prior parameters."""
        for name in (
            "slope_mean",
            "slope_sd",
            "intercept_mean",
            "intercept_sd",
            "group_mean_mean",
            "group_mean_sd",
            "group_sd_mean",
            "group_sd_sd",
        ):
            value = getattr(self, name)
            if not np.isfinite(value):
                raise SpecificationError(f"{name} must be finite; got {value!r}")
        for name in ("slope_sd", "intercept_sd", "group_mean_sd", "group_sd_sd"):
            if getattr(self, name) <= 0:
                raise SpecificationError(f"{name} must be positive; got {getattr(self, name)!r}")


@dataclass(frozen=True)
class GibbsResult:
    r"""Posterior draws of a 2PL or Rasch Gibbs run.

    Attributes
    ----------
    item_names : tuple of str
        Item names (DataFrame columns, or ``item1``, ``item2``, ...).
    a, d : numpy.ndarray, shape (n_chains, n_draws, n_items)
        Draws of the slopes and intercepts (for the Rasch model the slopes are fixed at 1).
    theta_mean, theta_sd : numpy.ndarray, shape (n_persons,)
        Posterior means and SDs of the person parameters, pooled over chains.
    theta : numpy.ndarray or None, shape (n_chains, n_draws, n_persons)
        Draws of the person parameters when ``store_theta=True``.
    scale_acceptance : numpy.ndarray, shape (n_chains,)
        Acceptance rate of the scale move per chain during sampling (0 when it is off).
    item_acceptance : numpy.ndarray, shape (n_chains,)
        Acceptance rate of the collapsed item step per chain, averaged over items (0 with
        ``item_step="augmented"`` or ``"asis"``).
    priors : GibbsPriors
        The priors used.
    settings : dict
        ``model`` (``"2pl"`` or ``"rasch"``), ``link`` (``"probit"`` or ``"logit"``),
        ``n_warmup``, ``n_draws``, ``thin``, ``item_step``, ``location_move``, ``scale_move``.
    latent_sd : numpy.ndarray or None, shape (n_chains, n_draws)
        Draws of the latent SD :math:`\tau` of the Rasch model; ``None`` for the 2PL.
    group_names : tuple or None
        Group labels with several groups, the reference group first; ``None`` with one group.
    group_mean, group_sd : numpy.ndarray or None, shape (n_chains, n_draws, n_groups)
        Draws of the groups' latent means and SDs (the reference group's column is fixed at 0
        and 1); ``None`` with one group.
    group_sd_acceptance : numpy.ndarray or None, shape (n_chains,)
        Acceptance rate of the groups' SD step per chain, averaged over the focal groups.
    """

    item_names: tuple[str, ...]
    a: NDArray[np.float64]
    d: NDArray[np.float64]
    theta_mean: NDArray[np.float64]
    theta_sd: NDArray[np.float64]
    theta: NDArray[np.float64] | None
    scale_acceptance: NDArray[np.float64]
    item_acceptance: NDArray[np.float64]
    priors: GibbsPriors
    settings: dict[str, object] = field(default_factory=dict)
    latent_sd: NDArray[np.float64] | None = None
    group_names: tuple[Hashable, ...] | None = None
    group_mean: NDArray[np.float64] | None = None
    group_sd: NDArray[np.float64] | None = None
    group_sd_acceptance: NDArray[np.float64] | None = None

    @property
    def n_chains(self) -> int:
        """Number of chains."""
        return int(self.a.shape[0])

    @property
    def n_draws(self) -> int:
        """Number of kept draws per chain."""
        return int(self.a.shape[1])

    def summary(self) -> pd.DataFrame:
        """Posterior summary of the item parameters.

        Returns
        -------
        pandas.DataFrame
            One row per (``parameter``, ``item``): ``a`` and ``d`` per item for the 2PL; ``d`` per
            item and ``("latent_sd", "theta")`` for the Rasch model; with several groups also
            ``("group_mean", g)`` and ``("group_sd", g)`` for each focal group ``g`` (the second
            level holds the group label as a string). Columns ``mean``, ``sd``,
            ``q2.5``, ``q50``, ``q97.5``, ``mcse_mean``, ``rhat`` (rank-normalized split),
            ``ess_bulk`` and ``ess_tail`` (Vehtari et al., 2021).
        """
        entries: list[tuple[str, str, NDArray[np.float64]]] = []
        if self.latent_sd is None:
            entries += [("a", item, self.a[:, :, j]) for j, item in enumerate(self.item_names)]
        entries += [("d", item, self.d[:, :, j]) for j, item in enumerate(self.item_names)]
        if self.latent_sd is not None:
            entries.append(("latent_sd", "theta", self.latent_sd))
        if self.group_names is not None:
            assert self.group_mean is not None and self.group_sd is not None
            for label, draws in (("group_mean", self.group_mean), ("group_sd", self.group_sd)):
                entries += [
                    (label, str(name), draws[:, :, g])
                    for g, name in enumerate(self.group_names)
                    if g > 0
                ]
        rows = []
        for parameter, item, x in entries:
            q = np.quantile(x, [0.025, 0.5, 0.975])
            rows.append(
                {
                    "parameter": parameter,
                    "item": item,
                    "mean": float(x.mean()),
                    "sd": float(x.std(ddof=1)),
                    "q2.5": float(q[0]),
                    "q50": float(q[1]),
                    "q97.5": float(q[2]),
                    "mcse_mean": mcse_mean(x),
                    "rhat": rhat(x),
                    "ess_bulk": ess_bulk(x),
                    "ess_tail": ess_tail(x),
                }
            )
        return pd.DataFrame(rows).set_index(["parameter", "item"])


def _prepare_responses(
    responses: ArrayLike | pd.DataFrame,
) -> tuple[NDArray[np.float64], tuple[str, ...]]:
    if isinstance(responses, pd.DataFrame):
        names = tuple(str(c) for c in responses.columns)
        values = responses.to_numpy(dtype=np.float64, na_value=np.nan)
    else:
        values = np.asarray(responses, dtype=np.float64)
        names = tuple(f"item{j + 1}" for j in range(values.shape[1] if values.ndim == 2 else 0))
    if values.ndim != 2:
        raise SpecificationError(
            f"responses must be a 2-D (persons x items) array; got {values.ndim}-D"
        )
    observed = values[~np.isnan(values)]
    if not np.all((observed == 0.0) | (observed == 1.0)):
        raise SpecificationError("responses must be 0, 1 or missing (NaN)")
    return values, names


def _prepare_groups(
    group: ArrayLike | pd.Series, n_persons: int, reference_group: Hashable | None
) -> tuple[NDArray[np.int32], tuple[Hashable, ...]]:
    """Map group labels to indices with the reference group at 0 (others by first appearance)."""
    labels = group.to_numpy() if isinstance(group, pd.Series) else np.asarray(group)
    if labels.ndim != 1 or labels.shape[0] != n_persons:
        raise SpecificationError(
            f"group must have one label per person ({n_persons}); got shape {labels.shape}"
        )
    if pd.isna(labels).any():
        raise SpecificationError("group must not contain missing labels")
    names = list(pd.unique(labels))
    if reference_group is not None:
        if reference_group not in names:
            raise SpecificationError(f"reference_group {reference_group!r} is not in group")
        names.remove(reference_group)
        names.insert(0, reference_group)
    if len(names) < 2:
        raise SpecificationError("group must have at least two labels; omit it for one group")
    index = {name: g for g, name in enumerate(names)}
    codes = np.fromiter((index[x] for x in labels), dtype=np.int32, count=n_persons)
    sizes = np.bincount(codes, minlength=len(names))
    if np.any(sizes[1:] < 2):
        small = [names[g] for g in range(1, len(names)) if sizes[g] < 2]
        raise SpecificationError(f"each focal group needs at least two persons; got {small!r}")
    return codes, tuple(names)


def _initial_states(
    key: jax.Array,
    values: NDArray[np.float64],
    n_chains: int,
    logistic: bool,
    common_slope: bool = False,
    n_groups: int = 1,
) -> _gibbs.State:
    r"""Dispersed starting values: intercepts from the proportions, slopes 1, persons 0.

    With ``common_slope`` each chain starts with one slope shared by all items. With several
    groups the focal groups' means start near 0 and their SDs near 1 (jittered per chain, from a
    ``fold_in`` of the key so the one-group starting values are unchanged).

    With :math:`a=1` and :math:`\theta\sim N(0,1)`, :math:`P=\Phi(d/\sqrt2)` for the probit and
    approximately :math:`\sigma(d/\sqrt{1+\pi/8})` for the logit.
    """
    with np.errstate(invalid="ignore"):
        p = np.nanmean(values, axis=0)
    p = np.clip(np.nan_to_num(p, nan=0.5), 0.02, 0.98)
    d0 = jnp.asarray(logit(p) * np.sqrt(1.0 + np.pi / 8.0) if logistic else ndtri(p) * np.sqrt(2.0))
    n_persons, n_items = values.shape
    key_a, key_d = jax.random.split(key)
    a = jnp.exp(0.2 * jax.random.normal(key_a, (n_chains, 1 if common_slope else n_items)))
    a = jnp.broadcast_to(a, (n_chains, n_items))
    d = d0[None, :] + 0.5 * jax.random.normal(key_d, (n_chains, n_items))
    theta = jnp.zeros((n_chains, n_persons))
    if n_groups == 1:
        return _gibbs.State(theta=theta, a=a, d=d)
    key_m, key_s = jax.random.split(jax.random.fold_in(key, 1))
    focal = jnp.arange(n_groups) > 0
    group_mean = jnp.where(focal, 0.3 * jax.random.normal(key_m, (n_chains, n_groups)), 0.0)
    group_sd = jnp.where(focal, jnp.exp(0.2 * jax.random.normal(key_s, (n_chains, n_groups))), 1.0)
    return _gibbs.State(theta=theta, a=a, d=d, group_mean=group_mean, group_sd=group_sd)


def gibbs_probit_2pl(
    responses: ArrayLike | pd.DataFrame,
    *,
    key: jax.Array,
    n_chains: int = 4,
    n_warmup: int = 1000,
    n_draws: int = 1000,
    thin: int = 1,
    priors: GibbsPriors | None = None,
    item_step: Literal["collapsed", "augmented", "asis"] = "collapsed",
    location_move: bool = True,
    scale_move: bool = True,
    store_theta: bool = False,
    group: ArrayLike | pd.Series | None = None,
    reference_group: Hashable | None = None,
) -> GibbsResult:
    r"""Draw from the posterior of a probit 2PL by data-augmentation Gibbs sampling.

    Model (Albert, 1992): :math:`P(y_{ij}=1\mid\theta_i)=\Phi(a_j\theta_i+d_j)` with the priors of
    :class:`GibbsPriors`. Each sweep draws :math:`Z_{ij}` from truncated normals, then
    :math:`\theta_i`, then the item pairs :math:`(a_j,d_j)`, then (by default) the location and
    scale group moves of Liu & Sabatti (2000), which keep every :math:`a_j\theta_i+d_j` and move
    along the ridge that makes the plain sweep slow (DESIGN.md §43.4–43.5). Missing responses (NaN)
    are skipped.

    Parameters
    ----------
    responses : array_like or pandas.DataFrame, shape (n_persons, n_items)
        0/1 responses; NaN for missing.
    key : jax.Array
        PRNG key; the run is a deterministic function of the data, the settings and the key.
    n_chains : int
        Number of independent chains (run in parallel with ``vmap``).
    n_warmup : int
        Sweeps discarded at the start of each chain.
    n_draws : int
        Draws kept per chain.
    thin : int
        Sweeps per kept draw.
    priors : GibbsPriors, optional
        Item priors; defaults to ``GibbsPriors()``.
    item_step : {"collapsed", "augmented", "asis"}
        ``"collapsed"`` (default) draws each :math:`(a_j,d_j)` from :math:`p(a_j,d_j\mid\theta,y)`
        with :math:`Z` integrated out, by an independence Metropolis step with a Laplace proposal
        (partially collapsed Gibbs; van Dyk & Park, 2008). ``"augmented"`` draws them exactly from
        the truncated bivariate normal given :math:`Z` (Albert, 1992), which mixes slowly for items
        with large slopes. ``"asis"`` follows that draw by one given the ancillary augmentation
        :math:`\varepsilon=Z-a\theta-d` (interweaving; Yu & Meng, 2011) (DESIGN.md §43.5).
    location_move, scale_move : bool
        Whether to add the location and scale group moves after each sweep. The scale move needs
        more persons than items.
    store_theta : bool
        Keep every draw of the person parameters (memory ``n_chains * n_draws * n_persons``);
        otherwise only their posterior means and SDs.
    group : array_like or pandas.Series, optional, shape (n_persons,)
        Group label of each person for a multiple-group model, as in ``fit(..., group=)``:
        :math:`\theta_i\sim N(\mu_g,\sigma_g^2)` with the reference group at :math:`N(0,1)` and
        the focal groups' means and SDs drawn with the priors of :class:`GibbsPriors`; the group
        moves carry them along (DESIGN.md §43.13). At least two labels, two persons per focal
        group.
    reference_group : hashable, optional
        Label of the reference group; defaults to the first label in order of appearance.

    Returns
    -------
    GibbsResult
        Draws and a :meth:`~GibbsResult.summary` with :math:`\hat R` and ESS.

    Raises
    ------
    SpecificationError
        Responses other than 0, 1 or NaN; non-positive counts; the scale move with
        ``n_persons <= n_items`` (with groups: reference persons plus twice the focal groups not
        above ``n_items``); groups of the wrong length, with missing labels, with one label, or
        with a focal group of one person; an unknown ``reference_group``.
    PrecisionError
        64-bit floating point is not enabled in JAX.

    Warns
    -----
    ExperimentalWarning
        Always: this function is experimental.
    """
    warnings.warn(
        "gibbs_probit_2pl is experimental; its API may change without notice",
        ExperimentalWarning,
        stacklevel=2,
    )
    if item_step not in ("collapsed", "augmented", "asis"):
        raise SpecificationError(
            f"item_step must be 'collapsed', 'augmented' or 'asis'; got {item_step!r}"
        )
    return _run(
        responses,
        logistic=False,
        key=key,
        n_chains=n_chains,
        n_warmup=n_warmup,
        n_draws=n_draws,
        thin=thin,
        priors=priors,
        item_step=item_step,
        location_move=location_move,
        scale_move=scale_move,
        store_theta=store_theta,
        group=group,
        reference_group=reference_group,
    )


def gibbs_logistic_2pl(
    responses: ArrayLike | pd.DataFrame,
    *,
    key: jax.Array,
    n_chains: int = 4,
    n_warmup: int = 1000,
    n_draws: int = 1000,
    thin: int = 1,
    priors: GibbsPriors | None = None,
    item_step: Literal["collapsed", "augmented"] = "collapsed",
    location_move: bool = True,
    scale_move: bool = True,
    store_theta: bool = False,
    group: ArrayLike | pd.Series | None = None,
    reference_group: Hashable | None = None,
) -> GibbsResult:
    r"""Draw from the posterior of a logistic 2PL by Pólya–Gamma Gibbs sampling.

    Model: :math:`P(y_{ij}=1\mid\theta_i)=1/(1+e^{-(a_j\theta_i+d_j)})`, the slope–intercept 2PL of
    :class:`~flexpyirt.TwoPL` (no 1.702 scaling), with the priors of :class:`GibbsPriors`. Each
    sweep draws :math:`\omega_{ij}\sim\mathrm{PG}(1,a_j\theta_i+d_j)` (Polson, Scott & Windle,
    2013; exact draws by Devroye's method), given which the likelihood is Gaussian in the linear
    predictor; then :math:`\theta_i` from its normal conditional, then the item pairs, then (by
    default) the location and scale group moves (DESIGN.md §43.2, §43.5). Missing responses (NaN)
    are skipped.

    Parameters
    ----------
    responses : array_like or pandas.DataFrame, shape (n_persons, n_items)
        0/1 responses; NaN for missing.
    key : jax.Array
        PRNG key; the run is a deterministic function of the data, the settings and the key.
    n_chains : int
        Number of independent chains (run in parallel with ``vmap``).
    n_warmup : int
        Sweeps discarded at the start of each chain.
    n_draws : int
        Draws kept per chain.
    thin : int
        Sweeps per kept draw.
    priors : GibbsPriors, optional
        Item priors; defaults to ``GibbsPriors()``.
    item_step : {"collapsed", "augmented"}
        ``"collapsed"`` (default) draws each :math:`(a_j,d_j)` from :math:`p(a_j,d_j\mid\theta,y)`
        with :math:`\omega` integrated out, by an independence Metropolis step with a Laplace
        proposal (van Dyk & Park, 2008). ``"augmented"`` draws them exactly from the truncated
        bivariate normal given :math:`\omega`, which mixes slowly for items with large slopes.
    location_move, scale_move : bool
        Whether to add the location and scale group moves after each sweep. The scale move needs
        more persons than items.
    store_theta : bool
        Keep every draw of the person parameters; otherwise only their posterior means and SDs.
    group : array_like or pandas.Series, optional, shape (n_persons,)
        Group label of each person for a multiple-group model, as in ``fit(..., group=)``:
        :math:`\theta_i\sim N(\mu_g,\sigma_g^2)` with the reference group at :math:`N(0,1)` and
        the focal groups' means and SDs drawn with the priors of :class:`GibbsPriors`; the group
        moves carry them along (DESIGN.md §43.13). At least two labels, two persons per focal
        group.
    reference_group : hashable, optional
        Label of the reference group; defaults to the first label in order of appearance.

    Returns
    -------
    GibbsResult
        Draws and a :meth:`~GibbsResult.summary` with :math:`\hat R` and ESS.

    Raises
    ------
    SpecificationError
        Responses other than 0, 1 or NaN; non-positive counts; the scale move with
        ``n_persons <= n_items`` (with groups: reference persons plus twice the focal groups not
        above ``n_items``); groups of the wrong length, with missing labels, with one label, or
        with a focal group of one person; an unknown ``reference_group``.
    PrecisionError
        64-bit floating point is not enabled in JAX.

    Warns
    -----
    ExperimentalWarning
        Always: this function is experimental.
    """
    warnings.warn(
        "gibbs_logistic_2pl is experimental; its API may change without notice",
        ExperimentalWarning,
        stacklevel=2,
    )
    if item_step not in ("collapsed", "augmented"):
        raise SpecificationError(f"item_step must be 'collapsed' or 'augmented'; got {item_step!r}")
    return _run(
        responses,
        logistic=True,
        key=key,
        n_chains=n_chains,
        n_warmup=n_warmup,
        n_draws=n_draws,
        thin=thin,
        priors=priors,
        item_step=item_step,
        location_move=location_move,
        scale_move=scale_move,
        store_theta=store_theta,
        group=group,
        reference_group=reference_group,
    )


def gibbs_logistic_rasch(
    responses: ArrayLike | pd.DataFrame,
    *,
    key: jax.Array,
    n_chains: int = 4,
    n_warmup: int = 1000,
    n_draws: int = 1000,
    thin: int = 1,
    priors: GibbsPriors | None = None,
    item_step: Literal["collapsed", "augmented"] = "collapsed",
    location_move: bool = True,
    scale_move: bool = True,
    store_theta: bool = False,
) -> GibbsResult:
    r"""Draw from the posterior of a logistic Rasch model by Pólya–Gamma Gibbs sampling.

    Model: :math:`P(y_{ij}=1\mid\theta_i)=1/(1+e^{-(\theta_i+d_j)})` with
    :math:`\theta_i\sim N(0,\tau^2)`, the model of :class:`~flexpyirt.Rasch` (slopes fixed at 1,
    latent SD :math:`\tau` free, mean 0). Priors: :math:`\tau\sim N(\mu_a,\sigma_a^2)` truncated
    to :math:`\tau>0` (the slope prior of :class:`GibbsPriors`, a half-normal-type prior on an SD;
    Gelman, 2006) and :math:`d_j\sim N(\mu_d,\sigma_d^2)`.

    The sampler uses the non-centered parameterization :math:`\theta_i=\tau z_i`,
    :math:`z_i\sim N(0,1)`, under which the model is a 2PL whose slopes all equal :math:`\tau`
    (Papaspiliopoulos, Roberts & Sköld, 2007): the Pólya–Gamma sweep of
    :func:`gibbs_logistic_2pl` with one common slope (Polson, Scott & Windle, 2013), followed by the
    location and scale group moves (Liu & Sabatti, 2000). Along the scale move :math:`\theta=\tau z`
    is fixed, so it draws :math:`\tau` given :math:`\theta` while the item block draws it given
    :math:`z`. Every draw is reported in the Rasch parameterization: :math:`\tau`,
    :math:`\theta_i=\tau z_i` and :math:`d_j` (DESIGN.md §43.11). Missing responses (NaN) are
    skipped.

    Parameters
    ----------
    responses : array_like or pandas.DataFrame, shape (n_persons, n_items)
        0/1 responses; NaN for missing.
    key : jax.Array
        PRNG key; the run is a deterministic function of the data, the settings and the key.
    n_chains : int
        Number of independent chains (run in parallel with ``vmap``).
    n_warmup : int
        Sweeps discarded at the start of each chain.
    n_draws : int
        Draws kept per chain.
    thin : int
        Sweeps per kept draw.
    priors : GibbsPriors, optional
        ``slope_mean`` and ``slope_sd`` give the prior of :math:`\tau`, ``intercept_mean`` and
        ``intercept_sd`` that of :math:`d_j`; defaults to ``GibbsPriors()``.
    item_step : {"collapsed", "augmented"}
        ``"collapsed"`` (default) draws each :math:`d_j` and then :math:`\tau` with :math:`\omega`
        integrated out, by independence Metropolis steps with Laplace proposals (van Dyk & Park,
        2008). ``"augmented"`` draws :math:`(\tau,d_1,\dots,d_J)` exactly from its normal
        conditional given :math:`\omega` (truncated to :math:`\tau>0`).
    location_move, scale_move : bool
        Whether to add the location and scale group moves after each sweep. The scale move needs at
        least two persons.
    store_theta : bool
        Keep every draw of the person parameters :math:`\theta_i=\tau z_i`; otherwise only their
        posterior means and SDs.

    Returns
    -------
    GibbsResult
        Draws with ``latent_sd`` (:math:`\tau`), ``d``, ``a`` fixed at 1, and a
        :meth:`~GibbsResult.summary` with :math:`\hat R` and ESS; ``settings["model"]`` is
        ``"rasch"``.

    Raises
    ------
    SpecificationError
        Responses other than 0, 1 or NaN; non-positive counts; the scale move with one person.
    PrecisionError
        64-bit floating point is not enabled in JAX.

    Warns
    -----
    ExperimentalWarning
        Always: this function is experimental.
    """
    warnings.warn(
        "gibbs_logistic_rasch is experimental; its API may change without notice",
        ExperimentalWarning,
        stacklevel=2,
    )
    if item_step not in ("collapsed", "augmented"):
        raise SpecificationError(f"item_step must be 'collapsed' or 'augmented'; got {item_step!r}")
    return _run(
        responses,
        logistic=True,
        common_slope=True,
        key=key,
        n_chains=n_chains,
        n_warmup=n_warmup,
        n_draws=n_draws,
        thin=thin,
        priors=priors,
        item_step=item_step,
        location_move=location_move,
        scale_move=scale_move,
        store_theta=store_theta,
    )


def _run(
    responses: ArrayLike | pd.DataFrame,
    *,
    logistic: bool,
    common_slope: bool = False,
    key: jax.Array,
    n_chains: int,
    n_warmup: int,
    n_draws: int,
    thin: int,
    priors: GibbsPriors | None,
    item_step: str,
    location_move: bool,
    scale_move: bool,
    store_theta: bool,
    group: ArrayLike | pd.Series | None = None,
    reference_group: Hashable | None = None,
) -> GibbsResult:
    check_x64()
    for name, value in (("n_chains", n_chains), ("n_draws", n_draws), ("thin", thin)):
        if not isinstance(value, int) or value < 1:
            raise SpecificationError(f"{name} must be a positive integer; got {value!r}")
    if not isinstance(n_warmup, int) or n_warmup < 0:
        raise SpecificationError(f"n_warmup must be a non-negative integer; got {n_warmup!r}")
    priors = GibbsPriors() if priors is None else priors
    values, names = _prepare_responses(responses)
    n_persons, n_items = values.shape
    codes: NDArray[np.int32] | None = None
    group_names: tuple[Hashable, ...] | None = None
    if group is None:
        if reference_group is not None:
            raise SpecificationError("reference_group needs group")
    else:
        if common_slope:
            raise SpecificationError("several groups are not available for the Rasch sampler")
        codes, group_names = _prepare_groups(group, n_persons, reference_group)
    if codes is not None and group_names is not None:
        n_reference = int(np.sum(codes == 0))
        if scale_move and n_reference + 2 * (len(group_names) - 1) <= n_items:
            raise SpecificationError(
                "the scale move needs more reference-group persons plus twice the focal groups "
                f"than items; got {n_reference} reference persons, {len(group_names) - 1} focal "
                f"groups and {n_items} items (pass scale_move=False)"
            )
    elif common_slope:
        if scale_move and n_persons < 2:
            raise SpecificationError(
                f"the scale move needs at least two persons; got {n_persons} "
                "(pass scale_move=False)"
            )
    elif scale_move and n_persons <= n_items:
        raise SpecificationError(
            f"the scale move needs more persons than items; got {n_persons} persons and "
            f"{n_items} items (pass scale_move=False)"
        )
    mask = ~np.isnan(values)
    data = _gibbs.Data(
        y=jnp.asarray(np.where(mask, values, 0.0)), mask=jnp.asarray(mask.astype(np.float64))
    )
    prior = _gibbs.Prior(
        slope_mean=jnp.asarray(priors.slope_mean, dtype=jnp.float64),
        slope_sd=jnp.asarray(priors.slope_sd, dtype=jnp.float64),
        intercept_mean=jnp.asarray(priors.intercept_mean, dtype=jnp.float64),
        intercept_sd=jnp.asarray(priors.intercept_sd, dtype=jnp.float64),
    )
    n_groups = 1
    if codes is not None and group_names is not None:
        n_groups = len(group_names)
        data = data._replace(
            group=jnp.asarray(codes),
            group_size=jnp.asarray(np.bincount(codes, minlength=n_groups), dtype=jnp.float64),
        )
        prior = prior._replace(
            group_mean_mean=jnp.asarray(priors.group_mean_mean, dtype=jnp.float64),
            group_mean_sd=jnp.asarray(priors.group_mean_sd, dtype=jnp.float64),
            group_sd_mean=jnp.asarray(priors.group_sd_mean, dtype=jnp.float64),
            group_sd_sd=jnp.asarray(priors.group_sd_sd, dtype=jnp.float64),
        )
    key_init, key_run = jax.random.split(key)
    inits = _initial_states(key_init, values, n_chains, logistic, common_slope, n_groups)
    out = _gibbs.run_chains(
        jax.random.split(key_run, n_chains),
        inits,
        data,
        prior,
        n_warmup=n_warmup,
        n_draws=n_draws,
        thin=thin,
        moves=_gibbs.Moves(
            location=location_move,
            scale=scale_move,
            collapsed_items=item_step == "collapsed",
            interweave=item_step == "asis",
            logistic=logistic,
            common_slope=common_slope,
        ),
        store_theta=store_theta,
    )
    chain_means = np.asarray(out.theta_mean)
    m2 = np.asarray(out.theta_m2)
    grand = chain_means.mean(axis=0)
    total = n_chains * n_draws
    pooled_ss = m2.sum(axis=0) + n_draws * ((chain_means - grand) ** 2).sum(axis=0)
    theta_sd = np.sqrt(pooled_ss / max(total - 1, 1))
    a_draws = np.asarray(out.a)
    if common_slope:
        # Rasch parameterization (§43.11): tau is the common slope, the slopes are fixed at 1.
        latent_sd: NDArray[np.float64] | None = a_draws[:, :, 0].copy()
        a_draws = np.ones_like(a_draws)
    else:
        latent_sd = None
    return GibbsResult(
        item_names=names,
        a=a_draws,
        d=np.asarray(out.d),
        theta_mean=grand,
        theta_sd=theta_sd,
        theta=None if out.theta is None else np.asarray(out.theta),
        scale_acceptance=np.asarray(out.acceptance[:, 0]),
        item_acceptance=np.asarray(out.acceptance[:, 1]),
        priors=priors,
        latent_sd=latent_sd,
        group_names=group_names,
        group_mean=None if out.group_mean is None else np.asarray(out.group_mean),
        group_sd=None if out.group_sd is None else np.asarray(out.group_sd),
        group_sd_acceptance=None if group_names is None else np.asarray(out.acceptance[:, 2]),
        settings={
            "model": "rasch" if common_slope else "2pl",
            "link": "logit" if logistic else "probit",
            "n_warmup": n_warmup,
            "n_draws": n_draws,
            "thin": thin,
            "item_step": item_step,
            "location_move": location_move,
            "scale_move": scale_move,
            "n_groups": n_groups,
        },
    )
