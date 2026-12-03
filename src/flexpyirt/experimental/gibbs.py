r"""Bayesian probit 2PL by Gibbs sampling (experimental; DESIGN.md §43).

.. warning::
   Experimental: the API may change without a deprecation period. Calling
   :func:`gibbs_probit_2pl` emits :class:`~flexpyirt.experimental.ExperimentalWarning`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtri

from flexpyirt._precision import check_x64
from flexpyirt.errors import SpecificationError
from flexpyirt.experimental import _gibbs
from flexpyirt.experimental._warnings import ExperimentalWarning
from flexpyirt.experimental.diagnostics import ess_bulk, ess_tail, mcse_mean, rhat

__all__ = ["GibbsResult", "ProbitPriors", "gibbs_probit_2pl"]


@dataclass(frozen=True)
class ProbitPriors:
    r"""Priors of the probit 2PL Gibbs sampler (DESIGN.md §43.3).

    :math:`a_j\sim N(\mu_a,\sigma_a^2)` truncated to :math:`a_j>0` and
    :math:`d_j\sim N(\mu_d,\sigma_d^2)`, independent; :math:`\theta_i\sim N(0,1)` fixes the scale.

    Parameters
    ----------
    slope_mean, slope_sd : float
        :math:`\mu_a` and :math:`\sigma_a>0` of the slope prior before truncation.
    intercept_mean, intercept_sd : float
        :math:`\mu_d` and :math:`\sigma_d>0` of the intercept prior.
    """

    slope_mean: float = 1.0
    slope_sd: float = 1.0
    intercept_mean: float = 0.0
    intercept_sd: float = 2.0

    def __post_init__(self) -> None:
        """Validate the prior parameters."""
        for name in ("slope_mean", "slope_sd", "intercept_mean", "intercept_sd"):
            value = getattr(self, name)
            if not np.isfinite(value):
                raise SpecificationError(f"{name} must be finite; got {value!r}")
        for name in ("slope_sd", "intercept_sd"):
            if getattr(self, name) <= 0:
                raise SpecificationError(f"{name} must be positive; got {getattr(self, name)!r}")


@dataclass(frozen=True)
class GibbsResult:
    """Posterior draws of a probit 2PL Gibbs run.

    Attributes
    ----------
    item_names : tuple of str
        Item names (DataFrame columns, or ``item1``, ``item2``, ...).
    a, d : numpy.ndarray, shape (n_chains, n_draws, n_items)
        Draws of the slopes and intercepts.
    theta_mean, theta_sd : numpy.ndarray, shape (n_persons,)
        Posterior means and SDs of the person parameters, pooled over chains.
    theta : numpy.ndarray or None, shape (n_chains, n_draws, n_persons)
        Draws of the person parameters when ``store_theta=True``.
    scale_acceptance : numpy.ndarray, shape (n_chains,)
        Acceptance rate of the scale move per chain during sampling (0 when it is off).
    item_acceptance : numpy.ndarray, shape (n_chains,)
        Acceptance rate of the collapsed item step per chain, averaged over items (0 with
        ``item_step="augmented"`` or ``"asis"``).
    priors : ProbitPriors
        The priors used.
    settings : dict
        ``n_warmup``, ``n_draws``, ``thin``, ``item_step``, ``location_move``, ``scale_move``.
    """

    item_names: tuple[str, ...]
    a: NDArray[np.float64]
    d: NDArray[np.float64]
    theta_mean: NDArray[np.float64]
    theta_sd: NDArray[np.float64]
    theta: NDArray[np.float64] | None
    scale_acceptance: NDArray[np.float64]
    item_acceptance: NDArray[np.float64]
    priors: ProbitPriors
    settings: dict[str, object] = field(default_factory=dict)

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
            One row per (``parameter``, ``item``) with ``mean``, ``sd``, ``q2.5``, ``q50``,
            ``q97.5``, ``mcse_mean``, ``rhat`` (rank-normalized split), ``ess_bulk`` and
            ``ess_tail`` (Vehtari et al., 2021).
        """
        rows = []
        for parameter, draws in (("a", self.a), ("d", self.d)):
            for j, item in enumerate(self.item_names):
                x = draws[:, :, j]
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


def _initial_states(key: jax.Array, values: NDArray[np.float64], n_chains: int) -> _gibbs.State:
    """Dispersed starting values: probit intercepts from the proportions, slopes 1, persons 0."""
    with np.errstate(invalid="ignore"):
        p = np.nanmean(values, axis=0)
    p = np.clip(np.nan_to_num(p, nan=0.5), 0.02, 0.98)
    d0 = jnp.asarray(ndtri(p) * np.sqrt(2.0))
    n_persons, n_items = values.shape
    key_a, key_d = jax.random.split(key)
    a = jnp.exp(0.2 * jax.random.normal(key_a, (n_chains, n_items)))
    d = d0[None, :] + 0.5 * jax.random.normal(key_d, (n_chains, n_items))
    theta = jnp.zeros((n_chains, n_persons))
    return _gibbs.State(theta=theta, a=a, d=d)


def gibbs_probit_2pl(
    responses: ArrayLike | pd.DataFrame,
    *,
    key: jax.Array,
    n_chains: int = 4,
    n_warmup: int = 1000,
    n_draws: int = 1000,
    thin: int = 1,
    priors: ProbitPriors | None = None,
    item_step: Literal["collapsed", "augmented", "asis"] = "collapsed",
    location_move: bool = True,
    scale_move: bool = True,
    store_theta: bool = False,
) -> GibbsResult:
    r"""Draw from the posterior of a probit 2PL by data-augmentation Gibbs sampling.

    Model (Albert, 1992): :math:`P(y_{ij}=1\mid\theta_i)=\Phi(a_j\theta_i+d_j)` with the priors of
    :class:`ProbitPriors`. Each sweep draws :math:`Z_{ij}` from truncated normals, then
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
    priors : ProbitPriors, optional
        Priors; defaults to ``ProbitPriors()``.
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

    Returns
    -------
    GibbsResult
        Draws and a :meth:`~GibbsResult.summary` with :math:`\hat R` and ESS.

    Raises
    ------
    SpecificationError
        Responses other than 0, 1 or NaN; non-positive counts; the scale move with
        ``n_persons <= n_items``.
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
    check_x64()
    for name, value in (("n_chains", n_chains), ("n_draws", n_draws), ("thin", thin)):
        if not isinstance(value, int) or value < 1:
            raise SpecificationError(f"{name} must be a positive integer; got {value!r}")
    if item_step not in ("collapsed", "augmented", "asis"):
        raise SpecificationError(
            f"item_step must be 'collapsed', 'augmented' or 'asis'; got {item_step!r}"
        )
    if not isinstance(n_warmup, int) or n_warmup < 0:
        raise SpecificationError(f"n_warmup must be a non-negative integer; got {n_warmup!r}")
    priors = ProbitPriors() if priors is None else priors
    values, names = _prepare_responses(responses)
    n_persons, n_items = values.shape
    if scale_move and n_persons <= n_items:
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
    key_init, key_run = jax.random.split(key)
    inits = _initial_states(key_init, values, n_chains)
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
        ),
        store_theta=store_theta,
    )
    chain_means = np.asarray(out.theta_mean)
    m2 = np.asarray(out.theta_m2)
    grand = chain_means.mean(axis=0)
    total = n_chains * n_draws
    pooled_ss = m2.sum(axis=0) + n_draws * ((chain_means - grand) ** 2).sum(axis=0)
    theta_sd = np.sqrt(pooled_ss / max(total - 1, 1))
    return GibbsResult(
        item_names=names,
        a=np.asarray(out.a),
        d=np.asarray(out.d),
        theta_mean=grand,
        theta_sd=theta_sd,
        theta=None if out.theta is None else np.asarray(out.theta),
        scale_acceptance=np.asarray(out.acceptance[:, 0]),
        item_acceptance=np.asarray(out.acceptance[:, 1]),
        priors=priors,
        settings={
            "n_warmup": n_warmup,
            "n_draws": n_draws,
            "thin": thin,
            "item_step": item_step,
            "location_move": location_move,
            "scale_move": scale_move,
        },
    )
