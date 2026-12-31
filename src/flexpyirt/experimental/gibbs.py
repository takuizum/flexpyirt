r"""Bayesian 2PL, 3PL, Rasch and graded models by Gibbs sampling (experimental; DESIGN.md §43).

The 2PL, graded and 3PL samplers also take a confirmatory pattern of several factors
(``factors=``; DESIGN.md §43.16, §43.18).

.. warning::
   Experimental: the API may change without a deprecation period. Calling
   :func:`gibbs_probit_2pl`, :func:`gibbs_logistic_2pl`, :func:`gibbs_logistic_rasch`,
   :func:`gibbs_probit_graded`, :func:`gibbs_probit_3pl` or :func:`gibbs_logistic_3pl` emits
   :class:`~flexpyirt.experimental.ExperimentalWarning`.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.special import logit, ndtri

from flexpyirt._names import encode_labels, label_array, names_of
from flexpyirt._precision import check_precision, full_precision
from flexpyirt._progress import check_progress, gibbs_reporter, gibbs_sweep, progress_line
from flexpyirt._values import to_float_array
from flexpyirt._warnings import warn_user
from flexpyirt.errors import ConvergenceWarning, IdentificationError, SpecificationError
from flexpyirt.experimental import (
    _arviz,
    _gibbs,
    _gibbs_exploratory,
    _gibbs_hierarchical,
    _gibbs_hmc,
    _gibbs_joint_hmc,
    _loglik,
)
from flexpyirt.experimental._warnings import ExperimentalWarning
from flexpyirt.experimental.diagnostics import ess_bulk, ess_tail, mcse_mean, rhat
from flexpyirt.quadrature import Quadrature
from flexpyirt.rotation import RotationMethod, rotate

_ROTATIONS = (
    "varimax",
    "quartimax",
    "oblimin",
    "quartimin",
    "geomin",
    "promax",
    "target",
    "none",
)

__all__ = [
    "GibbsPriors",
    "GibbsResult",
    "gibbs_logistic_2pl",
    "gibbs_logistic_3pl",
    "gibbs_logistic_rasch",
    "gibbs_probit_2pl",
    "gibbs_probit_3pl",
    "gibbs_probit_graded",
]

_HMC_MIN_WARMUP = 20
"""Fewest warm-up sweeps for ``item_step="hmc"``, which adapts during warm-up (DESIGN.md §43.5)."""


@dataclass(frozen=True)
class GibbsPriors:
    r"""Item priors of the 2PL Gibbs samplers (DESIGN.md §43.3).

    :math:`a_j\sim N(\mu_a,\sigma_a^2)` truncated to :math:`a_j>0` and
    :math:`d_j\sim N(\mu_d,\sigma_d^2)`, independent; :math:`\theta_i\sim N(0,1)` fixes the scale.
    For :func:`gibbs_logistic_rasch` the slope prior is the prior of the latent SD :math:`\tau`
    (truncated to :math:`\tau>0`; DESIGN.md §43.11). With several groups (``group=``; DESIGN.md
    §43.13) the reference group is :math:`N(0,1)` and each focal group's mean and SD have the
    priors :math:`\mu_g\sim N(m_\mu,s_\mu^2)` and :math:`\sigma_g\sim N(m_\sigma,s_\sigma^2)`
    truncated to :math:`\sigma_g>0` (a half-normal-type prior on an SD; Gelman, 2006). For
    :func:`gibbs_logistic_rasch` with groups (DESIGN.md §43.21) the same priors are on the
    :math:`z` scale, relative to the reference group's SD :math:`\tau`: on the standardized mean
    difference :math:`\mu_g/\tau` and the SD ratio :math:`\sigma_g/\tau`. For
    :func:`gibbs_probit_graded` the intercept prior is that of each threshold, the thresholds of an
    item restricted to be ordered (DESIGN.md §43.14). For the 3PL samplers the lower asymptotes
    have :math:`g_j\sim\mathrm{Beta}(\alpha_g,\beta_g)` on the natural scale (as
    :class:`~flexpyirt.priors.BetaPrior`; DESIGN.md §43.15). With several correlated factors
    (``factors=``; DESIGN.md §43.16) the factor correlation matrix has the LKJ prior
    :math:`p(\boldsymbol\Phi)\propto|\boldsymbol\Phi|^{\eta-1}` (Lewandowski, Kurowicka & Joe,
    2009) and each free slope the slope prior.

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
    guessing_alpha, guessing_beta : float
        Shapes :math:`\alpha_g,\beta_g>0` of the Beta prior of the 3PL's lower asymptotes; the
        default :math:`\mathrm{Beta}(5,17)` has mean 0.23 and a central 95% interval of about
        :math:`(0.08,0.43)`.
    correlation_concentration : float
        :math:`\eta>0` of the LKJ prior of the factor correlation matrix; 1 is uniform over
        correlation matrices.
    coefficient_sd : float
        With ``item_covariates=`` (DESIGN.md §49): the SD :math:`\tau^{-1/2}` of the normal prior
        of every coefficient, :math:`\operatorname{vec}\mathbf B\sim N(\mathbf 0,\tau^{-1}
        \mathbf I)`.
    covariance_df : float
        :math:`\nu_0>1` of the inverse-Wishart prior of the item covariance
        :math:`\boldsymbol\Sigma` of :math:`(\log a_j,b_j)`.
    covariance_scale_log_slope, covariance_scale_difficulty : float
        The diagonal of the inverse-Wishart scale :math:`\boldsymbol\Psi_0`; with the default
        :math:`\nu_0=4` the prior mean of :math:`\boldsymbol\Sigma` is
        :math:`\boldsymbol\Psi_0/(\nu_0-3)=\operatorname{diag}(0.5^2,1^2)`.
    """

    slope_mean: float = 1.0
    slope_sd: float = 1.0
    intercept_mean: float = 0.0
    intercept_sd: float = 2.0
    group_mean_mean: float = 0.0
    group_mean_sd: float = 2.0
    group_sd_mean: float = 1.0
    group_sd_sd: float = 1.0
    guessing_alpha: float = 5.0
    guessing_beta: float = 17.0
    correlation_concentration: float = 1.0
    coefficient_sd: float = 2.0
    covariance_df: float = 4.0
    covariance_scale_log_slope: float = 0.25
    covariance_scale_difficulty: float = 1.0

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
            "guessing_alpha",
            "guessing_beta",
            "correlation_concentration",
            "coefficient_sd",
            "covariance_df",
            "covariance_scale_log_slope",
            "covariance_scale_difficulty",
        ):
            value = getattr(self, name)
            if not np.isfinite(value):
                raise SpecificationError(f"{name} must be finite; got {value!r}")
        for name in (
            "slope_sd",
            "intercept_sd",
            "group_mean_sd",
            "group_sd_sd",
            "guessing_alpha",
            "guessing_beta",
            "correlation_concentration",
            "coefficient_sd",
            "covariance_scale_log_slope",
            "covariance_scale_difficulty",
        ):
            if getattr(self, name) <= 0:
                raise SpecificationError(f"{name} must be positive; got {getattr(self, name)!r}")
        if self.covariance_df <= 1:
            raise SpecificationError(
                f"covariance_df must exceed 1 (the dimension minus one); got {self.covariance_df!r}"
            )


@dataclass(frozen=True)
class GibbsResult:
    r"""Posterior draws of a 2PL, Rasch or graded Gibbs run.

    Attributes
    ----------
    item_names : tuple of str
        Item names (DataFrame columns, or ``item1``, ``item2``, ...).
    a, d : numpy.ndarray, shape (n_chains, n_draws, n_items)
        Draws of the slopes and intercepts (for the Rasch model the slopes are fixed at 1). For
        the graded model ``d`` has shape (n_chains, n_draws, n_items, max(n_categories) - 1):
        the thresholds :math:`d_{j1}>\dots>d_{j,K_j-1}`, NaN beyond an item's last one.
    theta_mean, theta_sd : numpy.ndarray, shape (n_persons,)
        Posterior means and SDs of the person parameters, pooled over chains.
    theta : numpy.ndarray or None, shape (n_chains, n_draws, n_persons)
        Draws of the person parameters when ``store_theta=True``.
    scale_acceptance : numpy.ndarray, shape (n_chains,)
        Acceptance rate of the scale move per chain during sampling (0 when it is off).
    item_acceptance : numpy.ndarray, shape (n_chains,)
        Acceptance rate of the collapsed or HMC item step per chain, averaged over items (0 with
        ``item_step="augmented"`` or ``"asis"``); for the 3PL with ``guessing_step="joint"``, the
        acceptance of the joint :math:`(a_j,d_j,g_j)` step, and with ``guessing_step="hmc"`` that
        of the joint person–item HMC transition.
    priors : GibbsPriors
        The priors used.
    settings : dict
        ``model`` (``"2pl"``, ``"3pl"``, ``"rasch"`` or ``"graded"``), ``link`` (``"probit"`` or
        ``"logit"``), ``n_warmup``, ``n_draws``, ``thin``, ``item_step``, ``location_move``,
        ``scale_move``; with ``item_step="hmc"`` also ``hmc_step_size`` and
        ``hmc_leapfrog_steps`` (chains × items), the adapted tuning; with the 3PL's
        ``guessing_step="hmc"`` the same names with shape (chains,), the leapfrog steps being the
        mean :math:`\bar L` of the uniform draw on :math:`\{1,\dots,2\bar L\}`.
    latent_sd : numpy.ndarray or None, shape (n_chains, n_draws)
        Draws of the latent SD :math:`\tau` of the Rasch model; ``None`` for the 2PL.
    group_names : tuple or None
        Group labels with several groups, the reference group first; ``None`` with one group.
    group_mean, group_sd : numpy.ndarray or None, shape (n_chains, n_draws, n_groups)
        Draws of the groups' latent means and SDs (the reference group's column is fixed at 0
        and 1; for the Rasch model 0 and :math:`\tau`, so ``group_sd[..., 0]`` equals
        ``latent_sd``); ``None`` with one group. With ``factors=`` a last axis per factor.
    group_sd_acceptance : numpy.ndarray or None, shape (n_chains,)
        Acceptance rate of the groups' SD step per chain, averaged over the focal groups (and
        factors).
    n_categories : tuple of int or None
        Number of categories :math:`K_j` per item for the graded model; ``None`` otherwise.
    g : numpy.ndarray or None, shape (n_chains, n_draws, n_items)
        Draws of the 3PL's lower asymptotes; ``None`` for the other models.
    factor_names : tuple of str or None
        Factor names with ``factors=`` (DESIGN.md §43.16); then ``a`` has shape (n_chains,
        n_draws, n_items, n_factors) (0 for fixed slopes), ``theta_mean`` and ``theta_sd`` have
        shape (n_persons, n_factors) and ``theta`` (n_chains, n_draws, n_persons, n_factors).
        ``None`` without ``factors=``.
    slope_mask : numpy.ndarray or None, shape (n_items, n_factors)
        The confirmatory pattern: ``True`` where an item loads on a factor.
    factor_correlation : numpy.ndarray or None, shape (n_chains, n_draws, n_factors, n_factors)
        Draws of the factor correlation matrix; ``None`` for orthogonal factors or one factor.
        With several groups, one matrix per group: shape (n_chains, n_draws, n_groups,
        n_factors, n_factors), the reference group first (DESIGN.md §43.19).
    correlation_acceptance : numpy.ndarray or None, shape (n_chains,)
        Acceptance rate of the correlation step per chain (averaged over the groups).
    loadings : numpy.ndarray or None, shape (n_chains, n_draws, n_items, n_factors)
        Exploratory model (``factors=K``; DESIGN.md §43.17): the rotated standardized loadings
        of each draw, aligned across draws (column order and signs). Then ``a`` holds the rotated
        slopes, ``factor_correlation`` the factor correlations of an oblique rotation, and
        ``theta`` the rotated persons. ``None`` otherwise.
    communality : numpy.ndarray or None, shape (n_chains, n_draws, n_items)
        Exploratory model: the communality :math:`h_j^2=\lVert\boldsymbol\lambda_j\rVert^2` of
        each draw (rotation invariant). ``None`` otherwise.
    covariate_names : tuple of str or None
        With ``item_covariates=`` (DESIGN.md §49): the names of the columns of :math:`\mathbf X`,
        ``"(intercept)"`` first when it was added. ``None`` otherwise.
    covariates : numpy.ndarray or None, shape (n_items, n_covariates)
        The covariate matrix :math:`\mathbf X` used, in the order of the items.
    coefficients : numpy.ndarray or None, shape (n_chains, n_draws, n_covariates, 2)
        Draws of :math:`\mathbf B`; the last axis is (:math:`\log a`, :math:`b`).
    item_covariance : numpy.ndarray or None, shape (n_chains, n_draws, 2, 2)
        Draws of :math:`\boldsymbol\Sigma`, the covariance of :math:`(\log a_j,b_j)` around
        :math:`\mathbf B^\top\mathbf x_j`.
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
    n_categories: tuple[int, ...] | None = None
    g: NDArray[np.float64] | None = None
    factor_names: tuple[str, ...] | None = None
    slope_mask: NDArray[np.bool_] | None = None
    factor_correlation: NDArray[np.float64] | None = None
    correlation_acceptance: NDArray[np.float64] | None = None
    loadings: NDArray[np.float64] | None = None
    communality: NDArray[np.float64] | None = None
    covariate_names: tuple[str, ...] | None = None
    covariates: NDArray[np.float64] | None = None
    coefficients: NDArray[np.float64] | None = None
    item_covariance: NDArray[np.float64] | None = None

    @property
    def n_chains(self) -> int:
        """Number of chains."""
        return int(self.a.shape[0])

    @property
    def n_draws(self) -> int:
        """Number of kept draws per chain."""
        return int(self.a.shape[1])

    @full_precision
    def person_loglik(
        self,
        data: Any,
        *,
        group: Any = None,
        quadrature: Quadrature | None = None,
        batch_size: int | None = None,
    ) -> NDArray[np.float64]:
        r"""Log marginal likelihood of each person at each posterior draw (DESIGN.md §54.5).

        .. math::
            \ell_{si}=\log\sum_q w_{g(i)q}(\boldsymbol\eta^{(s)})
            \prod_jP_j(y_{ij}\mid\boldsymbol\theta_q,\boldsymbol\eta^{(s)})

        with :math:`\boldsymbol\eta^{(s)}` draw :math:`s` of the item parameters and of the
        parameters of the latent distribution (the latent SD of the Rasch model, the groups'
        means and SDs, the factor correlations). The person parameters are integrated out on a
        quadrature grid with the quadrature of BA-EM (Bock & Aitkin, 1981), as in
        :meth:`flexpyirt.FitResult.person_loglik`; the stored draws of :math:`\theta_i` are not
        used. This is the pointwise log-likelihood from which :func:`waic` and :func:`psis_loo`
        measure the prediction of the responses of a new person; criteria from the conditional
        likelihood :math:`p(\mathbf y_i\mid\theta_i,\boldsymbol\eta)` measure another
        prediction and are not offered (Merkle, Furr & Rabe-Hesketh, 2019).

        Supported for every sampler of this module and their options (groups, confirmatory and
        exploratory factors, hierarchical item priors), with up to 3 factors.

        Parameters
        ----------
        data : pandas.DataFrame or array_like, shape (n_persons, n_items)
            Responses coded as for the sampler; NaN for missing. A DataFrame is matched by item
            name, an array by position. Usually the data of the run; other persons give their
            log predictive density at each draw.
        group : array_like, optional
            Group label of each row; required when the run had ``group=`` (the same labels).
        quadrature : Quadrature, optional
            :meth:`~flexpyirt.Quadrature.equispaced` or
            :meth:`~flexpyirt.Quadrature.gauss_hermite` grid. Defaults to
            ``Quadrature.default(n_factors)``: 61 points on :math:`[-6,6]` for one factor, 31 and
            15 per dimension for 2 and 3 factors. The weights of each draw's latent distribution
            are normalized on the grid, so a latent SD or group mean far from the reference scale
            needs wider ``bounds``.
        batch_size : int, optional
            Draws evaluated at a time. The default keeps a batch (about 4 x ``batch_size`` x
            response patterns x nodes floats) within 256 MiB. The result does not depend on it.

        Returns
        -------
        numpy.ndarray, shape (n_chains, n_draws, n_persons)
            Rows of ``data`` along the last axis. A row that is all missing gives 0 (to rounding).

        Raises
        ------
        SpecificationError
            More than 3 factors; a quasi-Monte Carlo ``quadrature``; ``group`` missing for a run
            with groups, given for a run without, or with unknown labels; data that do not match
            the items or their categories; an invalid ``batch_size``.

        Examples
        --------
        >>> log_likelihood = result.person_loglik(responses)  # doctest: +SKIP
        >>> psis_loo(log_likelihood).elpd  # doctest: +SKIP
        """
        check_precision()
        return _loglik.person_loglik(
            self, data, group=group, quadrature=quadrature, batch_size=batch_size
        )

    @full_precision
    def person_loglik_at_mean(
        self,
        data: Any,
        *,
        group: Any = None,
        quadrature: Quadrature | None = None,
    ) -> NDArray[np.float64]:
        r"""Log marginal likelihood of each person at the posterior mean (DESIGN.md §54.9).

        .. math::
            \log p(\mathbf y_i\mid\bar{\boldsymbol\eta}),\qquad
            \bar{\boldsymbol\eta}=\frac1S\sum_s\boldsymbol\eta^{(s)},

        the plug-in point of the deviance information criterion (Spiegelhalter, Best, Carlin &
        van der Linde, 2002): pass it to :func:`dic` as ``log_likelihood_at_mean`` to get
        :math:`p_D` and the two DIC (``dic_d``, ``dic_v``). The mean is taken over all chains
        and draws of the arrays of this result that enter the likelihood, on the scale on which
        they are reported: ``a``, ``d``
        (thresholds for the graded model), ``g``, ``latent_sd``, ``group_mean``, ``group_sd``
        (standard deviations, not variances) and ``factor_correlation`` (correlations).
        :math:`p_D` depends on this choice of scale.

        Not available for an exploratory model (``factors=K``): its slopes are rotated and
        aligned draw by draw, and their mean is not a point to plug in. :func:`dic` then gives
        the mean deviance and :math:`p_V`, and no DIC.

        Parameters
        ----------
        data, group, quadrature
            As :meth:`person_loglik`; use the same values as for the matrix passed to
            :func:`dic`.

        Returns
        -------
        numpy.ndarray, shape (n_persons,)

        Raises
        ------
        SpecificationError
            For an exploratory model, and as :meth:`person_loglik`.

        Examples
        --------
        >>> log_likelihood = result.person_loglik(responses)  # doctest: +SKIP
        >>> at_mean = result.person_loglik_at_mean(responses)  # doctest: +SKIP
        >>> dic(log_likelihood, log_likelihood_at_mean=at_mean).p_d  # doctest: +SKIP
        """
        check_precision()
        return _loglik.person_loglik_at_mean(self, data, group=group, quadrature=quadrature)

    def to_inference_data(
        self,
        data: Any = None,
        *,
        group: Any = None,
        quadrature: Quadrature | None = None,
        batch_size: int | None = None,
    ) -> Any:
        """Convert the draws to ArviZ (DESIGN.md §43.7, §54.7).

        Needs the optional extra ``flexpyirt[arviz]`` (``uv add "flexpyirt[arviz]"``).

        Parameters
        ----------
        data : pandas.DataFrame or array_like, optional
            The responses. When given, the group ``log_likelihood`` is added: the log marginal
            likelihood of each person at each draw (:meth:`person_loglik`), with which
            ``az.loo`` and ``az.waic`` evaluate the prediction of a new person.
        group, quadrature, batch_size
            Passed to :meth:`person_loglik`; only with ``data``.

        Returns
        -------
        arviz.InferenceData or xarray.DataTree
            ``az.InferenceData`` under ArviZ 0.x, ``xarray.DataTree`` (its successor, with the
            same groups) under ArviZ 1.x. Groups:

            ``posterior``
                Dims ``("chain", "draw", ...)``: ``a`` (``item``, plus ``factor`` with
                ``factors=``; absent for the Rasch model, whose slopes are fixed at 1), ``d``
                (``item``, plus ``threshold`` 1, 2, ... for the graded model; NaN beyond an
                item's last threshold), ``g`` (``item``; 3PL), ``latent_sd`` (Rasch),
                ``group_mean`` and ``group_sd`` (``group``, the reference group first with its
                fixed 0 and 1, plus ``factor`` with factors), ``factor_correlation``
                (``factor``, ``factor_other``; with groups ``group`` first), ``theta``
                (``person``, plus ``factor``) when it was stored with ``store_theta=True``, and
                for an exploratory model ``loadings`` (``item``, ``factor``) and ``communality``
                (``item``), and with ``item_covariates=`` ``coefficients`` (``covariate``,
                ``item_parameter``) and ``item_covariance`` (``item_parameter``,
                ``item_parameter_other``), the item parameters being ``log_a`` and ``b``.
                Slopes fixed at 0 by the confirmatory pattern stay 0.
            ``sample_stats``
                Per-chain values, dims ``("chain",)``: ``scale_acceptance``,
                ``item_acceptance`` and, when present, ``group_sd_acceptance`` and
                ``correlation_acceptance``; with ``item_step="hmc"`` also ``hmc_step_size``
                and ``hmc_leapfrog_steps`` (``chain``, ``item``).
            ``constant_data``
                ``slope_mask`` (``item``, ``factor``) with ``factors=``, ``n_categories``
                (``item``) for the graded model and ``covariates`` (``item``, ``covariate``)
                with ``item_covariates=``; absent otherwise.
            ``log_likelihood``
                With ``data``: ``responses``, dims ``("chain", "draw", "person")``, the rows of
                ``data`` along ``person``. One observation is the response vector of a person,
                with the person parameter integrated out; it is not computed from ``theta``.

            Every group's ``attrs`` hold ``created_at``, ``inference_library``,
            ``inference_library_version``, the scalar ``settings`` (booleans as 0/1) and the
            priors as ``prior_<name>``.

        Raises
        ------
        MissingDependencyError
            If ArviZ is not installed.
        SpecificationError
            ``group``, ``quadrature`` or ``batch_size`` without ``data``, or as
            :meth:`person_loglik`.

        Examples
        --------
        >>> import arviz as az  # doctest: +SKIP
        >>> az.summary(result.to_inference_data(), var_names=["a", "d"])  # doctest: +SKIP
        >>> az.loo(result.to_inference_data(responses))  # doctest: +SKIP
        """
        if data is None:
            if group is not None or quadrature is not None or batch_size is not None:
                raise SpecificationError(
                    "group, quadrature and batch_size are used with data only; pass the responses "
                    "to add the log_likelihood group."
                )
            return _arviz.to_inference_data(self)
        _arviz.require_arviz()
        log_likelihood = self.person_loglik(
            data, group=group, quadrature=quadrature, batch_size=batch_size
        )
        return _arviz.to_inference_data(self, log_likelihood)

    def summary(self) -> pd.DataFrame:
        """Posterior summary of the item parameters.

        Returns
        -------
        pandas.DataFrame
            One row per (``parameter``, ``item``): ``a`` and ``d`` per item for the 2PL; ``d`` per
            item and ``("latent_sd", "theta")`` for the Rasch model; ``a`` and ``d1``, ``d2``, ...
            (mirt's names) for the graded model, each threshold for the items that have it;
            ``a``, ``d`` and ``g`` for the 3PL; with several groups also
            ``("group_mean", g)`` and ``("group_sd", g)`` for each focal group ``g`` (the second
            level holds the group label as a string). With ``factors=`` the slopes are
            ``("a1", item)``, ``("a2", item)``, ... for the free ones (mirt's names) and each
            factor correlation is ``("cor", "F1~F2")``; with groups the population rows are
            ``("group_mean", "g:F1")`` per focal group and factor, and correlated factors have
            ``("cor", "g:F1~F2")`` per group, the reference group included. With ``factors=K``
            (exploratory) the rotated slopes are ``("a1", item)``, ... for every item, the
            rotated standardized loadings ``("F1", item)``, ..., the communalities
            ``("h2", item)``, and for an oblique rotation ``("cor", "F1~F2")``. Columns
            ``mean``, ``sd``, ``q2.5``, ``q50``, ``q97.5``, ``mcse_mean``, ``rhat``
            (rank-normalized split), ``ess_bulk`` and ``ess_tail`` (Vehtari et al., 2021).
        """
        entries: list[tuple[str, str, NDArray[np.float64]]] = []
        if self.factor_names is not None:
            assert self.slope_mask is not None
            for k in range(len(self.factor_names)):
                entries += [
                    (f"a{k + 1}", item, self.a[:, :, j, k])
                    for j, item in enumerate(self.item_names)
                    if self.slope_mask[j, k]
                ]
        elif self.latent_sd is None:
            entries += [("a", item, self.a[:, :, j]) for j, item in enumerate(self.item_names)]
        if self.n_categories is None:
            entries += [("d", item, self.d[:, :, j]) for j, item in enumerate(self.item_names)]
        else:
            for k in range(max(self.n_categories) - 1):
                entries += [
                    (f"d{k + 1}", item, self.d[:, :, j, k])
                    for j, item in enumerate(self.item_names)
                    if k < self.n_categories[j] - 1
                ]
        if self.g is not None:
            entries += [("g", item, self.g[:, :, j]) for j, item in enumerate(self.item_names)]
        if self.latent_sd is not None:
            entries.append(("latent_sd", "theta", self.latent_sd))
        if self.loadings is not None and self.communality is not None:
            assert self.factor_names is not None
            for k, factor in enumerate(self.factor_names):
                entries += [
                    (factor, item, self.loadings[:, :, j, k])
                    for j, item in enumerate(self.item_names)
                ]
            entries += [
                ("h2", item, self.communality[:, :, j]) for j, item in enumerate(self.item_names)
            ]
        if self.factor_names is not None and self.factor_correlation is not None:
            names = self.factor_names
            if self.factor_correlation.ndim == 5:
                # Several groups (DESIGN.md §43.19): one matrix per group, reference first.
                assert self.group_names is not None
                entries += [
                    (
                        "cor",
                        f"{group}:{names[k]}~{names[m]}",
                        self.factor_correlation[:, :, g, m, k],
                    )
                    for g, group in enumerate(self.group_names)
                    for k in range(len(names))
                    for m in range(k + 1, len(names))
                ]
            else:
                entries += [
                    ("cor", f"{names[k]}~{names[m]}", self.factor_correlation[:, :, m, k])
                    for k in range(len(names))
                    for m in range(k + 1, len(names))
                ]
        if self.group_names is not None:
            assert self.group_mean is not None and self.group_sd is not None
            for label, draws in (("group_mean", self.group_mean), ("group_sd", self.group_sd)):
                if draws.ndim == 4:
                    # Several factors: one row per focal group and factor.
                    assert self.factor_names is not None
                    entries += [
                        (label, f"{name}:{factor}", draws[:, :, g, k])
                        for g, name in enumerate(self.group_names)
                        if g > 0
                        for k, factor in enumerate(self.factor_names)
                    ]
                    continue
                entries += [
                    (label, str(name), draws[:, :, g])
                    for g, name in enumerate(self.group_names)
                    if g > 0
                ]
        if self.coefficients is not None and self.item_covariance is not None:
            # Hierarchical item prior (DESIGN.md §49.5).
            assert self.covariate_names is not None
            for k, label in enumerate(("coef_log_a", "coef_b")):
                entries += [
                    (label, name, self.coefficients[:, :, f, k])
                    for f, name in enumerate(self.covariate_names)
                ]
            cov = self.item_covariance
            entries += [
                ("item_sd", "log_a", np.sqrt(cov[:, :, 0, 0])),
                ("item_sd", "b", np.sqrt(cov[:, :, 1, 1])),
                (
                    "item_cor",
                    "log_a~b",
                    cov[:, :, 0, 1] / np.sqrt(cov[:, :, 0, 0] * cov[:, :, 1, 1]),
                ),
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
    responses: ArrayLike | pd.DataFrame, *, ordinal: bool = False
) -> tuple[NDArray[np.float64], tuple[str, ...]]:
    if isinstance(responses, pd.DataFrame):
        names = tuple(names_of(responses.columns, what="responses columns", noun="item"))
        if len(set(names)) != len(names):
            raise SpecificationError("responses has duplicated column names")
        values = to_float_array(
            responses, what="responses", columns=[f"Item {name!r}" for name in names]
        )
    else:
        values = to_float_array(responses, what="responses")
        names = tuple(f"item{j + 1}" for j in range(values.shape[1] if values.ndim == 2 else 0))
    if values.ndim != 2:
        raise SpecificationError(
            f"responses must be a 2-D (persons x items) array; got {values.ndim}-D"
        )
    observed = values[~np.isnan(values)]
    if ordinal:
        if not np.all((observed >= 0.0) & (observed == np.round(observed)) & np.isfinite(observed)):
            raise SpecificationError(
                "responses must be integer category codes 0, 1, 2, ... or missing (NaN)"
            )
    elif not np.all((observed == 0.0) | (observed == 1.0)):
        raise SpecificationError("responses must be 0, 1 or missing (NaN)")
    return values, names


def _prepare_categories(
    values: NDArray[np.float64], n_categories: int | Sequence[int] | None
) -> tuple[int, ...]:
    """Return the categories per item: given, or the largest observed code plus 1 (at least 2)."""
    n_items = values.shape[1]
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        largest = np.nanmax(np.where(np.isnan(values), -1.0, values), axis=0)
    if n_categories is None:
        return tuple(max(2, int(m) + 1) for m in largest)
    given = [n_categories] * n_items if isinstance(n_categories, int) else list(n_categories)
    if len(given) != n_items:
        raise SpecificationError(
            f"n_categories must be an int or one per item ({n_items}); got {len(given)}"
        )
    for j, k in enumerate(given):
        if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k < 2:
            raise SpecificationError(f"n_categories must be integers >= 2; got {k!r} for item {j}")
        if largest[j] > k - 1:
            raise SpecificationError(
                f"item {j} has code {int(largest[j])} but n_categories {k} (codes 0..{k - 1})"
            )
    return tuple(int(k) for k in given)


def _prepare_groups(
    group: ArrayLike | pd.Series, n_persons: int, reference_group: Hashable | None
) -> tuple[NDArray[np.int32], tuple[Hashable, ...]]:
    """Map group labels to indices with the reference group at 0 (others by first appearance)."""
    labels = label_array(group)
    if labels.ndim != 1 or labels.shape[0] != n_persons:
        raise SpecificationError(
            f"group must have one label per person ({n_persons}); got shape {labels.shape}"
        )
    first_codes, _, originals = encode_labels(labels, what="group", noun="group", reject_equal=True)
    names = list(originals)
    if reference_group is not None:
        if reference_group not in names:
            raise SpecificationError(f"reference_group {reference_group!r} is not in group")
        names.remove(reference_group)
        names.insert(0, reference_group)
    if len(names) < 2:
        raise SpecificationError("group must have at least two labels; omit it for one group")
    index = {name: g for g, name in enumerate(names)}
    codes = np.array([index[x] for x in originals], dtype=np.int32)[first_codes]
    sizes = np.bincount(codes, minlength=len(names))
    if np.any(sizes[1:] < 2):
        small = [names[g] for g in range(1, len(names)) if sizes[g] < 2]
        raise SpecificationError(f"each focal group needs at least two persons; got {small!r}")
    return codes, tuple(names)


def _prepare_factors(
    factors: Mapping[str, Iterable[str] | Callable[[str], bool]],
    names: tuple[str, ...],
    correlated: bool,
) -> tuple[NDArray[np.bool_], tuple[str, ...]]:
    r"""Return the confirmatory pattern :math:`\mathbf Q` (items x factors) and the factor names.

    Checks the necessary conditions of the BA-EM path (DESIGN.md §15.29, §15.31, §43.16): every
    factor has an item and every item a factor; with correlated factors each factor has at least
    :math:`K-1` fixed slopes; no two factors have the same items.
    """
    if not isinstance(factors, Mapping) or len(factors) == 0:
        raise SpecificationError("factors must be a non-empty mapping of factor names to items")
    factor_names = tuple(names_of(factors, what="factors", noun="factor"))
    if len(set(factor_names)) != len(factor_names) or any(not f for f in factor_names):
        raise SpecificationError(f"factor names must be distinct and non-empty; got {factor_names}")
    index = {name: j for j, name in enumerate(names)}
    mask = np.zeros((len(names), len(factor_names)), dtype=bool)
    for k, (factor, items) in enumerate(factors.items()):
        if callable(items):
            chosen = [name for name in names if items(name)]
        elif isinstance(items, str):
            raise SpecificationError(
                f"factor {factor!r} must list item names, not a single string {items!r}"
            )
        else:
            chosen = names_of(items, what=f"factor {factor!r}", noun="item")
        unknown = [item for item in chosen if item not in index]
        if unknown:
            raise SpecificationError(f"factor {factor!r} lists unknown items {unknown}")
        if len(set(chosen)) != len(chosen):
            raise SpecificationError(f"factor {factor!r} lists an item twice")
        if not chosen:
            raise SpecificationError(f"factor {factor!r} has no items")
        mask[[index[item] for item in chosen], k] = True
    orphans = [names[j] for j in np.flatnonzero(~mask.any(axis=1))]
    if orphans:
        raise SpecificationError(f"items {orphans} load on no factor")
    n_factors = len(factor_names)
    if correlated and n_factors > 1:
        for k, factor in enumerate(factor_names):
            fixed = int((~mask[:, k]).sum())
            if fixed < n_factors - 1:
                raise IdentificationError(
                    f"factor {factor!r} has {n_factors - 1} free correlation(s) but only {fixed} "
                    f"fixed slope(s); confirmatory models need at least {n_factors - 1} items not "
                    "loading on each correlated factor to prevent rotational indeterminacy"
                )
    for k in range(n_factors):
        for m in range(k + 1, n_factors):
            if np.array_equal(mask[:, k], mask[:, m]):
                raise IdentificationError(
                    f"factors {factor_names[k]!r} and {factor_names[m]!r} have the same items, "
                    "which is rotationally unidentified"
                )
    return mask, factor_names


def _graded_initial_thresholds(
    key: jax.Array, values: NDArray[np.float64], n_categories: tuple[int, ...], n_chains: int
) -> jax.Array:
    r"""Ordered starting thresholds of the graded model, shape (chains, items, max K - 1).

    :math:`d_{jk}=\sqrt2\,\Phi^{-1}(\tilde p_{jk})`,
    :math:`\tilde p_{jk}=(n_{j,\ge k}+(K_j-k)/K_j)/(n_j+1)` (strictly decreasing in :math:`k`; with
    :math:`a=1`, :math:`\theta\sim N(0,1)`, :math:`P(y\ge k)=\Phi(d_k/\sqrt2)`), plus one jitter
    per item and chain, which keeps the order; padding 0.
    """
    n_items = values.shape[1]
    width = max(n_categories) - 1
    observed = ~np.isnan(values)
    n = observed.sum(axis=0)
    d0 = np.zeros((n_items, width))
    for j, k_j in enumerate(n_categories):
        codes = values[observed[:, j], j]
        for k in range(1, k_j):
            p = (np.sum(codes >= k) + (k_j - k) / k_j) / (n[j] + 1.0)
            d0[j, k - 1] = np.sqrt(2.0) * float(ndtri(p))
    mask = np.arange(width)[None, :] < (np.asarray(n_categories) - 1)[:, None]
    jitter = 0.5 * jax.random.normal(key, (n_chains, n_items, 1))
    return jnp.where(jnp.asarray(mask)[None], jnp.asarray(d0)[None] + jitter, 0.0)


def _prepare_exploratory(
    n_factors: int,
    n_items: int,
    *,
    correlated: bool,
    group: object,
    guessing: bool,
    item_step: str,
    rotation: str,
    rotation_options: Mapping[str, Any] | None,
) -> tuple[NDArray[np.bool_], tuple[str, ...]]:
    """Check an exploratory specification and return the all-ones pattern and ``F1``, ... (§43.17).

    As BA-EM's ``with_exploratory_factors`` (§41.3): two or more factors and at least one more
    item than factors. The rotation and its options are tried on a small matrix so that a bad
    option fails before sampling.
    """
    if n_factors < 2:
        raise SpecificationError(
            f"an exploratory model needs at least two factors (factors=K, K >= 2); got {n_factors}"
        )
    if n_items < n_factors + 1:
        raise SpecificationError(
            f"an exploratory model with {n_factors} factors needs at least {n_factors + 1} items; "
            f"got {n_items}"
        )
    if not correlated:
        raise SpecificationError(
            "correlated=False is for a confirmatory pattern; an exploratory model is sampled with "
            "orthogonal factors and the rotation decides obliqueness"
        )
    if group is not None:
        raise SpecificationError("several groups are not available with an exploratory model")
    if guessing:
        raise SpecificationError("guessing (the 3PL) is not available with factors")
    if item_step == "asis":
        raise SpecificationError("item_step='asis' is not available with factors")
    if rotation not in _ROTATIONS:
        raise SpecificationError(f"rotation must be one of {_ROTATIONS}; got {rotation!r}")
    if rotation == "none":
        if rotation_options:
            raise SpecificationError("rotation_options need a rotation other than 'none'")
    else:
        trial = np.linspace(0.2, 0.8, n_items * n_factors).reshape(n_items, n_factors)
        trial[: n_factors - 1] *= np.tri(n_factors - 1, n_factors, dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            try:
                rotate(trial, method=rotation, **dict(rotation_options or {}))  # type: ignore[arg-type]
            except TypeError as error:
                raise SpecificationError(
                    f"rotation_options not accepted by rotate(): {error}"
                ) from None
    return np.ones((n_items, n_factors), dtype=bool), tuple(f"F{k + 1}" for k in range(n_factors))


def _initial_states(
    key: jax.Array,
    values: NDArray[np.float64],
    n_chains: int,
    logistic: bool,
    common_slope: bool = False,
    n_groups: int = 1,
    n_categories: tuple[int, ...] | None = None,
    guessing_mean: float | None = None,
    *,
    slope_mask: NDArray[np.bool_] | None = None,
    correlated: bool = False,
) -> _gibbs.State:
    r"""Dispersed starting values: intercepts from the proportions, slopes 1, persons 0.

    With ``common_slope`` each chain starts with one slope shared by all items. With several
    groups the focal groups' means start near 0 and their SDs near 1 (jittered per chain, from a
    ``fold_in`` of the key so the one-group starting values are unchanged). With ``n_categories``
    (graded model) the thresholds come from :func:`_graded_initial_thresholds`. With
    ``guessing_mean`` (3PL) the lower asymptotes start near the prior mean, from a ``fold_in`` of
    the key.
    ``slope_mask`` (several factors) each free slope is jittered, fixed slopes are 0, the persons
    and population parameters get a factor axis, and correlated factors start at the identity
    correlation matrix (one per group with several groups); the random numbers are those of one
    factor in the first coordinate.

    With :math:`a=1` and :math:`\theta\sim N(0,1)`, :math:`P=\Phi(d/\sqrt2)` for the probit and
    approximately :math:`\sigma(d/\sqrt{1+\pi/8})` for the logit.
    """
    with np.errstate(invalid="ignore"):
        p = np.nanmean(values, axis=0)
    p = np.clip(np.nan_to_num(p, nan=0.5), 0.02, 0.98)
    d0 = jnp.asarray(logit(p) * np.sqrt(1.0 + np.pi / 8.0) if logistic else ndtri(p) * np.sqrt(2.0))
    n_persons, n_items = values.shape
    key_a, key_d = jax.random.split(key)
    n_factors = 1 if slope_mask is None else slope_mask.shape[1]
    factor_axis: tuple[int, ...] = () if slope_mask is None else (n_factors,)
    a = jnp.exp(
        0.2 * jax.random.normal(key_a, (n_chains, 1 if common_slope else n_items, *factor_axis))
    )
    a = jnp.broadcast_to(a, (n_chains, n_items, *factor_axis))
    if slope_mask is not None:
        a = jnp.where(jnp.asarray(slope_mask)[None], a, 0.0)
    d = d0[None, :] + 0.5 * jax.random.normal(key_d, (n_chains, n_items))
    if n_categories is not None:
        d = _graded_initial_thresholds(key_d, values, n_categories, n_chains)
    theta = jnp.zeros((n_chains, n_persons, *factor_axis))
    correlation_shape: tuple[int, ...] = (n_chains, n_factors, n_factors)
    if correlated and n_groups > 1:
        # One correlation matrix per group (DESIGN.md §43.19).
        correlation_shape = (n_chains, n_groups, n_factors, n_factors)
    correlation = jnp.broadcast_to(jnp.eye(n_factors), correlation_shape) if correlated else None
    state = _gibbs.State(theta=theta, a=a, d=d, correlation=correlation)
    if guessing_mean is not None:
        jitter = 0.05 * jax.random.normal(jax.random.fold_in(key, 2), (n_chains, n_items))
        state = state._replace(g=jnp.clip(guessing_mean + jitter, 0.02, 0.6))
    if n_groups == 1:
        return state
    key_m, key_s = jax.random.split(jax.random.fold_in(key, 1))
    focal = (jnp.arange(n_groups) > 0).reshape(n_groups, *(1,) * len(factor_axis))
    shape = (n_chains, n_groups, *factor_axis)
    group_mean = jnp.where(focal, 0.3 * jax.random.normal(key_m, shape), 0.0)
    group_sd = jnp.where(focal, jnp.exp(0.2 * jax.random.normal(key_s, shape)), 1.0)
    return state._replace(group_mean=group_mean, group_sd=group_sd)


def gibbs_probit_2pl(
    responses: ArrayLike | pd.DataFrame,
    *,
    key: jax.Array,
    n_chains: int = 4,
    n_warmup: int = 1000,
    n_draws: int = 1000,
    thin: int = 1,
    priors: GibbsPriors | None = None,
    item_step: Literal["collapsed", "augmented", "asis", "hmc"] = "collapsed",
    location_move: bool = True,
    scale_move: bool = True,
    store_theta: bool = False,
    group: ArrayLike | pd.Series | None = None,
    reference_group: Hashable | None = None,
    factors: Mapping[str, Iterable[str] | Callable[[str], bool]] | int | None = None,
    correlated: bool = True,
    rotation: RotationMethod | Literal["none"] = "oblimin",
    rotation_options: Mapping[str, Any] | None = None,
    item_covariates: ArrayLike | pd.DataFrame | None = None,
    intercept: bool = True,
    progress: bool = True,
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
    item_step : {"collapsed", "augmented", "asis", "hmc"}
        ``"collapsed"`` (default) draws each :math:`(a_j,d_j)` from :math:`p(a_j,d_j\mid\theta,y)`
        with :math:`Z` integrated out, by an independence Metropolis step with a Laplace proposal
        (partially collapsed Gibbs; van Dyk & Park, 2008). ``"augmented"`` draws them exactly from
        the truncated bivariate normal given :math:`Z` (Albert, 1992), which mixes slowly for items
        with large slopes. ``"asis"`` follows that draw by one given the ancillary augmentation
        :math:`\varepsilon=Z-a\theta-d` (interweaving; Yu & Meng, 2011). ``"hmc"`` (a comparison)
        updates each :math:`(\log a_j,d_j)` by one static HMC transition on the same conditional as
        ``"collapsed"`` (Neal, 2011), with the step size (dual averaging; Hoffman & Gelman, 2014)
        and a dense metric adapted during warm-up only, then fixed; it needs ``n_warmup >= 20``
        and one group and one factor (DESIGN.md §43.5).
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
    factors : mapping of str to iterable of item names or callable, or int, optional
        Several factors (DESIGN.md §43.16): factor names, in order, mapped to the items that load
        on each (names, or a predicate on the name), as ``Model.with_factors``; slopes on the
        other factors are fixed at 0. :math:`\boldsymbol\theta_i\sim N(\mathbf 0,
        \boldsymbol\Phi)` with :math:`\boldsymbol\Phi` a correlation matrix under the LKJ prior of
        :class:`GibbsPriors`, drawn by an independence Metropolis step with a Laplace proposal in
        canonical partial correlations (Lewandowski, Kurowicka & Joe, 2009). Every free slope has
        the slope prior truncated to be positive, which fixes the sign of each factor; the
        location move and one scale move per factor carry over. With ``group=`` each focal group
        has its own factor means, SDs and correlation matrix (LKJ prior), and the reference
        group, at means 0 and SDs 1, its own correlation matrix (DESIGN.md §43.19).
    correlated : bool
        With ``factors=``, whether the factor correlations are free (default) or fixed at 0
        (orthogonal factors), as ``Model.with_factors(correlated=)``.
        With ``factors=K`` (an integer), passing ``False`` raises.
    rotation : str, default "oblimin"
        Exploratory model (``factors=K``, an integer :math:`K\ge2`; DESIGN.md §43.17): every item
        loads on every factor, the slopes :math:`\mathbf a_j\sim N(\mathbf 0,\sigma_a^2
        \mathbf I)` are sampled without constraint (``slope_mean`` is not used) with orthogonal
        factors, and each draw's standardized loadings are rotated by this criterion of
        :func:`flexpyirt.rotate` (the default of ``FitResult.loadings()``), after an orthogonal
        Procrustes turn to the principal axes (Schönemann, 1966), and aligned across draws by
        column order and sign (Papastamoulis & Ntzoufras, 2022). ``"none"`` keeps the
        principal-axis orientation. Only with an integer ``factors``.
    rotation_options : mapping, optional
        Keyword arguments of :func:`flexpyirt.rotate` (for example ``{"gamma": 0.5}`` or
        ``{"target": B}``).
    item_covariates : array_like or pandas.DataFrame, optional, shape (n_items, n_covariates)
        Item covariates :math:`\mathbf X` for a hierarchical item prior (DESIGN.md §49):
        :math:`(\log a_j,b_j)\sim N_2(\mathbf B^\top\mathbf x_j,\boldsymbol\Sigma)` with
        :math:`b_j=-d_j/a_j`, :math:`\operatorname{vec}\mathbf B\sim N(\mathbf 0,\tau^{-1}
        \mathbf I)` and :math:`\boldsymbol\Sigma\sim\mathcal{IW}(\nu_0,\boldsymbol\Psi_0)`
        (the ``coefficient_sd`` and ``covariance_*`` fields of :class:`GibbsPriors`; the slope and
        intercept priors are not used). A DataFrame is indexed by item name (one row per item);
        an array has the items' rows in the order of the response columns. Centre and scale the
        covariates: one prior SD serves every coefficient. :math:`\mathbf B` and
        :math:`\boldsymbol\Sigma` are drawn from their conjugate conditionals and reported in
        ``coefficients`` and ``item_covariance``. Only with ``item_step="collapsed"``, one group
        and one factor.
    intercept : bool
        With ``item_covariates=``, whether to prepend a column of ones named ``"(intercept)"``.
    progress : bool, default True
        Show the warm-up sweeps and the kept draws on ``sys.stderr``, one status line rewritten in
        place and a summary line at the end (DESIGN.md §33.7). Reporting never changes the draws.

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
        with a focal group of one person; an unknown ``reference_group``; ``factors=`` with
        unknown items, an empty factor, an item on no factor, ``item_step="asis"``, or
        ``correlated=False`` without ``factors=``;
        ``factors=K`` with ``K < 2``, fewer than ``K + 1`` items, ``group=``,
        ``correlated=False`` or ``item_step="asis"``; ``rotation`` or ``rotation_options``
        without an integer ``factors`` or not accepted by :func:`flexpyirt.rotate`;
        ``item_step="hmc"`` with ``n_warmup < 20``, ``group=`` or ``factors=``.
    IdentificationError
        A confirmatory pattern that is not identified: with correlated factors, a factor with
        fewer than ``n_factors - 1`` fixed slopes, or two factors with the same items.

    Warns
    -----
    ExperimentalWarning
        Always: this function is experimental.
    """
    warn_user(
        "gibbs_probit_2pl is experimental; its API may change without notice",
        ExperimentalWarning,
    )
    if item_step not in ("collapsed", "augmented", "asis", "hmc"):
        raise SpecificationError(
            f"item_step must be 'collapsed', 'augmented', 'asis' or 'hmc'; got {item_step!r}"
        )
    if item_covariates is not None:
        if group is not None or factors is not None or item_step != "collapsed":
            raise SpecificationError(
                "item_covariates needs one group, one factor and item_step='collapsed' "
                "(DESIGN.md §49.3)"
            )
        return _run_hierarchical(
            responses,
            item_covariates,
            intercept=intercept,
            logistic=False,
            key=key,
            n_chains=n_chains,
            n_warmup=n_warmup,
            n_draws=n_draws,
            thin=thin,
            priors=priors,
            location_move=location_move,
            scale_move=scale_move,
            store_theta=store_theta,
            progress=progress,
        )
    if not intercept:
        raise SpecificationError("intercept=False needs item_covariates")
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
        progress=progress,
        group=group,
        reference_group=reference_group,
        factors=factors,
        correlated=correlated,
        rotation=rotation,
        rotation_options=rotation_options,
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
    item_step: Literal["collapsed", "augmented", "hmc"] = "collapsed",
    location_move: bool = True,
    scale_move: bool = True,
    store_theta: bool = False,
    group: ArrayLike | pd.Series | None = None,
    reference_group: Hashable | None = None,
    factors: Mapping[str, Iterable[str] | Callable[[str], bool]] | int | None = None,
    correlated: bool = True,
    rotation: RotationMethod | Literal["none"] = "oblimin",
    rotation_options: Mapping[str, Any] | None = None,
    item_covariates: ArrayLike | pd.DataFrame | None = None,
    intercept: bool = True,
    progress: bool = True,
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
    item_step : {"collapsed", "augmented", "hmc"}
        ``"collapsed"`` (default) draws each :math:`(a_j,d_j)` from :math:`p(a_j,d_j\mid\theta,y)`
        with :math:`\omega` integrated out, by an independence Metropolis step with a Laplace
        proposal (van Dyk & Park, 2008). ``"augmented"`` draws them exactly from the truncated
        bivariate normal given :math:`\omega`, which mixes slowly for items with large slopes.
        ``"hmc"`` (a comparison) updates each :math:`(\log a_j,d_j)` by one static HMC transition
        on the conditional of ``"collapsed"``, tuned during warm-up only; it needs
        ``n_warmup >= 20`` and one group and one factor (DESIGN.md §43.5).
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
    factors : mapping of str to iterable of item names or callable, or int, optional
        Several factors (DESIGN.md §43.16): factor names, in order, mapped to the items that load
        on each (names, or a predicate on the name), as ``Model.with_factors``; slopes on the
        other factors are fixed at 0. :math:`\boldsymbol\theta_i\sim N(\mathbf 0,
        \boldsymbol\Phi)` with :math:`\boldsymbol\Phi` a correlation matrix under the LKJ prior of
        :class:`GibbsPriors`, drawn by an independence Metropolis step with a Laplace proposal in
        canonical partial correlations (Lewandowski, Kurowicka & Joe, 2009). Every free slope has
        the slope prior truncated to be positive, which fixes the sign of each factor; the
        location move and one scale move per factor carry over. With ``group=`` each focal group
        has its own factor means, SDs and correlation matrix (LKJ prior), and the reference
        group, at means 0 and SDs 1, its own correlation matrix (DESIGN.md §43.19).
    correlated : bool
        With ``factors=``, whether the factor correlations are free (default) or fixed at 0
        (orthogonal factors), as ``Model.with_factors(correlated=)``.
        With ``factors=K`` (an integer), passing ``False`` raises.
    rotation : str, default "oblimin"
        Exploratory model (``factors=K``, an integer :math:`K\ge2`; DESIGN.md §43.17): every item
        loads on every factor, the slopes :math:`\mathbf a_j\sim N(\mathbf 0,\sigma_a^2
        \mathbf I)` are sampled without constraint (``slope_mean`` is not used) with orthogonal
        factors, and each draw's standardized loadings are rotated by this criterion of
        :func:`flexpyirt.rotate` (the default of ``FitResult.loadings()``), after an orthogonal
        Procrustes turn to the principal axes (Schönemann, 1966), and aligned across draws by
        column order and sign (Papastamoulis & Ntzoufras, 2022). ``"none"`` keeps the
        principal-axis orientation. Only with an integer ``factors``.
    rotation_options : mapping, optional
        Keyword arguments of :func:`flexpyirt.rotate` (for example ``{"gamma": 0.5}`` or
        ``{"target": B}``).
    item_covariates : array_like or pandas.DataFrame, optional, shape (n_items, n_covariates)
        Item covariates :math:`\mathbf X` for a hierarchical item prior (DESIGN.md §49):
        :math:`(\log a_j,b_j)\sim N_2(\mathbf B^\top\mathbf x_j,\boldsymbol\Sigma)` with
        :math:`b_j=-d_j/a_j`, :math:`\operatorname{vec}\mathbf B\sim N(\mathbf 0,\tau^{-1}
        \mathbf I)` and :math:`\boldsymbol\Sigma\sim\mathcal{IW}(\nu_0,\boldsymbol\Psi_0)`
        (the ``coefficient_sd`` and ``covariance_*`` fields of :class:`GibbsPriors`; the slope and
        intercept priors are not used). A DataFrame is indexed by item name (one row per item);
        an array has the items' rows in the order of the response columns. Centre and scale the
        covariates: one prior SD serves every coefficient. :math:`\mathbf B` and
        :math:`\boldsymbol\Sigma` are drawn from their conjugate conditionals and reported in
        ``coefficients`` and ``item_covariance``. Only with ``item_step="collapsed"``, one group
        and one factor.
    intercept : bool
        With ``item_covariates=``, whether to prepend a column of ones named ``"(intercept)"``.
    progress : bool, default True
        Show the warm-up sweeps and the kept draws on ``sys.stderr``, one status line rewritten in
        place and a summary line at the end (DESIGN.md §33.7). Reporting never changes the draws.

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
        with a focal group of one person; an unknown ``reference_group``; ``factors=`` with
        unknown items, an empty factor, an item on no factor, ``item_step="asis"``, or
        ``correlated=False`` without ``factors=``;
        ``factors=K`` with ``K < 2``, fewer than ``K + 1`` items, ``group=``,
        ``correlated=False`` or ``item_step="asis"``; ``rotation`` or ``rotation_options``
        without an integer ``factors`` or not accepted by :func:`flexpyirt.rotate`;
        ``item_step="hmc"`` with ``n_warmup < 20``, ``group=`` or ``factors=``.
    IdentificationError
        A confirmatory pattern that is not identified: with correlated factors, a factor with
        fewer than ``n_factors - 1`` fixed slopes, or two factors with the same items.

    Warns
    -----
    ExperimentalWarning
        Always: this function is experimental.
    """
    warn_user(
        "gibbs_logistic_2pl is experimental; its API may change without notice",
        ExperimentalWarning,
    )
    if item_step not in ("collapsed", "augmented", "hmc"):
        raise SpecificationError(
            f"item_step must be 'collapsed', 'augmented' or 'hmc'; got {item_step!r}"
        )
    if item_covariates is not None:
        if group is not None or factors is not None or item_step != "collapsed":
            raise SpecificationError(
                "item_covariates needs one group, one factor and item_step='collapsed' "
                "(DESIGN.md §49.3)"
            )
        return _run_hierarchical(
            responses,
            item_covariates,
            intercept=intercept,
            logistic=True,
            key=key,
            n_chains=n_chains,
            n_warmup=n_warmup,
            n_draws=n_draws,
            thin=thin,
            priors=priors,
            location_move=location_move,
            scale_move=scale_move,
            store_theta=store_theta,
            progress=progress,
        )
    if not intercept:
        raise SpecificationError("intercept=False needs item_covariates")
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
        progress=progress,
        group=group,
        reference_group=reference_group,
        factors=factors,
        correlated=correlated,
        rotation=rotation,
        rotation_options=rotation_options,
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
    group: ArrayLike | pd.Series | None = None,
    reference_group: Hashable | None = None,
    progress: bool = True,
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
    group : array_like or pandas.Series, optional, shape (n_persons,)
        Group label of each person for a multiple-group model, as in ``fit(..., group=)`` with
        every item equal across groups: :math:`\theta_i\sim N(\mu_g,\sigma_g^2)` with the
        reference group at :math:`N(0,\tau^2)` (``latent_sd`` is its SD) and the focal groups'
        means and SDs free (DESIGN.md §43.21). The sampler keeps them on the :math:`z` scale,
        :math:`z_i\sim N(m_g,s_g^2)` with :math:`m_g=\mu_g/\tau` and :math:`s_g=\sigma_g/\tau`, and
        the group priors of :class:`GibbsPriors` apply to :math:`m_g` (a standardized mean
        difference) and :math:`s_g` (an SD ratio); the prior of :math:`\mu_g` in logits thus
        scales with :math:`\tau`. ``group_mean`` and ``group_sd`` are reported on the
        :math:`\theta` scale, :math:`\mu_g=\tau m_g` and :math:`\sigma_g=\tau s_g`. At least two
        labels, two persons per focal group.
    reference_group : hashable, optional
        Label of the reference group; defaults to the first label in order of appearance.
    progress : bool, default True
        Show the warm-up sweeps and the kept draws on ``sys.stderr``, one status line rewritten in
        place and a summary line at the end (DESIGN.md §33.7). Reporting never changes the draws.

    Returns
    -------
    GibbsResult
        Draws with ``latent_sd`` (:math:`\tau`), ``d``, ``a`` fixed at 1, and a
        :meth:`~GibbsResult.summary` with :math:`\hat R` and ESS; ``settings["model"]`` is
        ``"rasch"``. With ``group=`` also ``group_mean`` and ``group_sd``.

    Raises
    ------
    SpecificationError
        Responses other than 0, 1 or NaN; non-positive counts; the scale move with one person;
        groups of the wrong length, with missing labels, with one label, or with a focal group of
        one person; an unknown ``reference_group``.

    Warns
    -----
    ExperimentalWarning
        Always: this function is experimental.
    """
    warn_user(
        "gibbs_logistic_rasch is experimental; its API may change without notice",
        ExperimentalWarning,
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
        progress=progress,
        group=group,
        reference_group=reference_group,
    )


def gibbs_probit_graded(
    responses: ArrayLike | pd.DataFrame,
    *,
    key: jax.Array,
    n_categories: int | Sequence[int] | None = None,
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
    factors: Mapping[str, Iterable[str] | Callable[[str], bool]] | int | None = None,
    correlated: bool = True,
    rotation: RotationMethod | Literal["none"] = "oblimin",
    rotation_options: Mapping[str, Any] | None = None,
    progress: bool = True,
) -> GibbsResult:
    r"""Draw from the posterior of a probit graded response model by Gibbs sampling.

    Model: :math:`P(y_{ij}\ge k\mid\theta_i)=\Phi(a_j\theta_i+d_{jk})`, :math:`k=1,\dots,K_j-1`,
    :math:`d_{j1}>\dots>d_{j,K_j-1}`, categories :math:`0,\dots,K_j-1` (Samejima, 1969): the
    slope–intercept form of :class:`~flexpyirt.GRM` with the normal ogive. Priors: :math:`a_j` as
    in :class:`GibbsPriors`, and the thresholds of an item independent
    :math:`N(\mu_d,\sigma_d^2)` restricted to the ordered set. An item with two categories is the
    probit 2PL, so binary and graded items can be mixed.

    Each sweep draws :math:`Z_{ij}\sim N(a_j\theta_i,1)` truncated to the cut points
    :math:`(-d_{j,y_{ij}},-d_{j,y_{ij}+1}]` (Albert & Chib, 1993), then :math:`\theta_i`, then the
    items, then (by default) the location and scale group moves of Liu & Sabatti (2000), the
    location move shifting every threshold (DESIGN.md §43.14). Missing responses (NaN) are
    skipped. A category that is never observed leaves its thresholds identified by the prior and
    the order only; the posterior is proper, so the run proceeds.

    Parameters
    ----------
    responses : array_like or pandas.DataFrame, shape (n_persons, n_items)
        Integer category codes :math:`0,1,\dots`; NaN for missing.
    key : jax.Array
        PRNG key; the run is a deterministic function of the data, the settings and the key.
    n_categories : int or sequence of int, optional
        Number of categories :math:`K_j\ge2`, for all items or one per item (mirt's ``K``).
        Defaults to each item's largest observed code plus 1 (at least 2).
    n_chains : int
        Number of independent chains (run in parallel with ``vmap``).
    n_warmup : int
        Sweeps discarded at the start of each chain.
    n_draws : int
        Draws kept per chain.
    thin : int
        Sweeps per kept draw.
    priors : GibbsPriors, optional
        Priors; ``intercept_mean`` and ``intercept_sd`` apply to every threshold. Defaults to
        ``GibbsPriors()``.
    item_step : {"collapsed", "augmented"}
        ``"collapsed"`` (default) draws each :math:`(a_j,d_{j1},\dots,d_{j,K_j-1})` jointly from
        :math:`p(\cdot\mid\theta,y)` with :math:`Z` integrated out, by an independence Metropolis
        step with a Laplace proposal (Cowles, 1996; van Dyk & Park, 2008); the target is concave
        on the ordered set (Pratt, 1981). ``"augmented"`` draws :math:`a_j` and then each threshold
        exactly given :math:`Z` (Albert & Chib, 1993), whose thresholds hardly move for large
        samples (Cowles, 1996).
    location_move, scale_move : bool
        Whether to add the location and scale group moves after each sweep. The scale move needs
        more persons than items.
    store_theta : bool
        Keep every draw of the person parameters; otherwise only their posterior means and SDs.
    group : array_like or pandas.Series, optional, shape (n_persons,)
        Group label of each person for a multiple-group model, as in
        :func:`gibbs_probit_2pl` (DESIGN.md §43.13).
    reference_group : hashable, optional
        Label of the reference group; defaults to the first label in order of appearance.
    factors : mapping of str to iterable of item names or callable, or int, optional
        Several factors (DESIGN.md §43.16): factor names, in order, mapped to the items that load
        on each (names, or a predicate on the name), as ``Model.with_factors``; slopes on the
        other factors are fixed at 0. :math:`\boldsymbol\theta_i\sim N(\mathbf 0,
        \boldsymbol\Phi)` with :math:`\boldsymbol\Phi` a correlation matrix under the LKJ prior of
        :class:`GibbsPriors`, drawn by an independence Metropolis step with a Laplace proposal in
        canonical partial correlations (Lewandowski, Kurowicka & Joe, 2009). Every free slope has
        the slope prior truncated to be positive, which fixes the sign of each factor; the
        location move and one scale move per factor carry over. With ``group=`` each focal group
        has its own factor means, SDs and correlation matrix (LKJ prior), and the reference
        group, at means 0 and SDs 1, its own correlation matrix (DESIGN.md §43.19).
    correlated : bool
        With ``factors=``, whether the factor correlations are free (default) or fixed at 0
        (orthogonal factors), as ``Model.with_factors(correlated=)``.
        With ``factors=K`` (an integer), passing ``False`` raises.
    rotation : str, default "oblimin"
        Exploratory model (``factors=K``, an integer :math:`K\ge2`; DESIGN.md §43.17): every item
        loads on every factor, the slopes :math:`\mathbf a_j\sim N(\mathbf 0,\sigma_a^2
        \mathbf I)` are sampled without constraint (``slope_mean`` is not used) with orthogonal
        factors, and each draw's standardized loadings are rotated by this criterion of
        :func:`flexpyirt.rotate` (the default of ``FitResult.loadings()``), after an orthogonal
        Procrustes turn to the principal axes (Schönemann, 1966), and aligned across draws by
        column order and sign (Papastamoulis & Ntzoufras, 2022). ``"none"`` keeps the
        principal-axis orientation. Only with an integer ``factors``.
    rotation_options : mapping, optional
        Keyword arguments of :func:`flexpyirt.rotate` (for example ``{"gamma": 0.5}`` or
        ``{"target": B}``).
    progress : bool, default True
        Show the warm-up sweeps and the kept draws on ``sys.stderr``, one status line rewritten in
        place and a summary line at the end (DESIGN.md §33.7). Reporting never changes the draws.

    Returns
    -------
    GibbsResult
        Draws with ``d`` of shape (n_chains, n_draws, n_items, max(n_categories) - 1) (NaN beyond
        an item's last threshold), ``n_categories``, and a :meth:`~GibbsResult.summary` with rows
        ``a`` and ``d1``, ``d2``, ...; ``settings["model"]`` is ``"graded"``.

    Raises
    ------
    SpecificationError
        Responses that are not non-negative integers or NaN; ``n_categories`` below 2, of the
        wrong length, or below an observed code; non-positive counts; the scale move with
        ``n_persons <= n_items`` (with groups as in :func:`gibbs_probit_2pl`); invalid groups;
        invalid ``factors=``, ``rotation`` or ``rotation_options`` as in
        :func:`gibbs_probit_2pl`.
    IdentificationError
        A confirmatory pattern that is not identified, as in :func:`gibbs_probit_2pl`.

    Warns
    -----
    ExperimentalWarning
        Always: this function is experimental.
    """
    warn_user(
        "gibbs_probit_graded is experimental; its API may change without notice",
        ExperimentalWarning,
    )
    if item_step not in ("collapsed", "augmented"):
        raise SpecificationError(f"item_step must be 'collapsed' or 'augmented'; got {item_step!r}")
    return _run(
        responses,
        logistic=False,
        graded=True,
        n_categories=n_categories,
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
        progress=progress,
        group=group,
        reference_group=reference_group,
        factors=factors,
        correlated=correlated,
        rotation=rotation,
        rotation_options=rotation_options,
    )


def gibbs_probit_3pl(
    responses: ArrayLike | pd.DataFrame,
    *,
    key: jax.Array,
    n_chains: int = 4,
    n_warmup: int = 1000,
    n_draws: int = 1000,
    thin: int = 1,
    priors: GibbsPriors | None = None,
    item_step: Literal["collapsed", "augmented", "asis"] = "collapsed",
    guessing_step: Literal["joint", "conditional", "hmc"] = "joint",
    location_move: bool = True,
    scale_move: bool = True,
    store_theta: bool = False,
    group: ArrayLike | pd.Series | None = None,
    reference_group: Hashable | None = None,
    factors: Mapping[str, Iterable[str] | Callable[[str], bool]] | None = None,
    correlated: bool = True,
    progress: bool = True,
) -> GibbsResult:
    r"""Draw from the posterior of a probit 3PL by data-augmentation Gibbs sampling.

    Model: :math:`P(y_{ij}=1\mid\theta_i)=g_j+(1-g_j)\Phi(a_j\theta_i+d_j)` with the priors of
    :class:`GibbsPriors`, :math:`g_j\sim\mathrm{Beta}(\alpha_g,\beta_g)`. Each sweep draws the
    latent indicators :math:`W_{ij}` (1: the person knows the answer, 0: a guess; :math:`W_{ij}=0`
    when :math:`y_{ij}=0`, otherwise
    :math:`P(W_{ij}=1)=\Phi(\eta_{ij})/(g_j+(1-g_j)\Phi(\eta_{ij}))`; Béguin & Glas, 2001;
    Sahu, 2002), then the probit 2PL sweep of :func:`gibbs_probit_2pl` on :math:`W` (Albert,
    1992), then
    :math:`g_j\sim\mathrm{Beta}(\alpha_g+\sum_im_{ij}(1-W_{ij})y_{ij},\beta_g+\sum_im_{ij}(1-W_{ij})
    (1-y_{ij}))`, then (by default) the location and scale group moves (Liu & Sabatti, 2000;
    DESIGN.md §43.15). Missing responses (NaN) are skipped. The lower asymptote is weakly
    identified; its prior matters, and :math:`g_j` mixes more slowly than :math:`a_j` and
    :math:`d_j`.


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
        Priors; ``guessing_alpha`` and ``guessing_beta`` give the Beta prior of :math:`g_j`.
        Defaults to ``GibbsPriors()``.
    item_step : {"collapsed", "augmented", "asis"}
        How :math:`(a_j,d_j)` are drawn given the indicators :math:`W`, as in
        :func:`gibbs_probit_2pl` with :math:`W` in place of :math:`y`: ``"collapsed"`` (default)
        with :math:`Z` integrated out (van Dyk & Park, 2008), ``"augmented"`` given :math:`Z`
        (Albert, 1992), ``"asis"`` adding the ancillary draw (Yu & Meng, 2011).
    guessing_step : {"joint", "conditional", "hmc"}
        ``"joint"`` (default) follows the draws given :math:`W` by an independence Metropolis step
        on :math:`(a_j,d_j,\mathrm{logit}\,g_j)` with :math:`W` and the augmentation integrated
        out (Laplace-type proposal; van Dyk & Park, 2008), which breaks the coupling of
        :math:`g_j` and :math:`d_j` through :math:`W`; ``"conditional"`` keeps only the draws
        given :math:`W` (Béguin & Glas, 2001), cheaper but slower to mix (DESIGN.md §43.15).
        ``"hmc"`` replaces the whole sweep by one static HMC transition (Neal, 2011) on the
        persons and items jointly, :math:`(\boldsymbol\theta,\log\mathbf a,\mathbf d,
        \mathrm{logit}\,\mathbf g)`, with :math:`W` and the augmentation integrated out, then the
        group moves: the persons and items move together, which removes the person–item
        coupling that limits the other two steps (Liu, Wong & Kong, 1994). The metric and step
        size are adapted during warm-up and fixed afterwards; the number of leapfrog steps is
        random (Bou-Rabee & Sanz-Serna, 2017). One group and one factor only; needs
        ``n_warmup >= 20`` and the default ``item_step`` (DESIGN.md §43.23).
    location_move, scale_move : bool
        Whether to add the location and scale group moves after each sweep. They leave every
        :math:`a_j\theta_i+d_j` unchanged, so the likelihood is invariant and :math:`g_j` does not
        move. The scale move needs more persons than items.
    store_theta : bool
        Keep every draw of the person parameters; otherwise only their posterior means and SDs.
    group : array_like or pandas.Series, optional, shape (n_persons,)
        Group label of each person for a multiple-group model, as in
        :func:`gibbs_probit_2pl` (DESIGN.md §43.13).
    reference_group : hashable, optional
        Label of the reference group; defaults to the first label in order of appearance.
    factors : mapping of str to iterable of item names or callable, optional
        Several factors (DESIGN.md §43.16, §43.18), as in :func:`gibbs_probit_2pl`:
        :math:`P(y_{ij}=1)=g_j+(1-g_j)F(\mathbf a_j^\top\boldsymbol\theta_i+d_j)` with a
        confirmatory pattern of positive free slopes and
        :math:`\boldsymbol\theta_i\sim N(\mathbf 0,\boldsymbol\Phi)`. The indicators
        :math:`W` use every factor; given :math:`W` the several-factor 2PL sweep runs on
        :math:`W`, and the joint step works on the free slopes, :math:`d_j` and
        :math:`\mathrm{logit}\,g_j`. With two or more factors every factor needs at least three
        items. Not with ``group=`` unless ``correlated=False``, nor with ``item_step="asis"``.
    correlated : bool
        With ``factors=``, whether the factor correlations are free (default) or fixed at 0
        (orthogonal factors), as ``Model.with_factors(correlated=)``.
    progress : bool, default True
        Show the warm-up sweeps and the kept draws on ``sys.stderr``, one status line rewritten in
        place and a summary line at the end (DESIGN.md §33.7). Reporting never changes the draws.

    Returns
    -------
    GibbsResult
        Draws with ``g`` (shape (n_chains, n_draws, n_items)) and a :meth:`~GibbsResult.summary`
        with rows ``a``, ``d`` and ``g``; ``settings["model"]`` is ``"3pl"``.

    Raises
    ------
    SpecificationError
        Responses other than 0, 1 or NaN; non-positive counts; the scale move with
        ``n_persons <= n_items`` (with groups as in :func:`gibbs_probit_2pl`); invalid groups;
        invalid ``factors=`` as in :func:`gibbs_probit_2pl`; ``group=`` with correlated factors
        (pass ``correlated=False``); ``guessing_step="hmc"`` with ``group=``, ``factors=``,
        ``n_warmup < 20`` or another ``item_step``.
    IdentificationError
        A confirmatory pattern that is not identified, as in :func:`gibbs_probit_2pl`; with two or
        more factors, a factor with fewer than three items (DESIGN.md §43.18).

    Warns
    -----
    ExperimentalWarning
        Always: this function is experimental.
    """
    warn_user(
        "gibbs_probit_3pl is experimental; its API may change without notice",
        ExperimentalWarning,
    )
    if guessing_step not in ("joint", "conditional", "hmc"):
        raise SpecificationError(
            f"guessing_step must be 'joint', 'conditional' or 'hmc'; got {guessing_step!r}"
        )
    allowed = (
        "collapsed",
        "augmented",
        "asis",
    )
    if item_step not in allowed:
        raise SpecificationError(f"item_step must be one of {allowed}; got {item_step!r}")
    return _run(
        responses,
        logistic=False,
        guessing=True,
        guessing_step=guessing_step,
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
        progress=progress,
        group=group,
        reference_group=reference_group,
        factors=factors,
        correlated=correlated,
    )


def gibbs_logistic_3pl(
    responses: ArrayLike | pd.DataFrame,
    *,
    key: jax.Array,
    n_chains: int = 4,
    n_warmup: int = 1000,
    n_draws: int = 1000,
    thin: int = 1,
    priors: GibbsPriors | None = None,
    item_step: Literal["collapsed", "augmented"] = "collapsed",
    guessing_step: Literal["joint", "conditional", "hmc"] = "joint",
    location_move: bool = True,
    scale_move: bool = True,
    store_theta: bool = False,
    group: ArrayLike | pd.Series | None = None,
    reference_group: Hashable | None = None,
    factors: Mapping[str, Iterable[str] | Callable[[str], bool]] | None = None,
    correlated: bool = True,
    progress: bool = True,
) -> GibbsResult:
    r"""Draw from the posterior of a logistic 3PL by Pólya–Gamma Gibbs sampling.

    Model: :math:`P(y_{ij}=1\mid\theta_i)=g_j+(1-g_j)/(1+e^{-(a_j\theta_i+d_j)})`, the model of
    :class:`~flexpyirt.ThreePL` (upper asymptote 1), with the priors of :class:`GibbsPriors`,
    :math:`g_j\sim\mathrm{Beta}(\alpha_g,\beta_g)` (as :class:`~flexpyirt.priors.BetaPrior` on the
    natural scale). Each sweep draws the latent indicators :math:`W_{ij}` (Béguin & Glas, 2001;
    Sahu, 2002), given which the 2PL part is a logistic regression on :math:`W`, then the
    Pólya–Gamma sweep of :func:`gibbs_logistic_2pl` on :math:`W` (Polson, Scott & Windle, 2013),
    then :math:`g_j` from its Beta conditional, then (by default) the location and scale group
    moves (DESIGN.md §43.15). Missing responses (NaN) are skipped. The lower asymptote is weakly
    identified; its prior matters, and :math:`g_j` mixes more slowly than :math:`a_j` and
    :math:`d_j`.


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
        Priors; ``guessing_alpha`` and ``guessing_beta`` give the Beta prior of :math:`g_j`.
        Defaults to ``GibbsPriors()``.
    item_step : {"collapsed", "augmented"}
        How :math:`(a_j,d_j)` are drawn given the indicators :math:`W`, as in
        :func:`gibbs_logistic_2pl` with :math:`W` in place of :math:`y`: ``"collapsed"`` (default)
        with :math:`\omega` integrated out, ``"augmented"`` given :math:`\omega`.
    guessing_step : {"joint", "conditional", "hmc"}
        ``"joint"`` (default) follows the draws given :math:`W` by an independence Metropolis step
        on :math:`(a_j,d_j,\mathrm{logit}\,g_j)` with :math:`W` and the augmentation integrated
        out (Laplace-type proposal; van Dyk & Park, 2008), which breaks the coupling of
        :math:`g_j` and :math:`d_j` through :math:`W`; ``"conditional"`` keeps only the draws
        given :math:`W` (Béguin & Glas, 2001), cheaper but slower to mix (DESIGN.md §43.15).
        ``"hmc"`` replaces the whole sweep by one static HMC transition (Neal, 2011) on the
        persons and items jointly, :math:`(\boldsymbol\theta,\log\mathbf a,\mathbf d,
        \mathrm{logit}\,\mathbf g)`, with :math:`W` and the augmentation integrated out, then the
        group moves: the persons and items move together, which removes the person–item
        coupling that limits the other two steps (Liu, Wong & Kong, 1994). The metric and step
        size are adapted during warm-up and fixed afterwards; the number of leapfrog steps is
        random (Bou-Rabee & Sanz-Serna, 2017). One group and one factor only; needs
        ``n_warmup >= 20`` and the default ``item_step`` (DESIGN.md §43.23).
    location_move, scale_move : bool
        Whether to add the location and scale group moves after each sweep. They leave every
        :math:`a_j\theta_i+d_j` unchanged, so the likelihood is invariant and :math:`g_j` does not
        move. The scale move needs more persons than items.
    store_theta : bool
        Keep every draw of the person parameters; otherwise only their posterior means and SDs.
    group : array_like or pandas.Series, optional, shape (n_persons,)
        Group label of each person for a multiple-group model, as in
        :func:`gibbs_probit_2pl` (DESIGN.md §43.13).
    reference_group : hashable, optional
        Label of the reference group; defaults to the first label in order of appearance.
    factors : mapping of str to iterable of item names or callable, optional
        Several factors (DESIGN.md §43.16, §43.18), as in :func:`gibbs_probit_2pl`:
        :math:`P(y_{ij}=1)=g_j+(1-g_j)F(\mathbf a_j^\top\boldsymbol\theta_i+d_j)` with a
        confirmatory pattern of positive free slopes and
        :math:`\boldsymbol\theta_i\sim N(\mathbf 0,\boldsymbol\Phi)`. The indicators
        :math:`W` use every factor; given :math:`W` the several-factor 2PL sweep runs on
        :math:`W`, and the joint step works on the free slopes, :math:`d_j` and
        :math:`\mathrm{logit}\,g_j`. With two or more factors every factor needs at least three
        items. Not with ``group=`` unless ``correlated=False``, nor with ``item_step="asis"``.
    correlated : bool
        With ``factors=``, whether the factor correlations are free (default) or fixed at 0
        (orthogonal factors), as ``Model.with_factors(correlated=)``.
    progress : bool, default True
        Show the warm-up sweeps and the kept draws on ``sys.stderr``, one status line rewritten in
        place and a summary line at the end (DESIGN.md §33.7). Reporting never changes the draws.

    Returns
    -------
    GibbsResult
        Draws with ``g`` (shape (n_chains, n_draws, n_items)) and a :meth:`~GibbsResult.summary`
        with rows ``a``, ``d`` and ``g``; ``settings["model"]`` is ``"3pl"``.

    Raises
    ------
    SpecificationError
        Responses other than 0, 1 or NaN; non-positive counts; the scale move with
        ``n_persons <= n_items`` (with groups as in :func:`gibbs_probit_2pl`); invalid groups;
        invalid ``factors=`` as in :func:`gibbs_probit_2pl`; ``group=`` with correlated factors
        (pass ``correlated=False``); ``guessing_step="hmc"`` with ``group=``, ``factors=``,
        ``n_warmup < 20`` or another ``item_step``.
    IdentificationError
        A confirmatory pattern that is not identified, as in :func:`gibbs_probit_2pl`; with two or
        more factors, a factor with fewer than three items (DESIGN.md §43.18).

    Warns
    -----
    ExperimentalWarning
        Always: this function is experimental.
    """
    warn_user(
        "gibbs_logistic_3pl is experimental; its API may change without notice",
        ExperimentalWarning,
    )
    if guessing_step not in ("joint", "conditional", "hmc"):
        raise SpecificationError(
            f"guessing_step must be 'joint', 'conditional' or 'hmc'; got {guessing_step!r}"
        )
    allowed = (
        "collapsed",
        "augmented",
    )
    if item_step not in allowed:
        raise SpecificationError(f"item_step must be one of {allowed}; got {item_step!r}")
    return _run(
        responses,
        logistic=True,
        guessing=True,
        guessing_step=guessing_step,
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
        progress=progress,
        group=group,
        reference_group=reference_group,
        factors=factors,
        correlated=correlated,
    )


@contextmanager
def _sampling_line(
    progress: bool, *, n_chains: int, n_warmup: int, n_draws: int, thin: int
) -> Iterator[_gibbs.OnSweep]:
    """Status line for one Gibbs run; yields the static ``on_sweep`` for ``run_chains``.

    It yields ``None`` without progress, or off a terminal where only the summary is written, so
    the traced program is then the one without reporting (DESIGN.md §33.7, §33.8).
    """
    with progress_line("gibbs", enabled=progress) as line:
        if not line.enabled:
            yield None
            return
        if line.live:
            line.update(f"compiling  {n_chains} chain{'s' if n_chains > 1 else ''}", force=True)
            with gibbs_reporter(
                line, n_chains=n_chains, n_warmup=n_warmup, n_draws=n_draws, thin=thin
            ):
                yield gibbs_sweep
        else:
            yield None
        line.close(
            f"{n_chains} x ({n_warmup} warm-up + {n_draws * thin} sweeps), {n_draws} draws kept"
            " per chain"
        )


@full_precision
def _run(
    responses: ArrayLike | pd.DataFrame,
    *,
    logistic: bool,
    common_slope: bool = False,
    graded: bool = False,
    n_categories: int | Sequence[int] | None = None,
    guessing: bool = False,
    guessing_step: str = "joint",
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
    factors: Mapping[str, Iterable[str] | Callable[[str], bool]] | int | None = None,
    correlated: bool = True,
    rotation: str = "oblimin",
    rotation_options: Mapping[str, Any] | None = None,
    progress: bool = True,
) -> GibbsResult:
    check_precision()
    check_progress(progress)
    for name, value in (("n_chains", n_chains), ("n_draws", n_draws), ("thin", thin)):
        if not isinstance(value, int) or value < 1:
            raise SpecificationError(f"{name} must be a positive integer; got {value!r}")
    if not isinstance(n_warmup, int) or n_warmup < 0:
        raise SpecificationError(f"n_warmup must be a non-negative integer; got {n_warmup!r}")
    if item_step == "hmc" and n_warmup < _HMC_MIN_WARMUP:
        raise SpecificationError(
            f"item_step='hmc' adapts its step size during warm-up and needs "
            f"n_warmup >= {_HMC_MIN_WARMUP}; got {n_warmup}"
        )
    if item_step == "hmc" and (group is not None or factors is not None):
        # DESIGN.md §43.5: the HMC item step is a comparison on the one-group, one-factor 2PL.
        raise SpecificationError("item_step='hmc' is not available with group or factors")
    if guessing and guessing_step == "hmc":
        # DESIGN.md §43.23: the joint person-item HMC step replaces the whole sweep.
        if n_warmup < _HMC_MIN_WARMUP:
            raise SpecificationError(
                f"guessing_step='hmc' adapts its step size and metric during warm-up and needs "
                f"n_warmup >= {_HMC_MIN_WARMUP}; got {n_warmup}"
            )
        if group is not None or factors is not None:
            raise SpecificationError("guessing_step='hmc' is not available with group or factors")
        if item_step != "collapsed":
            raise SpecificationError(
                f"guessing_step='hmc' updates the items itself; item_step must be left at "
                f"'collapsed'; got {item_step!r}"
            )
    priors = GibbsPriors() if priors is None else priors
    values, names = _prepare_responses(responses, ordinal=graded)
    n_persons, n_items = values.shape
    categories = _prepare_categories(values, n_categories) if graded else None
    slope_mask: NDArray[np.bool_] | None = None
    factor_names: tuple[str, ...] | None = None
    exploratory = isinstance(factors, int) and not isinstance(factors, bool)
    if not exploratory and (rotation != "oblimin" or rotation_options is not None):
        raise SpecificationError(
            "rotation and rotation_options need an exploratory model (factors=K, an integer)"
        )
    if factors is None:
        if not correlated:
            raise SpecificationError("correlated=False needs factors")
    elif exploratory:
        assert isinstance(factors, int)
        slope_mask, factor_names = _prepare_exploratory(
            factors,
            n_items,
            correlated=correlated,
            group=group,
            guessing=guessing,
            item_step=item_step,
            rotation=rotation,
            rotation_options=rotation_options,
        )
    else:
        assert not isinstance(factors, int)
        if item_step == "asis":
            raise SpecificationError("item_step='asis' is not available with factors")
        slope_mask, factor_names = _prepare_factors(factors, names, correlated)
        if guessing and len(factor_names) > 1:
            # DESIGN.md §43.18: the three-indicator rule (Bollen, 1989), a conservative check.
            for factor, count in zip(factor_names, slope_mask.sum(axis=0), strict=True):
                if count < 3:
                    raise IdentificationError(
                        f"factor {factor!r} has {int(count)} item(s); with guessing (the 3PL) "
                        "and several factors every factor needs at least three items"
                    )
    correlated_factors = (
        factor_names is not None and correlated and len(factor_names) > 1 and not exploratory
    )
    if guessing and correlated_factors and group is not None:
        # Each piece is tested on its own (DESIGN.md §43.18, §43.19), not the three together.
        raise SpecificationError(
            "guessing (the 3PL) with correlated factors and several groups is not available yet; "
            "pass correlated=False (orthogonal factors)"
        )
    # The scale moves need more persons (reference persons with groups) than free slopes on
    # each factor (DESIGN.md §43.5, §43.13, §43.16).
    if common_slope:
        n_slopes = 1
    elif slope_mask is None:
        n_slopes = n_items
    else:
        n_slopes = int(slope_mask.sum(axis=0).max())
    slopes_text = "items" if slope_mask is None else "free slopes on a factor"
    codes: NDArray[np.int32] | None = None
    group_names: tuple[Hashable, ...] | None = None
    if group is None:
        if reference_group is not None:
            raise SpecificationError("reference_group needs group")
    else:
        codes, group_names = _prepare_groups(group, n_persons, reference_group)
    if codes is not None and group_names is not None:
        n_reference = int(np.sum(codes == 0))
        if scale_move and n_reference + 2 * (len(group_names) - 1) <= n_slopes:
            raise SpecificationError(
                "the scale move needs more reference-group persons plus twice the focal groups "
                f"than {slopes_text}; got {n_reference} reference persons, "
                f"{len(group_names) - 1} focal groups and {n_slopes} {slopes_text} "
                "(pass scale_move=False)"
            )
    elif common_slope:
        if scale_move and n_persons < 2:
            raise SpecificationError(
                f"the scale move needs at least two persons; got {n_persons} "
                "(pass scale_move=False)"
            )
    elif scale_move and n_persons <= n_slopes:
        raise SpecificationError(
            f"the scale move needs more persons than {slopes_text}; got {n_persons} persons and "
            f"{n_slopes} {slopes_text} (pass scale_move=False)"
        )
    mask = ~np.isnan(values)
    data = _gibbs.Data(
        y=jnp.asarray(np.where(mask, values, 0.0)), mask=jnp.asarray(mask.astype(np.float64))
    )
    threshold_mask: NDArray[np.bool_] | None = None
    if categories is not None:
        width = max(categories) - 1
        threshold_mask = np.arange(width)[None, :] < (np.asarray(categories) - 1)[:, None]
        data = data._replace(threshold_mask=jnp.asarray(threshold_mask.astype(np.float64)))
    if slope_mask is not None:
        data = data._replace(slope_mask=jnp.asarray(slope_mask.astype(np.float64)))
    prior = _gibbs.Prior(
        # The exploratory prior is rotation invariant: mean 0, no truncation (DESIGN.md §43.17).
        slope_mean=jnp.asarray(0.0 if exploratory else priors.slope_mean, dtype=float),
        slope_sd=jnp.asarray(priors.slope_sd, dtype=float),
        intercept_mean=jnp.asarray(priors.intercept_mean, dtype=float),
        intercept_sd=jnp.asarray(priors.intercept_sd, dtype=float),
    )
    if correlated_factors:
        prior = prior._replace(
            correlation_concentration=jnp.asarray(priors.correlation_concentration, dtype=float)
        )
    n_groups = 1
    if codes is not None and group_names is not None:
        n_groups = len(group_names)
        data = data._replace(
            group=jnp.asarray(codes),
            group_size=jnp.asarray(np.bincount(codes, minlength=n_groups), dtype=float),
        )
        prior = prior._replace(
            group_mean_mean=jnp.asarray(priors.group_mean_mean, dtype=float),
            group_mean_sd=jnp.asarray(priors.group_mean_sd, dtype=float),
            group_sd_mean=jnp.asarray(priors.group_sd_mean, dtype=float),
            group_sd_sd=jnp.asarray(priors.group_sd_sd, dtype=float),
        )
    guessing_mean: float | None = None
    if guessing:
        prior = prior._replace(
            guessing_alpha=jnp.asarray(priors.guessing_alpha, dtype=float),
            guessing_beta=jnp.asarray(priors.guessing_beta, dtype=float),
        )
        guessing_mean = priors.guessing_alpha / (priors.guessing_alpha + priors.guessing_beta)
    key_init, key_run = jax.random.split(key)
    inits = _initial_states(
        key_init,
        values,
        n_chains,
        logistic,
        common_slope,
        n_groups,
        categories,
        guessing_mean,
        slope_mask=slope_mask,
        correlated=correlated_factors,
    )
    moves = _gibbs.Moves(
        location=location_move,
        scale=scale_move,
        collapsed_items=item_step == "collapsed",
        interweave=item_step == "asis",
        logistic=logistic,
        common_slope=common_slope,
        graded=graded,
        joint_guessing=guessing_step == "joint",
        factors=slope_mask is not None,
        unconstrained_slopes=exploratory,
    )
    with _sampling_line(
        progress, n_chains=n_chains, n_warmup=n_warmup, n_draws=n_draws, thin=thin
    ) as on_sweep:
        hmc_settings: dict[str, object] = {}
        if guessing and guessing_step == "hmc":
            joint_settings = _gibbs_joint_hmc.JointHMCSettings()
            out, joint_tuning = _gibbs_joint_hmc.run_chains(
                jax.random.split(key_run, n_chains),
                inits,
                data,
                prior,
                n_warmup=n_warmup,
                n_draws=n_draws,
                thin=thin,
                moves=moves,
                settings=joint_settings,
                store_theta=store_theta,
                on_sweep=on_sweep,
            )
            joint_step = np.asarray(joint_tuning.step_size)
            hmc_settings = {
                "hmc_step_size": joint_step,
                "hmc_leapfrog_steps": np.asarray(
                    _gibbs_joint_hmc.mean_leapfrog_steps(joint_step, joint_settings)
                ),
            }
        elif item_step == "hmc":
            out, tuning = _gibbs_hmc.run_chains(
                jax.random.split(key_run, n_chains),
                inits,
                data,
                prior,
                n_warmup=n_warmup,
                n_draws=n_draws,
                thin=thin,
                moves=moves,
                settings=_gibbs_hmc.HMCSettings(),
                store_theta=store_theta,
                on_sweep=on_sweep,
            )
            step_size = np.asarray(tuning.step_size)
            hmc_settings = {
                "hmc_step_size": step_size,
                "hmc_leapfrog_steps": np.asarray(
                    _gibbs_hmc.leapfrog_steps(step_size, _gibbs_hmc.HMCSettings())
                ),
            }
        else:
            out = _gibbs.run_chains(
                jax.random.split(key_run, n_chains),
                inits,
                data,
                prior,
                n_warmup=n_warmup,
                n_draws=n_draws,
                thin=thin,
                moves=moves,
                store_theta=store_theta,
                on_sweep=on_sweep,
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
    d_draws = np.asarray(out.d)
    if threshold_mask is not None:
        d_draws = np.where(threshold_mask[None, None], d_draws, np.nan)
    theta_draws = None if out.theta is None else np.asarray(out.theta)
    factor_correlation = None if out.correlation is None else np.asarray(out.correlation)
    loadings: NDArray[np.float64] | None = None
    communality: NDArray[np.float64] | None = None
    if exploratory:
        aligned = _gibbs_exploratory.rotate_and_align(
            a_draws,
            scale=_gibbs_exploratory.LOGISTIC_SCALE if logistic else 1.0,
            rotation=rotation,
            rotation_options=rotation_options,
        )
        if aligned.n_unconverged:
            warn_user(
                f"the rotation did not converge for {aligned.n_unconverged} of "
                f"{n_chains * n_draws} draws",
                ConvergenceWarning,
            )
        a_draws, loadings, communality = aligned.slopes, aligned.loadings, aligned.communality
        factor_correlation = aligned.phi if aligned.oblique else None
        # The kernel's running person moments are in the sampling orientation (§43.17).
        if theta_draws is None:
            grand = np.full((n_persons, slope_mask.shape[1]), np.nan)  # type: ignore[union-attr]
            theta_sd = grand.copy()
        else:
            theta_draws = np.einsum("cdnk,cdkm->cdnm", theta_draws, aligned.person_transform)
            flat = theta_draws.reshape(-1, n_persons, theta_draws.shape[-1])
            grand = flat.mean(axis=0)
            theta_sd = flat.std(axis=0, ddof=1) if flat.shape[0] > 1 else np.zeros_like(grand)
    return GibbsResult(
        item_names=names,
        a=a_draws,
        d=d_draws,
        theta_mean=grand,
        theta_sd=theta_sd,
        theta=theta_draws,
        scale_acceptance=np.asarray(out.acceptance[:, 0]),
        item_acceptance=np.asarray(out.acceptance[:, 1]),
        priors=priors,
        latent_sd=latent_sd,
        group_names=group_names,
        group_mean=None if out.group_mean is None else np.asarray(out.group_mean),
        group_sd=None if out.group_sd is None else np.asarray(out.group_sd),
        group_sd_acceptance=None if group_names is None else np.asarray(out.acceptance[:, 2]),
        n_categories=categories,
        g=None if out.g is None else np.asarray(out.g),
        factor_names=factor_names,
        slope_mask=slope_mask,
        factor_correlation=factor_correlation,
        loadings=loadings,
        communality=communality,
        correlation_acceptance=np.asarray(out.acceptance[:, 3]) if correlated_factors else None,
        settings={
            "model": (
                "graded" if graded else "rasch" if common_slope else "3pl" if guessing else "2pl"
            ),
            "link": "logit" if logistic else "probit",
            "n_warmup": n_warmup,
            "n_draws": n_draws,
            "thin": thin,
            "item_step": item_step,
            "location_move": location_move,
            "scale_move": scale_move,
            "n_groups": n_groups,
            **({"guessing_step": guessing_step} if guessing else {}),
            "n_factors": 1 if factor_names is None else len(factor_names),
            "correlated": correlated_factors,
            **({"exploratory": True, "rotation": rotation} if exploratory else {}),
            **hmc_settings,
        },
    )


INTERCEPT_NAME = "(intercept)"
"""Name of the column of ones that ``intercept=True`` prepends to the item covariates."""


def _prepare_covariates(
    item_covariates: ArrayLike | pd.DataFrame, names: tuple[str, ...], intercept: bool
) -> tuple[NDArray[np.float64], tuple[str, ...]]:
    """Return the covariate matrix in the order of the response columns, and its column names."""
    if isinstance(item_covariates, pd.DataFrame):
        index = names_of(item_covariates.index, what="item_covariates index", noun="item")
        if len(set(index)) != len(index):
            raise SpecificationError("item_covariates has an item in more than one row")
        unknown = sorted(set(index) - set(names))
        missing = [n for n in names if n not in set(index)]
        if unknown or missing:
            raise SpecificationError(
                "item_covariates must have one row per item, indexed by item name; "
                f"unknown {unknown}, missing {missing}"
            )
        frame = item_covariates.copy()
        frame.index = index
        frame = frame.loc[list(names)]
        columns = tuple(names_of(frame.columns, what="item_covariates columns", noun="covariate"))
        matrix = to_float_array(
            frame, what="item_covariates", columns=[f"Item covariate {c!r}" for c in columns]
        )
    else:
        matrix = to_float_array(item_covariates, what="item_covariates")
        if matrix.ndim == 1:
            matrix = matrix[:, None]
        if matrix.ndim != 2 or matrix.shape[0] != len(names):
            raise SpecificationError(
                f"item_covariates must have one row per item ({len(names)}); got shape "
                f"{matrix.shape}"
            )
        columns = tuple(f"x{k + 1}" for k in range(matrix.shape[1]))
    if not np.all(np.isfinite(matrix)):
        raise SpecificationError("item_covariates must be finite")
    if intercept:
        if INTERCEPT_NAME in columns:
            raise SpecificationError(f"item_covariates already has a column {INTERCEPT_NAME!r}")
        matrix = np.column_stack([np.ones(len(names)), matrix])
        columns = (INTERCEPT_NAME, *columns)
    if matrix.shape[1] == 0:
        raise SpecificationError("item_covariates has no columns and intercept=False")
    if np.linalg.matrix_rank(matrix) < matrix.shape[1]:
        raise IdentificationError(
            "the item covariates (with the intercept) must have full column rank"
        )
    return matrix, columns


@full_precision
def _run_hierarchical(
    responses: ArrayLike | pd.DataFrame,
    item_covariates: ArrayLike | pd.DataFrame,
    *,
    intercept: bool,
    logistic: bool,
    key: jax.Array,
    n_chains: int,
    n_warmup: int,
    n_draws: int,
    thin: int,
    priors: GibbsPriors | None,
    location_move: bool,
    scale_move: bool,
    store_theta: bool,
    progress: bool = True,
) -> GibbsResult:
    """2PL with the hierarchical item prior of DESIGN.md §49."""
    check_precision()
    check_progress(progress)
    for name, value in (("n_chains", n_chains), ("n_draws", n_draws), ("thin", thin)):
        if not isinstance(value, int) or value < 1:
            raise SpecificationError(f"{name} must be a positive integer; got {value!r}")
    if not isinstance(n_warmup, int) or n_warmup < 0:
        raise SpecificationError(f"n_warmup must be a non-negative integer; got {n_warmup!r}")
    priors = GibbsPriors() if priors is None else priors
    values, names = _prepare_responses(responses)
    n_items = values.shape[1]
    covariates, covariate_names = _prepare_covariates(item_covariates, names, intercept)
    if covariates.shape[1] >= n_items:
        raise IdentificationError(
            f"the hierarchical prior needs more items ({n_items}) than covariates "
            f"({covariates.shape[1]}, the intercept included)"
        )
    mask = ~np.isnan(values)
    data = _gibbs.Data(
        y=jnp.asarray(np.where(mask, values, 0.0)), mask=jnp.asarray(mask.astype(np.float64))
    )
    scale = np.diag([priors.covariance_scale_log_slope, priors.covariance_scale_difficulty])
    prior = _gibbs_hierarchical.Prior(
        covariates=jnp.asarray(covariates, dtype=float),
        coefficient_precision=jnp.asarray(1.0 / priors.coefficient_sd**2, dtype=float),
        covariance_df=jnp.asarray(priors.covariance_df, dtype=float),
        covariance_scale=jnp.asarray(scale, dtype=float),
    )
    key_init, key_run = jax.random.split(key)
    start = _initial_states(key_init, values, n_chains, logistic)
    u0 = np.log(np.asarray(start.a))
    b0 = -np.asarray(start.d) / np.asarray(start.a)
    xi0 = np.stack([u0, b0], axis=-1)
    coefficients0 = np.stack(
        [np.linalg.lstsq(covariates, xi0[c], rcond=None)[0] for c in range(n_chains)]
    )
    covariance0 = np.broadcast_to(
        scale / max(priors.covariance_df - 3.0, 1.0), (n_chains, 2, 2)
    ).copy()
    inits = _gibbs_hierarchical.State(
        theta=start.theta,
        u=jnp.asarray(u0),
        b=jnp.asarray(b0),
        coefficients=jnp.asarray(coefficients0),
        covariance=jnp.asarray(covariance0),
    )
    moves = _gibbs_hierarchical.Moves(location=location_move, scale=scale_move, logistic=logistic)
    with _sampling_line(
        progress, n_chains=n_chains, n_warmup=n_warmup, n_draws=n_draws, thin=thin
    ) as on_sweep:
        out = _gibbs_hierarchical.run_chains(
            jax.random.split(key_run, n_chains),
            inits,
            data,
            prior,
            n_warmup=n_warmup,
            n_draws=n_draws,
            thin=thin,
            moves=moves,
            store_theta=store_theta,
            on_sweep=on_sweep,
        )
    chain_means = np.asarray(out.theta_mean)
    grand = chain_means.mean(axis=0)
    total = n_chains * n_draws
    pooled_ss = np.asarray(out.theta_m2).sum(axis=0) + n_draws * ((chain_means - grand) ** 2).sum(
        axis=0
    )
    return GibbsResult(
        item_names=names,
        a=np.asarray(out.a),
        d=np.asarray(out.d),
        theta_mean=grand,
        theta_sd=np.sqrt(pooled_ss / max(total - 1, 1)),
        theta=None if out.theta is None else np.asarray(out.theta),
        scale_acceptance=np.asarray(out.acceptance[:, 0]),
        item_acceptance=np.asarray(out.acceptance[:, 1]),
        priors=priors,
        covariate_names=covariate_names,
        covariates=covariates,
        coefficients=np.asarray(out.coefficients),
        item_covariance=np.asarray(out.covariance),
        settings={
            "model": "2pl",
            "link": "logit" if logistic else "probit",
            "n_warmup": n_warmup,
            "n_draws": n_draws,
            "thin": thin,
            "item_step": "collapsed",
            "location_move": location_move,
            "scale_move": scale_move,
            "n_groups": 1,
            "n_factors": 1,
            "correlated": False,
            "item_covariates": True,
        },
    )
