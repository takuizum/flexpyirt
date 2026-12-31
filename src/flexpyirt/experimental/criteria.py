r"""Model evaluation criteria from a pointwise log-likelihood (DESIGN.md §54.7, §54.9).

WAIC, PSIS-LOO and the marginal DIC of one model; the difference of elpd between models with its
standard error, and stacking and pseudo-BMA+ weights. All start from the array of
:meth:`~flexpyirt.experimental.GibbsResult.person_loglik`, shape
``(n_chains, n_draws, n_persons)``: the log *marginal* likelihood of each person at each posterior
draw. The unit of prediction is then a person, and the criteria estimate the expected log
predictive density of the responses of a new person (Merkle, Furr & Rabe-Hesketh, 2019). Plain
NumPy and SciPy, outside jit; ArviZ is not needed.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import Bounds, LinearConstraint, minimize
from scipy.special import logsumexp, softmax

from flexpyirt._warnings import warn_user
from flexpyirt.errors import ConvergenceWarning, FlexpyirtWarning, SpecificationError
from flexpyirt.experimental.diagnostics import ess_basic

__all__ = [
    "DicResult",
    "PsisLooResult",
    "WaicResult",
    "compare_elpd",
    "dic",
    "pareto_k_threshold",
    "pseudo_bma_plus_weights",
    "psis_loo",
    "stacking_weights",
    "waic",
]

_Float = NDArray[np.float64]

_MIN_TAIL = 5
"""Fewest tail draws for the generalized Pareto fit; with fewer the ratios are left as they are."""

_PRIOR_DRAWS = 10
"""Weight, in draws, of the prior shrinking the Pareto shape to 0.5 (Vehtari et al., 2024)."""


@dataclass(frozen=True)
class WaicResult:
    r"""The widely applicable information criterion (Watanabe, 2010).

    Attributes
    ----------
    elpd : float
        :math:`\widehat{\mathrm{elpd}}_\text{WAIC}=\mathrm{lppd}-p_\text{WAIC}`, the estimated
        expected log pointwise predictive density (larger is better).
    elpd_se : float
        Its standard error, :math:`\sqrt{N\operatorname{Var}_i(\widehat{\mathrm{elpd}}_i)}`.
    p_waic : float
        Effective number of parameters: the sum over persons of the posterior variance of the
        log-likelihood.
    lppd : float
        Log pointwise predictive density, :math:`\sum_i\log\frac1S\sum_se^{\ell_{si}}`.
    waic : float
        :math:`-2\,\widehat{\mathrm{elpd}}`, on the scale of the deviance (smaller is better).
    waic_se : float
        Standard error of ``waic`` (twice ``elpd_se``).
    elpd_pointwise, p_waic_pointwise : numpy.ndarray, shape (n_persons,)
        The contribution of each person.
    """

    elpd: float
    elpd_se: float
    p_waic: float
    lppd: float
    waic: float
    waic_se: float
    elpd_pointwise: _Float
    p_waic_pointwise: _Float


@dataclass(frozen=True)
class PsisLooResult:
    r"""Leave-one-out cross-validation by Pareto smoothed importance sampling.

    Attributes
    ----------
    elpd : float
        :math:`\widehat{\mathrm{elpd}}_\text{LOO}`, the estimated expected log pointwise
        predictive density of a person left out (larger is better).
    elpd_se : float
        Its standard error, :math:`\sqrt{N\operatorname{Var}_i(\widehat{\mathrm{elpd}}_i)}`.
    p_loo : float
        Effective number of parameters, :math:`\mathrm{lppd}-\widehat{\mathrm{elpd}}`.
    lppd : float
        Log pointwise predictive density, :math:`\sum_i\log\frac1S\sum_se^{\ell_{si}}`.
    looic : float
        :math:`-2\,\widehat{\mathrm{elpd}}`, on the scale of the deviance (smaller is better).
    looic_se : float
        Standard error of ``looic`` (twice ``elpd_se``).
    elpd_pointwise : numpy.ndarray, shape (n_persons,)
        The contribution of each person.
    pareto_k : numpy.ndarray, shape (n_persons,)
        Shape :math:`\hat k` of the generalized Pareto distribution fitted to the largest
        importance ratios of each person. Up to ``pareto_k_threshold`` the estimate for that
        person is reliable (Vehtari et al., 2024); above it the person is influential and the
        estimate may be too optimistic. ``inf`` when there were too few distinct tail draws to
        fit; 0 for a person whose log-likelihood is the same at every draw (no responses).
    pareto_k_threshold : float
        :math:`\min(1-1/\log_{10}S,\,0.7)` for the :math:`S` draws of the run
        (:func:`pareto_k_threshold`): 0.7 from about 2,200 draws, lower with fewer.
    """

    elpd: float
    elpd_se: float
    p_loo: float
    lppd: float
    looic: float
    looic_se: float
    elpd_pointwise: _Float
    pareto_k: _Float
    pareto_k_threshold: float

    @property
    def n_high_pareto_k(self) -> int:
        r"""Number of persons whose :math:`\hat k` is above ``pareto_k_threshold``."""
        return int(np.sum(self.pareto_k > self.pareto_k_threshold))


@dataclass(frozen=True)
class DicResult:
    r"""The marginal deviance information criterion (Spiegelhalter et al., 2002).

    Smaller is better for ``dic_v`` and ``dic_d``. Neither penalty is the default: both are
    reported. Both DIC are the deviance at the plug-in point plus twice the penalty, so both
    need ``log_likelihood_at_mean``.

    Attributes
    ----------
    mean_deviance : float
        :math:`\bar D=-\frac2S\sum_s\ell_s`, the posterior mean of the deviance
        :math:`D(\boldsymbol\eta)=-2\sum_i\log p(\mathbf y_i\mid\boldsymbol\eta)`.
    p_v : float
        :math:`p_V=\frac12\operatorname{Var}_s(D(\boldsymbol\eta^{(s)}))=2\operatorname{Var}_s(\ell_s)`
        (Gelman, Hwang & Vehtari, 2014): from the draws alone, never negative.
    dic_v : float or None
        :math:`D(\bar{\boldsymbol\eta})+2p_V` (Gelman, Hwang & Vehtari, 2014; ``calc_IC`` of the
        R package bleval with ``p_dic_version = 2``). ``None`` without the plug-in point. It is
        not ``mean_deviance + p_v`` (the DIC that R2jags reports), which is smaller by
        :math:`p_V-p_D`.
    deviance_at_mean : float or None
        :math:`D(\bar{\boldsymbol\eta})`, the deviance at the plug-in point; ``None`` when
        ``log_likelihood_at_mean`` was not given.
    p_d : float or None
        :math:`p_D=\bar D-D(\bar{\boldsymbol\eta})`; it can be negative. ``None`` without the
        plug-in point.
    dic_d : float or None
        :math:`\bar D+p_D=D(\bar{\boldsymbol\eta})+2p_D`. ``None`` without the plug-in point.
    """

    mean_deviance: float
    p_v: float
    dic_v: float | None
    deviance_at_mean: float | None
    p_d: float | None
    dic_d: float | None


def _as_log_likelihood(log_likelihood: ArrayLike) -> _Float:
    """Return the array as ``(n_chains, n_draws, n_persons)`` float64, validated."""
    values = np.asarray(log_likelihood, dtype=np.float64)
    if values.ndim != 3:
        raise SpecificationError(
            "log_likelihood must have shape (n_chains, n_draws, n_persons), as returned by "
            f"GibbsResult.person_loglik(); got shape {values.shape}"
        )
    if values.shape[0] * values.shape[1] < 2 or values.shape[2] < 1:
        raise SpecificationError(
            f"log_likelihood needs at least two draws and one person; got shape {values.shape}"
        )
    if not np.all(np.isfinite(values)):
        raise SpecificationError("log_likelihood must be finite")
    return values


def _standard_error(pointwise: _Float) -> float:
    n = pointwise.shape[0]
    return float(np.sqrt(n * np.var(pointwise, ddof=1))) if n > 1 else float("nan")


def _lppd(draws: _Float) -> _Float:
    """``(n_persons,)`` log mean predictive density from ``(S, n_persons)`` log-likelihoods."""
    out: _Float = logsumexp(draws, axis=0) - np.log(draws.shape[0])
    return out


def waic(log_likelihood: ArrayLike) -> WaicResult:
    r"""Return the WAIC of a pointwise log-likelihood.

    .. math::
        \mathrm{lppd}_i=\log\frac1S\sum_se^{\ell_{si}},\qquad
        p_{\mathrm{WAIC},i}=\operatorname{Var}_s(\ell_{si}),\qquad
        \widehat{\mathrm{elpd}}_i=\mathrm{lppd}_i-p_{\mathrm{WAIC},i},

    with the sample variance over the :math:`S` draws, and
    :math:`\mathrm{WAIC}=-2\sum_i\widehat{\mathrm{elpd}}_i` (Watanabe, 2010; Gelman, Hwang &
    Vehtari, 2014).

    Parameters
    ----------
    log_likelihood : array_like, shape (n_chains, n_draws, n_persons)
        :meth:`GibbsResult.person_loglik`.

    Returns
    -------
    WaicResult

    Raises
    ------
    SpecificationError
        If the array does not have three axes, has fewer than two draws, or is not finite.
    """
    values = _as_log_likelihood(log_likelihood)
    draws = values.reshape(-1, values.shape[2])
    lppd = _lppd(draws)
    p_pointwise = np.var(draws, axis=0, ddof=1)
    elpd_pointwise = lppd - p_pointwise
    elpd = float(elpd_pointwise.sum())
    elpd_se = _standard_error(elpd_pointwise)
    return WaicResult(
        elpd=elpd,
        elpd_se=elpd_se,
        p_waic=float(p_pointwise.sum()),
        lppd=float(lppd.sum()),
        waic=-2.0 * elpd,
        waic_se=2.0 * elpd_se,
        elpd_pointwise=elpd_pointwise,
        p_waic_pointwise=p_pointwise,
    )


def _generalized_pareto_fit(tail: _Float) -> tuple[float, float]:
    r"""Fit a generalized Pareto distribution to sorted positive exceedances.

    The empirical Bayes estimate of Zhang & Stephens (2009): with :math:`b=k/\sigma`, the profile
    likelihood :math:`n(\log(-b/\bar k(b))-\bar k(b)-1)`,
    :math:`\bar k(b)=\frac1n\sum_i\log(1-bx_i)`, is averaged over
    :math:`m=30+\lfloor\sqrt n\rfloor` quadrature points of their data-dependent prior,
    :math:`\hat b=\sum_jw_jb_j`, :math:`\hat k=\bar k(\hat b)`, :math:`\hat\sigma=-\hat k/\hat b`.
    :math:`\hat k` is then shrunk towards 0.5 with the weight of 10 draws (Vehtari, Simpson,
    Gelman, Yao & Gabry, 2024).

    Returns
    -------
    k, sigma : float
        Shape (in the sign convention where a heavier tail has a larger ``k``) and scale.
    """
    n = tail.shape[0]
    n_points = 30 + int(np.sqrt(n))
    points = 1.0 - np.sqrt(n_points / (np.arange(1, n_points + 1) - 0.5))
    points = points / (3.0 * tail[int(n / 4.0 + 0.5) - 1]) + 1.0 / tail[-1]
    shapes = np.mean(np.log1p(-points[:, None] * tail[None, :]), axis=1)
    profile = n * (np.log(-points / shapes) - shapes - 1.0)
    weights = np.exp(profile - logsumexp(profile))
    keep = weights >= 10.0 * np.finfo(np.float64).eps
    weights, points = weights[keep], points[keep]
    weights = weights / weights.sum()
    b = float(np.sum(points * weights))
    k = float(np.mean(np.log1p(-b * tail)))
    sigma = -k / b
    k = (n * k + _PRIOR_DRAWS * 0.5) / (n + _PRIOR_DRAWS)
    return k, sigma


def _generalized_pareto_quantile(p: _Float, k: float, sigma: float) -> _Float:
    r"""Quantile function :math:`\sigma((1-p)^{-k}-1)/k` (:math:`-\sigma\log(1-p)` at ``k = 0``)."""
    if abs(k) < 1e-12:
        out: _Float = -sigma * np.log1p(-p)
    else:
        out = sigma * np.expm1(-k * np.log1p(-p)) / k
    return out


def _smoothed_log_weights(log_ratios: _Float, relative_efficiency: float) -> tuple[_Float, float]:
    r"""Pareto smooth the importance ratios of one person (Vehtari et al., 2024).

    The :math:`M=\min(\lceil0.2S\rceil,\lceil3\sqrt{S/r_\text{eff}}\rceil)` largest ratios are
    replaced by the expected order statistics :math:`F^{-1}((z-1/2)/M)` of the generalized Pareto
    distribution fitted to their exceedances over the largest ratio outside the tail, and
    truncated at the largest raw ratio.

    Returns
    -------
    log_weights : (S,) numpy.ndarray
        Normalized log weights.
    k : float
        The fitted shape, ``inf`` when fewer than 5 draws exceed the cutoff, 0 when the ratios
        are all equal.
    """
    n = log_ratios.shape[0]
    shifted = log_ratios - log_ratios.max()
    if np.ptp(shifted) == 0.0:
        return np.full(n, -np.log(n)), 0.0
    tail_length = int(min(np.ceil(0.2 * n), np.ceil(3.0 * np.sqrt(n / relative_efficiency))))
    order = np.argsort(shifted, kind="stable")
    cutoff = max(shifted[order[-tail_length - 1]], np.log(np.finfo(np.float64).tiny))
    in_tail = np.flatnonzero(shifted > cutoff)
    k = float("inf")
    if in_tail.shape[0] >= _MIN_TAIL:
        tail_order = np.argsort(shifted[in_tail], kind="stable")
        exceedances = np.exp(shifted[in_tail][tail_order]) - np.exp(cutoff)
        k, sigma = _generalized_pareto_fit(exceedances)
        if np.isfinite(k):
            probabilities = (np.arange(in_tail.shape[0]) + 0.5) / in_tail.shape[0]
            smoothed = _generalized_pareto_quantile(probabilities, k, sigma) + np.exp(cutoff)
            shifted = shifted.copy()
            shifted[in_tail[tail_order]] = np.minimum(np.log(smoothed), 0.0)
        else:
            k = float("inf")
    return shifted - logsumexp(shifted), k


def _relative_efficiency(values: _Float) -> _Float:
    r"""``(n_persons,)`` :math:`\mathrm{ESS}(e^{\ell_{si}})/S`, at most 1; 1 with one chain."""
    n_chains, n_draws, n_persons = values.shape
    out = np.ones(n_persons)
    if n_chains == 1:
        return out
    for person in range(n_persons):
        likelihood = np.exp(values[:, :, person] - values[:, :, person].max())
        ess = ess_basic(likelihood)
        if np.isfinite(ess):
            out[person] = min(ess / (n_chains * n_draws), 1.0)
    return out


def psis_loo(
    log_likelihood: ArrayLike, *, relative_efficiency: float | None = None
) -> PsisLooResult:
    r"""Return the leave-one-out cross-validation estimate by Pareto smoothed importance sampling.

    For each person :math:`i` the importance ratios of the draws are
    :math:`r_s=1/p(\mathbf y_i\mid\boldsymbol\eta^{(s)})=e^{-\ell_{si}}`; their largest values are
    smoothed with a generalized Pareto distribution and

    .. math::
        \widehat{\mathrm{elpd}}_i=\log\frac{\sum_s\tilde w_se^{\ell_{si}}}{\sum_s\tilde w_s}

    with the smoothed weights :math:`\tilde w_s` (Vehtari, Gelman & Gabry, 2017; Vehtari,
    Simpson, Gelman, Yao & Gabry, 2024; the generalized Pareto fit of Zhang & Stephens, 2009).
    No model is refitted.

    Parameters
    ----------
    log_likelihood : array_like, shape (n_chains, n_draws, n_persons)
        :meth:`GibbsResult.person_loglik`.
    relative_efficiency : float, optional
        Relative efficiency :math:`r_\text{eff}` of the draws, which sets the number of smoothed
        ratios. By default it is computed for each person as the effective sample size of
        :math:`e^{\ell_{si}}` (:func:`~flexpyirt.experimental.ess_basic`) over the number of
        draws, at most 1. A number in :math:`(0, 1]` is used for every person.

    Returns
    -------
    PsisLooResult
        With ``pareto_k`` per person: values above ``pareto_k_threshold`` mark persons for whom
        the estimate is not reliable. No warning is raised for them.

    Raises
    ------
    SpecificationError
        If the array does not have three axes, has fewer than two draws, or is not finite, or if
        ``relative_efficiency`` is not in :math:`(0, 1]`.
    """
    values = _as_log_likelihood(log_likelihood)
    n_persons = values.shape[2]
    if relative_efficiency is None:
        efficiency = _relative_efficiency(values)
    else:
        if isinstance(relative_efficiency, bool) or not 0.0 < float(relative_efficiency) <= 1.0:
            raise SpecificationError(
                f"relative_efficiency must be in (0, 1]; got {relative_efficiency!r}"
            )
        efficiency = np.full(n_persons, float(relative_efficiency))
    draws = values.reshape(-1, n_persons)
    elpd_pointwise = np.empty(n_persons)
    pareto_k = np.empty(n_persons)
    for person in range(n_persons):
        log_weights, pareto_k[person] = _smoothed_log_weights(
            -draws[:, person], float(efficiency[person])
        )
        elpd_pointwise[person] = logsumexp(log_weights + draws[:, person])
    lppd = float(_lppd(draws).sum())
    elpd = float(elpd_pointwise.sum())
    elpd_se = _standard_error(elpd_pointwise)
    return PsisLooResult(
        elpd=elpd,
        elpd_se=elpd_se,
        p_loo=lppd - elpd,
        lppd=lppd,
        looic=-2.0 * elpd,
        looic_se=2.0 * elpd_se,
        elpd_pointwise=elpd_pointwise,
        pareto_k=pareto_k,
        pareto_k_threshold=pareto_k_threshold(draws.shape[0]),
    )


def pareto_k_threshold(n_draws: int) -> float:
    r"""Return the largest reliable Pareto :math:`\hat k` for a number of draws.

    .. math::
        \min\!\Big(1-\frac1{\log_{10}S},\;0.7\Big)

    (Vehtari, Simpson, Gelman, Yao & Gabry, 2024): with :math:`S` draws the Pareto smoothed
    estimate is reliable for :math:`\hat k` up to this value. It is 0.7 from about 2,200 draws
    (:math:`S\ge10^{10/3}`), 0.67 for 1,000 and 0.5 for 100.

    Parameters
    ----------
    n_draws : int
        Total number of draws :math:`S` (chains times draws per chain); at least 2.

    Returns
    -------
    float

    Raises
    ------
    SpecificationError
        If ``n_draws`` is not an integer of at least 2.
    """
    if isinstance(n_draws, bool) or not isinstance(n_draws, (int, np.integer)) or n_draws < 2:
        raise SpecificationError(f"n_draws must be an integer of at least 2; got {n_draws!r}")
    return float(min(1.0 - 1.0 / np.log10(n_draws), 0.7))


# ---- marginal DIC -------------------------------------------------------------------------------


def dic(log_likelihood: ArrayLike, *, log_likelihood_at_mean: ArrayLike | None = None) -> DicResult:
    r"""Return the marginal deviance information criterion with both of its penalties.

    With :math:`\ell_s=\sum_i\ell_{si}` the log marginal likelihood of the data at draw
    :math:`s`, :math:`D(\boldsymbol\eta)=-2\sum_i\log p(\mathbf y_i\mid\boldsymbol\eta)` and
    :math:`\bar D=-\frac2S\sum_s\ell_s`,

    .. math::
        p_V=2\operatorname{Var}_s(\ell_s),\qquad
        p_D=\bar D-D(\bar{\boldsymbol\eta}),\qquad
        \mathrm{DIC}=D(\bar{\boldsymbol\eta})+2p

    (Spiegelhalter, Best, Carlin & van der Linde, 2002, for :math:`p_D`; Gelman, Hwang &
    Vehtari, 2014, for :math:`p_V` and for the DIC with it; the sample variance over the
    :math:`S` draws). With :math:`p_D` the DIC is also :math:`\bar D+p_D`. The likelihood
    is the marginal one, so this is the marginal DIC of Merkle, Furr & Rabe-Hesketh (2019),
    whose penalty is of the order of the number of structural parameters.

    :math:`p_V` needs the draws only and does not depend on the parameterization. :math:`p_D`
    needs the log-likelihood at the posterior mean :math:`\bar{\boldsymbol\eta}`, depends on
    the scale on which the mean is taken, and can be negative. Both DIC need the plug-in point.

    DIC scores the prediction from a plug-in estimate, not from the posterior predictive
    distribution, and is not invariant to the parameterization; :func:`waic` and
    :func:`psis_loo` are the criteria to prefer.

    There are two forms of the DIC with :math:`p_V`: :math:`D(\bar{\boldsymbol\eta})+2p_V`
    (Gelman et al., 2014, and ``calc_IC`` of the R package bleval) and :math:`\bar D+p_V` (the
    rule of R2jags, which needs no plug-in point). They differ by :math:`p_V-p_D`. ``dic_v`` is
    the first; the second is ``mean_deviance + p_v``. :math:`p_D`, :math:`p_V`, ``dic_d`` and
    ``dic_v`` agree with ``calc_IC`` of bleval on the same draws (a logistic 2PL and a Rasch
    model; DESIGN.md §54.9.10).

    Parameters
    ----------
    log_likelihood : array_like, shape (n_chains, n_draws, n_persons)
        :meth:`GibbsResult.person_loglik`.
    log_likelihood_at_mean : array_like, shape (n_persons,), optional
        Log marginal likelihood of each person at the posterior mean of the parameters,
        :meth:`GibbsResult.person_loglik_at_mean` for the same data. Without it only the mean
        deviance and :math:`p_V` are returned, and both DIC are ``None``.

    Returns
    -------
    DicResult

    Warns
    -----
    FlexpyirtWarning
        If :math:`p_D` is negative. The value is returned as it is.

    Raises
    ------
    SpecificationError
        If ``log_likelihood`` does not have three axes, has fewer than two draws, or is not
        finite; if ``log_likelihood_at_mean`` is not a finite vector with one value per person.
    """
    values = _as_log_likelihood(log_likelihood)
    n_persons = values.shape[2]
    totals = values.reshape(-1, n_persons).sum(axis=1)
    mean_deviance = -2.0 * float(totals.mean())
    p_v = 2.0 * float(np.var(totals, ddof=1))
    if log_likelihood_at_mean is None:
        return DicResult(
            mean_deviance=mean_deviance,
            p_v=p_v,
            dic_v=None,
            deviance_at_mean=None,
            p_d=None,
            dic_d=None,
        )
    at_mean = np.asarray(log_likelihood_at_mean, dtype=np.float64)
    if at_mean.shape != (n_persons,) or not np.all(np.isfinite(at_mean)):
        raise SpecificationError(
            f"log_likelihood_at_mean must be a finite vector of length {n_persons} (one value "
            f"per person of log_likelihood); got shape {at_mean.shape}"
        )
    deviance_at_mean = -2.0 * float(at_mean.sum())
    p_d = mean_deviance - deviance_at_mean
    if p_d < 0.0:
        warn_user(
            f"p_D is negative ({p_d:.3f}): the deviance at the posterior mean is larger than "
            "the mean deviance, so the posterior mean is a poor plug-in point (a posterior that "
            "is far from normal, or a mean over draws that are not comparable). dic_d is not "
            "interpretable, and dic_v uses the same plug-in point; use waic() and psis_loo().",
            FlexpyirtWarning,
        )
    return DicResult(
        mean_deviance=mean_deviance,
        p_v=p_v,
        dic_v=deviance_at_mean + 2.0 * p_v,
        deviance_at_mean=deviance_at_mean,
        p_d=p_d,
        dic_d=mean_deviance + p_d,
    )


# ---- comparison of models -----------------------------------------------------------------------


def _as_elpd_pointwise(elpd_pointwise: ArrayLike) -> _Float:
    """Return the array as ``(n_models, n_persons)`` float64, validated."""
    values = np.asarray(elpd_pointwise, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 2:
        raise SpecificationError(
            "elpd_pointwise must have shape (n_models, n_persons) with at least two persons; "
            f"got shape {values.shape}"
        )
    if not np.all(np.isfinite(values)):
        raise SpecificationError("elpd_pointwise must be finite")
    return values


def stacking_weights(elpd_pointwise: ArrayLike) -> _Float:
    r"""Return the stacking weights of models from their pointwise elpd.

    The weights maximize the log score of the mixture of the models' leave-one-out predictive
    densities over the simplex,

    .. math::
        \hat{\mathbf w}=\arg\max_{\mathbf w\ge0,\ \sum_kw_k=1}\ \sum_i\log\sum_kw_k
        \exp\big(\widehat{\mathrm{elpd}}_{ik}\big)

    (Yao, Vehtari, Simpson & Gelman, 2018). The objective is concave; it is maximized by
    sequential least squares programming from equal weights. A model that adds nothing to the
    mixture gets weight 0, also when its own elpd is close to the best: the weights describe
    the best predictive mixture, not the probability that a model is the best one.

    Parameters
    ----------
    elpd_pointwise : array_like, shape (n_models, n_persons)
        ``elpd_pointwise`` of :func:`psis_loo` (or :func:`waic`) for each model, the persons in
        the same order.

    Returns
    -------
    numpy.ndarray, shape (n_models,)
        Non-negative weights that sum to 1.

    Warns
    -----
    ConvergenceWarning
        If the optimizer reports a failure.

    Raises
    ------
    SpecificationError
        If the array does not have two axes and at least two persons, or is not finite.
    """
    values = _as_elpd_pointwise(elpd_pointwise)
    n_models = values.shape[0]
    if n_models == 1:
        return np.ones(1)
    # Dividing a person's densities by their largest one changes the objective by a constant.
    density = np.exp(values - values.max(axis=0)).T  # (n_persons, n_models)
    n_persons = density.shape[0]

    def negative_log_score(weights: _Float) -> float:
        return -float(np.mean(np.log(density @ weights)))

    def negative_gradient(weights: _Float) -> _Float:
        out: _Float = -np.mean(density / (density @ weights)[:, None], axis=0)
        return out

    solution = minimize(
        negative_log_score,
        np.full(n_models, 1.0 / n_models),
        jac=negative_gradient,
        method="SLSQP",
        bounds=Bounds(np.zeros(n_models), np.ones(n_models)),
        constraints=LinearConstraint(np.ones((1, n_models)), 1.0, 1.0),
        options={"ftol": 1e-12 / n_persons, "maxiter": 1000},
    )
    if not solution.success:
        warn_user(
            f"The optimization of the stacking weights did not converge: {solution.message}",
            ConvergenceWarning,
        )
    weights = np.clip(np.asarray(solution.x, dtype=np.float64), 0.0, None)
    out: _Float = weights / weights.sum()
    return out


def _bootstrap_model_weights(values: _Float, bootstrap_weights: _Float) -> _Float:
    r"""``(n_bootstrap, n_models)`` normalized :math:`\exp(N\sum_i\alpha_{bi}\,\mathrm{elpd}_{ik})`.

    ``values`` is ``(n_models, n_persons)``, ``bootstrap_weights`` ``(n_bootstrap, n_persons)``
    with rows that sum to 1.
    """
    replicated = values.shape[1] * bootstrap_weights @ values.T
    out: _Float = softmax(replicated, axis=1)
    return out


def pseudo_bma_plus_weights(
    elpd_pointwise: ArrayLike, *, n_bootstrap: int = 1000, seed: int = 0
) -> _Float:
    r"""Return the pseudo-BMA+ weights of models from their pointwise elpd.

    Pseudo Bayesian model averaging weights :math:`w_k\propto\exp(\widehat{\mathrm{elpd}}_k)`
    with the uncertainty of the elpd taken into account by the Bayesian bootstrap (Rubin, 1981)
    over the :math:`N` persons:

    .. math::
        w_k=\frac1B\sum_{b=1}^B\frac{\exp(z_{bk})}{\sum_{k'}\exp(z_{bk'})},\qquad
        z_{bk}=N\sum_i\alpha_{bi}\,\widehat{\mathrm{elpd}}_{ik},\qquad
        \boldsymbol\alpha_b\sim\mathrm{Dirichlet}(1,\dots,1)

    (Yao, Vehtari, Simpson & Gelman, 2018). The result depends on ``seed`` through the
    :math:`B` Dirichlet draws; its Monte Carlo error is of the order of :math:`0.5/\sqrt B` at
    most.

    Parameters
    ----------
    elpd_pointwise : array_like, shape (n_models, n_persons)
        ``elpd_pointwise`` of :func:`psis_loo` (or :func:`waic`) for each model, the persons in
        the same order.
    n_bootstrap : int, default 1000
        Number :math:`B` of Bayesian bootstrap replications.
    seed : int, default 0
        Seed of the NumPy generator that draws the Dirichlet weights.

    Returns
    -------
    numpy.ndarray, shape (n_models,)
        Non-negative weights that sum to 1.

    Raises
    ------
    SpecificationError
        If the array does not have two axes and at least two persons, or is not finite; if
        ``n_bootstrap`` is not a positive integer or ``seed`` is not a non-negative integer.
    """
    values = _as_elpd_pointwise(elpd_pointwise)
    for name, number, lowest in (("n_bootstrap", n_bootstrap, 1), ("seed", seed, 0)):
        if isinstance(number, bool) or not isinstance(number, (int, np.integer)) or number < lowest:
            raise SpecificationError(
                f"{name} must be an integer of at least {lowest}; got {number!r}"
            )
    rng = np.random.default_rng(int(seed))
    bootstrap_weights = rng.dirichlet(np.ones(values.shape[1]), size=int(n_bootstrap))
    out: _Float = _bootstrap_model_weights(values, bootstrap_weights).mean(axis=0)
    return out


def compare_elpd(
    results: Mapping[str, WaicResult | PsisLooResult],
    *,
    reference: str | None = None,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    r"""Compare models fitted to the same persons by their elpd.

    For each model :math:`k` and the reference model :math:`r`, with
    :math:`d_i=\widehat{\mathrm{elpd}}_{ik}-\widehat{\mathrm{elpd}}_{ir}`,

    .. math::
        \Delta\widehat{\mathrm{elpd}}_k=\sum_id_i,\qquad
        \mathrm{SE}(\Delta\widehat{\mathrm{elpd}}_k)=\sqrt{N\operatorname{Var}_i(d_i)}

    (Vehtari, Gelman & Gabry, 2017; the sample variance over the :math:`N` persons). The
    standard error of a difference is usually much smaller than those of the two elpd, because
    the same persons are easy or hard for both models.

    The normal approximation behind the standard error is not reliable when the difference is
    small (:math:`|\Delta\widehat{\mathrm{elpd}}|<4`), when there are fewer than about 100
    persons, or when the models are misspecified with outlying persons (Sivula, Magnusson,
    Matamoros & Vehtari, 2025).

    Parameters
    ----------
    results : mapping of str to WaicResult or PsisLooResult
        The results of :func:`waic` or of :func:`psis_loo` (not both) by model name, at least
        two, all computed for the same persons in the same order. The order of the persons
        cannot be checked: the results do not carry the persons' labels.
    reference : str, optional
        The model the differences are taken against. Defaults to the model with the largest
        elpd, so that every difference is at most 0.
    n_bootstrap, seed
        Passed to :func:`pseudo_bma_plus_weights`.

    Returns
    -------
    pandas.DataFrame
        One row per model, sorted by ``elpd`` from the largest, indexed by the model names
        (index name ``model``), with the columns

        - ``elpd``, ``elpd_se``: of the model alone;
        - ``p``: effective number of parameters (``p_waic`` or ``p_loo``);
        - ``elpd_difference``, ``elpd_difference_se``: against the reference model (0 for it);
        - ``stacking_weight``: :func:`stacking_weights`;
        - ``pseudo_bma_plus_weight``: :func:`pseudo_bma_plus_weights`;
        - ``n_high_pareto_k`` (PSIS-LOO only): persons with :math:`\hat k` above the result's
          ``pareto_k_threshold``.

    Raises
    ------
    SpecificationError
        Fewer than two models; results of both kinds, or of another type; different numbers of
        persons; fewer than two persons; an unknown ``reference``; ``n_bootstrap`` or ``seed``
        as in :func:`pseudo_bma_plus_weights`.
    """
    if not isinstance(results, Mapping) or len(results) < 2:
        raise SpecificationError(
            "results must be a mapping from model names to at least two WaicResult or PsisLooResult"
        )
    kinds = {type(result) for result in results.values()}
    if kinds not in ({WaicResult}, {PsisLooResult}):
        raise SpecificationError(
            "results must be all WaicResult or all PsisLooResult; got "
            f"{sorted(kind.__name__ for kind in kinds)}. The two criteria are different "
            "estimators, so their difference is not a difference between models."
        )
    sizes = {name: result.elpd_pointwise.shape[0] for name, result in results.items()}
    if len(set(sizes.values())) != 1:
        raise SpecificationError(
            f"The results have different numbers of persons ({sizes}); the comparison needs "
            "the same persons, in the same order, for every model."
        )
    names = [str(name) for name in results]
    if reference is not None and reference not in names:
        raise SpecificationError(f"reference must be one of {names}; got {reference!r}")
    values = _as_elpd_pointwise(np.stack([result.elpd_pointwise for result in results.values()]))
    order = np.argsort(-values.sum(axis=1), kind="stable")
    values = values[order]
    names = [names[k] for k in order]
    ordered = [list(results.values())[k] for k in order]
    reference_row = 0 if reference is None else names.index(reference)
    differences = values - values[reference_row]
    table = pd.DataFrame(
        {
            "elpd": [result.elpd for result in ordered],
            "elpd_se": [result.elpd_se for result in ordered],
            "p": [
                result.p_loo if isinstance(result, PsisLooResult) else result.p_waic
                for result in ordered
            ],
            "elpd_difference": differences.sum(axis=1),
            "elpd_difference_se": [_standard_error(row) for row in differences],
            "stacking_weight": stacking_weights(values),
            "pseudo_bma_plus_weight": pseudo_bma_plus_weights(
                values, n_bootstrap=n_bootstrap, seed=seed
            ),
        },
        index=pd.Index(names, name="model"),
    )
    if kinds == {PsisLooResult}:
        table["n_high_pareto_k"] = [
            result.n_high_pareto_k for result in ordered if isinstance(result, PsisLooResult)
        ]
    return table
