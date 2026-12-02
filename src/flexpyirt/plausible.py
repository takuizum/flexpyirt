"""Combining analyses of plausible values by Rubin's rules (DESIGN.md §34.10).

An analysis repeated on each of :math:`M` sets of plausible values (or multiple imputations) gives
:math:`M` estimates and their sampling variances. :func:`pool_plausible_values` combines them into
one estimate whose variance includes the uncertainty about the latent trait (Rubin, 1987), with
the small-sample degrees of freedom of Barnard and Rubin (1999) when the complete-data degrees of
freedom are given.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from flexpyirt.errors import SpecificationError

__all__ = ["PooledEstimate", "pool_plausible_values"]


@dataclass(frozen=True)
class PooledEstimate:
    r"""Estimates pooled over :math:`M` plausible-value (or imputed) data sets by Rubin's rules.

    With estimates :math:`\hat Q_m` and their sampling covariances :math:`U_m`
    (:math:`m=1,\dots,M`), Rubin (1987, §3.1):

    .. math::
        \bar Q=\frac1M\sum_m\hat Q_m,\qquad \bar U=\frac1M\sum_mU_m,\qquad
        B=\frac1{M-1}\sum_m(\hat Q_m-\bar Q)(\hat Q_m-\bar Q)^\top,\qquad
        T=\bar U+\Big(1+\frac1M\Big)B.

    Attributes
    ----------
    names : tuple of str
        Names of the :math:`K` pooled quantities.
    n_imputations : int
        :math:`M`.
    estimate : (K,) ndarray
        :math:`\bar Q`.
    within, between, total : (K, K) ndarray
        :math:`\bar U`, :math:`B` and :math:`T`. When only variances were given, :math:`\bar U` is
        diagonal and :math:`T` has the between-imputation covariances off the diagonal.
    df : (K,) ndarray
        Degrees of freedom of each quantity's :math:`t` reference distribution:
        :math:`\nu_{\mathrm{old}}=(M-1)/\lambda^2` with
        :math:`\lambda=(1+1/M)B_{kk}/T_{kk}` (Rubin, 1987), or with ``df_complete``
        :math:`\nu_{\mathrm{com}}` the Barnard–Rubin (1999) value
        :math:`(1/\nu_{\mathrm{old}}+1/\nu_{\mathrm{obs}})^{-1}`,
        :math:`\nu_{\mathrm{obs}}=\frac{\nu_{\mathrm{com}}+1}{\nu_{\mathrm{com}}+3}
        \nu_{\mathrm{com}}(1-\lambda)`. ``inf`` when :math:`B_{kk}=0` and no ``df_complete``.
    relative_increase : (K,) ndarray
        Relative increase in variance due to nonresponse, :math:`r=(1+1/M)B_{kk}/\bar U_{kk}`.
    fraction_missing : (K,) ndarray
        Fraction of missing information, :math:`\gamma=(r+2/(\nu+3))/(r+1)` (Rubin, 1987,
        eq. 3.1.10).
    """

    names: tuple[str, ...]
    n_imputations: int
    estimate: np.ndarray
    within: np.ndarray
    between: np.ndarray
    total: np.ndarray
    df: np.ndarray
    relative_increase: np.ndarray
    fraction_missing: np.ndarray

    @property
    def se(self) -> np.ndarray:
        r"""``(K,)`` pooled standard errors :math:`\sqrt{T_{kk}}`."""
        return np.sqrt(np.diag(self.total))

    def summary(self, *, level: float = 0.95) -> pd.DataFrame:
        r"""Return one row per quantity: pooled estimate, SE, :math:`t` test and interval.

        Columns: ``estimate``, ``se``, ``df``, ``t`` (:math:`\bar Q/\sqrt{T}`), ``p_value``
        (two-sided, :math:`t_\nu`), ``ci_lower`` and ``ci_upper``
        (:math:`\bar Q\pm t_{\nu,(1+\text{level})/2}\sqrt{T}`), ``within``, ``between``
        (the diagonals of :math:`\bar U` and :math:`B`), ``relative_increase`` and
        ``fraction_missing``.

        Parameters
        ----------
        level : float, default 0.95
            Confidence level of the interval.
        """
        if not 0.0 < level < 1.0:
            raise SpecificationError("level must be in (0, 1).")
        se = self.se
        with np.errstate(divide="ignore", invalid="ignore"):
            t = self.estimate / se
        p_value = 2.0 * stats.t.sf(np.abs(t), self.df)
        half = stats.t.ppf(0.5 + level / 2.0, self.df) * se
        return pd.DataFrame(
            {
                "estimate": self.estimate,
                "se": se,
                "df": self.df,
                "t": t,
                "p_value": p_value,
                "ci_lower": self.estimate - half,
                "ci_upper": self.estimate + half,
                "within": np.diag(self.within),
                "between": np.diag(self.between),
                "relative_increase": self.relative_increase,
                "fraction_missing": self.fraction_missing,
            },
            index=pd.Index(list(self.names), name="quantity"),
        )


def _as_estimates(estimates: Any) -> tuple[np.ndarray, tuple[str, ...] | None]:
    """Return ``(M, K)`` estimates and the column names of a DataFrame (else ``None``)."""
    names: tuple[str, ...] | None = None
    if isinstance(estimates, pd.DataFrame):
        names = tuple(str(c) for c in estimates.columns)
        q = estimates.to_numpy(dtype=float)
    elif isinstance(estimates, Sequence) and estimates and isinstance(estimates[0], pd.Series):
        frame = pd.DataFrame(list(estimates))
        names = tuple(str(c) for c in frame.columns)
        q = frame.to_numpy(dtype=float)
    else:
        q = np.asarray(estimates, dtype=float)
    if q.ndim == 1:
        q = q[:, None]
    if q.ndim != 2:
        raise SpecificationError("estimates must be (M,) or (M, K): one row per imputation.")
    return q, names


def pool_plausible_values(
    estimates: Any,
    variances: Any,
    *,
    df_complete: float | None = None,
    names: Sequence[str] | None = None,
) -> PooledEstimate:
    r"""Pool estimates from :math:`M` plausible-value (or imputed) data sets by Rubin's rules.

    Run the analysis once on each set of plausible values (from
    ``FitResult.score(method="PV", n_draws=M, ...)``; with a latent regression they are
    conditioned on the covariates, DESIGN.md §34), keep each estimate and its sampling variance,
    and combine them here:

    .. math::
        \bar Q=\frac1M\sum_m\hat Q_m,\qquad
        T=\bar U+\Big(1+\frac1M\Big)B

    with :math:`\bar U` the mean sampling covariance and :math:`B` the covariance of the
    estimates over the data sets (Rubin, 1987). Inference uses :math:`t_\nu` with the degrees of
    freedom of Rubin (1987), or of Barnard and Rubin (1999) when ``df_complete`` is given. Same
    as R ``mitools::MIcombine()`` (point estimate, total variance, Rubin's degrees of freedom) and
    ``mice::pool.scalar()`` (also the Barnard–Rubin degrees of freedom).

    Parameters
    ----------
    estimates : array-like (M,) or (M, K), DataFrame, or sequence of Series
        One row per data set; columns are the :math:`K` quantities (a DataFrame's or the Series'
        labels name them).
    variances : array-like (M,), (M, K) or (M, K, K)
        Sampling variances (squared standard errors) of the estimates, or their full sampling
        covariance matrices, from each data set.
    df_complete : float, optional
        Complete-data degrees of freedom :math:`\nu_{\mathrm{com}}` (for example :math:`n-k` of a
        regression). ``None`` (default) means infinitely many (Rubin's large-sample rule; mice's
        default ``n = Inf`` and mitools' ``df.complete = Inf``).
    names : sequence of str, optional
        Names of the quantities (default: the DataFrame's columns, else ``q1..qK``).

    Returns
    -------
    PooledEstimate

    Raises
    ------
    SpecificationError
        Fewer than two data sets, mismatched shapes, non-finite values, negative variances or
        covariance matrices that are not symmetric, or ``df_complete <= 0``.

    References
    ----------
    Rubin, D. B. (1987). *Multiple imputation for nonresponse in surveys*. Wiley.
    Barnard, J., & Rubin, D. B. (1999). Small-sample degrees of freedom with multiple imputation.
    *Biometrika*, 86, 948–955.
    """
    q, frame_names = _as_estimates(estimates)
    m, k = q.shape
    if m < 2:
        raise SpecificationError("Pooling needs at least two plausible-value data sets.")
    u = np.asarray(variances.to_numpy() if hasattr(variances, "to_numpy") else variances, float)
    if u.ndim == 1 and k == 1:
        u = u[:, None]
    if u.shape == (m, k):
        if np.any(u < 0):
            raise SpecificationError("variances must be non-negative.")
        u = np.stack([np.diag(row) for row in u])
    elif u.shape == (m, k, k):
        if not np.allclose(u, np.swapaxes(u, 1, 2)):
            raise SpecificationError("Covariance matrices in variances must be symmetric.")
        if np.any(np.diagonal(u, axis1=1, axis2=2) < 0):
            raise SpecificationError("variances must be non-negative.")
    else:
        raise SpecificationError(
            f"variances must have shape ({m},), ({m}, {k}) or ({m}, {k}, {k}) to match the "
            f"estimates, not {u.shape}."
        )
    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(u))):
        raise SpecificationError("estimates and variances must be finite.")
    if df_complete is not None and not df_complete > 0:
        raise SpecificationError("df_complete must be positive.")
    if names is not None:
        label = tuple(str(n) for n in names)
    elif frame_names is not None:
        label = frame_names
    else:
        label = tuple(f"q{i + 1}" for i in range(k))
    if len(label) != k:
        raise SpecificationError(f"names must have {k} entries.")

    qbar = q.mean(axis=0)
    ubar = u.mean(axis=0)
    dev = q - qbar
    b = dev.T @ dev / (m - 1)
    t_total = ubar + (1.0 + 1.0 / m) * b
    b_diag = np.diag(b)
    t_diag = np.diag(t_total)
    u_diag = np.diag(ubar)
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = np.where(t_diag > 0, (1.0 + 1.0 / m) * b_diag / t_diag, 0.0)
        df_old = np.where(lam > 0, (m - 1) / lam**2, np.inf)
        if df_complete is None or np.isinf(df_complete):
            df = df_old
        else:
            nu = float(df_complete)
            df_obs = (nu + 1.0) / (nu + 3.0) * nu * (1.0 - lam)
            df = np.where(np.isinf(df_old), df_obs, 1.0 / (1.0 / df_old + 1.0 / df_obs))
        r = np.where(u_diag > 0, (1.0 + 1.0 / m) * b_diag / u_diag, np.where(b_diag > 0, np.inf, 0))
        fmi = np.where(np.isinf(r), 1.0, (r + 2.0 / (df + 3.0)) / (r + 1.0))
    return PooledEstimate(
        names=label,
        n_imputations=m,
        estimate=qbar,
        within=ubar,
        between=b,
        total=t_total,
        df=df,
        relative_increase=r,
        fraction_missing=fmi,
    )
