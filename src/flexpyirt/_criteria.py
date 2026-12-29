"""Information criteria of a fitted model (Result layer, DESIGN.md §54.4).

The single definition used by ``FitResult.aic`` / ``sabic`` / ``hq`` / ``bic``,
``compare_fits()`` and ``FitResult.dif()``.
"""

from __future__ import annotations

import numpy as np

__all__ = ["information_criteria"]


def information_criteria(loglik: float, k: float, n: float) -> dict[str, float]:
    r"""AIC, sample-size adjusted BIC, Hannan–Quinn and BIC of one fit (mirt's definitions).

    .. math::
        \mathrm{AIC}=-2\ell+2k,\quad \mathrm{SABIC}=-2\ell+k\log\frac{N+2}{24},\quad
        \mathrm{HQ}=-2\ell+2k\log\log N,\quad \mathrm{BIC}=-2\ell+k\log N

    (Akaike, 1974; Sclove, 1987; Hannan & Quinn, 1979; Schwarz, 1978). :math:`\ell` is the
    marginal log-likelihood, :math:`k` the number of free parameters and :math:`N` the number of
    respondents (the sum of the weights for a fit with sampling weights).
    """
    m2 = -2.0 * loglik
    return {
        "aic": m2 + 2.0 * k,
        "sabic": m2 + k * float(np.log((n + 2.0) / 24.0)),
        "hq": m2 + 2.0 * k * float(np.log(np.log(n))),
        "bic": m2 + k * float(np.log(n)),
    }
