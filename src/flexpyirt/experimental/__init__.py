"""Experimental estimators (DESIGN.md §43).

Everything here may change without a deprecation period and is not yet validated to the standard of
the rest of flexpyirt; calling an estimator emits :class:`ExperimentalWarning` (a
:class:`~flexpyirt.errors.FlexpyirtWarning`).
Import it explicitly: ``from flexpyirt.experimental import gibbs_probit_2pl``.
"""

from __future__ import annotations

from flexpyirt.experimental._warnings import ExperimentalWarning
from flexpyirt.experimental.diagnostics import (
    ess_basic,
    ess_bulk,
    ess_tail,
    mcse_mean,
    rhat,
    rhat_basic,
)
from flexpyirt.experimental.gibbs import GibbsResult, ProbitPriors, gibbs_probit_2pl

__all__ = [
    "ExperimentalWarning",
    "GibbsResult",
    "ProbitPriors",
    "ess_basic",
    "ess_bulk",
    "ess_tail",
    "gibbs_probit_2pl",
    "mcse_mean",
    "rhat",
    "rhat_basic",
]
