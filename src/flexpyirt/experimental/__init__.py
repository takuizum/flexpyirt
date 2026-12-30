"""Experimental estimators (DESIGN.md §43).

Everything here may change without a deprecation period and is not yet validated to the standard of
the rest of flexpyirt; calling an estimator emits :class:`ExperimentalWarning` (a
:class:`~flexpyirt.errors.FlexpyirtWarning`).
Import it explicitly: ``from flexpyirt.experimental import gibbs_logistic_2pl``. Consensus
calibration of separately calibrated periods with fixed priors (DESIGN.md §47.11–§47.20) is
:func:`consensus_calibration`; with hierarchical item priors (``item_covariates=``, DESIGN.md §49)
it is :func:`flexpyirt.experimental.population.consensus_population`. Model evaluation from the
marginal likelihood at the posterior draws (DESIGN.md §54.5, §54.7) is
:meth:`GibbsResult.person_loglik` with :func:`waic` and :func:`psis_loo`; the marginal DIC
(:func:`dic`), the comparison of models (:func:`compare_elpd`) and the model weights
(:func:`stacking_weights`, :func:`pseudo_bma_plus_weights`) are in DESIGN.md §54.9.
"""

from __future__ import annotations

from flexpyirt.experimental import criteria, diagnostics, population
from flexpyirt.experimental._warnings import ExperimentalWarning
from flexpyirt.experimental.consensus import (
    ConsensusResult,
    PeriodLinks,
    consensus_calibration,
    link_periods,
)
from flexpyirt.experimental.criteria import (
    DicResult,
    PsisLooResult,
    WaicResult,
    compare_elpd,
    dic,
    pareto_k_threshold,
    pseudo_bma_plus_weights,
    psis_loo,
    stacking_weights,
    waic,
)
from flexpyirt.experimental.diagnostics import (
    ess_basic,
    ess_bulk,
    ess_tail,
    mcse_mean,
    mcse_sd,
    rhat,
    rhat_basic,
)
from flexpyirt.experimental.gibbs import (
    GibbsPriors,
    GibbsResult,
    gibbs_logistic_2pl,
    gibbs_logistic_3pl,
    gibbs_logistic_rasch,
    gibbs_probit_2pl,
    gibbs_probit_3pl,
    gibbs_probit_graded,
)

__all__ = [
    "ConsensusResult",
    "DicResult",
    "ExperimentalWarning",
    "GibbsPriors",
    "GibbsResult",
    "PeriodLinks",
    "PsisLooResult",
    "WaicResult",
    "compare_elpd",
    "consensus_calibration",
    "criteria",
    "diagnostics",
    "dic",
    "ess_basic",
    "ess_bulk",
    "ess_tail",
    "gibbs_logistic_2pl",
    "gibbs_logistic_3pl",
    "gibbs_logistic_rasch",
    "gibbs_probit_2pl",
    "gibbs_probit_3pl",
    "gibbs_probit_graded",
    "link_periods",
    "mcse_mean",
    "mcse_sd",
    "pareto_k_threshold",
    "population",
    "pseudo_bma_plus_weights",
    "psis_loo",
    "rhat",
    "rhat_basic",
    "stacking_weights",
    "waic",
]
