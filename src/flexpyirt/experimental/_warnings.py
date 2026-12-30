"""Warning emitted by the experimental estimators."""

from __future__ import annotations

from flexpyirt.errors import FlexpyirtWarning

__all__ = ["ExperimentalWarning"]


class ExperimentalWarning(FlexpyirtWarning):
    """An experimental feature was used.

    Only these calls emit it:

    - the six Gibbs samplers ``gibbs_*`` of :mod:`flexpyirt.experimental` (DESIGN.md §43);
    - :func:`~flexpyirt.experimental.consensus_calibration`,
      :func:`~flexpyirt.experimental.link_periods` and
      :func:`~flexpyirt.experimental.population.consensus_population`;
    - fitting with ``BAEM(e_step_dtype=...)`` (DESIGN.md §44).

    The rest of :mod:`flexpyirt.experimental` (the convergence diagnostics, ``waic``,
    ``psis_loo`` and the other functions of ``criteria``, ``GibbsPriors``, the methods of the
    results and the other functions of ``population``) does not emit it, although it is
    experimental too.

    The API of an experimental feature may change without a deprecation period, and it has not yet
    passed every validation check required of the rest of the library.
    """
