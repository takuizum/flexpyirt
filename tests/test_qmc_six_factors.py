"""Six factors on nodes shared by all patterns (DESIGN.md §31 item 10, VALIDATION.md V105, #283).

The two cases of V78 with ``Quadrature.qmc(16_384)``, the fewest points accepted with six factors,
in place of adaptive nodes, at the same tolerances. A module of its own: each fit takes minutes.
"""

from __future__ import annotations

import pytest

from flexpyirt import BAEM, Model, Quadrature, TwoPL, fit
from flexpyirt.quadrature import MIN_QMC_POINTS_SIX_FACTORS
from tests.test_adaptive_qmc import _cluster_data, check_separate_fits, check_v78c

pytestmark = pytest.mark.slow

QUADRATURE = Quadrature.qmc(MIN_QMC_POINTS_SIX_FACTORS)


def test_separate_unidimensional_fits() -> None:
    data, blocks = _cluster_data()
    model = Model.uniform(TwoPL(), items=list(data.columns)).with_factors(
        {f"F{m + 1}": b for m, b in enumerate(blocks)}, correlated=False
    )
    # Measured (2026-12-23): estimates 1.3e-2, SEs within 1.5%, log-likelihood -0.60.
    check_separate_fits(fit(model, data, method=BAEM(tol=1e-5), quadrature=QUADRATURE), 2.0)


def test_exploratory_against_mirt_mhrm() -> None:
    # Measured (2026-12-23): intercepts 0.050 (tolerance 0.077), communalities 0.037 (0.045),
    # loadings 0.049 (0.060). SQUAREM: plain EM needs thousands of iterations here.
    method = BAEM(tol=1e-4, squarem=True)
    assert check_v78c(QUADRATURE, method, None).converged
