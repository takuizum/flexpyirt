r"""Design study: adaptive QMC quadrature for many factors (DESIGN.md §41.11).

Not a benchmark of flexpyirt. Measures the error of the adaptive importance-sampling estimate of
the marginal log-likelihood :math:`\sum_p n_p\log\sum_q w_{pq}L_p(\boldsymbol\theta_{pq})` at the
generating item parameters, for simple-structure 2PL tests (four items per factor, every item
also loading on factor 1, N = 1500), against the same estimate with 32,768 points:

- the QMC sequence (scrambled Sobol or scrambled Halton, fixed seed);
- the proposal scale (the Cholesky factor of the Laplace covariance times 1.0 to 1.5);
- the centers: Laplace (MAP and inverse negative Hessian) only, or recentered once or twice at
  the importance-sampled posterior moments.

Usage::

    uv run python benchmarks/adaptive_qmc_study.py --factors 2 6

Takes about 15 minutes for both dimensions on 16 cores.
"""

from __future__ import annotations

import argparse
from functools import partial

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from flexpyirt import Model, TwoPL  # noqa: E402
from flexpyirt import _adaptive as ad  # noqa: E402
from flexpyirt._compile import prepare  # noqa: E402

POINTS = (256, 512, 1024, 2048)
REFERENCE_POINTS = 32_768


def _problem(d: int, n: int = 1500) -> tuple[list[ad._Family], jax.Array, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(d)
    j = 4 * d
    slopes = np.zeros((j, d))
    for m in range(d):
        slopes[4 * m : 4 * m + 4, m] = rng.uniform(1.2, 2.2, 4)
    slopes[:, 0] += 0.3
    intercepts = rng.normal(0, 1, j)
    theta = rng.standard_normal((n, d))
    y = (rng.random((n, j)) < 1 / (1 + np.exp(-(theta @ slopes.T + intercepts)))).astype(int)
    items = [f"i{k:02d}" for k in range(j)]
    factors = {f"F{m + 1}": items[4 * m : 4 * m + 4] + ([] if m else items[4:]) for m in range(d)}
    model = Model.uniform(TwoPL(), items=items).with_factors(factors, correlated=False)
    table = prepare(
        model, pd.DataFrame(y, columns=items), group=None, item_names=None, table=None
    ).table
    for k, (item, param) in enumerate(zip(table["item"], table["param"], strict=True)):
        if item == "__latent__":
            continue
        col = items.index(item)
        table.loc[k, "value"] = intercepts[col] if param == "d" else slopes[col, int(param[1:]) - 1]
    families = ad._families(model, table)
    free = table[table["free"]].drop_duplicates("free_id")
    eta = np.zeros(int(free["free_id"].max()) + 1)
    eta[free["free_id"].to_numpy()] = free["value"].to_numpy()
    patterns, counts = ad._pack(y)
    return families, jnp.asarray(eta), patterns, counts


def _loglik(
    families: list[ad._Family],
    eta: jax.Array,
    patterns: np.ndarray,
    counts: np.ndarray,
    *,
    d: int,
    n_points: int,
    sequence: str,
    scale: float,
    recenter: int,
) -> float:
    mean, lchol = jnp.zeros(d), jnp.eye(d)
    block = ad._blocks(patterns.shape[0], n_points, patterns.shape[1], 2)
    y_blocks, c_blocks = ad._blocked(patterns, counts, block)
    z = jnp.asarray(ad.standard_points(n_points, d, sequence))
    mu, cov = jax.jit(partial(ad._map_centers, families))(y_blocks, eta, mean, lchol)
    for _ in range(recenter):
        stage = ad._make_stage(y_blocks, c_blocks, mu, scale * ad._cholesky(cov), z, mean, lchol)
        mu, cov = ad._posterior_moments(families, stage, eta)
    stage = ad._make_stage(y_blocks, c_blocks, mu, scale * ad._cholesky(cov), z, mean, lchol)
    return float(ad._marginal_loglik(families, stage, eta))


def main() -> None:
    """Print the error table for each number of factors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factors", type=int, nargs="+", default=[2, 6])
    args = parser.parse_args()
    for d in args.factors:
        families, eta, patterns, counts = _problem(d)
        run = partial(_loglik, families, eta, patterns, counts, d=d)
        ref = run(n_points=REFERENCE_POINTS, sequence="sobol", scale=1.2, recenter=0)
        print(f"D = {d}: reference log-likelihood {ref:.4f} ({REFERENCE_POINTS} Sobol points)")
        for sequence in ("sobol", "halton"):
            for scale in (1.0, 1.2, 1.5):
                for recenter in (0, 2):
                    errors = [
                        run(n_points=q, sequence=sequence, scale=scale, recenter=recenter) - ref
                        for q in POINTS
                    ]
                    cells = "  ".join(f"{e:+8.3f}" for e in errors)
                    print(f"  {sequence:6s} scale {scale:.1f} recenter {recenter}: {cells}")


if __name__ == "__main__":
    main()
