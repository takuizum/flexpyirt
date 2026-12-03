"""Mixing of the experimental probit 2PL Gibbs sampler with and without each device (DESIGN §43.5).

Simulates a probit 2PL data set and reports, for each combination of the item step
(``augmented`` / ``asis`` / ``collapsed``) and the group moves, the smallest bulk and tail ESS of
the slopes and intercepts, the largest rank-normalized R-hat, the acceptance rates, the wall time
(of a second, already compiled run) and the smallest bulk ESS per second.

Usage::

    uv run python -m benchmarks.gibbs_mixing [--persons 2000] [--items 10] [--draws 2000]
"""

from __future__ import annotations

import argparse
import time
import warnings
from collections.abc import Sequence

import jax
import numpy as np
from scipy import stats


def _simulate(seed: int, n_persons: int, n_items: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=n_persons)
    a = rng.uniform(0.6, 1.8, n_items)
    d = rng.normal(0.0, 0.8, n_items)
    p = stats.norm.cdf(theta[:, None] * a + d)
    return (rng.uniform(size=p.shape) < p).astype(float)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the comparison and print one line per variant."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persons", type=int, default=2000)
    parser.add_argument("--items", type=int, default=10)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)

    jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]
    from flexpyirt.experimental import ExperimentalWarning, gibbs_probit_2pl

    warnings.simplefilter("ignore", ExperimentalWarning)
    y = _simulate(args.seed, args.persons, args.items)
    variants = [
        ("augmented", False, False),
        ("augmented", True, False),
        ("augmented", False, True),
        ("augmented", True, True),
        ("asis", False, False),
        ("asis", True, True),
        ("collapsed", False, False),
        ("collapsed", True, True),
    ]
    print(
        f"N={args.persons} J={args.items} chains={args.chains} warmup={args.warmup} "
        f"draws={args.draws}"
    )
    header = (
        f"{'item_step':10} {'loc':>3} {'scale':>5} {'ess_a':>7} {'ess_d':>7} {'tail':>7} "
        f"{'rhat':>6} {'acc_item':>8} {'acc_scale':>9} {'sec':>6} {'ess/s':>7}"
    )
    print(header)
    for item_step, location, scale in variants:
        settings = dict(
            key=jax.random.key(args.seed),
            n_chains=args.chains,
            item_step=item_step,
            location_move=location,
            scale_move=scale,
        )
        run_settings = dict(settings, n_warmup=args.warmup, n_draws=args.draws)
        # The counts are static arguments of the jitted kernel: the first run compiles.
        gibbs_probit_2pl(y, **run_settings)  # type: ignore[arg-type]
        start = time.perf_counter()
        res = gibbs_probit_2pl(y, **run_settings)  # type: ignore[arg-type]
        seconds = time.perf_counter() - start
        s = res.summary()
        ess_a = s.loc["a"]["ess_bulk"].min()
        ess_d = s.loc["d"]["ess_bulk"].min()
        print(
            f"{item_step:10} {int(location):>3} {int(scale):>5} {ess_a:7.0f} {ess_d:7.0f} "
            f"{s['ess_tail'].min():7.0f} {s['rhat'].max():6.3f} "
            f"{res.item_acceptance.mean():8.3f} {res.scale_acceptance.mean():9.3f} "
            f"{seconds:6.1f} {min(ess_a, ess_d) / seconds:7.1f}"
        )


if __name__ == "__main__":
    main()
