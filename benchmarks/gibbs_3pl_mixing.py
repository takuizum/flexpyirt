r"""Mixing of the experimental 3PL Gibbs samplers by ``guessing_step`` (DESIGN §43.15, §43.22).

Simulates the 3PL design of the large-N check against ``fit()`` (DESIGN §43.20: 10 items,
:math:`a\in[1.2,2.2]` on the logistic scale, divided by 1.702 for the probit,
:math:`b\in[-0.5,1.5]`, :math:`g\in[0.15,0.25]`, :math:`\theta\sim N(0,1)`) and reports, for
each ``guessing_step``, the smallest and median bulk ESS of :math:`a_j`, :math:`d_j` and :math:`g_j`
(per draw), the largest rank-normalized R-hat, the acceptance of the item or HMC step, the wall
time of a second, already compiled run, and the smallest and median bulk ESS per second over all
item parameters.

Usage::

    uv run python -m benchmarks.gibbs_3pl_mixing [--persons 1000] [--link probit]
        [--guessing-steps joint,hmc]
"""

from __future__ import annotations

import argparse
import time
import warnings
from collections.abc import Sequence

import jax
import numpy as np
from scipy import stats


def _simulate(seed: int, n_persons: int, n_items: int, logistic: bool) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.uniform(1.2, 2.2, n_items)
    b = rng.uniform(-0.5, 1.5, n_items)
    lower = rng.uniform(0.15, 0.25, n_items)
    theta = rng.standard_normal(n_persons)
    if not logistic:
        a = a / 1.702
    eta = a * (theta[:, None] - b)
    known = stats.logistic.cdf(eta) if logistic else stats.norm.cdf(eta)
    p: np.ndarray = lower + (1.0 - lower) * known
    return (rng.random(p.shape) < p).astype(float)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the comparison and print one line per ``guessing_step``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persons", type=int, default=1000)
    parser.add_argument("--items", type=int, default=10)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=4319)
    parser.add_argument("--link", choices=["probit", "logit"], default="probit")
    parser.add_argument(
        "--guessing-steps",
        default="conditional,joint,hmc",
        help="comma-separated guessing steps to run (default: all)",
    )
    args = parser.parse_args(argv)
    logistic = args.link == "logit"

    jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]
    from flexpyirt.experimental import ExperimentalWarning, gibbs_logistic_3pl, gibbs_probit_3pl

    sampler = gibbs_logistic_3pl if logistic else gibbs_probit_3pl
    warnings.simplefilter("ignore", ExperimentalWarning)
    y = _simulate(args.seed, args.persons, args.items, logistic)
    total = args.chains * args.draws
    print(
        f"model=3pl link={args.link} N={args.persons} J={args.items} chains={args.chains} "
        f"warmup={args.warmup} draws={args.draws}"
    )
    print(
        f"{'step':11} {'ess_a':>11} {'ess_d':>11} {'ess_g':>11} {'rhat':>6} {'acc':>5} "
        f"{'sec':>7} {'ess/s':>13}"
    )
    for step in args.guessing_steps.split(","):
        settings = dict(
            key=jax.random.key(3),
            n_chains=args.chains,
            n_warmup=args.warmup,
            n_draws=args.draws,
            guessing_step=step,
        )
        # The counts are static arguments of the jitted kernel: the first run compiles.
        sampler(y, **settings)
        start = time.perf_counter()
        res = sampler(y, **settings)
        seconds = time.perf_counter() - start
        s = res.summary()
        cells = []
        every = []
        for name in ("a", "d", "g"):
            ess = s.loc[name]["ess_bulk"].to_numpy()
            every.append(ess)
            cells.append(f"{ess.min() / total:.3f}/{np.median(ess) / total:.3f}")
        pooled = np.concatenate(every)
        print(
            f"{step:11} {cells[0]:>11} {cells[1]:>11} {cells[2]:>11} {s['rhat'].max():6.3f} "
            f"{res.item_acceptance.mean():5.2f} {seconds:7.1f} "
            f"{pooled.min() / seconds:6.2f}/{np.median(pooled) / seconds:6.2f}"
        )


if __name__ == "__main__":
    main()
