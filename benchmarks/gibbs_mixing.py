"""Mixing of the experimental Gibbs samplers with and without each device (DESIGN §43.5, §43.11).

Simulates a probit (``--link probit``) or logistic (``--link logit``, Pólya–Gamma sampler) 2PL data
set, or with ``--model rasch`` a logistic Rasch data set (latent SD 1.7; the slope column then
reports the latent SD), and reports, for each combination of the item step (``augmented``, ``asis``
for probit only, ``collapsed``, ``hmc`` for the 2PL only) and the group moves, the smallest bulk
and tail ESS of the slopes and intercepts, the largest rank-normalized R-hat, the acceptance rates,
the wall time (of a second, already compiled run) and the smallest bulk ESS per second.

Usage::

    uv run python -m benchmarks.gibbs_mixing [--persons 2000] [--items 10] [--link probit]
        [--model 2pl|rasch] [--item-steps collapsed,hmc]
"""

from __future__ import annotations

import argparse
import time
import warnings
from collections.abc import Sequence

import jax
import numpy as np
from scipy import stats


def _simulate(
    seed: int, n_persons: int, n_items: int, logistic: bool, rasch: bool = False
) -> np.ndarray:
    # Logistic parameters are the probit ones times 1.7, so both data sets are alike.
    rng = np.random.default_rng(seed)
    scale = 1.7 if logistic else 1.0
    theta = rng.normal(size=n_persons)
    a = rng.uniform(0.6, 1.8, n_items) * scale
    if rasch:
        a = np.full(n_items, scale)  # theta * 1.7 has latent SD 1.7
    d = rng.normal(0.0, 0.8, n_items) * scale
    eta = theta[:, None] * a + d
    p: np.ndarray = stats.logistic.cdf(eta) if logistic else stats.norm.cdf(eta)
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
    parser.add_argument("--link", choices=["probit", "logit"], default="probit")
    parser.add_argument("--model", choices=["2pl", "rasch"], default="2pl")
    parser.add_argument(
        "--item-steps",
        default="augmented,asis,collapsed,hmc",
        help="comma-separated item steps to run (default: all)",
    )
    args = parser.parse_args(argv)
    rasch = args.model == "rasch"
    if rasch and args.link != "logit":
        parser.error("--model rasch needs --link logit")
    logistic = args.link == "logit"

    jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]
    from flexpyirt.experimental import (
        ExperimentalWarning,
        gibbs_logistic_2pl,
        gibbs_logistic_rasch,
        gibbs_probit_2pl,
    )

    sampler = gibbs_logistic_2pl if logistic else gibbs_probit_2pl
    if rasch:
        sampler = gibbs_logistic_rasch

    warnings.simplefilter("ignore", ExperimentalWarning)
    y = _simulate(args.seed, args.persons, args.items, logistic, rasch)
    variants = [
        ("augmented", False, False),
        ("augmented", True, False),
        ("augmented", False, True),
        ("augmented", True, True),
        ("asis", False, False),
        ("asis", True, True),
        ("collapsed", False, False),
        ("collapsed", True, True),
        ("hmc", False, False),
        ("hmc", True, True),
    ]
    if logistic:
        variants = [v for v in variants if v[0] != "asis"]
    if rasch:
        variants = [v for v in variants if v[0] != "hmc"]
    wanted = set(args.item_steps.split(","))
    variants = [v for v in variants if v[0] in wanted]
    print(
        f"model={args.model} link={args.link} N={args.persons} J={args.items} chains={args.chains} "
        f"warmup={args.warmup} draws={args.draws}"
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
        sampler(y, **run_settings)
        start = time.perf_counter()
        res = sampler(y, **run_settings)
        seconds = time.perf_counter() - start
        s = res.summary()
        ess_a = s.loc["latent_sd" if rasch else "a"]["ess_bulk"].min()
        ess_d = s.loc["d"]["ess_bulk"].min()
        print(
            f"{item_step:10} {int(location):>3} {int(scale):>5} {ess_a:7.0f} {ess_d:7.0f} "
            f"{s['ess_tail'].min():7.0f} {s['rhat'].max():6.3f} "
            f"{res.item_acceptance.mean():8.3f} {res.scale_acceptance.mean():9.3f} "
            f"{seconds:6.1f} {min(ess_a, ess_d) / seconds:7.1f}"
        )


if __name__ == "__main__":
    main()
