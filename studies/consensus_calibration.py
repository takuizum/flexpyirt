"""Consensus calibration against a pooled fit and under anchor drift (DESIGN §47.19, V102c–d).

Three periods are simulated from one 2PL bank on the reference scale: ``--anchors`` anchors in every
period and ``--unique`` items of each period's own; populations N(0, 1), N(0.4, 1.2^2) and
N(-0.3, 0.8^2), so the true links of periods 2 and 3 onto period 1 are (A, B) = (1.2, 0.4) and
(0.8, -0.3). Each period is fitted with ``gibbs_logistic_2pl``.

(c) The consensus against one multiple-group ``gibbs_logistic_2pl`` of the stacked data (items a
    period did not administer are missing, period 1 is the reference group): the differences of the
    posterior means in units of the pooled posterior SD and the ratios of the SDs, for anchors and
    unique items, with the pseudo-Huber and the squared loss, and without the error of the links'
    target (DESIGN §47.21).
(d) ``--drift`` anchors of period 2 shifted in difficulty by +-1 (alternating), over ``--reps``
    data sets: RMSE against the generating values of period 2's unique items and of the anchors
    that did not drift, for pseudo-Huber with screening, pseudo-Huber without purification and the
    squared loss without purification; and the mean link of period 2.

The largest R-hat of every fit is printed: a fit that did not converge makes every comparison
meaningless.

Usage::

    uv run python -m studies.consensus_calibration [--persons 1000] [--anchors 12] [--unique 6]
        [--chains 4] [--draws 500] [--warmup 500] [--drift 3] [--reps 3] [--skip-pooled]
        [--skip-drift]
"""

from __future__ import annotations

import argparse
import time
import warnings
from collections.abc import Sequence
from typing import Any, Literal

import jax
import numpy as np
import pandas as pd

POPULATIONS = [(0.0, 1.0), (0.4, 1.2), (-0.3, 0.8)]


def simulate(
    seed: int, n_persons: int, n_anchors: int, n_unique: int, drift: dict[int, float]
) -> tuple[list[pd.DataFrame], np.ndarray, list[str]]:
    """Responses per period from one bank on the reference scale; ``drift`` acts on period 2."""
    rng = np.random.default_rng(seed)
    n_periods = len(POPULATIONS)
    n_items = n_anchors + n_periods * n_unique
    bank = np.column_stack([rng.uniform(0.8, 2.0, n_items), rng.normal(0.0, 1.0, n_items)])
    names = [f"A{j}" for j in range(n_anchors)] + [
        f"U{m}_{j}" for m in range(n_periods) for j in range(n_unique)
    ]
    frames = []
    for m, (mu, sigma) in enumerate(POPULATIONS):
        cols = list(range(n_anchors)) + list(
            range(n_anchors + m * n_unique, n_anchors + (m + 1) * n_unique)
        )
        params = bank[cols].copy()
        if m == 1:
            for j, shift in drift.items():
                params[j, 1] -= params[j, 0] * shift
        theta = rng.normal(mu, sigma, n_persons)
        prob = 1.0 / (1.0 + np.exp(-(theta[:, None] * params[:, 0] + params[:, 1])))
        frames.append(
            pd.DataFrame(
                (rng.random(prob.shape) < prob).astype(float), columns=[names[c] for c in cols]
            )
        )
    return frames, bank, names


def _column(summary: pd.DataFrame, parameter: str, names: list[str]) -> tuple[Any, Any]:
    rows = summary.xs(parameter, level="parameter").reindex(names)
    return rows["mean"].to_numpy(), rows["sd"].to_numpy()


def main(argv: Sequence[str] | None = None) -> None:
    """Run the study and print the tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persons", type=int, default=1000)
    parser.add_argument("--anchors", type=int, default=12)
    parser.add_argument("--unique", type=int, default=6)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--draws", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--drift", type=int, default=3)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--skip-pooled", action="store_true")
    parser.add_argument("--skip-drift", action="store_true")
    args = parser.parse_args(argv)
    jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]
    from flexpyirt.experimental import consensus_calibration, gibbs_logistic_2pl

    warnings.simplefilter("ignore")
    settings = {"n_chains": args.chains, "n_warmup": args.warmup, "n_draws": args.draws}

    def fit_periods(frames: list[pd.DataFrame], seed: int) -> dict[str, Any]:
        fits = {
            f"p{m + 1}": gibbs_logistic_2pl(frame, key=jax.random.key(1000 * seed + m), **settings)
            for m, frame in enumerate(frames)
        }
        worst = {label: float(fit.summary()["rhat"].max()) for label, fit in fits.items()}
        print(f"  largest R-hat per period: {worst}", flush=True)
        return fits

    if not args.skip_pooled:
        start = time.time()
        frames, _, names = simulate(args.seed, args.persons, args.anchors, args.unique, {})
        fits = fit_periods(frames, args.seed)
        stacked = pd.concat(frames, ignore_index=True)[names]
        group = np.repeat([f"p{m + 1}" for m in range(3)], [len(f) for f in frames])
        pooled = gibbs_logistic_2pl(
            stacked, key=jax.random.key(7), group=group, reference_group="p1", **settings
        ).summary()
        print(f"(c) pooled comparison ({time.time() - start:.0f} s of sampling)", flush=True)
        print(f"  largest R-hat of the pooled fit: {pooled['rhat'].max():.3f}", flush=True)
        anchors = [n for n in names if n.startswith("A")]
        unique = [n for n in names if n.startswith("U")]
        variants_c: list[tuple[Literal["pseudo_huber", "squared"], bool]] = [
            ("pseudo_huber", True),
            ("pseudo_huber", False),
            ("squared", True),
        ]
        for loss, corrected in variants_c:
            result = consensus_calibration(fits, loss=loss, target_uncertainty=corrected)
            print(f"  target_uncertainty={corrected}")
            summary = result.summary()
            for parameter in ("a", "d"):
                for label, subset in (("anchors", anchors), ("unique", unique)):
                    pm, ps = _column(pooled, parameter, subset)
                    cm, cs = _column(summary, parameter, subset)
                    z = np.abs(cm - pm) / ps
                    ratio = cs / ps
                    print(
                        f"  {loss:12s} {parameter} {label:7s} |dmean|/sd median {np.median(z):.3f}"
                        f" max {z.max():.3f}; sd ratio {ratio.min():.3f}-{ratio.max():.3f}"
                        f" (median {np.median(ratio):.3f})",
                        flush=True,
                    )
            for label in ("p2", "p3"):
                print(f"  {loss:12s} mean link {label}: {result.links[label].mean(axis=0)}")
            print(f"  {loss:12s} fallback items: {int(result.fallback.sum())}")

    if args.skip_drift:
        return
    n_drift = args.drift
    drift = {2 * j + 1: (1.0 if j % 2 == 0 else -1.0) for j in range(n_drift)}
    variants: dict[str, dict[str, Any]] = {
        "pseudo-Huber, screened": {},
        "pseudo-Huber, no purification": {"purification_fraction": 0.0},
        "squared, no purification": {"loss": "squared", "purification_fraction": 0.0},
    }
    errors: dict[str, list[np.ndarray]] = {k: [] for k in variants}
    links: dict[str, list[np.ndarray]] = {k: [] for k in variants}
    for rep in range(args.reps):
        seed = args.seed + 100 + rep
        frames, bank, names = simulate(seed, args.persons, args.anchors, args.unique, drift)
        fits = fit_periods(frames, seed)
        unique_cols = [names.index(f"U1_{j}") for j in range(args.unique)]
        stable = [j for j in range(args.anchors) if j not in drift]
        for label, kwargs in variants.items():
            result = consensus_calibration(fits, **kwargs)
            errors[label].append(
                np.stack(
                    [
                        np.mean((result.mean[unique_cols] - bank[unique_cols]) ** 2, axis=0),
                        np.mean((result.mean[stable] - bank[stable]) ** 2, axis=0),
                    ]
                )
            )
            links[label].append(result.links["p2"].mean(axis=0))
        print(f"(d) replication {rep + 1} done", flush=True)
    print(f"(d) drift of {n_drift} of {args.anchors} anchors in period 2, {args.reps} replications")
    print("  variant                         RMSE unique a / d   RMSE stable anchors a / d   link")
    for label in variants:
        rmse = np.sqrt(np.mean(errors[label], axis=0))
        mean_link = np.mean(links[label], axis=0)
        print(
            f"  {label:31s} {rmse[0, 0]:.3f} / {rmse[0, 1]:.3f}        "
            f"{rmse[1, 0]:.3f} / {rmse[1, 1]:.3f}           "
            f"({mean_link[0]:.3f}, {mean_link[1]:.3f})"
        )


if __name__ == "__main__":
    main()
