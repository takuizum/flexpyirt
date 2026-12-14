"""Fit the 30-factor confirmatory 2PL to the dichotomised IPIP-NEO-300 sample.

    python fit_model.py ipip300_30k.npz out/d250 --method somala --batch 250
    python fit_model.py ipip300_30k.npz out/full --method somala --batch 0
    python fit_model.py ipip300_30k.npz out/mhrm --method mhrm

An experiment for DESIGN.md §45.9 (g), not a supported use: ``with_factors()`` is capped at 9
factors, and the cap is lifted here. The estimates and the history are written to
``<out>.params.csv`` and ``<out>.history.csv``. The log-likelihood is not evaluated unless
``--loglik importance`` is given (DESIGN.md §45.13; the adaptive-QMC evaluation in 30 dimensions
did not finish in 10 minutes for 30,000 persons on 8 cores).
"""

import argparse
import json
import time
from typing import Any

import jax
import numpy as np
import pandas as pd

import flexpyirt.latent
import flexpyirt.model
import flexpyirt.quadrature
from flexpyirt import MHRM, SOMALA, Model, TwoPL, fit

DOMAINS = "NEOAC"  # item j (from 0) measures facet j mod 30; the facets cycle through the domains
N_FACETS = 30
N_ITEMS = 300


def main() -> None:
    """Fit the model with the method of the command line and save estimates and history."""
    parser = argparse.ArgumentParser()
    parser.add_argument("data")
    parser.add_argument("out")
    parser.add_argument("--method", choices=["somala", "mhrm", "mhrm_mala"], default="somala")
    parser.add_argument("--batch", type=int, default=250, help="0 uses all persons")
    parser.add_argument(
        "--batch-sampling", choices=["permutation", "independent"], default="permutation"
    )
    parser.add_argument("--n", type=int, default=30000)
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--tol", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--loglik", choices=["none", "importance"], default="none")
    parser.add_argument("--loglik-points", type=int, default=1000)
    args = parser.parse_args()

    jax.config.update("jax_enable_x64", True)
    for module in (flexpyirt.latent, flexpyirt.model, flexpyirt.quadrature):
        module.MAX_ADAPTIVE_FACTORS = N_FACETS  # type: ignore[attr-defined]

    responses = np.load(args.data)["y"][: args.n]
    items = [f"i{j + 1}" for j in range(N_ITEMS)]
    facets = {
        f"{DOMAINS[f % 5]}{f // 5 + 1}": [items[j] for j in range(f, N_ITEMS, N_FACETS)]
        for f in range(N_FACETS)
    }
    model = Model.uniform(TwoPL(), items=items).with_factors(facets)
    options: dict[str, Any] = {} if args.tol is None else {"tol": args.tol}
    options["loglik"] = None if args.loglik == "none" else args.loglik
    options["n_loglik_points"] = args.loglik_points
    method: SOMALA | MHRM
    if args.method == "somala":
        method = SOMALA(
            batch_size=args.batch or None,
            batch_sampling=args.batch_sampling,
            max_epochs=args.max_iter,
            **options,
        )
    else:
        sampler = "mala" if args.method == "mhrm_mala" else "random_walk"
        method = MHRM(sampler=sampler, max_cycles=args.max_iter, **options)  # type: ignore[arg-type]

    start = time.time()
    result = fit(
        model,
        pd.DataFrame(responses, columns=items),
        method=method,
        key=jax.random.key(args.seed),
        se=None,
        progress=True,
    )
    summary = {
        "args": vars(args),
        "seconds": time.time() - start,
        "converged": bool(result.converged),
        "loglik": float(result.loglik),
    }
    result.parameters.to_csv(args.out + ".params.csv", index=False)
    result.history.to_csv(args.out + ".history.csv", index=False)
    print(f"\n{summary['seconds']:.1f} s, converged {summary['converged']}")
    print(f"loglik {summary['loglik']}")
    with open(args.out + ".json", "w") as handle:
        json.dump(summary, handle)


if __name__ == "__main__":
    main()
