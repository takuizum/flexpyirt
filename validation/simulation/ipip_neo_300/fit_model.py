"""Fit the 30-factor confirmatory 2PL to the dichotomised IPIP-NEO-300 sample.

    python fit_model.py ipip300_30k.npz out/d250 --method somala --batch 250
    python fit_model.py ipip300_30k.npz out/full --method somala --batch 0
    python fit_model.py ipip300_30k.npz out/mhrm --method mhrm

An experiment for DESIGN.md §44.9 (g), not a supported use: ``with_factors()`` is capped at 9
factors, and the cap is lifted here. The estimates and the history are written to
``<out>.params.csv`` and ``<out>.history.csv`` when the optimisation ends. The result's
log-likelihood (adaptive QMC in 30 dimensions for 30,000 persons) is skipped: it did not finish
in 10 minutes on 8 cores.
"""

import argparse
import contextlib
import json
import time
from typing import Any

import jax
import numpy as np
import pandas as pd

import flexpyirt._mhrm as mhrm_module
import flexpyirt._somala as somala_module
import flexpyirt.latent
import flexpyirt.model
import flexpyirt.quadrature
from flexpyirt import MHRM, SOMALA, Model, TwoPL, fit

DOMAINS = "NEOAC"  # item j (from 0) measures facet j mod 30; the facets cycle through the domains
N_FACETS = 30
N_ITEMS = 300


class _StopError(Exception):
    """Raised in place of the log-likelihood evaluation."""


def main() -> None:
    """Fit the model with the method of the command line and save estimates and history."""
    parser = argparse.ArgumentParser()
    parser.add_argument("data")
    parser.add_argument("out")
    parser.add_argument("--method", choices=["somala", "mhrm", "mhrm_mala"], default="somala")
    parser.add_argument("--batch", type=int, default=250, help="0 uses all persons")
    parser.add_argument("--n", type=int, default=30000)
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--tol", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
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
    options = {} if args.tol is None else {"tol": args.tol}
    method: SOMALA | MHRM
    if args.method == "somala":
        method = SOMALA(batch_size=args.batch or None, max_epochs=args.max_iter, **options)
    else:
        sampler = "mala" if args.method == "mhrm_mala" else "random_walk"
        method = MHRM(sampler=sampler, max_cycles=args.max_iter, **options)  # type: ignore[arg-type]

    start = time.time()
    summary: dict[str, Any] = {"args": vars(args)}
    original_finish = mhrm_module.finish

    def finish(model: Any, prep: Any, st: Any, **kwargs: Any) -> Any:
        summary["seconds"] = time.time() - start
        summary["converged"] = bool(kwargs["converged"])
        pd.DataFrame(kwargs["history"]).to_csv(args.out + ".history.csv", index=False)
        return original_finish(model, prep, st, **kwargs)

    def skip_loglik(model: Any, prep: Any, params: pd.DataFrame, *rest: Any) -> Any:
        params.to_csv(args.out + ".params.csv", index=False)
        raise _StopError

    mhrm_module.finish = somala_module.finish = finish  # type: ignore[assignment]
    mhrm_module.result_loglik = skip_loglik  # type: ignore[assignment]
    with contextlib.suppress(_StopError):
        fit(
            model,
            pd.DataFrame(responses, columns=items),
            method=method,
            key=jax.random.key(args.seed),
            se=None,
            progress=True,
        )
    print(f"\noptimisation {summary['seconds']:.1f} s, converged {summary['converged']}")
    with open(args.out + ".json", "w") as handle:
        json.dump(summary, handle)


if __name__ == "__main__":
    main()
