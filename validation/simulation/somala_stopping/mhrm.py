"""Where the stopping rule of MH-RM stops, and how far from the reference (DESIGN.md §46.7).

python mhrm.py OUT_s1.npz MODE D PER N ...      (the arguments of record.py after SEED)

Fits the data of a trajectory of ``record.py`` with the default ``MHRM()`` (three seeds) and
prints the stage-III cycles and the error in units of the complete-data standard error. The
reference is that of ``rules.py``: BA-EM, or the last 1000 epochs of the SOMALA run.
"""

import sys
import warnings

import jax
import numpy as np
import pandas as pd
from validation.simulation.somala_stopping.record import build
from validation.simulation.somala_stopping.rules import REFERENCE, WINDOW, rms

from flexpyirt import MHRM, fit


def main() -> None:
    """Fit by MH-RM and print the error of every seed."""
    jax.config.update("jax_enable_x64", True)
    z = np.load(sys.argv[1])
    model, y, items, _, _ = build(sys.argv[2:])
    reference = z["mle"] if z["mle"].size else z["iterates"][-REFERENCE * WINDOW :].mean(0)
    se = z["se"][-1]
    for seed in range(1 if sys.argv[2] == "ipip" else 3):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = fit(
                model,
                pd.DataFrame(y, columns=items),
                method=MHRM(loglik=None),
                key=jax.random.key(seed),
                se=None,
            )
        error = np.abs(np.asarray(result._eta) - reference) / se
        stage3 = int((result.history["stage"] == 3).sum())
        print(
            f"{sys.argv[1].rsplit('/', 1)[-1]} seed {seed}: converged {result.converged}, "
            f"stage-III cycles {stage3}, last change "
            f"{result.history['max_change'].iloc[-1]:.1e}, error rms {rms(error):.3f} "
            f"max {error.max():.2f} SE",
            flush=True,
        )


if __name__ == "__main__":
    main()
