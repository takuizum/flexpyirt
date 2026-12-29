r"""Do the stopping rules of MH-RM see an unfinished fit? (DESIGN.md §42.3).

python hard.py N [RHO] [LOW] [HIGH]

Two factors of six 2PL items, slopes uniform on (LOW, HIGH), correlation RHO: with a high
correlation and weak items the correlation moves by a small part of its distance to the maximum
per cycle. Prints, for both samplers and both rules, where ``MHRM`` stops, whether it reports
convergence, the correlation, and the error against BA-EM in standard errors (Oakes): root mean
square over the parameters, and of the correlation.
"""

import sys
import warnings

import jax
import numpy as np
import pandas as pd

from flexpyirt import BAEM, MHRM, Model, TwoPL, fit


def main() -> None:
    """Fit and print."""
    jax.config.update("jax_enable_x64", True)
    warnings.simplefilter("ignore")
    n = int(sys.argv[1])
    given = [float(v) for v in sys.argv[2:5]]
    rho, low, high = given or (0.95, 0.5, 1.0)
    rng = np.random.default_rng(5)
    a, b = rng.uniform(low, high, 12), rng.normal(size=12)
    theta = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=n)
    p = 1 / (1 + np.exp(-(a * theta[:, np.repeat([0, 1], 6)] + b)))
    items = [f"i{j}" for j in range(12)]
    data = pd.DataFrame((rng.random(p.shape) < p).astype(int), columns=items)
    model = Model.uniform(TwoPL(), items=items).with_factors({"F1": items[:6], "F2": items[6:]})
    em = fit(model, data, method=BAEM(tol=1e-6, max_iter=20_000, anderson=True), se="oakes")
    assert em.vcov is not None
    se = np.sqrt(np.diag(em.vcov))
    mle = np.asarray(em._eta)
    print(f"N={n} rho={rho}: BA-EM {em.converged}, correlation {mle[-1]:.4f} (SE {se[-1]:.4f})")
    for sampler in ("random_walk", "mala"):
        for rule in ("absolute", "relative"):
            method = MHRM(sampler=sampler, stopping=rule, max_cycles=1000, loglik=None)  # type: ignore[arg-type]
            res = fit(model, data, method=method, key=jax.random.key(1), se=None)
            error = (np.asarray(res._eta) - mle) / se
            print(
                f"  {sampler} {rule}: {res.n_iter} cycles, converged {res.converged}, correlation "
                f"{res._eta[-1]:.4f}, error {np.sqrt(np.mean(error**2)):.2f} SE, of the "
                f"correlation {error[-1]:.1f} SE",
                flush=True,
            )


if __name__ == "__main__":
    main()
