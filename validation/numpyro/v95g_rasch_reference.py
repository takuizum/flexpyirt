r"""V95g reference: posterior of the logistic Rasch model by NUTS in NumPyro (DESIGN.md §43.11).

The model and priors are those of ``flexpyirt.experimental.gibbs_logistic_rasch`` with the default
``GibbsPriors``, written directly: :math:`\tau\sim N(1,1)` truncated to :math:`\tau>0`,
:math:`d_j\sim N(0,2^2)`, :math:`z_i\sim N(0,1)`, :math:`\theta_i=\tau z_i`,
:math:`y_{ij}\sim\mathrm{Bernoulli}(\sigma(\theta_i+d_j))` over the observed responses. NUTS
(Hoffman & Gelman, 2014) shares nothing with the Gibbs sampler but JAX: no augmentation, no
conditional draws, no group moves. The non-centered form is the easy geometry for NUTS.

Writes ``tests/reference/gibbs/v95g_rasch_numpyro.json``: the responses (NaN as null), and for
``latent_sd``, ``d`` and ``theta`` the posterior mean, SD, MCSE of the mean and SD, bulk ESS and
:math:`\hat R` (flexpyirt's diagnostics, checked against R ``posterior`` in V95b).

Usage::

    uv run --group validation python validation/numpyro/v95g_rasch_reference.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

import numpyro  # noqa: E402
import numpyro.distributions as dist  # noqa: E402
from numpyro.infer import MCMC, NUTS  # noqa: E402

from flexpyirt.experimental import ess_bulk, mcse_mean, mcse_sd, rhat  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "tests" / "reference" / "gibbs"
N_PERSONS, N_ITEMS, TAU, MISSING = 500, 8, 1.3, 0.05
N_CHAINS, N_WARMUP, N_DRAWS = 4, 2000, 25_000


def simulate(seed: int = 95) -> tuple[np.ndarray, dict[str, Any]]:
    """Rasch responses with latent SD 1.3 and 5% missing at random."""
    rng = np.random.default_rng(seed)
    theta = rng.normal(0.0, TAU, N_PERSONS)
    d = np.linspace(-2.0, 1.5, N_ITEMS)
    prob = 1.0 / (1.0 + np.exp(-(theta[:, None] + d)))
    y = (rng.uniform(size=prob.shape) < prob).astype(float)
    y[rng.uniform(size=y.shape) < MISSING] = np.nan
    return y, {"latent_sd": TAU, "d": d.tolist(), "theta": theta.tolist()}


def model(person: jax.Array, item: jax.Array, y: jax.Array) -> None:
    """Non-centered logistic Rasch model over the observed cells (person, item, y)."""
    tau = numpyro.sample("tau", dist.TruncatedNormal(1.0, 1.0, low=0.0))
    d = numpyro.sample("d", dist.Normal(0.0, 2.0).expand([N_ITEMS]).to_event(1))
    z = numpyro.sample("z", dist.Normal(0.0, 1.0).expand([N_PERSONS]).to_event(1))
    numpyro.sample("y", dist.Bernoulli(logits=tau * z[person] + d[item]), obs=y)


def summarize(draws: np.ndarray) -> dict[str, list[float]]:
    """Posterior summaries of draws shaped (chains, draws, k)."""
    keys = ("mean", "sd", "mcse_mean", "mcse_sd", "ess_bulk", "rhat")
    out: dict[str, list[float]] = {key: [] for key in keys}
    for j in range(draws.shape[2]):
        x = draws[:, :, j]
        out["mean"].append(float(x.mean()))
        out["sd"].append(float(x.std(ddof=1)))
        out["mcse_mean"].append(mcse_mean(x))
        out["mcse_sd"].append(mcse_sd(x))
        out["ess_bulk"].append(ess_bulk(x))
        out["rhat"].append(rhat(x))
    return out


def main() -> None:
    """Run NUTS and write the reference JSON."""
    y, truth = simulate()
    person, item = np.nonzero(~np.isnan(y))
    mcmc = MCMC(
        NUTS(model, target_accept_prob=0.9),
        num_warmup=N_WARMUP,
        num_samples=N_DRAWS,
        num_chains=N_CHAINS,
        chain_method="vectorized",
        progress_bar=False,
    )
    start = time.perf_counter()
    mcmc.run(
        jax.random.key(2026),
        jnp.asarray(person),
        jnp.asarray(item),
        jnp.asarray(y[person, item]),
    )
    seconds = time.perf_counter() - start
    samples = mcmc.get_samples(group_by_chain=True)
    tau = np.asarray(samples["tau"])
    d = np.asarray(samples["d"])
    theta = tau[:, :, None] * np.asarray(samples["z"])
    divergences = int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())
    ref = {
        "meta": {
            "case": "v95g_rasch_numpyro",
            "package": "numpyro",
            "package_version": numpyro.__version__,
            "jax_version": jax.__version__,
            "sampler": "NUTS, target_accept_prob 0.9, non-centered (z, tau)",
            "n_chains": N_CHAINS,
            "n_warmup": N_WARMUP,
            "n_draws": N_DRAWS,
            "divergences": divergences,
            "seconds": round(seconds, 1),
            "prior": "tau ~ N(1, 1) truncated to tau > 0, d ~ N(0, 2^2), z ~ N(0, 1)",
            "n_persons": N_PERSONS,
            "n_items": N_ITEMS,
        },
        "responses": [[None if np.isnan(v) else v for v in row] for row in y.tolist()],
        "true": truth,
        "latent_sd": summarize(tau[:, :, None]),
        "d": summarize(d),
        "theta": summarize(theta),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "v95g_rasch_numpyro.json"
    path.write_text(json.dumps(ref, indent=1) + "\n")
    worst = max(ref["latent_sd"]["rhat"] + ref["d"]["rhat"] + ref["theta"]["rhat"])
    least = min(ref["latent_sd"]["ess_bulk"] + ref["d"]["ess_bulk"] + ref["theta"]["ess_bulk"])
    print(f"wrote {path} ({seconds:.0f} s, {divergences} divergences)")
    print(f"largest rhat {worst:.4f}, smallest bulk ESS {least:.0f}")


if __name__ == "__main__":
    main()
