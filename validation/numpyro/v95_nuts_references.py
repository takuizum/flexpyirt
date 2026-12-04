r"""V95h and V95g references: posteriors of the logistic 2PL and Rasch models by NUTS in NumPyro.

The models and priors are those of ``flexpyirt.experimental.gibbs_logistic_2pl`` and
``gibbs_logistic_rasch`` with the default ``GibbsPriors``, written directly (DESIGN.md §43.10–11):

- V95h, logistic 2PL: :math:`a_j\sim N(1,1)` truncated to :math:`a_j>0`, :math:`d_j\sim N(0,2^2)`,
  :math:`\theta_i\sim N(0,1)`, :math:`y_{ij}\sim\mathrm{Bernoulli}(\sigma(a_j\theta_i+d_j))`.
- V95g, logistic Rasch: :math:`\tau\sim N(1,1)` truncated to :math:`\tau>0`,
  :math:`d_j\sim N(0,2^2)`, :math:`z_i\sim N(0,1)`, :math:`\theta_i=\tau z_i`,
  :math:`y_{ij}\sim\mathrm{Bernoulli}(\sigma(\theta_i+d_j))` (non-centered, the easy geometry for
  NUTS).

Only the observed responses enter the likelihood. NUTS (Hoffman & Gelman, 2014) shares nothing
with the Gibbs samplers but JAX: no augmentation, no conditional draws, no group moves.

Writes ``tests/reference/gibbs/v95h_logistic_2pl_numpyro.json`` and ``v95g_rasch_numpyro.json``:
the responses (NaN as null), the generating values, and per parameter block the posterior mean,
SD, MCSE of the mean and SD, bulk ESS and :math:`\hat R` (flexpyirt's diagnostics, checked against
R ``posterior`` in V95b).

Usage::

    uv run --group validation python validation/numpyro/v95_nuts_references.py [--case h|g|all]
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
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
N_PERSONS, N_ITEMS, MISSING = 500, 8, 0.05
TAU = 1.3
N_CHAINS, N_WARMUP, N_DRAWS = 4, 2000, 25_000


def _responses(rng: np.random.Generator, eta: np.ndarray) -> np.ndarray:
    prob = 1.0 / (1.0 + np.exp(-eta))
    y = (rng.uniform(size=prob.shape) < prob).astype(float)
    y[rng.uniform(size=y.shape) < MISSING] = np.nan
    return y


def simulate_rasch(seed: int = 95) -> tuple[np.ndarray, dict[str, Any]]:
    """Rasch responses with latent SD 1.3 and 5% missing at random."""
    rng = np.random.default_rng(seed)
    theta = rng.normal(0.0, TAU, N_PERSONS)
    d = np.linspace(-2.0, 1.5, N_ITEMS)
    y = _responses(rng, theta[:, None] + d)
    return y, {"latent_sd": TAU, "d": d.tolist(), "theta": theta.tolist()}


def simulate_2pl(seed: int = 96) -> tuple[np.ndarray, dict[str, Any]]:
    """Logistic 2PL responses, slopes 0.8 to 2.5, and 5% missing at random."""
    rng = np.random.default_rng(seed)
    theta = rng.normal(0.0, 1.0, N_PERSONS)
    a = np.linspace(0.8, 2.5, N_ITEMS)
    d = np.linspace(-2.0, 1.5, N_ITEMS)[::-1].copy()
    y = _responses(rng, theta[:, None] * a + d)
    return y, {"a": a.tolist(), "d": d.tolist(), "theta": theta.tolist()}


def rasch_model(person: jax.Array, item: jax.Array, y: jax.Array) -> None:
    """Non-centered logistic Rasch model over the observed cells (person, item, y)."""
    tau = numpyro.sample("tau", dist.TruncatedNormal(1.0, 1.0, low=0.0))
    d = numpyro.sample("d", dist.Normal(0.0, 2.0).expand([N_ITEMS]).to_event(1))
    z = numpyro.sample("z", dist.Normal(0.0, 1.0).expand([N_PERSONS]).to_event(1))
    numpyro.sample("y", dist.Bernoulli(logits=tau * z[person] + d[item]), obs=y)


def two_pl_model(person: jax.Array, item: jax.Array, y: jax.Array) -> None:
    """Logistic 2PL with slopes truncated to be positive, over the observed cells."""
    a = numpyro.sample("a", dist.TruncatedNormal(1.0, 1.0, low=0.0).expand([N_ITEMS]).to_event(1))
    d = numpyro.sample("d", dist.Normal(0.0, 2.0).expand([N_ITEMS]).to_event(1))
    theta = numpyro.sample("theta", dist.Normal(0.0, 1.0).expand([N_PERSONS]).to_event(1))
    numpyro.sample("y", dist.Bernoulli(logits=a[item] * theta[person] + d[item]), obs=y)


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


def run_nuts(
    model: Callable[..., None], y: np.ndarray, seed: int
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Run NUTS on the observed cells of ``y``; return draws by chain and run metadata."""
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
        jax.random.key(seed),
        jnp.asarray(person),
        jnp.asarray(item),
        jnp.asarray(y[person, item]),
    )
    seconds = time.perf_counter() - start
    samples = {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=True).items()}
    meta = {
        "package": "numpyro",
        "package_version": numpyro.__version__,
        "jax_version": jax.__version__,
        "n_chains": N_CHAINS,
        "n_warmup": N_WARMUP,
        "n_draws": N_DRAWS,
        "divergences": int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum()),
        "seconds": round(seconds, 1),
        "n_persons": N_PERSONS,
        "n_items": N_ITEMS,
    }
    return samples, meta


def write(name: str, ref: dict[str, Any], blocks: tuple[str, ...]) -> None:
    """Write the reference JSON and print its convergence summary."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(ref, indent=1) + "\n")
    worst = max(max(ref[b]["rhat"]) for b in blocks)
    least = min(min(ref[b]["ess_bulk"]) for b in blocks)
    print(f"wrote {path} ({ref['meta']['seconds']} s, {ref['meta']['divergences']} divergences)")
    print(f"largest rhat {worst:.4f}, smallest bulk ESS {least:.0f}")


def _responses_json(y: np.ndarray) -> list[list[float | None]]:
    return [[None if np.isnan(v) else v for v in row] for row in y.tolist()]


def case_g() -> None:
    """V95g: logistic Rasch."""
    y, truth = simulate_rasch()
    samples, meta = run_nuts(rasch_model, y, seed=2026)
    tau = samples["tau"]
    ref = {
        "meta": {
            "case": "v95g_rasch_numpyro",
            "sampler": "NUTS, target_accept_prob 0.9, non-centered (z, tau)",
            "prior": "tau ~ N(1, 1) truncated to tau > 0, d ~ N(0, 2^2), z ~ N(0, 1)",
            **meta,
        },
        "responses": _responses_json(y),
        "true": truth,
        "latent_sd": summarize(tau[:, :, None]),
        "d": summarize(samples["d"]),
        "theta": summarize(tau[:, :, None] * samples["z"]),
    }
    write("v95g_rasch_numpyro", ref, ("latent_sd", "d", "theta"))


def case_h() -> None:
    """V95h: logistic 2PL."""
    y, truth = simulate_2pl()
    samples, meta = run_nuts(two_pl_model, y, seed=2027)
    ref = {
        "meta": {
            "case": "v95h_logistic_2pl_numpyro",
            "sampler": "NUTS, target_accept_prob 0.9",
            "prior": "a ~ N(1, 1) truncated to a > 0, d ~ N(0, 2^2), theta ~ N(0, 1)",
            "min_a": float(samples["a"].min()),
            **meta,
        },
        "responses": _responses_json(y),
        "true": truth,
        "a": summarize(samples["a"]),
        "d": summarize(samples["d"]),
        "theta": summarize(samples["theta"]),
    }
    write("v95h_logistic_2pl_numpyro", ref, ("a", "d", "theta"))


def main() -> None:
    """Run the requested cases."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["h", "g", "all"], default="all")
    args = parser.parse_args()
    if args.case in ("h", "all"):
        case_h()
    if args.case in ("g", "all"):
        case_g()


if __name__ == "__main__":
    main()
