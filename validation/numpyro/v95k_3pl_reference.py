r"""V95k reference: posterior of a logistic 3PL model by NUTS in NumPyro (DESIGN.md §43.15).

The model and priors are those of ``flexpyirt.experimental.gibbs_logistic_3pl`` with the default
``GibbsPriors``, written directly: :math:`a_j\sim N(1,1)` truncated to :math:`a_j>0`,
:math:`d_j\sim N(0,2^2)`, :math:`g_j\sim\mathrm{Beta}(5,17)`, :math:`\theta_i\sim N(0,1)`;
:math:`P(y_{ij}=1)=g_j+(1-g_j)\,\mathrm{logistic}(a_j\theta_i+d_j)` over the observed responses
(Birnbaum, 1968). NUTS (Hoffman & Gelman, 2014) shares nothing with the Gibbs sampler but JAX:
no guessing indicators, no Pólya–Gamma augmentation, no conditional draws, no joint step.

Writes ``tests/reference/gibbs/v95k_3pl_numpyro.json``: the responses (NaN as null), the
generating values, and for ``a``, ``d``, ``g`` and every fifth person's ``theta`` the posterior
mean, SD, MCSE of the mean and SD, bulk ESS and :math:`\hat R` (flexpyirt's diagnostics, checked
against R ``posterior`` in V95b).

Usage::

    uv run --group validation python validation/numpyro/v95k_3pl_reference.py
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
N_PERSONS, N_ITEMS, MISSING = 600, 10, 0.05
PERSON_STEP = 5
N_CHAINS, N_WARMUP, N_DRAWS = 4, 2000, 25_000
GUESSING_ALPHA, GUESSING_BETA = 5.0, 17.0


def simulate(seed: int = 98) -> tuple[np.ndarray, dict[str, Any]]:
    """Logistic 3PL responses, 5% missing at random."""
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=N_PERSONS)
    a = np.linspace(0.8, 2.0, N_ITEMS)
    d = rng.normal(0.0, 1.0, N_ITEMS)
    g = np.linspace(0.1, 0.3, N_ITEMS)
    p = g + (1.0 - g) / (1.0 + np.exp(-(theta[:, None] * a + d)))
    y = (rng.uniform(size=p.shape) < p).astype(np.float64)
    y[rng.uniform(size=y.shape) < MISSING] = np.nan
    truth = {
        "a": a.tolist(),
        "d": d.tolist(),
        "g": g.tolist(),
        "theta": theta[::PERSON_STEP].tolist(),
    }
    return y, truth


def model(person: jax.Array, item: jax.Array, y: jax.Array) -> None:
    """Logistic 3PL over the observed cells (person, item, y)."""
    a = numpyro.sample("a", dist.TruncatedNormal(1.0, 1.0, low=0.0).expand([N_ITEMS]).to_event(1))
    d = numpyro.sample("d", dist.Normal(0.0, 2.0).expand([N_ITEMS]).to_event(1))
    g = numpyro.sample("g", dist.Beta(GUESSING_ALPHA, GUESSING_BETA).expand([N_ITEMS]).to_event(1))
    theta = numpyro.sample("theta", dist.Normal(0.0, 1.0).expand([N_PERSONS]).to_event(1))
    eta = a[item] * theta[person] + d[item]
    log_g, log_not_g = jnp.log(g[item]), jnp.log1p(-g[item])
    log_right = jnp.logaddexp(log_g, log_not_g + jax.nn.log_sigmoid(eta))
    log_wrong = log_not_g + jax.nn.log_sigmoid(-eta)
    numpyro.factor("y", jnp.sum(jnp.where(y == 1.0, log_right, log_wrong)))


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


def compact_json(value: Any, indent: int = 0) -> str:
    """JSON with one line per list of scalars (keeps the file short and diffable)."""
    pad = " " * indent
    if isinstance(value, dict):
        items = [
            f"{pad} {json.dumps(k)}: {compact_json(v, indent + 1).lstrip()}"
            for k, v in value.items()
        ]
        return pad + "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(value, list) and value and isinstance(value[0], list):
        rows = [pad + " " + json.dumps(row) for row in value]
        return pad + "[\n" + ",\n".join(rows) + "\n" + pad + "]"
    return pad + json.dumps(value)


def main() -> None:
    """Run NUTS and write the reference JSON."""
    y, truth = simulate()
    person, item = np.nonzero(~np.isnan(y))
    mcmc = MCMC(
        NUTS(model, target_accept_prob=0.95),
        num_warmup=N_WARMUP,
        num_samples=N_DRAWS,
        num_chains=N_CHAINS,
        chain_method="vectorized",
        progress_bar=False,
    )
    start = time.perf_counter()
    mcmc.run(
        jax.random.key(2029),
        jnp.asarray(person),
        jnp.asarray(item),
        jnp.asarray(y[person, item]),
    )
    seconds = time.perf_counter() - start
    samples = {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=True).items()}
    divergences = int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())
    ref = {
        "meta": {
            "case": "v95k_3pl_numpyro",
            "package": "numpyro",
            "package_version": numpyro.__version__,
            "jax_version": jax.__version__,
            "sampler": "NUTS, target_accept_prob 0.95",
            "n_chains": N_CHAINS,
            "n_warmup": N_WARMUP,
            "n_draws": N_DRAWS,
            "divergences": divergences,
            "seconds": round(seconds, 1),
            "prior": (
                "a ~ N(1, 1) truncated to a > 0, d ~ N(0, 2^2), g ~ Beta(5, 17), theta ~ N(0, 1)"
            ),
            "n_persons": N_PERSONS,
            "n_items": N_ITEMS,
            "person_step": PERSON_STEP,
        },
        "responses": [[None if np.isnan(v) else int(v) for v in row] for row in y.tolist()],
        "true": truth,
        "a": summarize(samples["a"]),
        "d": summarize(samples["d"]),
        "g": summarize(samples["g"]),
        "theta": summarize(samples["theta"][:, :, ::PERSON_STEP]),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "v95k_3pl_numpyro.json"
    path.write_text(compact_json(ref) + "\n")
    blocks = ("a", "d", "g", "theta")
    worst = max(max(ref[b]["rhat"]) for b in blocks)  # type: ignore[index]
    least = min(min(ref[b]["ess_bulk"]) for b in blocks)  # type: ignore[index]
    print(f"wrote {path} ({seconds:.0f} s, {divergences} divergences)")
    print(f"largest rhat {worst:.4f}, smallest bulk ESS {least:.0f}")


if __name__ == "__main__":
    main()
