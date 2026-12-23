r"""V95p reference: posterior of a multiple-group logistic Rasch model by NUTS (DESIGN.md §43.21).

The model and priors are those of ``flexpyirt.experimental.gibbs_logistic_rasch(..., group=)`` with
the default ``GibbsPriors``, written directly: the reference group's SD :math:`\tau\sim N(1,1)`
truncated to :math:`\tau>0`, :math:`d_j\sim N(0,2^2)`; on the :math:`z` scale (relative to the
reference group) the focal groups' :math:`m_g\sim N(0,2^2)` and :math:`s_g\sim N(1,1)` truncated
to :math:`s_g>0`; :math:`z_i=m_g+s_ge_i`, :math:`e_i\sim N(0,1)` (:math:`m_1=0`, :math:`s_1=1`),
:math:`\theta_i=\tau z_i`, :math:`y_{ij}\sim\mathrm{Bernoulli}(\sigma(\theta_i+d_j))` over the
observed responses. The reported population parameters are on the :math:`\theta` scale,
:math:`\mu_g=\tau m_g` and :math:`\sigma_g=\tau s_g`, as the Gibbs sampler reports them. NUTS
(Hoffman & Gelman, 2014) shares nothing with the Gibbs sampler but JAX: no augmentation, no
conditional draws, no population step, no group moves.

Writes ``tests/reference/gibbs/v95p_rasch_groups_numpyro.json``: the responses (NaN as null), the
group labels, and for ``latent_sd``, ``d``, ``group_mean``, ``group_sd`` (focal groups) and
``theta`` the posterior mean, SD, MCSE of the mean and SD, bulk ESS and :math:`\hat R`
(flexpyirt's diagnostics, checked against R ``posterior`` in V95b). The draws are thinned by 2 to
keep the memory of the stored person draws small; NUTS draws are nearly independent, so little
precision is lost.

Usage::

    uv run --group validation python validation/numpyro/v95p_rasch_groups_reference.py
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
SIZES = (250, 150, 100)
MEANS, SDS = (0.0, 0.5, -0.7), (1.3, 0.9, 1.7)
N_ITEMS, MISSING = 8, 0.05
N_CHAINS, N_WARMUP, N_DRAWS, THIN = 4, 2000, 20_000, 2


def simulate(seed: int = 97) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Rasch responses for three groups, 5% missing at random."""
    rng = np.random.default_rng(seed)
    group = np.repeat(np.arange(len(SIZES)), SIZES)
    theta = np.concatenate([rng.normal(m, s, n) for n, m, s in zip(SIZES, MEANS, SDS, strict=True)])
    d = np.linspace(-2.0, 1.5, N_ITEMS)
    prob = 1.0 / (1.0 + np.exp(-(theta[:, None] + d)))
    y = (rng.uniform(size=prob.shape) < prob).astype(float)
    y[rng.uniform(size=y.shape) < MISSING] = np.nan
    truth = {
        "latent_sd": SDS[0],
        "d": d.tolist(),
        "group_mean": list(MEANS[1:]),
        "group_sd": list(SDS[1:]),
        "theta": theta.tolist(),
    }
    return y, group, truth


def model(group: jax.Array, person: jax.Array, item: jax.Array, y: jax.Array) -> None:
    """Multiple-group Rasch model over the observed cells, population on the z scale."""
    n_focal = len(SIZES) - 1
    tau = numpyro.sample("tau", dist.TruncatedNormal(1.0, 1.0, low=0.0))
    d = numpyro.sample("d", dist.Normal(0.0, 2.0).expand([N_ITEMS]).to_event(1))
    m = numpyro.sample("m", dist.Normal(0.0, 2.0).expand([n_focal]).to_event(1))
    s = numpyro.sample("s", dist.TruncatedNormal(1.0, 1.0, low=0.0).expand([n_focal]).to_event(1))
    e = numpyro.sample("e", dist.Normal(0.0, 1.0).expand([group.shape[0]]).to_event(1))
    z = jnp.concatenate([jnp.zeros(1), m])[group] + jnp.concatenate([jnp.ones(1), s])[group] * e
    eta = tau * z[person] + d[item]
    numpyro.factor("y", jnp.sum(y * jax.nn.log_sigmoid(eta) + (1.0 - y) * jax.nn.log_sigmoid(-eta)))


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
    y, group, truth = simulate()
    person, item = np.nonzero(~np.isnan(y))
    mcmc = MCMC(
        NUTS(model, target_accept_prob=0.9),
        num_warmup=N_WARMUP,
        num_samples=N_DRAWS,
        num_chains=N_CHAINS,
        thinning=THIN,
        chain_method="sequential",
        progress_bar=False,
    )
    start = time.perf_counter()
    mcmc.run(
        jax.random.key(2028),
        jnp.asarray(group),
        jnp.asarray(person),
        jnp.asarray(item),
        jnp.asarray(y[person, item]),
    )
    seconds = time.perf_counter() - start
    samples = {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=True).items()}
    divergences = int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())
    tau = samples["tau"]
    m_full = np.concatenate([np.zeros((*tau.shape, 1)), samples["m"]], axis=-1)
    s_full = np.concatenate([np.ones((*tau.shape, 1)), samples["s"]], axis=-1)
    # The persons in blocks, so that only one block of theta draws is in memory at a time.
    theta_summary: dict[str, list[float]] = {}
    for lo in range(0, group.shape[0], 50):
        block = slice(lo, lo + 50)
        g = group[block]
        theta = tau[..., None] * (m_full[..., g] + s_full[..., g] * samples["e"][..., block])
        for key, values in summarize(theta).items():
            theta_summary.setdefault(key, []).extend(values)
    ref = {
        "meta": {
            "case": "v95p_rasch_groups_numpyro",
            "package": "numpyro",
            "package_version": numpyro.__version__,
            "jax_version": jax.__version__,
            "sampler": "NUTS, target_accept_prob 0.9, non-centered persons",
            "n_chains": N_CHAINS,
            "n_warmup": N_WARMUP,
            "n_draws": N_DRAWS,
            "thin": THIN,
            "divergences": divergences,
            "seconds": round(seconds, 1),
            "prior": (
                "tau ~ N(1, 1) truncated to tau > 0, d ~ N(0, 2^2); z scale: reference "
                "z ~ N(0, 1), focal m_g ~ N(0, 2^2), s_g ~ N(1, 1) truncated to s_g > 0, "
                "z ~ N(m_g, s_g^2); theta = tau z; reported mu_g = tau m_g, sigma_g = tau s_g"
            ),
            "sizes": list(SIZES),
            "n_items": N_ITEMS,
        },
        "responses": [[None if np.isnan(v) else v for v in row] for row in y.tolist()],
        "group": [f"g{g}" for g in group.tolist()],
        "true": truth,
        "latent_sd": summarize(tau[:, :, None]),
        "d": summarize(samples["d"]),
        "group_mean": summarize(tau[..., None] * samples["m"]),
        "group_sd": summarize(tau[..., None] * samples["s"]),
        "theta": theta_summary,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "v95p_rasch_groups_numpyro.json"
    path.write_text(json.dumps(ref, indent=1) + "\n")
    blocks = ("latent_sd", "d", "group_mean", "group_sd", "theta")
    worst = max(max(ref[b]["rhat"]) for b in blocks)  # type: ignore[index]
    least = min(min(ref[b]["ess_bulk"]) for b in blocks)  # type: ignore[index]
    print(f"wrote {path} ({seconds:.0f} s, {divergences} divergences)")
    print(f"largest rhat {worst:.4f}, smallest bulk ESS {least:.0f}")


if __name__ == "__main__":
    main()
