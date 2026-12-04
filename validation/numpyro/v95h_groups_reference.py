r"""V95h reference: posterior of a multiple-group probit 2PL by NUTS in NumPyro (DESIGN.md §43.13).

The model and priors are those of ``flexpyirt.experimental.gibbs_probit_2pl(..., group=)`` with the
default ``GibbsPriors``, written directly: :math:`a_j\sim N(1,1)` truncated to :math:`a_j>0`,
:math:`d_j\sim N(0,2^2)`; the reference group :math:`\theta_i\sim N(0,1)`; for the focal groups
:math:`\mu_g\sim N(0,2^2)`, :math:`\sigma_g\sim N(1,1)` truncated to :math:`\sigma_g>0` and
:math:`\theta_i=\mu_g+\sigma_gz_i`, :math:`z_i\sim N(0,1)`;
:math:`y_{ij}\sim\mathrm{Bernoulli}(\Phi(a_j\theta_i+d_j))` over the observed responses. NUTS
(Hoffman & Gelman, 2014) shares nothing with the Gibbs sampler but JAX: no augmentation, no
conditional draws, no population step, no group moves. The non-centered form of the persons is the
easy geometry for NUTS.

Writes ``tests/reference/gibbs/v95h_groups_numpyro.json``: the responses (NaN as null), the group
labels, and for ``a``, ``d``, ``group_mean``, ``group_sd`` (focal groups) and ``theta`` the
posterior mean, SD, MCSE of the mean and SD, bulk ESS and :math:`\hat R` (flexpyirt's
diagnostics, checked against R ``posterior`` in V95b).

Usage::

    uv run --group validation python validation/numpyro/v95h_groups_reference.py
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
from jax.scipy.special import log_ndtr  # noqa: E402
from numpyro.infer import MCMC, NUTS  # noqa: E402
from scipy.stats import norm  # noqa: E402

from flexpyirt.experimental import ess_bulk, mcse_mean, mcse_sd, rhat  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "tests" / "reference" / "gibbs"
SIZES = (300, 200, 200)
MEANS, SDS = (0.0, 0.5, -0.6), (1.0, 0.7, 1.3)
N_ITEMS, MISSING = 8, 0.05
N_CHAINS, N_WARMUP, N_DRAWS = 4, 2000, 25_000


def simulate(seed: int = 96) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Probit 2PL responses for three groups, 5% missing at random."""
    rng = np.random.default_rng(seed)
    group = np.repeat(np.arange(len(SIZES)), SIZES)
    theta = np.concatenate([rng.normal(m, s, n) for n, m, s in zip(SIZES, MEANS, SDS, strict=True)])
    a = np.linspace(0.6, 1.8, N_ITEMS)
    d = np.linspace(-1.5, 1.2, N_ITEMS)
    eta = theta[:, None] * a + d
    y = (rng.uniform(size=eta.shape) < norm.cdf(eta)).astype(float)
    y[rng.uniform(size=y.shape) < MISSING] = np.nan
    truth = {
        "a": a.tolist(),
        "d": d.tolist(),
        "group_mean": list(MEANS[1:]),
        "group_sd": list(SDS[1:]),
        "theta": theta.tolist(),
    }
    return y, group, truth


def model(group: jax.Array, person: jax.Array, item: jax.Array, y: jax.Array) -> None:
    """Multiple-group probit 2PL over the observed cells (person, item, y)."""
    n_focal = len(SIZES) - 1
    a = numpyro.sample("a", dist.TruncatedNormal(1.0, 1.0, low=0.0).expand([N_ITEMS]).to_event(1))
    d = numpyro.sample("d", dist.Normal(0.0, 2.0).expand([N_ITEMS]).to_event(1))
    mu = numpyro.sample("group_mean", dist.Normal(0.0, 2.0).expand([n_focal]).to_event(1))
    sigma = numpyro.sample(
        "group_sd", dist.TruncatedNormal(1.0, 1.0, low=0.0).expand([n_focal]).to_event(1)
    )
    z = numpyro.sample("z", dist.Normal(0.0, 1.0).expand([group.shape[0]]).to_event(1))
    mean = jnp.concatenate([jnp.zeros(1), mu])[group]
    sd = jnp.concatenate([jnp.ones(1), sigma])[group]
    theta = numpyro.deterministic("theta", mean + sd * z)
    eta = a[item] * theta[person] + d[item]
    numpyro.factor("y", jnp.sum(y * log_ndtr(eta) + (1.0 - y) * log_ndtr(-eta)))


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
        chain_method="vectorized",
        progress_bar=False,
    )
    start = time.perf_counter()
    mcmc.run(
        jax.random.key(2027),
        jnp.asarray(group),
        jnp.asarray(person),
        jnp.asarray(item),
        jnp.asarray(y[person, item]),
    )
    seconds = time.perf_counter() - start
    samples = {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=True).items()}
    divergences = int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())
    ref = {
        "meta": {
            "case": "v95h_groups_numpyro",
            "package": "numpyro",
            "package_version": numpyro.__version__,
            "jax_version": jax.__version__,
            "sampler": "NUTS, target_accept_prob 0.9, non-centered persons",
            "n_chains": N_CHAINS,
            "n_warmup": N_WARMUP,
            "n_draws": N_DRAWS,
            "divergences": divergences,
            "seconds": round(seconds, 1),
            "prior": (
                "a ~ N(1, 1) truncated to a > 0, d ~ N(0, 2^2), reference theta ~ N(0, 1), "
                "focal mu_g ~ N(0, 2^2), sigma_g ~ N(1, 1) truncated to sigma_g > 0"
            ),
            "sizes": list(SIZES),
            "n_items": N_ITEMS,
        },
        "responses": [[None if np.isnan(v) else v for v in row] for row in y.tolist()],
        "group": [f"g{g}" for g in group.tolist()],
        "true": truth,
        "a": summarize(samples["a"]),
        "d": summarize(samples["d"]),
        "group_mean": summarize(samples["group_mean"]),
        "group_sd": summarize(samples["group_sd"]),
        "theta": summarize(samples["theta"]),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "v95h_groups_numpyro.json"
    path.write_text(json.dumps(ref, indent=1) + "\n")
    blocks = ("a", "d", "group_mean", "group_sd", "theta")
    worst = max(max(ref[b]["rhat"]) for b in blocks)  # type: ignore[index]
    least = min(min(ref[b]["ess_bulk"]) for b in blocks)  # type: ignore[index]
    print(f"wrote {path} ({seconds:.0f} s, {divergences} divergences)")
    print(f"largest rhat {worst:.4f}, smallest bulk ESS {least:.0f}")


if __name__ == "__main__":
    main()
