r"""V101h reference: three linked periods with a hierarchical item prior by NUTS (DESIGN.md §49.14).

One bank of 40 items with two covariates; three periods of 800 persons take the 10 anchors and 10
items of their own, with populations N(0, 1), N(0.4, 1.2^2) and N(-0.3, 0.8^2). The reference is the
posterior of all responses under one model: :math:`(\log a_j,b_j)\sim N(\mathbf B^\top\mathbf x_j,
\boldsymbol\Sigma)` with the default ``GibbsPriors`` of ``item_covariates=``, period 1 fixed at
N(0, 1), and free means and SDs of the other periods (:math:`\mu\sim N(0,5^2)`,
:math:`\log\sigma\sim N(0,2^2)`). The links of periods 2 and 3 onto period 1 are therefore unknown
parameters, as they are for ``consensus_population(..., links=)``. The persons are integrated out
on 49 equally spaced nodes, so nothing is shared with the Gibbs samplers, which keep them.

Writes ``tests/reference/gibbs/v101_linked_periods_numpyro.json``: the responses (one string per
person: "0", "1", "." for an item not taken), the covariates, and the posterior means, SDs, bulk
ESS and :math:`\hat R` of ``log_a``, ``b``, ``coefficients`` (row-major over (covariate,
coordinate)),
``item_covariance`` (:math:`\Sigma_{11},\Sigma_{22},\Sigma_{12}`), ``mean`` and ``sd`` (periods 2, 3).

Usage::

    uv run --group validation python validation/numpyro/v101_linked_periods_reference.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

import numpyro  # noqa: E402
import numpyro.distributions as dist  # noqa: E402
from jax.scipy.special import logsumexp  # noqa: E402
from numpyro.infer import MCMC, NUTS, init_to_value  # noqa: E402

from flexpyirt.experimental import ess_bulk, rhat  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "tests" / "reference" / "gibbs"
N_ITEMS, N_ANCHORS, N_UNIQUE, N_PERSONS = 40, 10, 10, 800
POPULATIONS = [(0.0, 1.0), (0.4, 1.2), (-0.3, 0.8)]
N_CHAINS, N_WARMUP, N_DRAWS = 4, 500, 1000
TRUE_COEFFICIENTS = np.array([[0.2, -0.2], [0.2, 0.6], [-0.15, -0.4]])
TRUE_COVARIANCE = np.array([[0.06, 0.02], [0.02, 0.3]])


def simulate(seed: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Responses (period, person, item; NaN where not taken), covariates and true items."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(N_ITEMS, 2))
    design = np.column_stack([np.ones(N_ITEMS), x])
    xi = design @ TRUE_COEFFICIENTS + rng.multivariate_normal([0, 0], TRUE_COVARIANCE, N_ITEMS)
    a, b = np.exp(xi[:, 0]), xi[:, 1]
    y = np.full((3, N_PERSONS, N_ITEMS), np.nan)
    for m, (mu, sigma) in enumerate(POPULATIONS):
        start = N_ANCHORS + N_UNIQUE * m
        items = [*range(N_ANCHORS), *range(start, start + N_UNIQUE)]
        theta = rng.normal(mu, sigma, N_PERSONS)
        prob = 1.0 / (1.0 + np.exp(-a[items] * (theta[:, None] - b[items])))
        y[m][:, items] = rng.uniform(size=prob.shape) < prob
    return y, x, xi


def model(design: jax.Array, right: jax.Array, wrong: jax.Array) -> None:
    """Marginal likelihood of all periods; ``right`` and ``wrong`` are 0/1 indicators."""
    coef = numpyro.sample("coefficients", dist.Normal(0.0, 2.0).expand([3, 2]).to_event(2))
    cov = numpyro.sample(
        "item_covariance",
        dist.InverseWishart(4.0, scale_matrix=jnp.diag(jnp.array([0.25, 1.0]))),
    )
    xi = numpyro.sample(
        "xi", dist.MultivariateNormal(design @ coef, covariance_matrix=cov).to_event(1)
    )
    mean = numpyro.sample("mean", dist.Normal(0.0, 5.0).expand([2]).to_event(1))
    log_sd = numpyro.sample("log_sd", dist.Normal(0.0, 2.0).expand([2]).to_event(1))
    nodes = jnp.linspace(-6.0, 6.0, 49)
    log_weights = -0.5 * nodes**2 - logsumexp(-0.5 * nodes**2)
    means = jnp.concatenate([jnp.zeros(1), mean])
    sds = jnp.concatenate([jnp.ones(1), jnp.exp(log_sd)])
    theta = means[:, None] + sds[:, None] * nodes
    eta = jnp.exp(xi[:, 0]) * (theta[..., None] - xi[:, 1])
    log_lik = jnp.einsum("gnj,gqj->gnq", right, jax.nn.log_sigmoid(eta)) + jnp.einsum(
        "gnj,gqj->gnq", wrong, jax.nn.log_sigmoid(-eta)
    )
    numpyro.factor("y", logsumexp(log_lik + log_weights, axis=-1).sum())


def summarize(draws: np.ndarray) -> dict[str, list[float]]:
    """Posterior summaries of draws shaped (chains, draws, k)."""
    columns = [draws[:, :, j] for j in range(draws.shape[2])]
    return {
        "mean": [float(x.mean()) for x in columns],
        "sd": [float(x.std(ddof=1)) for x in columns],
        "ess_bulk": [ess_bulk(x) for x in columns],
        "rhat": [rhat(x) for x in columns],
    }


def main() -> None:
    """Run NUTS and write the reference JSON."""
    y, x, xi = simulate()
    design = np.column_stack([np.ones(N_ITEMS), x])
    start_values = {
        "xi": jnp.asarray(xi),
        "coefficients": jnp.asarray(TRUE_COEFFICIENTS),
        "item_covariance": jnp.asarray(TRUE_COVARIANCE),
        "mean": jnp.array([0.4, -0.3]),
        "log_sd": jnp.log(jnp.array([1.2, 0.8])),
    }
    mcmc = MCMC(
        NUTS(model, dense_mass=True, init_strategy=init_to_value(values=start_values)),
        num_warmup=N_WARMUP,
        num_samples=N_DRAWS,
        num_chains=N_CHAINS,
        chain_method="vectorized",
        progress_bar=False,
    )
    start = time.perf_counter()
    mcmc.run(
        jax.random.key(1),
        jnp.asarray(design),
        jnp.asarray(np.where(np.isnan(y), 0.0, y)),
        jnp.asarray(np.where(np.isnan(y), 0.0, 1.0 - y)),
    )
    s = {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=True).items()}
    seconds = time.perf_counter() - start
    cov = s["item_covariance"]
    quantities = {
        "log_a": s["xi"][..., 0],
        "b": s["xi"][..., 1],
        "coefficients": s["coefficients"].reshape(N_CHAINS, N_DRAWS, -1),
        "item_covariance": np.stack([cov[..., 0, 0], cov[..., 1, 1], cov[..., 0, 1]], axis=-1),
        "mean": s["mean"],
        "sd": np.exp(s["log_sd"]),
    }
    posterior = {name: summarize(draws) for name, draws in quantities.items()}
    ref = {
        "meta": {
            "case": "v101_linked_periods_numpyro",
            "package": "numpyro",
            "package_version": numpyro.__version__,
            "jax_version": jax.__version__,
            "sampler": "NUTS, dense mass matrix, persons integrated out on 49 nodes",
            "n_chains": N_CHAINS,
            "n_warmup": N_WARMUP,
            "n_draws": N_DRAWS,
            "divergences": int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum()),
            "seconds": round(seconds, 1),
        },
        "covariates": x.tolist(),
        "responses": [
            ["".join("." if np.isnan(v) else str(int(v)) for v in row) for row in period]
            for period in y
        ],
        "posterior": posterior,
    }
    print(ref["meta"])
    print("largest R-hat", max(max(q["rhat"]) for q in posterior.values()))
    print("smallest bulk ESS", min(min(q["ess_bulk"]) for q in posterior.values()))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "v101_linked_periods_numpyro.json").write_text(json.dumps(ref, indent=1) + "\n")


if __name__ == "__main__":
    main()
