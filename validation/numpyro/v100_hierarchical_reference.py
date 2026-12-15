r"""V100b reference: posterior of a hierarchical logistic 2PL by NUTS in NumPyro (DESIGN.md §48).

The model and priors are those of ``flexpyirt.experimental.gibbs_logistic_2pl(...,
item_covariates=)`` with the default ``GibbsPriors``, written directly:
:math:`\theta_i\sim N(0,1)`, :math:`(\log a_j,b_j)=\mathbf B^\top\mathbf x_j+\mathbf L\mathbf z_j`
with :math:`\mathbf z_j\sim N(\mathbf 0,\mathbf I)` and :math:`\mathbf L\mathbf L^\top=
\boldsymbol\Sigma` (non-centered),
:math:`\operatorname{vec}\mathbf B\sim N(\mathbf 0,2^2\mathbf I)`,
:math:`\boldsymbol\Sigma\sim\mathcal{IW}(4,\operatorname{diag}(0.25,1))` (NumPyro's
``InverseWishart``, whose density equals SciPy's), and
:math:`y_{ij}\sim\mathrm{Bernoulli}(\sigma(a_j(\theta_i-b_j)))` over the observed responses. NUTS
shares nothing with the Gibbs sampler but JAX: no augmentation, no conditional draws, no
Bartlett draw, no group moves.

Writes ``tests/reference/gibbs/v100_hierarchical_numpyro.json``: the responses (NaN as null), the
covariates (without the intercept), and for ``a``, ``d``, ``coefficients`` (row-major over
(covariate, coordinate)), ``item_covariance`` (:math:`\Sigma_{11},\Sigma_{22},\Sigma_{12}`) and
``theta`` the posterior mean, SD, MCSE of the mean and SD, bulk ESS and :math:`\hat R`.

Usage::

    uv run --group validation python validation/numpyro/v100_hierarchical_reference.py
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
N_PERSONS, N_ITEMS, MISSING = 400, 12, 0.05
N_CHAINS, N_WARMUP, N_DRAWS = 4, 2000, 25_000
COEFFICIENT_SD, COVARIANCE_DF = 2.0, 4.0
COVARIANCE_SCALE = np.diag([0.25, 1.0])
TRUE_COEFFICIENTS = np.array([[0.2, -0.2], [0.25, 0.6], [-0.15, -0.4]])
TRUE_COVARIANCE = np.array([[0.09, 0.03], [0.03, 0.36]])


def simulate(seed: int = 100) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Logistic 2PL responses from the hierarchical model, 5% missing at random."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(N_ITEMS, 2))
    design = np.column_stack([np.ones(N_ITEMS), x])
    xi = design @ TRUE_COEFFICIENTS + rng.multivariate_normal([0.0, 0.0], TRUE_COVARIANCE, N_ITEMS)
    a, b = np.exp(xi[:, 0]), xi[:, 1]
    theta = rng.normal(size=N_PERSONS)
    eta = a * (theta[:, None] - b)
    y = (rng.uniform(size=eta.shape) < 1.0 / (1.0 + np.exp(-eta))).astype(float)
    y[rng.uniform(size=y.shape) < MISSING] = np.nan
    truth = {
        "a": a.tolist(),
        "d": (-a * b).tolist(),
        "coefficients": TRUE_COEFFICIENTS.ravel().tolist(),
        "item_covariance": [TRUE_COVARIANCE[0, 0], TRUE_COVARIANCE[1, 1], TRUE_COVARIANCE[0, 1]],
    }
    return y, x, truth


def model(design: jax.Array, person: jax.Array, item: jax.Array, y: jax.Array) -> None:
    """Hierarchical logistic 2PL over the observed cells (person, item, y)."""
    n_features = design.shape[1]
    coef = numpyro.sample(
        "coefficients", dist.Normal(0.0, COEFFICIENT_SD).expand([n_features, 2]).to_event(2)
    )
    cov = numpyro.sample(
        "item_covariance",
        dist.InverseWishart(COVARIANCE_DF, scale_matrix=jnp.asarray(COVARIANCE_SCALE)),
    )
    z = numpyro.sample("z", dist.Normal(0.0, 1.0).expand([N_ITEMS, 2]).to_event(2))
    xi = design @ coef + z @ jnp.linalg.cholesky(cov).T
    a = numpyro.deterministic("a", jnp.exp(xi[:, 0]))
    numpyro.deterministic("d", -a * xi[:, 1])
    theta = numpyro.sample("theta", dist.Normal(0.0, 1.0).expand([N_PERSONS]).to_event(1))
    eta = a[item] * (theta[person] - xi[item, 1])
    numpyro.factor("y", jnp.sum(y * eta - jnp.logaddexp(0.0, eta)))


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
    y, x, truth = simulate()
    design = np.column_stack([np.ones(N_ITEMS), x])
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
        jax.random.key(2100),
        jnp.asarray(design),
        jnp.asarray(person),
        jnp.asarray(item),
        jnp.asarray(y[person, item]),
    )
    seconds = time.perf_counter() - start
    samples = {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=True).items()}
    divergences = int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())
    cov = samples["item_covariance"]
    cov_entries = np.stack([cov[..., 0, 0], cov[..., 1, 1], cov[..., 0, 1]], axis=-1)
    coefficients = samples["coefficients"].reshape(N_CHAINS, N_DRAWS, -1)
    ref = {
        "meta": {
            "case": "v100_hierarchical_numpyro",
            "package": "numpyro",
            "package_version": numpyro.__version__,
            "jax_version": jax.__version__,
            "sampler": "NUTS, target_accept_prob 0.9, non-centered items",
            "n_chains": N_CHAINS,
            "n_warmup": N_WARMUP,
            "n_draws": N_DRAWS,
            "divergences": divergences,
            "seconds": round(seconds, 1),
            "prior": (
                "theta ~ N(0, 1); (log a, b) ~ N(B'x, Sigma); vec B ~ N(0, 2^2 I); "
                "Sigma ~ IW(4, diag(0.25, 1))"
            ),
            "n_persons": N_PERSONS,
            "n_items": N_ITEMS,
        },
        "responses": [[None if np.isnan(v) else v for v in row] for row in y.tolist()],
        "covariates": x.tolist(),
        "true": truth,
        "a": summarize(samples["a"]),
        "d": summarize(samples["d"]),
        "coefficients": summarize(coefficients),
        "item_covariance": summarize(cov_entries),
        "theta": summarize(samples["theta"]),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "v100_hierarchical_numpyro.json"
    path.write_text(json.dumps(ref, indent=1) + "\n")
    blocks = ("a", "d", "coefficients", "item_covariance", "theta")
    worst = max(max(ref[b]["rhat"]) for b in blocks)  # type: ignore[index]
    least = min(min(ref[b]["ess_bulk"]) for b in blocks)  # type: ignore[index]
    print(f"wrote {path} ({seconds:.0f} s, {divergences} divergences)")
    print(f"largest rhat {worst:.4f}, smallest bulk ESS {least:.0f}")


if __name__ == "__main__":
    main()
