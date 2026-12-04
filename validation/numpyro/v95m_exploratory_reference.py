r"""V95m reference: posterior of a two-factor exploratory logistic 2PL by NUTS (DESIGN.md §43.17).

The model and priors are those of ``flexpyirt.experimental.gibbs_logistic_2pl(..., factors=2)``
with the default ``GibbsPriors``, written directly: every item loads on both factors with
unconstrained slopes :math:`\mathbf a_j\sim N(\mathbf 0,\mathbf I)`; :math:`d_j\sim N(0,2^2)`;
:math:`\boldsymbol\theta_i\sim N(\mathbf 0,\mathbf I)`;
:math:`P(y_{ij}=1)=\sigma(\mathbf a_j^\top\boldsymbol\theta_i+d_j)` over the observed responses.
The posterior is invariant under rotations, so only rotation-invariant quantities are summarized:
the communalities :math:`h_j^2=\lVert\boldsymbol\lambda_j\rVert^2` and the off-diagonal entries
:math:`\boldsymbol\lambda_j^\top\boldsymbol\lambda_k` of :math:`\boldsymbol\Lambda
\boldsymbol\Lambda^\top`, with :math:`\boldsymbol\lambda_j=(\mathbf a_j/1.702)/
\sqrt{1+\lVert\mathbf a_j/1.702\rVert^2}`; the intercepts; and
:math:`\lVert\boldsymbol\theta_i\rVert^2` for every fifth person. NUTS (Hoffman & Gelman, 2014)
shares nothing with the Gibbs sampler but JAX: no augmentation, no conditional draws, no moves, no
rotation or alignment.

Writes ``tests/reference/gibbs/v95m_exploratory_numpyro.json``: the responses (NaN as null), the
generating values, and for each quantity the posterior mean, SD, MCSE of the mean and SD, bulk ESS
and :math:`\hat R` (flexpyirt's diagnostics, checked against R ``posterior`` in V95b).

Usage::

    uv run --group validation python validation/numpyro/v95m_exploratory_reference.py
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
from scipy.special import expit  # noqa: E402

from flexpyirt.experimental import ess_bulk, mcse_mean, mcse_sd, rhat  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "tests" / "reference" / "gibbs"
N_PERSONS, N_FACTORS, MISSING, CORRELATION = 500, 2, 0.05, 0.3
# Standardized generating loadings: three items per factor and two cross-loading items.
LOADINGS = np.array(
    [
        [0.75, 0.0],
        [0.7, 0.05],
        [0.65, 0.0],
        [0.45, 0.4],
        [0.4, 0.45],
        [0.0, 0.7],
        [0.05, 0.75],
        [0.0, 0.65],
    ]
)
SCALE = 1.702
PERSON_STEP = 5
N_CHAINS, N_WARMUP, N_DRAWS, THIN = 4, 2000, 25_000, 5
GIBBS_KEY, GIBBS_DRAWS = 211, 5000


def simulate(seed: int = 101) -> tuple[np.ndarray, dict[str, Any]]:
    r"""Two correlated factors, 5% missing at random.

    The model's orthogonal factors are no restriction: correlated factors with loadings
    :math:`\boldsymbol\Lambda` are orthogonal factors with :math:`\boldsymbol\Lambda\mathbf L`,
    :math:`\boldsymbol\Phi=\mathbf L\mathbf L^\top`.
    """
    rng = np.random.default_rng(seed)
    phi = np.array([[1.0, CORRELATION], [CORRELATION, 1.0]])
    theta = rng.normal(size=(N_PERSONS, N_FACTORS)) @ np.linalg.cholesky(phi).T
    a = SCALE * LOADINGS / np.sqrt(1.0 - np.sum(LOADINGS**2, axis=1, keepdims=True))
    d = rng.normal(0.0, 0.8, len(LOADINGS))
    y = (rng.uniform(size=(N_PERSONS, len(LOADINGS))) < expit(theta @ a.T + d)).astype(float)
    y[rng.uniform(size=y.shape) < MISSING] = np.nan
    return y, {"loadings": LOADINGS.tolist(), "correlation": CORRELATION, "d": d.tolist()}


def model(person: jax.Array, item: jax.Array, response: jax.Array) -> None:
    """Exploratory two-factor logistic 2PL over the observed cells."""
    n_items = len(LOADINGS)
    a = numpyro.sample("a", dist.Normal(0.0, 1.0).expand([n_items, N_FACTORS]).to_event(2))
    d = numpyro.sample("d", dist.Normal(0.0, 2.0).expand([n_items]).to_event(1))
    theta = numpyro.sample(
        "theta", dist.Normal(0.0, 1.0).expand([N_PERSONS, N_FACTORS]).to_event(2)
    )
    eta = jnp.sum(a[item] * theta[person], axis=1) + d[item]
    numpyro.sample("y", dist.Bernoulli(logits=eta), obs=response)


def invariants(a: np.ndarray, theta: np.ndarray) -> dict[str, np.ndarray]:
    """Rotation-invariant draws from slopes (c, s, J, K) and persons (c, s, N, K)."""
    scaled = a / SCALE
    lam = scaled / np.sqrt(1.0 + np.sum(scaled**2, axis=-1, keepdims=True))
    cross = np.einsum("csjk,csmk->csjm", lam, lam)
    upper = np.triu_indices(lam.shape[2], k=1)
    return {
        "h2": np.sum(lam**2, axis=-1),
        "cross": cross[:, :, upper[0], upper[1]],
        "theta_sq": np.sum(theta[:, :, ::PERSON_STEP] ** 2, axis=-1),
    }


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
    response = y[person, item]
    mcmc = MCMC(
        NUTS(model, target_accept_prob=0.9),
        num_warmup=N_WARMUP,
        num_samples=N_DRAWS,
        num_chains=N_CHAINS,
        thinning=THIN,
        chain_method="vectorized",
        progress_bar=False,
    )
    start = time.perf_counter()
    mcmc.run(jax.random.key(2031), jnp.asarray(person), jnp.asarray(item), jnp.asarray(response))
    seconds = time.perf_counter() - start
    samples = {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=True).items()}
    divergences = int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())
    inv = invariants(samples["a"], samples["theta"])
    ref = {
        "meta": {
            "case": "v95m_exploratory_numpyro",
            "package": "numpyro",
            "package_version": numpyro.__version__,
            "jax_version": jax.__version__,
            "sampler": "NUTS, target_accept_prob 0.9, unconstrained slopes",
            "n_chains": N_CHAINS,
            "n_warmup": N_WARMUP,
            "n_draws": N_DRAWS,
            "thin": THIN,
            "divergences": divergences,
            "seconds": round(seconds, 1),
            "prior": "a_j ~ N(0, I), d ~ N(0, 2^2), theta ~ N(0, I)",
            "n_persons": N_PERSONS,
            "n_factors": N_FACTORS,
            "person_step": PERSON_STEP,
            "gibbs_key": GIBBS_KEY,
            "gibbs_draws": GIBBS_DRAWS,
        },
        "responses": [[None if np.isnan(v) else int(v) for v in row] for row in y.tolist()],
        "true": truth,
        "h2": summarize(inv["h2"]),
        "d": summarize(samples["d"]),
        "cross": summarize(inv["cross"]),
        "theta_sq": summarize(inv["theta_sq"]),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "v95m_exploratory_numpyro.json"
    path.write_text(compact_json(ref) + "\n")
    blocks = ("h2", "d", "cross", "theta_sq")
    worst = max(max(ref[b]["rhat"]) for b in blocks)  # type: ignore[index]
    least = min(min(ref[b]["ess_bulk"]) for b in blocks)  # type: ignore[index]
    print(f"wrote {path} ({seconds:.0f} s, {divergences} divergences)")
    print(f"largest rhat {worst:.4f}, smallest bulk ESS {least:.0f}")


if __name__ == "__main__":
    main()
