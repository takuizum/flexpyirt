r"""V95n reference: posterior of a two-factor logistic 3PL by NUTS in NumPyro (DESIGN.md §43.18).

The model and priors are those of ``flexpyirt.experimental.gibbs_logistic_3pl(..., factors=...)``
with the default ``GibbsPriors``, written directly: a confirmatory pattern of free slopes, each
:math:`a_{jk}\sim N(1,1)` truncated to :math:`a_{jk}>0` (fixed slopes 0); :math:`d_j\sim
N(0,2^2)`; :math:`g_j\sim\mathrm{Beta}(5,17)`; :math:`\boldsymbol\Phi\sim\mathrm{LKJ}(1)`
(NumPyro's ``LKJCholesky``); :math:`\boldsymbol\theta_i=\mathbf L\mathbf z_i`,
:math:`\mathbf z_i\sim N(\mathbf 0,\mathbf I)`; :math:`P(y_{ij}=1)=g_j+(1-g_j)\,
\mathrm{logistic}(\mathbf a_j^\top\boldsymbol\theta_i+d_j)` over the observed responses. NUTS
(Hoffman & Gelman, 2014) shares nothing with the Gibbs sampler but JAX: no guessing indicators, no
Pólya–Gamma augmentation, no conditional draws, no joint step, no correlation step, no moves.

Writes ``tests/reference/gibbs/v95n_factors_3pl_numpyro.json``: the responses (NaN as null), the
pattern, the generating values, and for the free slopes (item-major), ``d``, ``g``, the
correlation and the two coordinates of every fifth person (factor-major) the posterior mean, SD,
MCSE of the mean and SD, bulk ESS and :math:`\hat R` (flexpyirt's diagnostics, checked against R
``posterior`` in V95b).

Usage::

    uv run --group validation python validation/numpyro/v95n_factors_3pl_reference.py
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
N_PERSONS, MISSING, CORRELATION = 600, 0.05, 0.5
# Four items per factor and two cross-loading items.
PATTERN = np.array([[1, 0]] * 4 + [[0, 1]] * 4 + [[1, 1]] * 2, dtype=bool)
PERSON_STEP = 5
N_CHAINS, N_WARMUP, N_DRAWS = 4, 2000, 25_000


def simulate(seed: int = 101) -> tuple[np.ndarray, dict[str, Any]]:
    """Two-factor logistic 3PL responses, 5% missing at random."""
    rng = np.random.default_rng(seed)
    phi = np.array([[1.0, CORRELATION], [CORRELATION, 1.0]])
    theta = rng.normal(size=(N_PERSONS, 2)) @ np.linalg.cholesky(phi).T
    a = np.where(PATTERN, rng.uniform(1.0, 2.2, PATTERN.shape), 0.0)
    a[8:] *= 0.7
    d = rng.normal(0.0, 0.8, PATTERN.shape[0])
    g = rng.uniform(0.1, 0.3, PATTERN.shape[0])
    p = g + (1.0 - g) * expit(theta @ a.T + d)
    y = (rng.uniform(size=p.shape) < p).astype(float)
    y[rng.uniform(size=y.shape) < MISSING] = np.nan
    truth = {
        "a": a[PATTERN].tolist(),
        "d": d.tolist(),
        "g": g.tolist(),
        "cor": [CORRELATION],
        "theta": np.concatenate([theta[::PERSON_STEP, 0], theta[::PERSON_STEP, 1]]).tolist(),
    }
    return y, truth


def model(person: jax.Array, item: jax.Array, response: jax.Array) -> None:
    """Confirmatory two-factor logistic 3PL over the observed cells."""
    n_items, n_factors = PATTERN.shape
    rows, cols = np.nonzero(PATTERN)
    free = numpyro.sample(
        "a_free", dist.TruncatedNormal(1.0, 1.0, low=0.0).expand([len(rows)]).to_event(1)
    )
    a = jnp.zeros((n_items, n_factors)).at[rows, cols].set(free)
    d = numpyro.sample("d", dist.Normal(0.0, 2.0).expand([n_items]).to_event(1))
    g = numpyro.sample("g", dist.Beta(5.0, 17.0).expand([n_items]).to_event(1))
    chol = numpyro.sample("L", dist.LKJCholesky(n_factors, 1.0))
    z = numpyro.sample("z", dist.Normal(0.0, 1.0).expand([N_PERSONS, n_factors]).to_event(2))
    theta = numpyro.deterministic("theta", z @ chol.T)
    eta = jnp.sum(a[item] * theta[person], axis=1) + d[item]
    log_g, log_not_g = jnp.log(g[item]), jnp.log1p(-g[item])
    right = jnp.logaddexp(log_g, log_not_g + jax.nn.log_sigmoid(eta))
    wrong = log_not_g + jax.nn.log_sigmoid(-eta)
    numpyro.factor("y", jnp.sum(jnp.where(response > 0.5, right, wrong)))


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
        chain_method="vectorized",
        progress_bar=False,
    )
    start = time.perf_counter()
    mcmc.run(jax.random.key(2031), jnp.asarray(person), jnp.asarray(item), jnp.asarray(response))
    seconds = time.perf_counter() - start
    samples = {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=True).items()}
    divergences = int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())
    chol = samples["L"]
    cor = np.einsum("cdk,cdk->cd", chol[:, :, 1, :], chol[:, :, 0, :])[:, :, None]
    theta = samples["theta"][:, :, ::PERSON_STEP, :]
    theta = np.concatenate([theta[..., 0], theta[..., 1]], axis=2)
    ref = {
        "meta": {
            "case": "v95n_factors_3pl_numpyro",
            "package": "numpyro",
            "package_version": numpyro.__version__,
            "jax_version": jax.__version__,
            "sampler": "NUTS, target_accept_prob 0.9, LKJCholesky, non-centered theta",
            "n_chains": N_CHAINS,
            "n_warmup": N_WARMUP,
            "n_draws": N_DRAWS,
            "divergences": divergences,
            "seconds": round(seconds, 1),
            "prior": (
                "free a ~ N(1, 1) truncated to a > 0, d ~ N(0, 2^2), g ~ Beta(5, 17), "
                "Phi ~ LKJ(1), theta ~ N(0, Phi)"
            ),
            "n_persons": N_PERSONS,
            "slope_mask": PATTERN.astype(int).tolist(),
            "person_step": PERSON_STEP,
        },
        "responses": [[None if np.isnan(v) else int(v) for v in row] for row in y.tolist()],
        "true": truth,
        "a": summarize(samples["a_free"]),
        "d": summarize(samples["d"]),
        "g": summarize(samples["g"]),
        "cor": summarize(cor),
        "theta": summarize(theta),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "v95n_factors_3pl_numpyro.json"
    path.write_text(compact_json(ref) + "\n")
    blocks = ("a", "d", "g", "cor", "theta")
    worst = max(max(ref[b]["rhat"]) for b in blocks)  # type: ignore[index]
    least = min(min(ref[b]["ess_bulk"]) for b in blocks)  # type: ignore[index]
    print(f"wrote {path} ({seconds:.0f} s, {divergences} divergences)")
    print(f"largest rhat {worst:.4f}, smallest bulk ESS {least:.0f}")
    for b in ("g", "cor"):
        print(
            f"{b}: bulk ESS {min(ref[b]['ess_bulk']):.0f} to {max(ref[b]['ess_bulk']):.0f}, "  # type: ignore[index]
            f"largest rhat {max(ref[b]['rhat']):.4f}"
        )  # type: ignore[index]


if __name__ == "__main__":
    main()
