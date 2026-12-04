r"""V95j reference: posterior of a probit graded model by NUTS in NumPyro (DESIGN.md §43.14).

The model and priors are those of ``flexpyirt.experimental.gibbs_probit_graded`` with the default
``GibbsPriors``, written directly: :math:`a_j\sim N(1,1)` truncated to :math:`a_j>0`; the
thresholds of item :math:`j` independent :math:`N(0,2^2)` restricted to
:math:`d_{j1}>\dots>d_{j,K_j-1}`; :math:`\theta_i\sim N(0,1)`;
:math:`P(y_{ij}=k)=\Phi(a_j\theta_i+d_{jk})-\Phi(a_j\theta_i+d_{j,k+1})` over the observed
responses (:math:`d_{j0}=+\infty`, :math:`d_{jK_j}=-\infty`). The order constraint is NumPyro's
``ordered_vector`` (an improper uniform on the ordered set, mapped to the unconstrained space with
its Jacobian) with the normal density added as a factor; the restriction's normalizing constant
:math:`1/(K_j-1)!` is free of parameters. NUTS (Hoffman & Gelman, 2014) shares nothing with the
Gibbs sampler but JAX: no augmentation, no conditional draws, no group moves.

Items have 2 to 5 categories (mixed formats). Writes
``tests/reference/gibbs/v95j_graded_numpyro.json``: the responses (NaN as null), the generating
values, and for ``a``, each threshold (``d``, item-major over the real thresholds) and every
fifth person's ``theta`` the posterior mean, SD, MCSE of the mean and SD, bulk ESS and
:math:`\hat R` (flexpyirt's diagnostics, checked against R ``posterior`` in V95b).

Usage::

    uv run --group validation python validation/numpyro/v95j_graded_reference.py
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
from numpyro.distributions import constraints  # noqa: E402
from numpyro.infer import MCMC, NUTS  # noqa: E402
from scipy.stats import norm  # noqa: E402

from flexpyirt.experimental import ess_bulk, mcse_mean, mcse_sd, rhat  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "tests" / "reference" / "gibbs"
N_PERSONS, MISSING = 500, 0.05
N_CATEGORIES = (2, 3, 4, 5, 3, 4, 5, 2)
PERSON_STEP = 5
N_CHAINS, N_WARMUP, N_DRAWS = 4, 2000, 25_000
OUTER = 1.0e3


def simulate(seed: int = 97) -> tuple[np.ndarray, dict[str, Any]]:
    """Probit graded responses, 5% missing at random."""
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=N_PERSONS)
    a = np.linspace(0.7, 2.0, len(N_CATEGORIES))
    thresholds = [np.sort(rng.normal(0.0, 1.2, k - 1))[::-1] for k in N_CATEGORIES]
    y = np.empty((N_PERSONS, len(N_CATEGORIES)))
    for j, d in enumerate(thresholds):
        at_least = norm.cdf(a[j] * theta[:, None] + d[None, :])
        y[:, j] = (rng.uniform(size=N_PERSONS)[:, None] < at_least).sum(axis=1)
    y[rng.uniform(size=y.shape) < MISSING] = np.nan
    truth = {
        "a": a.tolist(),
        "d": [float(v) for d in thresholds for v in d],
        "theta": theta[::PERSON_STEP].tolist(),
    }
    return y, truth


def log_prob_between(lower: jax.Array, upper: jax.Array) -> jax.Array:
    """log(Phi(upper) - Phi(lower)) for lower < upper."""
    log_upper = log_ndtr(upper)
    return log_upper + jnp.log(-jnp.expm1(log_ndtr(lower) - log_upper))


def model(person: jax.Array, item: jax.Array, code: jax.Array) -> None:
    """Probit graded model over the observed cells (person, item, code)."""
    n_items = len(N_CATEGORIES)
    width = max(N_CATEGORIES) - 1
    a = numpyro.sample("a", dist.TruncatedNormal(1.0, 1.0, low=0.0).expand([n_items]).to_event(1))
    rows = []
    for j, k in enumerate(N_CATEGORIES):
        if k == 2:
            d = numpyro.sample(f"d{j}", dist.Normal(0.0, 2.0).expand([1]).to_event(1))
        else:
            increasing = numpyro.sample(
                f"c{j}", dist.ImproperUniform(constraints.ordered_vector, (), (k - 1,))
            )
            d = increasing[::-1]
            numpyro.factor(f"prior_d{j}", jnp.sum(dist.Normal(0.0, 2.0).log_prob(d)))
            numpyro.deterministic(f"d{j}", d)
        rows.append(jnp.concatenate([jnp.full(1, OUTER), d, jnp.full(width + 1 - k + 1, -OUTER)]))
    ext = jnp.stack(rows)
    theta = numpyro.sample("theta", dist.Normal(0.0, 1.0).expand([N_PERSONS]).to_event(1))
    eta = a[item] * theta[person]
    upper = eta + ext[item, code]
    lower = eta + ext[item, code + 1]
    numpyro.factor("y", jnp.sum(log_prob_between(lower, upper)))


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
    code = y[person, item].astype(np.int32)
    mcmc = MCMC(
        NUTS(model, target_accept_prob=0.9),
        num_warmup=N_WARMUP,
        num_samples=N_DRAWS,
        num_chains=N_CHAINS,
        chain_method="vectorized",
        progress_bar=False,
    )
    start = time.perf_counter()
    mcmc.run(jax.random.key(2028), jnp.asarray(person), jnp.asarray(item), jnp.asarray(code))
    seconds = time.perf_counter() - start
    samples = {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=True).items()}
    divergences = int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())
    thresholds = np.concatenate([samples[f"d{j}"] for j in range(len(N_CATEGORIES))], axis=2)
    ref = {
        "meta": {
            "case": "v95j_graded_numpyro",
            "package": "numpyro",
            "package_version": numpyro.__version__,
            "jax_version": jax.__version__,
            "sampler": "NUTS, target_accept_prob 0.9, ordered_vector thresholds",
            "n_chains": N_CHAINS,
            "n_warmup": N_WARMUP,
            "n_draws": N_DRAWS,
            "divergences": divergences,
            "seconds": round(seconds, 1),
            "prior": (
                "a ~ N(1, 1) truncated to a > 0, thresholds iid N(0, 2^2) restricted to "
                "d_1 > ... > d_{K-1}, theta ~ N(0, 1)"
            ),
            "n_persons": N_PERSONS,
            "n_categories": list(N_CATEGORIES),
            "person_step": PERSON_STEP,
        },
        "responses": [[None if np.isnan(v) else int(v) for v in row] for row in y.tolist()],
        "true": truth,
        "a": summarize(samples["a"]),
        "d": summarize(thresholds),
        "theta": summarize(samples["theta"][:, :, ::PERSON_STEP]),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "v95j_graded_numpyro.json"
    path.write_text(compact_json(ref) + "\n")
    blocks = ("a", "d", "theta")
    worst = max(max(ref[b]["rhat"]) for b in blocks)  # type: ignore[index]
    least = min(min(ref[b]["ess_bulk"]) for b in blocks)  # type: ignore[index]
    print(f"wrote {path} ({seconds:.0f} s, {divergences} divergences)")
    print(f"largest rhat {worst:.4f}, smallest bulk ESS {least:.0f}")


if __name__ == "__main__":
    main()
