r"""V95o reference: correlated factors with several groups by NUTS in NumPyro (DESIGN.md §43.19).

The model and priors are those of ``flexpyirt.experimental.gibbs_probit_2pl(..., factors=...,
group=...)`` with the default ``GibbsPriors``, written directly: a confirmatory two-factor pattern,
each free slope :math:`a_{jk}\sim N(1,1)` truncated to :math:`a_{jk}>0`;
:math:`d_j\sim N(0,2^2)`; three groups, the reference group with :math:`\boldsymbol\theta_i\sim
N(\mathbf 0,\boldsymbol\Phi_1)` and each focal group with :math:`\boldsymbol\theta_i\sim
N(\boldsymbol\mu_g,\mathbf D_g\boldsymbol\Phi_g\mathbf D_g)`, :math:`\mu_{gk}\sim N(0,2^2)`,
:math:`\sigma_{gk}\sim N(1,1)` truncated to :math:`\sigma_{gk}>0`, every
:math:`\boldsymbol\Phi_g\sim\mathrm{LKJ}(1)` (NumPyro's ``LKJCholesky``);
:math:`\boldsymbol\theta_i=\boldsymbol\mu_g+\boldsymbol\sigma_g\circ\mathbf L_g\mathbf z_i`,
:math:`\mathbf z_i\sim N(\mathbf 0,\mathbf I)` (non-centered); :math:`P(y_{ij}=1)=
\Phi(\mathbf a_j^\top\boldsymbol\theta_i+d_j)` over the observed responses. NUTS (Hoffman &
Gelman, 2014) shares nothing with the Gibbs sampler but JAX: no augmentation, no conditional
draws, no population or correlation steps, no group moves.

Writes ``tests/reference/gibbs/v95o_factors_groups_numpyro.json``: the responses (NaN as null),
the group labels, the pattern, the generating values, and the posterior mean, SD, MCSE of the
mean and SD, bulk ESS and :math:`\hat R` (flexpyirt's diagnostics, checked against R
``posterior`` in V95b) of the free slopes (item-major), ``d``, the focal groups' means and SDs
(group-major, then factor), each group's correlation (reference first) and the two coordinates of
every fifth person (factor-major).

Usage::

    uv run --group validation python validation/numpyro/v95o_factors_groups_reference.py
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
MISSING = 0.05
# Four items per factor and two cross-loading items, as V95l.
PATTERN = np.array([[1, 0]] * 4 + [[0, 1]] * 4 + [[1, 1]] * 2, dtype=bool)
# Label: (means, SDs, correlation, persons); the reference group first.
POPULATIONS = {
    "ref": ((0.0, 0.0), (1.0, 1.0), 0.4, 300),
    "f1": ((0.5, -0.3), (1.2, 0.8), 0.7, 150),
    "f2": ((-0.4, 0.3), (0.9, 1.1), 0.0, 150),
}
N_GROUPS = len(POPULATIONS)
PERSON_STEP = 5
N_CHAINS, N_WARMUP, N_DRAWS = 4, 2000, 25_000


def simulate(seed: int = 103) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    """Three-group, two-factor probit responses, 5% missing at random."""
    rng = np.random.default_rng(seed)
    theta, codes, labels = [], [], []
    for g, (name, (mean, sd, rho, n)) in enumerate(POPULATIONS.items()):
        chol = np.linalg.cholesky(np.array([[1.0, rho], [rho, 1.0]]))
        theta.append(np.asarray(mean) + (rng.normal(size=(n, 2)) @ chol.T) * np.asarray(sd))
        codes += [g] * n
        labels += [name] * n
    theta_all = np.concatenate(theta)
    a = np.where(PATTERN, rng.uniform(0.7, 2.0, PATTERN.shape), 0.0)
    a[8:] *= 0.7
    d = rng.normal(0.0, 0.8, PATTERN.shape[0])
    p = norm.cdf(theta_all @ a.T + d)
    y = (rng.uniform(size=p.shape) < p).astype(float)
    y[rng.uniform(size=y.shape) < MISSING] = np.nan
    focal = list(POPULATIONS.values())[1:]
    truth = {
        "a": a[PATTERN].tolist(),
        "d": d.tolist(),
        "group_mean": [m for mean, _sd, _rho, _n in focal for m in mean],
        "group_sd": [s for _mean, sd, _rho, _n in focal for s in sd],
        "cor": [rho for _mean, _sd, rho, _n in POPULATIONS.values()],
        "theta": np.concatenate(
            [theta_all[::PERSON_STEP, 0], theta_all[::PERSON_STEP, 1]]
        ).tolist(),
    }
    return y, np.asarray(codes), labels, truth


def model(person: jax.Array, item: jax.Array, response: jax.Array, group: jax.Array) -> None:
    """Confirmatory two-factor probit 2PL with three groups, over the observed cells."""
    n_items, n_factors = PATTERN.shape
    rows, cols = np.nonzero(PATTERN)
    free = numpyro.sample(
        "a_free", dist.TruncatedNormal(1.0, 1.0, low=0.0).expand([len(rows)]).to_event(1)
    )
    a = jnp.zeros((n_items, n_factors)).at[rows, cols].set(free)
    d = numpyro.sample("d", dist.Normal(0.0, 2.0).expand([n_items]).to_event(1))
    focal_mean = numpyro.sample(
        "group_mean", dist.Normal(0.0, 2.0).expand([N_GROUPS - 1, n_factors]).to_event(2)
    )
    focal_sd = numpyro.sample(
        "group_sd",
        dist.TruncatedNormal(1.0, 1.0, low=0.0).expand([N_GROUPS - 1, n_factors]).to_event(2),
    )
    chol = numpyro.sample("L", dist.LKJCholesky(n_factors, 1.0).expand([N_GROUPS]).to_event(1))
    mean = jnp.concatenate([jnp.zeros((1, n_factors)), focal_mean])
    sd = jnp.concatenate([jnp.ones((1, n_factors)), focal_sd])
    n_persons = group.shape[0]
    z = numpyro.sample("z", dist.Normal(0.0, 1.0).expand([n_persons, n_factors]).to_event(2))
    theta = numpyro.deterministic(
        "theta", mean[group] + sd[group] * jnp.einsum("ikl,il->ik", chol[group], z)
    )
    eta = jnp.sum(a[item] * theta[person], axis=1) + d[item]
    sign = 2.0 * response - 1.0
    numpyro.factor("y", jnp.sum(log_ndtr(sign * eta)))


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
    y, codes, labels, truth = simulate()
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
    mcmc.run(
        jax.random.key(2031),
        jnp.asarray(person),
        jnp.asarray(item),
        jnp.asarray(response),
        jnp.asarray(codes),
    )
    seconds = time.perf_counter() - start
    samples = {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=True).items()}
    divergences = int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())
    chol = samples["L"]
    cor = np.einsum("cdgk,cdgk->cdg", chol[:, :, :, 1, :], chol[:, :, :, 0, :])
    shape = samples["group_mean"].shape[:2]
    theta = samples["theta"][:, :, ::PERSON_STEP, :]
    theta = np.concatenate([theta[..., 0], theta[..., 1]], axis=2)
    ref = {
        "meta": {
            "case": "v95o_factors_groups_numpyro",
            "package": "numpyro",
            "package_version": numpyro.__version__,
            "jax_version": jax.__version__,
            "sampler": ("NUTS, target_accept_prob 0.9, LKJCholesky per group, non-centered theta"),
            "n_chains": N_CHAINS,
            "n_warmup": N_WARMUP,
            "n_draws": N_DRAWS,
            "divergences": divergences,
            "seconds": round(seconds, 1),
            "prior": (
                "free a ~ N(1, 1) truncated to a > 0, d ~ N(0, 2^2), every Phi_g ~ LKJ(1), "
                "focal mu_gk ~ N(0, 2^2), focal sigma_gk ~ N(1, 1) truncated to > 0, "
                "theta ~ N(mu_g, D_g Phi_g D_g), reference mu = 0, sigma = 1"
            ),
            "n_persons": len(labels),
            "slope_mask": PATTERN.astype(int).tolist(),
            "person_step": PERSON_STEP,
        },
        "responses": [[None if np.isnan(v) else int(v) for v in row] for row in y.tolist()],
        "group": labels,
        "true": truth,
        "a": summarize(samples["a_free"]),
        "d": summarize(samples["d"]),
        "group_mean": summarize(samples["group_mean"].reshape(*shape, -1)),
        "group_sd": summarize(samples["group_sd"].reshape(*shape, -1)),
        "cor": summarize(cor),
        "theta": summarize(theta),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "v95o_factors_groups_numpyro.json"
    path.write_text(compact_json(ref) + "\n")
    blocks = ("a", "d", "group_mean", "group_sd", "cor", "theta")
    worst = max(max(ref[b]["rhat"]) for b in blocks)  # type: ignore[index]
    least = min(min(ref[b]["ess_bulk"]) for b in blocks)  # type: ignore[index]
    print(f"wrote {path} ({seconds:.0f} s, {divergences} divergences)")
    print(f"largest rhat {worst:.4f}, smallest bulk ESS {least:.0f}")


if __name__ == "__main__":
    main()
