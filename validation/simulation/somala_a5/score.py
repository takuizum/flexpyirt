"""Marginal score of the two A5 loadings at the paper's values (DESIGN.md §46.4, #325).

python score.py DATA.npz PARAMS.csv OUT.json [SWEEPS] [PERSONS_PER_BATCH]

``DATA.npz`` holds ``y`` (30,000 x 300, items in the IPIP order) and ``PARAMS.csv`` the parameters
of a converged 30-factor fit (``../ipip_neo_300/fit_model.py``). With every parameter fixed, all
persons are advanced by MALA and the complete-data score is averaged over the sweeps: by Fisher's
identity its mean is the marginal score. It is computed at the fit and at the fit with the two
loadings moved to the values of Table 6. A positive score says the likelihood still rises with
the loading.
"""

import json
import sys
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

import flexpyirt.latent
import flexpyirt.model
import flexpyirt.quadrature
from flexpyirt import Model, TwoPL, _mhrm, _somala
from flexpyirt._compile import prepare

PAPER = {"i174": 6.10, "i204": 6.92}


def main() -> None:
    """Average the score over the sweeps at both points."""
    jax.config.update("jax_enable_x64", True)
    for module in (flexpyirt.latent, flexpyirt.model, flexpyirt.quadrature):
        module.MAX_ADAPTIVE_FACTORS = 30  # type: ignore[attr-defined]
    y = np.load(sys.argv[1])["y"]
    fitted = pd.read_csv(sys.argv[2])
    n_sweeps = int(sys.argv[4]) if len(sys.argv) > 4 else 60
    size = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
    items = [f"i{j + 1}" for j in range(300)]
    facets = {
        f"{'NEOAC'[f % 5]}{f // 5 + 1}": [items[j] for j in range(f, 300, 30)] for f in range(30)
    }
    model = Model.uniform(TwoPL(), items=items).with_factors(facets)
    prep = prepare(model, pd.DataFrame(y, columns=items), group=None, item_names=None, table=None)
    table = prep.table
    assert list(table["param"]) == list(fitted["param"])
    free = table["free"].to_numpy(dtype=bool)
    fid = table["free_id"].to_numpy()[free].astype(int)
    eta = np.zeros(int(fid.max()) + 1)
    eta[fid] = fitted["estimate"].to_numpy()[free]
    where = {
        name: int(
            table[(table["item"] == name) & table["free"] & (table["param"] != "d")][
                "free_id"
            ].iloc[0]
        )
        for name in PAPER
    }
    st = _mhrm._build(model, prep, eta.size, 2, "mala")
    n_batches = y.shape[0] // size

    @jax.jit
    def sweep(theta, key, par, step, tune):  # type: ignore[no-untyped-def]
        def one(carry, inputs):  # type: ignore[no-untyped-def]
            th, h = carry
            start, k = inputs
            batch = replace(
                st,
                y=jax.lax.dynamic_slice_in_dim(st.y, start, size),
                group=jax.lax.dynamic_slice_in_dim(st.group, start, size),
            )
            old = jax.lax.dynamic_slice_in_dim(th, start, size)
            new, _, h = _mhrm._mala(batch, k, old, par, h, tune, 0.574, 2)
            _, grad = _somala.batch_gradient(batch, new, par)
            return (jax.lax.dynamic_update_slice_in_dim(th, new, start, 0), h), grad * size

        starts = jnp.arange(n_batches) * size
        (theta, step), grads = jax.lax.scan(
            one, (theta, step), (starts, jax.random.split(key, n_batches))
        )
        return theta, step, grads.sum(axis=0)

    scores = _somala.linear_draws(np.asarray(prep.y), model, table, jax.random.key(0))
    out: dict[str, object] = {"fit": {k: float(eta[i]) for k, i in where.items()}}
    theta, step = jnp.asarray(scores), jnp.asarray(0.05)
    for label in ("fit", "paper"):
        par = eta.copy()
        if label == "paper":
            for name, i in where.items():
                par[i] = PAPER[name]
        draws = []
        for s in range(2 * n_sweeps):  # the first half settles the chains
            key = jax.random.fold_in(jax.random.key(325), s + 10_000 * (label == "paper"))
            theta, step, grad = sweep(
                theta, key, jnp.asarray(par), step, jnp.asarray(1.0 if s < n_sweeps // 2 else 0.0)
            )
            if s >= n_sweeps:
                draws.append(np.asarray(grad)[list(where.values())])
        block = np.stack(draws).reshape(6, -1, len(where)).mean(axis=1)
        out[f"score_{label}"] = {
            name: [float(block[:, j].mean()), float(block[:, j].std(ddof=1) / 6**0.5)]
            for j, name in enumerate(where)
        }
        with open(sys.argv[3], "w") as handle:
            json.dump(out, handle, indent=1)
        print(label, out[f"score_{label}"], flush=True)


if __name__ == "__main__":
    main()
