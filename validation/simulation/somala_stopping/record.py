"""Record the iterates of a SOMALA fit, to study stopping rules (DESIGN.md §46.7).

python record.py OUT EPOCHS SEED sim D PER N [RHO]     simulated 2PL, D factors of PER items
python record.py OUT EPOCHS SEED grm D PER N           the same with graded items (4 categories)
python record.py OUT EPOCHS SEED efa D PER N           the 2PL data, exploratory model
python record.py OUT EPOCHS SEED ipip FILE N BATCH     30 factors, the authors' column order

The fit runs EPOCHS epochs after the burn-in without stopping. OUT.npz holds ``iterates``
(epochs, n_free: the mean of the parameters over the updates of the epoch, burn-in left out),
``se`` (every 50 epochs: sqrt(diag(C^-1) / N), C the preconditioner), ``kind``
(a / d / latent per free parameter) and ``mle`` (BA-EM, when D <= 2; else empty). The IPIP file
is that of the authors (not committed); the cap of 9 factors is lifted as in
``../ipip_neo_300/fit_model.py``.
"""

import sys
import time
import warnings
from typing import Any

import jax
import numpy as np
import pandas as pd

import flexpyirt.latent
import flexpyirt.model
import flexpyirt.quadrature
from flexpyirt import BAEM, GRM, SOMALA, Model, TwoPL, _somala, fit

WINDOW = 50


def simulate(d: int, per: int, n: int, rho: float, graded: bool) -> tuple[np.ndarray, np.ndarray]:
    """Draw responses of a simple structure; return them and the factor of each item."""
    rng = np.random.default_rng(97)
    sigma = np.full((d, d), rho) + (1 - rho) * np.eye(d)
    theta = rng.multivariate_normal(np.zeros(d), sigma, size=n)
    a = rng.uniform(1.0, 2.0, d * per)
    b = rng.normal(0.0, 1.0, d * per)
    factor = np.repeat(np.arange(d), per)
    eta = a * theta[:, factor]
    if not graded:
        return (rng.random((n, d * per)) < 1 / (1 + np.exp(-(eta + b)))).astype(int), factor
    cuts = b[None, :, None] + np.array([1.5, 0.0, -1.5])[None, None, :]
    prob = 1 / (1 + np.exp(-(eta[:, :, None] + cuts)))
    return (rng.random((n, d * per, 1)) < prob).sum(axis=2), factor


def build(spec: list[str]) -> tuple[Model, np.ndarray, list[str], int | None, int]:
    """Return the model, the responses, the items, the batch size and the number of factors."""
    mode = spec[0]
    if mode == "ipip":
        for module in (flexpyirt.latent, flexpyirt.model, flexpyirt.quadrature):
            module.MAX_ADAPTIVE_FACTORS = 30  # type: ignore[attr-defined]
        y = np.loadtxt(spec[1], dtype=np.int8)[: int(spec[2])]
        items = [f"i{j + 1}" for j in range(300)]
        facets = {
            f"F{k + 1:02d}": [items[(k // 6) * 60 + (k % 6) + 6 * r] for r in range(10)]
            for k in range(30)
        }
        return Model.uniform(TwoPL(), items=items).with_factors(facets), y, items, int(spec[3]), 30
    d, per, n = int(spec[1]), int(spec[2]), int(spec[3])
    rho = float(spec[4]) if len(spec) > 4 else 0.3
    y, factor = simulate(d, per, n, rho, mode == "grm")
    items = [f"i{j + 1}" for j in range(d * per)]
    itemtype: Any = GRM(n_categories=4) if mode == "grm" else TwoPL()
    model = Model.uniform(itemtype, items=items)
    if mode == "efa":
        return model.with_exploratory_factors(d), y, items, None, d
    facets = {f"F{k + 1}": [items[j] for j in np.flatnonzero(factor == k)] for k in range(d)}
    return model.with_factors(facets), y, items, None, d


def main() -> None:
    """Run the fit of the command line and save the trajectory."""
    jax.config.update("jax_enable_x64", True)
    out, epochs, seed, mode = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    model, y, items, batch, d = build(sys.argv[4:])
    n = y.shape[0]
    data = pd.DataFrame(y, columns=items)

    iterates: list[np.ndarray] = []
    errors: list[np.ndarray] = []
    original = _somala._epoch

    def recording(st: Any, *args: Any, **kwargs: Any) -> Any:
        result = original(st, *args, **kwargs)
        iterates.append(np.asarray(result[1]))
        if len(iterates) % WINDOW == 0:
            precond = np.array(result[4])
            diagonal = np.diag(precond).copy()
            latent = np.asarray(_somala._latent_parameters(st))
            item = np.flatnonzero(~latent)
            precond[item, item] = np.maximum(diagonal[item], 1e-2)
            try:
                variance = np.diag(np.linalg.inv(precond))
            except np.linalg.LinAlgError:
                variance = 1 / np.maximum(diagonal, 1e-2)
            errors.append(np.sqrt(np.maximum(variance, 0) / n))
            if len(iterates) % 250 == 0:  # a long run can be read before it ends
                np.savez_compressed(out + ".part", iterates=np.stack(iterates), se=np.stack(errors))
        return result

    _somala._epoch = recording
    start = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        method = SOMALA(
            batch_size=batch, max_epochs=epochs, stopping="relative", tol=1e-12, loglik=None
        )
        result = fit(model, data, method=method, key=jax.random.key(seed), se=None)
    seconds = time.time() - start
    _somala._epoch = original

    table = result.parameters
    free = table[table["free"].astype(bool)].drop_duplicates("free_id").sort_values("free_id")
    name = free["param"].astype(str)
    kind = np.where(name.str.fullmatch(r"a\d*"), "a", np.where(name.str.startswith("d"), "d", "l"))
    mle = np.empty(0)
    if d <= 2 and mode != "efa" and mode != "ipip":
        reference = fit(model, data, method=BAEM(tol=1e-6, max_iter=5000), se=None)
        mle = np.asarray(reference._eta)
    burn = method.n_burn_in
    np.savez_compressed(
        out,
        iterates=np.stack(iterates)[burn:],
        se=np.stack(errors),
        kind=kind,
        n=n,
        burn=burn,
        mle=mle,
        seconds=seconds,
    )
    print(f"{out}: {len(iterates)} epochs, {seconds:.0f} s, n_free {len(kind)}")


if __name__ == "__main__":
    main()
