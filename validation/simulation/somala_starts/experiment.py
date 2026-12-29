"""Trajectories of SOMALA under other starts, gains and samplings (DESIGN.md §46.7, #323, #324).

python experiment.py OUT SCENARIO N BATCH EPOCHS SEED [start=...] [mult=...] [phase=...]
                     [sampling=...]

SCENARIO: simple8 (8 factors of 6 items, correlations 0.3), simple8h (correlations 0.6), cross4
(4 factors of 8 items, every fourth item also on the next factor, correlations 0.5), cross8 (the
same with 8 factors of 6 items), general4 (a general factor and 4 specific factors of 8 items,
uncorrelated), efa4 (exploratory, the data of cross4), simple3 (3 factors of 8 items,
correlations 0.6; BA-EM is the reference). BATCH 0 uses all persons.

start: package (the start of the package: a linear factor model with draws from its posterior),
library (the parameter table, traits 0), linear_mean (standardised regression scores instead of
draws), sum_score (standardised sum scores; a simple structure only). mult multiplies the gain of
every update (the package divides the gain of an epoch by the number of batches B; mult=B is the
gain of the authors' code), in phase=all or phase=burnin. OUT.npz holds the mean parameters of
every epoch, the starting values, the complete-data standard errors and the seconds per epoch.
"""

import sys
import time
import warnings
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from flexpyirt import BAEM, SOMALA, Model, TwoPL, _somala, fit


def scenario(name: str, n: int) -> tuple[Model, pd.DataFrame]:
    """Simulate the data of a scenario and return its model."""
    rng = np.random.default_rng(323)
    d, per, rho = {
        "simple8": (8, 6, 0.3),
        "simple8h": (8, 6, 0.6),
        "cross4": (4, 8, 0.5),
        "cross8": (8, 6, 0.5),
        "general4": (5, 8, 0.0),
        "efa4": (4, 8, 0.5),
        "simple3": (3, 8, 0.6),
    }[name]
    sigma = np.full((d, d), rho) + (1 - rho) * np.eye(d)
    theta = rng.multivariate_normal(np.zeros(d), sigma, size=n)
    general = name == "general4"
    first = 1 if general else 0
    home = np.repeat(np.arange(first, d), per)
    a = np.zeros((home.size, d))
    a[np.arange(home.size), home] = rng.uniform(0.8, 1.8, home.size)
    if general:
        a[:, 0] = rng.uniform(1.0, 2.0, home.size)
    if name in ("cross4", "cross8", "efa4"):
        for j in range(0, home.size, 4):
            a[j, (home[j] + 1) % d] = rng.uniform(0.5, 1.0)
    b = rng.normal(0.0, 1.0, home.size)
    y = (rng.random((n, home.size)) < 1 / (1 + np.exp(-(theta @ a.T + b)))).astype(int)
    items = [f"i{j + 1}" for j in range(home.size)]
    model = Model.uniform(TwoPL(), items=items)
    if name == "efa4":
        model = model.with_exploratory_factors(d)
    else:
        facets = {f"F{k + 1}": [items[j] for j in np.flatnonzero(a[:, k])] for k in range(d)}
        model = model.with_factors(facets, correlated=not general)
    return model, pd.DataFrame(y, columns=items)


def factor_items(model: Model, table: pd.DataFrame) -> list[np.ndarray] | None:
    """Return the item columns of every factor, or ``None`` without a simple structure.

    A simple structure: every item has exactly one slope that is free or fixed at a non-zero
    value, on the same factor in every group, and every factor has an item.
    """
    column = {name: j for j, (name, _) in enumerate(model.items)}
    slopes = table[table["param"].astype(str).str.fullmatch(r"a\d+")]
    active = slopes[
        slopes["free"].to_numpy(dtype=bool) | (slopes["value"].to_numpy(dtype=float) != 0.0)
    ]
    loads = {
        (column[str(item)], int(str(param)[1:]) - 1)
        for item, param in zip(active["item"], active["param"], strict=True)
    }
    if len(loads) != len(column) or len({j for j, _ in loads}) != len(column):
        return None
    items = [np.array(sorted(j for j, k in loads if k == f)) for f in range(model.n_factors)]
    return None if any(cols.size == 0 for cols in items) else items


def sum_scores(y: np.ndarray, items: list[np.ndarray]) -> np.ndarray | None:
    r"""Return the standardised sum scores of the factors, ``(N, D)``, or ``None``.

    With :math:`z_{ij}` the responses standardised per item over the observed persons and
    :math:`s_j=\pm1` the sign of item :math:`j` in the first eigenvector of the correlation matrix
    of the items of factor :math:`k` (oriented to a non-negative sum), the score of a person is
    the mean of :math:`s_jz_{ij}` over the observed items of the factor, standardised over the
    persons (DESIGN.md §46.7). ``y`` holds ``-1`` for a missing response. ``None`` when a score
    has no variance.
    """
    observed = y >= 0
    count = np.maximum(observed.sum(axis=0), 1)
    mean = np.where(observed, y, 0).sum(axis=0) / count
    centred = np.where(observed, y - mean, 0.0)
    spread = np.sqrt((centred**2).sum(axis=0) / count)
    z = centred / np.where(spread > 0, spread, 1.0)
    scores = np.zeros((y.shape[0], len(items)))
    for k, cols in enumerate(items):
        seen = observed[:, cols].astype(float)
        cross = (z[:, cols].T @ z[:, cols]) / np.maximum(seen.T @ seen, 1.0)
        leading = np.linalg.eigh(cross)[1][:, -1]
        sign = np.where(leading * (1.0 if leading.sum() >= 0 else -1.0) < 0, -1.0, 1.0)
        raw = (z[:, cols] * sign).sum(axis=1) / np.maximum(seen.sum(axis=1), 1.0)
        centre, scale = raw.mean(), raw.std()
        if not np.isfinite(scale) or scale <= 0:
            return None
        scores[:, k] = (raw - centre) / scale
    return scores


def sum_score_start(model: Model, prep: Any, st: Any, eta: Any, key: Any) -> Any:
    """Start from the sum scores (a simple structure only; the start before #323)."""
    items = factor_items(model, prep.table)
    scores = None if items is None else sum_scores(np.asarray(prep.y), items)
    return None if scores is None else complete_data_start(st, scores, eta)


def linear_mean_start(model: Model, prep: Any, st: Any, eta: Any, key: Any) -> Any:
    """Start from the standardised regression scores of the linear factor model (no draws)."""
    normal = jax.random.normal
    jax.random.normal = lambda k, shape: jnp.zeros(shape)
    try:
        scores = _somala.linear_draws(np.asarray(prep.y), model, prep.table, key)
    finally:
        jax.random.normal = normal
    return None if scores is None else complete_data_start(st, scores, eta)


def complete_data_start(st: Any, scores: np.ndarray, eta: Any) -> Any:
    """Return the scores and the complete-data estimate given them."""
    theta, at = jnp.asarray(scores), _somala.score_moments(st, scores, eta)
    for _ in range(_somala._START_STEPS):
        at = _somala._complete_data_step(st, theta, at)
    return theta, at


def main() -> None:
    """Run one condition."""
    jax.config.update("jax_enable_x64", True)
    out, name = sys.argv[1], sys.argv[2]
    n, batch, epochs, seed = (int(v) for v in sys.argv[3:7])
    options = dict(v.split("=") for v in sys.argv[7:])
    mult, phase = float(options.get("mult", 1)), options.get("phase", "all")
    model, data = scenario(name, n)
    burn = 50

    start_name = options.get("start", "package")
    original_start = _somala.linear_start
    seconds_start = 0.0
    points: list[np.ndarray] = []

    def start(*args: Any) -> Any:
        nonlocal seconds_start
        begin = time.time()
        chosen = {
            "package": original_start,
            "library": lambda *a: None,
            "linear_mean": linear_mean_start,
            "sum_score": sum_score_start,
        }[start_name](*args)
        seconds_start = time.time() - begin
        points.append(np.asarray(args[3] if chosen is None else chosen[1]))
        return chosen

    _somala.linear_start = start
    iterates: list[np.ndarray] = []
    seconds: list[float] = []
    halved: list[int] = []
    last: list[Any] = []
    original = _somala._epoch

    def epoch(st: Any, key: Any, theta: Any, eta: Any, h: Any, gain: Any, *a: Any, **k: Any) -> Any:
        begin = time.time()
        count = len(iterates)
        factor = mult if phase == "all" or count < burn else 1.0
        res = original(st, key, theta, eta, h, gain * factor, *a, **k)
        iterates.append(np.asarray(res[1]))
        seconds.append(time.time() - begin)
        halved.append(int(res[7]))
        last[:] = [st, np.asarray(res[4])]
        return res

    _somala._epoch = epoch
    method = SOMALA(
        batch_size=batch or None,
        batch_sampling=options.get("sampling", "permutation"),
        max_epochs=epochs,
        stopping="relative",
        tol=1e-12,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit(model, data, method=method, key=jax.random.key(seed), se=None)
    mle = np.empty(0)
    if name == "simple3":
        mle = np.asarray(fit(model, data, method=BAEM(tol=1e-6), se=None)._eta)
    np.savez_compressed(
        out,
        iterates=np.stack(iterates),
        start=points[0],
        se=_somala.complete_data_se(*last),
        seconds=np.array(seconds),
        halved=np.array(halved),
        seconds_start=seconds_start,
        mle=mle,
    )
    print(
        f"{out.rsplit('/', 1)[-1]}: median {np.median(seconds):.3f} s per epoch, start "
        f"{seconds_start:.1f} s, {sum(halved)} halved",
        flush=True,
    )


if __name__ == "__main__":
    main()
