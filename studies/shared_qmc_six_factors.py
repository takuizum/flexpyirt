r"""Design study: shared QMC nodes for six factors (DESIGN.md §31, #283).

Not a benchmark of flexpyirt. ``Quadrature.qmc()`` stops at five factors. EM from moments (§4.2)
makes many nodes affordable, so this measures whether 16,384 to 196,608 nodes shared by all
patterns are accurate enough for six factors. Three parts:

- ``loglik``: independent clusters (six uncorrelated factors, 2PL, 4 to 15 items per factor, the
  design of V78a), where the marginal likelihood is a product of one-dimensional integrals.
  Error of the log-likelihood at the exact maximum likelihood estimate, for plain Halton,
  scrambled Halton and scrambled Sobol nodes; its size per person; the effective number of nodes
  :math:`1/\sum_qh_{pq}^2` of a pattern's posterior.
- ``fit``: the same design fitted on the shared nodes, against the six separate unidimensional
  fits (the exact maximum), in units of their standard errors.
- ``exploratory``: the six-factor exploratory 2PL of V78c against the three mirt MH-RM fits, with
  the tolerances of ``tests/test_adaptive_qmc.py``.
- ``public``: one call of ``fit()`` with Oakes standard errors, on shared or on adaptive nodes,
  with its time and the peak memory of the process (run it once per case).

Usage::

    uv run python studies/shared_qmc_six_factors.py loglik
    uv run python studies/shared_qmc_six_factors.py fit --per-factor 4
    uv run python studies/shared_qmc_six_factors.py exploratory --points 65536
    uv run python studies/shared_qmc_six_factors.py public --per-factor 4 --points 16384
    uv run python studies/shared_qmc_six_factors.py public --per-factor 4 --points 2048 --adaptive
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import time
import warnings
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any
from unittest import mock

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from scipy.special import ndtri  # noqa: E402
from scipy.stats import qmc  # noqa: E402

from flexpyirt import BAEM, FitResult, Model, Quadrature, TwoPL, _compile, _core, fit  # noqa: E402
from flexpyirt._adaptive import adaptive_loglik  # noqa: E402
from flexpyirt.quadrature import _halton_normal  # noqa: E402

D = 6
POINTS = (16_384, 65_536, 196_608)
REFERENCE = Path(__file__).parents[1] / "tests" / "reference" / "v78_mhrm.json"


def nodes(sequence: str, n_points: int, seed: int = 0) -> np.ndarray:
    """``(Q, 6)`` standard normal nodes."""
    if sequence == "halton":
        return _halton_normal(n_points, D)

    engine = {"sobol": qmc.Sobol, "scrambled-halton": qmc.Halton}[sequence]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # balance warning for sizes that are not powers of two
        u = engine(D, scramble=True, seed=seed).random(n_points)
    z: np.ndarray = ndtri(np.clip(u, 1e-12, 1.0 - 1e-12))
    return z


def cluster_data(per_factor: int, n: int = 1500, seed: int = 7, rho: float = 0.0) -> pd.DataFrame:
    """Simulate the data of V78a, with any number of items per factor and factor correlation."""
    rng = np.random.default_rng(seed)
    j = D * per_factor
    slopes = np.zeros((j, D))
    for m in range(D):
        slopes[per_factor * m : per_factor * (m + 1), m] = rng.uniform(1.0, 2.2, per_factor)
    d = rng.normal(0.0, 0.8, j)
    theta = rng.standard_normal((n, D))
    if rho > 0.0:
        theta = np.sqrt(1.0 - rho) * theta + np.sqrt(rho) * rng.standard_normal((n, 1))
    prob = 1.0 / (1.0 + np.exp(-(theta @ slopes.T + d)))
    y = (rng.random(prob.shape) < prob).astype(int)
    return pd.DataFrame(y, columns=[f"q{k:02d}" for k in range(j)])


def _blocks(data: pd.DataFrame) -> list[list[str]]:
    items, k = list(data.columns), data.shape[1] // D
    return [items[k * m : k * (m + 1)] for m in range(D)]


def separate_fits(data: pd.DataFrame) -> list[FitResult]:
    """Exact maximum likelihood: one unidimensional fit per factor."""
    return [
        fit(
            Model.uniform(TwoPL(), items=block),
            data[block],
            method=BAEM(tol=1e-8, max_iter=2000),
            quadrature=Quadrature.gauss_hermite(61),
        )
        for block in _blocks(data)
    ]


def _estimates(fits: list[FitResult]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(slopes, intercepts, standard errors (J, 2))`` of the separate fits."""
    rows = []
    for one in fits:
        table = one.parameters[one.parameters["item"] != "__latent__"]
        wide = table.pivot(index="item", columns="param", values=["estimate", "se"])
        rows.append(np.asarray(wide.sort_index(), dtype=float))  # a, d, se(a), se(d)
    both = np.vstack(rows)
    return both[:, 0], both[:, 1], both[:, 2:]


@partial(jax.jit, static_argnames="chunk")
def person_loglik(
    y: jax.Array, slopes: jax.Array, d: jax.Array, z: jax.Array, chunk: int = 64
) -> tuple[jax.Array, jax.Array]:
    """Per person: log of the mean likelihood over the nodes, and the effective node number."""
    offset = -jnp.sum(jax.nn.softplus(slopes @ z.T + d[:, None]), axis=0)

    def one(row: jax.Array) -> tuple[jax.Array, jax.Array]:
        lam = (row @ slopes) @ z.T + row @ d + offset
        lse = jax.scipy.special.logsumexp(lam)
        return lse - jnp.log(z.shape[0]), 1.0 / jnp.sum(jnp.exp(2.0 * (lam - lse)))

    out: tuple[jax.Array, jax.Array] = jax.lax.map(one, y, batch_size=chunk)
    return out


def exact_person_loglik(data: pd.DataFrame, a: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Per person: the sum over factors of one-dimensional log integrals (Gauss-Hermite, 61)."""
    x, w = np.polynomial.hermite_e.hermegauss(61)
    y, k = data.to_numpy(dtype=float), data.shape[1] // D
    total = np.zeros(len(data))
    for m in range(D):
        s = slice(k * m, k * (m + 1))
        z = a[s, None] * x + d[s, None]
        lam = y[:, s] @ z - np.logaddexp(0.0, z).sum(axis=0) + np.log(w / w.sum())
        total += np.logaddexp.reduce(lam, axis=1)
    return total


def study_loglik(per_factor: tuple[int, ...], n_seeds: int = 3) -> None:
    """Error of the log-likelihood at the exact estimates."""
    for k in per_factor:
        data = cluster_data(k)
        a, d, _ = _estimates(separate_fits(data))
        slopes = np.zeros((D * k, D))
        slopes[np.arange(D * k), np.repeat(np.arange(D), k)] = a
        exact = exact_person_loglik(data, a, d)
        y = jnp.asarray(data.to_numpy(dtype=float))
        print(f"{D * k} items: exact log-likelihood {exact.sum():.3f}", flush=True)
        for q in POINTS:
            for sequence in ("halton", "scrambled-halton", "sobol"):
                errors, rms, ess = [], [], np.zeros(len(data))
                for seed in range(1 if sequence == "halton" else n_seeds):
                    z = jnp.asarray(nodes(sequence, q, seed))
                    ll, n_eff = person_loglik(y, jnp.asarray(slopes), jnp.asarray(d), z)
                    diff = np.asarray(ll) - exact
                    errors.append(diff.sum())
                    rms.append(np.sqrt(np.mean(diff**2)))
                    ess = np.asarray(n_eff)
                print(
                    f"  Q={q:7d} {sequence:16s} error "
                    + " ".join(f"{e:+7.2f}" for e in errors)
                    + f" | per person RMS {np.mean(rms):.3f} | effective nodes: median "
                    f"{np.median(ess):.0f}, 5% {np.quantile(ess, 0.05):.0f}, min {ess.min():.1f}",
                    flush=True,
                )


def shared_node_problem(
    model: Model, data: pd.DataFrame, z: np.ndarray
) -> tuple[_core.CompiledProblem, np.ndarray, pd.DataFrame]:
    """Compile a six-factor model on the given nodes (equal weights for N(0, I))."""
    prep = _compile.prepare(model, data, group=None, item_names=None, table=None)
    with mock.patch.object(_compile, "MAX_QMC_FACTORS", D):
        comp = _compile.compile_problem(model, prep.y, prep.group, prep.table, Quadrature.qmc(1000))
    prob = replace(
        comp.problem,
        nodes=jnp.asarray(z),
        node_log_base=jnp.asarray(0.5 * np.sum(z**2, axis=1) - np.log(len(z))),
    )
    by_moments = _core.with_moments(prob)
    assert by_moments is not None
    return by_moments, np.asarray(comp.eta0), prep.table


def _run(prob: _core.CompiledProblem, start: np.ndarray, tol: float, max_iter: int) -> Any:
    begin = time.perf_counter()
    run = jax.jit(partial(_core.squarem, tol=tol, max_iter=max_iter, n_newton=3))
    out = run(prob, jnp.asarray(start))
    jax.block_until_ready(out)
    assert _core.moments_reliable(prob, out.eta)
    return out, time.perf_counter() - begin


def study_fit(per_factor: int, points: tuple[int, ...], n: int, n_seeds: int) -> None:
    """Estimates on shared nodes against the separate fits, starting at the exact estimates."""
    data = cluster_data(per_factor, n)
    a, d, se = _estimates(separate_fits(data))
    exact_ll = exact_person_loglik(data, a, d).sum()
    model = Model.uniform(TwoPL(), items=list(data.columns)).with_factors(
        {f"F{m + 1}": b for m, b in enumerate(_blocks(data))}, correlated=False
    )
    target = np.column_stack([a, d])
    for q in points:
        for sequence, seed in [("halton", 0), *(("sobol", s) for s in range(n_seeds))]:
            prob, _, table = shared_node_problem(model, data, nodes(sequence, q, seed))
            rows = table[table["free"]]
            position = [
                (data.columns.get_loc(i), int(p == "d"))
                for i, p in zip(rows["item"], rows["param"], strict=True)
            ]
            order = rows["free_id"].to_numpy(dtype=int)
            start = np.empty(len(rows))
            start[order] = [target[p] for p in position]
            out, seconds = _run(prob, start, 1e-5, 300)
            got = np.empty_like(target)
            for index, p in zip(order, position, strict=True):
                got[p] = float(out.eta[index])
            err = (got - target) / se
            loss = exact_ll - exact_person_loglik(data, got[:, 0], got[:, 1]).sum()
            print(
                f"{D * per_factor} items N={n} Q={q:7d} {sequence:6s} seed {seed}: "
                f"max|diff| {np.abs(got - target).max():.3f}, slopes {np.abs(err[:, 0]).max():.2f} "
                f"SE (RMS {np.sqrt(np.mean(err[:, 0] ** 2)):.2f}), intercepts "
                f"{np.abs(err[:, 1]).max():.2f} SE (RMS {np.sqrt(np.mean(err[:, 1] ** 2)):.2f}); "
                f"log-lik on nodes - exact {float(out.loglik) - exact_ll:+.2f}; exact log-lik lost "
                f"{loss:.2f}; {int(out.n_iter)} iterations, converged {bool(out.converged)}, "
                f"{int(out.n_em_evaluations)} EM maps, {seconds:.0f} s",
                flush=True,
            )


def _align(reference: np.ndarray, loadings: np.ndarray) -> np.ndarray:
    """Permute and reflect the columns of ``loadings`` to best match ``reference``."""
    cross = np.abs(reference.T @ loadings)
    aligned = loadings[:, linear_sum_assignment(-cross)[1]]
    out: np.ndarray = aligned * np.sign(np.sum(aligned * reference, axis=0))
    return out


def study_exploratory(points: tuple[int, ...], n_seeds: int) -> None:
    """V78c on shared nodes against mirt's MH-RM (intercepts, communalities, loadings)."""
    import flexpyirt as fx

    ref = json.loads(REFERENCE.read_text())
    patterns = np.asarray(ref["patterns"], dtype=float)
    data = pd.DataFrame(patterns, columns=ref["items"])
    data = data.loc[data.index.repeat(np.asarray(ref["counts"], dtype=int))]
    patterns_full = data.to_numpy(dtype=int)
    model = Model.uniform(TwoPL(), items=ref["items"]).with_exploratory_factors(D)
    fits = ref["fits"]
    d_ref = np.array([f["d"] for f in fits])
    h2_ref = np.array([f["h2"] for f in fits])
    first = np.asarray(fits[0]["oblimin"])
    seeds = np.array([_align(first, np.asarray(f["oblimin"])) for f in fits])
    tol = [
        max(floor, 4.0 * float(x.std(axis=0).max()))
        for floor, x in ((0.03, d_ref), (0.03, h2_ref), (0.06, seeds))
    ]
    print(f"tolerances of V78c: d {tol[0]:.3f}, h2 {tol[1]:.3f}, loadings {tol[2]:.3f}")
    print("mirt MH-RM log-likelihoods", [round(f["loglik"], 2) for f in fits], flush=True)
    for q in points:
        for sequence, seed in [("halton", 0), *(("sobol", s) for s in range(n_seeds))]:
            prob, start, table = shared_node_problem(model, data, nodes(sequence, q, seed))
            out, seconds = _run(prob, start, 1e-4, 200)
            slopes, d = np.zeros((len(ref["items"]), D)), np.zeros(len(ref["items"]))
            for item, param, free, index, value in zip(
                table["item"],
                table["param"],
                table["free"],
                table["free_id"],
                table["value"],
                strict=True,
            ):
                if item not in ref["items"]:
                    continue
                x = float(out.eta[int(index)]) if free else float(value)
                row = ref["items"].index(item)
                if param == "d":
                    d[row] = x
                else:
                    slopes[row, int(param[1:]) - 1] = x
            adaptive = adaptive_loglik(
                model, table, np.asarray(out.eta), Quadrature.adaptive_qmc(8192), patterns_full
            )
            lam = slopes / 1.702
            loadings = lam / np.sqrt(1.0 + np.sum(lam**2, axis=1, keepdims=True))
            h2 = np.sum(loadings**2, axis=1)
            rotated = np.asarray(fx.rotate(loadings, method="oblimin").loadings)
            print(
                f"Q={q:7d} {sequence:6s} seed {seed}: max|d| "
                f"{np.abs(d - d_ref.mean(axis=0)).max():.3f}, max|h2| "
                f"{np.abs(h2 - h2_ref.mean(axis=0)).max():.3f}, max|loading| "
                f"{np.abs(_align(first, rotated) - seeds.mean(axis=0)).max():.3f}; largest slope "
                f"{np.abs(slopes).max():.2f}; log-lik on nodes {float(out.loglik):.2f}, adaptive "
                f"at the same estimates {adaptive:.2f}; "
                f"{int(out.n_iter)} iterations, converged {bool(out.converged)}, "
                f"{int(out.n_em_evaluations)} EM maps, {seconds:.0f} s",
                flush=True,
            )


def study_public(per_factor: int, n: int, quad: Quadrature, rho: float, reference: str) -> None:
    """One ``fit()`` call: against the exact estimates, or against a saved fit if correlated."""
    data = cluster_data(per_factor, n, rho=rho)
    model = Model.uniform(TwoPL(), items=list(data.columns)).with_factors(
        {f"F{m + 1}": b for m, b in enumerate(_blocks(data))}, correlated=rho > 0.0
    )
    begin = time.perf_counter()
    with mock.patch.object(_compile, "MAX_QMC_FACTORS", D):
        res = fit(model, data, method=BAEM(tol=1e-5), quadrature=quad)
    seconds = time.perf_counter() - begin
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    free = res.parameters[res.parameters["free"]].reset_index(drop=True)
    key = free["item"].astype(str) + "." + free["param"].astype(str)
    got = pd.DataFrame({"estimate": free["estimate"], "se": free["se"]}).set_index(key)
    if rho == 0.0:
        sep = separate_fits(data)
        rows = {}
        for m, one in enumerate(sep):
            for item, param, est, err in one.parameters[["item", "param", "estimate", "se"]].values:
                if item != "__latent__":
                    rows[f"{item}.{'d' if param == 'd' else f'a{m + 1}'}"] = (est, err)
        target = pd.DataFrame.from_dict(rows, orient="index", columns=["estimate", "se"])
        loglik = sum(f.loglik for f in sep)
    elif Path(reference).is_file():
        saved = json.loads(Path(reference).read_text())
        target, loglik = pd.DataFrame(saved["rows"]).T, saved["loglik"]
    else:
        Path(reference).write_text(json.dumps({"rows": got.T.to_dict(), "loglik": res.loglik}))
        target, loglik = got, res.loglik
    target = target.loc[got.index].astype(float)
    diff = (got["estimate"] - target["estimate"]).abs()
    latent = got.index.str.startswith("__latent__")
    ratio = (got["se"] / target["se"] - 1.0).abs()
    print(
        f"{D * per_factor} items N={n} rho={rho} {quad.kind} Q={quad.n_points}: max|diff| items "
        f"{diff[~latent].max():.4f} ({(diff / target['se'])[~latent].max():.2f} SE)"
        + (f", correlations {diff[latent].max():.4f}" if latent.any() else "")
        + f"; SE ratio off by {100 * ratio.max():.1f}%; log-lik {res.loglik - loglik:+.2f}; "
        f"converged {res.converged}; {seconds:.0f} s, peak {peak:.1f} GiB, load "
        f"{os.getloadavg()[0]:.0f}",
        flush=True,
    )


def main() -> None:
    """Run one part of the study."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=["loglik", "fit", "exploratory", "public"])
    parser.add_argument("--per-factor", type=int, nargs="+", default=[4, 6, 10, 15])
    parser.add_argument("--points", type=int, nargs="+", default=list(POINTS))
    parser.add_argument("--persons", type=int, default=1500)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--adaptive", action="store_true", help="public: adaptive nodes")
    parser.add_argument("--rho", type=float, default=0.0, help="public: factor correlation")
    parser.add_argument("--reference", default="", help="public: JSON file of the reference fit")
    args = parser.parse_args()
    if args.part == "loglik":
        study_loglik(tuple(args.per_factor))
    elif args.part == "fit":
        for k in args.per_factor:
            study_fit(k, tuple(args.points), args.persons, args.seeds)
    elif args.part == "public":
        q = args.points[0]
        quad = Quadrature.adaptive_qmc(q) if args.adaptive else Quadrature.qmc(q)
        study_public(args.per_factor[0], args.persons, quad, args.rho, args.reference)
    else:
        study_exploratory(tuple(args.points), args.seeds)


if __name__ == "__main__":
    main()
