"""Compare fits of the 30-factor model with each other and with Table 6 of the paper.

python compare.py out paper_table6.csv d250 full mhrm_mala mhrm
"""

import json
import sys

import numpy as np
import pandas as pd

DOMAINS = "NEOAC"
A5_PAIR = [173, 203]  # "Think highly of myself", "Have a high opinion of myself"


def main(out: str, paper: str, names: list[str]) -> None:
    """Print each fit's summary and its differences from the first fit and from the paper."""
    table = pd.read_csv(paper, comment="#", index_col="facet")
    facet = [f"{DOMAINS[f % 5]}{f // 5 + 1}" for f in range(30)]
    paper_a = np.array([table.loc[facet[j % 30]].iloc[j // 30] for j in range(300)])
    keep = np.ones(300, dtype=bool)
    keep[A5_PAIR] = False
    fits: dict[str, dict[str, np.ndarray]] = {}
    for name in names:
        params = pd.read_csv(f"{out}/{name}.params.csv")
        history = pd.read_csv(f"{out}/{name}.history.csv")
        with open(f"{out}/{name}.json") as handle:
            summary = json.load(handle)
        is_item = params["item"].astype(str).str.fullmatch(r"i\d+")
        free = params["free"].astype(bool)
        a = params[is_item & free & params["param"].str.fullmatch(r"a\d+")]["estimate"].to_numpy()
        d = params[is_item & (params["param"] == "d")]["estimate"].to_numpy()
        corr = params[~is_item & free]["estimate"].to_numpy()
        assert (len(a), len(d), len(corr)) == (300, 300, 435), (len(a), len(d), len(corr))
        fits[name] = {"a": a, "d": d, "corr": corr}
        print(
            f"== {name}: {summary['seconds']:.0f} s, {len(history)} iterations, "
            f"converged {summary['converged']}, last acceptance "
            f"{history['acceptance'].iloc[-1]:.2f}, halved steps {int(history['safeguard'].sum())}"
        )
        print(
            f"   loadings {a.min():.2f} to {a.max():.2f} (median {np.median(a):.2f}); the A5 pair "
            f"{a[A5_PAIR[0]]:.2f}, {a[A5_PAIR[1]]:.2f} (paper 6.10, 6.92); correlations "
            f"{corr.min():.2f} to {corr.max():.2f}"
        )
        print(
            f"   against Table 6: correlation {np.corrcoef(a, paper_a)[0, 1]:.3f} (without the A5 "
            f"pair {np.corrcoef(a[keep], paper_a[keep])[0, 1]:.3f}), mean |difference| "
            f"{np.abs(a - paper_a)[keep].mean():.3f}, median ratio {np.median(a / paper_a):.3f}"
        )
    base = fits[names[0]]
    for name in names[1:]:
        other = fits[name]
        diff = {k: np.abs(other[k] - base[k]) for k in base}
        print(
            f"-- {name} against {names[0]}: loadings max {diff['a'].max():.3f} (without the A5 "
            f"pair {diff['a'][keep].max():.3f}, RMS {np.sqrt(np.mean(diff['a'] ** 2)):.3f}); "
            f"intercepts max {diff['d'].max():.3f}; correlations max {diff['corr'].max():.3f} "
            f"(RMS {np.sqrt(np.mean(diff['corr'] ** 2)):.3f})"
        )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
