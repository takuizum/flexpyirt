"""BA-EM on the ten items of facet A5, alone and with a second facet (DESIGN.md §46.10, #325).

python baem.py DATA.npz      (y: 30,000 x 300, items in the IPIP order)
"""

import sys

import jax
import numpy as np
import pandas as pd

from flexpyirt import BAEM, Model, Quadrature, TwoPL, fit

PAIR = ["i174", "i204"]


def main() -> None:
    """Print the slopes of the fits."""
    jax.config.update("jax_enable_x64", True)
    y = np.load(sys.argv[1])["y"]
    data = pd.DataFrame(y, columns=[f"i{j + 1}" for j in range(300)])
    facet = [f"i{j + 1}" for j in range(23, 300, 30)]
    for n_points in (61, 121):
        res = fit(
            Model.uniform(TwoPL(), items=facet),
            data[facet],
            quadrature=Quadrature.equispaced(n_points),
            method=BAEM(tol=1e-6, max_iter=5000),
            se="oakes" if n_points > 100 else None,
        )
        print(n_points, res.parameters.query("param == 'a'")[["estimate", "se"]].round(2).T)
    for other in (3, 10):  # correlations -0.08 and 0.55 with A5
        second = [f"i{j + 1}" for j in range(other, 300, 30)]
        items = facet + second
        res = fit(
            Model.uniform(TwoPL(), items=items).with_factors({"A5": facet, "other": second}),
            data[items],
            quadrature=Quadrature.equispaced(61),
            method=BAEM(tol=1e-4, max_iter=600),
            se=None,
        )
        table = res.parameters
        slopes = table[table["item"].isin(PAIR) & (table["param"] == "a1")]["estimate"]
        print(second[0], slopes.round(2).tolist(), table[table["param"] == "cor_12"]["estimate"])


if __name__ == "__main__":
    main()
