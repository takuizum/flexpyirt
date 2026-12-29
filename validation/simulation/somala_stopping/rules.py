"""Where candidate stopping rules of SOMALA stop on trajectories of ``record.py``.

python rules.py [--full] OUT_s1.npz OUT_s2.npz ...

A rule is checked after every window of 50 epochs; the estimate it would report is the mean of
the last 500 epochs. Its error is taken against BA-EM (two factors or fewer) or else against
the mean of the last 1000 epochs of the run, in units of the complete-data standard error
(``se`` of record.py). Without ``--full`` only the fluctuation statistics are printed.
"""

import sys
from collections.abc import Callable

import numpy as np

WINDOW = 50
AVERAGE = 10  # windows of the reported estimate
REFERENCE = 20  # windows of the reference of a run without BA-EM
Check = Callable[[int], bool]


def rms(x: np.ndarray) -> float:
    """Root mean square."""
    return float(np.sqrt(np.mean(x**2)))


def in_a_row(check: Check, start: int, n_windows: int, times: int) -> int | None:
    """Return the first window at which ``check`` has held ``times`` in a row."""
    run = 0
    for w in range(start, n_windows):
        run = run + 1 if check(w) else 0
        if run >= times:
            return w
    return None


def estimate(means: np.ndarray, w: int) -> np.ndarray:
    """Return the estimate a stop at window ``w`` would report."""
    return means[max(0, w - AVERAGE + 1) : w + 1].mean(0)


def rules(means: np.ndarray, se: np.ndarray) -> dict[str, int | None]:
    """Return the window at which every candidate stops (``None``: never).

    ``means`` is ``(windows, parameters)`` and ``se`` ``(windows, parameters)``.
    """
    n = means.shape[0]
    diff = np.zeros_like(means)
    diff[1:] = np.abs(np.diff(means, axis=0))
    out: dict[str, int | None] = {}
    for tol in (0.05, 0.02):
        out[f"A max|diff|<{tol} x10"] = in_a_row(lambda w, t=tol: diff[w].max() < t, 1, n, 10)
    for tol in (0.5, 0.25):
        for times in (3, 10):
            out[f"B max|diff|/SE<{tol} x{times}"] = in_a_row(
                lambda w, t=tol: (diff[w] / se[w]).max() < t, 1, n, times
            )
    for tol in (0.2, 0.1, 0.07, 0.05):
        for times in (3, 10):
            out[f"E rms diff/SE<{tol} x{times}"] = in_a_row(
                lambda w, t=tol: rms(diff[w] / se[w]) < t, 1, n, times
            )
    # Drift: the mean of the last k windows against the mean of the k windows before them.
    for k in (3, 5):

        def drift(w: int, k: int = k) -> np.ndarray:
            last = means[w - k + 1 : w + 1].mean(0)
            before = means[w - 2 * k + 1 : w - k + 1].mean(0)
            return np.abs(last - before) / se[w]

        for tol in (0.7, 0.5, 0.3, 0.2, 0.1, 0.05):
            for times in (1, 3):
                out[f"F{k} rms drift/SE<{tol} x{times}"] = in_a_row(
                    lambda w, t=tol, d=drift: rms(d(w)) < t, 2 * k - 1, n, times
                )
        for tol in (1.0, 0.5, 0.25):
            out[f"G{k} max drift/SE<{tol} x1"] = in_a_row(
                lambda w, t=tol, d=drift: d(w).max() < t, 2 * k - 1, n, 1
            )
    return out


def main(args: list[str]) -> None:
    """Print the statistics of every run and, with ``--full``, where the rules stop."""
    full = "--full" in args
    for path in (a for a in args if a != "--full"):
        z = np.load(path)
        it = z["iterates"]
        n_windows = it.shape[0] // WINDOW
        means = it[: n_windows * WINDOW].reshape(n_windows, WINDOW, -1).mean(1)
        # se[w] is recorded at the end of every window of the run (burn-in included).
        burn_windows = int(z["burn"]) // WINDOW
        se = z["se"][burn_windows:][:n_windows]
        reference = z["mle"] if z["mle"].size else means[-REFERENCE:].mean(0)
        scale = se[-1]

        diff = np.abs(np.diff(means, axis=0)) / se[1:]
        late = diff[n_windows // 2 :]
        name = path.rsplit("/", 1)[-1].removesuffix(".npz")
        print(
            f"\n== {name}: N={int(z['n'])}, p={it.shape[1]}, {it.shape[0]} epochs; late window "
            f"diff/SE rms {np.median([rms(d) for d in late]):.3f}, max "
            f"{np.median(late.max(1)):.2f}; SE median {np.median(scale):.4f}"
        )
        line = []
        for w in (9, 14, 19, 29, 39, n_windows - 1):
            if w < n_windows:
                e = np.abs(estimate(means, w) - reference) / scale
                line.append(f"{(w + 1) * WINDOW}: {rms(e):.3f}/{e.max():.2f}")
        print("   error of the 500-epoch mean (rms/max, SE) at epoch " + ", ".join(line))
        if not full:
            continue
        for rule, w in rules(means, se).items():
            if w is None:
                print(f"   {rule:28s} never")
                continue
            e = np.abs(estimate(means, w) - reference) / scale
            absolute = np.abs(estimate(means, w) - reference)
            print(
                f"   {rule:28s} {(w + 1) * WINDOW:5d}  rms {rms(e):6.3f}  max {e.max():6.2f} SE"
                f"  |err| max {absolute.max():.4f}"
            )


if __name__ == "__main__":
    main(sys.argv[1:])
