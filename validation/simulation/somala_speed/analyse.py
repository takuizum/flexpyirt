r"""Tables of DESIGN.md §46.10 from the outputs of ``speed.py`` in one folder.

python analyse.py FOLDER

For every condition and method: where the default stopping rule stops, the root mean square error
there (in standard errors of the maximum likelihood estimate, against the reference) and the
seconds; the seconds until the error falls below a level and stays below it to the end of the run;
the error at the end. The estimate after an iteration is the last iterate for MH-RM and, for
SOMALA, the mean over the last half of the epochs after the burn-in, at most 500 (at the default
stop it is exactly the estimate that ``fit`` returns). Seconds are iterations times the time of an
iteration, plus the time outside the iterations; compilation and standard errors are left out.
"""

import json
import sys
from pathlib import Path

import numpy as np

from flexpyirt import MHRM, SOMALA

CONDITIONS = ((2, 4000), (4, 1000), (4, 4000), (4, 16000), (8, 4000))
METHODS = ("rw", "mala", "full", "batch", "full-library", "batch-library")
LEVELS = (0.5, 0.25, 0.15)
STAGES, BURN_IN, IN_A_ROW = 250, 50, 3


def estimates(raw: np.ndarray, mhrm: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return the iterations and the estimate after each of them."""
    if mhrm:
        return np.arange(1, raw.shape[0] + 1), raw
    kept = raw[BURN_IN:]
    total = np.concatenate([np.zeros((1, raw.shape[1])), np.cumsum(kept, axis=0)])
    end = np.arange(1, kept.shape[0] + 1)
    size = np.clip(end // 2, 1, 500)
    return end + BURN_IN, (total[end] - total[end - size]) / size[:, None]


def default_stop(run: dict[str, np.ndarray], mhrm: bool) -> tuple[int, np.ndarray] | None:
    """Return where the default rules of 2026-12-22 stop (mirt's for MH-RM), and the estimate."""
    raw = run["iterates"]
    if mhrm:
        small = run["change"] < MHRM(stopping="absolute").tol
        for k in range(STAGES + IN_A_ROW, small.size + 1):
            if small[k - IN_A_ROW : k].all():
                return k, raw[k - 1]
        return None
    method = SOMALA()
    window, average = method.window, method.n_average
    assert average is not None and method.tol is not None
    in_a_row = 0
    for end in range(average, raw.shape[0] - BURN_IN + 1, window):
        block = raw[BURN_IN + end - average : BURN_IN + end]
        drift = block[average // 2 :].mean(axis=0) - block[: average // 2].mean(axis=0)
        s = run["s"][(BURN_IN + end) // 50 - 1]
        small_drift = np.sqrt(np.mean((drift / s) ** 2)) < method.tol
        in_a_row = in_a_row + 1 if small_drift else 0
        if in_a_row >= method.n_consecutive:
            return BURN_IN + end, block.mean(axis=0)
    return None


def main() -> None:
    """Print one row per run."""
    folder = Path(sys.argv[1])
    print("d n method seed | stop error seconds | seconds to", *LEVELS, "| end error, s/iteration")
    for d, n in CONDITIONS:
        ref = np.load(folder / f"ref_d{d}_n{n}.npz")
        clock = json.loads((folder / f"time_d{d}_n{n}.json").read_text())
        for name in METHODS:
            for path in sorted(folder.glob(f"run_d{d}_n{n}_{name}_[0-9].npz")):
                run = dict(np.load(path))
                mhrm = name in ("rw", "mala")
                times = clock[name.removesuffix("-library")]
                each, extra = min(times["wall"]), min(times["start"])

                def rms(x: np.ndarray, ref: "np.lib.npyio.NpzFile" = ref) -> np.ndarray:
                    return np.asarray(np.sqrt(np.mean(((x - ref["mle"]) / ref["se"]) ** 2, -1)))

                at, points = estimates(run["iterates"], mhrm)
                error = rms(points)
                reach = []
                for level in LEVELS:
                    above = np.flatnonzero(error >= level)
                    first = 0 if above.size == 0 else above[-1] + 1
                    reach.append(
                        "never"
                        if first == error.size
                        else f"{extra + each * at[first]:.1f}s@{at[first]}"
                    )
                stop = default_stop(run, mhrm)
                text = (
                    "no stop"
                    if stop is None
                    else f"{stop[0]} {rms(stop[1]):.3f} {extra + each * stop[0]:.1f}s"
                )
                print(
                    d, n, name, path.stem[-1], "|", text, "|", *reach, "|",
                    f"{error[-1]:.3f} {each:.4f}",
                )  # fmt: skip


if __name__ == "__main__":
    main()
