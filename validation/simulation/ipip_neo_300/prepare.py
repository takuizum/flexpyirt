"""Prepare the IPIP-NEO-300 sample of Oka, Chen & Moustaki (2025, section 5).

Data: Johnson (2014), https://osf.io/wxvth/ (``IPIP300.dat``, 103 MB; not committed)::

    curl -L -o IPIP300.dat https://osf.io/download/jdu2v/
    python -I prepare.py IPIP300.dat ipip300_30k.npz

Keeps the respondents who answered all 300 items, draws 30,000 of them at random (fixed seed)
and codes a response as 1 when it is at or above the item's median, as in the paper.
"""

import sys

import numpy as np

N_ITEMS = 300
FIRST_COLUMN = 33  # items I1..I300 are columns 34..333 of the fixed-width record (DAT300.doc)


def main(source: str, target: str) -> None:
    """Read the fixed-width file ``source`` and write the binary sample to ``target``."""
    rows = []
    with open(source, "rb") as handle:
        for line in handle:
            record = line.rstrip(b"\r\n")[FIRST_COLUMN : FIRST_COLUMN + N_ITEMS]
            if len(record) == N_ITEMS and record.isdigit():
                rows.append(np.frombuffer(record, dtype=np.uint8) - ord("0"))
    responses = np.stack(rows)
    complete = responses[(responses > 0).all(axis=1)]  # 0 codes a missing response
    rng = np.random.default_rng(20261214)
    sample = complete[rng.choice(complete.shape[0], 30000, replace=False)]
    binary = (sample >= np.median(sample, axis=0)).astype(np.int8)
    print(f"records {responses.shape[0]}, complete {complete.shape[0]}, sample {binary.shape}")
    print(f"proportion of 1: {binary.mean(0).min():.3f} to {binary.mean(0).max():.3f}")
    np.savez_compressed(target, y=binary, likert=sample.astype(np.int8))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
