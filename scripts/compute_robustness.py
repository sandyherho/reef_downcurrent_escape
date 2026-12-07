"""Uncertainty exponents against time step and controller smoothness.

Runs the uncertainty test of the basin maps for strategies S1, S2, S3
and S5 at three time steps, with the on/off control rules and with
smooth (logistic) ones. Writes ``outputs/cache/robustness.npz``.
Combinations run in parallel unless ``REEF_WORKERS=1``.

Usage::

    python scripts/compute_robustness.py
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from reef_downcurrent_escape import experiments as ex  # noqa: E402
from reef_downcurrent_escape.io import save_cache  # noqa: E402

DELTAS = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)


def one(args):
    """One time step and controller."""
    dt, ws = args
    return args, ex.robustness(dt, ws, deltas=DELTAS)


def main():
    workers = int(os.environ.get("REEF_WORKERS", os.cpu_count() or 1))
    combos = list(product(ex.ROBUST_DT, ex.ROBUST_SMOOTH))
    if workers == 1:
        res = [one(c) for c in combos]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            res = list(pool.map(one, combos))
    out = dict(dts=np.array(ex.ROBUST_DT), smooth=np.array(ex.ROBUST_SMOOTH),
               strategies=np.array(ex.ROBUST_STRATEGIES),
               deltas=np.array(DELTAS))
    for (dt, ws), r in res:
        i = ex.ROBUST_DT.index(dt)
        j = ex.ROBUST_SMOOTH.index(ws)
        for s, (f, a) in r.items():
            out["f_%d_%d_%d" % (s, i, j)] = f
            out["alpha_%d_%d_%d" % (s, i, j)] = a
            print("dt %g smooth %g S%d alpha %.2f" % (dt, ws, s, a))
    save_cache("robustness", **out)


if __name__ == "__main__":
    main()
