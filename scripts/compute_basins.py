"""Exit basins and their uncertainty exponents, per strategy.

Writes outputs/cache/basins.npz (outcome of every point of a
500 x 280 release grid on the plane y = 0, basin entropies) and
outputs/cache/uncertainty.npz (fraction of uncertain releases
against the perturbation, and the uncertainty exponents). Strategies
run in parallel unless REEF_WORKERS=1.

Usage::

    python scripts/compute_basins.py
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from reef_downcurrent_escape import experiments as ex  # noqa: E402
from reef_downcurrent_escape.io import save_cache  # noqa: E402
from reef_downcurrent_escape.params import STRATEGIES  # noqa: E402

NX, NZ = 500, 280


def one(s):
    """Basin map and uncertainty fraction of one strategy."""
    b = ex.basins(nx=NX, nz=NZ, strategies=[s])
    u = ex.uncertainty(strategies=[s])
    return b, u


def main():
    workers = int(os.environ.get("REEF_WORKERS", os.cpu_count() or 1))
    keys = list(STRATEGIES)
    if workers == 1:
        res = [one(s) for s in keys]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            res = list(pool.map(one, keys))
    b, u = {}, {}
    for rb, ru in res:
        b.update(rb)
        u.update(ru)
    save_cache("basins", **b)
    save_cache("uncertainty", **u)


if __name__ == "__main__":
    main()
