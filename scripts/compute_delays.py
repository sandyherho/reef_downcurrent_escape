"""Sensitivity to the control delay and to the reaction time.

Writes ``outputs/cache/delays.npz`` (outcomes and uncertainty exponents
of the feedback strategies against the control delay) and
``outputs/cache/reacts.npz`` (outcomes of all strategies and accuracy of
the race rule against the reaction time). The two sweeps run in
parallel unless ``REEF_WORKERS=1``.

Usage::

    python scripts/compute_delays.py
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from reef_downcurrent_escape import experiments as ex  # noqa: E402
from reef_downcurrent_escape.io import save_cache  # noqa: E402


def one(name):
    """Run one sweep."""
    return name, (ex.delay_sweep() if name == "delays"
                  else ex.react_sweep())


def main():
    workers = int(os.environ.get("REEF_WORKERS", os.cpu_count() or 1))
    names = ["delays", "reacts"]
    if workers == 1:
        res = [one(n) for n in names]
    else:
        with ProcessPoolExecutor(max_workers=2) as pool:
            res = list(pool.map(one, names))
    for name, out in res:
        save_cache(name, **out)


if __name__ == "__main__":
    main()
