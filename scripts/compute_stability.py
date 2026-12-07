"""Delayed buoyancy control: linear stability and nonlinear checks.

Writes ``outputs/cache/stability.npz`` (stability charts, stable area
against the delay, best gains, proportional-only control, agreement of
the root solvers), ``outputs/cache/hover.npz`` (full diver model in
still water) and ``outputs/cache/pd_map.npz`` (the PD compensator law
in the downcurrent). The three parts run in parallel unless
``REEF_WORKERS=1``.

Usage::

    python scripts/compute_stability.py [stability] [hover] [pd_map]
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from reef_downcurrent_escape import experiments as ex  # noqa: E402
from reef_downcurrent_escape.io import save_cache  # noqa: E402

JOBS = {"stability": ex.stability_analysis, "hover": ex.nonlinear_hover,
        "pd_map": ex.pd_downcurrent}


def one(name):
    """Run one part and cache it."""
    save_cache(name, **JOBS[name]())
    return name


def main():
    workers = int(os.environ.get("REEF_WORKERS", os.cpu_count() or 1))
    names = sys.argv[1:] or list(JOBS)
    if workers == 1:
        for n in names:
            one(n)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, 3)) as pool:
            list(pool.map(one, names))


if __name__ == "__main__":
    main()
