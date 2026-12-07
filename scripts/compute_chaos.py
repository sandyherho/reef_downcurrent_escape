"""Transient-chaos metrics of the divers and of the water.

Writes ``outputs/cache/chaos.npz`` (finite-time Lyapunov exponents,
escape rates and reversal layering of the divers) and
``outputs/cache/water_chaos.npz`` (escape rate and Lyapunov exponent of
the water in the wall cell).

Usage::

    python scripts/compute_chaos.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from reef_downcurrent_escape import experiments as ex  # noqa: E402
from reef_downcurrent_escape.io import save_cache  # noqa: E402


def main():
    save_cache("water_chaos", **ex.water_chaos())
    print("  water done", flush=True)
    save_cache("chaos", **ex.chaos_metrics())


if __name__ == "__main__":
    main()
