"""Outcome probabilities over swimmer number and compressible gas.

Writes outputs/cache/phase.npz: for 8 swimmer numbers, 6 gas
volumes and the six strategies, the outcomes of the same 500 releases.

Usage::

    python scripts/compute_phase.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from reef_downcurrent_escape import experiments as ex  # noqa: E402
from reef_downcurrent_escape.io import save_cache  # noqa: E402


def main():
    save_cache("phase", **ex.phase_diagram())


if __name__ == "__main__":
    main()
