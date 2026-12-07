"""The six strategies from one random release of 20 000 divers.

Writes outputs/cache/ensembles.npz: outcome, exit time, deepest
depth and remaining gas of every diver, and the tracks of 60 of them.

Usage::

    python scripts/compute_ensembles.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from reef_downcurrent_escape import experiments as ex  # noqa: E402
from reef_downcurrent_escape.io import save_cache  # noqa: E402


def main():
    save_cache("ensembles", **ex.baseline_ensembles())


if __name__ == "__main__":
    main()
