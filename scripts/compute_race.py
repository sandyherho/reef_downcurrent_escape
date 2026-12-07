"""Race numbers of the phase-diagram releases (reduced model of S3).

Writes ``outputs/cache/race.npz``: for every swimmer number, gas volume
and release, the race number with and without the drag coupling of
swimming and sinking.

Usage::

    python scripts/compute_race.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from reef_downcurrent_escape import experiments as ex  # noqa: E402
from reef_downcurrent_escape.io import save_cache  # noqa: E402


def main():
    save_cache("race", **ex.race_collapse())


if __name__ == "__main__":
    main()
