"""Verification runs.

1. Diver integrator (RK4) against a run with a time step of 1/128 s,
   for a passive and a finning diver.
2. Outcome probabilities of the six strategies for three time steps.
3. Area preservation of the tracer map over one period.
4. Melnikov function, closed form against quadrature, and divergence
   of the velocity field.

Writes outputs/cache/verification.npz.

Usage::

    python scripts/compute_verification.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from reef_downcurrent_escape import experiments as ex  # noqa: E402
from reef_downcurrent_escape.io import save_cache  # noqa: E402


def main():
    save_cache("verification", **ex.verification())


if __name__ == "__main__":
    main()
