"""Structure of the flow: FTLE, manifolds, lobes, residence times.

Writes outputs/cache/flow.npz (FTLE at four phases of the
pulsation, manifolds and lobes, numerical lobe areas against the
Melnikov prediction, and residence times of water in the wall cell).

Usage::

    python scripts/compute_flow.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from reef_downcurrent_escape import experiments as ex  # noqa: E402
from reef_downcurrent_escape.io import save_cache  # noqa: E402


def main():
    print("FTLE", flush=True)
    out = ex.flow_structure()
    print("lobes and manifolds", flush=True)
    out.update(ex.lobe_check())
    print("residence times", flush=True)
    rt = ex.residence_times()
    out["t_out"], out["t_end"] = rt["t_out"], rt["t_end"]
    save_cache("flow", **out)


if __name__ == "__main__":
    main()
