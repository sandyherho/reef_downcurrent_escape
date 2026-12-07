"""The realistic sea: robustness of the results and the field card.

Writes ``outputs/cache/ladder.npz`` (every strategy in the idealized
sea and with each realistic layer), ``field.npz`` (diver-facing numbers
in the realistic sea against the reaction time), ``race_real.npz`` (the
race rule against outcomes in the realistic sea), ``info.npz``
(position information against the turbulence intensity) and
``turb_alpha.npz`` (uncertainty exponents with and without
turbulence). The parts run in parallel unless ``REEF_WORKERS=1``.

Usage::

    python scripts/compute_realism.py [ladder] [field] [race_real] [info]
        [turb_alpha]
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from reef_downcurrent_escape import experiments as ex  # noqa: E402
from reef_downcurrent_escape.io import save_cache  # noqa: E402

JOBS = {"ladder": ex.realism_ladder, "field": ex.field_card,
        "race_real": ex.race_realistic, "info": ex.turbulence_information,
        "turb_alpha": ex.turbulence_exponents}


def one(name):
    """Run one part and cache it."""
    save_cache(name, **JOBS[name]())
    print("%s saved" % name, flush=True)
    return name


def main():
    workers = int(os.environ.get("REEF_WORKERS", os.cpu_count() or 1))
    names = sys.argv[1:] or list(JOBS)
    if workers == 1:
        for n in names:
            one(n)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(names))) as p:
            list(p.map(one, names))


if __name__ == "__main__":
    main()
