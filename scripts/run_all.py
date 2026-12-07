"""Run the whole pipeline: simulations, figures, reports, animations.

Usage::

    python scripts/run_all.py            # everything
    python scripts/run_all.py --no-anim  # skip the animations

Cached simulation results in ``outputs/cache`` are reused by the figure
and report scripts. Delete ``outputs/cache`` to recompute from scratch.
The basin maps use all CPUs unless ``REEF_WORKERS`` is set.
"""

import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

COMPUTE = ["compute_flow", "compute_ensembles", "compute_basins",
           "compute_phase", "compute_race", "compute_robustness",
           "compute_delays", "compute_stability",
           "compute_chaos", "compute_realism", "compute_verification"]
FIGURES = ["fig01_model", "fig02_flow", "fig03_divers", "fig04_basins",
           "fig05_two_exits", "fig06_phase", "fig07_verification",
           "fig08_delays", "fig09_stability", "fig10_hover",
           "fig11_chaos", "fig12_realism", "fig13_field_card"]
REPORTS = ["make_reports"]
ANIMS = ["anim01_water_exchange", "anim02_strategies", "anim03_one_diver"]


def run(name):
    """Run one script in a fresh interpreter and time it."""
    t0 = time.time()
    print("== %s" % name, flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    env.pop("REEF_PREVIEW", None)
    subprocess.run([sys.executable, os.path.join(HERE, name + ".py")],
                   check=True, env=env)
    print("   %.0f s" % (time.time() - t0), flush=True)


def main():
    steps = COMPUTE + FIGURES + REPORTS
    if "--no-anim" not in sys.argv:
        steps += ANIMS
    for s in steps:
        run(s)


if __name__ == "__main__":
    main()
