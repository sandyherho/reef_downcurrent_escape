"""Animation: Water parcels of the two cells mixing through the lobes.

Writes outputs/animations/anim01_water_exchange.mp4 and .gif. Set
REEF_PREVIEW=10,100 to draw only those frames as PNG files.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from reef_downcurrent_escape.animate import water_exchange  # noqa: E402


if __name__ == "__main__":
    water_exchange()
