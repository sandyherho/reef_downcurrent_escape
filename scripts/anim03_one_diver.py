"""Animation: One diver, six choices.

Writes outputs/animations/anim03_one_diver.mp4 and .gif. Set
REEF_PREVIEW=10,100 to draw only those frames as PNG files.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from reef_downcurrent_escape.animate import one_diver  # noqa: E402


if __name__ == "__main__":
    one_diver()
