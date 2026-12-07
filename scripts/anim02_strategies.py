"""Animation: The same release of divers under the six strategies.

Writes outputs/animations/anim02_strategies.mp4 and .gif. Set
REEF_PREVIEW=10,100 to draw only those frames as PNG files.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from reef_downcurrent_escape.animate import strategies  # noqa: E402


if __name__ == "__main__":
    strategies()
