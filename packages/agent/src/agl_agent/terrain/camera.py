"""Where a client pixel lies on the ground, for the game's fixed camera (Issue #166).

The camera looks down at a fixed angle and zoom, so things lower in the picture are nearer: when
the character walks, the ground at the bottom of the picture moves about 1.6 times as far as at the
top. That is the same for every frame, so it is calibrated once instead of being fitted per frame.

*Ground pixels* undo it: offsets from the character on the ground plane, in units of client pixels
at the character's own place. When the character walks by (dx, dy) world pixels, every point of
flat ground moves by exactly (-dx, -dy) ground pixels, wherever it shows. So a world point
(`agl_agent.policy.motion.WorldPoint`) is the character's position plus a ground offset. (The
odometer adds whole client offsets instead, which is the same near the character and up to about
30 % off at the edges of the picture.)

    ground = (client - character) / w,  w = 1 + TILT_Y * (y - 470) + TILT_X * (x - 960)

Calibrated on 18 pairs of frames from three zones (the frames labelled for #113): the two numbers
that let the most matched pixels move alike (docs/trials/2026-12-25-obstacle-parallax.md).
"""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import NDArray

CHARACTER: Final = (960.0, 470.0)
"""Where the character stands, in client pixels of a 1920x1080 frame."""
TILT_Y: Final = 5.75e-4
TILT_X: Final = -2.5e-5

type Points = NDArray[np.float64]
"""An array of (x, y), shape (..., 2)."""


def nearness(client: Points) -> NDArray[np.float64]:
    """How large the ground shows at these client pixels, 1 at the character."""
    x, y = client[..., 0] - CHARACTER[0], client[..., 1] - CHARACTER[1]
    return np.asarray(1.0 + TILT_X * x + TILT_Y * y, dtype=np.float64)


def to_ground(client: Points) -> Points:
    """Ground offsets from the character, in ground pixels, of client pixels (on flat ground)."""
    offset = client - np.asarray(CHARACTER)
    return np.asarray(offset / nearness(client)[..., None], dtype=np.float64)


def to_client(ground: Points) -> Points:
    """The client pixels where these ground offsets show; the inverse of `to_ground`.

    Offsets beyond the camera's horizon have no pixel and come back as NaN.
    """
    scale = 1.0 - TILT_X * ground[..., 0] - TILT_Y * ground[..., 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        client = ground / np.where(scale > 0, scale, np.nan)[..., None]
    return np.asarray(client + np.asarray(CHARACTER), dtype=np.float64)
