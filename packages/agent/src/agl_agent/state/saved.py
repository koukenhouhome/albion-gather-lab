"""Running the game's tree on a saved frame, as if the workbench had just captured it.

Part of the public perception interface, so the workbench can judge saved pictures again (its
frame page, Issue #78) the same way the evaluation tools do (ADR 0012, decision 9).
"""

from pathlib import Path

import cv2
import numpy as np

from agl_agent.state.scene import Scene
from agl_agent.state.tree import Classification
from agl_agent.state.window import GAME_TREE
from agl_contracts import ClientGeometry, FrameMeta, ScreenPoint
from agl_io.capture import Frame
from agl_io.window import GameProbe, GameWindow


def load_frame(path: Path, frame_id: int) -> Frame:
    """A saved full client-area picture (PNG or JPEG) as a capture frame.

    Raises `ValueError` when the file cannot be decoded and `OSError` when it cannot be read."""
    data = np.fromfile(path, dtype=np.uint8)  # imread cannot open every Windows path
    try:
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except cv2.error as exc:
        raise ValueError(f"cannot decode {path}: {exc}") from exc
    if bgr is None:
        raise ValueError(f"cannot decode {path}")
    height, width = bgr.shape[:2]
    pixels = np.full((height, width, 4), 255, dtype=np.uint8)
    pixels[..., :3] = bgr
    pixels.flags.writeable = False
    geometry = ClientGeometry(origin=ScreenPoint(x=0, y=0), width=width, height=height)
    meta = FrameMeta.model_validate(
        {
            "frame_id": frame_id,
            "ts": {"monotonic_ns": 0, "session_ns": 0},
            "source": "dataset",
            "geometry": geometry,
        }
    )
    return Frame(meta=meta, pixels=pixels)


def classify_frame(frame: Frame) -> Classification:
    """The tree's verdict with the game window shown, so it goes on to judge the picture."""
    window = GameWindow(
        hwnd=0,
        pid=0,
        title="Albion Online",
        foreground=True,
        minimized=False,
        geometry=frame.meta.geometry,
    )
    scene = Scene(probe=GameProbe(running=True, window=window), frame=frame)
    return GAME_TREE.classify(scene, frame.meta.ref)
