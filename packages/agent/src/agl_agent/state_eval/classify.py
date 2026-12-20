"""Running the game's tree on a saved frame, as if the workbench had just captured it."""

from pathlib import Path

import cv2
import numpy as np

from agl_agent.state import GAME_TREE, VISIBLE, Classification, Scene
from agl_agent.state_eval.report import Prediction
from agl_contracts import ClientGeometry, FrameMeta, ScreenPoint
from agl_io.capture import Frame
from agl_io.window import GameProbe, GameWindow


def load_frame(path: Path, frame_id: int) -> Frame:
    """A saved full client-area picture (PNG or JPEG) as a capture frame."""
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


def prediction(result: Classification) -> Prediction:
    """The part of the verdict below the window layer."""
    path = result.path
    if not path or path[0].state != VISIBLE:
        raise ValueError(f"the window layer did not judge the window visible: {path!r}")
    below = path[1:]
    states = tuple(layer.state for layer in below if layer.state is not None)
    last = below[-1] if below else None
    if last is None or last.state is not None:
        return Prediction(states=states)
    return Prediction(states=states, unknown_at=last.layer, matched=tuple(last.matched))
