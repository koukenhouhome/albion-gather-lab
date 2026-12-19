"""The client and game layers on the real frames they were tuned on (Issue #45, criterion 3).

Reads `datasets/state_obs_tune_v1` from `AGL_DATA_ROOT` and checks every frame against the state
hint it was captured with; skipped where the dataset is not on disk (CI). Only the tune set is
read here: `state_obs_holdout_v1` must never be used to adjust the elements (ADR 0012,
decision 8); it is evaluated in #46.
"""

import csv
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from agl_agent.state import (
    CHARACTER_SELECT,
    ENGAGED,
    GAME_TREE,
    GATHERING,
    IN_GAME,
    LOADING,
    LOGIN,
    OCCLUDED,
    OPERABLE,
    VISIBLE,
    Scene,
)
from agl_io.testing import GAME_PID, GEOMETRY, HWND, FakeSystem, FakeWindow, make_frame
from agl_io.window import ALBION_EXE, Rect, probe_game

DATASET = "datasets/state_obs_tune_v1"

EXPECTED: dict[str, tuple[str, ...]] = {
    "login": (VISIBLE, LOGIN),
    "character_select": (VISIBLE, CHARACTER_SELECT),
    "loading": (VISIBLE, LOADING),
    # The darkened character screen with a spinner: no element for it yet, so the client layer
    # is unknown, which is the honest answer (ADR 0012, decision 1).
    "entering_game": (VISIBLE,),
    "operable": (VISIBLE, IN_GAME, OPERABLE),
    "transition_node_done": (VISIBLE, IN_GAME, OPERABLE),
    "gathering": (VISIBLE, IN_GAME, GATHERING),
    "occluded_map": (VISIBLE, IN_GAME, OCCLUDED),
    "occluded_inventory": (VISIBLE, IN_GAME, OCCLUDED),
    "occluded_esc_menu": (VISIBLE, IN_GAME, OCCLUDED),
    "under_attack": (VISIBLE, IN_GAME, ENGAGED),
    "target_selected": (VISIBLE, IN_GAME, ENGAGED),
}


def _rows() -> list[dict[str, str]]:
    root = os.environ.get("AGL_DATA_ROOT")
    if not root:
        return []
    index = Path(root) / DATASET / "index.csv"
    if not index.is_file():
        return []
    with index.open(encoding="utf-8", newline="") as handle:
        return [
            dict(row) | {"path": str(index.parent / row["file"])} for row in csv.DictReader(handle)
        ]


ROWS = _rows()
pytestmark = pytest.mark.skipif(not ROWS, reason=f"{DATASET} is not in AGL_DATA_ROOT")

SYSTEM = FakeSystem(
    processes={GAME_PID: ALBION_EXE},
    windows={HWND: FakeWindow(pid=GAME_PID, client=Rect(-1920, 696, 0, 1776))},
    foreground=HWND,
)


@pytest.mark.parametrize("row", ROWS, ids=[Path(r["file"]).stem.split("-i45-")[-1] for r in ROWS])
def test_tune_frame_is_judged_as_its_hint(row: dict[str, str]) -> None:
    bgr = cv2.imread(row["path"], cv2.IMREAD_COLOR)
    assert bgr is not None, row["path"]
    pixels = np.full((*bgr.shape[:2], 4), 255, dtype=np.uint8)
    pixels[..., :3] = bgr
    frame = make_frame(int(row["frame_id"]), 1, GEOMETRY, pixels)
    result = GAME_TREE.classify(Scene(probe=probe_game(SYSTEM), frame=frame), frame.meta.ref)
    assert result.states == EXPECTED[row["state_hint"]]
