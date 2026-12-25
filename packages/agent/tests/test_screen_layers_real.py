"""The client and game layers on the real frames they were tuned on (Issues #45, #60, #69 and #134).

Reads `datasets/state_obs_tune_v6` from `AGL_DATA_ROOT` and checks every frame, counted or not,
against its reviewed label; skipped where the dataset is not on disk (CI). The tune set holds
`state_obs_tune_v1`, the #46 holdout set `state_obs_holdout_v2` (used once for evaluation, then
merged in), zone map frames from `recordings/i46` (#60, decision 2), the #60 holdout sets
`state_obs_holdout_v3` and `state_obs_holdout_v4` (each used once, then merged in), the zone map
field test `recordings/i60/t17-01` (#60, decision 5), cast bars that are not gathering from
`recordings/i60` (#69), and frames round fights from `recordings/i46` and `i60` (#134), which also
split the `engaged` labels into `selected` and `fighting`. The holdout sets still in use are never
read here: they must not be used
to adjust the elements (ADR 0012, decision 8).
"""

import os
from pathlib import Path

import pytest

from agl_agent.state import GAME_TREE, VISIBLE, classify_frame, load_frame
from agl_agent.state_eval.classify import prediction
from agl_agent.state_eval.labels import LabeledFrame, leaf_paths, load_labels

DATASET = "state_obs_tune_v6"


def _frames() -> tuple[Path, list[LabeledFrame]]:
    root = os.environ.get("AGL_DATA_ROOT")
    directory = Path(root or ".") / "datasets" / DATASET
    if not root or not (directory / "labels.csv").is_file():
        return directory, []
    visible = next(state for state in GAME_TREE.root.states if state.name == VISIBLE)
    assert visible.below is not None
    return directory, load_labels(DATASET, directory, leaf_paths(visible.below))


DIRECTORY, FRAMES = _frames()
pytestmark = pytest.mark.skipif(not FRAMES, reason=f"{DATASET} is not in AGL_DATA_ROOT")


@pytest.mark.parametrize("frame", FRAMES, ids=[Path(f.file).stem for f in FRAMES])
def test_tune_frame_is_judged_as_its_label(frame: LabeledFrame) -> None:
    picture = load_frame(DIRECTORY / frame.file, frame.frame_id)
    assert prediction(classify_frame(picture)).states == frame.expected, frame.note
