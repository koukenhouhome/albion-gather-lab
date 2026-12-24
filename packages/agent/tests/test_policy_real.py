"""Stuck detection on the recorded boulder (Issue #89, criterion 6), and the side it goes round
first there (Issue #113, criterion 5).

`recordings/i88/s19-03` (#88): Claude clicked a tin node behind a big boulder at client
(1285, 322); the character walked about 1.5 s and stopped at the boulder, still `operable`, no
cast bar, and stayed there (docs/game/gathering.md). The frames go through the state tree and the
pan estimator at their recorded times, as the main loop would see them. Node observations are
made up: the clicked node where the picture's shifts say it is (this test is about walking, not
detection, so the detect group is not needed). Skipped where the recording is not in
`AGL_DATA_ROOT` (CI).

The recording is also part of `node_done_holdout_v1`, which must not tune #88's tracker; the
agent's stuck rule (`stuck_s`) is criterion 6's 1-2 s, not tuned on these frames.

On 2026-12-24 the rule agent went round this boulder: the left side did not work, the right one
did (docs/trials/2026-12-24-rule-agent-first-run.md).
"""

import csv
import os
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from agl_agent.policy import (
    Click,
    GatherMachine,
    Mode,
    Note,
    Odometer,
    PanEstimator,
    Rule,
    Sight,
    WorldPoint,
    likeness,
)
from agl_agent.state import classify_frame, load_frame
from agl_contracts import (
    ClientBox,
    ClientPoint,
    DetectedNode,
    FrameRef,
    NodeObservations,
    StateSnapshot,
    Timestamp,
)

RECORDING = Path("recordings") / "i88" / "s19-03"
RUN = "replay-s19-03"
CLICK_NS = 140_449_000_994_000
"""When Claude's first click was decided (the decision log of run 20261223-225927-e185)."""
NODE = ClientPoint(x=1285, y=322)
LAST_S = 12.0
"""Seconds replayed after the click: the walk and the wait at the boulder."""


def _directory() -> Path | None:
    root = os.environ.get("AGL_DATA_ROOT")
    directory = Path(root or ".") / RECORDING
    return directory if root and (directory / "frames.csv").is_file() else None


DIRECTORY = _directory()
pytestmark = pytest.mark.skipif(DIRECTORY is None, reason=f"{RECORDING} is not in AGL_DATA_ROOT")


@dataclass(frozen=True, slots=True)
class Seen:
    after_click_s: float
    decision: Click | Note
    walked_px: float
    """How far the character had walked by then, by the picture's shifts."""


def _nodes(frame: FrameRef, ts: Timestamp, x: float, y: float) -> NodeObservations:
    nodes: tuple[DetectedNode, ...] = ()
    if 23 <= x <= 1897 and 27 <= y <= 1053:
        box = ClientBox(x1=x - 23, y1=y - 27, x2=x + 23, y2=y + 27)
        nodes = (DetectedNode(label="ore_t3_tin_available", box=box, confidence=0.9),)
    return NodeObservations(
        ts=ts,
        frame=frame,
        width=1920,
        height=1080,
        model="made_up",
        model_version="1",
        min_confidence=0.25,
        inference_ms=0.0,
        nodes=nodes,
    )


@pytest.fixture(scope="module")
def seen() -> list[Seen]:
    """Every decision of the machine, from just before the click until its first detour."""
    assert DIRECTORY is not None
    with (DIRECTORY / "frames.csv").open(encoding="utf-8", newline="") as file:
        rows = [
            row
            for row in csv.DictReader(file)
            if -0.3 <= (int(row["monotonic_ns"]) - CLICK_NS) / 1e9 <= LAST_S
        ]
    machine: GatherMachine | None = None
    pan = PanEstimator()
    odometer = Odometer(ClientPoint(x=960, y=470))
    target = odometer.to_world(NODE)
    decisions: list[Seen] = []
    for row in rows:
        frame = load_frame(DIRECTORY / row["file"], int(row["frame_id"]))
        ts = Timestamp(monotonic_ns=int(row["monotonic_ns"]), session_ns=int(row["session_ns"]))
        if machine is None:
            machine = GatherMachine(ts)
        snapshot = StateSnapshot(
            snapshot_id=f"{RUN}/{row['frame_id']}",
            run_id=RUN,
            ts=ts,
            tree_version=8,
            frame=frame.meta.ref,
            path=classify_frame(frame).path,
            elements=(),
        )
        shift = pan.update(frame.pixels)
        odometer.add(shift)
        x, y = odometer.to_client(target)
        nodes = _nodes(frame.meta.ref, ts, x, y)
        sight = Sight(snapshot, nodes, new_frame=True, shift=shift)
        query = machine.ground_query(sight)
        if query is not None:
            sight = replace(sight, ground=likeness(frame.pixels, query))
        step = machine.step(sight)
        walked = odometer.position.distance(WorldPoint(0, 0))  # from where the agent started
        after = (ts.monotonic_ns - CLICK_NS) / 1e9
        decisions += [Seen(after, decision, walked) for decision in step.decisions]
        if machine.mode is Mode.DETOUR:
            break
    return decisions


def test_the_node_is_clicked_first(seen: list[Seen]) -> None:
    first = seen[0]
    assert isinstance(first.decision, Click)
    assert first.decision.reason.startswith(Rule.CLICK_NEAREST_NODE)
    assert first.decision.at == NODE


def test_the_walk_is_not_stuck_and_the_stop_at_the_boulder_is(seen: list[Seen]) -> None:
    *_, last = seen
    assert isinstance(last.decision, Click)
    assert last.decision.reason.startswith(f"{Rule.DETOUR_RIGHT}: stuck (no walking for")
    assert "it looks more like ground" in last.decision.reason
    # The walk ends about 1.5 s after the click (docs/game/gathering.md); stuck 1.5 s later,
    # with a frame every 0.25 s: not while walking, and not long after it stopped.
    assert 2.5 <= last.after_click_s <= 3.75
    assert len(seen) == 2  # nothing between the click and the detour


def test_the_odometer_saw_the_short_walk(seen: list[Seen]) -> None:
    *_, last = seen
    # The node moved on screen from x 1285 to about 1165 (the second click, #88): ~120-150 px.
    assert 100 <= last.walked_px <= 200
