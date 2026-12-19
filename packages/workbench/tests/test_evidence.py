"""Frames cited by decisions are kept on disk, with a clip around every node_done (Issue #55)."""

import datetime
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from agl_contracts import ClientPoint, DecisionKind, MouseClick
from agl_io.testing import GEOMETRY
from agl_workbench.decisions import DecisionLog
from agl_workbench.evidence import (
    CLIP_AFTER_S,
    CLIP_BEFORE_S,
    CLIP_INDEX,
    KEEP_MARKER,
    RING_SIZE,
    RecentFrames,
    clean_up,
    frame_path,
)
from agl_workbench.review import main as review_main
from agl_workbench.review import review
from agl_workbench.service import DecisionError
from agl_workbench.testing import RUN_ID, WorkbenchRig, call_mcp, ready_to_act

CLICK = MouseClick(at=ClientPoint(x=960, y=540))


def solid(value: int) -> np.ndarray:
    """A BGRA frame of one grey level, so saved pictures can be told apart."""
    image = np.full((GEOMETRY.height, GEOMETRY.width, 4), value, dtype=np.uint8)
    image[..., 3] = 255
    return image


def play(rig: WorkbenchRig, seconds: float, value: int = 50) -> None:
    """The game runs for `seconds`: a frame every half second, sampled into the ring."""
    for _ in range(int(seconds * 2)):
        rig.clock.advance(0.5)
        rig.push(pixels=solid(value))
        rig.workbench.sample_clip()


def node_done(rig: WorkbenchRig, snapshot_id: str, frames: tuple[int, ...]):
    return rig.workbench.record_decision(
        DecisionKind.NODE_DONE,
        snapshot_id,
        "node used up",
        "The node icon and the gathering bar are gone.",
        frames=frames,
    )


def save_log(rig: WorkbenchRig, root: Path) -> None:
    """Write the run's decisions where the review command looks, as `DecisionLog` would have."""
    log = DecisionLog(root / "decisions")
    for record in rig.decisions.records:
        log.append(record)


# --- criterion 1: cited frames survive a restart ---------------------------------------------


def test_the_snapshot_frame_of_an_act_is_saved_and_survives_a_restart(
    rig: WorkbenchRig, tmp_path: Path
) -> None:
    ready_to_act(rig)
    view = rig.workbench.get_state()
    frame = view.frame
    assert frame is not None
    snapshot_id = view.snapshot.snapshot_id
    result = rig.workbench.act(CLICK, snapshot_id, "click the node", "one node in reach", 0)
    assert (result.frames_saved, result.frames_note) == (True, None)
    save_log(rig, tmp_path)
    rig.workbench.close()  # the workbench and its memory are gone

    # Found from the decision log alone, by run id and frame id.
    (entry,) = review(tmp_path, datetime.date.today(), datetime.date.today(), every_kind=True)
    assert entry.complete
    path = frame_path(rig.config.frames_dir, RUN_ID, frame.meta.frame_id)
    assert entry.files[0].path == path
    saved = cv2.imread(str(path))
    assert saved is not None
    assert np.array_equal(saved, frame.pixels[..., :3])  # lossless


def test_act_results_carry_the_saving_outcome(rig: WorkbenchRig, client: TestClient) -> None:
    snapshot_id = ready_to_act(rig)
    result = call_mcp(
        client,
        "tools/call",
        {
            "name": "act",
            "arguments": {
                "action": {"action_type": "mouse_click", "at": {"x": 960, "y": 540}},
                "snapshot_id": snapshot_id,
                "decision": "click the node",
                "reason": "one node in reach",
                "observe_after_ms": 0,
            },
        },
    )["structuredContent"]
    assert (result["frames_saved"], result["frames_note"]) == (True, None)


# --- criterion 2: a clip around every node_done ------------------------------------------------


def test_node_done_saves_its_frames_and_a_clip_before_and_after(
    rig: WorkbenchRig, tmp_path: Path
) -> None:
    rig.see_game()
    play(rig, 30, value=50)  # gathering; older than the clip reaches back
    play(rig, CLIP_BEFORE_S, value=100)  # the node disappears in here
    view = rig.workbench.get_state()
    assert view.frame is not None
    rig.live = True  # frames keep coming while node_done waits for the "after" part
    receipt = node_done(rig, view.snapshot.snapshot_id, (view.frame.meta.frame_id,))

    assert receipt.frames_saved
    assert receipt.frames_note is None
    assert receipt.clip_dir is not None
    assert receipt.clip_frames_before is not None
    assert receipt.clip_frames_before >= 2 * (CLIP_BEFORE_S - 1)
    assert receipt.clip_frames_after is not None
    assert receipt.clip_frames_after > 0
    clip = Path(receipt.clip_dir)
    index = json.loads((clip / CLIP_INDEX).read_text(encoding="utf-8"))
    offsets = [entry["offset_ms"] for entry in index["frames"]]
    assert min(offsets) >= -CLIP_BEFORE_S * 1000
    assert min(offsets) < -(CLIP_BEFORE_S - 1) * 1000  # reaches back the whole 20 s
    assert 0 < max(offsets) <= CLIP_AFTER_S * 1000
    assert len(offsets) <= RING_SIZE
    for entry in index["frames"]:
        assert (clip / entry["file"]).exists()
    assert frame_path(rig.config.frames_dir, RUN_ID, view.frame.meta.frame_id).exists()
    assert rig.decisions.records[-1].decision_id == receipt.decision_id

    save_log(rig, tmp_path)
    (entry,) = review(tmp_path, datetime.date.today(), datetime.date.today())
    assert entry.complete
    assert (
        review_main(["--from", datetime.date.today().isoformat(), "--data-root", str(tmp_path)])
        == 0
    )


def test_node_done_refuses_frames_that_are_no_longer_kept(rig: WorkbenchRig) -> None:
    rig.see_game()  # frame 0: shown to nobody, so not kept once newer frames arrive
    rig.push()
    snapshot_id = rig.workbench.get_state().snapshot.snapshot_id
    with pytest.raises(DecisionError, match="no longer kept"):
        node_done(rig, snapshot_id, (0,))
    assert rig.decisions.records == []


def test_the_ring_is_bounded_and_keeps_about_two_frames_a_second(rig: WorkbenchRig) -> None:
    ring = RecentFrames()
    rig.see_game()
    for _ in range(10 * RING_SIZE):
        rig.clock.advance(0.1)  # 10 frames a second offered
        rig.push()
        frame = rig.eyes.latest()
        assert frame is not None
        ring.offer(frame)
    kept = ring.since(0)
    assert len(kept) == RING_SIZE
    gaps = [b.ts.monotonic_ns - a.ts.monotonic_ns for a, b in itertools.pairwise(kept)]
    assert min(gaps) >= 450_000_000


def test_node_done_says_so_when_the_clip_has_nothing_after_it(rig: WorkbenchRig) -> None:
    rig.see_game()
    play(rig, 5)
    view = rig.workbench.get_state()
    assert view.frame is not None
    # rig.live stays off: no frame arrives while node_done waits, as when capture stops.
    receipt = node_done(rig, view.snapshot.snapshot_id, (view.frame.meta.frame_id,))
    assert receipt.clip_frames_after == 0
    assert receipt.frames_note is not None
    assert "no frames after" in receipt.frames_note
    assert len(rig.decisions.records) == 1


# --- criterion 4: when frames cannot be written ----------------------------------------------


def block_frames_dir(rig: WorkbenchRig) -> None:
    """A file where the run's directory should be: every write under it fails."""
    rig.config.frames_dir.mkdir(parents=True, exist_ok=True)
    (rig.config.frames_dir / RUN_ID).write_text("in the way")


def test_act_still_runs_when_its_frame_cannot_be_saved(rig: WorkbenchRig) -> None:
    snapshot_id = ready_to_act(rig)
    block_frames_dir(rig)
    result = rig.workbench.act(CLICK, snapshot_id, "click the node", "one node in reach", 0)
    assert result.outcome.value == "executed"
    assert result.frames_saved is False
    assert result.frames_note is not None
    assert "could not be saved" in result.frames_note
    assert rig.input.batches  # the click was sent


def test_an_encoding_error_after_the_input_does_not_turn_act_into_an_error(
    rig: WorkbenchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot_id = ready_to_act(rig)

    def broken(*_: object) -> bytes:
        raise RuntimeError("could not encode a png image")

    monkeypatch.setattr("agl_workbench.evidence.encode", broken)
    result = rig.workbench.act(CLICK, snapshot_id, "click the node", "one node in reach", 0)
    assert result.outcome.value == "executed"
    assert result.frames_saved is False
    assert result.frames_note is not None
    assert "could not encode" in result.frames_note


def test_node_done_is_refused_when_its_evidence_cannot_be_saved(rig: WorkbenchRig) -> None:
    rig.see_game()
    view = rig.workbench.get_state()
    assert view.frame is not None
    block_frames_dir(rig)
    with pytest.raises(DecisionError, match="nothing was recorded"):
        node_done(rig, view.snapshot.snapshot_id, (view.frame.meta.frame_id,))
    assert rig.decisions.records == []


def test_other_decisions_are_recorded_with_a_note_when_frames_cannot_be_saved(
    rig: WorkbenchRig,
) -> None:
    rig.see_game()
    snapshot_id = rig.workbench.get_state().snapshot.snapshot_id
    block_frames_dir(rig)
    receipt = rig.workbench.record_decision(
        DecisionKind.WAIT, snapshot_id, "wait for the bar", "still filling"
    )
    assert receipt.frames_saved is False
    assert receipt.frames_note is not None
    assert len(rig.decisions.records) == 1


def test_review_reports_missing_pictures(rig: WorkbenchRig, tmp_path: Path) -> None:
    rig.see_game()
    view = rig.workbench.get_state()
    assert view.frame is not None
    node_done(rig, view.snapshot.snapshot_id, (view.frame.meta.frame_id,))
    save_log(rig, tmp_path)
    frame_path(rig.config.frames_dir, RUN_ID, view.frame.meta.frame_id).unlink()
    today = datetime.date.today().isoformat()
    assert review_main(["--from", today, "--data-root", str(tmp_path)]) == 1
    assert review_main(["--from", today, "--data-root", str(tmp_path / "nope")]) == 2


# --- criterion 3 and 4: the size limit -------------------------------------------------------


def make_run(root: Path, run_id: str, size: int, *, keep: bool = False) -> None:
    directory = root / run_id / "clips" / "decision-x"
    directory.mkdir(parents=True)
    (directory / "f1.jpg").write_bytes(b"x" * size)
    if keep:
        (root / run_id / KEEP_MARKER).write_text("")


def test_clean_up_deletes_the_oldest_runs_but_spares_kept_and_current_ones(
    tmp_path: Path,
) -> None:
    make_run(tmp_path, "20261201-100000-aaaa", 400, keep=True)
    make_run(tmp_path, "20261202-100000-bbbb", 400)
    make_run(tmp_path, "20261203-100000-cccc", 400)
    make_run(tmp_path, "20261204-100000-dddd", 400)  # the current run
    result = clean_up(tmp_path, "20261204-100000-dddd", limit_bytes=1000)
    assert result.removed == ("20261202-100000-bbbb", "20261203-100000-cccc")
    assert (result.total_bytes, result.left_bytes) == (1600, 800)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "20261201-100000-aaaa",
        "20261204-100000-dddd",
    ]


def test_clean_up_leaves_a_root_under_the_limit_alone(tmp_path: Path) -> None:
    make_run(tmp_path, "20261201-100000-aaaa", 400)
    assert clean_up(tmp_path, "other", limit_bytes=1000).removed == ()
    assert clean_up(tmp_path / "missing", "other").removed == ()


def test_clean_up_reports_when_only_spared_runs_are_left(tmp_path: Path) -> None:
    make_run(tmp_path, "20261201-100000-aaaa", 900, keep=True)
    make_run(tmp_path, "20261202-100000-bbbb", 900)
    result = clean_up(tmp_path, "20261202-100000-bbbb", limit_bytes=1000)
    assert result.removed == ()
    assert result.left_bytes > 1000


# --- Codex review ------------------------------------------------------------------------------


def test_clean_up_never_deletes_directories_that_are_not_runs(tmp_path: Path) -> None:
    make_run(tmp_path, "20261201-100000-aaaa", 400)
    archive = tmp_path / "manual-archive"
    archive.mkdir()
    (archive / "frame.png").write_bytes(b"x" * 900)
    result = clean_up(tmp_path, "20261209-100000-ffff", limit_bytes=1000)
    assert result.removed == ("20261201-100000-aaaa",)
    assert (archive / "frame.png").exists()
    assert result.left_bytes == 900


def test_review_checks_every_clip_file_and_rejects_a_bad_index(
    rig: WorkbenchRig, tmp_path: Path
) -> None:
    rig.see_game()
    play(rig, 3)
    view = rig.workbench.get_state()
    assert view.frame is not None
    rig.live = True
    receipt = node_done(rig, view.snapshot.snapshot_id, (view.frame.meta.frame_id,))
    assert receipt.clip_dir is not None
    save_log(rig, tmp_path)
    today = datetime.date.today().isoformat()
    args = ["--from", today, "--data-root", str(tmp_path)]
    assert review_main(args) == 0
    clip = Path(receipt.clip_dir)
    next(clip.glob("*.jpg")).unlink()
    assert review_main(args) == 1
    (clip / CLIP_INDEX).write_text('{"frames": [{"file": "f1.jpg"}]}', encoding="utf-8")
    assert review_main(args) == 2


def test_a_wait_is_recorded_before_its_pictures_are_saved(rig: WorkbenchRig) -> None:
    rig.see_game()
    snapshot_id = rig.workbench.get_state().snapshot.snapshot_id
    rig.decisions.fail = True
    with pytest.raises(DecisionError, match="decision log"):
        rig.workbench.record_decision(
            DecisionKind.WAIT, snapshot_id, "wait for the bar", "still filling"
        )
    assert not rig.config.frames_dir.exists()  # nothing saved for a decision not recorded


def test_a_sampling_failure_during_node_done_leaves_a_thin_clip_not_an_error(
    rig: WorkbenchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.see_game()
    play(rig, 5)
    view = rig.workbench.get_state()
    assert view.frame is not None

    def broken(*_: object) -> bool:
        raise RuntimeError("could not encode a jpeg image")

    monkeypatch.setattr(RecentFrames, "offer", broken)
    rig.live = True
    receipt = node_done(rig, view.snapshot.snapshot_id, (view.frame.meta.frame_id,))
    assert receipt.clip_frames_after == 0
    assert receipt.frames_note is not None
    assert len(rig.decisions.records) == 1
