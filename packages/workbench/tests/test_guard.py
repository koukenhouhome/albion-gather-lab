"""The guard takes Claude's lease back when the game shows a target plate (Issue #56) or the glow of
a fight round the player's portrait (Issue #134)."""

import datetime
from pathlib import Path

import numpy as np
import pytest

from agl_agent.state.combat.testing import SAND, draw_hud
from agl_contracts import (
    ActionSequence,
    AuditKind,
    AuditOutcome,
    InputAudit,
    KeyDown,
    KeyTap,
    KeyUp,
    TimedStep,
)
from agl_io.capture import Pixels
from agl_io.input import AuditLog, LeaseDeniedError, RawKey, Reason
from agl_io.input import controller as controller_module
from agl_io.testing import GEOMETRY
from agl_workbench.decisions import DecisionLog
from agl_workbench.evidence import frame_path
from agl_workbench.hands import hint_for
from agl_workbench.reconcile import reconcile
from agl_workbench.service import GUARD_BLIND_S
from agl_workbench.testing import RUN_ID, WorkbenchRig, ready_to_act

# BGR colours of the game's interface, as in the agent's screen-layer tests.
BEIGE = (170, 205, 230)
GROUND = (60, 110, 170)
BAR_EDGE = (45, 45, 45)
HEALTH_RED = (45, 70, 210)
W = 0x11


def in_game(target: bool = False) -> Pixels:
    """An in-game frame: the name plate, and with `target` the target plate next to it."""
    image = np.zeros((GEOMETRY.height, GEOMETRY.width, 4), dtype=np.uint8)
    image[..., :3] = GROUND
    image[..., 3] = 255
    image[20:40, 90:190, :3] = BEIGE
    if target:
        image[18:44, 335:457, :3] = BEIGE
        image[44, 335:457, :3] = BAR_EDGE
        image[45:57, 335:457, :3] = HEALTH_RED
    return image


def lease_records(rig: WorkbenchRig) -> list[InputAudit]:
    return [r for r in rig.audit.records if r.kind is AuditKind.LEASE]


def actions(rig: WorkbenchRig) -> list[InputAudit]:
    return [r for r in rig.audit.records if r.kind is AuditKind.ACTION]


@pytest.fixture
def held(rig: WorkbenchRig) -> str:
    """Claude holds the lease in the game, which shows no target; returns the snapshot id."""
    snapshot_id = ready_to_act(rig)
    rig.push(pixels=in_game())
    assert rig.workbench.guard_once() is None
    return snapshot_id


# --- criterion 1 and 3: the lease is taken back, idle or mid-sequence --------------------------


def test_a_target_plate_while_idle_revokes_the_lease_and_saves_the_frame(
    rig: WorkbenchRig, held: str
) -> None:
    rig.push(pixels=in_game(target=True))
    frame = rig.eyes.latest()
    assert frame is not None

    assert rig.workbench.guard_once() is Reason.ENGAGED

    assert rig.controller.status().lease_holder is None
    revoked = lease_records(rig)[-1]
    assert (revoked.outcome, revoked.reason) == (AuditOutcome.REVOKED, "engaged")
    assert f"frame {frame.meta.frame_id}" in revoked.detail
    end = rig.workbench.status().input.last_lease_end  # Issue #77: the page says why
    assert end is not None
    assert (end.reason, end.frame_id) == ("engaged", frame.meta.frame_id)
    rig.workbench.wait_for_evidence()  # saved off the guard's path
    assert frame_path(rig.config.frames_dir, RUN_ID, frame.meta.frame_id).is_file()


def test_a_target_plate_mid_sequence_aborts_it_and_releases_the_held_key(
    rig: WorkbenchRig, held: str
) -> None:
    sequence = ActionSequence(
        steps=(
            TimedStep(at_ms=0, action=KeyDown(scan_code=W)),
            TimedStep(at_ms=2_000, action=KeyUp(scan_code=W)),
            TimedStep(at_ms=2_100, action=KeyTap(scan_code=W)),
        )
    )
    revoked_at: list[int] = []

    def attacked() -> None:
        rig.push(pixels=in_game(target=True))
        rig.workbench.guard_once()
        revoked_at.append(rig.clock.now_ns())

    rig.clock.call_at(0.5, attacked)
    result = rig.workbench.act(sequence, held, "walk", "walk to the node", 0)

    assert (result.outcome.value, result.reason) == ("aborted", "engaged")
    assert result.hint == hint_for("engaged")
    assert result.steps_done == 1
    # The held key went up when the lease was revoked, within the same guard round.
    released = [r for r in rig.audit.records if r.kind is AuditKind.RELEASE]
    assert released[-1].reason == "engaged"
    assert rig.input.sent_ns[-1] == revoked_at[0]
    assert rig.input.events[-1] == RawKey(W, False, False)
    assert rig.controller.status().held_keys == 0


# --- a fight without a target plate (Issue #134, criterion 6) ----------------------------------


def test_the_glow_without_a_target_plate_revokes_the_lease(rig: WorkbenchRig, held: str) -> None:
    rig.push(pixels=draw_hud(glow=True))
    frame = rig.eyes.latest()
    assert frame is not None

    assert rig.workbench.guard_once() is Reason.ENGAGED

    assert rig.controller.status().lease_holder is None
    revoked = lease_records(rig)[-1]
    assert (revoked.outcome, revoked.reason) == (AuditOutcome.REVOKED, "engaged")
    assert f"fight in frame {frame.meta.frame_id} (run {RUN_ID})" in revoked.detail
    rig.workbench.wait_for_evidence()
    assert frame_path(rig.config.frames_dir, RUN_ID, frame.meta.frame_id).is_file()


def test_the_glow_mid_sequence_aborts_it_and_releases_the_held_key(
    rig: WorkbenchRig, held: str
) -> None:
    sequence = ActionSequence(
        steps=(
            TimedStep(at_ms=0, action=KeyDown(scan_code=W)),
            TimedStep(at_ms=2_000, action=KeyUp(scan_code=W)),
        )
    )

    def attacked() -> None:
        rig.push(pixels=draw_hud(glow=True))
        rig.workbench.guard_once()

    rig.clock.call_at(0.5, attacked)
    result = rig.workbench.act(sequence, held, "walk", "walk to the node", 0)

    assert (result.outcome.value, result.reason) == ("aborted", "engaged")
    assert rig.input.events[-1] == RawKey(W, False, False)
    assert rig.controller.status().held_keys == 0


def test_a_new_lease_is_refused_while_the_glow_is_up(rig: WorkbenchRig, held: str) -> None:
    rig.push(pixels=draw_hud(glow=True))
    rig.workbench.guard_once()

    with pytest.raises(LeaseDeniedError) as denied:
        rig.workbench.acquire_input()

    assert denied.value.reason is Reason.ENGAGED
    assert rig.controller.status().lease_holder is None


@pytest.mark.parametrize(
    "image",
    [draw_hud(), draw_hud(red=True), draw_hud(portrait=False, ground=SAND)],
    ids=["quiet", "red-portrait-alone", "sand-before-the-portrait-is-drawn"],
)
def test_no_glow_leaves_the_lease_alone(rig: WorkbenchRig, held: str, image: Pixels) -> None:
    rig.push(pixels=image)
    assert rig.workbench.guard_once() is None
    assert rig.controller.status().lease_holder is not None


def test_the_guard_does_not_need_the_fast_look(
    rig: WorkbenchRig, held: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It judges its own frame: a fast look that fails or never ran takes nothing from it."""

    def broken() -> object:
        raise RuntimeError("the fast look is broken")

    for name in ("look_once", "reading", "view"):
        monkeypatch.setattr(rig.workbench.combat, name, broken)
    rig.push(pixels=draw_hud(glow=True))
    assert rig.workbench.guard_once() is Reason.ENGAGED


def test_without_a_lease_the_guard_does_nothing(rig: WorkbenchRig) -> None:
    ready_to_act(rig)
    rig.workbench.release_input()
    before = len(rig.audit.records)
    rig.push(pixels=in_game(target=True))

    assert rig.workbench.guard_once() is None
    assert len(rig.audit.records) == before
    assert not list(rig.config.frames_dir.glob("**/*.png"))


def test_a_frame_without_a_target_leaves_the_lease_alone(rig: WorkbenchRig, held: str) -> None:
    rig.push(pixels=in_game())
    assert rig.workbench.guard_once() is None
    assert rig.controller.status().lease_holder is not None


def test_each_frame_is_judged_once(
    rig: WorkbenchRig, held: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    probe = rig.eyes.probe

    def counted() -> object:
        calls.append(1)
        return probe()

    monkeypatch.setattr(rig.eyes, "probe", counted)
    rig.push(pixels=in_game())
    rig.workbench.guard_once()
    rig.workbench.guard_once()
    assert len(calls) == 1


# --- criterion 2: Claude is told why, and the logs still reconcile -----------------------------


def test_the_next_call_is_refused_with_engaged_and_a_hand_back_hint(
    rig: WorkbenchRig, held: str, tmp_path: Path
) -> None:
    rig.push(pixels=in_game(target=True))
    rig.workbench.guard_once()

    result = rig.workbench.act(KeyTap(scan_code=W), held, "tap", "test", 0)

    assert (result.outcome.value, result.reason) == ("rejected", "engaged")
    assert result.hint is not None
    assert "hand_back" in result.hint
    assert not rig.input.batches

    audit, decisions = AuditLog(tmp_path / "audit"), DecisionLog(tmp_path / "decisions")
    for record in rig.audit.records:
        audit.append(record)
    for decision in rig.decisions.records:
        decisions.append(decision)
    today = datetime.date.today()
    assert reconcile(tmp_path, today, today).clean


def test_a_new_lease_while_the_target_is_up_is_refused_at_once(
    rig: WorkbenchRig, held: str
) -> None:
    """Codex review: a lease taken again must not carry input until the next guard round."""
    rig.push(pixels=in_game(target=True))
    rig.workbench.guard_once()
    rig.workbench.release_input()

    with pytest.raises(LeaseDeniedError) as denied:
        rig.workbench.acquire_input()

    assert denied.value.reason is Reason.ENGAGED
    assert rig.controller.status().lease_holder is None
    result = rig.workbench.act(KeyTap(scan_code=W), held, "tap", "test", 0)
    assert (result.outcome.value, result.reason) == ("rejected", "engaged")
    assert not rig.input.batches


def test_a_new_lease_is_granted_once_the_target_is_gone(rig: WorkbenchRig, held: str) -> None:
    rig.push(pixels=in_game(target=True))
    rig.workbench.guard_once()
    rig.push(pixels=in_game())

    rig.workbench.acquire_input()

    assert rig.controller.status().lease_holder is not None


def test_a_saving_failure_is_printed_and_the_revocation_stands(
    rig: WorkbenchRig,
    held: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def full(frame: object) -> Path:
        raise OSError("disk full")

    store = rig.workbench._store  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(store, "save_frame", full)
    rig.push(pixels=in_game(target=True))

    assert rig.workbench.guard_once() is Reason.ENGAGED
    rig.workbench.wait_for_evidence()

    assert rig.controller.status().lease_holder is None
    assert "was not saved" in capsys.readouterr().err


# --- the guard fails closed ------------------------------------------------------------------


def test_no_fresh_frame_revokes_the_lease(rig: WorkbenchRig, held: str) -> None:
    rig.clock.advance(GUARD_BLIND_S + 0.1)

    assert rig.workbench.guard_once() is Reason.GUARD_BLIND
    assert lease_records(rig)[-1].reason == "guard_blind"
    assert rig.controller.status().lease_holder is None


def test_a_failing_check_revokes_the_lease_and_the_guard_keeps_going(
    rig: WorkbenchRig, held: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken() -> object:
        raise RuntimeError("probe failed")

    monkeypatch.setattr(rig.eyes, "probe", broken)
    rig.push(pixels=in_game())

    assert rig.workbench.guard_once() is Reason.GUARD_ERROR
    revoked = lease_records(rig)[-1]
    assert revoked.reason == "guard_error"
    assert "probe failed" in revoked.detail
    assert rig.workbench.guard_once() is None  # no lease any more; still no exception


def test_a_failing_window_probe_still_releases_a_held_key(
    rig: WorkbenchRig, held: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex review: the controller's own checks fail too; revoking must not depend on them."""
    result = rig.workbench.act(KeyDown(scan_code=W), held, "hold w", "walk", 0)
    assert result.outcome.value == "executed"
    assert rig.controller.status().held_keys == 1

    def broken(*args: object) -> object:
        raise OSError("snapshot failed")

    monkeypatch.setattr(controller_module, "describe_window", broken)
    monkeypatch.setattr(controller_module, "probe_game", broken)
    monkeypatch.setattr(rig.eyes, "probe", broken)
    rig.push(pixels=in_game())

    assert rig.workbench.guard_once() is Reason.GUARD_ERROR
    assert rig.input.events[-1] == RawKey(W, False, False)


def test_an_old_lease_cannot_end_a_newer_one(rig: WorkbenchRig, held: str) -> None:
    old = rig.workbench._lease  # pyright: ignore[reportPrivateUsage]
    assert old is not None
    rig.workbench.acquire_input()  # replaces the lease

    assert not rig.controller.revoke_lease(reason=Reason.ENGAGED, lease=old)
    assert rig.controller.status().lease_holder is not None


def test_the_guard_thread_starts_and_stops_with_the_workbench(tmp_path: Path) -> None:
    rig = WorkbenchRig(tmp_path)
    rig.workbench._background = True  # pyright: ignore[reportPrivateUsage]
    rig.workbench.start()
    try:
        guard = rig.workbench._guard  # pyright: ignore[reportPrivateUsage]
        assert guard is not None
        assert guard.is_alive()
    finally:
        rig.workbench.close()
    assert not guard.is_alive()
