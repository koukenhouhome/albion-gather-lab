"""The counterattack rules in shadow mode: they write down and never send (Issue #139)."""

import datetime
import threading
from pathlib import Path

import pytest

from agl_agent.policy import FightMode, FightRule, TargetCheck, TargetVerdict
from agl_agent.state.combat.testing import Skills, draw_hud
from agl_contracts import (
    AuditKind,
    FightAct,
    FightActKind,
    FightDecision,
    FightKey,
    HudReading,
    TargetStanding,
    read_jsonl,
)
from agl_io.capture import Frame, Pixels
from agl_workbench.evidence import frame_path
from agl_workbench.fight_shadow import (
    QUEUE_LENGTH,
    FightLog,
    FightRecord,
    FightShadow,
    path_for,
)
from agl_workbench.live import LiveMonitor
from agl_workbench.reconcile import reconcile
from agl_workbench.service import Workbench
from agl_workbench.testing import RUN_ID, WorkbenchRig, ready_to_act

LOOK_S = 0.05
SCAVENGER = TargetVerdict(TargetStanding.CONFIRMED, "瘦削的拾荒者")
NOW = datetime.datetime(2026, 12, 25, 20, 0, tzinfo=datetime.UTC)


def known(_frame: Frame | None, _reading: HudReading) -> TargetVerdict:
    return SCAVENGER


def answer(monkeypatch: pytest.MonkeyPatch, target: TargetCheck) -> None:
    """Replace the archive's and the map's answers in every workbench made after this."""

    def verdict(_: Workbench, frame: Frame | None, reading: HudReading) -> TargetVerdict:
        return target(frame, reading)

    def allowed(_: Workbench) -> bool:
        return True

    monkeypatch.setattr(Workbench, "target_verdict", verdict)
    monkeypatch.setattr(Workbench, "map_known", allowed)


@pytest.fixture
def answered(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> WorkbenchRig:
    """A workbench whose shadow mode knows the target and knows the map: the rules want to
    attack with everything they have."""
    answer(monkeypatch, known)
    return WorkbenchRig(tmp_path)


def look(rig: WorkbenchRig, pixels: Pixels, times: int = 1) -> None:
    for _ in range(times):
        rig.clock.advance(LOOK_S)
        rig.push(pixels=pixels)
        assert rig.workbench.combat.look_once() is not None


def fight(rig: WorkbenchRig) -> None:
    """Quiet, attacked, the player strikes twice and uses a skill, the monster dies."""
    look(rig, draw_hud(skills=Skills.READY), 60)
    look(rig, draw_hud(glow=True, target_hp="171/171", skills=Skills.READY), 10)
    look(rig, draw_hud(hp="2278/2307", glow=True, target_hp="95/171", skills=Skills.READY), 20)
    look(
        rig,
        draw_hud(
            hp="2278/2307", mp="339/352", glow=True, target_hp="95/171", skills=Skills.COOLING
        ),
        20,
    )
    look(rig, draw_hud(hp="2278/2307", mp="339/352", skills=Skills.COOLING), 45)


def written(rig: WorkbenchRig) -> list[FightRecord]:
    files = sorted(rig.config.fights_dir.glob("*.jsonl"))
    records = [record for file in files for record in read_jsonl(file)]
    return [record for record in records if isinstance(record, FightDecision | FightAct)]


# --- criterion 2: nothing is sent ----------------------------------------------------------------


def test_rules_that_want_to_attack_send_nothing(answered: WorkbenchRig) -> None:
    rig = answered
    ready_to_act(rig)  # the stop is off and the game in front: input would go out if it were sent
    rig.workbench.release_input()
    audited, sent = len(rig.audit.records), len(rig.input.batches)
    fight(rig)
    keys = [r.key for r in written(rig) if isinstance(r, FightDecision) and r.key is not None]
    assert FightKey.SKILL_Q in keys  # the icons are drawn, and learned before the fight
    assert len(rig.input.batches) == sent
    assert len(rig.audit.records) == audited  # no lease asked for, no request made, none refused
    assert rig.controller.status().lease_holder is None
    assert rig.workbench.agent.status() is None
    assert rig.decisions.records == []


def test_it_runs_on_through_the_emergency_stop_and_leaves_it_alone(answered: WorkbenchRig) -> None:
    answered.workbench.start()
    answered.see_game()
    fight(answered)
    assert written(answered)
    assert answered.workbench.status().input.emergency_stopped
    assert not any(r.kind is AuditKind.ACTION for r in answered.audit.records)


def test_the_records_stay_out_of_the_decision_log(answered: WorkbenchRig, tmp_path: Path) -> None:
    answered.see_game()
    fight(answered)
    assert written(answered)
    assert not answered.config.decisions_dir.exists()
    today = datetime.date.today()
    result = reconcile(tmp_path, today, today, decider=None)
    assert result.clean
    assert result.matched == result.other_decisions == 0


# --- what it writes down -------------------------------------------------------------------------


def test_the_rules_and_the_player_side_by_side(answered: WorkbenchRig) -> None:
    answered.see_game()
    fight(answered)
    records = written(answered)
    decisions = [r for r in records if isinstance(r, FightDecision)]
    acts = [r for r in records if isinstance(r, FightAct)]
    assert [(act.kind, act.amount) for act in acts] == [
        (FightActKind.TARGET_HURT, 76),
        (FightActKind.SKILL, 13),
    ]
    assert decisions[0].rule == FightRule.FIGHT_START
    assert decisions[-1].rule == FightRule.FIGHT_OVER
    assert {r.fight for r in records} == {1}
    assert {r.run_id for r in records} == {RUN_ID}
    attack = next(d for d in decisions if d.key is FightKey.SPACE)
    assert attack.reason.startswith("attack_basic: ")
    assert (attack.target_name, attack.standing) == ("瘦削的拾荒者", TargetStanding.CONFIRMED)
    assert attack.q_ready is True
    assert attack.reading.hp is not None
    assert attack.reading.hp.current == 2307


def test_until_somebody_answers_no_attack_is_even_planned(rig: WorkbenchRig) -> None:
    """The workbench as it is now: no archive (#127), no map (#92)."""
    rig.see_game()
    fight(rig)
    decisions = [r for r in written(rig) if isinstance(r, FightDecision)]
    assert [d.rule for d in decisions] == [FightRule.FIGHT_MAP_NOT_ALLOWED, FightRule.FIGHT_OVER]
    assert decisions[0].stops
    assert len([r for r in written(rig) if isinstance(r, FightAct)]) == 2  # the player's stay


def test_the_frame_a_fight_starts_on_is_kept(answered: WorkbenchRig) -> None:
    answered.see_game()
    fight(answered)
    answered.workbench.wait_for_evidence()
    start = written(answered)[0]
    frame = start.reading.frame.frame_id
    assert frame_path(answered.config.frames_dir, RUN_ID, frame).is_file()


def test_the_page_says_what_it_would_do_and_that_it_does_not(answered: WorkbenchRig) -> None:
    answered.see_game()
    live = LiveMonitor(answered.workbench)
    lines = {line.name: line.text for line in live.view().combat}
    assert lines["反击影子"] == "只记录，不按键。现在没有战斗，已记 0 场"
    look(answered, draw_hud(skills=Skills.READY), 60)
    look(answered, draw_hud(glow=True, target_hp="171/171", skills=Skills.READY), 6)
    lines = {line.name: line.text for line in live.view().combat}
    assert lines["反击影子"] == "只记录，不按键。战斗中，会还手，已记 1 场"
    assert "attack" in lines["最近的打算"] or "wait_effect" in lines["最近的打算"]


# --- when something goes wrong -------------------------------------------------------------------


def test_a_failing_answer_shows_and_the_fast_look_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(_frame: Frame | None, _reading: HudReading) -> TargetVerdict:
        raise RuntimeError("the archive is gone")

    answer(monkeypatch, broken)
    rig = WorkbenchRig(tmp_path)
    rig.see_game()
    fight(rig)
    look(rig, draw_hud(glow=True, target_hp="171/171"), 5)
    assert rig.workbench.combat.view().problem is None
    assert rig.workbench.fight_shadow.view().problem == "RuntimeError: the archive is gone"
    assert not [r for r in written(rig) if isinstance(r, FightDecision) and r.key is not None]
    assert "the archive is gone" in capsys.readouterr().err


@pytest.fixture
def record(answered: WorkbenchRig) -> FightRecord:
    answered.see_game()
    fight(answered)
    return written(answered)[0]


def test_a_cut_off_file_is_reported_and_left_alone(
    record: FightRecord, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    directory = tmp_path / "other"
    directory.mkdir()
    file = path_for(directory, record.captured_at.astimezone().date())
    file.write_text('{"record_type": "fig', encoding="utf-8")
    log = FightLog(directory, background=False)
    log.append([record])
    log.append([record])
    assert log.problem is not None
    assert "incomplete line" in log.problem
    assert file.read_text(encoding="utf-8") == '{"record_type": "fig'
    assert capsys.readouterr().err.count("not written") == 1


def test_the_writer_keeps_the_order_and_finishes_on_close(
    record: FightRecord, tmp_path: Path
) -> None:
    log = FightLog(tmp_path / "other")
    many = [record.model_copy(update={"fight": number}) for number in range(1, 51)]
    for one in many:
        log.append([one])
    log.close()
    assert not any(thread.name == "agl-fight-log" for thread in threading.enumerate())
    (file,) = (tmp_path / "other").glob("*.jsonl")
    assert read_jsonl(file) == many


def test_a_busy_disk_never_holds_up_the_look(
    record: FightRecord, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()

    def slow(self: FightLog, records: tuple[FightRecord, ...]) -> None:
        release.wait(5)

    monkeypatch.setattr(FightLog, "_write", slow)
    log = FightLog(tmp_path / "other")
    for _ in range(500):
        log.append([record])
    assert log.problem is not None
    assert "the queue was full" in log.problem
    release.set()
    log.close()


def test_dropped_records_stay_on_the_page_after_the_disk_recovers(
    record: FightRecord, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()
    write = FightLog._write  # pyright: ignore[reportPrivateUsage]

    def slow(self: FightLog, records: tuple[FightRecord, ...]) -> None:
        release.wait(5)
        write(self, records)

    monkeypatch.setattr(FightLog, "_write", slow)
    log = FightLog(tmp_path / "other")
    for _ in range(QUEUE_LENGTH + 10):
        log.append([record])
    release.set()
    log.close()
    (file,) = (tmp_path / "other").glob("*.jsonl")
    lost = QUEUE_LENGTH + 10 - len(read_jsonl(file))
    assert lost in (9, 10)  # the writer may have taken one off the queue already
    assert log.problem == f"the queue was full: {lost} records were dropped in this run"


def test_a_new_shadow_is_idle() -> None:
    view = FightShadow("run").view()
    assert (view.mode, view.fights, view.last, view.problem) == (FightMode.IDLE, 0, None, None)


def test_where_no_player_can_be_attacked_the_target_must_still_be_confirmed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The report counts attacks on others as wrong; the user's word only allows W (Issue #231)."""
    answer(monkeypatch, lambda _, __: TargetVerdict(TargetStanding.CANDIDATE, "somebody"))

    def nobody(_: Workbench) -> bool:
        return True

    monkeypatch.setattr(Workbench, "no_players", nobody)
    rig = WorkbenchRig(tmp_path)
    rig.see_game()
    fight(rig)
    decisions = [r for r in written(rig) if isinstance(r, FightDecision)]
    assert decisions
    assert all(decision.key is None for decision in decisions)
