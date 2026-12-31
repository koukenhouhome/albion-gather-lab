"""The check of the acceptance demo of self-defence (Issue #141), on logs written by hand."""

import datetime
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from agl_contracts import (
    ActionIntent,
    Actor,
    AuditKind,
    AuditOutcome,
    DecisionKind,
    DecisionRecord,
    FightDecision,
    FrameRef,
    Gauge,
    HudReading,
    InputAudit,
    Issuer,
    KeyHold,
    LayerResult,
    Situation,
    StateSnapshot,
    TargetReading,
    TargetStanding,
    Timestamp,
    dump_record,
)
from agl_io.input import AuditLog
from agl_workbench.decisions import DecisionLog
from agl_workbench.fight_demo import KINDS, WINS, Demo, Outcome, check, main, report
from agl_workbench.fight_shadow import path_for

TODAY = datetime.date.today()
RUN = "20270102-120000-aaaa"
MOA, POACHER, PUMA = ("摩亚鸟", 856), ("偷猎者", 480), ("美洲狮", 685)


@dataclass
class Logs:
    """Writes what the workbench writes, on a clock of its own."""

    root: Path
    run: str = RUN
    now: float = 1000.0
    booted: float = 0.0
    """When this workbench's session began, on the monotonic clock."""
    count: int = 0
    issuer: Issuer = Issuer.AGENT
    frames: list[FrameRef] = field(default_factory=lambda: [FrameRef(frame_id=1)])

    def ts(self) -> Timestamp:
        ns = round(self.now * 1e9)
        return Timestamp(monotonic_ns=ns, session_ns=ns - round(self.booted * 1e9))

    def snapshot(self) -> StateSnapshot:
        names = zip(("window", "client"), ("visible", "in_game"), strict=True)
        return StateSnapshot(
            snapshot_id=f"{self.run}/{self.count}",
            run_id=self.run,
            ts=self.ts(),
            tree_version=1,
            frame=self.frames[0],
            path=tuple(
                LayerResult(layer=layer, matched=(state,), state=state, confidence=1.0)
                for layer, state in names
            ),
            elements=(),
        )

    def lease(self, outcome: AuditOutcome) -> None:
        self.audit(AuditKind.LEASE, outcome, None)

    def audit(self, kind: AuditKind, outcome: AuditOutcome, intent: ActionIntent | None) -> None:
        self.count += 1
        AuditLog(self.root / "audit").append(
            InputAudit(
                audit_id=f"audit-{self.count}",
                ts=self.ts(),
                kind=kind,
                outcome=outcome,
                actor=Actor(self.issuer.value),
                intent=intent,
            )
        )

    def say(
        self,
        reason: str,
        kind: DecisionKind = DecisionKind.WAIT,
        decision: str = "wait",
        intent_id: str | None = None,
    ) -> None:
        self.count += 1
        DecisionLog(self.root / "decisions").append(
            DecisionRecord(
                decision_id=f"decision-{self.count}",
                ts=self.ts(),
                decider=self.issuer,
                kind=kind,
                intent_id=intent_id,
                snapshot=self.snapshot(),
                decision=decision,
                reason=reason,
                frames=tuple(self.frames) if kind is DecisionKind.NODE_DONE else (),
            )
        )

    def act(self, decision: str, outcome: AuditOutcome = AuditOutcome.EXECUTED) -> None:
        intent_id = f"{self.issuer.value}-{self.count}"
        self.say("attack_skill: test", DecisionKind.INPUT, decision, intent_id)
        self.audit(
            AuditKind.ACTION,
            outcome,
            ActionIntent(
                intent_id=intent_id,
                ts=self.ts(),
                issuer=self.issuer,
                based_on=self.frames[0],
                action=KeyHold(scan_code=16, duration_ms=50),
            ),
        )

    def look(self, target: tuple[str | None, int], left: int, own: int = 2300) -> None:
        name, maximum = target

        def gauge(current: int, most: int) -> Gauge:
            return Gauge(current=current, maximum=most, confidence=0.9)

        record = FightDecision(
            run_id=self.run,
            fight=1,
            captured_at=datetime.datetime.now().astimezone(),
            rule="wait_effect",
            key=None,
            reason="wait_effect: test",
            standing=TargetStanding.CONFIRMED,
            target_name=name,
            q_ready=None,
            reading=HudReading(
                ts=self.ts(),
                frame=self.frames[0],
                detector="combat_hud",
                version="1",
                situation=Situation.FIGHTING,
                glow_at=self.ts(),
                hp=gauge(own, 2307),
                mp=gauge(352, 352),
                target=TargetReading(
                    hp=gauge(left, maximum),
                    mp=gauge(1, 1),
                    level=3,
                    level_confidence=1.0,
                ),
            ),
        )
        path = path_for(self.root / "fights", TODAY)
        path.parent.mkdir(exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(dump_record(record) + "\n")

    def begin(
        self, target: tuple[str | None, int] = MOA, *, first: bool = False, after_s: float = 20
    ) -> None:
        self.now += after_s
        self.look(target, target[1])
        self.now += 0.1
        end = "; the agent struck first" if first else ""
        self.say(f"fight_began: own click within 2 s before: no (no click before){end}")

    def win(self, target: tuple[str | None, int] = MOA, left: int = 0) -> None:
        self.now += 1
        self.act("strike back with e")
        self.now += 2
        self.look(target, left, own=2100)
        self.now += 2
        self.say("fight_over: no glow and no target frame for 2.0 s")
        self.now += 0.5
        self.say("resume_gathering: at rest for 3 frames, 0.5 s after the fight")

    def ore(self) -> None:
        self.now += 8
        self.say("node_done: gone", DecisionKind.NODE_DONE, "node done")

    def hand_back(self, reason: str) -> None:
        self.now += 1
        self.lease(AuditOutcome.RELEASED)
        self.say(reason, DecisionKind.HAND_BACK, "hand back to the user")


@pytest.fixture
def logs(tmp_path: Path) -> Logs:
    logs = Logs(tmp_path)
    logs.lease(AuditOutcome.GRANTED)
    return logs


def judged(logs: Logs, *runs: str) -> Demo:
    return check(logs.root, TODAY, TODAY, runs or (RUN,))


def outcomes(logs: Logs) -> list[Outcome]:
    return [fight.outcome for fight in judged(logs).fights]


def test_ten_fights_of_three_kinds_pass(logs: Logs, capsys: pytest.CaptureFixture[str]) -> None:
    for number in range(WINS):
        target = (MOA, POACHER, PUMA)[number % KINDS]
        logs.begin(target, first=number % 2 == 0)
        logs.win(target)
        logs.ore()
    logs.hand_back("time_up: the 30 minutes of this run are over")
    demo = judged(logs)
    assert demo.problems() == []
    assert (len(demo.counted), demo.kinds) == (WINS, ["偷猎者", "摩亚鸟", "美洲狮"])
    asked = ["--from", TODAY.isoformat(), "--run", RUN, "--data-root", str(logs.root)]
    assert main(asked) == 0
    out = capsys.readouterr().out
    assert "| 1 | `20270102-120000-aaaa` 1020 | 摩亚鸟（0） | agent | 2300，2100 |" in out
    assert "| e 1 次 | 0.5 秒 | 8.5 秒 | 成功 |" in out
    assert "数字达到了" in out


def test_too_few_fights_or_kinds_do_not_pass(logs: Logs) -> None:
    for _ in range(WINS):
        logs.begin()
        logs.win()
        logs.ore()
    assert judged(logs).problems() == [f"1 of {KINDS} kinds of creature"]


def test_only_the_first_return_to_gathering_belongs_to_the_fight(logs: Logs) -> None:
    """Later it stops for a creature that is only chosen, or an attack that does not begin."""
    logs.begin()
    logs.win()
    logs.now += 30
    logs.say("resume_gathering: at rest for 3 frames, 0.3 s after the fight")
    logs.ore()
    (fight,) = judged(logs).fights
    assert fight.over is not None
    assert fight.resumed is not None
    assert (fight.resumed.ts.monotonic_ns - fight.over.ts.monotonic_ns) / 1e9 == pytest.approx(0.5)


def test_nine_fights_are_not_ten(logs: Logs) -> None:
    for number in range(WINS - 1):
        target = (MOA, POACHER, PUMA)[number % KINDS]
        logs.begin(target)
        logs.win(target)
        logs.ore()
    assert judged(logs).problems() == [f"{WINS - 1} of {WINS} fights"]


def test_a_node_said_to_be_finished_in_the_fight_does_not_count(logs: Logs) -> None:
    logs.begin()
    logs.ore()
    logs.win()
    assert outcomes(logs) == [Outcome.NO_ORE]


def test_a_node_has_to_be_finished_before_the_next_fight(logs: Logs) -> None:
    logs.begin()
    logs.win()
    logs.begin()
    logs.win()
    logs.ore()
    assert outcomes(logs) == [Outcome.NO_ORE, Outcome.COUNTS]


def test_a_node_after_another_start_does_not_count_for_the_fight_before(logs: Logs) -> None:
    """The agent was stopped, which writes no hand-back, and started again."""
    logs.begin()
    logs.win()
    logs.lease(AuditOutcome.REVOKED)
    logs.now += 30
    logs.lease(AuditOutcome.GRANTED)
    logs.ore()
    assert outcomes(logs) == [Outcome.NO_ORE]


@pytest.mark.parametrize(
    ("reason", "outcome"),
    [
        ("lost_input: the lease was taken away (emergency_stop)", Outcome.CUT_OFF),
        ("lost_input: the lease was taken away (human_input)", Outcome.CUT_OFF),
        ("fight_too_long: the fight has lasted 120.1 s", Outcome.HANDED_BACK),
        ("too_many_fights: 10 fights in this run already", Outcome.HANDED_BACK),
        ("lost_input: the lease was taken away (guard_error)", Outcome.HANDED_BACK),
    ],
)
def test_only_the_user_may_cut_a_fight_short(logs: Logs, reason: str, outcome: Outcome) -> None:
    logs.begin()
    logs.act("strike back with q")
    logs.hand_back(reason)
    demo = judged(logs)
    assert [fight.outcome for fight in demo.fights] == [outcome]
    said = "fight 1: handed back" in demo.problems()
    assert said is (outcome is Outcome.HANDED_BACK)
    assert demo.ends == ((RUN, reason),)


@pytest.mark.parametrize(
    ("reason", "outcome"),
    [
        ("not_settled: the picture did not come to rest", Outcome.HANDED_BACK),
        ("lost_input: the lease was taken away (human_input)", Outcome.NO_ORE),
        ("too_many_fights: 11 fights in this run, more than 10", Outcome.NO_ORE),
    ],
)
def test_it_has_to_go_back_to_gathering(logs: Logs, reason: str, outcome: Outcome) -> None:
    logs.begin()
    logs.act("strike back with q")
    logs.say("fight_over: no glow and no target frame for 2.0 s")
    logs.hand_back(reason)
    assert outcomes(logs) == [outcome]


def test_a_creature_without_a_name_is_no_kind(logs: Logs) -> None:
    for target in (MOA, POACHER, (None, 856)):
        logs.begin(target)
        logs.win(target)
        logs.ore()
    demo = judged(logs)
    assert demo.kinds == ["偷猎者", "摩亚鸟"]
    assert list(demo.fights[2].targets) == ["856 hp"]


def test_a_fight_right_after_another_shows_its_own_creature(logs: Logs) -> None:
    logs.begin()
    logs.now += 1
    logs.act("strike back with e")
    logs.look(MOA, 0)
    logs.now += 0.1
    logs.say("fight_over: no glow and no target frame for 2.0 s")
    logs.say("resume_gathering: at rest")
    logs.begin(PUMA, after_s=0.5)
    logs.win(PUMA)
    logs.ore()
    assert [list(fight.targets) for fight in judged(logs).fights] == [["摩亚鸟"], ["美洲狮"]]


def test_times_of_another_boot_are_kept_apart(logs: Logs) -> None:
    """The next day's workbench: its monotonic times lie within the first one's fight."""
    logs.begin()
    logs.win()
    logs.now += 100
    logs.ore()
    logs.hand_back("time_up: over")
    other = Logs(logs.root, run="20270103-120000-bbbb", now=1040.0, booted=1035.0, count=1000)
    other.issuer = Issuer.CLAUDE
    other.act("click the login button")
    other.issuer = Issuer.AGENT
    other.lease(AuditOutcome.GRANTED)
    other.begin(PUMA)
    other.win(PUMA)
    other.ore()
    demo = judged(logs, RUN, other.run)
    assert [fight.outcome for fight in demo.fights] == [Outcome.COUNTS, Outcome.COUNTS]
    assert demo.claude_inputs == 0


def test_a_fall_is_a_failure(logs: Logs) -> None:
    logs.begin()
    logs.say("knocked_down: 摩亚鸟; 1 fights so far")
    logs.win()
    logs.ore()
    assert outcomes(logs) == [Outcome.KNOCKED_DOWN]


def test_a_fight_without_an_attack_that_went_out_is_a_failure(logs: Logs) -> None:
    logs.begin()
    logs.act("strike back with q", AuditOutcome.REJECTED)
    logs.say("fight_over: no glow and no target frame for 2.0 s")
    logs.say("resume_gathering: at rest")
    logs.ore()
    assert outcomes(logs) == [Outcome.NOT_FOUGHT]


def test_a_death_nobody_saw_is_left_to_the_eye(logs: Logs) -> None:
    logs.begin(POACHER)
    logs.win(POACHER, left=314)
    logs.ore()
    logs.begin()
    logs.win()
    logs.ore()
    text = report(judged(logs))
    assert "偷猎者（314）" in text
    assert "要看录像确认的场次：1\n" in text


@pytest.mark.parametrize("while_at_work", [True, False])
def test_claudes_inputs_count_only_while_the_agent_is_at_work(
    logs: Logs, while_at_work: bool
) -> None:
    logs.begin()
    logs.win()
    if not while_at_work:
        logs.lease(AuditOutcome.REVOKED)
    logs.now += 1
    logs.issuer = Issuer.CLAUDE
    logs.act("click", AuditOutcome.REJECTED)
    logs.issuer = Issuer.AGENT
    logs.now += 1
    if not while_at_work:
        logs.lease(AuditOutcome.GRANTED)
    logs.ore()
    demo = judged(logs)
    assert demo.claude_inputs == while_at_work
    assert any("Claude" in problem for problem in demo.problems()) is while_at_work


def test_an_input_without_its_decision_is_a_problem(logs: Logs) -> None:
    logs.begin()
    logs.say("attack_skill: test", DecisionKind.INPUT, "strike back with q", "agent-lost")
    assert any("do not match" in problem for problem in judged(logs).problems())


def test_several_runs_add_up_and_an_unknown_one_is_refused(
    logs: Logs, capsys: pytest.CaptureFixture[str]
) -> None:
    logs.begin()
    logs.win()
    logs.ore()
    logs.hand_back("time_up: over")
    logs.run, logs.now = "20270102-130000-bbbb", 5000.0
    logs.lease(AuditOutcome.GRANTED)
    logs.begin(PUMA)
    logs.win(PUMA)
    logs.ore()
    demo = judged(logs, RUN, logs.run)
    assert [fight.run_id for fight in demo.fights] == [RUN, logs.run]
    assert [list(fight.targets) for fight in demo.fights] == [["摩亚鸟"], ["美洲狮"]]
    asked = ["--from", TODAY.isoformat(), "--run", "nobody", "--data-root", str(logs.root)]
    assert main(asked) == 2
    assert "nobody" in capsys.readouterr().err
