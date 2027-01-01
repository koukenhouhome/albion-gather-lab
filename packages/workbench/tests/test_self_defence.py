"""Self-defence in the workbench (Issue #140): the lock, the guard's own watch, keys and logs.

`shut` locks it for one test, `released` opens it whatever the source says; everything runs on the
rig's fakes, so no key ever reaches Windows.
"""

import datetime
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agl_agent.policy import Click, Clicked, DefenceRule, FightRule, Look, TargetVerdict
from agl_agent.policy.pointer import Under, pointer_over
from agl_agent.state.chat import ChatLine
from agl_agent.state.combat import CombatWatcher
from agl_agent.state.combat.testing import Skills, draw_hud
from agl_contracts import (
    Actor,
    AuditKind,
    AuditOutcome,
    ClientPoint,
    DecisionKind,
    DecisionRecord,
    FightKey,
    HudReading,
    InputAudit,
    Issuer,
    KeyHold,
    MouseButton,
    ScreenPoint,
    TargetStanding,
)
from agl_io.capture import Frame, Pixels
from agl_io.input import (
    AuditLog,
    InputSendError,
    Lease,
    LeaseDeniedError,
    RawButton,
    RawInput,
    RawKey,
    RawMove,
    Reason,
)
from agl_io.testing import GEOMETRY, make_frame
from agl_workbench import agent_task, self_defence
from agl_workbench.agent_host import AgentLostInput, AgentOutcome, AgentPort
from agl_workbench.agent_task import KEY_MS, RuleAgentTask, WorkbenchIO
from agl_workbench.authorisation import MAX_FALLS, Standing
from agl_workbench.decisions import DecisionLog
from agl_workbench.keys import key_named
from agl_workbench.reconcile import reconcile
from agl_workbench.self_defence import (
    GUARD_FRESH_S,
    KEY_FRAME_AGE_S,
    MAX_FIGHT_S,
    NOT_AUTHORISED,
    NOT_RELEASED,
    OVER_S,
    FightGuard,
    SelfDefenceRefusedError,
)
from agl_workbench.testing import BASE_URL, WorkbenchRig, call_mcp

WAIT_S = 10.0
STEP_S = 0.2
FULL = "2307/2307"
SHORT_S = 30.0
"""The longest fight in the tests that play one out; every frame of it is drawn and judged."""


@pytest.fixture
def released(monkeypatch: pytest.MonkeyPatch) -> None:
    """Not locked, for this test only, and make the longest fight shorter."""
    monkeypatch.setattr(self_defence, "RELEASED", True)
    monkeypatch.setattr(self_defence, "MAX_FIGHT_S", SHORT_S)


@pytest.fixture
def shut(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lock it, for this test only."""
    monkeypatch.setattr(self_defence, "RELEASED", False)


def stand(rig: WorkbenchRig, monkeypatch: pytest.MonkeyPatch, standing: Standing) -> None:
    """How the user's authorisation stands from now on, whatever the picture shows."""

    def answer(_here: str | None) -> Standing:
        return standing

    monkeypatch.setattr(rig.workbench.authorisations, "standing", answer)


@pytest.fixture
def ready(rig: WorkbenchRig, monkeypatch: pytest.MonkeyPatch) -> Iterator[WorkbenchRig]:
    """In game, authorised to fight, with a known creature, the stop cleared, quiet enough.

    Ask for `client` first where the service is needed: its lifespan starts the workbench."""
    own = rig.monitor.listener is None
    if own:
        rig.workbench.start()
    stand(rig, monkeypatch, Standing.ALLOWED)
    known = TargetVerdict(TargetStanding.CONFIRMED, "偷猎者")

    def verdict(_frame: Frame | None, _reading: HudReading) -> TargetVerdict:
        return known

    monkeypatch.setattr(rig.workbench, "target_verdict", verdict)
    rig.see_game()
    rig.monitor.press_hotkey()
    rig.clock.advance(3)
    rig.push(pixels=draw_hud(skills=Skills.READY))
    yield rig
    if own:
        rig.workbench.close()


def yes(_look: Look) -> str | None:
    return None


def fighting(hp: str = FULL, target_hp: str | None = "171/171") -> Pixels:
    return draw_hud(hp=hp, glow=True, target_hp=target_hp, skills=Skills.READY)


def show(rig: WorkbenchRig, pixels: Pixels, seconds: float) -> Reason | None:
    """Show a picture for this long; what the guard did, checking every frame."""
    for _ in range(round(seconds / STEP_S)):
        rig.clock.advance(STEP_S)
        rig.push(pixels=pixels)
        lease = rig.workbench.agent.lease()
        if lease is not None and rig.controller.holds_lease(lease):
            rig.controller.renew_lease(lease)  # as the running agent does
        if (reason := rig.workbench.guard_round()) is not None:
            return reason
    return None


def agent_lease(rig: WorkbenchRig, *, defended: bool) -> tuple[AgentPort, Lease]:
    """A lease of the agent's that the guard watches, without a task behind it."""
    port = AgentPort(rig.controller)
    port.take_input()
    lease = port.lease
    assert lease is not None
    if defended:
        rig.workbench.defend_lease(lease)
    rig.workbench.agent.lease = lambda: lease
    return port, lease


def last_end(rig: WorkbenchRig) -> str:
    end = rig.controller.status().last_lease_end
    assert end is not None
    return end.detail


# --- criterion 3: off, and what keeps it shut -----------------------------------------------------


def test_it_ships_released_by_the_user() -> None:
    """Changing this is a commit of its own, with the user's consent (2026-12-31, #140)."""
    assert self_defence.RELEASED is True
    assert self_defence.locked() is None


def test_as_it_ships_a_run_does_not_fight_unless_asked_and_authorised(
    ready: WorkbenchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.undo()  # nobody has authorised anything
    with pytest.raises(SelfDefenceRefusedError) as refused:
        ready.workbench.start_agent(self_defence=True)
    assert str(refused.value) == NOT_AUTHORISED
    ready.workbench.start_agent()
    status = ready.workbench.agent_status()
    assert (status.self_defence, status.self_defence_locked) == (False, None)


@pytest.mark.usefixtures("shut")
def test_locked_asking_for_it_is_refused_with_the_reason(ready: WorkbenchRig) -> None:
    with pytest.raises(SelfDefenceRefusedError, match="locked in the source"):
        ready.workbench.start_agent(self_defence=True)
    assert ready.workbench.agent.status() is None
    assert ready.controller.status().lease_holder is None
    assert ready.workbench.agent_status().self_defence_locked == NOT_RELEASED


@pytest.mark.usefixtures("shut")
def test_no_environment_variable_or_setting_opens_it(
    ready: WorkbenchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("RELEASED", "SELF_DEFENCE", "AGL_SELF_DEFENCE", "AGL_RELEASED"):
        monkeypatch.setenv(name, "1")
    with pytest.raises(SelfDefenceRefusedError):
        ready.workbench.start_agent(self_defence=True)


@pytest.mark.usefixtures("shut")
def test_while_locked_a_press_and_a_defended_lease_are_refused_too(ready: WorkbenchRig) -> None:
    """The second lock: a task put together around `start_agent` still cannot press a key."""
    port, lease = agent_lease(ready, defended=False)
    with pytest.raises(SelfDefenceRefusedError):
        ready.workbench.defend_lease(lease)
    io = WorkbenchIO(ready.workbench, port, self_defence=True)
    look = io.look()
    with pytest.raises(SelfDefenceRefusedError):
        io.press(look, FightKey.SPACE, "strike", "attack_basic: test", "it hurts", yes)
    assert ready.input.events == []
    assert ready.decisions.records == []


@pytest.mark.parametrize("standing", [Standing.SUSPENDED, Standing.NONE])
@pytest.mark.usefixtures("released")
def test_released_it_still_needs_the_users_authorisation(
    ready: WorkbenchRig, monkeypatch: pytest.MonkeyPatch, standing: Standing
) -> None:
    stand(ready, monkeypatch, standing)
    with pytest.raises(SelfDefenceRefusedError) as refused:
        ready.workbench.start_agent(self_defence=True)
    assert str(refused.value) == NOT_AUTHORISED
    assert ready.workbench.agent.status() is None


@pytest.mark.usefixtures("released")
def test_a_run_started_without_it_cannot_press(ready: WorkbenchRig) -> None:
    port, _ = agent_lease(ready, defended=False)
    io = WorkbenchIO(ready.workbench, port)
    with pytest.raises(SelfDefenceRefusedError, match="without self-defence"):
        io.press(io.look(), FightKey.SPACE, "strike", "attack_basic: test", "it hurts", yes)


@pytest.mark.usefixtures("shut")
def test_the_mcp_tool_and_the_page_say_why(client: TestClient, ready: WorkbenchRig) -> None:
    asked = {"name": "start_agent", "arguments": {"self_defence": True}}
    refused = call_mcp(client, "tools/call", asked)
    assert refused["isError"]
    assert "locked in the source" in refused["content"][0]["text"]

    home = client.get("/").text
    assert "自卫反击在代码里锁着" in home
    box = home.split('id="self-defence"')[1].split("/>")[0]
    assert "checked" not in box
    token = home.split('"X-AGL-CSRF": "')[1].split('"')[0]
    answer = client.post(
        "/agent/start",
        data={"self_defence": "on"},
        headers={"origin": BASE_URL, "x-agl-csrf": token, "hx-request": "true"},
    )
    assert answer.status_code == 409
    assert "自卫反击在代码里锁着" in answer.text
    assert ready.workbench.agent.status() is None


# --- criterion 2: the guard's table --------------------------------------------------------------


def test_claude_loses_the_lease_to_a_target_or_a_fight_whatever_is_released(
    ready: WorkbenchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    for unlocked in (False, True):
        monkeypatch.setattr(self_defence, "RELEASED", unlocked)
        for picture in (draw_hud(target_hp="171/171"), fighting(), fighting(target_hp=None)):
            ready.clock.advance(STEP_S)
            ready.push(pixels=draw_hud())
            ready.workbench.acquire_input()
            assert show(ready, picture, STEP_S) is Reason.ENGAGED
            with pytest.raises(LeaseDeniedError):
                ready.workbench.acquire_input()


@pytest.mark.usefixtures("released")
def test_the_agent_without_self_defence_loses_it_as_before(ready: WorkbenchRig) -> None:
    agent_lease(ready, defended=False)
    assert show(ready, draw_hud(target_hp="171/171"), STEP_S) is Reason.ENGAGED


@pytest.mark.usefixtures("released")
def test_with_self_defence_a_target_and_a_fight_are_left_to_the_agent(ready: WorkbenchRig) -> None:
    _, lease = agent_lease(ready, defended=True)
    assert show(ready, draw_hud(), 1) is None
    assert show(ready, draw_hud(target_hp="171/171"), 1) is None
    assert show(ready, fighting(), 10) is None
    assert ready.controller.holds_lease(lease)


@pytest.mark.usefixtures("released")
def test_the_guard_ends_a_fight_that_is_too_long_whatever_the_target(ready: WorkbenchRig) -> None:
    assert MAX_FIGHT_S == 125  # as it ships: 5 s more than the agent takes
    agent_lease(ready, defended=True)
    assert show(ready, draw_hud(), 1) is None
    assert show(ready, fighting(), SHORT_S / 2) is None
    assert show(ready, fighting(target_hp="71/71"), SHORT_S / 2) is None
    assert show(ready, fighting(target_hp="71/71"), 1) is Reason.ENGAGED
    assert "the fight has lasted" in last_end(ready)


@pytest.mark.usefixtures("released")
@pytest.mark.parametrize("end", ["time", "withdrawn", "map"])
def test_only_a_time_that_is_up_lets_the_fight_going_on_end(
    ready: WorkbenchRig, monkeypatch: pytest.MonkeyPatch, end: str
) -> None:
    """Issue #212: to stop is to stand there and be hit. A fight after that is none of it."""
    monkeypatch.undo()
    monkeypatch.setattr(self_defence, "RELEASED", True)
    here = ["Prospector's Hope"]
    monkeypatch.setattr(ready.workbench, "_zone_name", lambda: here[0])
    ready.workbench.authorise_fighting(here[0], 1, "web")

    def read(seconds: float, pixels: Pixels) -> Reason | None:
        for _ in range(round(seconds)):
            ready.workbench.authorisations.watch(here[0])
            if (reason := show(ready, pixels, 1)) is not None:
                return reason
        return None

    for _ in range(100):  # 50 s; the picture does not matter
        ready.clock.advance(0.5)
        ready.workbench.authorisations.watch(here[0])
    agent_lease(ready, defended=True)
    assert read(5, fighting()) is None
    assert ready.workbench.may_fight_on()
    if end == "withdrawn":
        ready.workbench.withdraw_authorisation()
    elif end == "map":
        here[0] = "Steppe Cross"
    else:
        assert read(15, fighting()) is None  # past the minute
        assert not ready.workbench.map_allowed()
        assert ready.workbench.may_fight_on()
        assert ready.workbench.authorisation_status().end == "time_up"
        assert show(ready, draw_hud(), 1) is None  # not over yet
        assert show(ready, draw_hud(), OVER_S + 1) is Reason.ENGAGED
        assert not ready.workbench.may_fight_on()
        assert "authorisation to fight has ended" in last_end(ready)
        return
    assert show(ready, fighting(), 1) is Reason.ENGAGED
    assert not ready.workbench.may_fight_on()


@pytest.mark.usefixtures("released")
def test_the_time_starts_again_only_after_the_fight_is_over(ready: WorkbenchRig) -> None:
    agent_lease(ready, defended=True)
    assert show(ready, fighting(), 20) is None
    assert show(ready, draw_hud(), OVER_S - 1) is None  # a gap within the fight
    assert show(ready, fighting(), 5) is None
    assert show(ready, draw_hud(), OVER_S + 1) is None  # over
    assert show(ready, fighting(), 20) is None


@pytest.mark.usefixtures("released")
def test_nothing_within_a_fight_starts_the_guards_time_again(ready: WorkbenchRig) -> None:
    """A missing target frame, another target, a glow that blinks, a covered HUD, a pause of the
    looks and another call for the same lease."""
    _, lease = agent_lease(ready, defended=True)
    assert show(ready, draw_hud(), 1) is None
    covered = fighting()
    covered[20:40, 90:190, :3] = 0
    for _ in range(5):
        for picture, seconds in (
            (fighting(), 1.4),
            (fighting(target_hp=None), 1),
            (fighting(target_hp="71/71"), 1),
            (draw_hud(), 1),
            (covered, 1),
        ):
            assert show(ready, picture, seconds) is None
        ready.workbench.defend_lease(lease)
    assert show(ready, fighting(), 5) is Reason.ENGAGED
    assert "the fight has lasted" in last_end(ready)


def test_a_pause_of_the_guards_looks_is_not_the_end_of_a_fight() -> None:
    guard = FightGuard()

    def look(number: int, second: float, pixels: Pixels, engaged: bool) -> str | None:
        frame = make_frame(number, round(second * 1e9), GEOMETRY, pixels=pixels)
        return guard.look(frame, engaged, round(second * 1e9))

    for number in range(1, 5):
        assert look(number, number / 10, fighting(), True) is None
    assert look(5, 10, draw_hud(), False) is None  # one quiet look after a pause of 9.6 s
    assert look(6, 10.1, fighting(), True) is None
    assert "has lasted" in (look(7, 126, fighting(), True) or "")


def test_the_guard_sees_a_fight_the_tree_does_not_know() -> None:
    guard = FightGuard()
    whys = [
        guard.look(make_frame(n, n * 4 * 10**9, GEOMETRY, pixels=fighting()), False, n * 4 * 10**9)
        for n in range(1, 34)
    ]
    assert any(whys)


@pytest.mark.usefixtures("released")
def test_the_guard_ends_a_fight_when_the_health_cannot_be_read(ready: WorkbenchRig) -> None:
    agent_lease(ready, defended=True)
    assert show(ready, draw_hud(), 1) is None
    covered = fighting()
    covered[45:58, 88:204, :3] = 0
    assert show(ready, covered, 1.8) is None
    assert show(ready, covered, 1) is Reason.ENGAGED
    assert "could not be read" in last_end(ready)


@pytest.mark.usefixtures("released")
def test_with_the_map_unread_the_guard_ends_only_a_fight(
    ready: WorkbenchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent_lease(ready, defended=True)
    stand(ready, monkeypatch, Standing.SUSPENDED)
    assert show(ready, draw_hud(), 1) is None
    assert show(ready, fighting(), STEP_S) is Reason.ENGAGED
    assert "the map cannot be read" in last_end(ready)


@pytest.mark.usefixtures("released")
def test_without_an_authorisation_the_guard_ends_the_run_also_outside_a_fight(
    ready: WorkbenchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ADR 0004, decision 5: its end takes the lease, since nobody may be watching."""
    agent_lease(ready, defended=True)
    assert show(ready, draw_hud(), 1) is None
    stand(ready, monkeypatch, Standing.NONE)
    assert show(ready, draw_hud(), STEP_S) is Reason.ENGAGED
    assert "authorisation to fight has ended" in last_end(ready)


@pytest.mark.usefixtures("released")
def test_a_blind_or_failing_guard_takes_the_lease_from_a_defender_too(
    ready: WorkbenchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    port, _ = agent_lease(ready, defended=True)
    ready.clock.advance(1.5)
    assert ready.workbench.guard_round() is Reason.GUARD_BLIND
    port.give_back()

    ready.push(pixels=draw_hud())
    agent_lease(ready, defended=True)

    def broken(*_: object) -> None:
        raise RuntimeError("cannot read")

    monkeypatch.setattr(CombatWatcher, "look", broken)
    assert show(ready, fighting(), STEP_S) is Reason.GUARD_ERROR


@pytest.mark.usefixtures("released")
def test_a_later_lease_of_the_agent_is_not_defended_by_an_earlier_one(ready: WorkbenchRig) -> None:
    port, _ = agent_lease(ready, defended=True)
    port.give_back()
    agent_lease(ready, defended=False)
    assert show(ready, fighting(), STEP_S) is Reason.ENGAGED


# --- criteria 1 and 6: the whole agent on the rig ------------------------------------------------


def actions(rig: WorkbenchRig) -> list[InputAudit]:
    return [r for r in rig.audit.records if r.kind is AuditKind.ACTION]


def decided(rig: WorkbenchRig) -> list[DecisionRecord]:
    return [r for r in rig.decisions.records if r.decider is Issuer.AGENT]


def play_until(rig: WorkbenchRig, picture: Pixels, condition: Callable[[], bool]) -> None:
    """Keep showing a picture until the agent, on its own thread, has done something."""
    deadline = time.monotonic() + WAIT_S
    while not condition():
        assert time.monotonic() < deadline, [r.reason for r in decided(rig)]
        rig.clock.advance(0.05)
        rig.push(pixels=picture)
        rig.workbench.guard_round()  # as its thread does
        time.sleep(0.02)


def defend(rig: WorkbenchRig) -> None:
    """Start the agent with self-defence and a chat line known to be closed, and let it settle."""
    task = RuleAgentTask(
        rig.workbench,
        lambda: rig.detector,
        tick_s=0.01,
        self_defence=True,
        chat=lambda _: ChatLine.CLOSED,
    )
    rig.workbench.agent.start(task)
    calm = draw_hud(skills=Skills.READY)
    play_until(rig, calm, lambda: rig.controller.status().lease_holder is Issuer.AGENT)


@pytest.mark.usefixtures("released")
def test_every_key_has_its_decision_first_and_the_logs_match(
    ready: WorkbenchRig, tmp_path: Path
) -> None:
    defend(ready)
    play_until(ready, fighting(), lambda: any(_keys(ready)))
    keys = _keys(ready)
    ready.workbench.agent.close()

    action = keys[0]
    assert action.outcome is AuditOutcome.EXECUTED
    assert action.intent is not None
    hold = action.intent.action
    assert isinstance(hold, KeyHold)
    assert hold.duration_ms == KEY_MS
    assert hold.scan_code == key_named("space").scan_code
    (record,) = [r for r in decided(ready) if r.intent_id == action.intent.intent_id]
    assert record.reason.startswith(FightRule.ATTACK_BASIC)
    assert record.snapshot.frame == action.intent.based_on

    audit, decisions = AuditLog(tmp_path / "audit"), DecisionLog(tmp_path / "decisions")
    for line in ready.audit.records:
        audit.append(line)
    for decision in ready.decisions.records:
        decisions.append(decision)
    today = datetime.date.today()
    assert reconcile(tmp_path, today, today, decider=Issuer.AGENT).clean


def _keys(rig: WorkbenchRig) -> list[InputAudit]:
    return [
        r for r in actions(rig) if r.intent is not None and isinstance(r.intent.action, KeyHold)
    ]


@pytest.mark.usefixtures("released")
def test_no_record_no_key(ready: WorkbenchRig) -> None:
    defend(ready)
    ready.decisions.fail = True
    play_until(ready, fighting(), lambda: not ready.workbench.agent_status().running)
    assert _keys(ready) == []
    assert ready.controller.status().lease_holder is None


@pytest.mark.usefixtures("released")
@pytest.mark.parametrize("who", ["stop", "human"])
def test_the_stop_and_the_user_end_a_fight_at_once(ready: WorkbenchRig, who: str) -> None:
    defend(ready)
    play_until(ready, fighting(), lambda: any(_keys(ready)))
    if who == "stop":
        ready.monitor.press_hotkey()
    else:
        ready.monitor.human()
    ready.controller.poll()
    assert ready.controller.status().lease_holder is None
    sent = len(ready.input.events)

    run = ready.workbench.agent.join(WAIT_S)
    assert run is not None
    assert run.outcome is AgentOutcome.LOST_INPUT
    assert ready.controller.status().held_keys == 0
    assert decided(ready)[-1].kind is DecisionKind.HAND_BACK
    show(ready, fighting(), 1)
    assert len(ready.input.events) == sent  # nothing comes back by itself
    assert not ready.workbench.agent_status().running


@pytest.mark.usefixtures("released")
def test_behind_another_window_no_key_is_sent_and_none_is_forced(ready: WorkbenchRig) -> None:
    defend(ready)
    calm = draw_hud(skills=Skills.READY)  # the run may focus the game only while it starts
    play_until(ready, calm, lambda: bool(decided(ready)))
    ready.windows.foreground = None
    play_until(ready, fighting(), lambda: not ready.workbench.agent_status().running)
    assert {r.outcome for r in _keys(ready)} == {AuditOutcome.REJECTED}
    assert decided(ready)[-1].reason.startswith(DefenceRule.KEYS_REFUSED)
    assert not [r for r in ready.audit.records if r.kind is AuditKind.FOCUS]


@pytest.mark.usefixtures("released")
def test_the_status_shows_the_fight(ready: WorkbenchRig) -> None:
    ready.workbench.start_agent(self_defence=True)  # with the real chat check
    calm = draw_hud(skills=Skills.READY)
    play_until(ready, calm, lambda: ready.controller.status().lease_holder is Issuer.AGENT)
    play_until(ready, fighting(), lambda: ready.workbench.agent_status().mode == "fight")
    assert ready.workbench.agent_status().self_defence
    play_until(ready, fighting(), lambda: not ready.workbench.agent_status().running)
    assert _keys(ready) == []  # the chat line cannot be judged yet
    assert decided(ready)[-1].reason.startswith(DefenceRule.FIGHT_BLOCKED)


# --- the safety review of 2026-12-25 ------------------------------------------------------------


def first_key_on_a_slow_disk(
    rig: WorkbenchRig, monkeypatch: pytest.MonkeyPatch, seconds: float, then: Pixels
) -> InputAudit:
    """Writing the record of an attack takes this long, and the picture changes meanwhile; frames
    and the guard go on. What became of the first key."""
    append = rig.decisions.append
    showing = fighting()

    def slow(record: DecisionRecord) -> None:
        nonlocal showing
        append(record)
        if record.kind is DecisionKind.INPUT:
            showing = then
            until_ns = rig.clock.now_ns() + round(seconds * 1e9)
            while rig.clock.now_ns() < until_ns:
                time.sleep(0.002)

    monkeypatch.setattr(rig.decisions, "append", slow)
    defend(rig)
    deadline = time.monotonic() + 2 * WAIT_S
    while not _keys(rig):
        assert time.monotonic() < deadline, [r.reason for r in decided(rig)]
        rig.clock.advance(0.05 if showing is not then or seconds < 1 else STEP_S)
        rig.push(pixels=showing)
        rig.workbench.guard_round()
        time.sleep(0.01)
    rig.workbench.agent.close()
    return _keys(rig)[0]


@pytest.mark.usefixtures("released")
@pytest.mark.parametrize("seconds", [0.1, 1, 5, 25])
@pytest.mark.parametrize("what", ["over", "selected"])
def test_a_key_does_not_go_out_on_an_old_picture(
    ready: WorkbenchRig, monkeypatch: pytest.MonkeyPatch, seconds: float, what: str
) -> None:
    then = draw_hud(target_hp="171/171" if what == "selected" else None, skills=Skills.READY)
    first = first_key_on_a_slow_disk(ready, monkeypatch, seconds, then)
    assert (first.outcome, first.reason) == (AuditOutcome.REJECTED, Reason.SITUATION_CHANGED)
    assert not ready.input.events


@pytest.mark.usefixtures("released")
def test_a_key_is_refused_when_its_own_frame_is_old_though_the_fight_goes_on(
    ready: WorkbenchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = first_key_on_a_slow_disk(ready, monkeypatch, 1, fighting())
    assert (first.outcome, first.reason) == (AuditOutcome.REJECTED, Reason.FRAME_STALE)


@pytest.mark.usefixtures("released")
def test_no_key_without_a_guard_at_work(ready: WorkbenchRig) -> None:
    port, _ = agent_lease(ready, defended=True)
    io = WorkbenchIO(ready.workbench, port, self_defence=True)
    ready.push(pixels=fighting())
    ready.workbench.guard_round()
    assert io.press(io.look(), FightKey.SPACE, "strike", "attack_basic: test", "it hurts", yes)
    sent = len(ready.input.events)
    ready.clock.advance(GUARD_FRESH_S + 0.1)  # the guard's thread hangs; frames keep coming
    ready.push(pixels=fighting())
    with pytest.raises(AgentLostInput) as lost:
        io.press(io.look(), FightKey.SPACE, "strike", "attack_basic: test", "it hurts", yes)
    assert lost.value.reason == Reason.GUARD_ERROR.value
    assert len(ready.input.events) == sent
    assert ready.controller.status().lease_holder is None


@pytest.mark.usefixtures("released")
def test_the_guard_must_have_looked_for_this_lease(ready: WorkbenchRig) -> None:
    port, _ = agent_lease(ready, defended=True)
    io = WorkbenchIO(ready.workbench, port, self_defence=True)
    with pytest.raises(AgentLostInput, match="this lease yet"):
        io.press(io.look(), FightKey.SPACE, "strike", "attack_basic: test", "it hurts", yes)


def test_the_guard_survives_a_failing_question_about_claudes_old_lease(
    ready: WorkbenchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    ready.workbench.acquire_input()
    assert show(ready, draw_hud(target_hp="171/171"), STEP_S) is Reason.ENGAGED
    holds = ready.controller.holds_lease
    asked: list[Lease] = []

    def broken(lease: Lease) -> bool:
        asked.append(lease)
        if lease.holder is Issuer.CLAUDE:
            raise RuntimeError("broken")
        return holds(lease)

    ready.push(pixels=draw_hud())
    monkeypatch.setattr(ready.controller, "holds_lease", broken)
    assert ready.workbench.guard_round() is None  # it does not raise
    agent_lease(ready, defended=False)
    assert show(ready, fighting(), STEP_S) is Reason.ENGAGED  # and still looks after the agent
    assert asked


def test_the_guards_thread_outlives_whatever_it_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = WorkbenchRig(tmp_path)
    monkeypatch.setattr(rig.workbench, "_background", True)
    calls: list[int] = []

    def broken() -> None:
        calls.append(1)
        raise RuntimeError("broken")

    monkeypatch.setattr(rig.workbench, "guard_round", broken)
    rig.workbench.start()
    try:
        deadline = time.monotonic() + WAIT_S
        while len(calls) < 3:
            assert time.monotonic() < deadline
            time.sleep(0.05)
    finally:
        rig.workbench.close()


def test_the_status_and_the_pages_say_whether_the_guard_is_at_work(
    client: TestClient, ready: WorkbenchRig
) -> None:
    ready.workbench.acquire_input()
    ready.workbench.guard_round()
    assert ready.workbench.input_status().guard_looked_ago_s == 0
    assert "正在工作" in client.get("/status").text
    assert "没有在工作" not in client.get("/status").text
    ready.clock.advance(5)
    assert ready.workbench.input_status().guard_looked_ago_s == 5
    assert "没有在工作，上次检查在 5 秒前" in client.get("/status").text
    assert "上次检查在 5 秒前，请重启工作台" in client.get("/systems/state").text


def test_a_pause_between_two_quiet_looks_is_not_the_end_of_a_fight() -> None:
    guard = FightGuard()
    number = 0

    def look(second: float, fight: bool) -> str | None:
        nonlocal number
        number += 1
        pixels = fighting() if fight else draw_hud()
        frame = make_frame(number, round(second * 1e9), GEOMETRY, pixels=pixels)
        return guard.look(frame, fight, round(second * 1e9))

    for second in (0, 0.1, 0.2, 0.3):
        assert look(second, True) is None
    assert look(10, False) is None
    assert look(15, False) is None  # nobody saw the five seconds between
    assert look(15.1, True) is None
    assert "has lasted" in (look(125.5, True) or "")


# --- an attack key that cannot be released (Issue #165) ------------------------------------------


def stuck_after(rig: WorkbenchRig, monkeypatch: pytest.MonkeyPatch, presses: int) -> None:
    """Windows takes this many key-downs, and from then on accepts nothing."""
    send = rig.input.send

    def one_way(events: tuple[RawInput, ...]) -> None:
        send(events)
        downs = [e for e in rig.input.events if isinstance(e, RawKey) and e.down]
        rig.input.fail = len(downs) >= presses

    monkeypatch.setattr(rig.input, "send", one_way)


def downs(rig: WorkbenchRig) -> int:
    return sum(isinstance(e, RawKey) and e.down for e in rig.input.events)


@pytest.mark.usefixtures("released")
@pytest.mark.parametrize("let_go_after_s", [None, 0.25])
def test_an_attack_key_that_cannot_be_released_ends_the_run(
    ready: WorkbenchRig, monkeypatch: pytest.MonkeyPatch, let_go_after_s: float | None
) -> None:
    """No second press, and no fighting on when the next try lets the key go."""
    stuck_after(ready, monkeypatch, 1)
    defend(ready)
    play_until(ready, fighting(), lambda: not ready.workbench.agent_status().running)
    status = ready.workbench.status()
    assert (status.agent.outcome, status.agent.reason) == ("lost_input", "release_pending")
    assert status.input.lease_holder is None
    assert decided(ready)[-1].kind is DecisionKind.HAND_BACK
    assert "could not be released" in decided(ready)[-1].reason
    assert downs(ready) == 1
    (press,) = _keys(ready)
    assert (press.outcome, press.reason) == (AuditOutcome.ABORTED, "send_failed")

    if let_go_after_s is not None:
        ready.input.fail = False
        monkeypatch.undo()
        ready.clock.advance(let_go_after_s)
        ready.controller.poll()
        assert ready.workbench.input_status().pending_release is None
        assert isinstance(ready.input.events[-1], RawKey)
        assert not ready.input.events[-1].down
    show(ready, fighting(), 1)
    assert downs(ready) == 1
    assert not ready.workbench.agent_status().running


@pytest.mark.usefixtures("released")
def test_the_pages_say_which_attack_key_is_stuck_and_that_the_guard_works(
    client: TestClient, ready: WorkbenchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    stuck_after(ready, monkeypatch, 1)
    defend(ready)
    play_until(ready, fighting(), lambda: not ready.workbench.agent_status().running)
    pending = ready.workbench.input_status().pending_release
    assert pending is not None
    (name,) = pending.keys
    assert name in ("q", "space")
    ready.workbench.guard_round()
    overview = client.get("/status").text
    assert f"{name.upper()} 还按着，松不开" in overview
    assert "有键松不开" in overview  # why the lease ended
    assert "正在工作" in overview  # the guard
    assert "有键松不开" in client.get("/systems/state").text


@pytest.mark.usefixtures("released")
def test_no_attack_goes_out_while_another_key_is_stuck(
    ready: WorkbenchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    port, _ = agent_lease(ready, defended=True)
    io = WorkbenchIO(ready.workbench, port, self_defence=True)
    ready.push(pixels=fighting())
    ready.workbench.guard_round()
    look = io.look()
    stuck_after(ready, monkeypatch, 1)
    with pytest.raises(AgentLostInput) as first:
        io.press(look, FightKey.SPACE, "strike", "attack_basic: test", "it hurts", yes)
    assert first.value.reason == Reason.RELEASE_PENDING.value
    recorded = len(ready.decisions.records)
    with pytest.raises(AgentLostInput):
        io.press(look, FightKey.SPACE, "strike", "attack_basic: test", "it hurts", yes)
    assert downs(ready) == 1
    assert len(ready.decisions.records) == recorded  # not even decided


@pytest.mark.usefixtures("released")
def test_a_no_of_the_last_look_leaves_no_key_behind(ready: WorkbenchRig) -> None:
    port, lease = agent_lease(ready, defended=True)
    io = WorkbenchIO(ready.workbench, port, self_defence=True)
    ready.push(pixels=fighting())
    ready.workbench.guard_round()
    sent = io.press(
        io.look(),
        FightKey.SPACE,
        "strike",
        "attack_basic: test",
        "it hurts",
        lambda _: "it is over",
    )
    status = ready.controller.status()
    assert not sent
    assert ready.input.events == []
    assert (status.held_keys, status.held_buttons, status.pending_release) == (0, 0, None)
    assert ready.controller.holds_lease(lease)  # a refusal is no fault: the rules go on


@pytest.mark.usefixtures("released")
def test_a_key_released_only_at_the_second_try_ends_the_run_too(
    ready: WorkbenchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The audit record takes so long that the next try has worked before anybody can look."""
    port, _ = agent_lease(ready, defended=True)
    io = WorkbenchIO(ready.workbench, port, self_defence=True)
    ready.push(pixels=fighting())
    ready.workbench.guard_round()
    look = io.look()
    stuck_after(ready, monkeypatch, 1)
    append = ready.audit.append

    def slow(record: InputAudit) -> None:
        append(record)
        if record.kind is AuditKind.ACTION:
            monkeypatch.undo()
            ready.input.fail = False
            ready.clock.advance(0.3)
            ready.controller.poll()

    monkeypatch.setattr(ready.audit, "append", slow)
    monkeypatch.setattr(self_defence, "RELEASED", True)
    with pytest.raises(AgentLostInput, match="could not be released") as lost:
        io.press(look, FightKey.SPACE, "strike", "attack_basic: test", "it hurts", yes)
    assert lost.value.reason == Reason.RELEASE_PENDING.value
    assert ready.controller.status().pending_release is None
    assert downs(ready) == 1


# --- the second look at the fixes: whose check counts ---------------------------------------------


@pytest.mark.usefixtures("released")
def test_only_the_guards_own_rounds_count(ready: WorkbenchRig) -> None:
    """The check whoever takes a lease makes says nothing of the guard's thread."""
    ready.workbench.acquire_input()
    ready.workbench.guard_once()
    assert ready.workbench.input_status().guard_looked_ago_s is None
    ready.workbench.release_input()

    port, lease = agent_lease(ready, defended=True)
    ready.workbench.guard_once()
    assert not ready.workbench.guard_has_seen(lease)
    io = WorkbenchIO(ready.workbench, port, self_defence=True)
    with pytest.raises(AgentLostInput, match="this lease yet"):
        io.press(io.look(), FightKey.SPACE, "strike", "attack_basic: test", "it hurts", yes)
    assert ready.input.events == []


@pytest.mark.usefixtures("released")
@pytest.mark.parametrize("before", ["another lease", "no lease"])
def test_a_round_for_something_else_does_not_count_for_a_new_lease(
    ready: WorkbenchRig, before: str
) -> None:
    if before == "another lease":
        old, _ = agent_lease(ready, defended=True)
        ready.workbench.guard_round()
        old.give_back()
    else:
        ready.workbench.guard_round()
    assert ready.workbench.input_status().guard_looked_ago_s == 0  # the guard is at work

    port, lease = agent_lease(ready, defended=True)
    io = WorkbenchIO(ready.workbench, port, self_defence=True)
    with pytest.raises(AgentLostInput, match="this lease yet"):
        io.press(io.look(), FightKey.SPACE, "strike", "attack_basic: test", "it hurts", yes)
    assert ready.input.events == []
    assert not ready.controller.holds_lease(lease)


@pytest.mark.usefixtures("released")
def test_a_run_waits_for_the_guards_first_look_and_then_starts(ready: WorkbenchRig) -> None:
    defend(ready)
    calm = draw_hud(skills=Skills.READY)
    play_until(ready, calm, lambda: any(decided(ready)))  # it gathers
    assert ready.workbench.agent_status().running
    lease = ready.workbench.agent.lease()
    assert lease is not None
    assert ready.workbench.guard_has_seen(lease)


@pytest.mark.usefixtures("released")
def test_a_run_whose_guard_never_looks_ends_at_once(
    ready: WorkbenchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(agent_task, "GUARD_WAIT_S", 0.2)
    ready.workbench.start_agent(self_defence=True)  # nobody plays the guard's thread
    run = ready.workbench.agent.join(WAIT_S)
    assert run is not None
    assert (run.outcome, run.reason) == (AgentOutcome.LOST_INPUT, Reason.GUARD_ERROR.value)
    assert ready.input.events == []


def test_a_run_without_self_defence_does_not_wait_for_the_guard(ready: WorkbenchRig) -> None:
    ready.workbench.start_agent()
    deadline = time.monotonic() + WAIT_S
    while not decided(ready):
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert ready.workbench.agent_status().running


@pytest.mark.usefixtures("released")
def test_the_real_threads_let_a_defended_lease_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The workbench's own guard thread reaches a new lease well within the wait."""
    rig = WorkbenchRig(tmp_path)
    stand(rig, monkeypatch, Standing.ALLOWED)
    rig.workbench._background = True  # pyright: ignore[reportPrivateUsage]
    rig.workbench.start()
    try:
        rig.see_game()
        rig.monitor.press_hotkey()
        rig.clock.advance(3)
        rig.push(pixels=draw_hud(skills=Skills.READY))
        port = AgentPort(rig.controller)
        rig.workbench.agent.lease = lambda: port.lease
        WorkbenchIO(rig.workbench, port, self_defence=True).take_input()
        assert port.lease is not None
        assert rig.workbench.guard_has_seen(port.lease)
    finally:
        rig.workbench.close()


@pytest.mark.usefixtures("released")
@pytest.mark.parametrize("release_fails", [True, False])
def test_a_press_that_breaks_off_ends_the_run_whatever_the_reason(
    ready: WorkbenchRig, monkeypatch: pytest.MonkeyPatch, release_fails: bool
) -> None:
    """The game loses the foreground while the key is down. If the release fails too, the next try
    works while the audit record is written, so no key is stuck when the agent looks."""
    port, lease = agent_lease(ready, defended=True)
    io = WorkbenchIO(ready.workbench, port, self_defence=True)
    ready.push(pixels=fighting())
    ready.workbench.guard_round()
    look = io.look()
    in_front = ready.windows.foreground

    def covered() -> None:
        ready.windows.foreground = None
        ready.input.fail = release_fails

    ready.clock.call_at(0.02, covered)
    append = ready.audit.append

    def slow(record: InputAudit) -> None:
        append(record)
        if record.kind is AuditKind.ACTION:
            ready.input.fail = False
            ready.windows.foreground = in_front
            ready.clock.advance(0.3)
            ready.controller.poll()

    monkeypatch.setattr(ready.audit, "append", slow)
    with pytest.raises(AgentLostInput) as lost:
        io.press(look, FightKey.SPACE, "strike", "attack_basic: test", "it hurts", yes)

    if not release_fails:  # nothing was stuck, so that is not what is said
        assert lost.value.reason == Reason.GAME_NOT_FOREGROUND.value
    assert not ready.controller.holds_lease(lease)
    assert ready.controller.status().pending_release is None
    assert downs(ready) == 1
    assert isinstance(ready.input.events[-1], RawKey)
    assert not ready.input.events[-1].down


# --- striking first (Issue #214) ------------------------------------------------------------------


AT = ClientPoint(x=1200, y=500)


def attacker(rig: WorkbenchRig, under: Under) -> WorkbenchIO:
    port, _ = agent_lease(rig, defended=True)
    rig.pointer = pointer_over(under)
    rig.push(pixels=draw_hud(skills=Skills.READY))
    rig.workbench.guard_round()
    return WorkbenchIO(rig.workbench, port, self_defence=True, pointer=lambda: rig.pointer)


def strike(io: WorkbenchIO, still: Callable[[Look], str | None] = yes) -> bool:
    return io.attack(io.look(), AT, "attack", "strike_near_node: test", "it dies", still)


def buttons(rig: WorkbenchRig) -> list[RawInput]:
    return [event for event in rig.input.events if isinstance(event, RawButton)]


@pytest.mark.usefixtures("released")
def test_an_attack_is_one_left_click_with_its_decision_first(ready: WorkbenchRig) -> None:
    assert strike(attacker(ready, Under.ENEMY))
    assert buttons(ready) == [RawButton(MouseButton.LEFT, True), RawButton(MouseButton.LEFT, False)]
    moved, clicked = [r for r in decided(ready) if r.kind is DecisionKind.INPUT]
    assert moved.decision == "point at what moves there"
    assert clicked.reason.startswith("strike_near_node: ")


@pytest.mark.usefixtures("released")
@pytest.mark.parametrize("under", [Under.GROUND, Under.RESOURCE, Under.UNKNOWN])
def test_without_a_sword_under_the_pointer_nothing_is_clicked(
    ready: WorkbenchRig, under: Under
) -> None:
    io = attacker(ready, Under.ENEMY)
    ready.pointer = None if under is Under.UNKNOWN else pointer_over(under)
    assert not strike(io)
    assert buttons(ready) == []


@pytest.mark.usefixtures("released")
@pytest.mark.parametrize(
    ("under", "bare", "clicked"),
    [
        (Under.GROUND, True, Clicked.SENT),
        (Under.RESOURCE, True, Clicked.TAKEN),
        (Under.RESOURCE, False, Clicked.SENT),
        (Under.ENEMY, True, Clicked.ENEMY),
    ],
)
def test_a_walk_to_look_for_nodes_only_clicks_bare_ground(
    ready: WorkbenchRig, under: Under, bare: bool, clicked: Clicked
) -> None:
    """Cotton or wood under the pointer: the character would go and gather it (Issue #227)."""
    io = attacker(ready, under)
    click = Click(AT, "walk on", "search_nodes: test", "nodes", bare=bare)
    assert io.click(io.look(), click) is clicked
    assert bool(buttons(ready)) == (clicked is Clicked.SENT)


@pytest.mark.usefixtures("released")
@pytest.mark.parametrize("what", ["pointer", "situation", "guard"])
def test_the_last_look_can_still_stop_an_attack(ready: WorkbenchRig, what: str) -> None:
    io = attacker(ready, Under.ENEMY)
    append = ready.decisions.append

    def meanwhile(record: DecisionRecord) -> None:
        append(record)
        if record.decision == "attack":  # while the click's own record is written
            if what == "pointer":
                ready.pointer = pointer_over(Under.GROUND)  # it walked on
            elif what == "guard":
                ready.clock.advance(GUARD_FRESH_S + 0.1)

    ready.decisions.append = meanwhile
    if what == "guard":
        with pytest.raises(AgentLostInput):
            strike(io)
    else:
        assert not strike(io, (lambda _: "too little health") if what == "situation" else yes)
    assert buttons(ready) == []


@pytest.mark.usefixtures("released")
def test_an_attack_rests_on_a_young_picture(ready: WorkbenchRig) -> None:
    io = attacker(ready, Under.ENEMY)
    append = ready.decisions.append

    def slowly(record: DecisionRecord) -> None:
        append(record)
        if record.decision == "attack":
            ready.clock.advance(KEY_FRAME_AGE_S + 0.05)
            ready.push(pixels=draw_hud(skills=Skills.READY))

    ready.decisions.append = slowly
    assert not strike(io)
    assert actions(ready)[-1].reason == Reason.FRAME_STALE
    assert buttons(ready) == []


@pytest.mark.usefixtures("released")
@pytest.mark.parametrize("when", ["before", "while it is written down"])
def test_after_the_time_no_new_fight_is_begun(
    ready: WorkbenchRig, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    """The fight that may go on after it is the one going on by then (Issue #233)."""
    io = attacker(ready, Under.ENEMY)
    allowed = [when != "before"]
    monkeypatch.setattr(ready.workbench, "map_allowed", lambda: allowed[0])
    monkeypatch.setattr(ready.workbench, "may_fight_on", lambda: True)
    append = ready.decisions.append

    def meanwhile(record: DecisionRecord) -> None:
        append(record)
        allowed[0] = allowed[0] and record.decision != "attack"

    ready.decisions.append = meanwhile
    assert not strike(io)
    assert buttons(ready) == []
    if when == "before":
        assert ready.input.events == []  # not even the pointer moves there


@pytest.mark.usefixtures("released")
@pytest.mark.parametrize("stuck", [False, True])
def test_an_attack_that_breaks_off_half_way_ends_the_run(
    ready: WorkbenchRig, monkeypatch: pytest.MonkeyPatch, stuck: bool
) -> None:
    """The button goes down and its release cannot be sent; at the next try it may (#233)."""
    io = attacker(ready, Under.ENEMY)
    send, append = ready.input.send, ready.audit.append
    failing = [False]

    def half(events: tuple[RawInput, ...]) -> None:
        if failing[0]:
            raise InputSendError(0, len(events))
        if len(events) == 2 and isinstance(events[0], RawButton):
            send(events[:1])
            failing[0] = True
            raise InputSendError(1, 2)
        send(events)

    def slow(record: InputAudit) -> None:
        append(record)
        if failing[0] and not stuck and record.kind is AuditKind.ACTION:
            failing[0] = False
            ready.clock.advance(0.3)
            ready.controller.poll()

    monkeypatch.setattr(ready.input, "send", half)
    monkeypatch.setattr(ready.audit, "append", slow)
    with pytest.raises(AgentLostInput):
        strike(io)
    assert ready.controller.status().lease_holder is None


@pytest.mark.usefixtures("released")
def test_a_pointer_that_does_not_get_to_the_creature_is_no_break(ready: WorkbenchRig) -> None:
    io = attacker(ready, Under.ENEMY)
    append = ready.decisions.append

    def pushed_away(record: DecisionRecord) -> None:
        append(record)
        if record.decision == "attack":
            ready.input.cursor = ScreenPoint(x=5, y=5)
            ready.input.cursor_drift = (40, 0)

    ready.decisions.append = pushed_away
    assert not strike(io)
    assert actions(ready)[-1].reason == Reason.CURSOR_MISMATCH
    assert buttons(ready) == []
    assert ready.controller.status().lease_holder is Issuer.AGENT


def test_the_agent_hears_what_the_user_authorised(
    ready: WorkbenchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.undo()  # the real answers
    monkeypatch.setattr(ready.workbench, "_zone_name", lambda: "Prospector's Hope")
    port, _ = agent_lease(ready, defended=False)
    io = WorkbenchIO(ready.workbench, port, self_defence=True)
    assert (io.map_allowed(), io.no_players()) == (False, False)
    ready.workbench.authorise_fighting("Prospector's Hope", 60, "web")
    assert (io.map_allowed(), io.no_players()) == (True, False)
    ready.workbench.authorise_fighting("Prospector's Hope", 60, "web", no_players=True)
    assert (io.map_allowed(), io.no_players()) == (True, True)
    for _ in range(MAX_FALLS):
        assert io.map_allowed()
        io.fell()
    assert not io.map_allowed()
    assert ready.workbench.authorisation_status().end == "knocked_down"


@pytest.mark.parametrize("who", ["agent", "stop", "human"])
def test_once_stopped_no_input_is_decided_any_more(ready: WorkbenchRig, who: str) -> None:
    """The stop came while nodes were looked for: a decision without an input (#233)."""
    port, lease = agent_lease(ready, defended=False)
    io = WorkbenchIO(ready.workbench, port, pointer=lambda: pointer_over(Under.GROUND))
    look = io.look()
    if who == "agent":
        ready.controller.revoke_lease(Actor.USER, "stop_agent", lease=lease)
    elif who == "stop":
        ready.monitor.press_hotkey()
    else:
        ready.monitor.human()
    ready.controller.poll()
    with pytest.raises(AgentLostInput):
        io.click(look, Click(AT, "click", "click_nearest_node: test", "it gathers"))
    assert ready.decisions.records == []
    assert ready.input.events == []


@pytest.mark.usefixtures("shut")
def test_while_locked_nothing_is_attacked(ready: WorkbenchRig) -> None:
    port, _ = agent_lease(ready, defended=False)
    ready.pointer = pointer_over(Under.ENEMY)
    io = WorkbenchIO(ready.workbench, port, self_defence=True, pointer=lambda: ready.pointer)
    with pytest.raises(SelfDefenceRefusedError):
        strike(io)
    assert ready.input.events == []


@pytest.mark.parametrize(
    ("under", "said"), [(Under.ENEMY, Clicked.ENEMY), (Under.UNKNOWN, Clicked.TAKEN)]
)
def test_a_click_says_whether_it_would_have_attacked(
    ready: WorkbenchRig, under: Under, said: Clicked
) -> None:
    port, _ = agent_lease(ready, defended=False)
    ready.pointer = None if under is Under.UNKNOWN else pointer_over(under)
    io = WorkbenchIO(ready.workbench, port, pointer=lambda: ready.pointer)
    click = Click(AT, "click", "click_nearest_node: test", "it gathers")
    assert io.click(io.look(), click) is said
    assert buttons(ready) == []


# --- W, a key and a click as one input (Issue #231) -----------------------------------------------


def aimed(rig: WorkbenchRig, io: WorkbenchIO, still: Callable[[Look], str | None] = yes) -> bool:
    return io.press(
        io.look(), FightKey.SKILL_W, "strike with w", "attack_skill: test", "it hurts", still, AT
    )


@pytest.mark.usefixtures("released")
def test_w_is_the_key_and_then_one_click_with_one_record(ready: WorkbenchRig) -> None:
    io = attacker(ready, Under.GROUND)
    assert aimed(ready, io)
    sent = [event for event in ready.input.events if not isinstance(event, RawMove)]
    w = key_named("w").scan_code
    assert sent == [
        RawKey(w, False, True),
        RawKey(w, False, False),
        RawButton(MouseButton.LEFT, True),
        RawButton(MouseButton.LEFT, False),
    ]
    assert [r.decision for r in decided(ready) if r.kind is DecisionKind.INPUT] == ["strike with w"]


@pytest.mark.usefixtures("released")
@pytest.mark.parametrize("under", [Under.GROUND, Under.ENEMY])
def test_running_out_of_an_area_is_f_and_then_one_click_on_the_ground(
    ready: WorkbenchRig, under: Under
) -> None:
    io = attacker(ready, under)
    over_ground = under is Under.GROUND
    sent = io.walk(io.look(), AT, "run", "dodge_skill: test", "it is out", FightKey.SKILL_F)
    assert sent is over_ground
    f = key_named("f").scan_code
    events = [event for event in ready.input.events if not isinstance(event, RawMove)]
    assert (
        events
        == [
            RawKey(f, False, True),
            RawKey(f, False, False),
            RawButton(MouseButton.LEFT, True),
            RawButton(MouseButton.LEFT, False),
        ]
        * over_ground
    )


@pytest.mark.usefixtures("released")
def test_nothing_of_w_goes_out_when_the_ground_there_changed(ready: WorkbenchRig) -> None:
    io = attacker(ready, Under.GROUND)
    look = io.look()
    moved = draw_hud(skills=Skills.READY)
    moved[AT.y - 40 : AT.y + 40, AT.x - 40 : AT.x + 40, :3] = 0
    ready.push(pixels=moved)
    ready.workbench.guard_round()
    w = FightKey.SKILL_W
    assert not io.press(look, w, "strike with w", "attack_skill: test", "it hurts", yes, AT)
    assert ready.input.events == []


@pytest.mark.usefixtures("released")
def test_the_last_look_can_still_stop_w(ready: WorkbenchRig) -> None:
    io = attacker(ready, Under.GROUND)
    assert not aimed(ready, io, lambda _: "the target stands another way now")
    assert ready.input.events == []


@pytest.mark.usefixtures("released")
def test_w_that_breaks_off_before_its_click_ends_the_run(ready: WorkbenchRig) -> None:
    """The game goes behind another window between the key and the click."""
    io = attacker(ready, Under.GROUND)

    def covered() -> None:
        ready.windows.foreground = None

    ready.clock.call_at(0.08, covered)
    with pytest.raises(AgentLostInput):
        aimed(ready, io)
    assert buttons(ready) == []
    assert ready.controller.status().held_keys == 0
    assert ready.controller.status().lease_holder is None


@pytest.mark.usefixtures("released")
def test_when_the_pointer_does_not_get_there_the_fight_goes_on(ready: WorkbenchRig) -> None:
    """The key went out, so the agent takes it for sent, and cancels what the game waits for."""
    io = attacker(ready, Under.GROUND)
    ready.input.cursor_drift = (40, 0)
    assert aimed(ready, io)
    assert buttons(ready) == []
    assert ready.controller.status().lease_holder is Issuer.AGENT
