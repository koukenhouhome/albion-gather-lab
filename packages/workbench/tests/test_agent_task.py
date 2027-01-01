"""The rule agent hosted by the workbench (Issue #89, criteria 1-3).

The agent runs on its real thread against the rig's fakes: frames are painted in-game pictures,
the node detector is `FakeNodeDetector`, and `FakeInput` records what would be sent. The test
thread plays the user (stop key, mouse, target plate) and Claude.
"""

import datetime
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from agl_agent.nodes import RawDetection
from agl_agent.policy import Rule, Under
from agl_agent.policy.loop import TERRAIN_VAR
from agl_agent.policy.pointer import pointer_over
from agl_agent.state.combat.testing import draw_hud
from agl_contracts import (
    Actor,
    AuditKind,
    AuditOutcome,
    DecisionKind,
    DecisionRecord,
    InputAudit,
    Issuer,
    MouseClick,
)
from agl_io.capture import Pixels
from agl_io.input import AuditLog, LeaseDeniedError, Reason
from agl_io.pointer import PointerPicture
from agl_io.testing import GEOMETRY
from agl_workbench.agent_host import AgentOutcome
from agl_workbench.agent_task import RuleAgentTask
from agl_workbench.authorisation import AuthorisationLog
from agl_workbench.decisions import DecisionLog
from agl_workbench.evidence import clip_dir
from agl_workbench.reconcile import match, reconcile
from agl_workbench.service import AgentUnavailableError, Workbench
from agl_workbench.testing import BASE_URL, WorkbenchRig, call_mcp
from agl_workbench.web import agent_text

WAIT_S = 5.0
BEIGE = (170, 205, 230)
GROUND = (60, 110, 170)
BAR_EDGE = (45, 45, 45)
HEALTH_RED = (45, 70, 210)
NODE = RawDetection(class_id=0, confidence=0.9, x1=1177, y1=373, x2=1223, y2=427)
"""A live tin node centred at client (1200, 400)."""


def in_game(target: bool = False) -> Pixels:
    """An in-game frame (the name plate); with `target` the target plate next to it."""
    image = np.zeros((GEOMETRY.height, GEOMETRY.width, 4), dtype=np.uint8)
    image[..., :3] = GROUND
    image[..., 3] = 255
    image[20:40, 90:190, :3] = BEIGE
    if target:
        image[18:44, 335:457, :3] = BEIGE
        image[44, 335:457, :3] = BAR_EDGE
        image[45:57, 335:457, :3] = HEALTH_RED
    return image


@pytest.fixture
def ready(rig: WorkbenchRig) -> Iterator[WorkbenchRig]:
    """In game with a tin node in view, the stop cleared by the user's key, quiet enough.

    Ask for `client` first where the service is needed: its lifespan starts the workbench."""
    own = rig.monitor.listener is None
    if own:
        rig.workbench.start()
    rig.see_game()
    rig.monitor.press_hotkey()
    rig.clock.advance(3)
    rig.push(pixels=in_game())
    rig.detector.detections = [NODE]
    yield rig
    if own:
        rig.workbench.close()


def until(condition: Callable[[], bool], what: str) -> None:
    deadline = time.monotonic() + WAIT_S
    while not condition():
        assert time.monotonic() < deadline, what
        time.sleep(0.01)


def agent_actions(rig: WorkbenchRig) -> list[InputAudit]:
    return [
        r
        for r in rig.audit.records
        if r.kind is AuditKind.ACTION and r.intent is not None and r.intent.issuer is Issuer.AGENT
    ]


def done(rig: WorkbenchRig) -> list[str]:
    """What the agent did, without what was refused."""
    return [
        a.intent.action.action_type
        for a in agent_actions(rig)
        if a.intent is not None and a.outcome is AuditOutcome.EXECUTED
    ]


def agent_decisions(rig: WorkbenchRig) -> list[DecisionRecord]:
    return [r for r in rig.decisions.records if r.decider is Issuer.AGENT]


def clicked(rig: WorkbenchRig) -> None:
    """Until the click itself: the move before it, to look at the pointer, is an action too."""
    until(lambda: "mouse_click" in done(rig), "the agent never clicked")


def start_slow(rig: WorkbenchRig) -> None:
    """Start the agent with a long tick: after its click it waits, so only the guard or the user
    can end it, not its own rules."""
    task = RuleAgentTask(
        rig.workbench, lambda: rig.detector, tick_s=WAIT_S, pointer=lambda: rig.pointer
    )
    rig.workbench.agent.start(task)
    clicked(rig)


# --- the obstacle map on the live page is the agent's (Issue #183) ------------------------------


def test_the_live_page_shows_the_map_the_agent_uses(
    ready: WorkbenchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def shown() -> str:
        ready.workbench.terrain.look_once()
        frame = ready.eyes.latest()
        assert frame is not None
        return ready.workbench.terrain.view(frame).text

    ready.workbench.terrain.ask()
    assert not shown().startswith("agent")
    monkeypatch.setenv(TERRAIN_VAR, "0")
    ready.workbench.start_agent()  # switched off, the agent has no map
    clicked(ready)
    assert not shown().startswith("agent")
    ready.workbench.stop_agent(Actor.USER, "test")

    monkeypatch.delenv(TERRAIN_VAR)
    ready.workbench.start_agent()  # on by default (Issue #205)
    until(lambda: shown().startswith("agent 正在用的图"), "the agent's map was never shown")
    ready.workbench.stop_agent(Actor.USER, "test")
    until(lambda: not shown().startswith("agent"), "the map outlived the run")


# --- criterion 1 and 3: started, clicks as `agent`, each click recorded first ------------------


def test_the_agent_clicks_the_node_with_a_record_per_input(
    ready: WorkbenchRig, tmp_path: Path
) -> None:
    status = ready.workbench.start_agent()
    assert status.running
    clicked(ready)
    stopped = ready.workbench.stop_agent(Actor.USER, "test")

    assert (stopped.outcome, stopped.running) == ("stopped", False)
    assert ready.controller.status().lease_holder is None  # stopping gives the lease back
    move, action = agent_actions(ready)  # it looks at the pointer first (Issue #203)
    assert move.intent is not None
    assert move.intent.action.action_type == "mouse_move"
    assert action.outcome is AuditOutcome.EXECUTED
    assert action.actor is Actor.AGENT
    assert action.intent is not None
    assert action.intent.action == MouseClick.model_validate(
        {"action_type": "mouse_click", "at": {"x": 1200, "y": 400}}
    )
    look, record = [r for r in agent_decisions(ready) if r.kind is DecisionKind.INPUT]
    assert look.intent_id == move.intent.intent_id
    assert look.reason.startswith(Rule.LOOK_FIRST)
    assert record.intent_id == action.intent.intent_id
    assert record.reason.startswith(Rule.CLICK_NEAREST_NODE)
    assert record.snapshot.frame == action.intent.based_on
    # reconcile matches the agent's input with its record (criterion 3)
    audit, decisions = AuditLog(tmp_path / "audit"), DecisionLog(tmp_path / "decisions")
    for line in ready.audit.records:
        audit.append(line)
    for decision in ready.decisions.records:
        decisions.append(decision)
    today = datetime.date.today()
    result = reconcile(tmp_path, today, today, decider=Issuer.AGENT)
    assert result.clean
    assert result.matched == 2


def test_without_a_record_nothing_is_sent(ready: WorkbenchRig) -> None:
    ready.decisions.fail = True  # a full disk: the click's record cannot be written
    ready.workbench.start_agent()
    run = ready.workbench.agent.join(WAIT_S)
    assert run is not None
    assert run.outcome is AgentOutcome.CRASHED
    assert agent_actions(ready) == []
    assert ready.controller.status().lease_holder is None


# --- criterion 2: the guard, the stop and human input end the agent alike ---------------------


def test_a_target_plate_takes_the_lease_from_the_agent(ready: WorkbenchRig) -> None:
    start_slow(ready)
    ready.push(pixels=in_game(target=True))

    assert ready.workbench.guard_once() is Reason.ENGAGED

    run = ready.workbench.agent.join(WAIT_S)
    assert run is not None
    assert (run.outcome, run.reason) == (AgentOutcome.LOST_INPUT, Reason.ENGAGED.value)
    hand_back = agent_decisions(ready)[-1]
    assert hand_back.kind is DecisionKind.HAND_BACK
    assert hand_back.reason.startswith("lost_input: the lease was taken away (engaged")
    assert done(ready) == ["mouse_move", "mouse_click"]  # nothing after the target plate


def test_a_fight_without_a_target_plate_takes_the_lease_from_the_agent(
    ready: WorkbenchRig,
) -> None:
    """The gap the guard had before the glow counted (Issue #134, criterion 6)."""
    start_slow(ready)
    ready.push(pixels=draw_hud(glow=True))

    assert ready.workbench.guard_once() is Reason.ENGAGED

    run = ready.workbench.agent.join(WAIT_S)
    assert run is not None
    assert (run.outcome, run.reason) == (AgentOutcome.LOST_INPUT, Reason.ENGAGED.value)
    assert agent_decisions(ready)[-1].kind is DecisionKind.HAND_BACK
    assert done(ready) == ["mouse_move", "mouse_click"]


def test_the_guard_refuses_a_lease_taken_under_a_target_plate(ready: WorkbenchRig) -> None:
    ready.push(pixels=in_game(target=True))
    ready.workbench.start_agent()
    run = ready.workbench.agent.join(WAIT_S)
    assert run is not None
    assert (run.outcome, run.reason) == (AgentOutcome.LOST_INPUT, Reason.ENGAGED.value)
    assert agent_actions(ready) == []


def test_the_stop_key_ends_the_agent_and_is_recorded(ready: WorkbenchRig) -> None:
    start_slow(ready)
    ready.monitor.press_hotkey()
    run = ready.workbench.agent.join(WAIT_S)
    assert run is not None
    assert run.outcome is AgentOutcome.LOST_INPUT
    assert ready.controller.status().emergency_stopped
    assert agent_decisions(ready)[-1].reason.startswith("lost_input:")


def test_human_input_ends_the_agent(ready: WorkbenchRig) -> None:
    start_slow(ready)
    ready.monitor.human()
    ready.controller.poll()
    run = ready.workbench.agent.join(WAIT_S)
    assert run is not None
    assert (run.outcome, run.reason) == (AgentOutcome.LOST_INPUT, Reason.HUMAN_INPUT.value)
    assert agent_decisions(ready)[-1].kind is DecisionKind.HAND_BACK


def test_claude_cannot_take_input_while_the_agent_runs(ready: WorkbenchRig) -> None:
    start_slow(ready)
    with pytest.raises(LeaseDeniedError) as denied:
        ready.workbench.acquire_input()
    assert denied.value.reason is Reason.LEASE_HELD
    ready.workbench.stop_agent(Actor.CLAUDE)


# --- the click on the start button is human input (Issue #216) -----------------------------------


def start_right_after_a_click(rig: WorkbenchRig, quiet_wait_s: float = WAIT_S) -> None:
    """As from the page once the model is loaded: the mouse was used just now."""
    rig.monitor.human()
    rig.controller.poll()
    rig.workbench.agent.start(
        RuleAgentTask(
            rig.workbench,
            lambda: rig.detector,
            tick_s=WAIT_S,
            quiet_wait_s=quiet_wait_s,
            pointer=lambda: rig.pointer,
        )
    )


def let_go_long_enough(rig: WorkbenchRig, last_s: float) -> None:
    """The last bit of the quiet passes over a new frame. The other way round the agent may begin
    on the old one, before the new one is there, and its click is refused."""
    rig.push(pixels=in_game())
    rig.clock.advance(last_s)


def leases(rig: WorkbenchRig) -> list[AuditOutcome]:
    return [r.outcome for r in rig.audit.records if r.kind is AuditKind.LEASE]


def test_a_started_agent_waits_until_the_user_lets_go(ready: WorkbenchRig) -> None:
    start_right_after_a_click(ready)
    time.sleep(0.2)
    ready.clock.advance(1.9)
    time.sleep(0.2)
    run = ready.workbench.agent.status()
    assert run is not None
    assert run.outcome is AgentOutcome.RUNNING
    assert leases(ready) == []  # not even asked for: 2 s have not passed
    let_go_long_enough(ready, 0.15)
    clicked(ready)
    assert leases(ready) == [AuditOutcome.GRANTED]
    ready.workbench.stop_agent(Actor.USER)


@pytest.mark.parametrize("by", ["stop button", "stop key"])
def test_stopping_while_it_waits_ends_it_for_good(ready: WorkbenchRig, by: str) -> None:
    start_right_after_a_click(ready)
    if by == "stop button":
        ready.workbench.stop_agent(Actor.USER)
        expected = AgentOutcome.STOPPED
    else:
        ready.monitor.press_hotkey()
        ready.controller.poll()
        expected = AgentOutcome.DENIED
    run = ready.workbench.agent.join(WAIT_S)
    assert run is not None
    assert run.outcome is expected
    if by == "stop key":
        assert run.reason == Reason.EMERGENCY_STOP.value
        ready.monitor.press_hotkey()  # cleared again
    ready.clock.advance(5)
    time.sleep(0.2)
    assert agent_actions(ready) == []


def test_a_user_who_does_not_let_go_keeps_the_input(ready: WorkbenchRig) -> None:
    start_right_after_a_click(ready, quiet_wait_s=0.3)
    run = ready.workbench.agent.join(WAIT_S)
    assert run is not None
    assert (run.outcome, run.reason) == (AgentOutcome.DENIED, Reason.HUMAN_INPUT.value)
    assert agent_actions(ready) == []


def test_the_page_says_that_it_waits_and_starts_again_and_again(
    client: TestClient, ready: WorkbenchRig
) -> None:
    token = client.get("/").text.split('"X-AGL-CSRF": "')[1].split('"')[0]
    for _ in range(2):  # the second start used to be refused every time
        before = len(done(ready))
        ready.monitor.human()
        ready.controller.poll()
        started = client.post("/agent/start", headers={"origin": BASE_URL, "x-agl-csrf": token})
        assert started.status_code == 200, started.text
        until(lambda: "等你松开键盘和鼠标" in client.get("/").text, "the page never said it")
        ready.clock.advance(1.9)
        let_go_long_enough(ready, 0.15)
        until(lambda n=before: len(done(ready)) > n, "the agent never began")
        client.post("/agent/stop", headers={"origin": BASE_URL})


# --- gathering on the spot for a time (Issue #218) ----------------------------------------------


def test_the_page_starts_a_long_run_and_says_why_it_ended(
    client: TestClient, ready: WorkbenchRig
) -> None:
    token = client.get("/").text.split('"X-AGL-CSRF": "')[1].split('"')[0]
    headers = {"origin": BASE_URL, "x-agl-csrf": token}
    for minutes in ("0", "481", "", "1.5", "x"):
        refused = client.post(
            "/agent/start", headers=headers, data={"keep_going": "on", "run_minutes": minutes}
        )
        assert refused.status_code == 400, minutes
    assert ready.workbench.agent.status() is None
    started = client.post(
        "/agent/start", headers=headers, data={"keep_going": "on", "run_minutes": "7"}
    )
    assert started.status_code == 200, started.text
    assert "连续采最多 7 分钟" in started.text
    clicked(ready)
    assert ready.workbench.agent_status().run_minutes == 7
    page = client.get("/").text
    assert "最长 7 分钟" in page
    assert "负重读不出" in page
    client.post("/agent/stop", headers=headers)
    # The minutes alone, without the tick, change nothing.
    client.post("/agent/start", headers=headers, data={"run_minutes": "7"})
    assert ready.workbench.agent_status().run_minutes is None
    client.post("/agent/stop", headers=headers)


def test_the_end_of_a_run_is_told_in_words(ready: WorkbenchRig) -> None:
    ready.detector.detections = []
    task = RuleAgentTask(ready.workbench, lambda: ready.detector, tick_s=0.01)
    ready.workbench.agent.start(task)
    until(lambda: len(agent_decisions(ready)) > 0, "it never looked")
    ready.workbench.stop_agent(Actor.USER)
    status = ready.workbench.status()
    ended = status.agent.model_copy(
        update={
            "outcome": "finished",
            "reason": None,
            "running": False,
            "ended_by": "bag_full: the character carries 100% of what it can",
            "nodes_done": 84,
            "elapsed_s": 1740.0,
            "run_minutes": 60,
            "weight": 100,
        }
    )
    text = agent_text(status.model_copy(update={"agent": ended}))
    assert text == "已结束（agent 自己交还）：背包满了，采完 84 个，29 分钟，负重 100%"


@pytest.mark.parametrize("minutes", [0, 481])
def test_a_run_of_an_impossible_length_is_refused(ready: WorkbenchRig, minutes: int) -> None:
    with pytest.raises(ValueError, match="1 to 480"):
        ready.workbench.start_agent(run_minutes=minutes)
    assert ready.workbench.agent.status() is None


# --- the agent's own hand-back and its evidence -------------------------------------------------


def test_no_nodes_in_view_hands_back_and_finishes(ready: WorkbenchRig) -> None:
    ready.detector.detections = []
    ready.workbench.start_agent()
    # The fake clock only moves when the test moves it: 3 s and 3 new frames confirm "none", twice:
    # before and after the step aside (#113).
    until(lambda: bool(agent_decisions(ready)), "no wait recorded")
    # Its thread runs on its own, and on a busy machine it misses some of the frames: go on until it
    # ends. A step has to stay below `latest_frame_max_age_s`: the task may act between the two
    # calls, when the latest frame is already one step old.
    deadline = time.monotonic() + WAIT_S
    while (run := ready.workbench.agent.join(0.05)) and run.outcome is AgentOutcome.RUNNING:
        assert time.monotonic() < deadline, "the task did not end"
        ready.clock.advance(0.4)
        ready.push(pixels=in_game())
    assert run is not None
    assert run.outcome is AgentOutcome.FINISHED
    kinds = [(r.kind, r.reason.split(":")[0]) for r in agent_decisions(ready)]
    assert kinds == [
        (DecisionKind.WAIT, Rule.CONFIRM_NO_NODES),
        (DecisionKind.INPUT, Rule.LOOK_FIRST),
        (DecisionKind.INPUT, Rule.STEP_ASIDE),
        (DecisionKind.HAND_BACK, Rule.NO_NODES_IN_VIEW),
    ]
    assert ready.controller.status().lease_holder is None


@pytest.mark.parametrize("pointer", [pointer_over(Under.ENEMY), None])
def test_ground_is_not_clicked_when_the_pointer_does_not_show_ground(
    ready: WorkbenchRig, pointer: PointerPicture | None
) -> None:
    """An animal, or a pointer nobody knows (Issue #201): the pointer moves there, no click does."""
    ready.pointer = pointer
    ready.detector.detections = []
    ready.workbench.start_agent()
    until(lambda: bool(agent_decisions(ready)), "no wait recorded")
    deadline = time.monotonic() + WAIT_S
    while (run := ready.workbench.agent.join(0.05)) and run.outcome is AgentOutcome.RUNNING:
        assert time.monotonic() < deadline, "the task did not end"
        ready.clock.advance(0.4)
        ready.push(pixels=in_game())
    actions = agent_actions(ready)
    done = [a.intent.action.action_type for a in actions if a.intent and a.outcome == "executed"]
    refused = [a.reason for a in actions if a.outcome == "rejected"]
    assert set(done) == {"mouse_move"}
    assert set(refused) == {Reason.SITUATION_CHANGED.value}
    assert agent_decisions(ready)[-1].reason.startswith(Rule.INPUT_REFUSED)  # not for ever
    matched = match(ready.audit.records, ready.decisions.records, decider=Issuer.AGENT)
    assert matched.clean  # a record for each move and each click


@pytest.mark.parametrize("pointer", [pointer_over(Under.ENEMY), None])
def test_a_node_is_not_clicked_when_the_pointer_shows_something_else(
    ready: WorkbenchRig, pointer: PointerPicture | None
) -> None:
    """An antelope stood behind the node in `recordings/i201/s51-01` at 712.9 s: the click hit it
    (Issue #203)."""
    ready.pointer = pointer
    ready.workbench.start_agent()
    until(lambda: any(a.outcome == "rejected" for a in agent_actions(ready)), "never looked")
    ready.workbench.stop_agent(Actor.USER, "test")
    assert set(done(ready)) == {"mouse_move"}
    refused = [a for a in agent_actions(ready) if a.outcome == "rejected"]
    assert {a.reason for a in refused} == {Reason.SITUATION_CHANGED.value}
    matched = match(ready.audit.records, ready.decisions.records, decider=Issuer.AGENT)
    assert matched.clean


def test_a_node_done_is_recorded_at_once_and_its_clip_saved_behind(ready: WorkbenchRig) -> None:
    ready.live = True  # frames keep coming while the clip waits for its "after" part
    view = ready.workbench.get_state()
    assert view.frame is not None
    record = ready.workbench.agent_decision(
        DecisionKind.NODE_DONE,
        view.snapshot.snapshot_id,
        "the tin node is used up",
        "node_done: test",
        frames=(view.frame.meta.frame_id,),
        cited=[view.frame],
    )
    assert ready.decisions.records[-1] == record
    assert record.decider is Issuer.AGENT
    ready.workbench.wait_for_evidence()
    clip = clip_dir(ready.config.frames_dir, ready.workbench.run_id, record.decision_id)
    assert (clip / "clip.json").is_file()
    assert ready.workbench.agent_status().evidence_problem is None


# --- entry points: MCP and the page -------------------------------------------------------------


def test_the_mcp_tools_start_and_stop_the_agent(client: TestClient, ready: WorkbenchRig) -> None:
    started = call_mcp(client, "tools/call", {"name": "start_agent", "arguments": {}})
    assert not started.get("isError"), started
    assert started["structuredContent"]["running"]
    clicked(ready)
    again = call_mcp(client, "tools/call", {"name": "start_agent", "arguments": {}})
    assert again.get("isError")  # one at a time
    stopped = call_mcp(client, "tools/call", {"name": "stop_agent", "arguments": {}})
    assert stopped["structuredContent"]["outcome"] == "stopped"
    status = call_mcp(client, "tools/call", {"name": "get_status", "arguments": {}})
    assert status["structuredContent"]["agent"]["nodes_done"] == 0


def test_without_a_detector_the_agent_cannot_start(rig: WorkbenchRig) -> None:
    workbench = Workbench(
        rig.eyes,
        rig.controller,
        rig.config.screenshot_dir,
        rig.decisions,
        frames_dir=rig.config.frames_dir,
        recordings_dir=rig.config.recordings_dir,
        avatars_dir=rig.config.avatars_dir,
        zones_dir=rig.config.zones_dir,
        authorisations=AuthorisationLog(rig.config.authorisations_dir),
        background=False,
        no_detector="no detect group",
    )
    with pytest.raises(AgentUnavailableError, match="no detect group"):
        workbench.start_agent()
    assert workbench.agent_status().available is False


def test_the_page_starts_the_agent_only_with_its_token(
    client: TestClient, ready: WorkbenchRig
) -> None:
    page = client
    if True:
        token = page.get("/").text.split('"X-AGL-CSRF": "')[1].split('"')[0]
        refused = page.post("/agent/start", headers={"origin": BASE_URL})
        assert refused.status_code == 403
        assert ready.workbench.agent.status() is None
        started = page.post(
            "/agent/start", headers={"origin": BASE_URL, "x-agl-csrf": token, "hx-request": "true"}
        )
        assert started.status_code == 200, started.text
        clicked(ready)
        stopped = page.post("/agent/stop", headers={"origin": BASE_URL})
        assert stopped.status_code == 200
        assert "已停止" in stopped.text
        assert "规则 agent" in page.get("/").text


@pytest.mark.parametrize(("self_defence", "minutes"), [(False, 5), (True, None)])
def test_a_run_that_only_fights_needs_self_defence_and_a_length(
    ready: WorkbenchRig, self_defence: bool, minutes: int | None
) -> None:
    with pytest.raises(ValueError, match="only fights"):
        ready.workbench.start_agent(self_defence, minutes, fights_only=True)
    assert not ready.workbench.agent_status().running
