"""The live page: the state tree once a second, read only (Issue #67)."""

from typing import Any

import cv2
import numpy as np
from fastapi.testclient import TestClient
from markupsafe import escape

from agl_agent.state import GAME_TREE, Layer, Scene
from agl_workbench.live import THUMB_SIZE, TIMELINE_S, LiveMonitor, value_text
from agl_workbench.service import SNAPSHOTS_KEPT
from agl_workbench.testing import WorkbenchRig, call_mcp, ready_to_act

CLICK = {"action_type": "mouse_click", "at": {"x": 960, "y": 540}}


def layer_named(name: str) -> Layer[Scene]:
    stack = [GAME_TREE.root]
    while stack:
        layer = stack.pop()
        if layer.name == name:
            return layer
        stack.extend(state.below for state in layer.states if state.below is not None)
    raise AssertionError(f"no layer {name}")


def act(client: TestClient, snapshot_id: str) -> dict[str, Any]:
    arguments = {
        "action": CLICK,
        "snapshot_id": snapshot_id,
        "decision": "click the tin ore node",
        "reason": "One node in reach, nothing in the way.",
        "observe_after_ms": 0,
    }
    result = call_mcp(client, "tools/call", {"name": "act", "arguments": arguments})
    assert not result.get("isError"), result
    return result["structuredContent"]


# --- criterion 1: what the page shows ----------------------------------------------------------


def test_the_page_polls_the_fragment_every_second(rig: WorkbenchRig, client: TestClient) -> None:
    rig.see_game()
    page = client.get("/live")
    assert page.status_code == 200
    assert 'hx-get="/live/state" hx-trigger="every 1s"' in page.text
    assert 'href="/live"' in client.get("/").text


def test_the_fragment_shows_path_elements_thresholds_and_frame(
    rig: WorkbenchRig, client: TestClient
) -> None:
    rig.see_game()
    html = client.get("/live/state").text
    view = LiveMonitor(rig.workbench).view()
    assert view.path.startswith("visible > ")
    assert escape(view.path) in html
    assert f"状态树版本</dt>\n      <dd>{GAME_TREE.version}</dd>" in html
    assert "#0，" in html  # the frame id, then its wall-clock time
    assert 'src="/live/thumb.jpg?frame=0"' in html
    assert "判断耗时" in html
    # Every element of the client layer is listed with its threshold; none is named here, so a
    # new tree version needs no change.
    for state in layer_named("client").states:
        assert f'<th scope="rowgroup" rowspan="{len(state.elements)}">' in html
        for element in state.elements:
            assert element.name in html
            assert element.threshold is not None
            assert escape(element.threshold) in html


def test_rows_follow_the_tree(rig: WorkbenchRig) -> None:
    rig.see_game()
    view = LiveMonitor(rig.workbench).view()
    window, client_layer = view.layers[:2]
    assert (window.name, window.state) == ("window", "visible")
    assert [state.name for state in window.states] == ["no_window", "minimized", "visible"]
    assert [state.chosen for state in window.states] == [False, False, True]
    assert client_layer.name == "client"
    shown = window.states[2].elements[0]
    assert (shown.name, shown.passed, shown.threshold) == ("game_window_shown", True, "-")
    assert "shown=true" in shown.value


def test_the_thumbnail_is_a_small_jpeg_of_the_frame(rig: WorkbenchRig, client: TestClient) -> None:
    assert client.get("/live/thumb.jpg").status_code == 404  # nothing looked at yet
    rig.see_game()
    client.get("/live/state")
    response = client.get("/live/thumb.jpg?frame=0")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.headers["x-frame-id"] == "0"
    image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
    assert image is not None
    assert (image.shape[1], image.shape[0]) == THUMB_SIZE


def test_without_a_window_the_page_says_so(rig: WorkbenchRig, client: TestClient) -> None:
    html = client.get("/live/state").text
    assert "没有画面" in html
    assert "no_window" in html
    assert "thumb.jpg" not in html


def test_an_undecided_layer_reads_unknown(rig: WorkbenchRig) -> None:
    rig.see_game()  # a gradient: no login banner, no HUD, no loading bars
    view = LiveMonitor(rig.workbench).view()
    assert view.path == "visible > unknown"
    assert view.layers[1].state is None


def test_a_frame_that_stops_coming_grows_old(rig: WorkbenchRig) -> None:
    live = LiveMonitor(rig.workbench)
    rig.see_game()
    first = live.view()
    rig.clock.advance(5)  # capture stalled: no new frame, the same look is reused
    later = live.view()
    assert later.frame_id == first.frame_id
    assert first.frame_age_ms is not None
    assert later.frame_age_ms is not None
    assert later.frame_age_ms - first.frame_age_ms == 5000


def test_the_page_is_local_only_like_the_others(client: TestClient) -> None:
    assert client.get("/live/state", headers={"host": "evil.example"}).status_code == 421


# --- criterion 2: watching keeps Claude's snapshots ---------------------------------------------


def test_watching_does_not_push_out_the_snapshot_act_names(
    rig: WorkbenchRig, client: TestClient
) -> None:
    snapshot_id = ready_to_act(rig)
    for _ in range(SNAPSHOTS_KEPT * 3):  # a page open for half a minute, one new frame a second
        rig.push()
        assert client.get("/live/state").status_code == 200
        assert client.get("/live/thumb.jpg").status_code == 200
    result = act(client, snapshot_id)
    assert result["outcome"] == "executed", result
    assert result["snapshot_id"] == snapshot_id


def test_a_peek_keeps_no_snapshot_and_pins_no_frame(rig: WorkbenchRig, client: TestClient) -> None:
    snapshot_id = ready_to_act(rig)
    pinned = rig.workbench.get_state().snapshot.frame
    assert pinned is not None
    for _ in range(SNAPSHOTS_KEPT * 2):
        rig.push()
        rig.workbench.peek_state()
    # The pinned frame is still findable although many newer frames were looked at.
    assert rig.eyes.frame(pinned) is not None
    assert act(client, snapshot_id)["outcome"] == "executed"


def test_the_same_frame_is_judged_once(rig: WorkbenchRig) -> None:
    rig.see_game()
    first = rig.workbench.peek_state()
    assert rig.workbench.peek_state() is first
    rig.push()
    assert rig.workbench.peek_state() is not first


def test_a_change_of_the_window_alone_is_seen(rig: WorkbenchRig) -> None:
    rig.see_game()
    first = rig.workbench.peek_state()
    for window in rig.windows.windows.values():
        window.minimized = True
    second = rig.workbench.peek_state()
    assert second is not first
    assert second.result.states == ("minimized",)
    assert second.frame is None


# --- the timeline -------------------------------------------------------------------------------


def test_the_timeline_lists_changes_newest_first(rig: WorkbenchRig) -> None:
    live = LiveMonitor(rig.workbench)
    rig.see_game()
    live.view()
    rig.push()
    live.view()  # same path: no new entry
    for window in rig.windows.windows.values():
        window.minimized = True
    rig.clock.advance(2)
    view = live.view()
    assert [change.path for change in view.changes] == ["minimized", "visible > unknown"]
    assert [change.frame_id for change in view.changes] == [None, 0]


def test_the_timeline_forgets_changes_older_than_a_minute(rig: WorkbenchRig) -> None:
    live = LiveMonitor(rig.workbench)
    rig.see_game()
    live.view()
    for window in rig.windows.windows.values():
        window.minimized = True
    live.view()
    rig.clock.advance(TIMELINE_S + 1)
    rig.close_game()
    view = live.view()
    assert [change.path for change in view.changes] == ["no_window"]


def test_the_state_in_force_stays_however_old(rig: WorkbenchRig) -> None:
    live = LiveMonitor(rig.workbench)
    live.view()
    rig.clock.advance(TIMELINE_S * 5)
    rig.windows.processes = {}  # a new probe, same path
    assert [change.path for change in live.view().changes] == ["no_window"]


# --- values -------------------------------------------------------------------------------------


def test_values_read_on_one_line() -> None:
    assert value_text(0.5) == "0.5"
    assert value_text(None) == "-"
    assert value_text(True) == "true"
    assert value_text({"shown": True, "client_size": [1920, 1080]}) == (
        "shown=true, client_size=[1920, 1080]"
    )
    assert value_text("x") == "x"
