"""The live page: the state tree once a second, read only (Issue #67)."""

import re
import threading
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from markupsafe import escape

from agl_agent.state import GAME_TREE, Layer, Scene
from agl_agent.state.screen import NAME_PLATE, TARGET_PLATE
from agl_agent.zone import CONFIRM_LOOKS, ZONE_LINE_RECT
from agl_agent.zone.testing import draw_zone
from agl_io.capture import Pixels
from agl_io.testing import GEOMETRY
from agl_workbench.live import (
    LOOKS_KEPT,
    PAUSED,
    THUMB_SIZE,
    TIMELINE_S,
    WATCH_IDLE_S,
    LiveMonitor,
    feature_values,
    margin,
    value_text,
)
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
    assert re.search(r'hx-get="/live/state"\s+hx-trigger="every 1s"', page.text)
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


def test_the_timeline_forgets_old_changes(rig: WorkbenchRig) -> None:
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


# --- the watcher (Issue #80, criterion 6) -------------------------------------------------------


def minimize(rig: WorkbenchRig, minimized: bool = True) -> None:
    for window in rig.windows.windows.values():
        window.minimized = minimized


def test_changes_are_noted_while_the_page_is_closed(rig: WorkbenchRig) -> None:
    live = LiveMonitor(rig.workbench)
    rig.see_game()
    live.view()  # the page was open once
    rig.clock.advance(60)
    minimize(rig)
    assert live.watch_once()
    rig.clock.advance(60)
    minimize(rig, False)
    rig.push()
    assert live.watch_once()
    paths = [change.path for change in live.view().changes]
    assert paths == ["visible > unknown", "minimized", "visible > unknown"]


def test_the_watcher_leaves_the_look_to_an_open_page(rig: WorkbenchRig) -> None:
    live = LiveMonitor(rig.workbench)
    rig.see_game()
    live.view()
    rig.clock.advance(0.5)
    rig.push()
    assert live.watch_once()
    assert live.thumbnail(1) is None  # the page looked half a second ago
    rig.clock.advance(0.5)
    assert live.watch_once()
    assert live.thumbnail(1) is not None


def test_the_watcher_stops_when_nobody_asks_and_says_so(rig: WorkbenchRig) -> None:
    live = LiveMonitor(rig.workbench)
    assert not live.watch_once()  # nobody has asked yet
    rig.see_game()
    live.view()
    rig.clock.advance(WATCH_IDLE_S)
    assert live.watch_once()
    rig.clock.advance(1)
    assert not live.watch_once()
    changes = live.view().changes  # asking again starts a new entry, even on the same frame
    assert [change.path for change in changes] == ["visible > unknown", PAUSED, "visible > unknown"]


def test_a_failing_look_does_not_end_the_watcher(
    rig: WorkbenchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    live = LiveMonitor(rig.workbench)
    rig.see_game()
    live.view()
    rig.clock.advance(2)

    def broken() -> None:
        raise RuntimeError("the tree broke")

    monkeypatch.setattr(rig.workbench, "peek_state", broken)
    assert live.watch_once()


def test_the_watcher_thread_starts_with_the_first_request_and_ends_on_close(
    rig: WorkbenchRig,
) -> None:
    def watchers() -> int:
        return sum(t.name == "agl-live-watcher" for t in threading.enumerate())

    live = LiveMonitor(rig.workbench, background=True)
    assert watchers() == 0
    live.view()
    live.view()
    assert watchers() == 1
    live.close()
    assert watchers() == 0
    live.view()
    assert watchers() == 0


def test_a_thumbnail_is_of_the_frame_asked_for_or_missing(
    rig: WorkbenchRig, client: TestClient
) -> None:
    rig.see_game()
    for _ in range(LOOKS_KEPT):
        client.get("/live/state")
        rig.push()
    first = client.get("/live/thumb.jpg?frame=0")
    assert (first.status_code, first.headers["x-frame-id"]) == (200, "0")
    client.get("/live/state")  # one look too many for frame 0
    assert client.get("/live/thumb.jpg?frame=0").status_code == 404


# --- the regions, the margins and the folding (Issue #80, criteria 1, 3, 4 and 5) ----------------


def with_hud() -> Pixels:
    """The name plate on black: operable."""
    image = np.zeros((GEOMETRY.height, GEOMETRY.width, 4), dtype=np.uint8)
    image[20:40, 90:190, :3] = (170, 205, 230)
    return image


def test_the_boxes_are_the_trees_own_regions(rig: WorkbenchRig, client: TestClient) -> None:
    rig.see_game()
    rig.push(pixels=with_hud())
    view = LiveMonitor(rig.workbench).view()
    assert view.path == "visible > in_game > operable"
    boxes = {box.feature: box for box in view.boxes}
    assert boxes["hud_name_plate"].rects == NAME_PLATE.rects
    assert boxes["hud_name_plate"].seen
    # `not_engaged` passes here, but the plate itself is not there: grey.
    assert boxes["target_name_plate"].rects == TARGET_PLATE.rects
    assert not boxes["target_name_plate"].seen
    assert len(boxes) == 14
    areas = [sum(r.width * r.height for r in box.rects) for box in view.boxes]
    assert areas == sorted(areas, reverse=True)
    html = client.get("/live/state").text
    assert 'viewBox="0 0 1920 1080"' in html
    assert '<g class="region seen" data-features="hud_name_plate">' in html
    assert '<g class="region unseen" data-features="target_name_plate">' in html
    assert 'id="show-regions"' in client.get("/live").text


def test_the_line_with_the_zone_is_drawn_and_read_out(
    rig: WorkbenchRig, client: TestClient
) -> None:
    rig.see_game()
    for _ in range(CONFIRM_LOOKS):
        rig.clock.advance(0.5)
        rig.push(pixels=draw_zone("Fractured Ground", 0))
        rig.workbench.zones.look_once()
    zone = LiveMonitor(rig.workbench).view().zone
    assert zone is not None
    assert (zone.rect, zone.seen) == (ZONE_LINE_RECT, True)
    assert zone.text.startswith("Fractured Ground（等级 3）")
    html = client.get("/live/state").text
    assert '<g class="region seen" data-features="zone_line">' in html
    assert "当前地图：Fractured Ground（等级 3）" in html


def test_a_picture_without_the_line_leaves_its_box_grey(rig: WorkbenchRig) -> None:
    rig.see_game()
    rig.push(pixels=with_hud())
    rig.workbench.zones.look_once()
    zone = LiveMonitor(rig.workbench).view().zone
    assert zone is not None
    assert not zone.seen
    assert zone.text.startswith("未知：")


def test_a_layer_not_reached_has_no_boxes(rig: WorkbenchRig) -> None:
    rig.see_game()  # unknown at the client layer
    features = {box.feature for box in LiveMonitor(rig.workbench).view().boxes}
    assert "login_banner" in features
    assert "gather_bar_rail" not in features


def test_a_row_names_the_regions_it_reads_gates_included(rig: WorkbenchRig) -> None:
    rig.see_game()
    rig.push(pixels=with_hud())
    engaged = next(
        s for s in LiveMonitor(rig.workbench).view().layers[2].states if s.name == "engaged"
    )
    assert engaged.elements[0].regions == (
        "target_name_plate",
        "hud_name_plate",
        "left_panel",
        "combat_glow",
    )


def test_only_the_state_gone_into_is_unfolded(rig: WorkbenchRig, client: TestClient) -> None:
    rig.see_game()
    rig.push(pixels=with_hud())
    view = LiveMonitor(rig.workbench).view()
    unfolded = [s.name for layer in view.layers for s in layer.states if s.expanded]
    assert unfolded == ["visible", "in_game", "operable"]
    html = client.get("/live/state").text
    assert html.count("folded") == sum(len(layer.states) for layer in view.layers) - 3


def test_states_that_hold_in_an_unknown_layer_are_unfolded(rig: WorkbenchRig) -> None:
    image = with_hud()
    image[330:410, 790:1130, :3] = (0, 11, 46)  # the login banner under the HUD: two states
    rig.see_game()
    rig.push(pixels=image)
    client_layer = LiveMonitor(rig.workbench).view().layers[1]
    assert client_layer.state is None
    assert [s.name for s in client_layer.states if s.expanded] == ["login", "in_game"]


def test_the_margin_is_scaled_by_absent_and_present() -> None:
    # NAME_PLATE: absent 0.12, threshold 0.5, present 0.83
    assert margin(NAME_PLATE, 0.5).percent == 0
    assert margin(NAME_PLATE, 0.83).percent == 100
    assert margin(NAME_PLATE, 1.0).percent == 100
    assert margin(NAME_PLATE, 0.12).percent == -100
    assert margin(NAME_PLATE, 0.31).percent == -50
    close = margin(NAME_PLATE, 0.52)
    assert (close.held, close.near) == (True, True)
    assert not margin(NAME_PLATE, 0.8).near


def test_only_mark_buttons_have_the_mark_class(rig: WorkbenchRig, client: TestClient) -> None:
    # live.js takes a click on anything of class `mark` as "mark this frame".
    rig.see_game()
    rig.push(pixels=with_hud())
    fragment = client.get("/live/state").text
    marked = re.findall(r'<(\w+)[^>]*class="mark[ "][^>]*>', fragment)
    assert marked
    assert set(marked) == {"button"}
    assert 'class="zero"' in fragment


def test_feature_values_come_from_numbers_only() -> None:
    both = (NAME_PLATE, TARGET_PLATE)
    assert feature_values((NAME_PLATE,), 0.4) == {"hud_name_plate": 0.4}
    assert feature_values(both, {"hud_name_plate": 0.4, "target_name_plate": 0}) == {
        "hud_name_plate": 0.4,
        "target_name_plate": 0.0,
    }
    assert feature_values(both, {"client_size": [1280, 720], "calibrated": False}) == {}
    assert feature_values((), {"shown": True}) == {}


# --- values -------------------------------------------------------------------------------------


def test_values_read_on_one_line() -> None:
    assert value_text(0.5) == "0.5"
    assert value_text(None) == "-"
    assert value_text(True) == "true"
    assert value_text({"shown": True, "client_size": [1920, 1080]}) == (
        "shown=true, client_size=[1920, 1080]"
    )
    assert value_text("x") == "x"
