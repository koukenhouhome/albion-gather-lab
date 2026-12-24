"""Marking a frame as misjudged on the live page (Issue #79)."""

import csv
import html
import threading
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from agl_agent.state import GAME_TREE, VISIBLE
from agl_agent.state_eval.labels import leaf_paths
from agl_io.capture import Pixels
from agl_io.testing import GEOMETRY, make_frame
from agl_workbench import flags
from agl_workbench.flags import FLAG_COLUMNS, FLAGS_FILE, FlagStore, leaf_states
from agl_workbench.live import HELD_KEPT, HOLD_S, LOOKS_KEPT, WATCH_IDLE_S, LiveMonitor
from agl_workbench.recorder import MAX_NOTE_CHARS, TARGETS
from agl_workbench.testing import BASE_URL, RUN_ID, WorkbenchRig
from agl_workbench.web import TOKEN_HEADER

Send = Callable[..., Any]


@pytest.fixture
def send(client: TestClient) -> Send:
    """POST a form as our own page does."""
    page = client.get("/").text
    start = page.index('"X-AGL-CSRF": "') + len('"X-AGL-CSRF": "')
    token = page[start : page.index('"', start)]

    def post(path: str, **form: str | int) -> Any:
        headers = {TOKEN_HEADER: token, "origin": BASE_URL, "hx-request": "true"}
        return client.post(path, data=form, headers=headers)

    return post


def picture(seed: int) -> Pixels:
    shape = (GEOMETRY.height, GEOMETRY.width, 4)
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def look_at(rig: WorkbenchRig, client: TestClient, pixels: Pixels | None = None) -> None:
    rig.push(pixels=pixels)
    assert client.get("/live/state").status_code == 200


def rows(rig: WorkbenchRig) -> list[dict[str, str]]:
    path = rig.config.flags_dir / RUN_ID / FLAGS_FILE
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


# --- criterion 1: the form ----------------------------------------------------------------------


def test_the_form_offers_the_trees_leaf_states_and_none(
    rig: WorkbenchRig, client: TestClient, send: Send
) -> None:
    rig.see_game()
    assert 'data-frame="0"' in client.get("/live/state").text
    form = send("/live/flag/open", frame=0)
    assert form.status_code == 200
    for state in leaf_states(TARGETS):
        assert f'<option value="{state}">' in form.text
    assert '<option value="none">' in form.text
    assert '<option value="in_game">' not in form.text  # not a label: a layer lies below it
    assert "visible &gt; unknown" in form.text
    assert 'src="/live/thumb.jpg?frame=0"' in form.text


def test_the_choices_are_the_labels_a_dataset_accepts() -> None:
    visible = next(state for state in GAME_TREE.root.states if state.name == VISIBLE)
    assert visible.below is not None
    assert {tuple(s.split("/")) for s in leaf_states(TARGETS)} == leaf_paths(visible.below)


# --- criteria 2 and 3: the frame and the row ----------------------------------------------------


def test_the_frame_on_the_page_is_saved_however_long_the_note_takes(
    rig: WorkbenchRig, client: TestClient, send: Send
) -> None:
    rig.see_game()
    marked = picture(1)
    look_at(rig, client, marked)
    assert send("/live/flag/open", frame=1).status_code == 200
    for _ in range(LOOKS_KEPT + 5):  # the page goes on while the user types
        look_at(rig, client)
    rig.clock.advance(HOLD_S)
    done = send("/live/flag", frame=1, expected="in_game/gathering", note="读条, 刚开始\n第二行")
    assert done.status_code == 200, done.text
    assert "已保存第 1 帧" in done.text
    saved = cv2.imread(str(rig.config.flags_dir / RUN_ID / "f1.png"))
    assert saved is not None
    assert np.array_equal(saved, marked[..., :3])
    (row,) = rows(rig)
    assert tuple(row) == FLAG_COLUMNS
    assert row["file"] == "f1.png"
    assert (row["run_id"], row["frame_id"]) == (RUN_ID, "1")
    assert (row["judged"], row["expected"]) == ("unknown", "in_game/gathering")
    assert row["note"] == "读条, 刚开始 第二行"
    assert row["tree_version"] == str(GAME_TREE.version)
    for column in ("captured_local", "flagged_local"):
        assert datetime.fromisoformat(row[column]).tzinfo is None


def test_a_frame_no_longer_in_memory_is_refused(
    rig: WorkbenchRig, client: TestClient, send: Send
) -> None:
    rig.see_game()
    client.get("/live/state")
    for _ in range(LOOKS_KEPT):
        look_at(rig, client)
    refused = send("/live/flag/open", frame=0)
    assert refused.status_code == 409
    assert "已经不在内存里" in refused.text
    assert "<form" not in refused.text
    # Saving without holding it first is refused as well, even for the newest frame.
    assert send("/live/flag", frame=LOOKS_KEPT, expected="login").status_code == 409
    assert not rig.config.flags_dir.exists()


def test_a_hold_ends_after_ten_minutes(rig: WorkbenchRig, client: TestClient, send: Send) -> None:
    rig.see_game()
    client.get("/live/state")
    send("/live/flag/open", frame=0)
    rig.clock.advance(HOLD_S + 1)
    refused = send("/live/flag", frame=0, expected="login")
    assert refused.status_code == 409
    assert "没有改存别的帧" in refused.text
    assert not rig.config.flags_dir.exists()


def test_only_a_few_frames_are_held(rig: WorkbenchRig) -> None:
    live = LiveMonitor(rig.workbench)
    rig.see_game()
    live.view()
    for _ in range(HELD_KEPT):
        rig.push()
        live.view()
    for frame_id in range(HELD_KEPT + 1):
        assert live.hold(frame_id) is not None
    assert live.held(0) is None
    assert live.held(1) is not None
    live.release(1)
    assert live.held(1) is None


def test_the_raw_frames_are_let_go_when_the_watcher_stops(rig: WorkbenchRig) -> None:
    live = LiveMonitor(rig.workbench)
    rig.see_game()
    live.view()
    assert live.hold(0) is not None
    rig.clock.advance(WATCH_IDLE_S + 1)
    assert not live.watch_once()
    assert live.thumbnail() is None
    assert live.held(0) is None


@pytest.mark.parametrize(
    ("expected", "note", "message"),
    [
        ("", "", "请选择正确的状态"),
        ("in_game", "", "请选择正确的状态"),
        ("gather_bar_rail", "", "请选择正确的状态"),
        ("none", "  ", "要写备注"),
        ("login", "x" * (MAX_NOTE_CHARS + 1), "备注最多"),
    ],
)
def test_a_form_that_cannot_be_saved_stays_open(
    rig: WorkbenchRig, client: TestClient, send: Send, expected: str, note: str, message: str
) -> None:
    rig.see_game()
    client.get("/live/state")
    send("/live/flag/open", frame=0)
    refused = send("/live/flag", frame=0, expected=expected, note=note)
    assert refused.status_code == 422
    assert message in refused.text
    assert f'value="{note}"' in refused.text  # what was typed is still there
    assert not rig.config.flags_dir.exists()
    assert send("/live/flag", frame=0, expected="none", note="断线提示").status_code == 200


def test_a_second_mark_of_a_frame_adds_a_row(
    rig: WorkbenchRig, client: TestClient, send: Send
) -> None:
    rig.see_game()
    client.get("/live/state")
    for state in ("login", "loading"):
        send("/live/flag/open", frame=0)
        assert send("/live/flag", frame=0, expected=state).status_code == 200
    assert [row["expected"] for row in rows(rig)] == ["login", "loading"]


def test_a_failed_write_leaves_nothing_and_keeps_the_form(
    rig: WorkbenchRig, client: TestClient, send: Send, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.see_game()
    client.get("/live/state")
    send("/live/flag/open", frame=0)

    def locked(*_: Any) -> None:
        raise PermissionError("flags.csv is open in another program")

    with monkeypatch.context() as patch:
        patch.setattr(FlagStore, "_append", locked)
        failed = send("/live/flag", frame=0, expected="login", note="kept")
    assert failed.status_code == 409
    assert "没有保存" in failed.text
    assert 'value="kept"' in failed.text
    assert not (rig.config.flags_dir / RUN_ID / "f0.png").exists()
    assert send("/live/flag", frame=0, expected="login").status_code == 200


def test_a_cut_off_row_is_taken_back(
    rig: WorkbenchRig, client: TestClient, send: Send, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.see_game()
    client.get("/live/state")
    send("/live/flag/open", frame=0)
    send("/live/flag", frame=0, expected="login")
    whole = flags.append_bytes

    def disk_full(path: Path, data: bytes) -> None:
        whole(path, data[: len(data) // 2])
        raise OSError("no space left on device")

    send("/live/flag/open", frame=0)
    with monkeypatch.context() as patch:
        patch.setattr(flags, "append_bytes", disk_full)
        assert send("/live/flag", frame=0, expected="loading").status_code == 409
    assert (rig.config.flags_dir / RUN_ID / "f0.png").exists()  # the first mark still needs it
    assert send("/live/flag", frame=0, expected="none", note="again").status_code == 200
    assert [row["expected"] for row in rows(rig)] == ["login", "none"]


def test_the_list_of_marks_does_not_wait_for_a_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FlagStore(tmp_path, RUN_ID, TARGETS)
    writing, go_on = threading.Event(), threading.Event()

    def slow(path: Path, data: bytes) -> None:
        writing.set()
        assert go_on.wait(10)

    monkeypatch.setattr(flags, "append_bytes", slow)
    now = datetime(2026, 12, 24, 12, 0, 0)
    saver = threading.Thread(
        target=lambda: store.save(
            make_frame(1, 1, GEOMETRY),
            judged="unknown",
            tree_version=8,
            captured=now,
            flagged=now,
            expected="login",
            note="",
        )
    )
    reader = threading.Thread(target=lambda: store.recent(5), daemon=True)
    saver.start()
    try:
        assert writing.wait(10)
        reader.start()
        reader.join(5)
        assert not reader.is_alive()
    finally:
        go_on.set()
        saver.join(10)
    assert [flag.frame_id for flag in store.recent(5)] == [1]


# --- criterion 4: only our own page may write ---------------------------------------------------


@pytest.mark.parametrize("path", ["/live/flag/open", "/live/flag/cancel", "/live/flag"])
def test_marking_needs_the_page_token_and_our_origin(
    rig: WorkbenchRig, client: TestClient, send: Send, path: str
) -> None:
    rig.see_game()
    client.get("/live/state")
    send("/live/flag/open", frame=0)
    form = {"frame": "0", "expected": "login"}
    for headers in ({"origin": BASE_URL}, {"origin": BASE_URL, TOKEN_HEADER: "guess"}, {}):
        assert client.post(path, data=form, headers=headers).status_code == 403
    page = client.get("/live").text
    start = page.index('"X-AGL-CSRF": "') + len('"X-AGL-CSRF": "')
    real = page[start : page.index('"', start)]
    for origin in (None, "http://evil.example", "null"):
        headers = {TOKEN_HEADER: real} | ({} if origin is None else {"origin": origin})
        assert client.post(path, data=form, headers=headers).status_code == 403
    assert not rig.config.flags_dir.exists()


@pytest.mark.parametrize("frame", ["", "-1", "1.5", "../1", "9" * 13])
def test_a_bad_frame_id_is_refused(send: Send, frame: str) -> None:
    assert send("/live/flag/open", frame=frame).status_code == 422


def test_marking_touches_neither_the_stop_nor_the_lease_nor_the_input(
    rig: WorkbenchRig, client: TestClient, send: Send
) -> None:
    rig.see_game()
    client.get("/live/state")
    before = rig.workbench.input_status()
    audited = len(rig.audit.records)
    send("/live/flag/open", frame=0)
    send("/live/flag", frame=0, expected="login")
    after = rig.workbench.input_status()
    assert (after.emergency_stopped, after.lease_holder) == (
        before.emergency_stopped,
        before.lease_holder,
    )
    assert len(rig.audit.records) == audited


# --- criterion 5: the last marks and their frame pages -------------------------------------------


def test_the_page_lists_the_marks_with_links_that_show_the_frame(
    rig: WorkbenchRig, client: TestClient, send: Send
) -> None:
    rig.see_game()
    client.get("/live/state")
    send("/live/flag/open", frame=0)
    send("/live/flag", frame=0, expected="none", note="<b>断线</b>")
    page = client.get("/live").text
    assert "最近的标记" in page
    assert html.escape("<b>断线</b>") in page
    assert f'href="/frames/{RUN_ID}/0"' in page
    frame = client.get(f"/frames/{RUN_ID}/0")
    assert "这一帧没有存盘" not in frame.text
    assert "无损 PNG" in frame.text
    image = client.get(f"/frames/{RUN_ID}/0/image")
    assert image.status_code == 200
    assert image.content == (rig.config.flags_dir / RUN_ID / "f0.png").read_bytes()
    assert client.get(f"/frames/{RUN_ID}/0/thumb.jpg").status_code == 200


def test_cancelling_lets_the_frame_go(rig: WorkbenchRig, client: TestClient, send: Send) -> None:
    rig.see_game()
    client.get("/live/state")
    send("/live/flag/open", frame=0)
    assert "<form" not in send("/live/flag/cancel", frame=0).text
    assert send("/live/flag", frame=0, expected="login").status_code == 409


# --- criterion 7: marking from the timeline ------------------------------------------------------


def test_the_timeline_offers_to_mark_what_is_still_in_memory(
    rig: WorkbenchRig, client: TestClient, send: Send
) -> None:
    rig.see_game()
    client.get("/live/state")
    hud = np.zeros((GEOMETRY.height, GEOMETRY.width, 4), dtype=np.uint8)
    hud[20:40, 90:190, :3] = (170, 205, 230)
    look_at(rig, client, hud)  # one second of something else
    look_at(rig, client)
    fragment = client.get("/live/state").text
    assert all(f'id="mark-{frame_id}"' in fragment for frame_id in (0, 1, 2))
    assert "visible &gt; in_game &gt; operable" in send("/live/flag/open", frame=1).text
    send("/live/flag", frame=1, expected="login")
    assert rows(rig)[0]["judged"] == "in_game/operable"
    for _ in range(LOOKS_KEPT - 1):
        look_at(rig, client)
    fragment = client.get("/live/state").text
    assert 'id="mark-1"' not in fragment
    assert 'id="mark-2"' in fragment
