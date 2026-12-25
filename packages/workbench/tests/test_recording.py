"""Recordings: one component, three entry points, metadata from the start (Issue #68)."""

import csv
import json
import re
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from agl_agent.state import GAME_TREE
from agl_contracts import FrameMeta, SessionClock
from agl_io.capture import Frame
from agl_io.testing import GEOMETRY, gradient
from agl_workbench import record, web
from agl_workbench.recorder import (
    DISK_CHECK_S,
    FRAME_COLUMNS,
    FRAMES_FILE,
    QUEUE_SIZE,
    RECORDING_FILE,
    TARGETS,
    Recorder,
    RecordingBusyError,
    RecordingError,
    RecordingManifest,
    RecordingParams,
    StopReason,
    Via,
)
from agl_workbench.status import RecordingStatus
from agl_workbench.testing import BASE_URL, TOKEN, WorkbenchRig, call_mcp
from agl_workbench.web import TOKEN_HEADER, create_app

GATHERING = "in_game/gathering"


def params(**changes: Any) -> RecordingParams:
    return RecordingParams.model_validate({"target": GATHERING, "session": "s15", **changes})


def manifest(directory: Path) -> RecordingManifest:
    return RecordingManifest.model_validate_json((directory / RECORDING_FILE).read_bytes())


def rows(directory: Path) -> list[dict[str, str]]:
    with (directory / FRAMES_FILE).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


@pytest.fixture
def seen(rig: WorkbenchRig) -> WorkbenchRig:
    rig.see_game()
    return rig


def record_frames(rig: WorkbenchRig, count: int) -> None:
    """`count` new frames, each sampled and written, 0.25 s apart."""
    for _ in range(count):
        rig.clock.advance(0.25)
        rig.push()
        rig.workbench.recorder.tick()
        rig.workbench.recorder.drain()


# --- targets (criterion 2) ----------------------------------------------------------------------


def test_targets_come_from_the_tree_below_the_window_layer() -> None:
    assert GATHERING in TARGETS.states
    assert "in_game" in TARGETS.states
    assert "login" in TARGETS.states
    assert "gather_bar_rail" in TARGETS.elements
    assert not {"no_window", "minimized", "visible"} & set(TARGETS.states)
    assert "game_window_shown" not in TARGETS.elements
    assert len(set(TARGETS.elements)) == len(TARGETS.elements)


def test_an_unknown_target_is_refused_with_the_choices(seen: WorkbenchRig) -> None:
    with pytest.raises(RecordingError, match=r"unknown target 'gathering'.*in_game/gathering"):
        seen.workbench.start_recording(params(target="gathering"), Via.MCP)
    assert seen.workbench.recording_status().active is None


def test_none_needs_a_note(seen: WorkbenchRig) -> None:
    with pytest.raises(RecordingError, match="needs a note"):
        seen.workbench.start_recording(params(target="none", note="  "), Via.MCP)
    segment = seen.workbench.start_recording(params(target="none", note="mount summon"), Via.MCP)
    assert manifest(Path(segment.directory)).target_kind == "none"


def test_an_element_can_be_the_target(seen: WorkbenchRig) -> None:
    segment = seen.workbench.start_recording(params(target="gather_bar_rail"), Via.MCP)
    assert manifest(Path(segment.directory)).target_kind == "element"


@pytest.mark.parametrize(
    "changes",
    [
        {"session": ""},
        {"session": "S15"},
        {"session": "../x"},
        {"fps": 11},
        {"fps": 0},
        {"max_minutes": 0},
    ],
)
def test_bad_parameters_are_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="validation error"):
        params(**changes)


# --- files and metadata (criterion 2) -----------------------------------------------------------


def test_a_recording_writes_lossless_frames_and_its_metadata(seen: WorkbenchRig) -> None:
    segment = seen.workbench.start_recording(params(note="first try", source="i68"), Via.WEB)
    directory = Path(segment.directory)
    assert directory == seen.config.recordings_dir / "i68" / "s15-01"
    started = manifest(directory)
    assert started.stop_reason is None
    assert started.ended is None
    assert (started.target, started.target_kind, started.note) == (GATHERING, "state", "first try")
    assert (started.run_id, started.commit) == (seen.workbench.run_id, "abc1234")
    assert started.tree_version == GAME_TREE.version
    assert (started.fps, started.max_duration_s, started.started_via) == (4, 1200, Via.WEB)

    pixels = gradient(GEOMETRY.height, GEOMETRY.width)
    record_frames(seen, 3)
    seen.workbench.recorder.tick()  # no new frame: nothing to write
    seen.clock.advance(1)
    ended = seen.workbench.stop_recording(Via.MCP)

    assert (ended.frames_written, ended.frames_dropped, ended.stop_reason) == (3, 0, "requested")
    done = manifest(directory)
    assert done.stop_reason is StopReason.REQUESTED
    assert done.stopped_via is Via.MCP
    assert done.ended is not None
    assert done.ended.monotonic_ns - done.started.monotonic_ns == 1_750_000_000
    assert (done.frames_written, done.frames_dropped, done.samples_without_new_frame) == (3, 0, 1)
    listed = rows(directory)
    assert tuple(listed[0]) == FRAME_COLUMNS
    assert [r["file"] for r in listed] == [f"s15-01-{n:05d}.png" for n in (1, 2, 3)]
    frame_ids = [int(r["frame_id"]) for r in listed]
    assert frame_ids == sorted(frame_ids)
    assert len(set(frame_ids)) == 3
    times = [int(r["monotonic_ns"]) for r in listed]
    assert np.diff(times).tolist() == [250_000_000, 250_000_000]
    picture = cv2.imread(str(directory / listed[0]["file"]), cv2.IMREAD_UNCHANGED)
    assert picture is not None
    assert np.array_equal(picture, pixels[..., :3])


def test_segments_count_up_per_session(seen: WorkbenchRig) -> None:
    names: list[str] = []
    for session in ("s15", "s15", "s16"):
        names.append(seen.workbench.start_recording(params(session=session), Via.MCP).segment)
        seen.workbench.stop_recording(Via.MCP)
    assert names == ["s15-01", "s15-02", "s16-01"]


# --- one at a time (criterion 1) ----------------------------------------------------------------


def test_a_second_start_is_refused_with_the_running_one(seen: WorkbenchRig) -> None:
    seen.workbench.start_recording(params(), Via.WEB)
    with pytest.raises(
        RecordingBusyError,
        match=r"already recording 'in_game/gathering' as s15-01 \(started via web\)",
    ):
        seen.workbench.start_recording(params(target="login"), Via.CLI)
    assert seen.workbench.recording_status().active is not None


def test_stopping_with_nothing_recording_is_refused(seen: WorkbenchRig) -> None:
    with pytest.raises(RecordingError, match="nothing is recording"):
        seen.workbench.stop_recording(Via.WEB)


# --- never in capture's way (criterion 3) -------------------------------------------------------


def test_a_slow_encoder_drops_frames_and_counts_them(seen: WorkbenchRig) -> None:
    seen.workbench.start_recording(params(), Via.MCP)
    for _ in range(QUEUE_SIZE + 2):  # nothing is written meanwhile
        seen.clock.advance(0.25)
        seen.push()
        seen.workbench.recorder.tick()
    segment = seen.workbench.stop_recording(Via.MCP)
    assert (segment.frames_written, segment.frames_dropped) == (QUEUE_SIZE, 2)
    assert manifest(Path(segment.directory)).frames_dropped == 2


class _Frames:
    """A new frame on every look, counting the looks."""

    def __init__(self) -> None:
        self.clock = SessionClock()
        self.looks = 0
        self.pixels = gradient(GEOMETRY.height, GEOMETRY.width)
        self.pixels.flags.writeable = False

    def __call__(self) -> Frame:
        self.looks += 1
        meta = FrameMeta(
            frame_id=self.looks,
            ts=self.clock.stamp(),
            source="fake",
            geometry=GEOMETRY,
        )
        return Frame(meta=meta, pixels=self.pixels)


def test_the_sampler_keeps_its_pace_while_the_encoder_is_stuck(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()

    def stuck(pixels: object, image_format: str) -> bytes:
        release.wait(10)
        return b"png"

    monkeypatch.setattr("agl_workbench.recorder.encode", stuck)
    frames = _Frames()
    recorder = Recorder(tmp_path, frames, run_id="r", commit="c", capture_backend="fake")
    recorder.start(params(fps=10, min_free_gb=0), Via.MCP)
    deadline = time.monotonic() + 5
    while frames.looks < 8 and time.monotonic() < deadline:
        time.sleep(0.02)
    status = recorder.status().active
    assert status is not None
    assert frames.looks >= 8  # about 10 a second although nothing was written
    assert status.frames_written == 0
    assert status.frames_dropped >= frames.looks - QUEUE_SIZE - 2
    release.set()
    ended = recorder.stop(Via.MCP)
    assert ended.frames_written + ended.frames_dropped <= frames.looks
    assert ended.frames_written >= 1


# --- stopping on its own (criterion 4) ----------------------------------------------------------


def test_it_stops_at_the_duration_limit(seen: WorkbenchRig) -> None:
    seen.workbench.start_recording(params(max_minutes=1), Via.MCP)
    record_frames(seen, 2)
    seen.clock.advance(60)
    seen.workbench.recorder.tick()
    status = seen.workbench.recording_status()
    assert status.active is None
    assert status.last is not None
    assert (status.last.stop_reason, status.last.frames_written) == ("max_duration", 2)
    done = manifest(Path(status.last.directory))
    assert done.stop_reason is StopReason.MAX_DURATION
    assert done.stopped_via is None
    assert done.stop_detail == "reached 1 min"


def test_it_refuses_to_start_below_the_disk_floor(seen: WorkbenchRig) -> None:
    seen.free_bytes = 19 * 10**9
    with pytest.raises(RecordingError, match=r"only 19\.0 GB free"):
        seen.workbench.start_recording(params(), Via.MCP)
    assert not any((seen.config.recordings_dir / "manual").iterdir())


def test_it_stops_when_the_disk_fills_up(seen: WorkbenchRig) -> None:
    seen.workbench.start_recording(params(), Via.MCP)
    record_frames(seen, 1)
    seen.free_bytes = 5 * 10**9
    seen.clock.advance(DISK_CHECK_S)
    seen.workbench.recorder.tick()
    last = seen.workbench.recording_status().last
    assert last is not None
    assert last.stop_reason == "low_disk"
    assert last.stop_detail == "5.0 GB free, below the floor of 20 GB"


def test_it_stops_when_the_workbench_closes(seen: WorkbenchRig) -> None:
    seen.workbench.start()
    segment = seen.workbench.start_recording(params(), Via.MCP)
    record_frames(seen, 2)
    seen.workbench.close()
    done = manifest(Path(segment.directory))
    assert (done.stop_reason, done.frames_written) == (StopReason.WORKBENCH_CLOSED, 2)


def test_a_failed_write_ends_the_recording(
    seen: WorkbenchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(pixels: object, image_format: str) -> bytes:
        raise RuntimeError("could not encode a png image")

    seen.workbench.start_recording(params(), Via.MCP)
    monkeypatch.setattr("agl_workbench.recorder.encode", broken)
    record_frames(seen, 1)
    last = seen.workbench.recording_status().last
    assert last is not None
    assert (last.stop_reason, last.frames_written) == ("write_failed", 0)
    assert "could not encode" in (last.stop_detail or "")


# --- the web page (criteria 1 and 5) ------------------------------------------------------------


def page_token(client: TestClient) -> str:
    page = client.get("/").text
    start = page.index('"X-AGL-CSRF": "') + len('"X-AGL-CSRF": "')
    return page[start : page.index('"', start)]


def write(client: TestClient, path: str, token: str | None, origin: str | None, **form: str) -> Any:
    headers = {"hx-request": "true"}
    if token is not None:
        headers[TOKEN_HEADER] = token
    if origin is not None:
        headers["origin"] = origin
    return client.post(path, data=form, headers=headers)


FORM = {"target": GATHERING, "session": "s15", "fps": "4", "max_minutes": "20"}


def test_the_page_starts_and_stops_a_recording(seen: WorkbenchRig, client: TestClient) -> None:
    token = page_token(client)
    started = write(client, "/recording/start", token, BASE_URL, **FORM, note="")
    assert started.status_code == 200, started.text
    assert "已开始" in started.text
    assert "正在录 in_game/gathering" in client.get("/status").text
    busy = write(client, "/recording/start", token, BASE_URL, **FORM)
    assert busy.status_code == 409
    assert "already recording" in busy.text
    stopped = write(client, "/recording/stop", token, BASE_URL)
    assert stopped.status_code == 200
    assert "已停止" in stopped.text
    last = seen.workbench.recording_status().last
    assert last is not None
    assert (last.started_via, last.stop_reason) == ("web", "requested")
    assert 'value="s15"' in client.get("/").text  # the next start suggests the same session


def test_the_page_offers_one_recording_button_at_a_time(
    seen: WorkbenchRig, client: TestClient
) -> None:
    """Issue #77: start only while nothing records, stop and the progress only while it does;
    neither looks like the red stop button."""
    for path, section, start in (
        ("/", '<section class="column recording"', r'<form\s[^>]*class="start-only"'),
        ("/recordings", '<section class="recording"', r'<details class="start-only[^"]*">'),
    ):
        page = client.get(path).text
        form = page[page.index(section) :]
        assert "stop-button" not in form
        assert "recording-active" not in form
        assert re.search(start, form)
        assert re.search(r'class="stop-only"[^>]*>\s*停止录制', form)
    css = (Path(web.__file__).parent / "static" / "workbench.css").read_text("utf-8")
    assert ".recording:has(.recording-active) .start-only" in css
    assert ".recording:not(:has(.recording-active)) .stop-only" in css

    token = page_token(client)
    assert write(client, "/recording/start", token, BASE_URL, **FORM).status_code == 200
    fragment = client.get("/status").text
    assert 'hx-swap-oob="true"' in fragment  # it sits in the other column
    assert "recording-active" in fragment
    assert "<progress" in fragment
    assert "recording-active" in client.get("/").text
    write(client, "/recording/stop", token, BASE_URL)
    assert "recording-active" not in client.get("/status").text


def test_the_page_says_what_is_wrong_with_the_form(seen: WorkbenchRig, client: TestClient) -> None:
    token = page_token(client)
    answer = write(client, "/recording/start", token, BASE_URL, **{**FORM, "session": "S 15"})
    assert answer.status_code == 422
    assert "session" in answer.text
    answer = write(client, "/recording/start", token, BASE_URL, **{**FORM, "target": "none"})
    assert answer.status_code == 422
    assert "needs a note" in answer.text


@pytest.mark.parametrize(
    ("token", "origin"),
    [
        (None, BASE_URL),  # no token
        ("not-the-token", BASE_URL),  # a guessed token
        ("from-the-page", None),  # no Origin: not a browser on our page
        ("from-the-page", "http://evil.example"),  # another site
        ("from-the-page", "null"),
    ],
)
def test_writes_need_the_page_token_and_our_origin(
    seen: WorkbenchRig, client: TestClient, token: str | None, origin: str | None
) -> None:
    real = page_token(client)
    given = real if token == "from-the-page" else token
    for path in ("/recording/start", "/recording/stop"):
        answer = write(client, path, given, origin, **FORM)
        assert answer.status_code == 403, (path, answer.text)
    assert seen.workbench.recording_status() == RecordingStatus(active=None, last=None)
    assert not seen.config.recordings_dir.exists()


def test_a_restarted_workbench_has_a_new_page_token(rig: WorkbenchRig) -> None:
    tokens: list[str] = []
    for _ in range(2):
        with TestClient(create_app(rig.workbench, rig.config), base_url=BASE_URL) as client:
            tokens.append(page_token(client))
    assert tokens[0] != tokens[1]
    assert len(tokens[0]) >= 40


def test_the_stop_button_still_needs_no_token(rig: WorkbenchRig, client: TestClient) -> None:
    rig.monitor.press_hotkey()
    assert client.post("/emergency-stop", headers={"hx-request": "true"}).status_code == 200
    assert rig.workbench.status().input.emergency_stopped


# --- MCP and the command line (criterion 1) -----------------------------------------------------


def tool(client: TestClient, name: str, **arguments: Any) -> Any:
    return call_mcp(client, "tools/call", {"name": name, "arguments": arguments})


def test_the_mcp_tools_start_and_stop(seen: WorkbenchRig, client: TestClient) -> None:
    started = tool(client, "start_recording", target=GATHERING, session="s15", fps=2)
    assert not started.get("isError"), started
    assert started["structuredContent"]["active"]["fps"] == 2
    again = tool(client, "start_recording", target="login", session="s15")
    assert again["isError"]
    assert "already recording" in again["content"][0]["text"]
    stopped = tool(client, "stop_recording")
    assert stopped["structuredContent"]["last"]["stop_reason"] == "requested"
    assert "nothing is recording" in tool(client, "stop_recording")["content"][0]["text"]


def bridge(client: TestClient) -> record.Post:
    def post(body: bytes, headers: dict[str, str]) -> bytes:
        return client.post("/mcp", content=body, headers=headers).content

    return post


def test_the_command_line_drives_the_running_workbench(
    seen: WorkbenchRig,
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("AGL_WORKBENCH_TOKEN", TOKEN)
    post = bridge(client)
    start = ["start", "--target", GATHERING, "--session", "s15", "--source", "i68"]
    assert record.main(start, post) == 0
    assert "recording i68/s15-01 (in_game/gathering)" in capsys.readouterr().out
    assert record.main(start, post) == 1  # one at a time, whoever asks
    assert "already recording" in capsys.readouterr().err
    assert record.main(["status"], post) == 0
    assert "recording i68/s15-01" in capsys.readouterr().out
    assert record.main(["stop"], post) == 0
    assert "stopped: requested" in capsys.readouterr().out
    done = manifest(seen.config.recordings_dir / "i68" / "s15-01")
    assert (done.started_via, done.stopped_via) == (Via.CLI, Via.CLI)
    assert record.main(["status"], post) == 0
    assert "not recording" in capsys.readouterr().out


def test_the_command_line_needs_the_workbench_and_the_token(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("AGL_WORKBENCH_TOKEN", raising=False)
    assert record.main(["status"]) == 2
    assert "AGL_WORKBENCH_TOKEN is not set" in capsys.readouterr().err

    def nobody(body: bytes, headers: dict[str, str]) -> bytes:
        raise record.Unreachable("no workbench at http://127.0.0.1:18765/mcp")

    monkeypatch.setenv("AGL_WORKBENCH_TOKEN", TOKEN)
    assert record.main(["stop"], nobody) == 2
    assert "no workbench" in capsys.readouterr().err


def test_recording_sends_no_input(seen: WorkbenchRig, client: TestClient) -> None:
    tool(client, "start_recording", target=GATHERING, session="s15")
    record_frames(seen, 3)
    tool(client, "stop_recording")
    assert seen.input.batches == []
    assert json.loads(
        (seen.config.recordings_dir / "manual" / "s15-01" / RECORDING_FILE).read_text()
    )
