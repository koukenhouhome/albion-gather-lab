"""The pages that browse recordings and "record the current state" (Issue #81), by criterion."""

import json
import re
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from agl_agent.state import GAME_TREE, VISIBLE
from agl_contracts import LayerResult
from agl_workbench import recordings as module
from agl_workbench import web
from agl_workbench.recorder import RECORDING_FILE, TARGETS, RecordingParams, Via
from agl_workbench.recordings import list_recordings, read_frames
from agl_workbench.testing import BASE_URL, WorkbenchRig
from agl_workbench.web import TOKEN_HEADER, duration_text

GATHERING = "in_game/gathering"
OLD_HEADER = "file,captured_local,monotonic_ns,session_ns,frame_id,source_start"


@pytest.fixture
def seen(rig: WorkbenchRig) -> WorkbenchRig:
    rig.see_game()
    return rig


def make(rig: WorkbenchRig, frames: int = 3, **changes: Any) -> Path:
    """A finished recording of `frames` frames, 0.25 s apart, made by the recorder itself."""
    asked = {"target": GATHERING, "session": "s15", "source": "i68", **changes}
    segment = rig.workbench.start_recording(RecordingParams.model_validate(asked), Via.WEB)
    record_frames(rig, frames)
    rig.workbench.stop_recording(Via.WEB)
    return Path(segment.directory)


def record_frames(rig: WorkbenchRig, count: int) -> None:
    for _ in range(count):
        rig.clock.advance(0.25)
        rig.push()
        rig.workbench.recorder.tick()
        rig.workbench.recorder.drain()


def make_old(rig: WorkbenchRig, name: str = "s4-01", frames: int = 3, *, csv: bool = True) -> Path:
    """A recording from before Issue #68: other columns, no offset, no `recording.json`."""
    directory = rig.config.recordings_dir / "i46" / name
    directory.mkdir(parents=True)
    ok, png = cv2.imencode(".png", np.zeros((90, 160, 3), dtype=np.uint8))
    assert ok
    lines = [OLD_HEADER]
    for n in range(1, frames + 1):
        file = f"20261220-00002{n}-801-{name}-{n:04d}.png"
        (directory / file).write_bytes(png.tobytes())
        lines.append(f"{file},2026-12-20T00:00:2{n}.801,{n * 10**9},{n * 10**9},{n * 28},000019")
    if csv:
        (directory / "frames.csv").write_text("\n".join(lines) + "\n", "utf-8")
    return directory


def listed(html: str) -> list[str]:
    return re.findall(r'<a href="/recordings/([^"/]+/[^"/]+)"', html)


# --- criterion 1: the list ----------------------------------------------------------------------


def test_the_list_shows_what_each_recording_is(seen: WorkbenchRig, client: TestClient) -> None:
    make(seen, note="second <node>")
    html = client.get("/recordings").text
    assert listed(html) == ["i68/s15-01"]
    row = html[html.index("<tbody>") : html.index("</tbody>")]
    for text in (GATHERING, "second &lt;node&gt;", ">3<", "0:01", "requested"):
        assert text in row
    assert re.search(r'<td class="num ">\s*0\s*</td>', row)  # none dropped
    assert re.search(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", row)


def test_a_recording_without_an_end_is_marked(seen: WorkbenchRig, client: TestClient) -> None:
    """A killed workbench leaves the manifest of the start, which says 0 frames."""
    directory = make(seen)
    path = directory / RECORDING_FILE
    data = json.loads(path.read_text("utf-8"))
    data.update(ended=None, stop_reason=None, stopped_via=None, frames_written=0)
    path.write_text(json.dumps(data), "utf-8")
    [entry] = list_recordings(seen.config.recordings_dir, None)
    assert (entry.stop, entry.frames, entry.dropped) == ("unfinished", 3, None)
    assert entry.duration_s == pytest.approx(0.75)
    assert "没有正常结束" in client.get("/recordings").text


def test_a_running_recording_is_shown_without_opening_its_manifest(
    seen: WorkbenchRig, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows cannot replace an open file: reading it could lose the end of the recording."""
    asked = RecordingParams(target=GATHERING, session="s15", source="i68")
    seen.workbench.start_recording(asked, Via.WEB)
    record_frames(seen, 2)
    read = Path.read_bytes

    def guarded(path: Path) -> bytes:
        assert path.name != RECORDING_FILE
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    html = client.get("/recordings").text
    assert "正在录" in html[html.index("<tbody>") :]
    assert client.get("/recordings/i68/s15-01").status_code == 200
    assert client.get("/recordings/i68/s15-01/2").status_code == 200


def test_the_newest_recording_comes_first(seen: WorkbenchRig, client: TestClient) -> None:
    make_old(seen)
    make(seen)
    assert listed(client.get("/recordings").text) == ["i68/s15-01", "i46/s4-01"]


def test_there_may_be_no_recordings_yet(client: TestClient) -> None:
    page = client.get("/recordings")
    assert page.status_code == 200
    assert "没有符合条件的录像" in page.text


def test_durations() -> None:
    assert [duration_text(s) for s in (None, 0.4, 59.6, 754)] == ["-", "0:00", "1:00", "12:34"]


# --- criterion 2: filters in the address --------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("", {"i68/s15-01", "i88/s18-01", "i46/s4-01"}),
        ("source=i88", {"i88/s18-01"}),
        ("session=s15", {"i68/s15-01"}),
        ("target=login", {"i88/s18-01"}),
        ("stop=requested", {"i68/s15-01", "i88/s18-01"}),
        ("stop=no_manifest", {"i46/s4-01"}),
        ("source=i88&session=s15", set[str]()),
        ("source=&session=&target=&stop=", {"i68/s15-01", "i88/s18-01", "i46/s4-01"}),
    ],
)
def test_filters_are_in_the_address(
    seen: WorkbenchRig, client: TestClient, query: str, expected: set[str]
) -> None:
    make(seen)
    make(seen, source="i88", session="s18", target="login")
    make_old(seen)
    assert set(listed(client.get(f"/recordings?{query}").text)) == expected


def test_the_filter_form_shows_what_is_chosen(seen: WorkbenchRig, client: TestClient) -> None:
    make(seen)
    html = client.get("/recordings?source=i68&target=gone").text
    assert '<option value="i68" selected>' in html
    assert '<option value="gone" selected>' in html  # chosen, though no recording has it


# --- criteria 3 and 8: one recording, frame by frame --------------------------------------------


def test_a_recording_is_browsed_frame_by_frame(seen: WorkbenchRig, client: TestClient) -> None:
    directory = make(seen)
    frames = read_frames(directory)
    html = client.get("/recordings/i68/s15-01").text
    assert html.count('class="frame-thumb"') == 3
    assert 'href="/recordings/i68/s15-01/2"' in html

    page = client.get("/recordings/i68/s15-01/2").text
    assert f"#{frames[1].frame_id}" in page
    assert frames[1].captured_local is not None
    assert frames[1].captured_local in page
    assert str(frames[1].monotonic_ns) in page
    assert re.search(r'rel="prev"\s+href="/recordings/i68/s15-01/1"', page)
    assert re.search(r'rel="next"\s+href="/recordings/i68/s15-01/3"', page)
    assert 'rel="prev"' not in client.get("/recordings/i68/s15-01/1").text
    assert 'rel="next"' not in client.get("/recordings/i68/s15-01/3").text

    file = f"/recordings/i68/s15-01/files/{frames[1].path.name}"
    assert f'src="{file}"' in page
    image = client.get(file)
    assert image.headers["content-type"] == "image/png"
    assert image.content == frames[1].path.read_bytes()
    thumb = client.get(f"{file}/thumb.jpg")
    assert thumb.headers["content-type"] == "image/jpeg"
    assert len(thumb.content) < len(image.content)


def test_the_frame_page_runs_the_tree_again(seen: WorkbenchRig, client: TestClient) -> None:
    make(seen)
    html = client.get("/recordings/i68/s15-01/1").text
    assert f"用状态树版本 {GAME_TREE.version} 重跑" in html
    assert '<th scope="row">client</th>' in html
    assert f"录像目标：{GATHERING}" in html


def test_a_picture_that_cannot_be_read_does_not_break_the_page(
    seen: WorkbenchRig, client: TestClient
) -> None:
    frames = read_frames(make(seen))
    frames[0].path.write_bytes(b"not a png")
    frames[1].path.unlink()
    for index in (1, 2):
        page = client.get(f"/recordings/i68/s15-01/{index}")
        assert page.status_code == 200
        assert "重跑失败" in page.text
    files = "/recordings/i68/s15-01/files"
    assert client.get(f"{files}/{frames[0].path.name}/thumb.jpg").status_code == 500
    assert client.get(f"{files}/{frames[1].path.name}").status_code == 404


def test_long_recordings_are_paged(
    seen: WorkbenchRig, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module, "PAGE_SIZE", 2)
    make(seen, frames=5)
    first = client.get("/recordings/i68/s15-01").text
    assert first.count('class="frame-thumb"') == 2
    assert 'href="/recordings/i68/s15-01?page=2"' in first
    last = client.get("/recordings/i68/s15-01?page=99").text  # the nearest page
    assert "第 3 / 3 页" in last
    assert last.count('class="frame-thumb"') == 1
    assert client.get("/recordings/i68/s15-01?page=x").status_code == 200
    assert 'href="/recordings/i68/s15-01?page=2"' in client.get("/recordings/i68/s15-01/4").text


def test_the_arrow_keys_follow_the_previous_and_next_links() -> None:
    script = (Path(web.__file__).parent / "static" / "workbench.js").read_text("utf-8")
    assert "ArrowLeft: 'prev', ArrowRight: 'next'" in script
    assert "closest('input, select, textarea')" in script  # typing must not leave the page


@pytest.mark.parametrize(
    "path",
    [
        "/recordings/i68/s99-01",
        "/recordings/i68/s15-01/0",
        "/recordings/i68/s15-01/4",
        "/recordings/i68/s15-01/files/recording.json",
        "/recordings/i68/s15-01/files/frames.csv/thumb.jpg",
        "/recordings/i68/s15-01/files/..%5Csecret.png",
        "/recordings/i68/..%5C..%5Cframes",
        "/recordings/_x/s15-01",
        "/recordings/C:/s15-01",
    ],
)
def test_addresses_reach_only_recorded_pictures(
    seen: WorkbenchRig, client: TestClient, path: str
) -> None:
    directory = make(seen)
    (directory.parent / "secret.png").write_bytes(b"secret")
    assert client.get(path).status_code == 404


# --- criterion 4: directories without recording.json --------------------------------------------


@pytest.mark.parametrize("csv", [True, False])
def test_old_directories_are_listed_and_browsed(
    seen: WorkbenchRig, client: TestClient, csv: bool
) -> None:
    make_old(seen, csv=csv)
    [entry] = list_recordings(seen.config.recordings_dir, None)
    assert (entry.stop, entry.frames, entry.target) == ("no_manifest", 3, None)
    html = client.get("/recordings").text
    assert listed(html) == ["i46/s4-01"]
    assert "没有 recording.json" in html
    assert client.get("/recordings/i46/s4-01").text.count('class="frame-thumb"') == 3
    page = client.get("/recordings/i46/s4-01/2").text
    assert ("#56" in page and "2026-12-20T00:00:22.801" in page) == csv


def test_odd_directories_do_not_break_the_list(seen: WorkbenchRig, client: TestClient) -> None:
    root = seen.config.recordings_dir
    (make(seen) / RECORDING_FILE).write_text("{", "utf-8")
    (root / "i46" / "_discarded" / "take1").mkdir(parents=True)
    (root / "i46" / "empty").mkdir()
    (root / "i46" / "visits.csv").write_text("a,b\n", "utf-8")
    cut = make_old(seen)
    with (cut / "frames.csv").open("a", encoding="utf-8") as file:
        file.write("20261220-0000")  # the workbench died while it wrote this line
    entries = {f"{r.source}/{r.segment}": r for r in list_recordings(root, None)}
    assert {name: (r.stop, r.frames) for name, r in entries.items()} == {
        "i68/s15-01": ("unreadable", 3),
        "i46/_discarded": ("no_manifest", 0),
        "i46/empty": ("no_manifest", 0),
        "i46/s4-01": ("no_manifest", 3),
    }
    html = client.get("/recordings").text
    assert "recording.json 读不了" in html
    assert "i46/_discarded" in html
    assert set(listed(html)) == {"i68/s15-01", "i46/s4-01"}  # nothing to see in the others
    assert client.get("/recordings/i46/empty").status_code == 200


def test_an_unreadable_directory_does_not_hide_the_others(
    seen: WorkbenchRig, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    make(seen)
    closed = make_old(seen, csv=False)
    iterdir = Path.iterdir

    def guarded(path: Path) -> Iterator[Path]:
        if path == closed:
            raise PermissionError("access denied")
        return iterdir(path)

    monkeypatch.setattr(Path, "iterdir", guarded)
    html = client.get("/recordings").text
    assert listed(html) == ["i68/s15-01"]
    assert "i46/s4-01" in html  # listed, with no frames to open


# --- criterion 5: record the current state ------------------------------------------------------


def path_of(*states: str | None) -> tuple[LayerResult, ...]:
    names = ("window", "client", "game")
    return tuple(
        LayerResult(
            layer=names[i],
            state=s,
            matched=() if s is None else (s,),
            confidence=None if s is None else 0.9,
        )
        for i, s in enumerate(states)
    )


@pytest.mark.parametrize(
    ("states", "expected"),
    [
        ((VISIBLE, "in_game", "gathering"), (GATHERING, True)),
        ((VISIBLE, "login"), ("login", True)),
        ((VISIBLE, "in_game", None), ("in_game", False)),
        ((VISIBLE, None), None),
        (("minimized",), None),
        ((None,), None),
    ],
)
def test_the_target_is_the_deepest_state_the_tree_decided(
    states: tuple[str | None, ...], expected: tuple[str, bool] | None
) -> None:
    assert TARGETS.of_path(path_of(*states)) == expected


FORM = {"target": "login", "session": "s15", "source": "i81", "fps": "2", "max_minutes": "5"}


def start_current(client: TestClient, form: dict[str, str], *, token: bool = True) -> Any:
    found = re.search(r'"X-AGL-CSRF": "([^"]+)"', client.get("/").text)
    assert found is not None
    headers = {"hx-request": "true", "origin": BASE_URL}
    if token:
        headers[TOKEN_HEADER] = found.group(1)
    return client.post("/recording/start-current", data=form, headers=headers)


def judge(rig: WorkbenchRig, monkeypatch: pytest.MonkeyPatch, *states: str | None) -> None:
    """Make the tree conclude `states` on whatever is on screen."""
    peek = rig.workbench.peek_state()
    changed = replace(peek, result=replace(peek.result, path=path_of(*states)))
    monkeypatch.setattr(rig.workbench, "peek_state", lambda: changed)


def test_one_click_records_what_the_tree_sees(
    seen: WorkbenchRig, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = client.get("/").text
    assert 'hx-post="/recording/start-current"' in page
    judge(seen, monkeypatch, VISIBLE, "in_game", "gathering")
    answer = start_current(client, FORM)
    assert answer.status_code == 200, answer.text
    active = seen.workbench.recording_status().active
    assert active is not None
    # The form said `login`; everything else is the form's.
    assert (active.target, active.source, active.session) == (GATHERING, "i81", "s15")
    assert (active.fps, active.max_duration_s, active.started_via) == (2, 300, "web")
    assert start_current(client, FORM).status_code == 409  # one at a time
    seen.workbench.stop_recording(Via.WEB)
    again = client.get("/").text  # the next one is offered with the same values
    for name, value in (("session", "s15"), ("source", "i81"), ("fps", "2"), ("max_minutes", "5")):
        assert re.search(rf'name="{name}"[^>]*value="{value}"', again), name


def test_an_undecided_layer_records_the_one_above(
    seen: WorkbenchRig, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    judge(seen, monkeypatch, VISIBLE, "in_game", None)
    answer = start_current(client, FORM)
    assert answer.status_code == 200
    assert "已开始录 in_game，下一层判不出来" in answer.text


def test_nothing_is_recorded_when_the_tree_knows_nothing(
    seen: WorkbenchRig, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    judge(seen, monkeypatch, VISIBLE, None)
    answer = start_current(client, FORM)
    assert answer.status_code == 409
    assert "请手选目标" in answer.text
    assert not seen.config.recordings_dir.exists()


def test_recording_the_current_state_needs_a_session_and_the_page_token(
    seen: WorkbenchRig, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    judge(seen, monkeypatch, VISIBLE, "login")
    assert start_current(client, FORM, token=False).status_code == 403
    answer = start_current(client, {**FORM, "session": ""})
    assert answer.status_code == 422
    assert "session" in answer.text
    assert seen.workbench.recording_status().active is None


# --- criterion 6: reading only ------------------------------------------------------------------


def test_browsing_changes_nothing_on_disk(seen: WorkbenchRig, client: TestClient) -> None:
    make(seen)
    make_old(seen)

    def state() -> dict[str, tuple[int, int]]:
        root = seen.config.recordings_dir
        return {
            str(p): (p.stat().st_mtime_ns, p.stat().st_size if p.is_file() else 0)
            for p in root.rglob("*")
        }

    before = state()
    for name in ("i68/s15-01", "i46/s4-01"):
        file = read_frames(seen.config.recordings_dir / name)[0].path.name
        for path in ("", "/1", f"/files/{file}", f"/files/{file}/thumb.jpg"):
            assert client.get(f"/recordings/{name}{path}").status_code == 200
    client.get("/recordings")
    assert state() == before
