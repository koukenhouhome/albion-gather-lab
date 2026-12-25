"""Archiving recordings: the command, twice, and what it leaves alone (Issue #127)."""

import csv
import hashlib
from datetime import timedelta
from pathlib import Path

import cv2
import pytest

from agl_agent.ocr import OcrGroupMissingError, TextRecognizer
from agl_agent.state.combat.testing import draw_hud
from agl_workbench.archive import __main__ as command
from agl_workbench.archive.testing import SCAVENGER, draw_target, read_drawn
from agl_workbench.db.files import WriterLock
from agl_workbench.db.testing import MOMENT, DatabaseRig

FRAME_S = 0.25


def record(root: Path, name: str, *, first_frame: int = 0, times: bool = True) -> Path:
    """A recording as made before Issue #68: the player, 12 frames of a target, then nothing."""
    directory = root / "recordings" / name
    directory.mkdir(parents=True)
    images = [draw_hud()] * 3 + [draw_target()] * 12 + [draw_hud()] * 10
    rows: list[dict[str, object]] = []
    for index, image in enumerate(images):
        file = f"{index:04}.png"
        ok, png = cv2.imencode(".png", image[..., :3], [cv2.IMWRITE_PNG_COMPRESSION, 1])
        assert ok
        (directory / file).write_bytes(png.tobytes())
        ns = round(index * FRAME_S * 1e9)
        moment = (MOMENT + timedelta(seconds=index * FRAME_S)).replace(tzinfo=None)
        rows.append(
            {
                "file": file,
                "captured_local": moment.isoformat(timespec="milliseconds"),
                "monotonic_ns": ns if times else "",
                "session_ns": ns,
                "frame_id": first_frame + 13 * index,
            }
        )
    with (directory / "frames.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return directory


def content(directory: Path) -> dict[str, str]:
    return {
        file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in directory.iterdir()
    }


@pytest.fixture
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DatabaseRig:
    def load(_: Path) -> TextRecognizer:
        return read_drawn({SCAVENGER: SCAVENGER})

    monkeypatch.setattr(command, "load_recognizer", load)
    monkeypatch.setenv("AGL_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.delenv("AGL_BACKUP_ROOT", raising=False)
    return DatabaseRig(tmp_path)


def test_a_recording_is_archived_once_and_not_changed(
    db: DatabaseRig, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    directory = record(tmp_path / "data", "i1/s1-01")
    before = content(directory)
    assert command.main(["import", "i1/s1-01"]) == 0
    out = capsys.readouterr().out
    assert "i1/s1-01: 25 frames, 1 encounter(s)" in out
    assert f"{SCAVENGER}  level 3  confirmed" in out
    assert db.query("SELECT run_id, first_frame_id, last_frame_id, outcome FROM encounters") == [
        ("recording-i1-s1-01", 39, 182, "target_gone")
    ]
    assert db.query("SELECT max_hp, max_mp FROM monster_versions") == [(171, 71)]
    once = db.content()
    assert command.main(["import", "--all"]) == 0
    assert db.content() == once
    assert content(directory) == before


def test_another_folder_for_the_database(db: DatabaseRig, tmp_path: Path) -> None:
    record(tmp_path / "data", "i1/s1-01")
    other = tmp_path / "try"
    assert command.main(["--database", str(other), "import", "i1/s1-01"]) == 0
    assert (other / "agl.db").is_file()
    assert not db.files.directory.exists()
    assert command.main(["list"]) == 3
    assert command.main(["--database", str(other), "list"]) == 0


def test_a_recording_that_does_not_say_when_is_left_out(
    db: DatabaseRig, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record(tmp_path / "data", "i1/s1-01", times=False)
    record(tmp_path / "data", "i1/s1-02")
    assert command.main(["import", "--all"]) == 1
    assert "i1/s1-01: LEFT OUT" in capsys.readouterr().out
    assert db.query("SELECT DISTINCT run_id FROM encounters") == [("recording-i1-s1-02",)]


@pytest.mark.parametrize("cut", [3, 20, 28])
def test_a_last_line_cut_off_by_a_crash_is_left_out(
    db: DatabaseRig, tmp_path: Path, capsys: pytest.CaptureFixture[str], cut: int
) -> None:
    file = record(tmp_path / "data", "i1/s1-01") / "frames.csv"
    rows = [line.split(",") for line in file.read_text(encoding="utf-8").splitlines()]
    lines = [",".join([row[0], *row[2:], row[1]]) for row in rows]  # the time of day comes last
    file.write_text("\n".join([*lines[:-1], lines[-1][:-cut]]), encoding="utf-8")
    assert command.main(["import", "--all"]) == 0
    assert "i1/s1-01: 24 frames" in capsys.readouterr().out
    assert db.query("SELECT count(*) FROM encounters") == [(1,)]


def test_it_refuses_while_the_workbench_has_the_database(db: DatabaseRig, tmp_path: Path) -> None:
    record(tmp_path / "data", "i1/s1-01")
    with WriterLock(db.files):
        assert command.main(["import", "i1/s1-01"]) == 1


@pytest.mark.parametrize("arguments", [["import"], ["import", "--all", "x/y"], ["import", "x/y"]])
def test_wrong_arguments(db: DatabaseRig, tmp_path: Path, arguments: list[str]) -> None:
    (tmp_path / "data").mkdir()
    assert command.main(arguments) == 2
    assert not db.files.directory.exists()


def test_without_the_text_model_it_says_so_and_goes_on(
    db: DatabaseRig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def missing(_: Path) -> TextRecognizer:
        raise OcrGroupMissingError("run through `uv run --group ocr`")

    monkeypatch.setattr(command, "load_recognizer", missing)
    record(tmp_path / "data", "i1/s1-01")
    assert command.main(["import", "i1/s1-01"]) == 0
    captured = capsys.readouterr()
    assert "stays a candidate" in captured.err
    assert "(name unknown)  level 3  candidate" in captured.out
