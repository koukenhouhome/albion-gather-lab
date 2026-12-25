"""The commands and the generated part of the document (Issue #137, criteria 4 and 7)."""

from pathlib import Path

import pytest

from agl_workbench.db.__main__ import DOCUMENT, main
from agl_workbench.db.backup import BackupInfo, Reason
from agl_workbench.db.database import local_now
from agl_workbench.db.describe import Meaning, generated_part, load_meanings, replace_generated
from agl_workbench.db.files import WriterLock
from agl_workbench.db.schema import LocalDatabaseError, load_migrations
from agl_workbench.db.testing import DatabaseRig

REPOSITORY = Path(__file__).resolve().parents[3]


@pytest.fixture
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DatabaseRig:
    rig = DatabaseRig(tmp_path)
    rig.files.directory.parent.mkdir()
    monkeypatch.setenv("AGL_DATA_ROOT", str(rig.files.directory.parent))
    monkeypatch.setenv("AGL_BACKUP_ROOT", str(rig.backup_root))
    return rig


def only_backup(db: DatabaseRig) -> str:
    (entry,) = db.folder.entries()
    return entry.path.name


def test_back_up_list_check_and_restore(
    db: DatabaseRig, capsys: pytest.CaptureFixture[str]
) -> None:
    db.fill()
    before = db.content()
    assert main(["backup", "--reason", "issue", "--issue", "81", "116"]) == 0
    name = only_backup(db)
    assert name.endswith("-i81.db")
    db.add_reading(99)
    assert main(["list"]) == 0
    assert f"{name}  issue #81 #116, version 1" in capsys.readouterr().out
    assert main(["check"]) == 0
    assert main(["check", name]) == 0
    assert main(["restore", name]) == 0
    assert "the database before it:" in capsys.readouterr().out
    assert db.content() == before
    assert main(["status"]) == 0
    out = capsys.readouterr().out
    assert "in use:    no" in out
    assert "observations 3" in out


def test_backing_up_is_possible_and_restoring_is_not_while_it_is_in_use(
    db: DatabaseRig, capsys: pytest.CaptureFixture[str]
) -> None:
    db.fill()
    with WriterLock(db.files):
        assert main(["backup"]) == 0
        assert main(["status"]) == 0
        assert "in use:    yes" in capsys.readouterr().out
        assert main(["restore", only_backup(db)]) == 1
        assert main(["migrate"]) == 1
    assert "stop it first" in capsys.readouterr().err


def test_if_changed_skips_a_backup_that_would_be_the_same(
    db: DatabaseRig, capsys: pytest.CaptureFixture[str]
) -> None:
    again = ["backup", "--reason", "issue", "--issue", "81", "116", "--if-changed"]
    db.fill()
    assert main(again) == 0, "there is none yet"
    first = only_backup(db)
    capsys.readouterr()
    assert main(again) == 0
    assert capsys.readouterr().out.strip() == f"skipped: nothing has changed since {first}"
    db.add_reading(99)
    assert main(again) == 0
    assert len(db.folder.entries()) == 2
    assert main(["backup"]) == 0, "without the option it always backs up"
    assert len(db.folder.entries()) == 3


def test_if_changed_does_not_trust_a_damaged_backup(db: DatabaseRig) -> None:
    db.fill()
    assert main(["backup"]) == 0
    path = db.folder.root / only_backup(db)
    path.write_bytes(path.read_bytes()[:-1])
    assert main(["backup", "--if-changed"]) == 0
    assert len(db.folder.entries()) == 2


def test_if_changed_does_not_count_a_daily_backup(db: DatabaseRig) -> None:
    """Daily backups are deleted after a while; the state at the end of an Issue has to stay."""
    db.fill()
    db.folder.create(Reason.DAILY, commit="test", moment=local_now())
    command = ["backup", "--reason", "issue", "--issue", "81", "--if-changed"]
    assert main(command) == 0
    assert len(db.folder.entries()) == 2
    db.folder.create(Reason.DAILY, commit="test", moment=local_now())
    assert main(command) == 0
    assert len(db.folder.entries()) == 3, "the Issue's own backup still counts behind a daily one"


def test_if_changed_does_not_count_a_backup_without_all_pictures(db: DatabaseRig) -> None:
    db.fill()
    assert main(["backup"]) == 0
    path = (db.folder.root / only_backup(db)).with_suffix(".json")
    info = BackupInfo.model_validate_json(path.read_bytes())
    lacking = info.model_copy(update={"images_missing": ("ab/x.png",)})
    path.write_text(lacking.model_dump_json(), encoding="utf-8")
    assert main(["backup", "--if-changed"]) == 0
    assert len(db.folder.entries()) == 2


def test_the_exit_codes_done_goes_by(db: DatabaseRig, monkeypatch: pytest.MonkeyPatch) -> None:
    """`/done` tells these cases apart (Issue #138, criterion 2)."""
    command = ["backup", "--reason", "issue", "--issue", "81", "--if-changed"]
    assert main(command) == 3, "no database yet"
    db.fill()
    monkeypatch.delenv("AGL_BACKUP_ROOT")
    assert main(command) == 2, "no backup folder set"
    blocked = db.files.directory.parent / "a-file"
    blocked.write_text("not a folder", encoding="utf-8")
    monkeypatch.setenv("AGL_BACKUP_ROOT", str(blocked / "backups"))
    assert main(command) == 1, "the backup folder cannot be used"


def test_migrate_makes_the_database(db: DatabaseRig) -> None:
    assert main(["migrate"]) == 0
    assert db.query("SELECT count(*) FROM runs") == [(0,)]
    assert main(["migrate"]) == 0
    assert db.folder.entries() == [], "nothing was upgraded, so nothing to back up"


@pytest.mark.parametrize("command", [["status"], ["backup"], ["check"]])
def test_no_database_yet_has_its_own_exit_code(db: DatabaseRig, command: list[str]) -> None:
    assert main(command) == 3
    assert not db.files.directory.exists()


def test_check_finds_a_changed_picture(db: DatabaseRig, capsys: pytest.CaptureFixture[str]) -> None:
    db.fill()
    db.pictures()[0].write_bytes(b"x")
    assert main(["check"]) == 1
    assert "PROBLEM  picture missing or changed: images/" in capsys.readouterr().out


@pytest.mark.parametrize("variable", ["AGL_DATA_ROOT", "AGL_BACKUP_ROOT"])
def test_missing_settings(
    db: DatabaseRig,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    variable: str,
) -> None:
    db.fill()
    monkeypatch.delenv(variable)
    assert main(["backup"]) == 2
    assert variable in capsys.readouterr().err


def test_wrong_arguments(db: DatabaseRig, tmp_path: Path) -> None:
    db.fill()
    assert main(["backup", "--reason", "issue"]) == 2
    assert main(["backup", "--issue", "5"]) == 2
    assert main(["restore", "../agl-20261225-013045-manual.db"]) == 1
    assert main(["--data-root", str(tmp_path / "typo"), "migrate"]) == 2
    assert not (tmp_path / "typo").exists()


# --- the document --------------------------------------------------------------------------------


def test_the_document_describes_the_tables_as_they_are() -> None:
    document = (REPOSITORY / DOCUMENT).read_text(encoding="utf-8")
    part = generated_part(load_migrations(), load_meanings())
    assert replace_generated(document, part) == document, (
        "run: uv run python -m agl_workbench.db docs"
    )


def test_every_column_needs_a_meaning() -> None:
    meanings = load_meanings()
    runs = meanings["runs"]
    fields = {name: text for name, text in runs.fields.items() if name != "ended_at"}
    meanings["runs"] = Meaning(runs.about, {**fields, "end": "x"})
    with pytest.raises(LocalDatabaseError, match=r"runs\.end, runs\.ended_at"):
        generated_part(load_migrations(), meanings)


def test_a_document_without_markers_is_left_alone() -> None:
    with pytest.raises(LocalDatabaseError, match="marker"):
        replace_generated("# title", "x")
