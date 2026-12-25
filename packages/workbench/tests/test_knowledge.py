"""The knowledge base and its page of creatures (Issue #155); the numbers are its criteria."""

import hashlib
import re
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agl_agent import ocr
from agl_agent.ocr import TextRecognizer
from agl_agent.ocr.testing import FakeTextRecognizer
from agl_workbench import knowledge, web
from agl_workbench.archive import __main__ as archive_cli
from agl_workbench.archive import tracker, view
from agl_workbench.archive.evidence import Look
from agl_workbench.archive.testing import ArchiveRig, LookMaker, read_drawn
from agl_workbench.archive.tracker import GONE_S
from agl_workbench.archive.view import Archive, Check, Monster, read_archive
from agl_workbench.db.database import Database
from agl_workbench.db.files import WriterLock
from agl_workbench.db.schema import connect
from agl_workbench.db.testing import COMMIT, MOMENT, DatabaseRig
from agl_workbench.testing import BASE_URL, WorkbenchRig
from agl_workbench.web import create_app

NAMES = ("偷猎者", "黑斑羚", "美洲狮", "瘦削的采集者", "瘦削的拾荒者")
READS = read_drawn({name: name for name in NAMES})
MONSTERS = "/knowledge/monsters"
SECOND = 20
"""Looks in a second."""


@pytest.fixture
def db(tmp_path: Path) -> DatabaseRig:
    return DatabaseRig(tmp_path)


@pytest.fixture
def archive(db: DatabaseRig) -> ArchiveRig:
    return ArchiveRig(db)


@dataclass
class Site:
    client: TestClient
    rig: WorkbenchRig

    def page(self, path: str = MONSTERS) -> str:
        """Its text with single spaces, however the template is wrapped."""
        answer = self.client.get(path)
        assert answer.status_code == 200, answer.text
        return re.sub(r"\s+", " ", answer.text)


type Open = Callable[[], Site]


@pytest.fixture
def site(db: DatabaseRig, tmp_path: Path) -> Iterator[Open]:
    """Starts a workbench on the database as the test has left it."""
    clients: list[TestClient] = []

    def start() -> Site:
        database = Database(db.files, None, commit=COMMIT, now=lambda: MOMENT, say=lambda _: None)
        rig = WorkbenchRig(tmp_path / "data", database, lambda: READS)
        client = TestClient(create_app(rig.workbench, rig.config), base_url=BASE_URL)
        client.__enter__()
        clients.append(client)
        limit = time.monotonic() + 10
        while database.status().state == "opening" and time.monotonic() < limit:
            time.sleep(0.01)
        return Site(client, rig)

    yield start
    for client in clients:
        client.__exit__(None, None, None)


def meet(
    archive: ArchiveRig,
    *kinds: Callable[[LookMaker], Look],
    run: str = "r1",
    day: int = 0,
    count: int = SECOND,
    recognizer: TextRecognizer | None = READS,
    place: str | None = None,
) -> None:
    """One run that sees each of `kinds` for `count` looks, with nothing in between."""
    looks = LookMaker(run, MOMENT + timedelta(days=day))
    archivist = archive.archivist(looks, recognizer, current_map=lambda: place)
    for kind in kinds:
        for _ in range(count):
            archivist.look(kind(looks))
        for _ in range(round(GONE_S * SECOND) + 1):
            archivist.look(looks.quiet())
    archivist.close()


def unsteady() -> TextRecognizer:
    """Reads another text every time."""
    texts = iter(f"偷{chr(0x4E00 + n)}者" for n in range(1000))
    return FakeTextRecognizer(read=lambda _: next(texts))


def read(db: DatabaseRig) -> Archive:
    return read_archive(db.files)


def only(found: Archive) -> Monster:
    (monster,) = found.monsters
    return monster


def check(monster: Monster, name: str) -> Check:
    return next(c for c in monster.checks if c.name == name)


# --- 1: the list ----------------------------------------------------------------------------------


def test_the_list_puts_the_pictures_next_to_what_was_read(
    archive: ArchiveRig, site: Open, db: DatabaseRig, capsys: pytest.CaptureFixture[str]
) -> None:
    meet(archive, lambda looks: looks.target("偷猎者"), place="Prospector's Hope")
    meet(archive, lambda looks: looks.target("黑斑羚", tier=2, portrait=99), run="r2", day=1)
    meet(archive, lambda looks: looks.target("美洲狮", portrait=140), run="r3", recognizer=None)
    html = site().page()
    assert '<a href="/knowledge/monsters" aria-current="page"' in html
    assert "已确认 <strong>2</strong> 种（v0.3 要求 10 种），候选 1 种，已合并 0 种" in html
    assert "一共 3 条档案" in html
    assert html.index("黑斑羚") < html.index("偷猎者") < html.index("没读准"), (
        "confirmed ones first, the last seen on top"
    )
    row = html[html.index('id="monster-1"') :].split("</tbody>")[0]
    monster = read(db).find(1)
    assert monster is not None
    assert monster.portrait is not None
    assert monster.name_image is not None
    order = [
        f"/knowledge/images/{monster.portrait.sha256}",
        f"/knowledge/images/{monster.name_image.sha256}",
        ">偷猎者</a",
        "<td>III",
        "480 / 138",
        "已确认",
        "1 次",
        "Prospector&#39;s Hope",
    ]
    places = [row.index(text) for text in order]
    assert places == sorted(places)

    archive_cli.main(["--data-root", str(db.files.directory.parent), "list"])
    assert "3 creature(s), 3 encounter(s), 0 unidentified" in capsys.readouterr().out


def test_an_encounter_nobody_could_identify_is_counted(archive: ArchiveRig, site: Open) -> None:
    meet(archive, lambda looks: looks.target(), count=3)
    html = site().page()
    assert "遭遇 1 次，其中 1 次没有归到任何一种" in html
    assert "还没有档案" in html


def test_the_players_name_is_not_shown(archive: ArchiveRig, site: Open, db: DatabaseRig) -> None:
    meet(archive, lambda looks: looks.target())
    db.write("UPDATE characters SET name = 'SampleHero'")
    opened = site()
    assert "SampleHero" not in opened.page()
    assert "SampleHero" not in opened.page(f"{MONSTERS}/1")


# --- 2 and 11: candidates and merged records -----------------------------------------------------


def test_a_name_that_reads_differently_when_shifted(
    archive: ArchiveRig, site: Open, db: DatabaseRig
) -> None:
    meet(archive, lambda looks: looks.target(), recognizer=unsteady())
    monster = only(read(db))
    assert monster.read_as is not None
    assert [c.passed for c in monster.checks] == [False, True, True, True]
    assert "9 个位置读，结果多半不全相同" in check(monster, "名称").text
    html = site().page()
    assert "为什么还是候选" in html
    assert f"读到的是“{monster.read_as}”" in html
    assert "没有头像" not in html


def test_a_missed_character(archive: ArchiveRig, db: DatabaseRig) -> None:
    short = read_drawn({"瘦削的拾荒者": "瘦削的荒者"})
    meet(archive, lambda looks: looks.target("瘦削的拾荒者"), recognizer=short)
    monster = only(read(db))
    assert check(monster, "字数").passed is False
    assert "“瘦削的荒者”和图片的宽度对不上" in check(monster, "字数").text
    assert check(monster, "名称").passed is None, "whether it was steady is not recorded"


def test_letters_that_are_not_chinese(archive: ArchiveRig, db: DatabaseRig) -> None:
    meet(archive, lambda looks: looks.target(), recognizer=read_drawn({"偷猎者": "Poacher"}))
    fits = check(only(read(db)), "字数")
    assert (fits.passed, "不是汉字" in fits.text) == (False, True)


def test_without_text_recognition(archive: ArchiveRig, db: DatabaseRig) -> None:
    meet(archive, lambda looks: looks.target(), recognizer=None)
    monster = only(read(db))
    assert "没带文字识别" in check(monster, "名称").text
    assert [c.passed for c in monster.checks] == [False, None, True, None]


def test_a_level_that_was_not_read(archive: ArchiveRig, site: Open, db: DatabaseRig) -> None:
    meet(archive, lambda looks: looks.target(tier=None))
    monster = only(read(db))
    assert [c.passed for c in monster.checks] == [True, True, False, True]
    assert "等级不知道" in site().page()


def test_a_name_too_like_a_known_one(archive: ArchiveRig, db: DatabaseRig) -> None:
    """Without a portrait nobody can tell a misreading from another creature."""
    meet(archive, lambda looks: looks.target(portrait=10))
    db.write(
        "INSERT INTO monsters (tier, first_seen_at, last_seen_at) SELECT 3, first_seen_at, "
        "last_seen_at FROM monsters"
    )
    db.write(
        "INSERT INTO monster_versions (monster_id, max_hp, max_mp, first_seen_at, "
        "last_seen_at) SELECT 2, max_hp, max_mp, first_seen_at, last_seen_at "
        "FROM monster_versions"
    )
    db.write(
        "INSERT INTO observations (run_id, frame_id, subject, seen_at, name_raw, monster_id) "
        "SELECT 'r1', 99999, 'target', first_seen_at, '偷猪者', 2 FROM monsters LIMIT 1"
    )
    monster = read(db).find(2)
    assert monster is not None
    against = check(monster, "和别的档案不矛盾")
    assert against.passed is False
    assert "“偷猪者”和 #1 偷猎者只差一两个字" in against.text
    db.write("UPDATE monster_versions SET max_hp = 481 WHERE monster_id = 2")
    monster = read(db).find(2)
    assert monster is not None
    assert check(monster, "和别的档案不矛盾").passed is True


def test_a_candidate_without_a_portrait_says_that_it_does_not_matter(
    archive: ArchiveRig, site: Open
) -> None:
    meet(archive, lambda looks: looks.target(portrait=9 * (looks.frame % 20)), recognizer=None)
    assert "也没有头像，但不影响确认" in site().page()


def test_merged_records_are_hidden_until_asked_for(archive: ArchiveRig, site: Open) -> None:
    meet(archive, lambda looks: looks.target(), recognizer=unsteady())
    archive.db.write(
        "INSERT INTO monsters (name, tier, status, first_seen_at, last_seen_at) "
        "SELECT '美洲狮', 3, 'confirmed', first_seen_at, last_seen_at FROM monsters"
    )
    archive.db.write("UPDATE monsters SET status = 'merged', merged_into = 2 WHERE monster_id = 1")
    opened = site()
    html = opened.page()
    assert 'id="monster-1"' not in html
    assert "也显示已合并的 1 种" in html
    html = opened.page(f"{MONSTERS}?merged=1")
    row = html[html.index('id="monster-1"') :].split("</tbody>")[0]
    assert re.search(r'到 <a href="/knowledge/monsters/2"[^>]*>#2 美洲狮', row)
    assert "读到的是“偷" in row
    assert "为什么还是候选" not in row
    assert "是同一种" in opened.page(f"{MONSTERS}/1")
    assert "合并到这里的" in opened.page(f"{MONSTERS}/2")


# --- 3: one creature ------------------------------------------------------------------------------


def recording(site: Site, name: str, frames: list[int]) -> None:
    """One from before Issue #68: without `recording.json`."""
    directory = site.rig.config.recordings_dir / name
    directory.mkdir(parents=True)
    lines = [f"f{n}.png,{n},{n},{n},2026-12-25T01:30:45" for n in frames]
    text = "\n".join(["file,frame_id,monotonic_ns,session_ns,captured_local", *lines])
    (directory / "frames.csv").write_text(text, encoding="utf-8")


def test_the_details_list_every_version_and_encounter(archive: ArchiveRig, site: Open) -> None:
    meet(archive, lambda looks: looks.target(), place="Prospector's Hope")
    meet(archive, lambda looks: looks.target(hp=500, max_hp=500, damage=7), run="r2", day=1)
    meet(archive, lambda looks: looks.target(), run="r3", day=2, recognizer=None)
    html = site().page(f"{MONSTERS}/1")
    assert "版本（2）" in html
    assert "480 / 138" in html
    assert "500 / 138" in html
    assert "遭遇（3）" in html
    assert "Prospector&#39;s Hope" in html
    assert "它先动手" in html
    assert re.search(r"<td> ?偷猎者 ?</td>", html), "the readings of the name"
    assert "没带文字识别" in html
    assert html.count("没有存帧，也没有录像") >= 3


def test_an_encounter_leads_to_its_picture(archive: ArchiveRig, site: Open) -> None:
    for number, run in enumerate(("saved-run", "recording-i46-s4-04", "recording-gone-s1-01")):
        meet(archive, lambda looks: looks.target(), run=run, day=number)
    opened = site()
    frames = opened.rig.config.frames_dir / "saved-run"
    frames.mkdir(parents=True)
    (frames / "f101.png").write_bytes(b"")
    recording(opened, "i46/s4-04", [90, 101, 130])
    html = opened.page(f"{MONSTERS}/1")
    assert 'href="/frames/saved-run/101"' in html
    assert 'href="/recordings/i46/s4-04/2"' in html
    assert "录像 i46/s4-04 第 2 帧" in html
    assert "来自录像 gone-s1-01，录像不在了" in html
    listed = opened.page()
    assert 'href="/frames/saved-run/101"' in listed, "first seen"


def test_the_nearest_recorded_frame_is_said_to_be_that(tmp_path: Path) -> None:
    opened = Site(TestClient(FastAPI()), WorkbenchRig(tmp_path))
    recording(opened, "i1/s1-01", [100, 110, 120])
    finder = knowledge.FrameFinder(opened.rig.config, "now", None)
    run = "recording-i1-s1-01"
    assert finder.find(run, 113) == knowledge.Proof(
        "录像 i1/s1-01 第 2 帧（离它最近的一帧）", "/recordings/i1/s1-01/2"
    )
    assert finder.find(run, 121).href is None


# --- 4: what looks wrong --------------------------------------------------------------------------


def test_nothing_suspicious(archive: ArchiveRig, site: Open) -> None:
    meet(archive, lambda looks: looks.target())
    assert '可能有问题的</h2> <p class="note"> 没有。' in site().page()


def test_two_creatures_with_nearly_the_same_name(
    archive: ArchiveRig, site: Open, db: DatabaseRig
) -> None:
    meet(
        archive,
        lambda looks: looks.target("瘦削的采集者", portrait=10),
        lambda looks: looks.target("瘦削的拾荒者", portrait=99),
    )
    (hint,) = read(db).hints
    assert hint.text == "名称只差 2 个字，头像不同，上限相同，等级相同：可能是同一种"
    assert hint.likely
    assert hint.text in site().page()
    db.write("UPDATE monster_versions SET max_hp = 343 WHERE monster_id = 1")
    (hint,) = read(db).hints
    assert not hint.likely, "like the real two, which are not the same"
    assert hint.text.endswith("多半是两种")


def test_two_creatures_with_the_same_portrait(archive: ArchiveRig, db: DatabaseRig) -> None:
    meet(
        archive,
        lambda looks: looks.target("黑斑羚", max_hp=543, hp=543),
        lambda looks: looks.target("美洲狮"),
    )
    (hint,) = read(db).hints
    assert hint.text == "头像相同，上限不同，等级相同：可能是同一种"


def test_three_different_maxima(archive: ArchiveRig, db: DatabaseRig) -> None:
    for number, hp in enumerate((480, 500)):
        meet(archive, lambda looks, hp=hp: looks.target(hp=hp, max_hp=hp), run=f"r{number}")
    meet(archive, lambda looks: looks.target(portrait=99), run="r8")
    assert read(db).hints == (), "another portrait is a version, but not other maxima"
    meet(archive, lambda looks: looks.target(hp=520, max_hp=520), run="r9")
    (hint,) = read(db).hints
    assert "3 组不同的上限" in hint.text


def test_a_candidate_met_three_times(archive: ArchiveRig, db: DatabaseRig) -> None:
    for number in range(3):
        assert read(db).hints == ()
        meet(archive, lambda looks: looks.target(), run=f"r{number}", day=number, recognizer=None)
    (hint,) = read(db).hints
    assert hint.text == "遇到了 3 次，还没有确认"


# --- 5: only reads --------------------------------------------------------------------------------


def test_the_pages_write_nothing(archive: ArchiveRig, site: Open, db: DatabaseRig) -> None:
    meet(archive, lambda looks: looks.target())
    meet(archive, lambda looks: looks.target("黑斑羚"), run="r2", recognizer=None)
    opened = site()
    done: list[bool] = []
    assert opened.rig.workbench.database is not None
    assert opened.rig.workbench.database.submit(lambda _: done.append(True))
    while not done:  # what the workbench writes about its own run
        time.sleep(0.01)
    before = db.content()
    files = {p: p.stat().st_mtime_ns for p in db.files.images.rglob("*.png")}
    picture = next(iter(files)).stem
    for path in (MONSTERS, f"{MONSTERS}?merged=1", f"{MONSTERS}/1", f"{MONSTERS}/2"):
        opened.page(path)
    assert opened.client.get(f"/knowledge/images/{picture}").status_code == 200
    assert db.content() == before
    assert {p: p.stat().st_mtime_ns for p in db.files.images.rglob("*.png")} == files


def test_the_pages_connection_cannot_write(archive: ArchiveRig, db: DatabaseRig) -> None:
    meet(archive, lambda looks: looks.target())
    conn = view._connect(db.files)  # pyright: ignore[reportPrivateUsage]
    with closing(conn), pytest.raises(sqlite3.OperationalError, match="readonly"):
        conn.execute("UPDATE monsters SET name = 'x'")


@pytest.mark.parametrize("path", [MONSTERS, f"{MONSTERS}/1", "/knowledge/images/" + "0" * 64])
def test_there_is_nothing_to_send(archive: ArchiveRig, site: Open, path: str) -> None:
    meet(archive, lambda looks: looks.target())
    assert site().client.post(path).status_code == 405


# --- 6: when something is missing -----------------------------------------------------------------


def others_work(opened: Site) -> None:
    for path in ("/", "/live", "/decisions", "/recordings"):
        assert opened.client.get(path).status_code == 200


def test_without_a_database(client: TestClient) -> None:
    for path in (MONSTERS, f"{MONSTERS}/1"):
        html = client.get(path).text
        assert "没有启用数据库" in html
        assert 'hx-post="/emergency-stop"' in html
    assert client.get("/knowledge/images/" + "0" * 64).status_code == 404


def test_a_database_of_a_newer_program(archive: ArchiveRig, site: Open, db: DatabaseRig) -> None:
    db.write("PRAGMA user_version = 99")
    opened = site()
    html = opened.page()
    assert "工作台打不开数据库" in html
    assert "version 99" in html
    others_work(opened)


def test_a_database_somebody_else_writes(archive: ArchiveRig, site: Open, db: DatabaseRig) -> None:
    with WriterLock(db.files):
        opened = site()
    assert "in use by the workbench or by another database command" in opened.page()
    others_work(opened)


def test_a_locked_database(
    archive: ArchiveRig, site: Open, db: DatabaseRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(view, "WAIT_MS", 50)
    opened = site()

    def locked(conn: sqlite3.Connection, files: object) -> Archive:
        error = sqlite3.OperationalError("database is locked")
        error.sqlite_errorcode = sqlite3.SQLITE_BUSY
        raise error

    monkeypatch.setattr(view, "_archive", locked)
    assert "数据库被别的程序占用" in opened.page()
    others_work(opened)


def test_a_damaged_database(archive: ArchiveRig, site: Open, db: DatabaseRig) -> None:
    opened = site()
    broken = DatabaseRig(db.files.directory.parent / "broken")
    broken.files.directory.mkdir(parents=True)
    broken.files.main.write_bytes(b"not a database at all" * 100)
    with pytest.raises(view.ArchiveUnreadableError, match="损坏"):
        read(broken)
    others_work(opened)


def test_an_older_database_and_none_at_all(db: DatabaseRig, archive: ArchiveRig) -> None:
    with closing(connect(db.files.main)) as conn:
        conn.execute("PRAGMA user_version = 1")
    with pytest.raises(view.ArchiveUnreadableError, match="版本不对"):
        read(db)
    with pytest.raises(view.ArchiveUnreadableError, match="还没有建"):
        read(DatabaseRig(db.files.directory / "nowhere"))


def test_a_lost_picture_is_said_to_be_lost(
    archive: ArchiveRig, site: Open, db: DatabaseRig
) -> None:
    meet(archive, lambda looks: looks.target(), recognizer=unsteady())
    for path in db.files.images.rglob("*.png"):
        path.unlink()
    opened = site()
    html = opened.page()
    assert html.count("图片不在了</span") == 2
    assert "名称图片不在了，没法核对" in html
    assert "图片不在了" in opened.page(f"{MONSTERS}/1")


# --- 7: pictures by checksum only -----------------------------------------------------------------


def test_a_picture_is_named_by_its_checksum(
    archive: ArchiveRig, site: Open, db: DatabaseRig
) -> None:
    meet(archive, lambda looks: looks.target())
    file = next(db.files.images.rglob("*.png"))
    opened = site()
    answer = opened.client.get(f"/knowledge/images/{file.stem}")
    assert answer.headers["content-type"] == "image/png"
    assert hashlib.sha256(answer.content).hexdigest() == file.stem


@pytest.mark.parametrize(
    "name",
    [
        "0" * 64,
        "0" * 63,
        "0" * 65,
        "A" * 64,
        "g" * 64,
        "0" * 64 + ".png",
        "0" * 64 + "%0A",
        "..%2F..%2Fagl.db",
        "..%5C..%5Cagl.db",
        "agl.db",
        "C:%5CWindows%5Cwin.ini",
    ],
)
def test_any_other_name_is_no_picture(archive: ArchiveRig, site: Open, name: str) -> None:
    assert site().client.get(f"/knowledge/images/{name}").status_code == 404


@pytest.mark.parametrize("number", ["0", "999", "x", "-1", "1" * 30, "٣"])
def test_no_such_creature(archive: ArchiveRig, site: Open, number: str) -> None:
    assert site().client.get(f"{MONSTERS}/{number}").status_code == 404


# --- 10 and 12: the explanation and the tabs ------------------------------------------------------


def test_the_explanation_is_folded_and_remembered(archive: ArchiveRig, site: Open) -> None:
    html = site().page()
    assert '<details class="how" data-remember="monsters-how">' in html, "not open"
    assert '<script src="/static/knowledge.js" defer></script>' in html
    script = (Path(web.__file__).parent / "static" / "knowledge.js").read_text("utf-8")
    assert "localStorage.setItem(key, box.open" in script
    assert "只有“已确认”的，反击规则才会打" in html


def test_the_explanation_uses_the_programs_numbers(
    archive: ArchiveRig, site: Open, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened = site()
    html = opened.page()
    assert "换 9 个位置各读一次" in html
    assert "0.5 秒没有变化" in html
    assert "各有 5 次读数相同" in html
    monkeypatch.setattr(tracker, "STABLE_LOOKS", 7)
    monkeypatch.setattr(tracker, "CALM_S", 0.8)
    monkeypatch.setattr(ocr, "NAME_READINGS", 11)
    html = opened.page()
    assert "换 11 个位置各读一次" in html
    assert "0.8 秒没有变化" in html
    assert "各有 7 次读数相同" in html


def test_a_new_tab_shows_on_the_pages_there_are(
    archive: ArchiveRig, site: Open, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened = site()
    tabs = re.compile(r'<nav class="tabs".*?</nav>')
    (shown,) = tabs.findall(opened.page())
    assert re.findall(r'href="([^"]+)"', shown) == [
        MONSTERS,
        "/knowledge/maps",
        "/knowledge/character",
    ]
    more = (*knowledge.TABS, knowledge.Tab("/knowledge/ores", "矿"))
    monkeypatch.setattr(knowledge, "TABS", more)
    (shown,) = tabs.findall(opened.page())
    assert re.findall(r'href="([^"]+)" aria-current="(\w+)"', shown) == [
        (MONSTERS, "true"),
        ("/knowledge/maps", "false"),
        ("/knowledge/character", "false"),
        ("/knowledge/ores", "false"),
    ]
