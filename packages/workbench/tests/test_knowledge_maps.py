"""The knowledge base's pages of maps and of the player's character (Issue #158); the numbers are
its criteria."""

import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agl_agent.zone import (
    CONFIRM_LOOKS,
    LEARN_SCENES,
    SELF_DEFENCE_ZONES,
    KnownZone,
    built_in_zones,
)
from agl_agent.zone.testing import draw_line
from agl_workbench import knowledge, zone_view
from agl_workbench.archive.testing import PLAYER, ArchiveRig, LookMaker, read_drawn
from agl_workbench.archive.tracker import GONE_S
from agl_workbench.archive.view import read_archive, read_maps
from agl_workbench.db.database import Database
from agl_workbench.db.records import utc_text
from agl_workbench.db.testing import COMMIT, MOMENT, DatabaseRig
from agl_workbench.testing import BASE_URL, WorkbenchRig
from agl_workbench.web import create_app
from agl_workbench.zone_files import ZoneFiles, ZoneRecord, zone_id_of
from agl_workbench.zone_view import MapList, Place, map_list, read_pictures

MAPS, CHARACTER = "/knowledge/maps", "/knowledge/character"
HOPE, GROUND = "Prospector's Hope", "Fractured Ground"
NEW = "Amber Hollow"


@pytest.fixture
def db(tmp_path: Path) -> DatabaseRig:
    db = DatabaseRig(tmp_path)
    db.create()
    return db


@pytest.fixture
def zones(tmp_path: Path) -> Path:
    """Where the workbench of `site` keeps what it learned; not there yet."""
    return tmp_path / "data" / "zones"


@dataclass
class Site:
    client: TestClient
    rig: WorkbenchRig

    def page(self, path: str) -> str:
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
        rig = WorkbenchRig(tmp_path / "data", database)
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


def learn(
    zones: Path, name: str = NEW, *, scene: int = 0, tier: int | None = 3, run: str = "r1"
) -> str:
    """Keep a picture as the workbench does; its number."""
    zone = KnownZone(name, tier, draw_line(name, scene))
    record = ZoneRecord(
        zone_id=zone_id_of(zone),
        name=name,
        tier=tier,
        learned_at=MOMENT,
        run_id=run,
        frame_id=107,
        confidence=0.83,
        detector="zone_line",
        version="1",
    )
    ZoneFiles(zones).save(zone, record)
    return record.zone_id


def visit(db: DatabaseRig, name: str, tier: int | None = 3, day: int = 0) -> None:
    first, last = utc_text(MOMENT), utc_text(MOMENT + timedelta(days=day))
    db.write(
        "INSERT INTO maps (name, tier, first_seen_at, last_seen_at) VALUES (?, ?, ?, ?)",
        name,
        tier,
        first,
        last,
    )


def listed(zones: Path, db: DatabaseRig | None = None) -> MapList:
    if db is None:
        return map_list(read_pictures(zones), None, None)
    return map_list(read_pictures(zones), read_maps(db.files), read_archive(db.files))


def place(maps: MapList, name: str) -> Place:
    return next(p for p in maps.places if p.name == name)


def row(html: str, name: str) -> str:
    """The table row of a map."""
    escaped = name.replace("'", "&#39;")
    return next(r for r in html.split("<tr>") if f'<th scope="row">{escaped}</th>' in r)


# --- 1: every map, the picture next to the name ---------------------------------------------------


def test_every_map_is_listed_with_its_pictures(site: Open, zones: Path) -> None:
    ids = {learn(zones), learn(zones, "Silent Marsh", tier=None)}
    html = site().page(MAPS)
    built_in = built_in_zones()
    pictures = re.findall(r'src="(/knowledge/zones/[^"]+)"', html)
    assert len(pictures) == len(built_in) + 2
    assert {p.rsplit("/", 1)[1] for p in pictures} == ids | {zone_id_of(z) for z in built_in}
    names = re.findall(r'<th scope="row">([^<]+)</th>', html)
    assert {n.replace("&#39;", "'") for n in names} == {
        *(z.name for z in built_in),
        NEW,
        "Silent Marsh",
    }
    assert f"一共 <strong>{len(names)}</strong> 张地图" in html
    assert "自动登记的参考图有 2 张。" in html
    assert html.count("仓库自带") == len(built_in)
    assert "没读出" in row(html, "Silent Marsh")
    assert "<td>III</td>" in row(html, NEW)


def test_the_pictures_are_the_kept_ones(site: Open, zones: Path) -> None:
    zone_id = learn(zones)
    opened = site()
    answer = opened.client.get(f"/knowledge/zones/{zone_id}")
    assert answer.headers["content-type"] == "image/png"
    assert answer.content == (zones / f"{zone_id}.png").read_bytes()
    built_in = zone_id_of(built_in_zones()[0])
    assert opened.client.get(f"/knowledge/zones/{built_in}").content.startswith(b"\x89PNG")


# --- 2: where fighting back is allowed ------------------------------------------------------------


def test_the_page_follows_the_list_in_the_code(
    site: Open, zones: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened = site()

    def allowed() -> set[str]:
        html = opened.page(MAPS)
        return {
            name.replace("&#39;", "'")
            for name in re.findall(r'<th scope="row">([^<]+)</th>', html)
            if ">允许</span" in row(html, name.replace("&#39;", "'"))
        }

    assert allowed() == SELF_DEFENCE_ZONES
    monkeypatch.setattr(zone_view, "SELF_DEFENCE_ZONES", frozenset({GROUND, "Far Shore"}))
    assert allowed() == {GROUND, "Far Shore"}
    assert "“Far Shore”在允许反击的清单里，但没有参考图" in opened.page(MAPS)


# --- 3: where a learned one comes from ------------------------------------------------------------


def test_a_learned_map_leads_to_its_frame(site: Open, zones: Path) -> None:
    learn(zones, run="saved")
    learn(zones, "Silent Marsh", run="lost")
    opened = site()
    frames = opened.rig.config.frames_dir / "saved"
    frames.mkdir(parents=True)
    (frames / "f107.png").write_bytes(b"")
    html = opened.page(MAPS)
    found = row(html, NEW)
    assert f"自动登记，{MOMENT.astimezone():%Y-%m-%d %H:%M}" in found
    assert "置信度 0.83" in found
    assert 'href="/frames/saved/107"' in found
    assert "没有存帧，也没有录像" in row(html, "Silent Marsh")


# --- 4: what does not fit -------------------------------------------------------------------------


def test_nothing_is_wrong_with_the_programs_own_maps(zones: Path, db: DatabaseRig) -> None:
    """Not having been there yet is no fault."""
    assert listed(zones, db).hints == ()


@pytest.mark.parametrize(("other", "alike"), [("Amber Hollcw", True), ("Amber Hills", False)])
def test_two_names_a_letter_or_two_apart(
    zones: Path, db: DatabaseRig, other: str, alike: bool
) -> None:
    for name in (NEW, other):
        learn(zones, name)
        visit(db, name)
    hints = listed(zones, db).hints
    assert any("只差一两个字母" in h and NEW in h and other in h for h in hints) is alike
    assert len(hints) == alike


def test_a_picture_without_a_row_and_a_row_without_a_picture(zones: Path, db: DatabaseRig) -> None:
    learn(zones)
    visit(db, "Silent Marsh")
    missing_row, missing_picture = sorted(listed(zones, db).hints)
    assert missing_row.startswith(f"“{NEW}”有自动登记的图，数据库里没有")
    assert missing_picture.startswith("“Silent Marsh”只在数据库里，没有参考图")
    assert listed(zones).hints == (), "nobody can say what is missing in an unread database"


def test_a_learned_picture_of_an_allowed_map_is_to_be_checked(zones: Path, db: DatabaseRig) -> None:
    learn(zones, HOPE, scene=3)
    visit(db, HOPE)
    (hint,) = listed(zones, db).hints
    assert "允许反击，又有自动登记的图" in hint


def test_pictures_with_different_tiers(zones: Path, db: DatabaseRig) -> None:
    learn(zones, tier=2)
    learn(zones, scene=3, tier=3)
    visit(db, NEW)
    (hint,) = listed(zones, db).hints
    assert "等级不一样" in hint


# --- the creatures and the times ------------------------------------------------------------------


def test_creatures_met_there_and_when(site: Open, db: DatabaseRig) -> None:
    archive = ArchiveRig(db)
    looks = LookMaker("r1", MOMENT)
    reads = read_drawn({"偷猎者": "偷猎者"})
    archivist = archive.archivist(looks, reads, current_map=lambda: GROUND)
    for _ in range(20):
        archivist.look(looks.target("偷猎者"))
    for _ in range(round(GONE_S * 20) + 1):
        archivist.look(looks.quiet())
    archivist.close()
    db.write("UPDATE maps SET last_seen_at = ?", utc_text(MOMENT + timedelta(days=2)))
    html = site().page(MAPS)
    found = row(html, GROUND)
    assert "1 种" in found
    assert re.search(r'<a href="/knowledge/monsters/1"[^>]*>#1 偷猎者', found)
    assert f"{(MOMENT + timedelta(days=2)).astimezone():%Y-%m-%d %H:%M}" in found
    assert "没有去过的记录" in row(html, HOPE)
    assert html.index(">Prospector") < html.index(">Fractured") < html.index(">Steppe"), (
        "allowed ones first, then the last seen"
    )


def test_a_creature_merged_twice_counts_as_the_one_that_is_kept(
    zones: Path, db: DatabaseRig
) -> None:
    archive = ArchiveRig(db)
    names = ("偷猎者", "黑斑羚", "美洲狮")
    looks = LookMaker("r1", MOMENT)
    archivist = archive.archivist(
        looks, read_drawn({n: n for n in names}), current_map=lambda: GROUND
    )
    for shade, name in enumerate(names, 1):
        for _ in range(20):
            archivist.look(looks.target(name, portrait=60 * shade))
        for _ in range(round(GONE_S * 20) + 1):
            archivist.look(looks.quiet())
    archivist.close()
    assert len(place(listed(zones, db), GROUND).monsters) == 3
    for old, new in ((1, 2), (2, 3)):
        db.write(
            "UPDATE monsters SET status = 'merged', merged_into = ? WHERE monster_id = ?", new, old
        )
    assert [m.monster_id for m in place(listed(zones, db), GROUND).monsters] == [3]


# --- 5: the character -----------------------------------------------------------------------------


def play(db: DatabaseRig) -> None:
    """The energy goes to and fro with the gathering tool; the first one is used again at last."""
    archive = ArchiveRig(db)
    name = PLAYER[:6]
    for day, (hp, mp) in enumerate(((2305, 351), (2307, 352), (2307, 319), (2307, 352))):
        looks = LookMaker(f"r{day}", MOMENT + timedelta(days=day))
        archivist = archive.archivist(looks, read_drawn({name: name}))
        for _ in range(40):
            archivist.look(looks.quiet(max_hp=hp, max_mp=mp))
        archivist.close()


def test_every_maximum_and_the_one_in_use(site: Open, db: DatabaseRig) -> None:
    play(db)
    opened = site()
    html = opened.page(CHARACTER)
    shown = [r for r in html.split("<tr>") if 'class="portrait"' in r]
    maxima = [re.findall(r"\d+ / \d+", r)[0] for r in shown]
    assert maxima == ["2307 / 352", "2307 / 319", "2305 / 351"], "the last seen first"
    assert ["现在用的" in r for r in shown] == [True, False, False]
    assert "HP <strong>2307</strong> / MP <strong>352</strong>" in html
    assert "血量降到 <strong>1153</strong>" in html
    assert "1152 或更少" in shown[2]
    assert "不是错误" in html
    picture = re.findall(r'src="(/knowledge/images/[^"]+)"', html)[0]
    assert opened.client.get(picture).status_code == 200


def test_the_stop_line_is_the_setting_of_the_run(site: Open, db: DatabaseRig) -> None:
    play(db)
    opened = site()
    machine = opened.rig.workbench.fight_shadow._machine  # pyright: ignore[reportPrivateUsage]
    machine.params = replace(machine.params, min_health=0.4)
    html = opened.page(CHARACTER)
    assert "血量低于 40%" in html
    assert "血量降到 <strong>922</strong>" in html


@pytest.mark.parametrize("share", [0.5, 0.4, 0.3])
@pytest.mark.parametrize("maximum", [1, 10, 2305, 2307])
def test_the_stop_line_is_where_the_rule_stops(maximum: int, share: float) -> None:
    line = knowledge.stop_health(maximum, share)
    assert line / maximum < share <= (line + 1) / maximum


def test_no_character_yet(site: Open) -> None:
    assert "还没有记录" in site().page(CHARACTER)


def test_a_character_whose_name_was_not_read(site: Open, db: DatabaseRig) -> None:
    play(db)
    db.write("UPDATE characters SET name = '自己'")
    assert "名字还没读准" in site().page(CHARACTER)


# --- 6: only reads, and what is missing -----------------------------------------------------------


def test_the_pages_write_nothing(site: Open, db: DatabaseRig, zones: Path) -> None:
    learn(zones)
    play(db)
    opened = site()
    done: list[bool] = []
    assert opened.rig.workbench.database is not None
    assert opened.rig.workbench.database.submit(lambda _: done.append(True))
    while not done:  # what the workbench writes about its own run
        time.sleep(0.01)

    def files() -> dict[Path, int]:
        return {p: p.stat().st_mtime_ns for p in zones.iterdir()}

    before = db.content(), files()
    for path in (MAPS, CHARACTER):
        opened.page(path)
        assert opened.client.post(path).status_code == 405
    assert (db.content(), files()) == before


def test_without_a_database(client: TestClient) -> None:
    html = client.get(MAPS).text
    assert "没有启用数据库" in html
    assert "还没有自动登记过地图（没有 zones 目录）" in html
    assert html.count('class="zone-picture"') == len(built_in_zones()), "still worth seeing"
    assert "没有启用数据库" in client.get(CHARACTER).text


def test_files_that_cannot_be_used(site: Open, zones: Path) -> None:
    lost = learn(zones)
    (zones / f"{lost}.png").unlink()
    (zones / "broken.json").write_text("{", encoding="utf-8")
    (zones / "alone.png").write_bytes(b"")
    html = site().page(MAPS)
    assert f"“{NEW}”的参考图 {lost}.png 不在了或读不了" in html
    assert "broken.json 读不了" in html
    assert "alone.png 没有同名的 JSON" in html


def test_a_directory_that_cannot_be_read(tmp_path: Path) -> None:
    (tmp_path / "zones").write_text("a file", encoding="utf-8")
    kept = read_pictures(tmp_path / "zones")
    assert "zones 目录读不了" in kept.learned_text
    assert len(kept.pictures) == len(built_in_zones())


@pytest.mark.parametrize(
    "name",
    ["amber-hollow", "..%2Fsecret", "..%5Csecret", "C:%5Csecret", "secret", "note", "*"],
)
def test_any_other_name_is_no_picture(site: Open, zones: Path, name: str) -> None:
    learn(zones)
    (zones.parent / "secret.png").write_bytes(b"secret")
    (zones / "note.txt").write_bytes(b"secret")
    assert site().client.get(f"/knowledge/zones/{name}").status_code == 404


# --- 7: the explanation ---------------------------------------------------------------------------


def test_the_explanation_uses_the_programs_numbers(
    site: Open, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened = site()
    html = opened.page(MAPS)
    assert '<details class="how" data-remember="maps-how">' in html, "folded"
    assert f"连续 {CONFIRM_LOOKS} 次" in html
    assert f"在 {LEARN_SCENES} 种不同的背景前" in html
    monkeypatch.setattr(knowledge, "LEARN_SCENES", 6)
    assert "在 6 种不同的背景前" in opened.page(MAPS)
