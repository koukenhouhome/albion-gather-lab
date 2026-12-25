"""What the knowledge base shows of the archive of creatures (Issue #155), of the player and of the
maps in the database (Issue #158). Only reads.

`read_archive` takes everything from one read transaction on a connection that cannot write
(`connect_query`), so the page agrees with itself and never holds up the writer (ADR 0014). There
are some tens of creatures, so all of them are read at once.

The database keeps what was read, not how the nine readings of a name differed. So
`candidate_checks` works out again what can be: the width of the ink from the stored picture, and a
contradiction from the other records. What is left over then has to be an unsteady name, and the
page says that this is concluded and not recorded.
"""

import itertools
import re
import sqlite3
from collections.abc import Generator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Final, Literal

import cv2
import numpy as np

from agl_agent import ocr
from agl_io.capture import Pixels
from agl_workbench.archive import tracker
from agl_workbench.archive.store import UNNAMED_PLAYER, near
from agl_workbench.db.database import Database
from agl_workbench.db.files import DatabaseFiles
from agl_workbench.db.images import image_path
from agl_workbench.db.schema import (
    DAMAGED,
    LocalDatabaseError,
    check_version,
    connect_query,
    load_migrations,
)

GOAL: Final = 10
"""How many confirmed creatures milestone v0.3 asks for (ADR 0001, decision 2)."""
WAIT_MS: Final = 1000
"""How long the page waits for a locked database before it says so."""
MANY_VERSIONS: Final = 3
"""So many different maxima of one creature are suspicious."""
MANY_MEETINGS: Final = 3
"""A candidate met so often should have been confirmed."""
_SHA256: Final = re.compile(r"[0-9a-f]{64}")
ROMAN: Final = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII")
_ORDER: Final = {"confirmed": 0, "candidate": 1, "merged": 2}

STATUSES: Final = {"confirmed": "已确认", "candidate": "候选", "merged": "已合并"}
OUTCOMES: Final = {
    "defeated": "打死了",
    "target_gone": "目标框消失（可能打死了，也可能跑了或取消了选中）",
    "target_changed": "换了目标",
    "cut_off": "没看到结尾",
}
BLOWS: Final = {"target": "它先动手", "us": "我们先动手"}


class ArchiveUnreadableError(RuntimeError):
    """The archive cannot be shown now; the message is for the page."""


@dataclass(frozen=True, slots=True)
class Image:
    """A stored picture. `there` is False when its file is gone."""

    sha256: str
    there: bool


@dataclass(frozen=True, slots=True)
class Version:
    max_hp: int
    max_mp: int
    portrait: Image | None
    first_seen: datetime
    last_seen: datetime

    @property
    def maxima(self) -> tuple[int, int]:
        return self.max_hp, self.max_mp


@dataclass(frozen=True, slots=True)
class Encounter:
    encounter_id: int
    run_id: str
    monster_id: int | None
    map_name: str | None
    started: datetime
    ended: datetime | None
    outcome: str | None
    damage_taken: int | None
    attacks_made: int | None
    first_blow: str | None
    first_frame: int
    last_frame: int

    @property
    def outcome_text(self) -> str:
        return "没有记到结尾" if self.outcome is None else OUTCOMES.get(self.outcome, self.outcome)

    @property
    def blow_text(self) -> str:
        return "没看到" if self.first_blow is None else BLOWS.get(self.first_blow, self.first_blow)

    @property
    def seconds(self) -> float | None:
        return None if self.ended is None else (self.ended - self.started).total_seconds()


@dataclass(frozen=True, slots=True)
class Reading:
    """One spelling among the raw readings of the name."""

    text: str | None
    """None: nobody tried, e.g. without the `ocr` group."""
    count: int
    lowest: float | None
    highest: float | None


@dataclass(frozen=True, slots=True)
class Check:
    """One condition for being confirmed. `passed` is None when it could not be looked at."""

    name: str
    passed: bool | None
    text: str

    @property
    def mark(self) -> str:
        return "—" if self.passed is None else "✓" if self.passed else "✗"


@dataclass(frozen=True, slots=True)
class Monster:
    monster_id: int
    name: str | None
    tier: int | None
    status: str
    merged_into: int | None
    name_image: Image | None
    first_seen: datetime
    last_seen: datetime
    versions: tuple[Version, ...]
    encounters: tuple[Encounter, ...]
    """Oldest first."""
    read_as: str | None = None
    """The last raw reading of the name that was not empty, while there is no `name`."""
    checks: tuple[Check, ...] = ()
    """Of a candidate: why it is one."""

    @property
    def title(self) -> str:
        return f"{self.name or '没读准的'}（{self.tier_text}）"

    @property
    def tier_text(self) -> str:
        if self.tier is None:
            return "等级不知道"
        return ROMAN[self.tier - 1]

    @property
    def status_text(self) -> str:
        return STATUSES[self.status]

    @property
    def portrait(self) -> Image | None:
        """Of the version seen last that has one."""
        seen = [v for v in self.versions if v.portrait is not None]
        return max(seen, key=lambda v: v.last_seen).portrait if seen else None

    @property
    def maxima(self) -> list[tuple[int, int]]:
        """The different ones, oldest first; versions may differ in the portrait alone."""
        return list(dict.fromkeys(v.maxima for v in self.versions))

    @property
    def portraits(self) -> set[str]:
        return {v.portrait.sha256 for v in self.versions if v.portrait is not None}

    @property
    def blows_text(self) -> str:
        parts = [
            f"{text} {count} 次"
            for blow, text in BLOWS.items()
            if (count := sum(e.first_blow == blow for e in self.encounters))
        ]
        return "，".join(parts) or "没看到谁先动手"

    @property
    def maps(self) -> list[str]:
        return sorted({e.map_name for e in self.encounters if e.map_name is not None})


@dataclass(frozen=True, slots=True)
class Hint:
    """Something a person should look at. Nothing is changed because of it."""

    monsters: tuple[Monster, ...]
    text: str
    likely: bool = True
    """False: probably all right, only worth a glance."""


@dataclass(frozen=True, slots=True)
class Archive:
    monsters: tuple[Monster, ...]
    """Confirmed ones first, then candidates, then merged ones; the last seen first."""
    encounters: int
    unidentified: int
    """Encounters that belong to no record."""
    hints: tuple[Hint, ...]

    def count(self, status: str) -> int:
        return sum(m.status == status for m in self.monsters)

    def find(self, monster_id: int | None) -> Monster | None:
        return next((m for m in self.monsters if m.monster_id == monster_id), None)

    def kept(self, monster: Monster) -> Monster:
        """The record this one was merged into, however often that was merged again."""
        seen: set[int] = set()
        while monster.merged_into is not None and monster.monster_id not in seen:
            seen.add(monster.monster_id)
            monster = self.find(monster.merged_into) or monster
        return monster

    def merged_from(self, monster_id: int) -> list[Monster]:
        return [m for m in self.monsters if m.merged_into == monster_id]

    def hints_on(self, monster_id: int) -> list[Hint]:
        return [h for h in self.hints if any(m.monster_id == monster_id for m in h.monsters)]


@dataclass(frozen=True, slots=True)
class Character:
    """A character of the player. The one seen last is the one being played."""

    name: str | None
    """None while it has not been read reliably."""
    first_seen: datetime
    last_seen: datetime
    versions: tuple[Version, ...]
    """The last seen first."""


@dataclass(frozen=True, slots=True)
class MapRow:
    """A row of the table `maps`: the player has been there."""

    name: str
    tier: int | None
    first_seen: datetime
    last_seen: datetime


@dataclass(frozen=True, slots=True)
class Step:
    title: str
    text: str


def steps() -> list[Step]:
    """How a record comes about. The numbers are those the program uses now."""
    return [
        Step(
            "出现目标框", f"开始记一次遭遇。目标框消失 {tracker.GONE_S:g} 秒，或者换了目标，就结束"
        ),
        Step("截两张小图", f"名称和头像。头像要 {tracker.CALM_S:g} 秒没有变化才存（挨打时会变红）"),
        Step(
            "核对名称", f"换 {ocr.NAME_READINGS} 个位置各读一次，全部相同、字数也对得上，才算读准"
        ),
        Step("核对数字", f"等级、HP 上限、MP 上限各有 {tracker.STABLE_LOOKS} 次读数相同"),
        Step("查是不是见过", "见过就加一条遭遇，没见过才新建"),
    ]


# --- reading -------------------------------------------------------------------------------------


def readable_files(database: Database | None) -> DatabaseFiles:
    """The files of a database that is open; raises `ArchiveUnreadableError` otherwise."""
    if database is None:
        raise ArchiveUnreadableError("这个工作台没有启用数据库，所以没有档案可以看。")
    status = database.status()
    if status.state == "opening":
        raise ArchiveUnreadableError("数据库正在打开，可能在升级或备份。过一会儿刷新页面。")
    if status.state == "closed":
        raise ArchiveUnreadableError("数据库已经关闭，工作台正在停止。")
    if status.state == "unavailable":
        raise ArchiveUnreadableError(
            f"工作台打不开数据库：{status.problem}。处理好以后要重新启动工作台。"
        )
    return database.files


def read_archive(files: DatabaseFiles) -> Archive:
    """Every record. Raises `ArchiveUnreadableError`."""
    with _reading(files) as conn:
        return _archive(conn, files)


def read_names(files: DatabaseFiles, monster_id: int) -> list[Reading]:
    """How the name of one record was read, the most frequent spelling first."""
    with _reading(files) as conn:
        rows = conn.execute(
            "SELECT name_raw, count(*), min(name_conf), max(name_conf) FROM observations "
            "WHERE monster_id = ? AND subject = 'target' GROUP BY name_raw "
            "ORDER BY count(*) DESC, name_raw",
            (monster_id,),
        ).fetchall()
    return [Reading(*row) for row in rows]


def read_characters(files: DatabaseFiles) -> list[Character]:
    """The player's characters, the last seen first. Raises `ArchiveUnreadableError`."""
    with _reading(files) as conn:
        images = _images(conn, files)
        versions = _versions(conn, "character", images)
        return [
            Character(
                name=None if name == UNNAMED_PLAYER else name,
                first_seen=_local(first),
                last_seen=_local(last),
                versions=tuple(
                    sorted(versions.get(number, ()), key=lambda v: v.last_seen, reverse=True)
                ),
            )
            for number, name, first, last in conn.execute(
                "SELECT character_id, name, first_seen_at, last_seen_at FROM characters "
                "ORDER BY last_seen_at DESC, character_id"
            )
        ]


def read_maps(files: DatabaseFiles) -> list[MapRow]:
    """The maps the player has been to. Raises `ArchiveUnreadableError`."""
    with _reading(files) as conn:
        return [
            MapRow(name, tier, _local(first), _local(last))
            for name, tier, first, last in conn.execute(
                "SELECT name, tier, first_seen_at, last_seen_at FROM maps ORDER BY name"
            )
        ]


def picture_file(files: DatabaseFiles, sha256: str) -> Path | None:
    """The file of a picture by the name in a URL; None unless that is a SHA-256 we have."""
    if _SHA256.fullmatch(sha256) is None:
        return None
    path = files.images / image_path(sha256)
    return path if path.is_file() else None


@contextmanager
def _reading(files: DatabaseFiles) -> Generator[sqlite3.Connection]:
    """One read transaction; what goes wrong in it becomes an `ArchiveUnreadableError`."""
    with closing(_connect(files)) as conn:
        try:
            conn.execute("BEGIN")
            yield conn
        except (sqlite3.Error, OSError) as error:
            raise _unreadable(error) from error


def _connect(files: DatabaseFiles) -> sqlite3.Connection:
    try:
        conn = connect_query(files.existing())
    except (LocalDatabaseError, sqlite3.Error) as error:
        raise _unreadable(error) from error
    try:
        conn.execute(f"PRAGMA busy_timeout = {WAIT_MS}")
        migrations = load_migrations()
        version = check_version(conn, migrations)
        if version < len(migrations):
            raise LocalDatabaseError(f"version {version}, this program needs {len(migrations)}")
    except (LocalDatabaseError, sqlite3.Error) as error:
        conn.close()
        raise _unreadable(error) from error
    return conn


def _unreadable(error: Exception) -> ArchiveUnreadableError:
    code = getattr(error, "sqlite_errorcode", 0) & 0xFF  # without the extended part
    if code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
        why = "数据库被别的程序占用。过一会儿刷新页面"
    elif code in DAMAGED:
        why = "数据库文件损坏了，恢复方法见 docs/modules/database.md"
    elif isinstance(error, LocalDatabaseError):
        why = "数据库的版本不对，或者还没有建"
    else:
        why = "读数据库出错"
    return ArchiveUnreadableError(f"{why}（{error}）")


def _images(conn: sqlite3.Connection, files: DatabaseFiles) -> dict[int, Image]:
    return {
        int(number): Image(str(sha256), (files.images / image_path(str(sha256))).is_file())
        for number, sha256 in conn.execute("SELECT image_id, sha256 FROM images")
    }


def _versions(
    conn: sqlite3.Connection, owner: Literal["monster", "character"], images: dict[int, Image]
) -> dict[int, list[Version]]:
    """By the number of the owner, oldest first."""
    versions: dict[int, list[Version]] = {}
    for number, max_hp, max_mp, portrait, first, last in conn.execute(
        f"SELECT {owner}_id, max_hp, max_mp, portrait_id, first_seen_at, last_seen_at "
        f"FROM {owner}_versions ORDER BY first_seen_at"
    ):
        versions.setdefault(number, []).append(
            Version(max_hp, max_mp, images.get(portrait), _local(first), _local(last))
        )
    return versions


def _archive(conn: sqlite3.Connection, files: DatabaseFiles) -> Archive:
    images = _images(conn, files)
    versions = _versions(conn, "monster", images)
    encounters = _encounters(conn)
    met: dict[int | None, list[Encounter]] = {}
    for encounter in encounters:
        met.setdefault(encounter.monster_id, []).append(encounter)
    monsters = [
        Monster(
            monster_id=number,
            name=name,
            tier=tier,
            status=status,
            merged_into=merged_into,
            name_image=images.get(name_image),
            first_seen=_local(first),
            last_seen=_local(last),
            versions=tuple(versions.get(number, ())),
            encounters=tuple(met.get(number, ())),
        )
        for number, name, tier, status, merged_into, name_image, first, last in conn.execute(
            "SELECT monster_id, name, tier, status, merged_into, name_image_id, first_seen_at, "
            "last_seen_at FROM monsters"
        )
    ]
    monsters = [
        m
        if m.name is not None and m.status != "candidate"
        else _explained(conn, files, m, monsters)
        for m in monsters
    ]
    monsters.sort(key=lambda m: (_ORDER[m.status], -m.last_seen.timestamp(), m.monster_id))
    return Archive(
        tuple(monsters), len(encounters), len(met.get(None, ())), tuple(suspicious(monsters))
    )


def _encounters(conn: sqlite3.Connection) -> list[Encounter]:
    return [
        Encounter(
            encounter_id=row[0],
            run_id=row[1],
            monster_id=row[2],
            map_name=row[3],
            started=_local(row[4]),
            ended=None if row[5] is None else _local(row[5]),
            outcome=row[6],
            damage_taken=row[7],
            attacks_made=row[8],
            first_blow=row[9],
            first_frame=row[10],
            last_frame=row[10] if row[11] is None else row[11],
        )
        for row in conn.execute(
            "SELECT encounter_id, run_id, monster_id, maps.name, started_at, ended_at, outcome, "
            "damage_taken, attacks_made, first_blow, first_frame_id, last_frame_id "
            "FROM encounters LEFT JOIN maps USING (map_id) ORDER BY started_at, encounter_id"
        )
    ]


def _local(text: str) -> datetime:
    return datetime.fromisoformat(text).astimezone()


# --- why a candidate is one ----------------------------------------------------------------------


def _explained(
    conn: sqlite3.Connection, files: DatabaseFiles, monster: Monster, monsters: Sequence[Monster]
) -> Monster:
    row = conn.execute(
        "SELECT name_raw, sha256 FROM observations LEFT JOIN images USING (image_id) "
        "WHERE monster_id = ? AND subject = 'target' AND name_raw IS NOT NULL "
        "ORDER BY name_raw <> '' DESC, observation_id DESC LIMIT 1",
        (monster.monster_id,),
    ).fetchone()
    read = None if row is None else str(row[0])
    picture = None if row is None or row[1] is None else picture_file(files, str(row[1]))
    return replace(
        monster,
        read_as=read or None,
        checks=candidate_checks(monster, read, picture, monsters)
        if monster.status == "candidate"
        else (),
    )


def candidate_checks(
    monster: Monster, read: str | None, picture: Path | None, monsters: Sequence[Monster]
) -> tuple[Check, ...]:
    """The conditions of docs/modules/monster-archive.md, "什么时候算已确认", for a candidate whose
    name was last read as `read` (None: never) in `picture` (None: the file is gone)."""
    like = _maybe_same(monster, read, monsters)
    fits = _fits(monster, read, picture)
    return (
        _name_check(monster, read, fits, contradicts=like is not None),
        fits,
        Check("等级和上限", True, f"各有 {tracker.STABLE_LOOKS} 次读数相同")
        if monster.tier is not None
        else Check(
            "等级和上限",
            False,
            f"上限有了，等级没有读到 {tracker.STABLE_LOOKS} 次相同的，也可能是还不认识的等级",
        ),
        _contradiction_check(monster, read, like),
    )


def _name_check(monster: Monster, read: str | None, fits: Check, *, contradicts: bool) -> Check:
    title = "名称"
    if monster.name is not None:
        return Check(title, True, f"换 {ocr.NAME_READINGS} 个位置读，全部相同")
    if read is None:
        return Check(title, False, "没有读过：启动工作台时没带文字识别，或者读取出错")
    if not read:
        return Check(title, False, "一个字都没读出来")
    if fits.passed and not contradicts:
        return Check(
            title,
            False,
            f"换 {ocr.NAME_READINGS} 个位置读，结果多半不全相同（由其他几条都通过推断，"
            "数据库里没有存每次的结果）",
        )
    return Check(title, None, "没法判断是不是每次都读得一样，先看另外几条")


def _fits(monster: Monster, read: str | None, picture: Path | None) -> Check:
    title = "字数"
    if monster.name is not None:
        return Check(title, True, "和图片的宽度对得上")
    if not read:
        return Check(title, None, "名称没读到，没有比")
    pixels = None if picture is None else _load(picture)
    if pixels is None:
        return Check(title, None, "名称图片不在了，没法核对")
    fits = ocr.name_fits(read, pixels)
    if fits is None:
        return Check(title, False, f"“{read}”里有不是汉字的字符，没法按宽度核对")
    if not fits:
        return Check(title, False, f"“{read}”和图片的宽度对不上，或者名牌被盖住了一部分")
    return Check(title, True, "和图片的宽度对得上")


def _load(picture: Path) -> Pixels | None:
    try:
        data = np.fromfile(picture, dtype=np.uint8)
    except OSError:
        return None
    pixels = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    return None if pixels is None else np.asarray(pixels, dtype=np.uint8)


def _maybe_same(monster: Monster, read: str | None, monsters: Sequence[Monster]) -> Monster | None:
    """A record of which `ArchiveStore` cannot tell whether this is a misreading of it: nearly the
    same name, the same numbers, and a portrait that nobody has seen."""
    if not read or monster.name is not None or monster.tier is None:
        return None
    for other in monsters:
        if (
            other.monster_id != monster.monster_id
            and other.status != "merged"
            and other.name is not None
            and other.tier == monster.tier
            and near(read, other.name)
            and any(
                one.maxima == two.maxima and None in (one.portrait, two.portrait)
                for one in monster.versions
                for two in other.versions
            )
        ):
            return other
    return None


def _contradiction_check(monster: Monster, read: str | None, like: Monster | None) -> Check:
    title = "和别的档案不矛盾"
    if like is not None:
        return Check(
            title,
            False,
            f"读到的“{read}”和 #{like.monster_id} {like.name}只差一两个字，等级和上限也相同，"
            "但有一边还没看到头像，分不出是认错字还是两种怪",
        )
    if monster.name is None and not read:
        return Check(title, None, "名称没读到，没有比")
    return Check(title, True, "没有等级和上限相同、名称又很像的")


# --- what looks wrong ----------------------------------------------------------------------------


def suspicious(monsters: Sequence[Monster]) -> list[Hint]:
    """Records a person should compare, the likely mistakes first."""
    hints: list[Hint] = []
    confirmed = [m for m in monsters if m.status == "confirmed"]
    for one, two in itertools.combinations(confirmed, 2):
        if (hint := _alike(one, two)) is not None:
            hints.append(hint)
    for monster in monsters:
        if monster.status != "merged" and len(monster.maxima) >= MANY_VERSIONS:
            hints.append(
                Hint((monster,), f"有 {len(monster.maxima)} 组不同的上限，可能混进了别的怪")
            )
        if monster.status == "candidate" and len(monster.encounters) >= MANY_MEETINGS:
            hints.append(Hint((monster,), f"遇到了 {len(monster.encounters)} 次，还没有确认"))
    return sorted(hints, key=lambda hint: not hint.likely)


def _alike(one: Monster, two: Monster) -> Hint | None:
    names = (one.name or "", two.name or "")
    letters = ocr.edit_distance(*names) if near(*names) else 0
    same_portrait = bool(one.portraits & two.portraits)
    if not letters and not same_portrait:
        return None
    same_maxima = bool(set(one.maxima) & set(two.maxima))
    portrait = (
        "头像相同"
        if same_portrait
        else "头像不同"
        if one.portraits and two.portraits
        else "有一边没有头像"
    )
    parts = [
        *([f"名称只差 {letters} 个字"] if letters else []),
        portrait,
        "上限相同" if same_maxima else "上限不同",
        "等级相同" if one.tier == two.tier else "等级不同",
    ]
    likely = same_portrait or same_maxima
    verdict = "可能是同一种" if likely else "多半是两种"
    return Hint((one, two), f"{'，'.join(parts)}：{verdict}", likely)
