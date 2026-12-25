"""What the knowledge base shows of the maps (Issue #158). Only reads.

A map is known from up to three places: the pictures that come with the program, those the
workbench learned (`agl_workbench.zone_files`), and its row in the database, written when the player
was there.
`map_list` puts them together by name and says what does not fit. Where the agent may fight back is
`agl_agent.zone.SELF_DEFENCE_ZONES`, in the code on purpose.

The player's zone is still decided by `ZoneFiles.load`. This module reads the same files again
because it also has to show those that are left out there, and why.
"""

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import cv2

from agl_agent.zone import (
    SELF_DEFENCE_ZONES,
    KnownZone,
    KnownZones,
    built_in_zones,
    load_line_picture,
    misread_of,
)
from agl_workbench.archive.view import ROMAN, Archive, MapRow, Monster
from agl_workbench.zone_files import ZoneRecord, zone_id_of

_FORGET: Final = "停掉工作台，删掉 zones 里那一对文件（PNG 和 JSON），再启动"


@dataclass(frozen=True, slots=True)
class ZonePicture:
    """A picture a map is told by."""

    zone_id: str
    """Names it in a URL; of a learned one also its files."""
    name: str
    tier: int | None
    record: ZoneRecord | None
    """Where it was learned; None when it comes with the program."""
    usable: bool
    """False: no name can be found in it, so nothing is compared with it."""


@dataclass(frozen=True, slots=True)
class Pictures:
    pictures: tuple[ZonePicture, ...]
    problems: tuple[str, ...]
    """Files that are left out, and why."""
    learned_text: str
    """How many were learned, or why there are none."""


@dataclass(frozen=True, slots=True)
class Place:
    """One map, by its name."""

    name: str
    tier: int | None
    allowed: bool
    """Whether the agent may fight back there."""
    pictures: tuple[ZonePicture, ...]
    row: MapRow | None
    monsters: tuple[Monster, ...]
    """Those met there; a merged one counts as the one it was merged into."""

    @property
    def tier_text(self) -> str:
        """As the game writes it, to compare with the picture."""
        return "没读出" if self.tier is None else ROMAN[self.tier - 1]

    @property
    def learned(self) -> bool:
        return any(picture.record is not None for picture in self.pictures)


@dataclass(frozen=True, slots=True)
class MapList:
    places: tuple[Place, ...]
    """Where fighting back is allowed first, then the last seen."""
    hints: tuple[str, ...]
    """What a person should look at. Nothing is changed because of it."""
    learned_text: str


def read_pictures(directory: Path) -> Pictures:
    """The pictures that come with the program and those in `directory`. Never raises."""
    found: list[ZonePicture] = []
    problems: list[str] = []
    try:
        found += [_picture(zone_id_of(zone), zone, None) for zone in built_in_zones()]
    except (OSError, ValueError) as error:
        problems.append(f"仓库自带的参考图读不了：{error}")
    try:
        files = sorted(directory.iterdir())
    except FileNotFoundError:
        return Pictures(tuple(found), tuple(problems), "还没有自动登记过地图（没有 zones 目录）。")
    except OSError as error:
        return Pictures(tuple(found), tuple(problems), f"zones 目录读不了：{error}")
    records = [file for file in files if file.suffix == ".json"]
    learned = 0
    for file in records:
        try:
            record = ZoneRecord.model_validate_json(file.read_bytes())
        except (OSError, ValueError) as error:  # ValidationError is a ValueError
            problems.append(f"{file.name} 读不了，识别时不用它：{error}")
            continue
        try:
            picture = load_line_picture(file.with_suffix(".png"))
        except (OSError, ValueError) as error:
            problems.append(
                f"“{record.name}”的参考图 {file.stem}.png 不在了或读不了，识别时不用它：{error}"
            )
            continue
        learned += 1
        found.append(_picture(file.stem, KnownZone(record.name, record.tier, picture), record))
    stems = {file.stem for file in records}
    problems += [
        f"{file.name} 没有同名的 JSON，不知道是哪张地图，识别时不用它"
        for file in files
        if file.suffix == ".png" and file.stem not in stems
    ]
    text = f"自动登记的参考图有 {learned} 张。" if learned else "还没有自动登记过地图。"
    return Pictures(tuple(found), tuple(problems), text)


def picture_png(directory: Path, zone_id: str) -> bytes | None:
    """The picture of that name, as a PNG. The name is compared with those there are and never
    becomes part of a path."""
    try:
        for file in directory.iterdir():
            if file.suffix == ".png" and file.stem == zone_id:
                return file.read_bytes()
    except OSError:
        pass  # it may still be one of the program's own
    try:
        for zone in built_in_zones():
            if zone_id_of(zone) == zone_id:
                ok, png = cv2.imencode(".png", zone.picture)
                return png.tobytes() if ok else None
    except OSError, ValueError:
        pass
    return None


def map_list(kept: Pictures, rows: Sequence[MapRow] | None, archive: Archive | None) -> MapList:
    """Every map that is known from anywhere. `rows` and `archive` are None when the database cannot
    be read: then nothing is said about what is missing in it."""
    by_name = {row.name: row for row in rows or ()}
    pictures: dict[str, list[ZonePicture]] = {}
    for picture in kept.pictures:
        pictures.setdefault(picture.name, []).append(picture)
    places: list[Place] = []
    for name in {*pictures, *by_name, *SELF_DEFENCE_ZONES}:
        shown, row = pictures.get(name, []), by_name.get(name)
        tiers = [p.tier for p in shown] + [None if row is None else row.tier]
        places.append(
            Place(
                name=name,
                tier=next((tier for tier in tiers if tier is not None), None),
                allowed=name in SELF_DEFENCE_ZONES,
                pictures=tuple(shown),
                row=row,
                monsters=() if archive is None else _met_at(archive, name),
            )
        )
    places.sort(key=_order)
    hints = [*_wrong(places, database=rows is not None), *kept.problems]
    return MapList(tuple(places), tuple(hints), kept.learned_text)


def _picture(zone_id: str, zone: KnownZone, record: ZoneRecord | None) -> ZonePicture:
    return ZonePicture(zone_id, zone.name, zone.tier, record, KnownZones().add(zone))


def _order(place: Place) -> tuple[bool, float, str]:
    seen = math.inf if place.row is None else -place.row.last_seen.timestamp()
    return not place.allowed, seen, place.name


def _met_at(archive: Archive, name: str) -> tuple[Monster, ...]:
    met: dict[int, Monster] = {}
    for monster in archive.monsters:
        if name in monster.maps:
            kept = archive.kept(monster)
            met[kept.monster_id] = kept
    return tuple(met.values())


def _wrong(places: Sequence[Place], *, database: bool) -> list[str]:
    hints = [
        f"“{one.name}”和“{two.name}”只差一两个字母，可能有一个登记错了。看图核对，"
        f"错的那个有自动登记的图时，{_FORGET}。"
        for one, two in itertools.combinations(places, 2)
        if misread_of(one.name, (two.name,)) is not None
    ]
    for place in places:
        if place.allowed and place.learned:
            hints.append(
                f"“{place.name}”允许反击，又有自动登记的图，请看图核对名字：登记错了会在别的地图"
                f"反击。错了就{_FORGET}。"
            )
        if place.allowed and not place.pictures:
            hints.append(f"“{place.name}”在允许反击的清单里，但没有参考图，现在还认不出来。")
        elif not place.pictures:
            hints.append(
                f"“{place.name}”只在数据库里，没有参考图：图没有存上，或者登记错了已经删掉。"
                "留着这一行不影响识别。"
            )
        if database and place.learned and place.row is None:
            hints.append(
                f"“{place.name}”有自动登记的图，数据库里没有：当时没有启用数据库，"
                "或者那次写入丢了。再去一次会补上。"
            )
        if len({p.tier for p in place.pictures if p.tier is not None}) > 1:
            hints.append(f"“{place.name}”的几张参考图等级不一样，请看图核对。")
        if any(not p.usable for p in place.pictures):
            hints.append(f"“{place.name}”有一张参考图里找不到名字，识别时不用它。")
    return hints
