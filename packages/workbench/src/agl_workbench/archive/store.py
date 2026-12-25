"""Writing the archive: the jobs for the database's thread, and what is the same creature (#127).

`ArchiveStore` makes jobs; whoever runs them (the workbench's `Database`, or the import) runs each
in a transaction of its own. Every job can stand alone, because an earlier one may have been
lost, and every job can run twice: importing a recording again changes nothing.

What a creature is told by, in this order (the table is in docs/modules/monster-archive.md):

1. its checked name and its level;
2. the picture of its name, which is the same to the pixel every time, and its level: finds the
   candidates whose name could not be read;
3. a name one or two characters off, when level, maxima and portrait are the same: a misreading.
   Until both portraits have been seen nobody can say; the encounter then stays unidentified.

Otherwise it is new. It is confirmed once name and level are known; `Archivist` files nothing
before several looks agree on the numbers. Rows are never deleted: a second record of one creature
is marked `merged`, and whatever points to it is followed to the one that is kept.
"""

import hashlib
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Final, Literal

import cv2
import numpy as np

from agl_agent.ocr import CheckedName, edit_distance
from agl_workbench.archive.evidence import (
    EncounterKey,
    Ending,
    Picture,
    PlayerFacts,
    Row,
    TargetFacts,
)
from agl_workbench.archive.known import Index, KnownMonster, KnownMonsters, Numbers
from agl_workbench.db.files import DatabaseFiles
from agl_workbench.db.images import ImageKind, image_path, save_image
from agl_workbench.db.maps import record_map
from agl_workbench.db.records import Job, utc_text
from agl_workbench.screenshot import encode

MISREAD: Final = 2
"""How many characters a misread name may differ in."""
MAX_IMAGES: Final = 5000
"""How many pictures the archive keeps at most: about 50 MB of small PNGs. A creature needs two, so
this is only reached when something goes wrong; rows are still written then, without pictures."""
UNNAMED_PLAYER: Final = "自己"
"""The player's name until it has been read."""


@dataclass(frozen=True, slots=True)
class _Monster:
    monster_id: int
    name: str | None
    tier: int | None
    status: str
    merged_into: int | None
    name_image: int | None


@dataclass(frozen=True, slots=True)
class _Version:
    version_id: int
    max_hp: int
    max_mp: int
    portrait: int | None


type _Owner = Literal["monster", "character"]


class ArchiveStore:
    """Its jobs share what was read from the disk, so they must all run on one thread."""

    def __init__(self, files: DatabaseFiles, *, max_images: int = MAX_IMAGES) -> None:
        self._files = files
        self._max_images = max_images
        self._book: list[tuple[Picture, str]] | None = None
        """Every stored picture and the SHA-256 of its file."""
        self.known = KnownMonsters()
        self.full = False
        """`max_images` is reached; may be read from any thread."""

    # --- jobs ----------------------------------------------------------------------------------

    def note(
        self,
        key: EncounterKey,
        rows: Sequence[Row],
        picture: Picture,
        portrait: Picture | None,
        name: CheckedName | None,
    ) -> Job:
        """Store raw readings of the target. `portrait` is the one at rest."""

        def job(conn: sqlite3.Connection) -> None:
            encounter = self._encounter(conn, key, rows[-1].frame_id)
            if encounter is None:
                return
            name_id = self._save(conn, picture, ImageKind.NAME, key.started)
            portrait_id = (
                None
                if portrait is None
                else self._save(conn, portrait, ImageKind.MONSTER_PORTRAIT, key.started)
            )
            conn.executemany(
                "INSERT INTO observations (run_id, frame_id, subject, seen_at, name_raw, "
                "name_conf, tier, hp, max_hp, mp, max_mp, image_id, portrait_id, monster_id, "
                "encounter_id, reader_version) SELECT ?, ?, 'target', ?, ?, ?, ?, ?, ?, ?, ?, ?, "
                "?, monster_id, encounter_id, ? FROM encounters WHERE encounter_id = ? "
                "ON CONFLICT DO NOTHING",
                [
                    (
                        key.run_id,
                        row.frame_id,
                        utc_text(row.seen),
                        None if name is None else name.text,
                        None if name is None else name.confidence,
                        row.tier,
                        row.hp,
                        row.max_hp,
                        row.mp,
                        row.max_mp,
                        name_id,
                        portrait_id if row.calm else None,
                        _reader(row.reader, name),
                        encounter,
                    )
                    for row in rows
                ],
            )

        return job

    def file(self, key: EncounterKey, facts: TargetFacts) -> Job:
        """Add the creature to the archive, or bring its record up to date."""

        def job(conn: sqlite3.Connection) -> None:
            encounter = self._encounter(conn, key, facts.last_frame)
            if encounter is None:
                return
            name_id = self._save(conn, facts.picture, ImageKind.NAME, facts.first_seen)
            portrait_id = (
                None
                if facts.portrait is None
                else self._save(conn, facts.portrait, ImageKind.MONSTER_PORTRAIT, facts.first_seen)
            )
            monster_id = self._file(conn, facts, name_id, portrait_id)
            if monster_id is None:
                return
            self._link(conn, encounter, monster_id)
            for (earlier,) in conn.execute(
                "SELECT DISTINCT encounter_id FROM encounters JOIN observations o "
                "USING (encounter_id) WHERE encounters.monster_id IS NULL AND o.image_id = ? "
                "AND o.tier = ? AND o.max_hp = ? AND o.max_mp = ?",
                (name_id, facts.tier, facts.max_hp, facts.max_mp),
            ).fetchall():  # too short to add the creature, long enough to be told now
                self._link(conn, int(earlier), monster_id)

        return job

    def finish(self, key: EncounterKey, ending: Ending, guess: TargetFacts | None) -> Job:
        """Close an encounter. `guess` is what its few looks say; it only finds a creature the
        archive has already and never adds or changes one."""

        def job(conn: sqlite3.Connection) -> None:
            encounter = self._encounter(conn, key, ending.last_frame)
            if encounter is None:
                return
            conn.execute(
                "UPDATE encounters SET ended_at = ?, last_frame_id = ?, outcome = ?, "
                "attacked_us = ?, damage_taken = ?, attacks_made = ?, first_blow = ? "
                "WHERE encounter_id = ?",
                (
                    utc_text(ending.ended),
                    ending.last_frame,
                    ending.outcome.value,
                    ending.attacked_us,
                    ending.damage_taken,
                    ending.attacks_made,
                    None if ending.first_blow is None else ending.first_blow.value,
                    encounter,
                ),
            )
            row = conn.execute(
                "SELECT monster_id FROM encounters WHERE encounter_id = ?", (encounter,)
            ).fetchone()
            if row[0] is None and guess is not None and guess.tier is not None:
                numbers = (guess.tier, guess.max_hp, guess.max_mp)
                known = self._read_index(conn).find(guess.picture, numbers)
                if known is not None:
                    self._link(conn, encounter, known.monster_id)

        return job

    def player(self, facts: PlayerFacts) -> Job:
        """Bring the player's own record up to date."""

        def job(conn: sqlite3.Connection) -> None:
            _know_run(conn, facts.run_id, facts.seen)
            seen = utc_text(facts.seen)
            character = _character(conn, facts.name, seen)
            portrait = self._save(conn, facts.portrait, ImageKind.PLAYER_PORTRAIT, facts.seen)
            _keep_version(
                conn, "character", character, facts.max_hp, facts.max_mp, portrait, seen, seen
            )
            conn.execute(
                "INSERT INTO observations (run_id, frame_id, subject, seen_at, name_raw, "
                "name_conf, hp, max_hp, mp, max_mp, portrait_id, character_id, reader_version) "
                "VALUES (?, ?, 'self', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
                (
                    facts.run_id,
                    facts.frame_id,
                    seen,
                    None if facts.name is None else facts.name.text,
                    None if facts.name is None else facts.name.confidence,
                    facts.hp,
                    facts.max_hp,
                    facts.mp,
                    facts.max_mp,
                    portrait,
                    character,
                    _reader(facts.reader, facts.name),
                ),
            )

        return job

    def refresh(self, conn: sqlite3.Connection) -> None:
        """A job: read the archive into `known`. In a transaction after the one that changed it, so
        that nothing is known that was not stored."""
        self.known.replace(self._read_index(conn))

    # --- encounters ------------------------------------------------------------------------------

    def _encounter(
        self, conn: sqlite3.Connection, key: EncounterKey, last_frame: int
    ) -> int | None:
        """The encounter's number, made if it is new. None when another look at the same moments is
        in the database already: the workbench archived them live, and this is their recording."""
        _know_run(conn, key.run_id, key.started)
        row = conn.execute(
            "SELECT encounter_id, first_frame_id FROM encounters WHERE run_id = ? "
            "AND first_frame_id <= ? AND coalesce(last_frame_id, first_frame_id) >= ? "
            "ORDER BY first_frame_id = ? DESC LIMIT 1",
            (key.run_id, last_frame, key.first_frame, key.first_frame),
        ).fetchone()
        if row is None:
            # Not just looked up: the zone monitor's job for a new map may come later or be lost.
            map_id = (
                None if key.map_name is None else record_map(conn, key.map_name, None, key.started)
            )
            row = conn.execute(
                "INSERT INTO encounters (run_id, map_id, started_at, first_frame_id, "
                "last_frame_id) VALUES (?, ?, ?, ?, ?) RETURNING encounter_id, first_frame_id",
                (key.run_id, map_id, utc_text(key.started), key.first_frame, last_frame),
            ).fetchone()
        elif row[1] != key.first_frame:
            return None
        conn.execute(
            "UPDATE encounters SET last_frame_id = max(last_frame_id, ?) WHERE encounter_id = ?",
            (last_frame, row[0]),
        )
        return int(row[0])

    @staticmethod
    def _link(conn: sqlite3.Connection, encounter: int, monster: int) -> None:
        conn.execute(
            "UPDATE encounters SET monster_id = ? WHERE encounter_id = ?", (monster, encounter)
        )
        conn.execute(
            "UPDATE observations SET monster_id = ? WHERE encounter_id = ? AND subject = 'target'",
            (monster, encounter),
        )

    # --- creatures -------------------------------------------------------------------------------

    def _file(
        self,
        conn: sqlite3.Connection,
        facts: TargetFacts,
        name_image: int | None,
        portrait: int | None,
    ) -> int | None:
        """The number of the creature; None while it may be a known one whose name was misread, and
        there is no portrait yet to tell."""
        monsters = _monsters(conn)
        found = _by_name(monsters, facts) or _by_picture(conn, monsters, facts, name_image)
        if found is None or found.name is None:  # before a candidate gets the name that was read
            near, unclear = _misread(conn, monsters, facts, portrait)
            if near is None and found is None and unclear:
                return None
            if near is None and unclear:
                facts = replace(facts, name=None)  # the candidate waits for its name
            found = near or found
        if found is not None:
            found = _full_record(monsters, found, facts)
        first, last = utc_text(facts.first_seen), utc_text(facts.last_seen)
        if found is None:
            monster_id = int(
                conn.execute(
                    "INSERT INTO monsters (name, tier, name_image_id, first_seen_at, last_seen_at) "
                    "VALUES (?, ?, ?, ?, ?) RETURNING monster_id",
                    (facts.sure_name, facts.tier, name_image, first, last),
                ).fetchone()[0]
            )
        else:
            monster_id = found.monster_id
            # The picture belongs to the name: when the game draws the name in a new way, the new
            # picture is the one to be recognised by.
            read = facts.sure_name is not None and found.name in (None, facts.sure_name)
            image = name_image or found.name_image if read else found.name_image or name_image
            conn.execute(
                "UPDATE monsters SET name = coalesce(name, ?), tier = coalesce(tier, ?), "
                "name_image_id = ?, first_seen_at = min(first_seen_at, ?), "
                "last_seen_at = max(last_seen_at, ?) WHERE monster_id = ?",
                (facts.sure_name, facts.tier, image, first, last, monster_id),
            )
        conn.execute(
            "UPDATE monsters SET status = 'confirmed' WHERE monster_id = ? "
            "AND status = 'candidate' AND name IS NOT NULL AND tier IS NOT NULL",
            (monster_id,),
        )
        _keep_version(
            conn, "monster", monster_id, facts.max_hp, facts.max_mp, portrait, first, last
        )
        _merge_doubles(conn, monster_id, facts, name_image, portrait)
        return monster_id

    def _read_index(self, conn: sqlite3.Connection) -> Index:
        pictures = {sha256: picture for picture, sha256 in self._pictures(conn)}
        names = {
            int(row[0]): pictures[row[1]]
            for row in conn.execute("SELECT image_id, sha256 FROM images")
            if row[1] in pictures
        }
        monsters = _monsters(conn)
        found: dict[Numbers, list[tuple[Picture, KnownMonster]]] = {}
        for monster in monsters.values():
            kept = _kept(monsters, monster)
            if monster.name_image not in names:
                continue
            known = KnownMonster(
                kept.monster_id, kept.name, kept.tier, confirmed=kept.status == "confirmed"
            )
            maxima = {(v.max_hp, v.max_mp) for v in _versions(conn, "monster", kept.monster_id)}
            for max_hp, max_mp in maxima:
                same = found.setdefault((kept.tier, max_hp, max_mp), [])
                same.append((names[monster.name_image], known))
        states = [monster.status for monster in monsters.values()]
        return Index(found, states.count("confirmed"), states.count("candidate"))

    # --- pictures --------------------------------------------------------------------------------

    def _pictures(self, conn: sqlite3.Connection) -> list[tuple[Picture, str]]:
        """The stored pictures; read from the disk once."""
        if self._book is None:
            book: list[tuple[Picture, str]] = []
            for (sha256,) in conn.execute("SELECT sha256 FROM images"):
                file = self._files.images / image_path(str(sha256))
                data = (
                    np.fromfile(file, dtype=np.uint8) if file.is_file() else np.empty(0, np.uint8)
                )
                pixels = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
                if pixels is not None:  # one that is lost is simply stored again
                    book.append((Picture(np.asarray(pixels, dtype=np.uint8)), str(sha256)))
            self._book = book
        return self._book

    def _save(
        self, conn: sqlite3.Connection, picture: Picture, kind: ImageKind, seen: datetime
    ) -> int | None:
        """The number of the picture or of one like it, stored if there is none; None when there are
        too many already. So two records show the same thing when their numbers are equal."""
        book = self._pictures(conn)
        for known, sha256 in book:
            if known.like(picture):
                row = conn.execute(
                    "SELECT image_id FROM images WHERE sha256 = ?", (sha256,)
                ).fetchone()
                if row is not None:  # not there when the job that stored it was rolled back
                    return int(row[0])
        if int(conn.execute("SELECT count(*) FROM images").fetchone()[0]) >= self._max_images:
            self.full = True
            return None
        png = encode(picture.pixels, "png")
        image_id = save_image(conn, self._files, png, kind, seen)
        book.append((picture, hashlib.sha256(png).hexdigest()))
        return image_id


def _know_run(conn: sqlite3.Connection, run_id: str, seen: datetime) -> None:
    """The run is normally there; when its own job was lost, every row that names it would be
    refused."""
    conn.execute(
        "INSERT INTO runs (run_id, started_at) VALUES (?, ?) ON CONFLICT DO NOTHING",
        (run_id, utc_text(seen)),
    )


# --- what is the same creature -------------------------------------------------------------------


def _monsters(conn: sqlite3.Connection) -> dict[int, _Monster]:
    rows = conn.execute(
        "SELECT monster_id, name, tier, status, merged_into, name_image_id FROM monsters "
        "ORDER BY monster_id"
    )
    return {int(row[0]): _Monster(*row) for row in rows}


def _kept(monsters: dict[int, _Monster], monster: _Monster) -> _Monster:
    """The record that stands for this one; itself unless it was merged."""
    seen: set[int] = set()
    while monster.merged_into is not None and monster.monster_id not in seen:
        seen.add(monster.monster_id)
        monster = monsters[monster.merged_into]
    return monster


def _by_name(monsters: dict[int, _Monster], facts: TargetFacts) -> _Monster | None:
    if facts.sure_name is None or facts.tier is None:
        return None
    for monster in monsters.values():
        if (monster.name, monster.tier) == (facts.sure_name, facts.tier):
            return _kept(monsters, monster)
    return None


def _full_record(monsters: dict[int, _Monster], found: _Monster, facts: TargetFacts) -> _Monster:
    """`found`, or the record that has already the name and level it would get now."""
    wanted = (found.name or facts.sure_name, found.tier or facts.tier)
    if None not in wanted:
        for monster in monsters.values():
            if (monster.name, monster.tier) == wanted:
                return _kept(monsters, monster)
    return found


def _by_picture(
    conn: sqlite3.Connection,
    monsters: dict[int, _Monster],
    facts: TargetFacts,
    name_image: int | None,
) -> _Monster | None:
    """One with the same name, whether it could be read or not. When a level is missing, on either
    side, the maxima have to be the same instead."""
    if name_image is None:
        return None
    alike = [m for m in monsters.values() if m.name_image == name_image]
    for monster in alike:
        kept = _kept(monsters, monster)
        if facts.tier is not None and kept.tier == facts.tier:
            return kept
    for monster in alike:
        kept = _kept(monsters, monster)
        if None in (facts.tier, kept.tier) and _has_maxima(conn, kept.monster_id, facts):
            return kept
    return None


def _misread(
    conn: sqlite3.Connection,
    monsters: dict[int, _Monster],
    facts: TargetFacts,
    portrait: int | None,
) -> tuple[_Monster | None, bool]:
    """One whose name is nearly the one read, while nothing else is different; and whether there is
    one of which that cannot be told, because a portrait is missing."""
    unclear = False
    if facts.name is None or facts.tier is None:
        return None, unclear
    for monster in monsters.values():
        if (
            monster.merged_into is None
            and monster.name is not None
            and monster.tier == facts.tier
            and _near(facts.name.text, monster.name)
        ):
            same = _looks_alike(conn, monster.monster_id, facts, portrait)
            if same:
                return monster, False
            unclear = unclear or same is None
    return None, unclear


def _merge_doubles(
    conn: sqlite3.Connection,
    monster_id: int,
    facts: TargetFacts,
    name_image: int | None,
    portrait: int | None,
) -> None:
    """Mark candidates that turn out to be this creature, now that it is confirmed: those with the
    same picture of the name, and those with the same portrait whose uncertain reading nearly is its
    name. Whatever is merged counts as confirmed, so a portrait nobody has seen is not enough."""
    monsters = _monsters(conn)
    kept = monsters[monster_id]
    if kept.status != "confirmed" or kept.name is None:
        return
    for other in monsters.values():
        if other.status != "candidate" or other.tier not in (None, kept.tier):
            continue
        if name_image is not None and other.name_image == name_image:
            same = _has_maxima(conn, other.monster_id, facts)
        else:
            same = _near(_last_reading(conn, other.monster_id), kept.name) and _looks_alike(
                conn, other.monster_id, facts, portrait
            )
        if same:
            conn.execute(
                "UPDATE monsters SET status = 'merged', merged_into = ? WHERE monster_id = ?",
                (kept.monster_id, other.monster_id),
            )


def _last_reading(conn: sqlite3.Connection, monster_id: int) -> str:
    row = conn.execute(
        "SELECT name_raw FROM observations WHERE monster_id = ? AND name_raw <> '' "
        "ORDER BY observation_id DESC LIMIT 1",
        (monster_id,),
    ).fetchone()
    return "" if row is None else str(row[0])


def _near(read: str, name: str) -> bool:
    """Whether `read` can be a misreading of `name`: at most `MISREAD` characters are different and
    at least one is right."""
    return bool(set(read) & set(name)) and edit_distance(read, name) <= MISREAD


def _has_maxima(conn: sqlite3.Connection, monster_id: int, facts: TargetFacts) -> bool:
    return bool(_portraits(conn, monster_id, facts))


def _looks_alike(
    conn: sqlite3.Connection, monster_id: int, facts: TargetFacts, portrait: int | None
) -> bool | None:
    """Whether a version of it has the same maxima and the same portrait; None when the maxima are
    the same and one of the portraits has not been seen."""
    portraits = _portraits(conn, monster_id, facts)
    if portrait is not None and portrait in portraits:
        return True
    return None if portraits and (portrait is None or None in portraits) else False


def _portraits(conn: sqlite3.Connection, monster_id: int, facts: TargetFacts) -> set[int | None]:
    """Of its versions with the same maxima."""
    return {
        version.portrait
        for version in _versions(conn, "monster", monster_id)
        if (version.max_hp, version.max_mp) == (facts.max_hp, facts.max_mp)
    }


# --- versions ------------------------------------------------------------------------------------


def _versions(conn: sqlite3.Connection, owner: _Owner, owner_id: int) -> list[_Version]:
    rows = conn.execute(
        f"SELECT version_id, max_hp, max_mp, portrait_id FROM {owner}_versions "
        f"WHERE {owner}_id = ? ORDER BY version_id",
        (owner_id,),
    )
    return [_Version(*row) for row in rows]


def _keep_version(
    conn: sqlite3.Connection,
    owner: _Owner,
    owner_id: int,
    max_hp: int,
    max_mp: int,
    portrait: int | None,
    first: str,
    last: str,
) -> None:
    """Move the times of the version with these maxima and this portrait, or add it.

    Any earlier version counts, not only the last one: the player's maximum energy goes to and fro
    with the gathering tool, and that is no new version each time."""
    same = [
        version
        for version in _versions(conn, owner, owner_id)
        if (version.max_hp, version.max_mp) == (max_hp, max_mp)
        and (portrait is None or version.portrait in (None, portrait))
    ]
    if same:
        version = next((v for v in same if v.portrait == portrait), same[0])
        conn.execute(
            f"UPDATE {owner}_versions SET portrait_id = coalesce(portrait_id, ?), "
            "last_seen_at = max(last_seen_at, ?) WHERE version_id = ?",
            (portrait, last, version.version_id),
        )
        conn.execute(
            f"UPDATE {owner}_versions SET first_seen_at = ? WHERE version_id = ? "
            f"AND first_seen_at > ? AND NOT EXISTS (SELECT 1 FROM {owner}_versions "
            f"WHERE {owner}_id = ? AND first_seen_at = ?)",
            (first, version.version_id, first, owner_id, first),
        )
        return
    # It can change within one encounter: the second version starts when it was seen.
    taken = {
        row[0]
        for row in conn.execute(
            f"SELECT first_seen_at FROM {owner}_versions WHERE {owner}_id = ?", (owner_id,)
        )
    }
    start = first if first not in taken else last
    while start in taken:
        start = utc_text(datetime.fromisoformat(start) + timedelta(milliseconds=1))
    conn.execute(
        f"INSERT INTO {owner}_versions ({owner}_id, max_hp, max_mp, portrait_id, first_seen_at, "
        "last_seen_at) VALUES (?, ?, ?, ?, ?, ?)",
        (owner_id, max_hp, max_mp, portrait, start, max(start, last)),
    )


# --- the player ----------------------------------------------------------------------------------


def _character(conn: sqlite3.Connection, name: CheckedName | None, seen: str) -> int:
    """The player's number. While the name cannot be read it is whoever was seen last, or a row
    that gets its name later."""
    known = name.text if name is not None and name.steady and name.text else None
    if known is None:
        row = conn.execute(
            "SELECT character_id FROM characters ORDER BY last_seen_at DESC LIMIT 1"
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT character_id FROM characters WHERE name IN (?, ?) ORDER BY name = ? DESC",
            (known, UNNAMED_PLAYER, known),
        ).fetchone()
    if row is None:
        row = conn.execute(
            "INSERT INTO characters (name, first_seen_at, last_seen_at) VALUES (?, ?, ?) "
            "RETURNING character_id",
            (known or UNNAMED_PLAYER, seen, seen),
        ).fetchone()
    conn.execute(
        "UPDATE characters SET name = coalesce(?, name), first_seen_at = min(first_seen_at, ?), "
        "last_seen_at = max(last_seen_at, ?) WHERE character_id = ?",
        (known, seen, seen, row[0]),
    )
    return int(row[0])


def _reader(hud: str, name: CheckedName | None) -> str:
    """Which code read the numbers and which model the name."""
    return hud if name is None else f"{hud} {name.model} {name.model_version}"
