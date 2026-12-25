"""Portraits and name pictures, kept as files named after their content (Issue #137).

`<db>/images/<first two digits>/<sha256>.png`, one row each in `images`. The same picture is stored
once, a file never changes, and a backup only has to copy the files it does not have yet.
"""

import hashlib
import re
import sqlite3
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Final

from agl_workbench.db.files import DatabaseFiles, copy_checked, sha256_of
from agl_workbench.db.records import utc_text
from agl_workbench.evidence import write_whole

_PNG_START: Final = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
_SHA256: Final = re.compile(r"[0-9a-f]{64}")


class ImageKind(StrEnum):
    """What a picture shows. Kept here and not as a CHECK in the table, so a kind can be added."""

    PLAYER_PORTRAIT = "player_portrait"
    MONSTER_PORTRAIT = "monster_portrait"
    NAME = "name"


def image_path(sha256: str) -> str:
    """Relative to `DatabaseFiles.images` or to the backup folder. The same as the computed
    column `images.path`, but never taken from a file's content: a path is written to."""
    if _SHA256.fullmatch(sha256) is None:
        raise ValueError(f"not a SHA-256: {sha256!r}")
    return f"images/{sha256[:2]}/{sha256}.png"


def save_image(
    conn: sqlite3.Connection, files: DatabaseFiles, png: bytes, kind: ImageKind, seen: datetime
) -> int:
    """Store a PNG unless it is there already; return its `image_id`. Call it inside a job of the
    `Database`. The file is written first, so a row never names a file that was not written."""
    if not png.startswith(_PNG_START) or len(png) < 24:
        raise ValueError("not a PNG file")
    width, height = int.from_bytes(png[16:20]), int.from_bytes(png[20:24])
    digest = hashlib.sha256(png).hexdigest()
    target = files.images / image_path(digest)
    if not target.exists():
        write_whole(target, png)
    conn.execute(
        "INSERT INTO images (sha256, kind, width, height, created_at) VALUES (?, ?, ?, ?, ?) "
        "ON CONFLICT (sha256) DO NOTHING",
        (digest, kind.value, width, height, utc_text(seen)),
    )
    row = conn.execute("SELECT image_id FROM images WHERE sha256 = ?", (digest,)).fetchone()
    return int(row[0])


def stored_images(conn: sqlite3.Connection) -> list[str]:
    """The SHA-256 of every picture the database names; none before it has an `images` table."""
    known = conn.execute("SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'images'")
    if known.fetchone() is None:
        return []
    return [str(row[0]) for row in conn.execute("SELECT sha256 FROM images ORDER BY image_id")]


def bad_images(images: list[str], root: Path) -> list[str]:
    """Those of `images` that `root` does not have, or has with other content."""
    return [
        sha256
        for sha256 in images
        if not (path := root / image_path(sha256)).is_file() or sha256_of(path) != sha256
    ]


def images_to_back_up(images: list[str], source: Path, target: Path) -> list[str]:
    """Those of `images` that `target` does not have. Compares sizes, not contents: reading
    every picture again for every backup would take longer and longer."""

    def kept(sha256: str) -> bool:
        origin, copy = source / image_path(sha256), target / image_path(sha256)
        return copy.is_file() and (
            not origin.is_file() or origin.stat().st_size == copy.stat().st_size
        )

    return [sha256 for sha256 in images if not kept(sha256)]


def copy_images(images: list[str], source: Path, target: Path) -> list[str]:
    """Copy `images`, checking the content; return those `source` does not have whole."""
    missing: list[str] = []
    for sha256 in images:
        origin = source / image_path(sha256)
        if not origin.is_file() or sha256_of(origin) != sha256:
            missing.append(sha256)
            continue
        copy_checked(origin, target / image_path(sha256), sha256)
    return missing
