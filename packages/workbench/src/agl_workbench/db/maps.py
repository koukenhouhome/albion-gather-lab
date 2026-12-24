"""The `maps` table: one row per zone that was recognised (Issue #92).

Rows are written for zones that `agl_agent.zone` is sure of, never for a name read only once or
twice. The pictures the zones are recognised by are files (`agl_workbench.zone_files`), not rows:
they are part of the recogniser, and one that is lost is simply learned again.
"""

import sqlite3
from datetime import datetime

from agl_workbench.db.records import Job, utc_text


def record_map(conn: sqlite3.Connection, name: str, tier: int | None, seen: datetime) -> int:
    """The `map_id` of a zone seen at `seen`; adds the row the first time.

    Call it inside a job of the `Database`, e.g. to fill in `encounters.map_id`. Jobs run in the
    order they were handed over, but `seen` may still be older than what is there: the row then
    keeps its later time."""
    moment = utc_text(seen)
    row = conn.execute(
        "INSERT INTO maps (name, tier, first_seen_at, last_seen_at) VALUES (?, ?, ?, ?) "
        "ON CONFLICT (name) DO UPDATE SET "
        "tier = coalesce(excluded.tier, tier), "
        "first_seen_at = min(first_seen_at, excluded.first_seen_at), "
        "last_seen_at = max(last_seen_at, excluded.last_seen_at) "
        "RETURNING map_id",
        (name, tier, moment, moment),
    ).fetchone()
    return int(row[0])


def saw_map(name: str, tier: int | None, seen: datetime) -> Job:
    """The player was in this zone at `seen`."""

    def job(conn: sqlite3.Connection) -> None:
        record_map(conn, name, tier, seen)

    return job
