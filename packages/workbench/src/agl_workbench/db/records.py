"""Writing rows: jobs for the `Database` thread, and the one time format (Issue #137).

Only `runs` is written here. Monsters, characters and encounters: `agl_workbench.archive.store`
(Issue #127).
"""

import sqlite3
from collections.abc import Callable, Mapping
from datetime import UTC, datetime

from pydantic_core import to_json

type Job = Callable[[sqlite3.Connection], None]
"""Work for the `Database` thread: it runs in one transaction and must not keep the connection."""


def utc_text(moment: datetime) -> str:
    """The format of every time in the database, e.g. `2026-12-24T16:30:45.123+00:00`.

    Always UTC, so that text order is time order; refuses a time without a zone."""
    if moment.tzinfo is None:
        raise ValueError("a time in the database needs a time zone")
    return moment.astimezone(UTC).isoformat(timespec="milliseconds")


def start_run(
    run_id: str,
    started: datetime,
    *,
    commit: str,
    tree_version: int,
    params: Mapping[str, object],
) -> Job:
    """A workbench run begins; `params` are the settings it runs with (dataclasses and Pydantic
    models are written as JSON objects).

    Values are converted inside the job: one that cannot be costs a row, not the workbench."""

    def job(conn: sqlite3.Connection) -> None:
        conn.execute(
            "INSERT INTO runs (run_id, started_at, commit_sha, tree_version, params_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (run_id, utc_text(started), commit, tree_version, to_json(params).decode("utf-8")),
        )

    return job


def end_run(run_id: str, ended: datetime) -> Job:
    def job(conn: sqlite3.Connection) -> None:
        conn.execute("UPDATE runs SET ended_at = ? WHERE run_id = ?", (utc_text(ended), run_id))

    return job
