"""Archiving the creatures in recordings made earlier (Issue #127, criteria 7 and 10).

A recording goes through the same `CombatWatcher` and `Archivist` as the live picture, only frame
by frame from its PNGs. Encounters are told by the run and the number of their first frame, so
importing a recording twice adds nothing, and neither does importing one of a run that was archived
live.

Recordings are only read. The database is written by one process at a time (ADR 0014, decision 4),
so the workbench has to be stopped.
"""

import sqlite3
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final

from agl_agent.state import load_frame
from agl_agent.state.combat import CombatWatcher
from agl_contracts import Timestamp
from agl_io.capture import Frame
from agl_workbench.archive.evidence import Look
from agl_workbench.archive.names import NameReader
from agl_workbench.archive.store import ArchiveStore
from agl_workbench.archive.tracker import Archivist
from agl_workbench.db.records import Job, utc_text
from agl_workbench.db.schema import transaction
from agl_workbench.recorder import RECORDING_FILE, RecordingManifest
from agl_workbench.recordings import RecordedFrame, read_frames

LOADERS: Final = 3
"""Threads decoding PNGs; more only make the disk seek."""
AHEAD: Final = 8
"""Frames decoded ahead, at most: a 1080p frame is 8 MB."""


class RecordingError(ValueError):
    """This recording cannot be imported; the message says why."""


@dataclass(frozen=True, slots=True)
class Imported:
    frames: int
    unreadable: int
    encounters: int


@dataclass(frozen=True, slots=True)
class _Source:
    run_id: str
    commit: str | None
    tree_version: int | None


def import_recording(
    directory: Path,
    conn: sqlite3.Connection,
    store: ArchiveStore,
    names: NameReader,
    *,
    say: Callable[[str], None] = lambda _: None,
) -> Imported:
    """Archive one `<recordings>/<source>/<segment>` directory."""
    source = _source(directory)
    frames, times = _timed(read_frames(directory))

    def submit(job: Job) -> bool:
        with transaction(conn):
            job(conn)
        return True

    def start(conn: sqlite3.Connection) -> None:
        conn.execute(
            "INSERT INTO runs (run_id, started_at, commit_sha, tree_version) VALUES (?, ?, ?, ?) "
            "ON CONFLICT DO NOTHING",
            (source.run_id, utc_text(times[0][1]), source.commit, source.tree_version),
        )

    archivist = Archivist(source.run_id, submit, store, names)
    watcher = CombatWatcher(source.run_id)
    unreadable = 0
    started = False
    for number, (frame, (ts, seen)) in enumerate(zip(_load(frames), times, strict=True), 1):
        if frame is None:
            unreadable += 1
            continue
        if not started:
            submit(start)
            started = True
        watched = watcher.look(frame, seen, ts)
        archivist.look(Look.cut(frame, watched, seen, watcher.avatar))
        if number % 500 == 0:
            say(f"{number}/{len(frames)} frames")
    archivist.close()
    return Imported(len(frames), unreadable, archivist.encounters)


def _source(directory: Path) -> _Source:
    """The run it was recorded in. Recordings from before Issue #68 do not say, and count their
    frames from 0, so each is a run of its own."""
    file = directory / RECORDING_FILE
    if not file.exists():
        return _Source(f"recording-{directory.parent.name}-{directory.name}", None, None)
    try:
        manifest = RecordingManifest.model_validate_json(file.read_bytes())
    except (OSError, ValueError) as error:
        raise RecordingError(f"{RECORDING_FILE} cannot be read: {error}") from error
    return _Source(manifest.run_id, manifest.commit, manifest.tree_version)


def _timed(
    frames: Sequence[RecordedFrame],
) -> tuple[Sequence[RecordedFrame], list[tuple[Timestamp, datetime]]]:
    """The frames and when each was captured, without a last line that a crash cut off."""
    times: list[tuple[Timestamp, datetime]] = []
    last = -1
    for frame in frames:
        try:
            if frame.frame_id is not None and frame.frame_id <= last:
                raise RecordingError(f"the frame numbers go back at {frame.path.name}")
            times.append(_time(frame))
        except RecordingError:
            if times and frame is frames[-1]:
                return frames[:-1], times
            raise
        last = frame.frame_id or 0
    if not times:
        raise RecordingError("it has no frames")
    return frames, times


def _time(frame: RecordedFrame) -> tuple[Timestamp, datetime]:
    """Old recordings wrote the time of day without its offset; it is this machine's."""
    problem = RecordingError(f"frames.csv does not say when {frame.path.name} was captured")
    if None in (frame.frame_id, frame.monotonic_ns, frame.session_ns, frame.captured_local):
        raise problem
    try:
        ts = Timestamp.model_validate(
            {"monotonic_ns": frame.monotonic_ns, "session_ns": frame.session_ns}
        )
        return ts, datetime.fromisoformat(frame.captured_local or "").astimezone()
    except (ValueError, OverflowError, OSError) as error:
        raise problem from error


def _load(frames: Sequence[RecordedFrame]) -> Iterator[Frame | None]:
    """The frames in order, a few decoded ahead; None for a file that cannot be read."""

    def load(frame: RecordedFrame) -> Frame | None:
        try:
            return load_frame(frame.path, frame.frame_id or 0)
        except OSError, ValueError:
            return None

    with ThreadPoolExecutor(LOADERS, thread_name_prefix="agl-import") as pool:
        waiting: deque[Future[Frame | None]] = deque()
        for frame in frames:
            waiting.append(pool.submit(load, frame))
            if len(waiting) >= AHEAD:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()
