"""Browsing the recordings on disk (Issue #81); `recorder` writes them, this module only reads.

`list_recordings` reads every `<recordings root>/<source>/<segment>/` directory: what
`recording.json` says and how many frames `frames.csv` lists. Directories from before Issue #68
have no `recording.json`; they are listed by name, and their `frames.csv` has other columns, so
columns are read by name.

A recording in progress is described from the recorder's own status, and its `recording.json` is
not opened: Windows refuses to replace a file that is open, so a page reading it at the wrong
moment would keep the recorder from writing the end of the recording.
"""

import csv
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final
from urllib.parse import urlencode

from agl_workbench.browse import Rerun, rerun_tree
from agl_workbench.frames import SAFE_ID
from agl_workbench.recorder import (
    FRAMES_FILE,
    RECORDING_FILE,
    RecordingManifest,
    StopReason,
)
from agl_workbench.status import Segment

PAGE_SIZE: Final = 60
"""Thumbnails on one page of a recording; a recording may have thousands of frames."""

RUNNING: Final = "running"
UNFINISHED: Final = "unfinished"
NO_MANIFEST: Final = "no_manifest"
UNREADABLE: Final = "unreadable"
STOPS: Final[Mapping[str, str]] = {
    **{reason.value: reason.value for reason in StopReason},
    RUNNING: "正在录",
    UNFINISHED: "没有正常结束",
    NO_MANIFEST: "没有 recording.json",
    UNREADABLE: "recording.json 读不了",
}
"""How a recording ended, or why that is not known: the `stop` filter's values and their texts."""

_PNG_NAME: Final = re.compile(r"[0-9A-Za-z][0-9A-Za-z_.-]{0,127}\.png")


@dataclass(frozen=True, slots=True)
class RecordedFrame:
    """One picture of a recording, as `frames.csv` lists it."""

    index: int
    """Its place in the recording, from 1."""
    path: Path
    frame_id: int | None
    monotonic_ns: int | None
    session_ns: int | None
    captured_local: str | None


@dataclass(frozen=True, slots=True)
class Recording:
    """One recording directory. Only `source`, `segment` and `frames` are known for all."""

    source: str
    segment: str
    path: Path
    frames: int
    stop: str
    """A key of `STOPS`."""
    session: str | None = None
    target: str | None = None
    note: str | None = None
    fps: int | None = None
    dropped: int | None = None
    duration_s: float | None = None
    started: datetime | None = None
    detail: str | None = None
    """More about how it ended, or why `recording.json` could not be read."""

    @property
    def stop_text(self) -> str:
        return STOPS[self.stop]

    @property
    def url(self) -> str | None:
        """Its page; None when its name is not one `find_recording` accepts from a URL."""
        if SAFE_ID.fullmatch(self.source) and SAFE_ID.fullmatch(self.segment) and self.frames:
            return f"/recordings/{self.source}/{self.segment}"
        return None


def read_frames(directory: Path) -> list[RecordedFrame]:
    """The frames of a recording, in `frames.csv` order; by file name when it has no usable one.

    A line cut off by a crash gives a frame without the missing values, or no frame at all.
    A directory that cannot be read gives no frames."""
    rows: list[dict[str, str | None]] = []
    try:
        with (directory / FRAMES_FILE).open(encoding="utf-8", errors="replace", newline="") as file:
            rows = [r for r in csv.DictReader(file) if _PNG_NAME.fullmatch(r.get("file") or "")]
    except OSError, csv.Error:
        rows = []
    if not rows:
        try:
            names = sorted(p.name for p in directory.iterdir() if _PNG_NAME.fullmatch(p.name))
        except OSError:  # one directory that is gone or closed to us must not hide the others
            names = []
        rows = [{"file": name} for name in names]
    return [
        RecordedFrame(
            index=index,
            path=directory / (row.get("file") or ""),
            frame_id=_number(row.get("frame_id")),
            monotonic_ns=_number(row.get("monotonic_ns")),
            session_ns=_number(row.get("session_ns")),
            captured_local=row.get("captured_local") or None,
        )
        for index, row in enumerate(rows, 1)
    ]


def list_recordings(root: Path, active: Segment | None) -> list[Recording]:
    """Every recording under `root`, newest first. `active` is the one in progress, if any.

    Raises `OSError` when the root exists but cannot be read."""
    if not root.is_dir():
        return []
    found = [
        read_recording(directory, active)
        for source in sorted(root.iterdir())
        if source.is_dir()
        for directory in sorted(source.iterdir())
        if directory.is_dir()
    ]
    found.sort(key=lambda r: 0.0 if r.started is None else r.started.timestamp(), reverse=True)
    return found


def find_recording(
    root: Path, source: str, segment: str, active: Segment | None
) -> Recording | None:
    """One recording by the names in a URL; None when there is none of that name."""
    if not (SAFE_ID.fullmatch(source) and SAFE_ID.fullmatch(segment)):
        return None
    directory = root / source / segment
    return read_recording(directory, active) if directory.is_dir() else None


def find_picture(root: Path, source: str, segment: str, name: str) -> Path | None:
    """A picture by the names in a URL; None when there is none."""
    if not (SAFE_ID.fullmatch(source) and SAFE_ID.fullmatch(segment) and _PNG_NAME.fullmatch(name)):
        return None
    path = root / source / segment / name
    return path if path.is_file() else None


def read_recording(directory: Path, active: Segment | None) -> Recording:
    source, segment = directory.parent.name, directory.name
    frames = read_frames(directory)
    first = _local(frames[0].captured_local) if frames else None
    if active is not None and Path(active.directory) == directory:
        return Recording(
            source=source,
            segment=segment,
            path=directory,
            frames=len(frames),
            stop=RUNNING,
            session=active.session,
            target=active.target,
            note=active.note,
            fps=active.fps,
            dropped=active.frames_dropped,
            duration_s=active.elapsed_s,
            started=first,
        )
    stop, detail = NO_MANIFEST, None
    try:
        data = (directory / RECORDING_FILE).read_bytes()
        manifest = RecordingManifest.model_validate_json(data)
    except FileNotFoundError:
        manifest = None
    except (OSError, ValueError) as error:  # a pydantic ValidationError is a ValueError
        manifest, stop, detail = None, UNREADABLE, str(error)
    if manifest is None:
        return Recording(
            source=source,
            segment=segment,
            path=directory,
            frames=len(frames),
            stop=stop,
            duration_s=_span_s(frames[0].monotonic_ns, frames) if frames else None,
            started=first,
            detail=detail,
        )
    if manifest.ended is None:  # the workbench died: only `frames.csv` knows how far it got
        duration = _span_s(manifest.started.monotonic_ns, frames)
    else:
        duration = (manifest.ended.monotonic_ns - manifest.started.monotonic_ns) / 1e9
    return Recording(
        source=source,
        segment=segment,
        path=directory,
        frames=len(frames),
        stop=UNFINISHED if manifest.stop_reason is None else manifest.stop_reason.value,
        session=manifest.session,
        target=manifest.target,
        note=manifest.note,
        fps=manifest.fps,
        # An unfinished manifest still holds the zero it was started with.
        dropped=None if manifest.stop_reason is None else manifest.frames_dropped,
        duration_s=duration,
        started=_local(manifest.started.local),
        detail=manifest.stop_detail,
    )


@dataclass(frozen=True, slots=True)
class RecordingFilters:
    """What the list page shows; all of it lives in the query string."""

    source: str | None = None
    session: str | None = None
    target: str | None = None
    stop: str | None = None

    @classmethod
    def parse(cls, query: Mapping[str, str]) -> RecordingFilters:
        def text(key: str) -> str | None:
            return query.get(key, "").strip() or None

        return cls(text("source"), text("session"), text("target"), text("stop"))

    def accepts(self, recording: Recording) -> bool:
        return all(
            wanted is None or wanted == actual
            for wanted, actual in (
                (self.source, recording.source),
                (self.session, recording.session),
                (self.target, recording.target),
                (self.stop, recording.stop),
            )
        )


@dataclass(frozen=True, slots=True)
class FramePage:
    """One page of a recording's thumbnails."""

    recording: Recording
    frames: list[RecordedFrame]
    number: int
    pages: int

    def url(self, number: int) -> str:
        return f"{self.recording.url}?{urlencode({'page': number})}"


def thumbnail_page(recording: Recording, number: int) -> FramePage:
    """Page `number` of the recording's frames, from 1; the nearest page when out of range."""
    frames = read_frames(recording.path)
    pages = max(1, -(-len(frames) // PAGE_SIZE))
    number = min(max(1, number), pages)
    start = (number - 1) * PAGE_SIZE
    return FramePage(recording, frames[start : start + PAGE_SIZE], number, pages)


@dataclass(frozen=True, slots=True)
class RecordedFrameView:
    """Everything the page of one recorded frame shows."""

    recording: Recording
    frame: RecordedFrame
    total: int
    previous: RecordedFrame | None
    following: RecordedFrame | None
    offset_s: float | None
    """Its time since the recording's first frame."""
    rerun: Rerun | None
    rerun_error: str | None

    @property
    def page(self) -> int:
        """The page of thumbnails it is on."""
        return (self.frame.index - 1) // PAGE_SIZE + 1

    @property
    def layer_names(self) -> list[str]:
        return [] if self.rerun is None else [v.layer for v in self.rerun.layers]


def recorded_frame_view(recording: Recording, index: int) -> RecordedFrameView | None:
    """Frame `index` (from 1) of a recording, judged by today's tree; None when out of range."""
    frames = read_frames(recording.path)
    if not 1 <= index <= len(frames):
        return None
    frame, first = frames[index - 1], frames[0].monotonic_ns
    rerun, error = rerun_tree(frame.path, index if frame.frame_id is None else frame.frame_id)
    return RecordedFrameView(
        recording=recording,
        frame=frame,
        total=len(frames),
        previous=frames[index - 2] if index > 1 else None,
        following=frames[index] if index < len(frames) else None,
        offset_s=(
            None
            if first is None or frame.monotonic_ns is None
            else (frame.monotonic_ns - first) / 1e9
        ),
        rerun=rerun,
        rerun_error=error,
    )


def _span_s(start_ns: int | None, frames: list[RecordedFrame]) -> float | None:
    """Seconds from `start_ns` to the last frame that has a time."""
    last = next((f.monotonic_ns for f in reversed(frames) if f.monotonic_ns is not None), None)
    return None if start_ns is None or last is None or last < start_ns else (last - start_ns) / 1e9


def _number(text: str | None) -> int | None:
    return int(text) if text and text.isascii() and text.isdigit() and len(text) < 20 else None


def _local(text: str | None) -> datetime | None:
    """A recorded wall-clock time; older recordings wrote it without the offset."""
    try:
        return None if text is None else datetime.fromisoformat(text).astimezone()
    except ValueError, OverflowError, OSError:
        return None
