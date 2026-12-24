"""Browsing the saved frames of a run: the PNGs decisions cite and the JPEGs of clips (Issue #78).

`evidence` writes them (Issue #55); this module only reads. `scan_run` lists every saved frame of
one run in frame-id order, so a page can step through them (previous / next) and through the
frames of one clip. The frame page and the decisions page use it; the templates' `frame_nav` and
`frame_link` macros (`templates/frames_macros.html`) render its results. Recordings have their own
index (`recordings`, Issue #81) and share the macros below these.

Ids come from URLs, so `check_id` lets through only plain names: no dots, slashes or drive letters
can reach the file system.
"""

import datetime
import json
import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal

from agl_workbench.evidence import CLIP_INDEX, frame_path

SAFE_ID: Final = re.compile(r"[0-9A-Za-z][0-9A-Za-z_-]{0,63}")
"""Run ids ("20261218-153012-a3f9") and decision ids ("decision-0123456789ab")."""
_PNG_NAME: Final = re.compile(r"f(\d{1,12})\.png")
_RUN_START: Final = re.compile(r"(\d{8}-\d{6})-")

ImageFormat = Literal["png", "jpeg"]


def check_id(value: str) -> str:
    """`value` if it is a plain id; raises `ValueError` otherwise."""
    if not SAFE_ID.fullmatch(value):
        raise ValueError(f"not a valid id: {value!r}")
    return value


def run_started(run_id: str) -> datetime.datetime | None:
    """The local time a run started, from its id (`decisions.new_run_id`); None if not one."""
    found = _RUN_START.match(run_id)
    if found is None:
        return None
    try:
        return datetime.datetime.strptime(found.group(1), "%Y%m%d-%H%M%S")
    except ValueError:
        return None


@dataclass(frozen=True, slots=True)
class ClipEntry:
    """One frame of a clip index (`clip.json`)."""

    file: str
    frame_id: int | None
    offset_ms: int
    """When it was captured, relative to the decision."""


def read_clip_index(index: Path) -> list[ClipEntry]:
    """The frames a clip index lists; `ValueError` if it is malformed, `OSError` if unreadable."""
    try:
        clip = json.loads(index.read_text(encoding="utf-8"))
        entries: list[ClipEntry] = []
        for entry in clip["frames"]:
            name, offset = entry["file"], entry["offset_ms"]
            frame_id = entry.get("frame_id")
            if (
                not isinstance(name, str)
                or not isinstance(offset, int)
                or "/" in name
                or "\\" in name
                or not (frame_id is None or isinstance(frame_id, int))
            ):
                raise TypeError(f"bad entry {entry!r}")
            entries.append(ClipEntry(name, frame_id, offset))
    except (KeyError, TypeError, AttributeError, json.JSONDecodeError) as error:
        raise ValueError(f"{index} is not a valid clip index: {error}") from error
    return entries


@dataclass(frozen=True, slots=True)
class SavedFrame:
    """One saved picture of a run."""

    frame_id: int
    path: Path
    image_format: ImageFormat
    clip: str | None = None
    """The decision id of the clip it belongs to (JPEG frames only)."""
    offset_ms: int | None = None
    """Its time relative to that decision."""


@dataclass(frozen=True, slots=True)
class Clip:
    """The frames of one `node_done` clip that are on disk, oldest first."""

    decision_id: str
    frames: tuple[SavedFrame, ...]

    def position(self, frame_id: int) -> int | None:
        """The index of `frame_id` in this clip, or None."""
        for index, frame in enumerate(self.frames):
            if frame.frame_id == frame_id:
                return index
        return None


@dataclass(frozen=True, slots=True)
class RunFrames:
    """Every saved frame of one run, by frame id; a PNG wins over a clip's JPEG of the same id."""

    run_id: str
    exists: bool
    """Whether the run's directory exists (cleaning removes whole runs, oldest first)."""
    frames: tuple[SavedFrame, ...] = ()
    clips: dict[str, Clip] = field(default_factory=dict[str, Clip])
    problems: tuple[str, ...] = ()
    """Clip indexes that could not be read; their frames are left out."""

    def find(self, frame_id: int) -> SavedFrame | None:
        ids = [f.frame_id for f in self.frames]
        index = bisect_left(ids, frame_id)
        if index < len(ids) and ids[index] == frame_id:
            return self.frames[index]
        return None

    def neighbours(self, frame_id: int) -> tuple[SavedFrame | None, SavedFrame | None]:
        """The nearest saved frames before and after `frame_id`, which need not be saved."""
        ids = [f.frame_id for f in self.frames]
        before = bisect_left(ids, frame_id)
        after = bisect_right(ids, frame_id)
        return (
            self.frames[before - 1] if before > 0 else None,
            self.frames[after] if after < len(ids) else None,
        )

    def clips_with(self, frame_id: int) -> list[Clip]:
        """The clips that hold `frame_id`, by decision id."""
        return [c for _, c in sorted(self.clips.items()) if c.position(frame_id) is not None]


def scan_run(frames_root: Path, run_id: str, flags_root: Path | None = None) -> RunFrames:
    """The saved frames of `run_id` under `frames_root` and, if given, the frames the user marked
    as misjudged under `flags_root` (Issue #79). Raises `ValueError` for a bad id."""
    run_dir = frames_root / check_id(run_id)
    roots = [root for root in (flags_root, frames_root) if root and (root / run_id).is_dir()]
    if not roots:
        return RunFrames(run_id, exists=False)
    found: dict[int, SavedFrame] = {}
    for root in roots:
        for path in (root / run_id).iterdir():
            if (name := _PNG_NAME.fullmatch(path.name)) is not None and path.is_file():
                frame_id = int(name.group(1))
                if path == frame_path(root, run_id, frame_id):
                    found[frame_id] = SavedFrame(frame_id, path, "png")
    clips: dict[str, Clip] = {}
    problems: list[str] = []
    clips_dir = run_dir / "clips"
    if clips_dir.is_dir():
        for directory in sorted(clips_dir.iterdir()):
            if not directory.is_dir() or not SAFE_ID.fullmatch(directory.name):
                continue
            clip = _read_clip(directory, problems)
            if clip is None:
                continue
            clips[clip.decision_id] = clip
            for frame in clip.frames:
                found.setdefault(frame.frame_id, frame)
    return RunFrames(
        run_id,
        exists=True,
        frames=tuple(found[i] for i in sorted(found)),
        clips=clips,
        problems=tuple(problems),
    )


def _read_clip(directory: Path, problems: list[str]) -> Clip | None:
    index = directory / CLIP_INDEX
    if not index.is_file():
        return None  # still being written, or cut off: `review` reports it
    try:
        entries = read_clip_index(index)
    except (ValueError, OSError) as error:
        problems.append(str(error))
        return None
    frames = [
        SavedFrame(e.frame_id, directory / e.file, "jpeg", directory.name, e.offset_ms)
        for e in entries
        if e.frame_id is not None and (directory / e.file).is_file()
    ]
    frames.sort(key=lambda f: f.frame_id)
    return Clip(directory.name, tuple(frames))
