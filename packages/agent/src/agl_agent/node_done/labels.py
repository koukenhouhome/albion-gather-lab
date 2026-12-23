"""The per-node labels of a node_done dataset (Issue #88; rules: docs/datasets/node_done.md).

    <dataset>/
      clips.csv       clip, session, source, first_file, last_file, frames, note
      episodes.csv    episode, clip, start_frame, end_frame, outcome, done_frame, note
      intervals.csv   clip, kind, start_frame, end_frame, note
      <clip>/frames.csv   file, frame_id, monotonic_ns, session_ns
      <clip>/<frame files>

Frame numbers are the `frame_id`s of the clip's `frames.csv`. An episode is one node, from the
click (or the clip's first frame) to its end; `done_frame` is the first frame whose node panel
reads 0/9. Intervals mark frames the report counts false positives in separately.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise
from pathlib import Path, PurePosixPath
from typing import Final

CLIPS_FILE: Final = "clips.csv"
EPISODES_FILE: Final = "episodes.csv"
INTERVALS_FILE: Final = "intervals.csv"
FRAMES_FILE: Final = "frames.csv"

CLIP_COLUMNS: Final = ("clip", "session", "source", "first_file", "last_file", "frames", "note")
EPISODE_COLUMNS: Final = (
    "episode",
    "clip",
    "start_frame",
    "end_frame",
    "outcome",
    "done_frame",
    "note",
)
INTERVAL_COLUMNS: Final = ("clip", "kind", "start_frame", "end_frame", "note")
FRAME_COLUMNS: Final = ("file", "frame_id", "monotonic_ns", "session_ns")


class LabelError(ValueError):
    """The labels are missing or malformed; the message lists every problem found."""


class Outcome(StrEnum):
    DONE = "done"
    """The node was gathered to 0/9 inside the episode."""
    NOT_DONE = "not_done"
    """The node still had something left when the episode ended (e.g. interrupted)."""


class IntervalKind(StrEnum):
    PANEL_HIDDEN = "panel_hidden"
    """Gathering, but the node panel is not drawn in these frames (Issue #88, criterion 3)."""


@dataclass(frozen=True, slots=True)
class ClipFrame:
    file: str
    frame_id: int
    monotonic_ns: int
    session_ns: int


@dataclass(frozen=True, slots=True)
class Clip:
    clip: str
    session: str
    frames: tuple[ClipFrame, ...]
    """In capture order: frame ids and times go up."""


@dataclass(frozen=True, slots=True)
class Episode:
    episode: str
    clip: str
    start_frame: int
    end_frame: int
    outcome: Outcome
    done_frame: int | None
    """Set exactly for `Outcome.DONE`."""


@dataclass(frozen=True, slots=True)
class Interval:
    clip: str
    kind: IntervalKind
    start_frame: int
    end_frame: int

    def covers(self, clip: str, frame_id: int) -> bool:
        return clip == self.clip and self.start_frame <= frame_id <= self.end_frame


@dataclass(frozen=True, slots=True)
class NodeDoneLabels:
    clips: dict[str, Clip]
    episodes: tuple[Episode, ...]
    intervals: tuple[Interval, ...]


def read_csv(path: Path, columns: tuple[str, ...]) -> list[dict[str, str]]:
    """Rows of a CSV file whose header is exactly `columns`; anything else is a `LabelError`."""
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            header = tuple(reader.fieldnames or ())
            if header != columns:
                raise LabelError(
                    f"{path.name}: columns are {','.join(header)}; expected {','.join(columns)}"
                )
            rows: list[dict[str, str]] = []
            for row in reader:
                if None in row or None in row.values():
                    raise LabelError(
                        f"{path.name} line {reader.line_num}: must have {len(columns)} cells"
                        " (quote a cell with a comma)"
                    )
                rows.append(dict(row))
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise LabelError(f"cannot read {path}: {exc}") from exc
    return rows


def _int(value: str, where: str, problems: list[str]) -> int:
    try:
        number = int(value)
    except ValueError:
        problems.append(f"{where}: {value!r} is not a whole number")
        return -1
    if number < 0:
        problems.append(f"{where}: {number} is negative")
    return number


def _plain_name(name: str) -> bool:
    """A file or clip name with no directory part, so no other dataset's file can be read."""
    return bool(name) and PurePosixPath(name).name == name and "\\" not in name and ":" not in name


def _load_clip(directory: Path, clip: str, session: str, problems: list[str]) -> Clip:
    rows = read_csv(directory / clip / FRAMES_FILE, FRAME_COLUMNS)
    frames: list[ClipFrame] = []
    for number, row in enumerate(rows, start=2):
        where = f"{clip}/{FRAMES_FILE} line {number}"
        if not _plain_name(row["file"]):
            problems.append(f"{where}: {row['file']!r} must be a file name in the clip directory")
        frames.append(
            ClipFrame(
                file=row["file"],
                frame_id=_int(row["frame_id"], where, problems),
                monotonic_ns=_int(row["monotonic_ns"], where, problems),
                session_ns=_int(row["session_ns"], where, problems),
            )
        )
    for before, after in pairwise(frames):
        if after.frame_id <= before.frame_id or after.monotonic_ns <= before.monotonic_ns:
            problems.append(f"{clip}/{FRAMES_FILE}: frame {after.frame_id} is out of order")
    if not frames:
        problems.append(f"{clip}/{FRAMES_FILE}: no frames")
    return Clip(clip=clip, session=session, frames=tuple(frames))


def load_labels(directory: Path) -> NodeDoneLabels:
    """Read and check every label file of the dataset in `directory`."""
    problems: list[str] = []
    clips: dict[str, Clip] = {}
    for number, row in enumerate(read_csv(directory / CLIPS_FILE, CLIP_COLUMNS), start=2):
        name = row["clip"]
        if not _plain_name(name) or name in clips:
            problems.append(f"{CLIPS_FILE} line {number}: clip {name!r} is invalid or repeated")
            continue
        if not row["session"]:
            problems.append(f"{CLIPS_FILE} line {number}: no session")
        clips[name] = _load_clip(directory, name, row["session"], problems)

    ids = {name: {f.frame_id for f in clip.frames} for name, clip in clips.items()}
    episodes: list[Episode] = []
    seen: set[str] = set()
    for number, row in enumerate(read_csv(directory / EPISODES_FILE, EPISODE_COLUMNS), start=2):
        where = f"{EPISODES_FILE} line {number}"
        episode = _episode(row, where, ids, problems)
        if episode is None:
            continue
        if episode.episode in seen:
            problems.append(f"{where}: episode {episode.episode} is repeated")
        seen.add(episode.episode)
        episodes.append(episode)
    problems.extend(_overlaps(episodes))

    intervals: list[Interval] = []
    for number, row in enumerate(read_csv(directory / INTERVALS_FILE, INTERVAL_COLUMNS), start=2):
        where = f"{INTERVALS_FILE} line {number}"
        try:
            kind = IntervalKind(row["kind"])
        except ValueError:
            problems.append(f"{where}: kind {row['kind']!r} is unknown")
            continue
        if row["clip"] not in clips:
            problems.append(f"{where}: clip {row['clip']!r} is not in {CLIPS_FILE}")
            continue
        start = _int(row["start_frame"], where, problems)
        end = _int(row["end_frame"], where, problems)
        if end < start:
            problems.append(f"{where}: end_frame is before start_frame")
        intervals.append(Interval(clip=row["clip"], kind=kind, start_frame=start, end_frame=end))

    if problems:
        raise LabelError("\n".join(problems))
    return NodeDoneLabels(clips=clips, episodes=tuple(episodes), intervals=tuple(intervals))


def _episode(
    row: dict[str, str], where: str, ids: dict[str, set[int]], problems: list[str]
) -> Episode | None:
    clip = row["clip"]
    if clip not in ids:
        problems.append(f"{where}: clip {clip!r} is not in {CLIPS_FILE}")
        return None
    try:
        outcome = Outcome(row["outcome"])
    except ValueError:
        problems.append(f"{where}: outcome {row['outcome']!r} is not done or not_done")
        return None
    start = _int(row["start_frame"], where, problems)
    end = _int(row["end_frame"], where, problems)
    done: int | None = None
    if outcome is Outcome.DONE:
        done = _int(row["done_frame"], where, problems)
        if not start <= done <= end:
            problems.append(f"{where}: done_frame must lie between start_frame and end_frame")
    elif row["done_frame"]:
        problems.append(f"{where}: a not_done episode has no done_frame")
    for name, value in (("start_frame", start), ("end_frame", end), ("done_frame", done)):
        if value is not None and value >= 0 and value not in ids[clip]:
            problems.append(f"{where}: {name} {value} is not a frame of {clip}")
    if end <= start:
        problems.append(f"{where}: end_frame must come after start_frame")
    return Episode(
        episode=row["episode"],
        clip=clip,
        start_frame=start,
        end_frame=end,
        outcome=outcome,
        done_frame=done,
    )


def _overlaps(episodes: Iterable[Episode]) -> list[str]:
    """Episodes of one clip must not share frames: a frame belongs to one node at most."""
    problems: list[str] = []
    by_clip: dict[str, list[Episode]] = {}
    for episode in episodes:
        by_clip.setdefault(episode.clip, []).append(episode)
    for clip, items in by_clip.items():
        items.sort(key=lambda e: e.start_frame)
        for before, after in pairwise(items):
            if after.start_frame <= before.end_frame:
                problems.append(f"{clip}: episodes {before.episode} and {after.episode} overlap")
    return problems
