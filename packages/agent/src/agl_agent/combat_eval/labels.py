"""The labels of a combat dataset (Issue #142; rules: docs/datasets/combat_holdout.md).

    <dataset>/
      clips.csv        clip, session, source, first_file, last_file, lighting, avatar, note
      situations.csv   clip, start_frame, situation, target, creature, mounted, note
      hits.csv         clip, frame, hp_before, hp_after, note
      figures.csv      clip, frame, hp, mp, target_hp, target_mp, note
      <clip>/frames.csv, <clip>/<frame files>     as the recorder wrote them

Frame numbers are the `frame_id`s of the clip's `frames.csv`. A row of `situations.csv` says what
the picture shows from `start_frame` until the clip's next row, so every frame has exactly one
situation. Which frames are scored follows from those rows alone (`picks`): neither the labeller
nor the judged code can choose them. `figures.csv` holds the numbers read by eye on those frames.
"""

import csv
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from itertools import pairwise
from pathlib import Path, PurePosixPath
from typing import Final

from agl_agent.node_done.labels import LabelError, read_csv

CLIPS_FILE: Final = "clips.csv"
SITUATIONS_FILE: Final = "situations.csv"
HITS_FILE: Final = "hits.csv"
FIGURES_FILE: Final = "figures.csv"
FRAMES_FILE: Final = "frames.csv"

CLIP_COLUMNS: Final = (
    "clip",
    "session",
    "source",
    "first_file",
    "last_file",
    "lighting",
    "avatar",
    "note",
)
SITUATION_COLUMNS: Final = (
    "clip",
    "start_frame",
    "situation",
    "target",
    "creature",
    "mounted",
    "note",
)
HIT_COLUMNS: Final = ("clip", "frame", "hp_before", "hp_after", "note")
CELLS: Final = ("hp", "mp", "target_hp", "target_mp")
FIGURE_COLUMNS: Final = ("clip", "frame", *CELLS, "note")
FRAME_COLUMNS: Final = ("file", "frame_id", "monotonic_ns", "session_ns", "captured_local")
LIGHTINGS: Final = ("day", "dusk", "night")

UNREADABLE: Final = "?"
"""A number nobody can read off the picture; not scored, and the row needs a note."""

MAX_PER_STAY: Final = 5
MIN_GAP_S: Final = 2.0
SKIP_S: Final = 1.0
"""The first second of a stay is not picked. A new target's numbers are believed after three looks:
0.5 s at the recordings' 4 frames a second, 0.1 s in the workbench. What happens there is still in
the report's all-frames table."""

_FIGURE: Final = re.compile(r"(0|[1-9]\d*)/(0|[1-9]\d*)")


class Shown(StrEnum):
    """What the picture shows; the first three are what the judged code calls them."""

    NO_TARGET = "no_target"
    SELECTED = "selected"
    FIGHTING = "fighting"
    HIDDEN = "hidden"
    """The player's own frame is not up: a map, a loading screen."""
    UNCLEAR = "unclear"
    """The labeller cannot tell; needs a note. Not scored."""


JUDGED: Final = (Shown.NO_TARGET, Shown.SELECTED, Shown.FIGHTING)


@dataclass(frozen=True, slots=True)
class ClipFrame:
    file: str
    frame_id: int
    monotonic_ns: int
    session_ns: int
    captured: datetime
    """Wall-clock time with its UTC offset."""


@dataclass(frozen=True, slots=True)
class Clip:
    clip: str
    session: str
    lighting: str
    avatar: str
    frames: tuple[ClipFrame, ...]


@dataclass(frozen=True, slots=True)
class Stay:
    """A stretch of one clip in which the situation, the target and the creature stay the same."""

    clip: str
    situation: Shown
    target: bool
    """A target frame is up."""
    creature: str
    mounted: bool
    frames: tuple[ClipFrame, ...]


@dataclass(frozen=True, slots=True)
class Hit:
    """The player's health fell between two frames; `frame_id` is the first that shows it."""

    clip: str
    frame_id: int
    hp_before: int
    hp_after: int

    @property
    def damage(self) -> int:
        return self.hp_before - self.hp_after


@dataclass(frozen=True, slots=True)
class FigureRow:
    clip: str
    frame_id: int
    cells: dict[str, str]
    """`CELLS` to `current/maximum`, `UNREADABLE`, or empty for a bar that is not there."""


@dataclass(frozen=True, slots=True)
class Pick:
    """A frame that counts."""

    stay: Stay
    frame: ClipFrame


@dataclass(frozen=True, slots=True)
class CombatLabels:
    clips: dict[str, Clip]
    """In the order they were recorded."""
    stays: tuple[Stay, ...]
    hits: tuple[Hit, ...]
    figures: tuple[FigureRow, ...]

    @property
    def first_avatar(self) -> str:
        """The avatar of the first clip. Clips with another one are reported by themselves."""
        return next(iter(self.clips.values())).avatar

    def changed(self, clip: str) -> bool:
        return self.clips[clip].avatar != self.first_avatar


def picks(stay: Stay) -> list[Pick]:
    """Up to `MAX_PER_STAY` frames spread evenly over the stay, `MIN_GAP_S` or more apart, none in
    its first second."""
    if stay.situation not in JUDGED:
        return []
    first = stay.frames[0].monotonic_ns / 1e9 + SKIP_S
    length = stay.frames[-1].monotonic_ns / 1e9 - first
    if length < 0:
        return []
    count = min(MAX_PER_STAY, int(length / MIN_GAP_S) + 1)
    step = length / (count - 1) if count > 1 else 0.0
    found: list[Pick] = []
    for number in range(count):
        due = first + number * step
        if found:  # frames are not evenly spaced: keep the gap whatever the last pick was
            due = max(due, found[-1].frame.monotonic_ns / 1e9 + MIN_GAP_S)
        frame = next((f for f in stay.frames if f.monotonic_ns / 1e9 >= due - 1e-6), None)
        if frame is not None:
            found.append(Pick(stay, frame))
    return found


def all_picks(stays: Sequence[Stay]) -> list[Pick]:
    return [pick for stay in stays for pick in picks(stay)]


def plain_name(name: str) -> bool:
    """A name without a directory part, so no file outside the dataset can be read."""
    return (
        bool(name)
        and name not in (".", "..")
        and PurePosixPath(name).name == name
        and "\\" not in name
        and ":" not in name
    )


def read_frames(path: Path) -> list[ClipFrame]:
    """The recorder's `frames.csv`, checked: names, numbers, and time going forward."""
    problems: list[str] = []
    frames: list[ClipFrame] = []
    for number, row in enumerate(read_csv(path, FRAME_COLUMNS), start=2):
        where = f"{path.parent.name}/{FRAMES_FILE} line {number}"
        if not plain_name(row["file"]):
            problems.append(f"{where}: {row['file']!r} must be a plain file name")
        try:
            frame = ClipFrame(
                file=row["file"],
                frame_id=int(row["frame_id"]),
                monotonic_ns=int(row["monotonic_ns"]),
                session_ns=int(row["session_ns"]),
                captured=datetime.fromisoformat(row["captured_local"]),
            )
        except ValueError as exc:
            problems.append(f"{where}: {exc}")
            continue
        if frame.captured.tzinfo is None:
            problems.append(f"{where}: captured_local has no UTC offset")
        frames.append(frame)
    for before, after in pairwise(frames):
        if after.frame_id <= before.frame_id or after.monotonic_ns <= before.monotonic_ns:
            problems.append(
                f"{path.parent.name}/{FRAMES_FILE}: frame {after.frame_id} out of order"
            )
    if not frames:
        problems.append(f"{path.parent.name}/{FRAMES_FILE}: no frames")
    if problems:
        raise LabelError("\n".join(problems))
    return frames


def read_clip_rows(directory: Path) -> list[dict[str, str]]:
    """`clips.csv`, checked by itself: it is written first, and `build` makes the clips from it."""
    problems: list[str] = []
    rows = read_csv(directory / CLIPS_FILE, CLIP_COLUMNS)
    seen: set[str] = set()
    for number, row in enumerate(rows, start=2):
        where = f"{CLIPS_FILE} line {number}"
        if not plain_name(row["clip"]) or row["clip"] in seen:
            problems.append(f"{where}: clip {row['clip']!r} is invalid or repeated")
        seen.add(row["clip"])
        for column in ("session", "source", "avatar"):
            if not row[column] or row[column] != row[column].strip():
                problems.append(f"{where}: {column} is empty or has surrounding spaces")
        if row["lighting"] not in LIGHTINGS:
            problems.append(f"{where}: lighting must be one of {', '.join(LIGHTINGS)}")
    if not rows:
        problems.append(f"{CLIPS_FILE}: no clips")
    if problems:
        raise LabelError("\n".join(problems))
    return rows


def load_clips(directory: Path) -> dict[str, Clip]:
    clips = {
        row["clip"]: Clip(
            clip=row["clip"],
            session=row["session"],
            lighting=row["lighting"],
            avatar=row["avatar"],
            frames=tuple(read_frames(directory / row["clip"] / FRAMES_FILE)),
        )
        for row in read_clip_rows(directory)
    }
    missing = [
        f"{name}/{frame.file} is listed in {FRAMES_FILE} but not there"
        for name, clip in clips.items()
        for frame in clip.frames
        if not (directory / name / frame.file).is_file()
    ]
    if missing:
        raise LabelError("\n".join(missing))
    for before, after in pairwise(clips.values()):
        if after.frames[0].captured <= before.frames[-1].captured:
            raise LabelError(f"{CLIPS_FILE}: {after.clip} was recorded before {before.clip} ended")
    return clips


class _Reader:
    """Collects every problem of the label files instead of stopping at the first."""

    def __init__(self, clips: dict[str, Clip]) -> None:
        self.clips = clips
        self.index = {
            name: {frame.frame_id: at for at, frame in enumerate(clip.frames)}
            for name, clip in clips.items()
        }
        self.problems: list[str] = []

    def number(self, value: str, where: str) -> int | None:
        if value.isascii() and value.isdecimal():
            return int(value)
        self.problems.append(f"{where}: {value!r} is not a whole number")
        return None

    def frame(self, row: dict[str, str], column: str, where: str) -> int | None:
        """The frame id in `column`, when it is a frame of the row's clip."""
        if row["clip"] not in self.clips:
            self.problems.append(f"{where}: clip {row['clip']!r} is not in {CLIPS_FILE}")
            return None
        frame_id = self.number(row[column], where)
        if frame_id is not None and frame_id not in self.index[row["clip"]]:
            self.problems.append(f"{where}: {frame_id} is not a frame of {row['clip']}")
            return None
        return frame_id

    def flag(self, value: str, column: str, where: str) -> bool:
        if value not in ("yes", "no"):
            self.problems.append(f"{where}: {column} must be yes or no, not {value!r}")
        return value == "yes"


def _stays(reader: _Reader, rows: list[dict[str, str]]) -> list[Stay]:
    starts: dict[str, list[tuple[int, Stay]]] = {name: [] for name in reader.clips}
    for number, row in enumerate(rows, start=2):
        where = f"{SITUATIONS_FILE} line {number}"
        frame_id = reader.frame(row, "start_frame", where)
        try:
            situation = Shown(row["situation"])
        except ValueError:
            reader.problems.append(f"{where}: situation {row['situation']!r} is unknown")
            continue
        target = reader.flag(row["target"], "target", where)
        mounted = reader.flag(row["mounted"], "mounted", where)
        if situation is Shown.SELECTED and not target:
            reader.problems.append(f"{where}: selected needs a target frame")
        if situation in (Shown.NO_TARGET, Shown.HIDDEN) and target:
            reader.problems.append(f"{where}: {situation} cannot have a target frame")
        if target != bool(row["creature"].strip()) and situation is not Shown.UNCLEAR:
            reader.problems.append(f"{where}: name the creature exactly while its frame is up")
        if situation is Shown.UNCLEAR and not row["note"].strip():
            reader.problems.append(f"{where}: unclear needs a note")
        if frame_id is None:
            continue
        stay = Stay(row["clip"], situation, target, row["creature"].strip(), mounted, ())
        starts[row["clip"]].append((reader.index[row["clip"]][frame_id], stay))
    stays: list[Stay] = []
    for name, items in starts.items():
        frames = reader.clips[name].frames
        if not items or items[0][0] != 0:
            reader.problems.append(
                f"{SITUATIONS_FILE}: the first row of {name} must start at {frames[0].frame_id}"
            )
        ends = [at for at, _ in items[1:]] + [len(frames)]
        for (at, stay), end in zip(items, ends, strict=True):
            if end <= at:
                reader.problems.append(f"{SITUATIONS_FILE}: rows of {name} are out of order")
                continue
            stays.append(
                Stay(
                    stay.clip,
                    stay.situation,
                    stay.target,
                    stay.creature,
                    stay.mounted,
                    frames[at:end],
                )
            )
    return stays


def _hits(reader: _Reader, rows: list[dict[str, str]]) -> list[Hit]:
    hits: list[Hit] = []
    seen: set[tuple[str, int]] = set()
    for number, row in enumerate(rows, start=2):
        where = f"{HITS_FILE} line {number}"
        frame_id = reader.frame(row, "frame", where)
        before = reader.number(row["hp_before"], where)
        after = reader.number(row["hp_after"], where)
        if frame_id is None or before is None or after is None:
            continue
        if after >= before:
            reader.problems.append(f"{where}: the health must fall")
        if reader.index[row["clip"]][frame_id] == 0:
            reader.problems.append(
                f"{where}: a hit on the first frame of {row['clip']} has no frame before it to "
                "compare with; start the clip earlier"
            )
        if (row["clip"], frame_id) in seen:
            reader.problems.append(f"{where}: frame {frame_id} is listed twice")
        seen.add((row["clip"], frame_id))
        hits.append(Hit(row["clip"], frame_id, before, after))
    return hits


def _figures(reader: _Reader, rows: list[dict[str, str]], stays: list[Stay]) -> list[FigureRow]:
    due = {(pick.stay.clip, pick.frame.frame_id): pick.stay for pick in all_picks(stays)}
    figures: list[FigureRow] = []
    seen: set[tuple[str, int]] = set()
    for number, row in enumerate(rows, start=2):
        where = f"{FIGURES_FILE} line {number}"
        frame_id = reader.frame(row, "frame", where)
        if frame_id is None:
            continue
        key = (row["clip"], frame_id)
        if key in seen:
            reader.problems.append(f"{where}: frame {frame_id} is listed twice")
        seen.add(key)
        stay = due.get(key)
        if stay is None:
            reader.problems.append(f"{where}: frame {frame_id} is not a picked frame")
            continue
        for cell in CELLS:
            value = row[cell]
            shown = stay.target or not cell.startswith("target_")
            match = _FIGURE.fullmatch(value)
            if not shown:
                if value:
                    reader.problems.append(f"{where}: {cell} without a target frame")
            elif value == UNREADABLE:
                if not row["note"].strip():
                    reader.problems.append(f"{where}: an unreadable {cell} needs a note")
            elif match is None:
                reader.problems.append(f"{where}: {cell} {value!r} is not current/maximum")
            elif int(match[1]) > int(match[2]):
                reader.problems.append(f"{where}: {cell} {value} is above its maximum")
        figures.append(FigureRow(row["clip"], frame_id, {cell: row[cell] for cell in CELLS}))
    reader.problems.extend(
        f"{FIGURES_FILE}: picked frame {frame_id} of {clip} is missing"
        for clip, frame_id in due
        if (clip, frame_id) not in seen
    )
    return figures


def load_situations(directory: Path) -> tuple[dict[str, Clip], list[Stay]]:
    """The clips and what they show, before the numbers have been read."""
    clips = load_clips(directory)
    reader = _Reader(clips)
    stays = _stays(reader, read_csv(directory / SITUATIONS_FILE, SITUATION_COLUMNS))
    if reader.problems:
        raise LabelError("\n".join(reader.problems))
    return clips, stays


def load_labels(directory: Path) -> CombatLabels:
    """Read every label file; `LabelError` lists every problem found."""
    clips, stays = load_situations(directory)
    reader = _Reader(clips)
    hits = _hits(reader, read_csv(directory / HITS_FILE, HIT_COLUMNS))
    figures = _figures(reader, read_csv(directory / FIGURES_FILE, FIGURE_COLUMNS), stays)
    if reader.problems:
        raise LabelError("\n".join(reader.problems))
    return CombatLabels(clips, tuple(stays), tuple(hits), tuple(figures))


def write_csv(path: Path, columns: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    """Write a new file; one that exists is never replaced (`FileExistsError`)."""
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


@dataclass(frozen=True, slots=True)
class Needs:
    """What Issue #142 asks the set to contain (criteria 1 to 3, and the table of part 1)."""

    sessions: int = 2
    day_clips: int = 1
    night_clips: int = 0
    """Counted, not asked for: the night gets a set of its own (user, 2026-12-26)."""
    samples: int = 20
    figures: int = 200
    selected: int = 5
    selected_mounted: int = 1
    hits: int = 30
    creatures: int = 3
    target_lost: int = 2
    changed_each: int = 2


def coverage(labels: CombatLabels, needs: Needs | None = None) -> list[tuple[str, int, int]]:
    """(what, how many there are, how many are needed), from the labels alone. Everything but the
    sessions, the light and the last two rows counts the first avatar only."""
    needs = needs or Needs()
    first = [s for s in labels.stays if not labels.changed(s.clip)]
    other = [s for s in labels.stays if labels.changed(s.clip)]
    chosen = all_picks(first)
    first_picks = {(p.stay.clip, p.frame.frame_id) for p in chosen}
    numbers = sum(
        1
        for row in labels.figures
        if (row.clip, row.frame_id) in first_picks
        for value in row.cells.values()
        if value not in ("", UNREADABLE)
    )
    hit_frames = {(h.clip, h.frame_id) for h in labels.hits}

    def struck(stay: Stay) -> bool:
        return any((stay.clip, f.frame_id) in hit_frames for f in stay.frames)

    lost = sum(
        1
        for before, after in pairwise(first)
        if before.clip == after.clip
        and before.situation is after.situation is Shown.FIGHTING
        and before.target
        and not after.target
    )
    selected = [s for s in first if s.situation is Shown.SELECTED]
    rows = [("sessions", len({c.session for c in labels.clips.values()}), needs.sessions)]
    rows += [
        (f"{light} clips", sum(c.lighting == light for c in labels.clips.values()), needed)
        for light, needed in (("day", needs.day_clips), ("night", needs.night_clips))
    ]
    rows += [
        (f"{shown} samples", sum(p.stay.situation is shown for p in chosen), needs.samples)
        for shown in JUDGED
    ]
    return [
        *rows,
        ("numbers", numbers, needs.figures),
        ("times only selected", len(selected), needs.selected),
        ("of them mounted", sum(s.mounted for s in selected), needs.selected_mounted),
        ("hits", sum(not labels.changed(h.clip) for h in labels.hits), needs.hits),
        (
            "creatures that struck",
            len({s.creature for s in first if s.creature and struck(s)}),
            needs.creatures,
        ),
        ("target lost in a fight", lost, needs.target_lost),
        (
            "other avatar: only selected",
            sum(s.situation is Shown.SELECTED for s in other),
            needs.changed_each,
        ),
        (
            "other avatar: struck in a fight",
            sum(s.situation is Shown.FIGHTING and struck(s) for s in other),
            needs.changed_each,
        ),
    ]
