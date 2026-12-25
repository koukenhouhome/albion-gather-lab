"""Checking the zone reader on labelled lines (Issue #92, criteria 1, 4 and 5).

The dataset holds only the strip under the minimap, cut from recordings: one sheet per recording
segment, `<sheet>.png`, with the strips of successive frames one below the other. `labels.csv` has
one row per strip, in the order of the sheets:

    sheet,row,frame,zone,tier

`frame` is the frame's number in the segment. `zone` is empty when the line is not in the picture.
Because a sheet is in time order, it can be played to a `ZoneReader` like a recording.
"""

from __future__ import annotations

import csv
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path
from typing import Final

import cv2
import numpy as np

from agl_agent.nodes.detector import BgrImage
from agl_agent.ocr import RecognizerFactory
from agl_agent.state import CALIBRATED_SIZE
from agl_agent.zone.known import KnownZone, KnownZones, built_in_zones
from agl_agent.zone.line import ZONE_LINE_RECT, read_line
from agl_agent.zone.reader import CONFIRM_LOOKS, ZoneReader
from agl_contracts import ClientGeometry, FrameMeta, ScreenPoint
from agl_io.capture import Frame

LABELS_FILE: Final = "labels.csv"


class ZoneDatasetError(ValueError):
    """The dataset's labels or sheets cannot be used."""


@dataclass(frozen=True, slots=True)
class LabeledLine:
    frame: int
    zone: str | None
    """None: the line is not in the picture."""
    tier: int | None
    picture: BgrImage


@dataclass(frozen=True, slots=True)
class Sheet:
    name: str
    lines: tuple[LabeledLine, ...]


@dataclass(slots=True)
class SheetScore:
    """How one sheet was read, look by look."""

    name: str
    shown: int = 0
    known: int = 0
    """Looks at the line that gave the right zone."""
    unknown: int = 0
    """Looks at the line that gave none, those before a zone is confirmed included."""
    hidden: int = 0
    """Looks without the line; the right answer is unknown."""
    wrong: list[tuple[int, str]] = field(default_factory=lambda: [])
    """Frames that gave a zone the picture does not show, with what was said."""
    found_wrongly: list[int] = field(default_factory=lambda: [])
    """Frames where the line was found though it is not there, or missed though it is."""
    tier_wrong: list[int] = field(default_factory=lambda: [])
    """Frames whose numeral was read as another one; one that could not be read does not count."""
    lowest: float = 1.0
    """The lowest confidence of a right answer."""
    late: list[int] = field(default_factory=lambda: [])
    """Frames that stayed unknown after `CONFIRM_LOOKS` looks at the same line in a row."""
    learned: list[KnownZone] = field(default_factory=lambda: [])


def load_sheets(directory: Path) -> list[Sheet]:
    try:
        with (directory / LABELS_FILE).open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        return [
            _load_sheet(directory, name, list(group))
            for name, group in groupby(rows, key=lambda row: row["sheet"])
        ]
    except (OSError, KeyError, ValueError) as error:
        raise ZoneDatasetError(f"cannot read the sheets in {directory}: {error}") from error


def _load_sheet(directory: Path, name: str, rows: Sequence[dict[str, str]]) -> Sheet:
    data = np.fromfile(directory / f"{name}.png", dtype=np.uint8)
    sheet = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    height, width = ZONE_LINE_RECT.height, ZONE_LINE_RECT.width
    if sheet is None or sheet.shape != (height * len(rows), width, 3):
        raise ValueError(f"{name}.png does not have one strip per label")
    lines: list[LabeledLine] = []
    for position, row in enumerate(rows):
        if int(row["row"]) != position:
            raise ValueError(f"the labels of {name} are not in order at row {row['row']}")
        lines.append(
            LabeledLine(
                frame=int(row["frame"]),
                zone=row["zone"] or None,
                tier=int(row["tier"]) if row["tier"] else None,
                picture=np.asarray(
                    sheet[position * height : (position + 1) * height], dtype=np.uint8
                ),
            )
        )
    return Sheet(name, tuple(lines))


def as_frames(sheet: Sheet) -> Iterator[Frame]:
    """The strips put back where they were cut, on black."""
    width, height = CALIBRATED_SIZE
    geometry = ClientGeometry(origin=ScreenPoint(x=0, y=0), width=width, height=height)
    rect = ZONE_LINE_RECT
    for position, line in enumerate(sheet.lines):
        pixels = np.zeros((height, width, 4), dtype=np.uint8)
        pixels[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width, :3] = line.picture
        pixels.flags.writeable = False
        meta = FrameMeta.model_validate(
            {
                "frame_id": position,
                "ts": {"monotonic_ns": position, "session_ns": position},
                "source": "dataset",
                "geometry": geometry,
            }
        )
        yield Frame(meta=meta, pixels=pixels)


def play(
    sheet: Sheet, recognizer: RecognizerFactory | None = None, *, from_nothing: bool = False
) -> SheetScore:
    """Show a sheet to a fresh reader. `from_nothing` starts it without any known zone, so that it
    has to learn every one of them."""
    reader = ZoneReader(KnownZones(() if from_nothing else built_in_zones()), recognizer)
    score = SheetScore(sheet.name)
    same = 0
    before: str | None = None
    for line, frame in zip(sheet.lines, as_frames(sheet), strict=True):
        found = read_line(line.picture)
        if (found is not None) != (line.zone is not None):
            score.found_wrongly.append(line.frame)
        elif found is not None and found.tier not in (None, line.tier):
            score.tier_wrong.append(line.frame)
        look = reader.look(frame)
        reading = look.reading
        if look.learned is not None:
            score.learned.append(look.learned)
        same = same + 1 if line.zone is not None and line.zone == before else 1
        before = line.zone
        if reading.name is not None and reading.name != line.zone:
            score.wrong.append((line.frame, reading.name))
        elif line.zone is None:
            score.hidden += 1
        elif reading.name is None:
            score.unknown += 1
            if same >= CONFIRM_LOOKS:
                score.late.append(line.frame)
        else:
            score.known += 1
            score.lowest = min(score.lowest, reading.confidence)
        score.shown += line.zone is not None
    return score


def format_scores(scores: Sequence[SheetScore]) -> str:
    lines = [
        f"{'sheet':<12} {'line':>5} {'right':>6} {'unknown':>8} {'wrong':>6} {'lowest':>7}  "
        f"{'no line':>7}  remarks"
    ]
    for item in scores:
        remarks = [
            f"{what}: {', '.join(map(str, frames[:8]))}{' ...' if len(frames) > 8 else ''}"
            for what, frames in (
                ("wrong", item.wrong),
                ("found wrongly", item.found_wrongly),
                ("tier wrong", item.tier_wrong),
                ("unknown after 3 looks", item.late),
                ("learned", [zone.name for zone in item.learned]),
            )
            if frames
        ]
        lines.append(
            f"{item.name:<12} {item.shown:>5} {item.known:>6} {item.unknown:>8} "
            f"{len(item.wrong):>6} {item.lowest:>7.2f}  {item.hidden:>7}  {'; '.join(remarks)}"
        )
    total = [
        sum(values)
        for values in zip(
            *((s.shown, s.known, s.unknown, len(s.wrong), s.hidden) for s in scores), strict=True
        )
    ]
    lines.append(
        f"{'all':<12} {total[0]:>5} {total[1]:>6} {total[2]:>8} {total[3]:>6} "
        f"{min(item.lowest for item in scores):>7.2f}  {total[4]:>7}"
    )
    return "\n".join(lines)
