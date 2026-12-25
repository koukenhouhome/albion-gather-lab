"""Scoring a recogniser on the labelled target names (Issue #136, criterion 2).

The dataset (docs/trials/2026-12-25-name-ocr.md) holds cut-outs of the target frame, not whole
frames: `ORIGIN` is the client pixel of their top left corner. `labels.csv`, one row per picture:

    file,name,hp_max,mp_max,source,labeler,reviewer

The plate is opaque, so every picture of one name is the same to the pixel inside it. Pictures
therefore say little more than names do: the report counts both, and reads each picture again
with the rectangle shifted by up to two pixels to see how close to failing a name is.
"""

from __future__ import annotations

import csv
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import cv2
import numpy as np

from agl_agent.nodes.detector import BgrImage
from agl_agent.ocr.name_plate import TARGET_NAME_RECT, prepare_name
from agl_agent.ocr.recognizer import RecognizedText, TextRecognizer
from agl_agent.state import ClientRect

ORIGIN: Final = (330, 0)
MAX_SHIFT: Final = 2
LABELS_FILE: Final = "labels.csv"


class NameDatasetError(ValueError):
    """The dataset's labels or pictures cannot be used."""


@dataclass(frozen=True, slots=True)
class LabeledName:
    file: str
    name: str
    picture: BgrImage
    """The target frame's cut-out, its top left corner at `ORIGIN`."""

    def cut(self, dx: int = 0, dy: int = 0) -> BgrImage:
        """The name's picture as the live path prepares it, the rectangle moved by (dx, dy)."""
        rect = ClientRect(
            TARGET_NAME_RECT.x - ORIGIN[0] + dx,
            TARGET_NAME_RECT.y - ORIGIN[1] + dy,
            TARGET_NAME_RECT.width,
            TARGET_NAME_RECT.height,
        )
        part = self.picture[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width]
        return prepare_name(part)


@dataclass(frozen=True, slots=True)
class NameScore:
    """How the pictures of one name were read."""

    name: str
    pictures: int
    right: int
    wrong_characters: int
    lowest_confidence: float
    shifted: int
    shifted_right: int
    readings: tuple[str, ...]
    """Every wrong reading, shifted ones included."""


def load_names(directory: Path) -> list[LabeledName]:
    names: list[LabeledName] = []
    try:
        with (directory / LABELS_FILE).open(encoding="utf-8", newline="") as file:
            rows = [(row["file"], row["name"]) for row in csv.DictReader(file)]
    except (OSError, KeyError) as error:
        raise NameDatasetError(f"cannot read {directory / LABELS_FILE}: {error}") from error
    for file, name in rows:
        path = directory / file
        data = np.fromfile(path, dtype=np.uint8)  # imread cannot open every Windows path
        picture = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if picture is None or not name:
            raise NameDatasetError(f"{path}: not a picture, or it has no name in {LABELS_FILE}")
        names.append(LabeledName(file, name, np.asarray(picture, dtype=np.uint8)))
    if not names:
        raise NameDatasetError(f"{directory / LABELS_FILE} lists no pictures")
    return names


def edit_distance(a: str, b: str) -> int:
    """The fewest characters to insert, remove or replace to turn `a` into `b`."""
    row = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        previous, row = row, [i]
        for j, right in enumerate(b, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (left != right)))
    return row[-1]


def _shifts() -> Iterator[tuple[int, int]]:
    span = range(-MAX_SHIFT, MAX_SHIFT + 1)
    return ((dx, dy) for dx in span for dy in span if (dx, dy) != (0, 0))


def score(recognizer: TextRecognizer, names: Sequence[LabeledName]) -> list[NameScore]:
    """One score per name, in the order the names first appear."""
    scores: list[NameScore] = []
    for name in dict.fromkeys(labeled.name for labeled in names):
        pictures = [labeled for labeled in names if labeled.name == name]
        plain: list[RecognizedText] = [recognizer.recognize(item.cut()) for item in pictures]
        shifted = [
            recognizer.recognize(item.cut(dx, dy)).text for item in pictures for dx, dy in _shifts()
        ]
        texts = [reading.text for reading in plain]
        wrong = [text for text in (*texts, *shifted) if text != name]
        scores.append(
            NameScore(
                name=name,
                pictures=len(pictures),
                right=texts.count(name),
                wrong_characters=sum(edit_distance(text, name) for text in texts),
                lowest_confidence=min(reading.confidence for reading in plain),
                shifted=len(shifted),
                shifted_right=shifted.count(name),
                readings=tuple(dict.fromkeys(wrong)),
            )
        )
    return scores


def format_scores(scores: Sequence[NameScore]) -> str:
    lines = [f"{'pictures':>8}  {'right':>7}  {'lowest':>6}  {'shifted':>9}  name"]
    for item in scores:
        wrong = f"  read as: {', '.join(repr(text) for text in item.readings)}"
        lines.append(
            f"{item.pictures:>8}  {item.right:>3}/{item.pictures:<3}  "
            f"{item.lowest_confidence:>6.2f}  {item.shifted_right:>4}/{item.shifted:<4}  "
            f"{item.name}{wrong if item.readings else ''}"
        )
    pictures = sum(item.pictures for item in scores)
    right = sum(item.right for item in scores)
    characters = sum(item.pictures * len(item.name) for item in scores)
    wrong_characters = sum(item.wrong_characters for item in scores)
    whole = sum(item.right == item.pictures for item in scores)
    shifted = sum(item.shifted for item in scores)
    shifted_right = sum(item.shifted_right for item in scores)
    lines += [
        f"names read right in every picture: {whole}/{len(scores)}",
        f"pictures read right: {right}/{pictures} = {right / pictures:.1%}",
        f"characters read right: {characters - wrong_characters}/{characters}"
        f" = {1 - wrong_characters / characters:.1%}",
        f"rectangle shifted by up to {MAX_SHIFT} px: {shifted_right}/{shifted}"
        f" = {shifted_right / shifted:.1%}",
    ]
    return "\n".join(lines)
