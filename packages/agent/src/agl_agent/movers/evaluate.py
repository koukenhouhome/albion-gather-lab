"""Score `MoverWatch` on a labelled set of clips (docs/datasets/movers_holdout.md, Issue #208).

    python -m agl_agent.movers.evaluate <dataset directory> [--misses]

The rules were fixed before the first run: a result counts from `MIN_CONFIDENCE`; it finds a box
when its centre lies in it, grown by `MARGIN_PX`; what lies in no box at all is a false alarm.
"""

import argparse
import csv
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import cv2
import numpy as np

from agl_agent.motion import PanEstimator
from agl_agent.movers.watch import Mover, Movers, MoverWatch, Unknown, Why
from agl_contracts import ClientBox

MIN_CONFIDENCE: Final = 0.3
MARGIN_PX: Final = 15
UNSURE: Final = "unsure"


@dataclass(frozen=True, slots=True)
class Label:
    box: ClientBox
    kind: str


@dataclass(frozen=True, slots=True)
class Clip:
    name: str
    light: str
    labels: tuple[Label, ...]


@dataclass(slots=True)
class Score:
    """By (light, kind)."""

    labelled: Counter[tuple[str, str]] = field(default_factory=Counter[tuple[str, str]])
    found: Counter[tuple[str, str]] = field(default_factory=Counter[tuple[str, str]])
    false: Counter[str] = field(default_factory=Counter[str])
    """By light."""
    unknown: Counter[Why] = field(default_factory=Counter[Why])
    clips: Counter[str] = field(default_factory=Counter[str])
    look_ms: list[float] = field(default_factory=list[float])
    notes: list[str] = field(default_factory=list[str])


def read_clips(dataset: Path) -> list[Clip]:
    """The clips that are scored."""
    labels: dict[str, list[Label]] = {}
    with (dataset / "boxes.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            x1, y1, x2, y2 = (int(row[key]) for key in ("x1", "y1", "x2", "y2"))
            label = Label(ClientBox(x1=x1, y1=y1, x2=x2, y2=y2), row["kind"])
            labels.setdefault(row["clip"], []).append(label)
    with (dataset / "clips.csv").open(encoding="utf-8", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["used"] == "1"]
    return [
        Clip(f"clip{int(r['clip']):02d}", r["light"], tuple(labels.get(r["clip"], ())))
        for r in rows
    ]


def match(movers: Sequence[Mover], labels: Sequence[Label]) -> tuple[list[Label], list[Mover]]:
    """The labels found, and the results that lie in none; each result finds one label at most."""
    found: list[Label] = []
    false: list[Mover] = []
    for mover in movers:
        if mover.confidence < MIN_CONFIDENCE:
            continue
        inside = [label for label in labels if _holds(label.box, mover.box)]
        if not inside:
            false.append(mover)
            continue
        fresh = next((label for label in inside if label not in found), None)
        if fresh is not None:
            found.append(fresh)
    return found, false


def _holds(box: ClientBox, other: ClientBox) -> bool:
    x, y = other.center.x, other.center.y
    across = box.x1 - MARGIN_PX <= x <= box.x2 + MARGIN_PX
    return across and box.y1 - MARGIN_PX <= y <= box.y2 + MARGIN_PX


def watch(folder: Path, score: Score) -> Movers | Unknown:
    """What the detector says after the clip's last frame."""
    pan, movers = PanEstimator(), MoverWatch()
    answer: Movers | Unknown = Unknown(Why.FIRST_FRAMES)
    with (folder / "frames.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            raw = cv2.imread(str(folder / row["file"]), cv2.IMREAD_COLOR)
            if raw is None:
                raise FileNotFoundError(folder / row["file"])
            pixels = np.asarray(raw, dtype=np.uint8)
            shift = pan.update(pixels)
            started = time.perf_counter()
            answer = movers.see(pixels, shift, int(row["monotonic_ns"]) / 1e9)
            score.look_ms.append(1000 * (time.perf_counter() - started))
    return answer


def evaluate(dataset: Path) -> Score:
    score = Score()
    for clip in read_clips(dataset):
        score.clips[clip.light] += 1
        answer = watch(dataset / clip.name, score)
        if isinstance(answer, Unknown):
            score.unknown[answer.why] += 1
            found, false = [], []
        else:
            found, false = match(answer.found, clip.labels)
        score.labelled.update((clip.light, label.kind) for label in clip.labels)
        score.found.update((clip.light, label.kind) for label in found)
        score.false[clip.light] += len(false)
        for label in clip.labels:
            if label not in found and label.kind != UNSURE:
                score.notes.append(f"{clip.name} missed {label.kind} {_text(label.box)}")
        for mover in false:
            score.notes.append(f"{clip.name} false {mover.confidence:.2f} {_text(mover.box)}")
    return score


def _text(box: ClientBox) -> str:
    return f"({box.x1:.0f}, {box.y1:.0f}, {box.x2:.0f}, {box.y2:.0f})"


def report(score: Score) -> str:
    lines: list[str] = []
    for light in sorted(score.clips):
        lines.append(f"{light}: {score.clips[light]} clips, {score.false[light]} false alarms")
        for of, kind in sorted(score.labelled):
            if of == light and kind != UNSURE:
                found, all_ = score.found[of, kind], score.labelled[of, kind]
                lines.append(f"  {kind}: {found}/{all_} found ({found / all_:.0%})")
    if score.unknown:
        lines.append(f"unknown: {dict(score.unknown)}")
    ms = score.look_ms
    lines.append(f"one look: median {np.median(ms):.1f} ms, longest {max(ms):.1f} ms")
    return "\n".join(lines)


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score the mover detector on labelled clips.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--misses", action="store_true", help="list misses and false alarms")
    options = parser.parse_args(arguments)
    score = evaluate(options.dataset)
    print(report(score))
    if options.misses:
        print("\n".join(score.notes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
