"""From single looks at the line to the zone the player is in (Issue #92).

Rules, all of them so that a wrong or an old zone is never reported:

- The zone is unknown whenever the line is not in the picture: while loading, in the dark before
  and after it, behind a panel. Nothing is carried over: afterwards the zone is confirmed anew.
- A zone with a kept picture is confirmed by `CONFIRM_LOOKS` looks in a row at `CONFIRM_LIKENESS`.
  Once confirmed it holds down to `KEEP_LIKENESS`, because the line always goes away for seconds
  when the zone changes, while bright grass behind it makes single looks worse.
- A zone without one is read by the text recogniser. Its name counts only after `LEARN_SCENES`
  looks in a row with the same name before different scenery: the strip is translucent, so while the
  player stands still every look shows the same picture and would repeat the same mistake. Then a
  picture of it is kept, and the zone is known from there on. A name is read only while the clock
  behind it is in the picture too: the visible half of a covered name reads like a name.

A `ZoneReader` keeps no time and starts no thread. Give it one frame at a time, in order.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Final

import cv2
import numpy as np

from agl_agent.ocr import TextRecognizer
from agl_agent.zone.known import KnownZone, KnownZones, ZoneMatch
from agl_agent.zone.line import NAME_END, NAME_ROWS, Ink, ZoneLine, find_line
from agl_agent.zone.names import misread_of, read_name
from agl_contracts import ZoneProblem, ZoneReading, ZoneSource
from agl_io.capture import Frame

DETECTOR: Final = "zone_line"
VERSION: Final = "1"
CONFIRM_LOOKS: Final = 3
CONFIRM_LIKENESS: Final = 0.85
KEEP_LIKENESS: Final = 0.6
"""The right name went down to 0.68 in the recordings (letters of the scene behind it), another name
never got above 0.26."""
LEARN_SCENES: Final = 4
OTHER_SCENE: Final = 1.0
"""Two looks show different scenery when the name's part of the strip differs by this many grey
levels on average, both brought to `_SCENE_LEVEL`: standing still changes it by less than 0.5."""
LEARN_BRIGHT: Final = 150
"""A zone is learned only from lines whose brightest pixel reaches this (0-255). A fade or an open
map dims the same picture, which is no new evidence."""
_SCENE_LEVEL: Final = 150.0
"""Scenes are compared at this mean brightness, so that a dimmed one is not taken for another."""

type RecognizerFactory = Callable[[], TextRecognizer]


@dataclass(frozen=True, slots=True)
class ZoneLook:
    reading: ZoneReading
    learned: KnownZone | None = None
    """A picture to keep: this look completed the evidence for a zone without a fitting one. The
    reader knows it from now on; the caller makes it last."""


@dataclass(slots=True)
class _Study:
    """What the looks at a line without a fitting picture gave so far."""

    text: str
    problem: ZoneProblem
    scenes: list[Ink] = field(default_factory=lambda: [])
    """The scenery of the looks that were read, to skip those that would only repeat one."""
    lines: list[tuple[float, ZoneLine]] = field(default_factory=lambda: [])
    """Each with the confidence of its name."""


class ZoneReader:
    def __init__(self, known: KnownZones, recognizer: RecognizerFactory | None = None) -> None:
        """`recognizer` loads the text recogniser; it is called at the first line without a fitting
        picture, and never again when it fails. Without one, such zones stay unknown."""
        self._known = known
        self._factory = recognizer
        self._recognizer: TextRecognizer | None = None
        self._ocr_problem: str | None = None if recognizer else "started without one"
        self._zone: str | None = None
        self._candidate: str | None = None
        self._looks = 0
        self._study: _Study | None = None

    @property
    def ocr_problem(self) -> str | None:
        """Why the text recogniser cannot be used; None while it can, or has not been needed."""
        return self._ocr_problem

    def look(self, frame: Frame) -> ZoneLook:
        line = find_line(frame)
        if line is None:
            self._forget()
            return ZoneLook(_unknown(frame, ZoneProblem.NOT_SHOWN))
        if self._zone is not None:
            match = self._known.match(line, KEEP_LIKENESS, self._zone)
            if match is not None:
                return ZoneLook(_known(frame, match))
            self._forget()
        match = self._known.match(line, CONFIRM_LIKENESS)
        if match is not None:
            return ZoneLook(self._confirm(frame, match))
        self._candidate, self._looks = None, 0
        return self._read(frame, line)

    def _forget(self) -> None:
        self._zone, self._candidate, self._looks, self._study = None, None, 0, None

    def _confirm(self, frame: Frame, match: ZoneMatch) -> ZoneReading:
        self._study = None
        name = match.zone.name
        self._looks = self._looks + 1 if name == self._candidate else 1
        self._candidate = name
        if self._looks < CONFIRM_LOOKS:
            return _unknown(frame, ZoneProblem.CONFIRMING, name)
        self._zone = name
        return _known(frame, match)

    # --- a line without a fitting picture --------------------------------------------------------

    def _read(self, frame: Frame, line: ZoneLine) -> ZoneLook:
        if not line.clock_shown:
            self._forget()
            return ZoneLook(_unknown(frame, ZoneProblem.NOT_SHOWN))
        scene = _scene(line)
        study = self._study
        if study is not None and any(_same(scene, seen) for seen in study.scenes):
            return ZoneLook(_unknown(frame, study.problem, study.text))
        if int(line.picture.max()) < LEARN_BRIGHT:
            text = "" if study is None else study.text
            return ZoneLook(_unknown(frame, ZoneProblem.LEARNING, text))
        recognizer = self._load()
        if recognizer is None:
            return ZoneLook(_unknown(frame, ZoneProblem.NO_OCR))
        found = read_name(recognizer, line)
        if found.name is None:
            return self._start_over(frame, scene, ZoneProblem.NOT_READ, found.text)
        if misread_of(found.name, {zone.name for zone in self._known}) is not None:
            return self._start_over(frame, scene, ZoneProblem.TOO_ALIKE, found.name)
        if study is None or study.problem is not ZoneProblem.LEARNING or study.text != found.name:
            study = self._study = _Study(found.name, ZoneProblem.LEARNING)
        study.scenes.append(scene)
        study.lines.append((found.confidence, line))
        if len(study.scenes) < LEARN_SCENES:
            return ZoneLook(_unknown(frame, study.problem, study.text))
        return self._learn(frame, study)

    def _start_over(self, frame: Frame, scene: Ink, problem: ZoneProblem, text: str) -> ZoneLook:
        self._study = _Study(text, problem, [scene])
        return ZoneLook(_unknown(frame, problem, text))

    def _learn(self, frame: Frame, study: _Study) -> ZoneLook:
        self._study = None
        # Another picture of a known zone takes that zone's tier; it was checked before.
        tiers = {zone.tier for zone in self._known if zone.name == study.text and zone.tier}
        tiers = tiers or {tier for _, line in study.lines if (tier := line.tier) is not None}
        best = max(study.lines, key=lambda entry: entry[0])[1]
        tier = tiers.pop() if len(tiers) == 1 else None
        zone = KnownZone(study.text, tier, best.picture)
        if not self._known.add(zone):
            return ZoneLook(_unknown(frame, ZoneProblem.NOT_READ, study.text))
        self._zone = zone.name
        reading = _reading(
            frame,
            name=zone.name,
            tier=tier,
            confidence=min(confidence for confidence, _ in study.lines),
            source=ZoneSource.OCR,
            text=zone.name,
        )
        return ZoneLook(reading, zone)

    def _load(self) -> TextRecognizer | None:
        if self._recognizer is None and self._factory is not None and self._ocr_problem is None:
            try:
                self._recognizer = self._factory()
            except Exception as error:  # whatever it is, known zones are still told apart
                self._ocr_problem = f"{type(error).__name__}: {error}"
        return self._recognizer


def _scene(line: ZoneLine) -> Ink:
    """The name's part of the strip in grey, at a fixed place and an even brightness."""
    part = line.picture[NAME_ROWS, NAME_END // 2 : NAME_END]
    grey = cv2.cvtColor(part, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return np.asarray(grey * (_SCENE_LEVEL / max(float(grey.mean()), 1.0)), dtype=np.float32)


def _same(a: Ink, b: Ink) -> bool:
    return float(np.abs(a - b).mean()) < OTHER_SCENE


def _known(frame: Frame, match: ZoneMatch) -> ZoneReading:
    return _reading(
        frame,
        name=match.zone.name,
        tier=match.zone.tier,
        confidence=round(match.likeness, 3),
        source=ZoneSource.PICTURE,
        text=match.zone.name,
    )


def _unknown(frame: Frame, problem: ZoneProblem, text: str = "") -> ZoneReading:
    return _reading(frame, problem=problem, text=text)


def _reading(
    frame: Frame,
    *,
    name: str | None = None,
    tier: int | None = None,
    confidence: float = 0.0,
    source: ZoneSource | None = None,
    problem: ZoneProblem | None = None,
    text: str = "",
) -> ZoneReading:
    return ZoneReading(
        ts=frame.meta.ts,
        frame=frame.meta.ref,
        detector=DETECTOR,
        version=VERSION,
        name=name,
        tier=tier,
        confidence=confidence,
        source=source,
        problem=problem,
        text=text,
    )
