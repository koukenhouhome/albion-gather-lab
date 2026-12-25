"""For tests: made-up targets, a recogniser that reads them, and an archive on a real database file
(Issue #127). No recording and no text model needed."""

import sqlite3
from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import Final

import numpy as np

from agl_agent.nodes.detector import BgrImage
from agl_agent.ocr import (
    PLAYER_NAME_PICTURE,
    TARGET_NAME_PICTURE,
    TextRecognizer,
    blank_plate,
)
from agl_agent.ocr.testing import FakeTextRecognizer
from agl_agent.state.combat import PORTRAIT_RECT, TARGET_PORTRAIT_RECT, KeptBaseline
from agl_agent.state.combat.testing import BEIGE, draw_hud
from agl_contracts import (
    AvatarBaseline,
    FrameRef,
    Gauge,
    GaugeProblem,
    HitEvent,
    HudReading,
    Situation,
    TargetReading,
    Timestamp,
)
from agl_io.capture import Pixels
from agl_workbench.archive.evidence import Look
from agl_workbench.archive.names import NameReader
from agl_workbench.archive.store import MAX_IMAGES, ArchiveStore
from agl_workbench.archive.tracker import Archivist, CurrentMap, no_map
from agl_workbench.db.records import Job, start_run, utc_text
from agl_workbench.db.schema import connect, transaction
from agl_workbench.db.testing import MOMENT, DatabaseRig

LOOK_S: Final = 0.05
PLAYER: Final = "SampleHero"
SCAVENGER: Final = "瘦削的拾荒者"
_INK: Final = 100
_DARK: Final = 150
"""Between the ink and the plate, in every channel and in grey."""


def draw_name(text: str, width: int = TARGET_NAME_PICTURE.width) -> Pixels:
    """A name plate as the game draws it: characters 13 pixels wide, 16 apart, in the middle. A
    character is a box with as many dark pixels as its code says, so that `read_drawn` can tell the
    names apart whatever the shift."""
    plate = np.full((TARGET_NAME_PICTURE.height, width, 3), BEIGE, dtype=np.uint8)
    if width == TARGET_NAME_PICTURE.width:
        plate = blank_plate()
    left = (width - (16 * len(text) - 3)) // 2
    for index, char in enumerate(text):
        dark = np.arange(12 * 13).reshape(12, 13) < 26 + ord(char) % 127
        plate[5:17, left + 16 * index : left + 16 * index + 13][dark] = _INK
    return plate


def read_drawn(names: Mapping[str, str]) -> TextRecognizer:
    """Reads plates of `draw_name`: `names` maps the drawn name to the text it is read as."""
    known = {_ink(draw_name(drawn)): read for drawn, read in names.items()}
    return FakeTextRecognizer(read=lambda image: known.get(_ink(image), "?"))


def _ink(image: BgrImage) -> int:
    return int((image.max(axis=2) < _DARK).sum())


def draw_portrait(shade: int, *, red: bool = False) -> Pixels:
    square = np.full(
        (TARGET_PORTRAIT_RECT.height, TARGET_PORTRAIT_RECT.width, 3), shade, dtype=np.uint8
    )
    if red:
        square[..., 2] = 255
    return square


def draw_target(hp: str = "171/171", *, red: bool = False) -> Pixels:
    """The whole client area with a `SCAVENGER` as the target. The health is one of the texts
    `draw_hud` can draw."""
    image = draw_hud(target_hp=hp)
    image[20:42, 338:450, :3] = draw_name(SCAVENGER)
    rect = TARGET_PORTRAIT_RECT
    image[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width, :3] = draw_portrait(
        60, red=red
    )
    image[64:77, 322:336] = draw_hud(target_hp=hp)[64:77, 322:336]  # the level is drawn over it
    return image


def gauge(current: int | None, maximum: int) -> Gauge:
    if current is None:
        return Gauge(confidence=0.0, problem=GaugeProblem.NOT_READ)
    return Gauge(current=current, maximum=maximum, confidence=0.9)


class LookMaker:
    """Looks one after another, 20 a second; every method makes the next one."""

    def __init__(self, run_id: str = "r1", moment: datetime = MOMENT, frame: int = 100) -> None:
        self.run_id = run_id
        self.moment = moment
        self.frame = frame
        self.ns = 1_000_000_000
        self.hits = 0

    def wait(self, seconds: float) -> None:
        self.ns += round(seconds * 1e9)
        self.moment += timedelta(seconds=seconds)

    def _next(self) -> tuple[Timestamp, FrameRef]:
        self.wait(LOOK_S)
        self.frame += 1
        ts = Timestamp(monotonic_ns=self.ns, session_ns=self.ns)
        return ts, FrameRef(frame_id=self.frame)

    def target(
        self,
        name: str = "偷猎者",
        *,
        tier: int | None = 3,
        hp: int | None = 480,
        max_hp: int = 480,
        mp: int = 138,
        max_mp: int = 138,
        portrait: int = 10,
        red: bool = False,
        damage: int = 0,
        noise: int = 0,
    ) -> Look:
        """A look at a target. `red`: its portrait is red from a hit. `damage`: the player is hit.
        `noise` is added to every pixel of the two pictures."""
        ts, ref = self._next()
        reading = HudReading(
            ts=ts,
            frame=ref,
            detector="combat_hud",
            version="1",
            situation=Situation.SELECTED,
            hp=gauge(2307, 2307),
            mp=gauge(352, 352),
            target=TargetReading(
                hp=gauge(hp, max_hp),
                mp=gauge(mp, max_mp),
                level=tier,
                level_confidence=0.0 if tier is None else 1.0,
            ),
        )
        return Look(
            reading,
            (self.hit(ts, ref, damage, gauge(hp, max_hp)),) if damage else (),
            self.moment,
            None,
            name=draw_name(name) + np.uint8(noise),
            portrait=draw_portrait(portrait, red=red) + np.uint8(noise),
        )

    def hit(
        self, ts: Timestamp, ref: FrameRef, damage: int, target: Gauge | None = None
    ) -> HitEvent:
        self.hits += 1
        return HitEvent(
            hit_id=f"{self.run_id}/hit-{self.hits}",
            ts=ts,
            frame=ref,
            before_frame=ref,
            hp_before=2307,
            hp_after=2307 - damage,
            maximum=2307,
            damage=damage,
            flash=None,
            target_shown=target is not None,
            target_hp=target,
            confidence=0.9,
        )

    def quiet(
        self, *, max_hp: int = 2307, max_mp: int = 352, avatar: int = 50, damage: int = 0
    ) -> Look:
        """A look without a target."""
        ts, ref = self._next()
        square = np.full((PORTRAIT_RECT.height, PORTRAIT_RECT.width, 3), avatar, dtype=np.uint8)
        record = AvatarBaseline(
            baseline_id=f"avatar-{avatar}",
            run_id=self.run_id,
            ts=ts,
            frame=ref,
            taken_at=self.moment,
            last_seen_at=self.moment,
            redness=0.0,
        )
        reading = HudReading(
            ts=ts,
            frame=ref,
            detector="combat_hud",
            version="1",
            situation=Situation.NO_TARGET,
            hp=gauge(max_hp, max_hp),
            mp=gauge(max_mp, max_mp),
        )
        return Look(
            reading,
            (self.hit(ts, ref, damage),) if damage else (),
            self.moment,
            KeptBaseline(record, square),
            own_name=draw_name(PLAYER[:6], PLAYER_NAME_PICTURE.width),
            own_portrait=square.copy(),
        )


class ArchiveRig:
    """An `Archivist` whose jobs run at once on a database file, as in the import."""

    def __init__(self, db: DatabaseRig, *, max_images: int = MAX_IMAGES) -> None:
        self.db = db
        if not db.files.main.exists():
            db.create()
        self.store = ArchiveStore(db.files, max_images=max_images)

    def submit(self, job: Job) -> bool:
        conn = connect(self.db.files.main)
        try:
            with transaction(conn):
                job(conn)
        finally:
            conn.close()
        return True

    def archivist(
        self,
        looks: LookMaker,
        recognizer: TextRecognizer | None,
        *,
        current_map: CurrentMap = no_map,
    ) -> Archivist:
        """One for the run of `looks`; without `recognizer` names cannot be read."""

        def run(conn: sqlite3.Connection) -> None:
            known = conn.execute("SELECT 1 FROM runs WHERE run_id = ?", (looks.run_id,)).fetchone()
            if known is None:
                start_run(looks.run_id, looks.moment, commit="abc1234", tree_version=1, params={})(
                    conn
                )

        self.submit(run)
        names = NameReader(None if recognizer is None else lambda: recognizer, "no text model")
        return Archivist(looks.run_id, self.submit, self.store, names, current_map=current_map)

    def add_map(self, name: str) -> None:
        now = utc_text(MOMENT)
        self.db.write(
            "INSERT INTO maps (name, first_seen_at, last_seen_at) VALUES (?, ?, ?)", name, now, now
        )
