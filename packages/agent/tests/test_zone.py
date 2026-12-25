"""Reading the zone off the line under the minimap (Issue #92), on drawn lines."""

from collections.abc import Callable, Iterable

import cv2
import numpy as np
import pytest

from agl_agent.nodes.detector import BgrImage
from agl_agent.ocr import OcrGroupMissingError, TextRecognizer
from agl_agent.ocr.testing import FakeTextRecognizer
from agl_agent.zone import (
    SELF_DEFENCE_ZONES,
    ZONE_LINE_RECT,
    KnownZone,
    KnownZones,
    ZoneLine,
    ZoneLook,
    ZoneReader,
    built_in_zones,
    find_line,
    in_allowed_zone,
    read_line,
)
from agl_agent.zone.line import diamond_pixels
from agl_agent.zone.names import misread_of, plausible
from agl_agent.zone.reader import CONFIRM_LIKENESS, CONFIRM_LOOKS, LEARN_SCENES
from agl_agent.zone.testing import draw_line, draw_zone
from agl_contracts import ClientGeometry, ScreenPoint, ZoneProblem, ZoneSource
from agl_io.capture import Pixels
from agl_io.testing import GEOMETRY, make_frame

HOPE, GROUND, CROSS = "Prospector's Hope", "Fractured Ground", "Steppe Cross"
NEW = "Amber Hollow"


def line_of(picture: BgrImage) -> ZoneLine:
    line = read_line(picture)
    assert line is not None
    return line


def known() -> KnownZones:
    return KnownZones(built_in_zones())


# --- the line ----------------------------------------------------------------------------------


def test_every_kept_picture_can_be_used() -> None:
    assert len(list(known())) == len(built_in_zones())
    assert [line_of(zone.picture).tier for zone in built_in_zones()] == [
        zone.tier for zone in built_in_zones()
    ]


def test_the_line_is_found_with_its_tier() -> None:
    tiers = {zone.name: zone.tier for zone in built_in_zones()}
    assert tiers == {HOPE: 3, GROUND: 3, CROSS: 2}
    for name, tier in tiers.items():
        line = find_line(make_frame(0, 0, GEOMETRY, draw_zone(name, scene=1)))
        assert line is not None
        assert line.tier == tier


@pytest.mark.parametrize(
    "pixels",
    [draw_zone(None), draw_zone(HOPE, brightness=0.1), np.full((1080, 1920, 4), 90, np.uint8)],
    ids=["loading", "faded", "panel"],
)
def test_no_line_no_guess(pixels: Pixels) -> None:
    assert find_line(make_frame(0, 0, GEOMETRY, pixels)) is None


def test_another_client_size_is_not_read() -> None:
    geometry = ClientGeometry(origin=ScreenPoint(x=0, y=0), width=1280, height=720)
    frame = make_frame(0, 0, geometry, draw_zone(HOPE)[:720, :1280])
    assert find_line(frame) is None


def test_a_numeral_with_a_v_is_unknown_not_a_one() -> None:
    picture = draw_line(CROSS)
    diamond = line_of(picture).diamond
    paper = picture[8:19, diamond - 16 : diamond - 8].mean(axis=(0, 1))
    picture[6:21, diamond - 24 : diamond - 7] = paper  # leaves the last stroke of "II"
    ink = tuple(int(value * 0.65) for value in paper)
    for start in (diamond - 17, diamond - 8):
        cv2.line(picture, (start, 7), (diamond - 12, 19), ink, 2)
    assert line_of(picture).tier is None


def test_a_numeral_half_behind_the_diamond_is_unknown_not_shorter() -> None:
    """The diamond moves before the numeral does (recordings i88/s19-03, frame 45)."""
    picture = draw_line(HOPE)
    diamond = line_of(picture).diamond
    there, here = diamond_pixels(diamond), diamond_pixels(diamond - 11)
    shape = picture[there]
    picture[there] = picture[5, diamond + 33]  # paper
    picture[here] = shape
    line = line_of(picture)
    assert line.diamond == diamond - 11
    assert line.tier is None


# --- known zones -------------------------------------------------------------------------------


@pytest.mark.parametrize("name", [HOPE, GROUND, CROSS])
@pytest.mark.parametrize("scene", range(6))
def test_a_known_zone_is_told_before_any_scenery(name: str, scene: int) -> None:
    line = line_of(draw_line(name, scene))
    match = known().match(line, CONFIRM_LIKENESS)
    assert match is not None
    assert match.zone.name == name
    for other in {HOPE, GROUND, CROSS} - {name}:
        assert known().match(line, 0.3, other) is None


def test_the_name_may_stand_apart_from_the_diamond() -> None:
    """The game moves the diamond at once when the player count gets a digit more or less, and
    the name only later (recordings i60/s14-04, frame 446)."""
    picture = draw_line(GROUND)
    line = line_of(picture)
    assert line.name_span is not None
    start, stop = line.name_span
    moved = picture.copy()
    moved[:, start + 6 : stop + 9] = picture[:, start - 2 : stop + 1]
    match = known().match(line_of(moved), CONFIRM_LIKENESS)
    assert match is not None
    assert match.zone.name == GROUND


def test_another_name_is_not_taken_for_a_known_one() -> None:
    zones = known()
    for name in (NEW, "Fractured Grove", "Steppe Crossing", "Prospect Hope"):
        assert zones.match(line_of(draw_line(name)), 0.5) is None


def test_a_known_name_with_another_word_is_another_zone() -> None:
    picture = draw_line(CROSS)
    span = line_of(picture).name_span
    assert span is not None
    picture[:, span[1] + 3 : span[1] + 17] = picture[:, span[0] : span[0] + 14]
    assert known().match(line_of(picture), 0.5) is None


def test_a_picture_without_a_name_is_not_kept() -> None:
    picture = draw_line(CROSS)
    picture[:, 100:220] = 150
    zones = KnownZones()
    assert not zones.add(KnownZone(CROSS, 2, picture))
    assert not zones.add(KnownZone(CROSS, 2, np.zeros_like(picture)))
    assert list(zones) == []


# --- looks in a row ----------------------------------------------------------------------------


class Looks:
    """A reader and the frames shown to it, one after the other."""

    def __init__(
        self,
        text: Callable[[BgrImage], str] | None = None,
        zones: Iterable[KnownZone] = (),
        factory: Callable[[], TextRecognizer] | None = None,
    ) -> None:
        self.ocr = FakeTextRecognizer(text or (lambda _: NEW))
        self.known = KnownZones(zones)
        self.reader = ZoneReader(self.known, factory or (lambda: self.ocr))
        self.frame_id = 0

    def show(self, name: str | None, scene: int = 0, brightness: float = 1.0) -> ZoneLook:
        self.frame_id += 1
        pixels = draw_zone(name, scene, brightness=brightness)
        return self.reader.look(make_frame(self.frame_id, self.frame_id, GEOMETRY, pixels))

    def names(self, name: str | None, looks: int) -> list[str | None]:
        return [self.show(name).reading.name for _ in range(looks)]


@pytest.fixture
def looks() -> Looks:
    return Looks(zones=built_in_zones())


def test_a_known_zone_needs_three_looks_in_a_row(looks: Looks) -> None:
    first = looks.show(HOPE).reading
    assert (first.name, first.problem, first.text) == (None, ZoneProblem.CONFIRMING, HOPE)
    assert looks.names(HOPE, 2) == [None, HOPE]
    reading = looks.show(HOPE, scene=2).reading
    assert (reading.name, reading.tier, reading.source) == (HOPE, 3, ZoneSource.PICTURE)
    assert reading.confidence > 0.9
    assert reading.frame.frame_id == 4
    assert looks.ocr.seen == []  # nobody asked the recogniser


def test_the_old_zone_is_never_reported_after_the_line_was_gone(looks: Looks) -> None:
    assert looks.names(CROSS, 3)[-1] == CROSS
    loading = looks.show(None).reading
    assert (loading.name, loading.problem) == (None, ZoneProblem.NOT_SHOWN)
    assert looks.names(GROUND, 3) == [None, None, GROUND]


def test_the_same_zone_is_confirmed_anew_after_a_panel(looks: Looks) -> None:
    looks.names(GROUND, 3)
    assert looks.show(None).reading.name is None
    assert looks.names(GROUND, 3) == [None, None, GROUND]


def test_another_name_without_a_gap_ends_the_zone_at_once(looks: Looks) -> None:
    looks.names(CROSS, 3)
    assert looks.names(GROUND, 3) == [None, None, GROUND]


def test_a_look_at_another_zone_starts_the_count_again(looks: Looks) -> None:
    assert looks.names(GROUND, 2) == [None, None]
    assert looks.names(CROSS, 1) == [None]
    assert looks.names(GROUND, CONFIRM_LOOKS) == [None, None, GROUND]


def test_an_open_map_dims_the_line_and_the_zone_stays(looks: Looks) -> None:
    looks.names(HOPE, 3)
    assert looks.show(HOPE, brightness=0.35).reading.name == HOPE


# --- zones nobody has a picture of --------------------------------------------------------------


def test_a_new_zone_is_learned_from_different_scenery() -> None:
    looks = Looks()
    for scene in range(1, LEARN_SCENES):
        look = looks.show(NEW, scene)
        assert look.learned is None
        assert look.reading.name is None
        assert (look.reading.problem, look.reading.text) == (ZoneProblem.LEARNING, NEW)
    look = looks.show(NEW, LEARN_SCENES)
    assert look.learned is not None
    assert (look.learned.name, look.learned.tier) == (NEW, 3)
    assert (look.reading.name, look.reading.source) == (NEW, ZoneSource.OCR)
    asked = len(looks.ocr.seen)

    after = looks.show(NEW, scene=9)
    assert after.learned is None
    assert (after.reading.name, after.reading.source) == (NEW, ZoneSource.PICTURE)
    looks.show(None)
    assert looks.names(NEW, 3) == [None, None, NEW]
    assert len(looks.ocr.seen) == asked  # the kept picture is enough from now on


def test_the_same_scenery_proves_nothing_twice() -> None:
    looks = Looks()
    for _ in range(4 * LEARN_SCENES):
        reading = looks.show(NEW, scene=1).reading
        assert reading.problem is ZoneProblem.LEARNING
    assert len(looks.ocr.seen) == 3  # one look, cut out in three ways
    assert list(looks.known) == []


def test_a_dimmed_line_is_no_evidence() -> None:
    looks = Looks()
    for scene in range(1, 3 * LEARN_SCENES):
        assert looks.show(NEW, scene, brightness=0.35).reading.problem is ZoneProblem.LEARNING
    assert looks.ocr.seen == []
    assert list(looks.known) == []


def test_one_other_reading_starts_the_evidence_again() -> None:
    said = NEW
    looks = Looks(lambda _: said)
    for scene in range(1, LEARN_SCENES):
        looks.show(NEW, scene)
    said = "Amber Follow"
    assert looks.show(NEW, 10).reading.text == "Amber Follow"
    said = NEW
    results = [looks.show(NEW, scene).learned for scene in range(20, 20 + LEARN_SCENES)]
    assert results[:-1] == [None] * (LEARN_SCENES - 1)
    assert results[-1] is not None


def test_leaving_the_zone_starts_the_evidence_again() -> None:
    looks = Looks()
    for scene in range(1, LEARN_SCENES):
        looks.show(NEW, scene)
    looks.show(None)
    assert looks.show(NEW, 30).learned is None


@pytest.mark.parametrize(
    "text",
    ["Amber Hollow.", "AmberHollow", "mber Hollow", "Amber  Hollow", "Amber H0llow", "Am", ""],
)
def test_what_is_not_written_like_a_name_is_never_learned(text: str) -> None:
    looks = Looks(lambda _: text)
    for scene in range(1, 3 * LEARN_SCENES):
        look = looks.show(NEW, scene)
        assert (look.learned, look.reading.problem) == (None, ZoneProblem.NOT_READ)


def test_a_half_covered_name_is_not_learned() -> None:
    """A tooltip over the right end leaves "Amber", which is written like a name."""
    looks = Looks(lambda _: "Amber")
    for scene in range(1, 3 * LEARN_SCENES):
        pixels = draw_zone(NEW, scene)
        rect = ZONE_LINE_RECT
        pixels[rect.y : rect.y + rect.height, rect.x + 150 : rect.x + rect.width, :3] = 20
        look = looks.reader.look(make_frame(scene, scene, GEOMETRY, pixels))
        assert (look.learned, look.reading.problem) == (None, ZoneProblem.NOT_SHOWN)
    assert looks.ocr.seen == []


@pytest.mark.parametrize("name", [HOPE, GROUND, CROSS, NEW])
def test_the_clock_is_told_from_a_panel_with_writing(name: str) -> None:
    picture = draw_line(name)
    assert line_of(picture).clock_shown
    picture[:, 222:262] = picture[:, 110:150]
    assert not line_of(picture).clock_shown


def test_the_three_cuts_must_agree() -> None:
    looks = Looks(lambda picture: NEW if picture.shape[0] == 24 else "Amber Fellow")
    for scene in range(1, 3 * LEARN_SCENES):
        look = looks.show(NEW, scene)
        assert (look.learned, look.reading.problem) == (None, ZoneProblem.NOT_READ)


def test_a_known_name_misread_does_not_become_a_zone() -> None:
    """The same mistake every time: the case more looks do not catch (docs/trials)."""
    others = [zone for zone in built_in_zones() if zone.name != HOPE]
    looks = Looks(lambda _: "Steppe Crpss", others)
    for scene in range(1, 3 * LEARN_SCENES):
        look = looks.show(NEW, scene)
        assert (look.learned, look.reading.problem) == (None, ZoneProblem.TOO_ALIKE)
        assert look.reading.text == "Steppe Crpss"


def test_a_known_zone_can_get_another_picture() -> None:
    """The game writes a name larger or smaller to fit the space it has."""
    looks = Looks(lambda _: CROSS, built_in_zones())
    before = len(list(looks.known))
    learned = [looks.show(NEW, scene).learned for scene in range(1, LEARN_SCENES + 1)][-1]
    assert learned is not None
    assert (learned.name, learned.tier) == (CROSS, 2)  # though the drawn line says III
    assert len(list(looks.known)) == before + 1


def test_without_the_recogniser_only_known_zones_are_told() -> None:
    calls = 0

    def factory() -> TextRecognizer:
        nonlocal calls
        calls += 1
        raise OcrGroupMissingError("onnxruntime is not installed")

    looks = Looks(zones=built_in_zones(), factory=factory)
    assert looks.names(HOPE, 3)[-1] == HOPE
    assert looks.reader.ocr_problem is None  # not needed so far
    looks.show(None)
    for scene in range(1, 4):
        assert looks.show(NEW, scene).reading.problem is ZoneProblem.NO_OCR
    assert calls == 1
    assert "onnxruntime is not installed" in (looks.reader.ocr_problem or "")
    assert ZoneReader(known()).ocr_problem is not None


# --- names and the allow list -------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", [HOPE, GROUND, CROSS, "Eye of the Forest", "Qiient-Al-Nusom", "Conquerors' Hall"]
)
def test_names_of_the_game_are_plausible(name: str) -> None:
    assert plausible(name)


def test_nearly_the_same_name_is_a_misreading() -> None:
    names = {HOPE, CROSS}
    assert misread_of("Steppe Crpss", names) == CROSS
    assert misread_of("Prospectors Hope", names) == HOPE
    assert misread_of(CROSS, names) is None
    assert misread_of("Highland Cross", names) is None


def test_only_a_known_allowed_zone_allows_self_defence(looks: Looks) -> None:
    assert frozenset({HOPE}) == SELF_DEFENCE_ZONES
    assert not in_allowed_zone(None)
    assert not in_allowed_zone(looks.show(HOPE).reading)  # not confirmed yet
    looks.names(HOPE, 2)
    assert in_allowed_zone(looks.show(HOPE).reading)
    assert not in_allowed_zone(looks.show(None).reading)
    looks.names(CROSS, 3)
    assert not in_allowed_zone(looks.show(CROSS).reading)
