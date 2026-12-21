"""The layers that judge the picture: client and in game (ADR 0012, decision 1; Issue #45).

Every element looks at a fixed rectangle of the game's own interface (`client_px`, calibrated on
a 1920x1080 client area) and measures the share of its pixels that fall in an HSV colour range.
The interface is drawn over the scene, so day and night lighting do not change it; the scene
itself (ground, ore, animals) is never looked at here. The rectangles, ranges and thresholds come
from the field observations of 2026-12-19 and were tuned on the `state_obs_tune_v1` dataset only
(`docs/trials/2026-12-19-field-observation-1.md` and `-2.md`); the holdout set is for #46. The
zone map's compass letters (#60) were tuned on `state_obs_tune_v2`, which adds the #46 frames,
and the character banner's threshold on `state_obs_tune_v3`, which adds the #60 holdout set.

Confidence says how sure an element is of its own verdict: 0.5 at the threshold, rising to 1.0 at
the value seen when the thing is clearly there (or clearly not there).
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_agent.state.scene import Scene
from agl_agent.state.tree import Element, Layer, Measurement, State
from agl_io.capture import Frame

CLIENT_LAYER: Final = "client"
LOGIN: Final = "login"
CHARACTER_SELECT: Final = "character_select"
LOADING: Final = "loading"
IN_GAME: Final = "in_game"

GAME_LAYER: Final = "game"
OPERABLE: Final = "operable"
GATHERING: Final = "gathering"
OCCLUDED: Final = "occluded"
"""A panel or menu covers part of the picture: a map (M or N), the inventory or the Esc menu."""
ENGAGED: Final = "engaged"
"""A target frame is shown next to the portrait: a creature is selected or attacking. The tree
cannot tell the two apart in one frame (the health bar falling needs several); either way the
decision layer must not carry on gathering (Issue #45, observation 2)."""

CALIBRATED_SIZE: Final = (1920, 1080)
"""The client size the rectangles were measured on; other sizes are not judged."""

_DETECTOR: Final = "ui_colour"
_VERSION: Final = "1"


@dataclass(frozen=True, slots=True)
class ClientRect:
    """A rectangle in `client_px`: (x, y) is its top-left pixel of the client area."""

    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class Hsv:
    """An OpenCV HSV range (hue 0-179, saturation and value 0-255); hue wraps if lo > hi."""

    hue: tuple[int, int]
    saturation: tuple[int, int]
    value: tuple[int, int]


type Mask = NDArray[np.bool_]


def _mask(frame: Frame, rect: ClientRect, colour: Hsv) -> Mask:
    bgr = np.ascontiguousarray(
        frame.pixels[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width, :3]
    )
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lo, hi = colour.hue
    hue = (h >= lo) & (h <= hi) if lo <= hi else (h >= lo) | (h <= hi)
    return (
        hue
        & (s >= colour.saturation[0])
        & (s <= colour.saturation[1])
        & (v >= colour.value[0])
        & (v <= colour.value[1])
    )


def share(frame: Frame, rect: ClientRect, colour: Hsv) -> float:
    """Share of the rectangle's pixels in the colour range."""
    return float(_mask(frame, rect, colour).mean())


def column_share(frame: Frame, rect: ClientRect, colour: Hsv) -> float:
    """Share of the rectangle's columns with at least one pixel in the colour range."""
    return float(_mask(frame, rect, colour).any(axis=0).mean())


@dataclass(frozen=True, slots=True)
class Feature:
    """One measured share with its threshold.

    `absent` and `present` are the values seen when the thing is clearly missing or clearly
    there; the threshold lies between them.
    """

    name: str
    measure: Callable[[Frame], float]
    threshold: float
    absent: float
    present: float

    def holds(self, value: float) -> bool:
        return value >= self.threshold

    def certainty(self, value: float) -> float:
        """How sure the verdict `holds(value)` is: 0.5 at the threshold, 1.0 at absent/present."""
        if self.holds(value):
            span = self.present - self.threshold
            distance = value - self.threshold
        else:
            span = self.threshold - self.absent
            distance = self.threshold - value
        return round(0.5 + 0.5 * min(1.0, distance / span), 3) if span > 0 else 1.0


_BEIGE = Hsv(hue=(8, 25), saturation=(25, 110), value=(170, 255))
_SEARCH_BEIGE = Hsv(hue=(8, 28), saturation=(40, 140), value=(150, 255))
_PARCHMENT = Hsv(hue=(8, 25), saturation=(30, 120), value=(150, 255))
_DEEP_RED = Hsv(hue=(170, 8), saturation=(120, 255), value=(30, 150))
_MENU_GREY = Hsv(hue=(0, 179), saturation=(0, 80), value=(20, 75))
_RAIL = Hsv(hue=(0, 179), saturation=(0, 70), value=(185, 255))
_BLACK = Hsv(hue=(0, 179), saturation=(0, 255), value=(0, 10))
_MAP_INK = Hsv(hue=(10, 18), saturation=(105, 175), value=(40, 125))
_MAP_PAPER = Hsv(hue=(11, 19), saturation=(105, 135), value=(165, 220))


def _mean_value(rect: ClientRect) -> Callable[[Frame], float]:
    def measure(frame: Frame) -> float:
        part = frame.pixels[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width, :3]
        return float(part.max(axis=2).mean()) / 255.0

    return measure


def _share(rect: ClientRect, colour: Hsv) -> Callable[[Frame], float]:
    return lambda frame: share(frame, rect, colour)


_COMPASS_LETTERS: Final = (
    ClientRect(940, 270, 40, 42),  # N, top corner
    ClientRect(476, 596, 54, 40),  # W, left corner
    ClientRect(1400, 596, 36, 40),  # E, right corner
    ClientRect(940, 916, 40, 42),  # S, bottom corner
)


def _compass(frame: Frame) -> float:
    """The zone map's compass: the share of its four letters seen as dark ink on parchment.

    A letter is seen when its box has at least 0.2 ink and 0.3 parchment; on the zone map the
    boxes read 0.34-0.45 ink and 0.49-0.61 parchment in every frame, since the map is drawn over
    the scene and does not take its lighting."""
    seen = sum(
        share(frame, box, _MAP_INK) >= 0.2 and share(frame, box, _MAP_PAPER) >= 0.3
        for box in _COMPASS_LETTERS
    )
    return seen / len(_COMPASS_LETTERS)


def _letterbox(frame: Frame) -> float:
    """The loading screen's black bars: the smaller black share of the top and bottom bars.

    The bottom bar is measured left of the zone banner, which sits in its middle."""
    top = share(frame, ClientRect(0, 0, 1920, 120), _BLACK)
    bottom = share(frame, ClientRect(0, 970, 700, 110), _BLACK)
    return min(top, bottom)


NAME_PLATE: Final = Feature(
    "hud_name_plate", _share(ClientRect(92, 22, 96, 16), _BEIGE), 0.5, 0.12, 0.83
)
"""The beige name plate next to the portrait (top left): the in-game HUD is up."""
MAP_SEARCH: Final = Feature(
    "map_search_box", _share(ClientRect(1712, 18, 138, 18), _SEARCH_BEIGE), 0.5, 0.09, 0.92
)
"""The beige search box at the top right of the full-screen map."""
REGION_MAP: Final = Feature("region_map_compass", _compass, 0.75, 0.0, 1.0)
"""The N, W, E and S letters at the corners of the zone map (key N), which dims the scene and the
name plate (#60). Three letters out of four are enough, so a cursor or a marker over one letter
does not hide the map. Boxes and colours from the zone map frames of `recordings/i46` (s6-05
frames 138-598, s6-06 frames 826-990, two zones): all four letters in all 225 of them; not one
letter in the other 4791 frames of the recordings and of the tune and holdout sets (#60)."""
INVENTORY: Final = Feature(
    "inventory_panel", _share(ClientRect(1858, 190, 30, 180), _PARCHMENT), 0.6, 0.11, 1.0
)
"""The parchment margin right of the inventory panel's equipment slots (right side): items never
cover it, so a full bag is still seen (the empty-slot area fills up as ore is gathered)."""
ESC_MENU: Final = Feature(
    "esc_menu_box", _share(ClientRect(1728, 50, 175, 125), _MENU_GREY), 0.6, 0.23, 0.9
)
"""The dark grey drop-down of the Esc menu (top right)."""
TARGET_PLATE: Final = Feature(
    "target_name_plate", _share(ClientRect(340, 22, 100, 16), _BEIGE), 0.5, 0.06, 0.85
)
"""The beige name plate of a target frame, right of the player's portrait."""
GATHER_RAIL: Final = Feature(
    "gather_bar_rail",
    lambda f: column_share(f, ClientRect(885, 829, 190, 4), _RAIL),
    0.6,
    0.07,
    1.0,
)
"""The bright top edge of the gathering bar's rail (bottom centre), filled or not."""
LOGIN_BANNER: Final = Feature(
    "login_banner", _share(ClientRect(790, 330, 340, 80), _DEEP_RED), 0.6, 0.02, 1.0
)
"""The deep red of the login banner in the centre, between the logo and the form."""
CHARACTER_BANNER: Final = Feature(
    "character_banner", _share(ClientRect(40, 470, 320, 380), _DEEP_RED), 0.9, 0.2, 1.0
)
"""The deep red of the character banner on the left, below the character cards.

The banner is painted flat: the share is 1.000 on all 704 character select frames in
`recordings/i46` and `recordings/i60` (11 visits, 9 sessions). A zone map over dimmed reddish
ground reached 0.76 in Steppe Cross (`state_obs_tune_v3`, s11-01 frames 4559-4665; #60, decision
4), so the threshold sits at 0.9, between the two.
"""
LETTERBOX: Final = Feature("loading_letterbox", _letterbox, 0.95, 0.0, 1.0)
"""The black bars above and below the zone artwork of the loading screen."""
PICTURE_SHOWN: Final = Feature(
    "loading_artwork_shown", _mean_value(ClientRect(0, 300, 1920, 500)), 0.08, 0.02, 0.19
)
"""The artwork between the bars is not black: tells loading from an all-black transition."""


def _supported(frame: Frame) -> bool:
    return (frame.meta.width, frame.meta.height) == CALIBRATED_SIZE


def _no_picture() -> Measurement:
    return Measurement(value={"picture": False}, confidence=1.0, passed=False)


def _wrong_size(frame: Frame) -> Measurement:
    return Measurement(
        value={"client_size": [frame.meta.width, frame.meta.height], "calibrated": False},
        confidence=1.0,
        passed=False,
    )


def present(feature: Feature) -> Element[Scene]:
    """An element that passes when the feature is there."""

    def measure(scene: Scene) -> Measurement:
        frame = scene.frame
        if frame is None:
            return _no_picture()
        if not _supported(frame):
            return _wrong_size(frame)
        value = feature.measure(frame)
        return Measurement(
            value=round(value, 3),
            confidence=feature.certainty(value),
            passed=feature.holds(value),
        )

    return Element(name=feature.name, detector=_DETECTOR, version=_VERSION, measure=measure)


def any_present(name: str, features: tuple[Feature, ...]) -> Element[Scene]:
    """An element that passes when at least one of the features is there."""

    def measure(scene: Scene) -> Measurement:
        frame = scene.frame
        if frame is None:
            return _no_picture()
        if not _supported(frame):
            return _wrong_size(frame)
        values = {f.name: f.measure(frame) for f in features}
        held = [f for f in features if f.holds(values[f.name])]
        if held:
            confidence = max(f.certainty(values[f.name]) for f in held)
        else:
            confidence = min(f.certainty(values[f.name]) for f in features)
        return Measurement(
            value={key: round(value, 3) for key, value in values.items()},
            confidence=confidence,
            passed=bool(held),
        )

    return Element(name=name, detector=_DETECTOR, version=_VERSION, measure=measure)


def none_present(name: str, features: tuple[Feature, ...]) -> Element[Scene]:
    """An element that passes when none of the features is there."""

    def measure(scene: Scene) -> Measurement:
        frame = scene.frame
        if frame is None:
            return _no_picture()
        if not _supported(frame):
            return _wrong_size(frame)
        values = {f.name: f.measure(frame) for f in features}
        held = [f for f in features if f.holds(values[f.name])]
        if held:
            confidence = max(f.certainty(values[f.name]) for f in held)
        else:
            confidence = min(f.certainty(values[f.name]) for f in features)
        return Measurement(
            value={key: round(value, 3) for key, value in values.items()},
            confidence=confidence,
            passed=not held,
        )

    return Element(name=name, detector=_DETECTOR, version=_VERSION, measure=measure)


OVERLAYS: Final = (MAP_SEARCH, REGION_MAP, INVENTORY, ESC_MENU)


def game_layer() -> Layer[Scene]:
    """What the character can do now; reached from the client layer's `in_game`."""
    return Layer[Scene](
        name=GAME_LAYER,
        states=(
            State(
                name=OPERABLE,
                elements=(
                    present(NAME_PLATE),
                    none_present("no_overlay", OVERLAYS),
                    none_present("no_gather_bar", (GATHER_RAIL,)),
                    none_present("no_target_frame", (TARGET_PLATE,)),
                ),
            ),
            # A target frame wins over the bar and the panels: being attacked while gathering
            # or with a panel open must read as `engaged`, not as two states (unknown).
            State(
                name=GATHERING,
                elements=(present(GATHER_RAIL), none_present("no_target_frame", (TARGET_PLATE,))),
            ),
            State(
                name=OCCLUDED,
                elements=(
                    any_present("overlay", OVERLAYS),
                    none_present("no_target_frame", (TARGET_PLATE,)),
                ),
            ),
            State(name=ENGAGED, elements=(present(TARGET_PLATE),)),
        ),
    )


def client_layer() -> Layer[Scene]:
    """Which big screen the client shows; reached from the window layer's `visible`."""
    return Layer[Scene](
        name=CLIENT_LAYER,
        states=(
            State(name=LOGIN, elements=(present(LOGIN_BANNER),)),
            State(name=CHARACTER_SELECT, elements=(present(CHARACTER_BANNER),)),
            State(name=LOADING, elements=(present(LETTERBOX), present(PICTURE_SHOWN))),
            State(
                name=IN_GAME,
                elements=(any_present("hud_or_map", (NAME_PLATE, MAP_SEARCH, REGION_MAP)),),
                below=game_layer(),
            ),
        ),
    )
