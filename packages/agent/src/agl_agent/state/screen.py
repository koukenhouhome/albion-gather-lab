"""The layers that judge the picture: client and in game (ADR 0012, decision 1; Issue #45).

Every element looks at a fixed rectangle of the game's own interface (`client_px`, calibrated on
a 1920x1080 client area) and measures the share of its pixels that fall in an HSV colour range.
The interface is drawn over the scene, so day and night lighting do not change it. Where a piece
of interface is not up, though, its rectangle shows the scene, and sunlit sand has the colour of
a name plate (#126). The rectangles, ranges and thresholds come
from the field observations of 2026-12-19 and were tuned on the `state_obs_tune_v1` dataset only
(`docs/trials/2026-12-19-field-observation-1.md` and `-2.md`); the holdout set is for #46. The
character banner's threshold and the zone map's button column (#60) were tuned on
`state_obs_tune_v3` and `state_obs_tune_v4`, which add the #46 and #60 frames, and the cast bar's
icon (#69) and the target plate's edge (#126) on `state_obs_tune_v5`. The button column, the cast
bar's icon and the target plate's edge compare a fixed rectangle with a reference picture (ADR
0012, decision 1, revised 2026-12-22).

Confidence says how sure an element is of its own verdict: 0.5 at the threshold, rising to 1.0 at
the value seen when the thing is clearly there (or clearly not there).
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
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
CHANNELING: Final = "channeling"
"""The cast bar is up but its icon is not a gathering one: summoning a mount, standing up after a
respawn, casting a spell or any bar not seen yet (#69, decision 2). The character is busy; input
would break the bar off."""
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


def _mean_value(rect: ClientRect) -> Callable[[Frame], float]:
    def measure(frame: Frame) -> float:
        part = frame.pixels[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width, :3]
        return float(part.max(axis=2).mean()) / 255.0

    return measure


def _share(rect: ClientRect, colour: Hsv) -> Callable[[Frame], float]:
    return lambda frame: share(frame, rect, colour)


def _load_reference(name: str, rect: ClientRect) -> NDArray[np.uint8]:
    """A grey reference picture cut at `rect`, shipped next to this module."""
    file = Path(__file__).with_name(name)
    picture = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
    if picture is None:
        raise FileNotFoundError(f"a reference picture is missing: {file}")
    if picture.shape != (rect.height, rect.width):
        raise ValueError(f"{name} is {picture.shape}, not the size of its rectangle")
    return np.asarray(picture, dtype=np.uint8)


def _likeness(frame: Frame, rect: ClientRect, reference: NDArray[np.uint8]) -> float:
    """How alike the rectangle is to the reference picture in grey (normalised correlation, -1 to
    1); compared in place, never searched for."""
    part = np.ascontiguousarray(
        frame.pixels[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width, :3]
    )
    grey = cv2.cvtColor(part, cv2.COLOR_BGR2GRAY)
    return float(cv2.matchTemplate(grey, reference, cv2.TM_CCOEFF_NORMED)[0, 0])


_BUTTONS_RECT: Final = ClientRect(1860, 488, 58, 160)
_BUTTONS: Final = _load_reference("region_map_buttons.png", _BUTTONS_RECT)
"""The column of three round buttons right of the zone map, in grey, cut at `_BUTTONS_RECT` from
the lossless frame `recordings/i60/t17-01` 0301 (Prospector's Hope, 2026-12-22; #60, decision 5)."""


def _zone_map_buttons(frame: Frame) -> float:
    """How alike the buttons rectangle is to the zone map's button column, or 0 while the name
    plate is up.

    The column is drawn on an opaque panel at a fixed place, whatever the map's drag and zoom. It
    lingers for a frame or two after the map closes, when the name plate is back already; while
    the map is open the name plate is dimmed, so the plate rules those frames out."""
    if NAME_PLATE.holds(NAME_PLATE.measure(frame)):
        return 0.0
    return _likeness(frame, _BUTTONS_RECT, _BUTTONS)


_GATHER_ICON_RECT: Final = ClientRect(822, 822, 50, 42)
_TIN_ICON: Final = _load_reference("gather_icon_tin.png", _GATHER_ICON_RECT)
"""The tin ore on the icon left of the cast bar, in grey, cut at `_GATHER_ICON_RECT` from the
lossless frame `recordings/i60/s14-04` 0065 (tier III tin, 2026-12-21; #69, decision 1).

The rectangle is the lower right of the icon's square tile: the tier badge in its top left corner
and the tile's border are left out, because a mount's horse sits in the same border."""


def _gather_icon(frame: Frame) -> float:
    """How alike the cast bar's icon is to a known gathering icon (only tin so far, #69).

    The rest of the tile changes with the tier (tier II is brown, III green) but the ore does
    not: tier II tin reads 0.985 against the tier III reference."""
    return _likeness(frame, _GATHER_ICON_RECT, _TIN_ICON)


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
REGION_MAP: Final = Feature("region_map_buttons", _zone_map_buttons, 0.6, 0.22, 1.0)
"""The zone map (key N), which dims the scene and the name plate and can be dragged and zoomed
(it keeps its place until the next login), told by the fixed button column on its right (#60,
decision 5). On `state_obs_tune_v3` the 35 zone map frames (three zones) read 1.00 and every
other frame at most 0.22 once frames with the name plate up are ruled out; three frames right
after the map closed read 0.93-0.97 with the plate up. The compass letters used in tree versions
4 and 5 moved with the map."""
INVENTORY: Final = Feature(
    "inventory_panel", _share(ClientRect(1858, 190, 30, 180), _PARCHMENT), 0.6, 0.11, 1.0
)
"""The parchment margin right of the inventory panel's equipment slots (right side): items never
cover it, so a full bag is still seen (the empty-slot area fills up as ore is gathered)."""
ESC_MENU: Final = Feature(
    "esc_menu_box", _share(ClientRect(1728, 50, 175, 125), _MENU_GREY), 0.6, 0.23, 0.9
)
"""The dark grey drop-down of the Esc menu (top right)."""
_TARGET_RECT: Final = ClientRect(340, 22, 100, 16)
_TARGET_EDGE_RECT: Final = ClientRect(334, 38, 120, 8)
_TARGET_EDGE: Final = _load_reference("target_plate_edge.png", _TARGET_EDGE_RECT)
"""The target plate's lower edge and the dark top edge of the health bar under it, in grey, cut at
`_TARGET_EDGE_RECT` from the lossless frame `recordings/i60/s14-01` 0161 (2026-12-21; #126).

The strip lies below the name and above the health bar's fill, so neither the length of the name
nor the health changes it."""
_TARGET_EDGE_LIKENESS: Final = 0.7
"""How alike the edge must be. On `state_obs_tune_v5` the 54 target frames read at least 0.99 and
the other in-game frames at most 0.30; the sunlit sand in `recordings/i106/s22-01` reads at most
0.14. Slid over the scenery of 58 of those frames, the strip reached 0.69 at worst where the
colour matched too. A missed target is worse than a false one, so the threshold is not higher."""


def _target_plate(frame: Frame) -> float:
    """The beige share of the target plate's rectangle, or 0 while the plate cannot be there.

    It cannot be there while the player's name plate is not up (a map dims or hides the HUD, and
    a zoomed-in zone map's paper can fill the rectangle), nor without the plate's lower edge
    (sunlit sand has the plate's colour but not its shape, #126)."""
    if not NAME_PLATE.holds(NAME_PLATE.measure(frame)):
        return 0.0
    if _likeness(frame, _TARGET_EDGE_RECT, _TARGET_EDGE) < _TARGET_EDGE_LIKENESS:
        return 0.0
    return share(frame, _TARGET_RECT, _BEIGE)


TARGET_PLATE: Final = Feature("target_name_plate", _target_plate, 0.5, 0.06, 0.85)
"""The beige name plate of a target frame, right of the player's portrait.

Only read while the player's name plate is up (tree version 7, #60): on 2026-12-22 a zone map
zoomed in and dragged laid its light paper over the rectangle (0.57, workbench run
`20261222-204429-9eaa` frame 74879), which read as `engaged` and made the #65 guard take the
lease. The inventory and the Esc menu leave the name plate up, so a target is still seen there.

Only read where the plate's lower edge is, too (tree version 9, #126): on 2026-12-24 sunlit sand
in Prospector's Hope read 0.41-0.51 with no target (`recordings/i106/s22-01`, workbench run
`20261224-205927-54f7` frame 285408), and the guard took the lease."""
GATHER_RAIL: Final = Feature(
    "gather_bar_rail",
    lambda f: column_share(f, ClientRect(885, 829, 190, 4), _RAIL),
    0.6,
    0.07,
    1.0,
)
"""The bright top edge of the cast bar's rail (bottom centre), filled or not. Gathering, summoning
a mount, standing up after a respawn and casting a spell all use this bar; only its icon tells
them apart (#69)."""
GATHER_ICON: Final = Feature("gather_icon", _gather_icon, 0.7, 0.21, 1.0)
"""The cast bar's icon is a gathering icon (#69, decision 1): a list of known icons, so a bar
never seen before reads as `channeling`, not as gathering. Over the 605 frames with the rail up
in `recordings/i60` (s11-01, s14-01 to s14-04, t17-01), the 412 of tin gathering (tiers II and
III) read 0.985 to 1.0 and the other 193 at most 0.21: wood and stone gathering, mount summons,
standing up, spells. `state_obs_tune_v5` adds 17 of the others to its 49 gathering frames."""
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

    return Element(
        name=feature.name,
        detector=_DETECTOR,
        version=_VERSION,
        measure=measure,
        threshold=f">= {feature.threshold}",
    )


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

    return Element(
        name=name,
        detector=_DETECTOR,
        version=_VERSION,
        measure=measure,
        threshold=f"any of {_thresholds(features)}",
    )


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

    return Element(
        name=name,
        detector=_DETECTOR,
        version=_VERSION,
        measure=measure,
        threshold=f"none of {_thresholds(features)}",
    )


def _thresholds(features: tuple[Feature, ...]) -> str:
    """The features' thresholds for people to read, e.g. "map_search_box >= 0.5, ..."."""
    return ", ".join(f"{feature.name} >= {feature.threshold}" for feature in features)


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
                elements=(
                    present(GATHER_RAIL),
                    present(GATHER_ICON),
                    none_present("no_target_frame", (TARGET_PLATE,)),
                ),
            ),
            State(
                name=CHANNELING,
                elements=(
                    present(GATHER_RAIL),
                    none_present("no_gather_icon", (GATHER_ICON,)),
                    none_present("no_target_frame", (TARGET_PLATE,)),
                ),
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
