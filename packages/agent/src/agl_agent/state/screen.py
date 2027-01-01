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
icon (#69), the target plate's edge (#126) and the combat glow (#134) on `state_obs_tune_v5`, the
Esc menu's arrow (#169), the world map's globe and the inventory's title (#70) on
`state_obs_tune_v6`, and the left panel's close button (#253) on three pictures of 2027-01-01. The
button column, the cast bar's icon, the target plate's edge, the Esc menu's arrow, the globe, the
title and the close button are compared with a reference picture (ADR 0012, decision 1, revised
2026-12-22).

Confidence says how sure an element is of its own verdict: 0.5 at the threshold, rising to 1.0 at
the value seen when the thing is clearly there (or clearly not there).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_agent.state.feature import ClientRect, Feature, Gate, Read
from agl_agent.state.scene import Scene
from agl_agent.state.tree import Element, Layer, Measurement, State
from agl_io.capture import Frame, Pixels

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
"""A panel or menu covers part of the picture: a map (M or N), the inventory, a panel on
the left or the Esc menu."""
ENGAGED: Final = "engaged"
"""A target frame is shown next to the portrait, or the portrait glows because the player is in a
fight (#134). Either way the decision layer must not carry on gathering (Issue #45, observation
2); the combat layer below says which of the two it is."""

COMBAT_LAYER: Final = "combat"
SELECTED: Final = "selected"
"""A creature is selected and nobody has struck: a target frame without the glow (#134)."""
FIGHTING: Final = "fighting"
"""The portrait glows: the player is in a fight, with a target frame or without one (#134)."""

CALIBRATED_SIZE: Final = (1920, 1080)
"""The client size the rectangles were measured on; other sizes are not judged."""

_DETECTOR: Final = "ui_colour"
_VERSION: Final = "1"


@dataclass(frozen=True, slots=True)
class Hsv:
    """An OpenCV HSV range (hue 0-179, saturation and value 0-255); hue wraps if lo > hi."""

    hue: tuple[int, int]
    saturation: tuple[int, int]
    value: tuple[int, int]


type Mask = NDArray[np.bool_]


def _mask(part: Pixels, colour: Hsv) -> Mask:
    hsv = cv2.cvtColor(np.ascontiguousarray(part[..., :3]), cv2.COLOR_BGR2HSV)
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


def _share(colour: Hsv) -> Read:
    """Share of the pixels in the colour range; with several rectangles, the smallest share."""
    return lambda parts: min(float(_mask(part, colour).mean()) for part in parts)


def _column_share(colour: Hsv) -> Read:
    """Share of the columns with at least one pixel in the colour range."""
    return lambda parts: min(float(_mask(part, colour).any(axis=0).mean()) for part in parts)


def _mean_value(parts: tuple[Pixels, ...]) -> float:
    """The mean HSV value (the brightest channel) of the only rectangle, 0 to 1."""
    (part,) = parts
    return float(part[..., :3].max(axis=2).mean()) / 255.0


_BEIGE = Hsv(hue=(8, 25), saturation=(25, 110), value=(170, 255))
_BANNER_RED = Hsv(hue=(2, 11), saturation=(240, 255), value=(30, 150))
"""The paint of the login and character banners: always BGR (0, 11, 46), with no blue at all. Red
rock dimmed by the reconnect overlay has some (18, 30, 68), and once passed for a banner under a
wider range (Issue #220)."""
_RAIL = Hsv(hue=(0, 179), saturation=(0, 70), value=(185, 255))
_BLACK = Hsv(hue=(0, 179), saturation=(0, 255), value=(0, 10))


def _load_reference(name: str, rect: ClientRect) -> NDArray[np.uint8]:
    """A grey reference picture of the size of `rect`, shipped next to this module."""
    file = Path(__file__).with_name(name)
    picture = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
    if picture is None:
        raise FileNotFoundError(f"a reference picture is missing: {file}")
    if picture.shape != (rect.height, rect.width):
        raise ValueError(f"{name} is {picture.shape}, not the size of its rectangle")
    return np.asarray(picture, dtype=np.uint8)


def _likeness(reference: NDArray[np.uint8]) -> Read:
    """How alike the only rectangle is to the reference picture in grey (normalised correlation,
    -1 to 1); compared in place, never searched for."""

    def read(parts: tuple[Pixels, ...]) -> float:
        (part,) = parts
        grey = cv2.cvtColor(np.ascontiguousarray(part[..., :3]), cv2.COLOR_BGR2GRAY)
        return float(cv2.matchTemplate(grey, reference, cv2.TM_CCOEFF_NORMED)[0, 0])

    return read


def _likeness_near(reference: NDArray[np.uint8]) -> Read:
    """How alike the best place in the only rectangle, which is larger than the reference, is."""

    def read(parts: tuple[Pixels, ...]) -> float:
        (part,) = parts
        grey = cv2.cvtColor(np.ascontiguousarray(part[..., :3]), cv2.COLOR_BGR2GRAY)
        return cv2.minMaxLoc(cv2.matchTemplate(grey, reference, cv2.TM_CCOEFF_NORMED))[1]

    return read


_BUTTONS_RECT: Final = ClientRect(1860, 488, 58, 160)
_BUTTONS: Final = _load_reference("region_map_buttons.png", _BUTTONS_RECT)
"""The column of three round buttons right of the zone map, in grey, cut at `_BUTTONS_RECT` from
the lossless frame `recordings/i60/t17-01` 0301 (Prospector's Hope, 2026-12-22; #60, decision 5)."""


_GATHER_ICON_RECT: Final = ClientRect(822, 822, 50, 42)
_TIN_ICON: Final = _load_reference("gather_icon_tin.png", _GATHER_ICON_RECT)
"""The tin ore on the icon left of the cast bar, in grey, cut at `_GATHER_ICON_RECT` from the
lossless frame `recordings/i60/s14-04` 0065 (tier III tin, 2026-12-21; #69, decision 1).

The rectangle is the lower right of the icon's square tile: the tier badge in its top left corner
and the tile's border are left out, because a mount's horse sits in the same border."""


_ESC_ARROW_RECT: Final = ClientRect(1880, 43, 28, 16)
_ESC_ARROW: Final = _load_reference("esc_menu_arrow.png", _ESC_ARROW_RECT)
"""The arrow under the gear button and the Esc menu's top edge behind it, in grey, cut at
`_ESC_ARROW_RECT` from the lossless frame `recordings/i60/v4-01` 2247 (2026-12-22; #169)."""
_ESC_SUPPORT_RECT: Final = ClientRect(1737, 106, 55, 14)
_ESC_SUPPORT: Final = _load_reference("esc_menu_support.png", _ESC_SUPPORT_RECT)
"""The menu's third line, "contact support", in grey, from the same frame."""
_ESC_QUIT_RECT: Final = ClientRect(1737, 156, 55, 15)
_ESC_QUIT: Final = _load_reference("esc_menu_quit.png", _ESC_QUIT_RECT)
"""The menu's last line, "quit the game", in grey, from the same frame."""


_GLOBE_RECT: Final = ClientRect(24, 24, 54, 42)
_GLOBE: Final = _load_reference("world_map_globe.png", _GLOBE_RECT)
"""The middle of the globe at the top left of the world map, in grey, cut at `_GLOBE_RECT` from
`state_obs_tune_v6` frame `20261219-230115-f0-i46-s3-a-occluded-map-01` (#70). The ring and the
ribbon round it are left out: the map shows through between them."""
_TITLE_RECT: Final = ClientRect(1632, 110, 54, 32)
_TITLE: Final = _load_reference("inventory_title.png", _TITLE_RECT)
"""The inventory's title, the two characters of "背包", in grey, cut at `_TITLE_RECT` from
`state_obs_tune_v6` frame `20261219-001019-f39984-i45-s1-a-occluded-inventory-01` (#70). The picture
left of it is the character's own and the number right of it changes."""
_TITLE_REACH: Final = 30
"""How far from its place the title is looked for: see `INVENTORY`."""


_CLOSE_RECT: Final = ClientRect(359, 18, 28, 28)
_CLOSE: Final = _load_reference("left_panel_close.png", _CLOSE_RECT)
"""The round close button at the top right of a panel on the left, in grey, cut at `_CLOSE_RECT`
from `screenshots/20270101-174338-f8023-i246-loadouts.png` (#253)."""


LEFT_PANEL: Final = Feature(
    "left_panel", (ClientRect(329, 0, 88, 76),), _likeness_near(_CLOSE), 0.75, 0.56, 1.0
)
"""A panel on the left, which covers the player's and the target's frames, told by its close button.

Seen with the loadouts (key L) only, on three pictures of one run of 2027-01-01, all 1.00. Their
parchment read 0.96 as the player's name plate. Without the panel the 903 frames of
`state_obs_tune_v6` and 859 of recordings and runs read at most 0.56. The button and not the title
is looked for, because other panels of this width probably have it at the same place; that has not
been seen. It is looked for a little round its place, as the inventory overshoots when it opens;
the opening of this one has not been seen."""
NAME_PLATE: Final = Feature(
    "hud_name_plate",
    (ClientRect(92, 22, 96, 16),),
    _share(_BEIGE),
    0.5,
    0.12,
    0.83,
    gate=Gate(LEFT_PANEL, holds=False),
)
"""The beige name plate next to the portrait (top left): the in-game HUD is up.

Not read under a panel on the left, whose parchment has the same colour (#253)."""
WORLD_MAP: Final = Feature("world_map_globe", (_GLOBE_RECT,), _likeness(_GLOBE), 0.6, 0.04, 1.0)
"""The full-screen world map (key M), told by the globe at its top left.

Up to tree version 12 this was the share of beige in the map's search box. On `state_obs_tune_v6`
the 36 world map frames read at least 0.925 and the other 867 at most 0.04 (#70)."""
REGION_MAP: Final = Feature(
    "region_map_buttons",
    (_BUTTONS_RECT,),
    _likeness(_BUTTONS),
    0.6,
    0.22,
    1.0,
    gate=Gate(NAME_PLATE, holds=False),
)
"""The zone map (key N), which dims the scene and the name plate and can be dragged and zoomed
(it keeps its place until the next login), told by the fixed button column on its right (#60,
decision 5). On `state_obs_tune_v3` the 35 zone map frames (three zones) read 1.00 and every
other frame at most 0.22 once frames with the name plate up are ruled out; three frames right
after the map closed read 0.93-0.97 with the plate up. The compass letters used in tree versions
4 and 5 moved with the map.

The column is drawn on an opaque panel at a fixed place, whatever the map's drag and zoom. It
lingers for a frame or two after the map closes, when the name plate is back already; while the
map is open the name plate is dimmed, so the gate rules those frames out."""
INVENTORY: Final = Feature(
    "inventory_panel",
    (
        ClientRect(
            _TITLE_RECT.x - _TITLE_REACH,
            _TITLE_RECT.y - _TITLE_REACH,
            _TITLE_RECT.width + 2 * _TITLE_REACH,
            _TITLE_RECT.height + 2 * _TITLE_REACH,
        ),
    ),
    _likeness_near(_TITLE),
    0.65,
    0.48,
    1.0,
)
"""The inventory (right side), told by its title.

Up to tree version 12 this was the share of parchment in the panel's right margin, which sunlit sand
has too: on 2027-01-01 it read 0.60 and 0.65 with no panel up (workbench runs `20270101-122707-59df`
frame 17047 and `20270101-134910-cfa6` frame 12683), and the agent handed back both times (#70).

The title is looked for a little round its place, because the panel overshoots when it opens: for a
moment it is some 3 % larger and the title 15 px left of and 23 px above its place
(`recordings/i142/s27-01` frame 200, 0.81). On `state_obs_tune_v6` the 30 inventory frames read 1.00
and the other 873 at most 0.48; the two frames of sand above at most 0.35. The panel is missed in
the first moment of opening, when it is still small, and while it closes, empty and shrinking: 3
frames of 267 at 4 frames a second (`recordings/i60`). Where it stands beside a bank or a chest has
not been seen."""


def _esc_menu(parts: tuple[Pixels, ...]) -> float:
    """How alike the arrow is, or the less alike of the two lines of text if that is more."""
    arrow, support, last = parts
    lines = min(_likeness(_ESC_SUPPORT)((support,)), _likeness(_ESC_QUIT)((last,)))
    return max(_likeness(_ESC_ARROW)((arrow,)), lines)


ESC_MENU: Final = Feature(
    "esc_menu_box",
    (_ESC_ARROW_RECT, _ESC_SUPPORT_RECT, _ESC_QUIT_RECT),
    _esc_menu,
    0.7,
    0.28,
    1.0,
)
"""The drop-down of the Esc menu (top right), told by the arrow that ties it to the gear button or
by two of its lines of text.

Up to tree version 10 this was the share of dark grey in the menu's box, which anything dark has:
on 2026-12-25 a shaded purple rock read 0.61-0.67 (`recordings/i142/s27-06` files 432-510, workbench
run `20261225-233301-bb46` frame 76640), and a dimmed scene 0.96, more than the menu itself (#169).

The menu is opaque, and the pointer changes only the line it is on. While it opens, the menu grows
out of the gear for a moment: its lines of text are elsewhere then, the arrow is not. A missed menu
is worse than a false one, because "log out" and "quit" lie under a click, so either evidence is
enough: the lines still tell the menu if something covers the arrow (not seen so far). The 31 menu
frames of `state_obs_tune_v6` and three frames of the menu opening read at least 0.99; its other
frames, `s27-06` and samples of `recordings/i46` and `i60` at most 0.29. Slid over the scenery near
the corner the arrow reached 0.69."""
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


def _target_plate(parts: tuple[Pixels, ...]) -> float:
    """The beige share of the target plate's rectangle, or 0 without the plate's lower edge: sunlit
    sand has the plate's colour but not its shape (#126)."""
    plate, edge = parts
    if _likeness(_TARGET_EDGE)((edge,)) < _TARGET_EDGE_LIKENESS:
        return 0.0
    return _share(_BEIGE)((plate,))


TARGET_PLATE: Final = Feature(
    "target_name_plate",
    (_TARGET_RECT, _TARGET_EDGE_RECT),
    _target_plate,
    0.5,
    0.06,
    0.85,
    gate=Gate(NAME_PLATE, holds=True),
)
"""The beige name plate of a target frame, right of the player's portrait.

Only read while the player's name plate is up (tree version 7, #60): on 2026-12-22 a zone map
zoomed in and dragged laid its light paper over the rectangle (0.57, workbench run
`20261222-204429-9eaa` frame 74879), which read as `engaged` and made the #65 guard take the
lease. The inventory and the Esc menu leave the name plate up, so a target is still seen there.

Only read where the plate's lower edge is, too (tree version 9, #126): on 2026-12-24 sunlit sand
in Prospector's Hope read 0.41-0.51 with no target (`recordings/i106/s22-01`, workbench run
`20261224-205927-54f7` frame 285408), and the guard took the lease."""
PORTRAIT_CENTRE: Final = (45, 44)
"""The middle of the player's portrait, in client pixels."""
_GLOW_RECT: Final = ClientRect(10, 9, 71, 71)
_GLOW_RADII: Final = (25, 31)
"""The ring between the picture and the portrait's metal rim, where the glow is brightest."""
_RIM_RADII: Final = (32, 35)
"""The metal rim, which no glow or hit colours."""
_RIM_ORANGE: Final = 0.2
"""With this much orange on the rim there is no portrait: the scene shows through."""


def _ring(rect: ClientRect, centre: tuple[int, int], radii: tuple[int, int]) -> Mask:
    """The rectangle's pixels at a distance from `centre` in [radii[0], radii[1])."""
    y, x = np.ogrid[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width]
    distance = np.hypot(x - centre[0], y - centre[1])
    return np.asarray((distance >= radii[0]) & (distance < radii[1]), dtype=np.bool_)


_GLOW_RING: Final = _ring(_GLOW_RECT, PORTRAIT_CENTRE, _GLOW_RADII)
_RIM: Final = _ring(_GLOW_RECT, PORTRAIT_CENTRE, _RIM_RADII)
_GLOW_ORANGE: Final = Hsv(hue=(5, 22), saturation=(131, 255), value=(171, 255))


def _glow_share(parts: tuple[Pixels, ...]) -> float:
    """The orange share of the ring round the player's portrait; 0 when its metal rim is orange too,
    because then the portrait is not drawn yet and the ring shows sand."""
    (part,) = parts
    orange = _mask(part, _GLOW_ORANGE)
    if float(orange[_RIM].mean()) >= _RIM_ORANGE:
        return 0.0
    return float(orange[_GLOW_RING].mean())


COMBAT_GLOW: Final = Feature(
    "combat_glow",
    (_GLOW_RECT,),
    _glow_share,
    0.3,
    0.0,
    0.45,
    gate=Gate(NAME_PLATE, holds=True),
)
"""The orange glow round the player's portrait while the player is in a fight (#134).

It pulses about every 2.2 s, spreading inwards as it brightens, and never reads below 0.45 while it
is up: on `state_obs_tune_v5` the 38 frames of a fight read 0.45-0.61 and every other frame with
the name plate up 0.00, and so did every fourth frame of all recordings so far (4907 with the name
plate up, 214 of them in a fight): nothing in between. A hit, which turns the whole portrait red,
leaves it at 0.45 or more (`recordings/i106/s24-22` frames 136-195). Seen with one avatar and one
rim only: orange at the edge of the picture could read as a glow, a golden rim could hide one
(#142).

Only read while the player's name plate is up: without the HUD the rectangle shows the scene, and
sand is orange too. After a loading screen the name plate and the bars come a moment before the
portrait (`recordings/i60/s14-04` frames 433 and 493), and sand read 0.85 and 0.48 there. The rim
tells: it reads 0.00 on all 2911 other frames looked at, 0.74 and 0.47 on those two."""
GATHER_RAIL: Final = Feature(
    "gather_bar_rail",
    (ClientRect(885, 829, 190, 4),),
    _column_share(_RAIL),
    0.6,
    0.07,
    1.0,
)
"""The bright top edge of the cast bar's rail (bottom centre), filled or not. Gathering, summoning
a mount, standing up after a respawn and casting a spell all use this bar; only its icon tells
them apart (#69)."""
GATHER_ICON: Final = Feature(
    "gather_icon", (_GATHER_ICON_RECT,), _likeness(_TIN_ICON), 0.7, 0.21, 1.0
)
"""The cast bar's icon is a gathering icon (#69, decision 1): a list of known icons, so a bar
never seen before reads as `channeling`, not as gathering. Over the 605 frames with the rail up
in `recordings/i60` (s11-01, s14-01 to s14-04, t17-01), the 412 of tin gathering (tiers II and
III) read 0.985 to 1.0 and the other 193 at most 0.21: wood and stone gathering, mount summons,
standing up, spells. `state_obs_tune_v5` adds 17 of the others to its 49 gathering frames.

Only tin is known so far. The rest of the tile changes with the tier (tier II is brown, III
green) but the ore does not: tier II tin reads 0.985 against the tier III reference."""
LOGIN_BANNER: Final = Feature(
    "login_banner", (ClientRect(790, 330, 340, 80),), _share(_BANNER_RED), 0.6, 0.02, 1.0
)
"""The deep red of the login banner in the centre, between the logo and the form."""
CHARACTER_BANNER: Final = Feature(
    "character_banner", (ClientRect(40, 470, 320, 380),), _share(_BANNER_RED), 0.9, 0.2, 1.0
)
"""The deep red of the character banner on the left, below the character cards.

The banner is painted flat: the share is 1.000 on all 704 character select frames in
`recordings/i46` and `recordings/i60` (11 visits, 9 sessions). Under the wider red used until #220
a zone map over dimmed reddish ground reached 0.76 (#60, decision 4) and dimmed rock behind the
reconnect overlay 0.955, above the threshold. With `_BANNER_RED` the first reads 0.003 at most and
the second 0; the login and character frames of `state_obs_tune_v6` still read 1.
"""
LETTERBOX: Final = Feature(
    "loading_letterbox",
    (ClientRect(0, 0, 1920, 120), ClientRect(0, 970, 700, 110)),
    _share(_BLACK),
    0.95,
    0.0,
    1.0,
)
"""The black bars above and below the zone artwork of the loading screen: the smaller black share
of the two. The bottom bar is measured left of the zone banner, which sits in its middle."""
PICTURE_SHOWN: Final = Feature(
    "loading_artwork_shown", (ClientRect(0, 300, 1920, 500),), _mean_value, 0.08, 0.02, 0.19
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
        features=(feature,),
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
        features=features,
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
        features=features,
    )


def _thresholds(features: tuple[Feature, ...]) -> str:
    """The features' thresholds for people to read, e.g. "world_map_globe >= 0.6, ..."."""
    return ", ".join(f"{feature.name} >= {feature.threshold}" for feature in features)


OVERLAYS: Final = (WORLD_MAP, REGION_MAP, INVENTORY, LEFT_PANEL, ESC_MENU)
ENGAGEMENT: Final = (TARGET_PLATE, COMBAT_GLOW)
"""Either one means `engaged`: on 2026-12-20 a target frame was missing for a moment in the middle
of a fight (`recordings/i60/s11-01` frame 2510), and the guard saw nothing (#134)."""


def combat_layer() -> Layer[Scene]:
    """Whether it has come to a fight; reached from the game layer's `engaged`."""
    return Layer[Scene](
        name=COMBAT_LAYER,
        states=(
            State(name=SELECTED, elements=(none_present("no_combat_glow", (COMBAT_GLOW,)),)),
            State(name=FIGHTING, elements=(present(COMBAT_GLOW),)),
        ),
    )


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
                    none_present("not_engaged", ENGAGEMENT),
                ),
            ),
            # A target frame or the combat glow wins over the bar and the panels: being attacked
            # while gathering or with a panel open must read as `engaged`, not as two states
            # (unknown).
            State(
                name=GATHERING,
                elements=(
                    present(GATHER_RAIL),
                    present(GATHER_ICON),
                    none_present("not_engaged", ENGAGEMENT),
                ),
            ),
            State(
                name=CHANNELING,
                elements=(
                    present(GATHER_RAIL),
                    none_present("no_gather_icon", (GATHER_ICON,)),
                    none_present("not_engaged", ENGAGEMENT),
                ),
            ),
            State(
                name=OCCLUDED,
                elements=(
                    any_present("overlay", OVERLAYS),
                    none_present("not_engaged", ENGAGEMENT),
                ),
            ),
            State(
                name=ENGAGED,
                elements=(any_present("target_frame_or_glow", ENGAGEMENT),),
                below=combat_layer(),
            ),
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
                elements=(
                    any_present("hud_or_map", (NAME_PLATE, WORLD_MAP, REGION_MAP, LEFT_PANEL)),
                ),
                below=game_layer(),
            ),
        ),
    )
