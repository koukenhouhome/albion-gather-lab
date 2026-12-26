"""What stands higher than the ground, from two frames with a walk between them (Issue #166).

The camera follows the character, so a walk moves the camera, and things nearer to the camera move
further in the picture (motion parallax). In ground pixels (`camera`) all flat ground moves by the
walk; something standing `h` high moves by more, in the *same direction*. So for each pixel

- the part of its motion along the walk, over the length of the walk, less 1, is its height as a
  share of the camera's own height (`height`); 0 is the ground;
- the part across the walk should be zero. Where it is not, the match is wrong or the thing moved
  by itself (a mob, another player), and the pixel says nothing.

A mob that walks exactly along the character's own way still looks high or low.

On a slope the character, and the camera with it, also rises or sinks between the frames (Issue
#190). The ground then does not only shift but grows or shrinks about the point below the camera: a
ground pixel at `g` moves by `shift + growth * g`. Something standing on it still moves in the
direction of the ground at its own pixel, only further, so its height is measured as before, against
the motion of the ground there. This is tried only when the walk alone does not explain the ground,
so nothing changes on level ground.

Steps: shrink both frames three times, match them with dense optical flow (OpenCV DIS) both ways,
drop the pixels where the two ways disagree, find the walk most pixels agree on, and measure the
rest against it. Nothing here guesses: too short a walk, too few matches or too little ground is an
`Unusable` with the reason.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_agent.terrain.camera import CHARACTER, TILT_X, TILT_Y, nearness, to_client, to_ground

FRAME_SIZE: Final = (1920, 1080)
"""The client size the camera and the masked areas are calibrated for."""
SHRINK: Final = 3
WIDTH: Final = FRAME_SIZE[0] // SHRINK
HEIGHT: Final = FRAME_SIZE[1] // SHRINK

type Shape = tuple[tuple[int, int], ...]
"""Corners in client pixels: two are the opposite corners of a rectangle, more a polygon."""

HUD_SHAPES: Final[tuple[Shape, ...]] = (
    ((60, 12), (222, 78)),  # name, health and energy
    ((1465, 6), (1712, 56)),  # buttons, top right
    ((1732, 4), (1866, 54)),
    ((1504, 66), (1884, 98)),  # quests: the title, and the lines under it
    ((1528, 98), (1884, 200)),
    ((14, 828), (270, 850)),  # chat: the tabs and the box
    ((8, 850), (274, 1066)),
    ((1764, 816), (1914, 925), (1764, 1036), (1610, 925)),  # the minimap with its letters
    ((1626, 1034), (1902, 1068)),  # the line under it
)
HUD_CIRCLES: Final[tuple[tuple[int, int, int], ...]] = (
    (45, 45, 38),  # the portrait
    (211, 29, 20),
    (27, 117, 19),
    (1893, 27, 19),
    (1893, 88, 20),
    *((x, 1031, 33) for x in (641, 714, 786, 859, 932, 1004, 1077, 1150, 1222, 1295)),  # skills
    (1794, 816, 20),  # the minimap's buttons
    (1826, 840, 19),
    (1859, 861, 19),
    (1890, 883, 19),
    (1860, 991, 13),
    (1885, 991, 13),
)
"""(x, y, radius) in client pixels."""
HUD_MARGIN_PX: Final = 4
"""Added around every shape: the matching looks at patches, so what stands still in the picture
also spoils the pixels beside it."""
CHARACTER_AREA: Final = (880, 315, 1040, 560)
"""(x1, y1, x2, y2) in client pixels: the character with its name plate. Nothing is clicked there.
On a mount all of it is hidden, as before Issue #184: only one pair of frames shows how far a mount
reaches, and it is no smaller."""
NAME_PLATE: Final = (880, 316, 1040, 386)
ENERGY_BAR: Final = (921, 372, 935, 375)
"""The left end of the energy bar in the name plate on foot, inside its black frame."""
ENERGY_BLUE: Final = 60
"""How much more blue than red its pixels have."""
ON_FOOT: Final = ((948, 440), (86, 76))
"""What the character hides on foot, besides its name plate: an ellipse (middle, half its width and
height). It moves with the character; the rest of `CHARACTER_AREA` is ground that can be seen."""

MIN_WALK_PX: Final = 40.0
"""Shorter walks tell too little: a thing 3 % as high as the camera moves 1.2 px more."""
MAX_WALK_PX: Final = 260.0
"""Longer walks leave too little in both pictures and change its look too much to match."""
MAX_MISMATCH_PX: Final = 3.0
"""How far the match forth and back may end from where it began, in client pixels."""
MAX_ACROSS_PX: Final = 3.0
"""How far a pixel may move across the walk, in client pixels, and still be terrain."""
LOWEST: Final = -0.5
"""What moves less than half as far as the ground is not a hole but something that stays with the
character: its shadow or lamplight, a mount, a name plate (those would be near -1)."""
GROUND_PX: Final = 2.0
"""A pixel within this of the walk counts as ground when the walk is worked out."""
MIN_KNOWN: Final = 0.25
"""Of the pixels in `View.terrain`, how many must match for the pair to count."""
MIN_GROUND: Final = 0.2
"""Of the matched pixels, how many must agree on the walk."""
MAX_WALK_ERROR_PX: Final = 45.0
"""How far the walk found may be from the walk given: more is a false match, not a correction."""
MAX_GROWTH: Final = 0.12
"""How much the ground may grow or shrink between the frames when the character climbs. On the ramp
of `i188/s37-01` it was 0.065 at most."""
GROWTH_STEP: Final = 0.02
"""The growths tried first; at the edge of the picture half a step moves the ground 10 px, so the
best one is made exact afterwards."""
NEAR_GROUND_PX: Final = (24.0, 16.0, 10.0, 7.0, 7.0, 7.0)
"""Pixels this near to the motion found so far count in each round of making it exact."""

type Image = NDArray[np.uint8]
type Floats = NDArray[np.float32]
type Mask = NDArray[np.bool_]


class Reason(StrEnum):
    """Why two frames say nothing about the terrain."""

    FRAME_SIZE = "the frame is not 1920x1080"
    SHORT_WALK = "the character walked too little between the frames"
    LONG_WALK = "the character walked too far between the frames"
    FEW_MATCHES = "too few pixels could be matched between the frames"
    LITTLE_GROUND = "too few pixels agree on where the ground went"
    FIRST_FRAME = "the first frame: nothing to compare it with"
    LOST = "the picture's shift is unknown, so the map was cleared"
    NEW_ZONE = "the character is in another zone, so the map was cleared"
    WRONG_WALK = "the ground moved by something else than the walk given"


@dataclass(frozen=True, slots=True)
class Unusable:
    """The pair says nothing; every place stays unknown."""

    reason: Reason
    detail: str = ""

    def __str__(self) -> str:
        return f"{self.reason}{f' ({self.detail})' if self.detail else ''}"


@dataclass(frozen=True, slots=True)
class View:
    """What the terrain needs of a frame: the picture, shrunk three times (640x360)."""

    colours: Image
    """BGR."""
    grey: Image
    terrain: Mask = field(default_factory=lambda: TERRAIN)
    """False where the HUD or the character is: those pixels are never terrain."""


@dataclass(frozen=True, slots=True)
class Relief:
    """Heights at the later frame's pixels. Rows and columns are those of the shrunken frame:
    pixel (row, column) covers client pixels from (3 * column, 3 * row)."""

    height: Floats
    """Height above the ground as a share of the camera's height; only where `known`."""
    known: Mask
    walk: tuple[float, float]
    """The walk as the ground shows it, in world pixels: more exact than the one given. When the
    character climbed it is the one given, the shift of the picture: how much of the ground's shift
    is walk depends on where the camera stands, which is not calibrated, so a way up a slope is
    drawn a little to one side."""
    ground_share: float
    """Of the matched pixels, how many moved like the ground."""
    climb: float = 0.0
    """How far the character rose between the frames, as a share of the camera's height."""

    @property
    def walked_px(self) -> float:
        return math.hypot(*self.walk)


def shrink(pixels: NDArray[np.uint8], *, mounted: bool = False) -> View | Unusable:
    """The view of a whole client frame (BGRA or BGR pixels), the character on foot or `mounted`."""
    height, width = pixels.shape[:2]
    if (width, height) != FRAME_SIZE:
        return Unusable(Reason.FRAME_SIZE, f"{width}x{height}")
    small = cv2.resize(pixels, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    colours = np.asarray(np.ascontiguousarray(small[:, :, :3]), dtype=np.uint8)
    return View(colours, _grey(colours), terrain_in(pixels, mounted=mounted))


def terrain_in(pixels: NDArray[np.uint8], *, mounted: bool = False) -> Mask:
    """`View.terrain` of a whole client frame."""
    if mounted:
        return TERRAIN_MOUNTED
    return TERRAIN if name_plate_up(pixels) else TERRAIN_NO_PLATE


def name_plate_up(pixels: NDArray[np.uint8]) -> bool:
    """Whether the character on foot has its name plate: the game's settings can turn it off (Issue
    #188). Told by the blue of its energy bar; the left end, which goes last.

    Taking a plate for none does little harm: it stands still in the picture, so `measure` never
    takes it for terrain."""
    x1, y1, x2, y2 = ENERGY_BAR
    bar = pixels[y1:y2, x1:x2, :3].astype(np.int16)
    blue, red = bar[..., 0], bar[..., 2]
    return bool((blue - red > ENERGY_BLUE).mean() > 0.5)


def _grey(colours: Image) -> Image:
    return np.asarray(cv2.cvtColor(colours, cv2.COLOR_BGR2GRAY), dtype=np.uint8)


def _client_grid() -> NDArray[np.float64]:
    rows, columns = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64)
    return np.dstack([columns, rows]) * SHRINK + (SHRINK - 1) / 2


def _hud_mask() -> Mask:
    """True where the HUD leaves the picture free."""
    covered = np.zeros((HEIGHT * SHRINK, WIDTH * SHRINK), dtype=np.uint8)
    for shape in HUD_SHAPES:
        if len(shape) == 2:
            cv2.rectangle(covered, shape[0], shape[1], 1, cv2.FILLED)
        else:
            cv2.fillPoly(covered, [np.array(shape, dtype=np.int32)], 1)
    for x, y, radius in HUD_CIRCLES:
        cv2.circle(covered, (x, y), radius, 1, cv2.FILLED)
    side = 2 * HUD_MARGIN_PX + 1
    covered = cv2.dilate(covered, np.ones((side, side), dtype=np.uint8))
    return _uncovered(np.asarray(covered, dtype=np.uint8))


def _character_mask(*, mounted: bool, plate: bool = True) -> Mask:
    """True where the character leaves the picture free."""
    covered = np.zeros((HEIGHT * SHRINK, WIDTH * SHRINK), dtype=np.uint8)
    if mounted:
        x1, y1, x2, y2 = CHARACTER_AREA
        covered[y1:y2, x1:x2] = 1
    else:
        if plate:
            x1, y1, x2, y2 = NAME_PLATE
            covered[y1:y2, x1:x2] = 1
        cv2.ellipse(covered, ON_FOOT[0], ON_FOOT[1], 0, 0, 360, 1, cv2.FILLED)
    return _uncovered(covered)


def _uncovered(covered: Image) -> Mask:
    """Drawn at full size; a pixel of the view is free when nothing touches its nine."""
    blocks = covered.reshape(HEIGHT, SHRINK, WIDTH, SHRINK)
    return np.asarray(blocks.max(axis=(1, 3)) == 0, dtype=np.bool_)


CLIENT: Final = _client_grid()
"""The client pixel at the middle of each pixel of a view, shape (360, 640, 2)."""
GROUND: Final = to_ground(CLIENT).astype(np.float32)
"""The same places as ground offsets from the character."""
NEARNESS: Final = nearness(CLIENT).astype(np.float32)
_COLUMNS: Final = np.tile(np.arange(WIDTH, dtype=np.float32), (HEIGHT, 1))
_ROWS: Final = np.tile(np.arange(HEIGHT, dtype=np.float32)[:, None], (1, WIDTH))
NO_HUD: Final = _hud_mask()
"""False where the HUD is."""
TERRAIN: Final[Mask] = NO_HUD & _character_mask(mounted=False)
"""False where the HUD or the character on foot is: those pixels are never terrain."""
TERRAIN_NO_PLATE: Final[Mask] = NO_HUD & _character_mask(mounted=False, plate=False)
"""The same without its name plate."""
TERRAIN_MOUNTED: Final[Mask] = NO_HUD & _character_mask(mounted=True)
"""The same on a mount."""


def measure(earlier: View, later: View, walk: tuple[float, float]) -> Relief | Unusable:
    """The heights in the later frame, from the walk (world pixels) between the two.

    The walk may be a tenth off, as the sum of the picture's shifts is; it says where to look, and
    the ground itself then gives the exact one.
    """
    length = math.hypot(*walk)
    if length < MIN_WALK_PX:
        return Unusable(Reason.SHORT_WALK, f"{length:.0f} px")
    if length > MAX_WALK_PX:
        return Unusable(Reason.LONG_WALK, f"{length:.0f} px")

    moved_x, moved_y, known = _match(earlier, later, walk)
    terrain = later.terrain.sum()
    if known.sum() < MIN_KNOWN * terrain:
        return Unusable(Reason.FEW_MATCHES, f"{known.sum() / terrain:.0%}")

    moved = np.column_stack((moved_x[known], moved_y[known]))
    found, share = _walk_of_the_ground(moved, NEARNESS[known], walk)
    growth = 0.0
    if share < MIN_GROUND:
        found, growth, share = _climb_of_the_ground(moved, GROUND[known], NEARNESS[known], walk)
    if share < MIN_GROUND:
        return Unusable(Reason.LITTLE_GROUND, f"{share:.0%}")
    if math.dist(found, walk) > MAX_WALK_ERROR_PX:
        return Unusable(Reason.WRONG_WALK, f"{math.dist(found, walk):.0f} px apart")

    length = math.hypot(*found)
    if length < MIN_WALK_PX:
        return Unusable(Reason.SHORT_WALK, f"{length:.0f} px")
    if growth == 0.0:
        height, across = _against(moved_x, moved_y, found[0], found[1], length)
    else:
        ground_x = found[0] + growth * GROUND[..., 0]
        ground_y = found[1] + growth * GROUND[..., 1]
        lengths = np.asarray(np.hypot(ground_x, ground_y), dtype=np.float32)
        # The growth cancels the shift somewhere: too short a motion there to measure against.
        known &= lengths >= MIN_WALK_PX
        lengths = np.maximum(lengths, 1.0)
        height, across = _against(moved_x, moved_y, ground_x, ground_y, lengths)
    known &= np.abs(across) < MAX_ACROSS_PX
    known &= height > LOWEST
    height[~known] = 0.0
    if growth == 0.0:
        return Relief(height, known, found, share)
    return Relief(height, known, walk, share, climb=growth / (1.0 + growth))


def walk_across_a_gap(earlier: View, later: View) -> tuple[float, float]:
    """A guess at the walk between two frames too far apart for `agl_agent.motion` (Issue #193).

    On the ground plane everything flat moves alike, also over half the picture, so two large
    areas are compared there instead of four small ones in the picture. Nothing here tells a good
    guess from a bad one: `measure` does, with this as the walk given.
    """
    walks: list[tuple[float, float]] = []
    for rows, columns, window in _GAP_AREAS:
        then, now = (
            np.asarray(cv2.remap(view.grey, columns, rows, cv2.INTER_LINEAR), dtype=np.float64)
            for view in (earlier, later)
        )
        (x, y), _ = cv2.phaseCorrelate(then, now, window)
        walks.append((-x * GAP_CELL_PX, -y * GAP_CELL_PX))
    return (walks[0][0] + walks[1][0]) / 2, (walks[0][1] + walks[1][1]) / 2


def _gap_area(x1: int, x2: int) -> tuple[Floats, Floats, NDArray[np.float64]]:
    """(rows, columns) of a view for each place of an area beside the character, on the ground
    plane, and the window for comparing it."""
    y, x = np.mgrid[-330:330:GAP_CELL_PX, x1:x2:GAP_CELL_PX].astype(np.float64)
    client = to_client(np.dstack([x, y]))
    pixels = np.asarray((client - (SHRINK - 1) / 2) / SHRINK, dtype=np.float32)
    window = cv2.createHanningWindow((x.shape[1], x.shape[0]), cv2.CV_64F)
    return pixels[..., 1], pixels[..., 0], np.asarray(window, dtype=np.float64)


GAP_CELL_PX: Final = 4
_GAP_AREAS: Final = (_gap_area(-680, -90), _gap_area(90, 680))


def _against(
    moved_x: Floats,
    moved_y: Floats,
    ground_x: float | Floats,
    ground_y: float | Floats,
    length: float | Floats,
) -> tuple[Floats, Floats]:
    """How much further each pixel moved than the ground does there, as a share of that motion, and
    how far across it, in client pixels."""
    along_x, along_y = ground_x / length, ground_y / length
    along = moved_x * along_x + moved_y * along_y
    across = (moved_y * along_x - moved_x * along_y) * NEARNESS
    height = np.asarray(along / length - 1.0, dtype=np.float32)
    return height, np.asarray(across, dtype=np.float32)


def _match(earlier: View, later: View, walk: tuple[float, float]) -> tuple[Floats, Floats, Mask]:
    """How far each pixel of the later view has moved on the ground since the earlier one, x and
    y in ground pixels and in the direction of the walk, and which pixels are sure."""
    guess = _expected_flow(walk)
    dis = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    back = np.asarray(dis.calc(later.grey, earlier.grey, guess.copy()), dtype=np.float32)
    forth = np.asarray(dis.calc(earlier.grey, later.grey, -guess), dtype=np.float32)
    was_x, was_y = _COLUMNS + back[..., 0], _ROWS + back[..., 1]
    returned = cv2.remap(
        forth,
        was_x,
        was_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(1e4, 1e4, 0, 0),
    )
    off_x, off_y = back[..., 0] + returned[..., 0], back[..., 1] + returned[..., 1]
    terrain_then = cv2.remap(earlier.terrain.astype(np.uint8), was_x, was_y, cv2.INTER_NEAREST)
    known = np.asarray(
        (off_x * off_x + off_y * off_y < (MAX_MISMATCH_PX / SHRINK) ** 2)
        & later.terrain
        & (terrain_then > 0),
        dtype=np.bool_,
    )
    # `to_ground`, written out for whole pictures in single precision: a third of the time.
    x = was_x * SHRINK + (SHRINK - 1) / 2 - CHARACTER[0]
    y = was_y * SHRINK + (SHRINK - 1) / 2 - CHARACTER[1]
    near = 1.0 + TILT_X * x + TILT_Y * y
    moved_x = np.asarray(x / near - GROUND[..., 0], dtype=np.float32)
    moved_y = np.asarray(y / near - GROUND[..., 1], dtype=np.float32)
    return moved_x, moved_y, known


def _expected_flow(walk: tuple[float, float]) -> Floats:
    """The flow if everything were ground: where the search starts."""
    flow = np.empty((HEIGHT, WIDTH, 2), dtype=np.float32)
    flow[..., 0] = walk[0] * NEARNESS / SHRINK
    flow[..., 1] = walk[1] * NEARNESS / SHRINK
    return flow


def _walk_of_the_ground(
    moved: Floats, near: Floats, walk: tuple[float, float]
) -> tuple[tuple[float, float], float]:
    """The motion that most pixels share, near the walk given, and the share of pixels with it.

    The most common motion, not the average one: a cliff may fill a third of the picture.
    """
    sample = slice(None, None, 11)
    moved, near = moved[sample], near[sample, None]
    reach, bin_px = MAX_WALK_ERROR_PX + 15.0, 3.0
    edges = np.arange(-reach, reach + bin_px, bin_px)
    votes, _, _ = np.histogram2d(moved[:, 0] - walk[0], moved[:, 1] - walk[1], bins=(edges, edges))
    smooth = np.asarray(cv2.blur(votes, (3, 3)), dtype=np.float64)
    i, j = np.unravel_index(int(smooth.argmax()), smooth.shape)
    best = np.array([walk[0] + edges[i] + bin_px / 2, walk[1] + edges[j] + bin_px / 2])
    agree = np.zeros(len(moved), dtype=np.bool_)
    for _ in range(6):
        off = (moved - best) * near
        agree = np.asarray(np.hypot(off[:, 0], off[:, 1]) < GROUND_PX, dtype=np.bool_)
        if agree.sum() < 10:
            return (float(best[0]), float(best[1])), 0.0
        best = moved[agree].mean(axis=0)
    return (float(best[0]), float(best[1])), float(agree.mean())


def _climb_of_the_ground(
    moved: Floats, ground: Floats, near: Floats, walk: tuple[float, float]
) -> tuple[tuple[float, float], float, float]:
    """The shift and the growth of the ground that most pixels share, and the share of pixels with
    them, for a character that climbed. See the module docstring."""
    steps = round(MAX_GROWTH / GROWTH_STEP)
    shift, growth, share = walk, 0.0, 0.0
    for step in range(-steps, steps + 1):
        tried = step * GROWTH_STEP
        without = np.asarray(moved - tried * ground, dtype=np.float32)
        found, agreed = _walk_of_the_ground(without, near, walk)
        if agreed > share:
            shift, growth, share = found, tried, agreed

    sample = slice(None, None, 11)
    moved, ground, near = moved[sample], ground[sample], near[sample]
    better = shift, growth
    for reach in NEAR_GROUND_PX:
        agree = _moves_so(moved, ground, near, *better, reach)
        if agree.sum() < 10:
            break
        better = _fit(ground[agree], moved[agree])
    exact = float(_moves_so(moved, ground, near, *better, GROUND_PX).mean())
    if exact <= share or abs(better[1]) > MAX_GROWTH:
        return shift, growth, share
    return *better, exact


def _moves_so(
    moved: Floats,
    ground: Floats,
    near: Floats,
    shift: tuple[float, float],
    growth: float,
    reach: float,
) -> Mask:
    """Which pixels move by `shift + growth * ground`, within `reach` client pixels."""
    off = moved - growth * ground - np.array(shift, dtype=np.float32)
    return np.asarray(np.hypot(off[:, 0], off[:, 1]) * near < reach, dtype=np.bool_)


def _fit(ground: Floats, moved: Floats) -> tuple[tuple[float, float], float]:
    """The least squares (shift, growth) in `moved = shift + growth * ground`."""
    at, to = np.asarray(ground, dtype=np.float64), np.asarray(moved, dtype=np.float64)
    middle_at, middle_to = np.average(at, axis=0), np.average(to, axis=0)
    spread = float(np.sum((at - middle_at) ** 2))
    growth = float(np.sum((at - middle_at) * (to - middle_to))) / max(spread, 1e-9)
    shift = middle_to - growth * middle_at
    return (float(shift[0]), float(shift[1])), growth
