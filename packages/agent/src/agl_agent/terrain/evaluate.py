"""Scores the terrain map on labelled frames (Issue #166).

A labelled frame has sixteen places on a ring 212 px around the character, place k being 22.5 * k
degrees clockwise on screen from the right, each an 80x80 px patch judged by eye: `G` at least
about 80 % ground, `O` at most about half, `M` in between (not scored). The rules are those of
#113 (docs/trials/2026-12-25-ground-likeness.md). The frames before it are replayed through
`TerrainMapper`, as the agent would have seen them; then the map it would plan a way on is read at
the same patches. The ores are not marked: the detector does not run here.
"""

from __future__ import annotations

import csv
import math
import re
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from agl_agent.motion import PanEstimator
from agl_agent.policy.ground import GroundQuery, around, likeness
from agl_agent.state import load_frame
from agl_agent.terrain.camera import CHARACTER, to_ground
from agl_agent.terrain.chart import Chart, Ground, TerrainMapper
from agl_agent.terrain.keeper import on_mount
from agl_agent.terrain.relief import Relief
from agl_agent.terrain.route import plan_route

HISTORY: Final = 45
"""Frames replayed before the labelled one."""
RING_PX: Final = 212.0
PLACES: Final = 16
PATCH_PX: Final = 80
OBSTACLE_SHARE: Final = 0.35
"""A patch with more of its known cells obstacles than this counts as an obstacle."""
KNOWN_SHARE: Final = 0.3
"""A patch with less of it known than this counts as unknown."""
SIDE_MARGIN: Final = 0.15
"""How far the obstacle shares of the two sides must differ to choose between them."""
FRAME_S: Final = 0.25
CAPTURED: Final = re.compile(r"f(\d+)")
"""A frame saved with a decision: its number, of 60 a second. These are seconds or minutes apart,
those of a recording `FRAME_S`."""


@dataclass(frozen=True, slots=True)
class Labelled:
    """One row of the label file."""

    group: str
    picture: str
    """Path under the data root."""
    places: str
    blocked: tuple[int, ...]
    """Directions in which an obstacle blocks the way (only #113's frames have them)."""
    backwards: bool
    """Replay the frames after it instead, last first: nobody walked before it."""


@dataclass(slots=True)
class Score:
    """Counts over some frames. `places` is keyed by label and verdict, e.g. "Og"."""

    places: Counter[str] = field(default_factory=Counter[str])
    sides: Counter[str] = field(default_factory=Counter[str])
    look_ms: list[float] = field(default_factory=list[float])
    """One update of the map plus one route, for the frames that were measured."""
    outline_ms: list[float] = field(default_factory=list[float])
    """Drawing the outlines once (`TerrainMapper.outlined`), as before planning a way."""

    def __iadd__(self, other: Score) -> Score:
        self.places += other.places
        self.sides += other.sides
        self.look_ms += other.look_ms
        self.outline_ms += other.outline_ms
        return self


def load_labels(path: Path) -> list[Labelled]:
    with path.open(encoding="utf-8", newline="") as file:
        rows = [
            Labelled(
                group=row["group"],
                picture=row["picture"],
                places=row["places"],
                blocked=tuple(int(k) for k in row["blocked"].split()),
                backwards=row["replay"] == "after",
            )
            for row in csv.DictReader(file)
        ]
    for row in rows:
        if len(row.places) != PLACES or set(row.places) - set("GOM"):
            raise ValueError(f"{row.picture}: {row.places!r} is not sixteen of G, O and M")
    return rows


def frames_for(picture: Path, *, backwards: bool = False, history: int = HISTORY) -> list[Path]:
    """The picture and up to `history` neighbours, the picture last."""
    digits = {p: int("".join(filter(str.isdigit, p.stem))) for p in picture.parent.glob("*.png")}
    ordered = sorted(digits, key=lambda p: digits[p])
    at = ordered.index(picture)
    if backwards:
        return ordered[at : at + history + 1][::-1]
    return ordered[max(0, at - history) : at + 1]


def replay(paths: Sequence[Path], look_ms: list[float] | None = None) -> TerrainMapper:
    """The mapper after these frames. With `look_ms`, times each update that measured something
    together with the map and one route from it."""
    pan, mapper = PanEstimator(), TerrainMapper()
    for i, path in enumerate(paths):
        frame = load_frame(path, i)
        shift = pan.update(frame.pixels)
        number = CAPTURED.fullmatch(path.stem)
        at_s = i * FRAME_S if number is None else int(number.group(1)) / 60
        start = time.perf_counter()
        seen = mapper.see(frame.pixels, shift, at_s, mounted=on_mount(frame))
        if look_ms is not None and isinstance(seen, Relief):
            chart = mapper.chart()
            plan_route(chart, chart.to_world((1500.0, 300.0)))
            look_ms.append(1000 * (time.perf_counter() - start))
    return mapper


def patch(chart: Chart, place: int) -> tuple[float, float]:
    """(share of the patch that is known, share of that which is obstacle)."""
    angle = math.radians(22.5 * place)
    x, y = CHARACTER[0] + RING_PX * math.cos(angle), CHARACTER[1] + RING_PX * math.sin(angle)
    steps = np.arange(3 - PATCH_PX / 2, PATCH_PX / 2, 6.0)
    client = np.stack(np.meshgrid(x + steps, y + steps), axis=-1)
    world = to_ground(client) + np.array([chart.character.x, chart.character.y])
    rows, columns, inside = chart.index(world)
    cells = np.where(inside, chart.cells[rows, columns], Ground.UNKNOWN)
    known = int((cells != Ground.UNKNOWN).sum())
    return known / cells.size, int((cells == Ground.OBSTACLE).sum()) / max(known, 1)


def verdict(chart: Chart, place: int) -> str:
    """`g` ground, `o` obstacle, `?` unknown."""
    known, obstacle = patch(chart, place)
    if known < KNOWN_SHARE:
        return "?"
    return "o" if obstacle > OBSTACLE_SHARE else "g"


def side_is_left(chart: Chart, pixels: NDArray[np.uint8], direction: int) -> bool:
    """Which side to try first for a target 300 px away: the map where it tells the two sides
    apart, else the colour rule the agent uses now (#113), else left."""
    left, right = (direction - 2) % PLACES, (direction + 2) % PLACES
    (known_l, share_l), (known_r, share_r) = patch(chart, left), patch(chart, right)
    if min(known_l, known_r) >= KNOWN_SHARE and abs(share_l - share_r) >= SIDE_MARGIN:
        return share_l < share_r
    way = math.radians(22.5 * direction)
    places = tuple(around(CHARACTER, way + turn, RING_PX) for turn in (-math.pi / 4, math.pi / 4))
    behind = tuple(
        around(CHARACTER, way + math.pi + turn, 150.0) for turn in (0.0, -math.pi / 4, math.pi / 4)
    )
    alike = likeness(pixels, GroundQuery(places, behind))
    return alike.get(places[1], 0.0) - alike.get(places[0], 0.0) <= 0.05


def score_frame(labelled: Labelled, data_root: Path) -> Score:
    paths = frames_for(data_root / labelled.picture, backwards=labelled.backwards)
    score = Score()
    mapper = replay(paths, score.look_ms)
    start = time.perf_counter()
    chart = mapper.outlined()
    score.outline_ms.append(1000 * (time.perf_counter() - start))
    for k, label in enumerate(labelled.places):
        if label != "M":
            score.places[label + verdict(chart, k)] += 1
    pixels = load_frame(paths[-1], 0).pixels
    for k in labelled.blocked:
        left = labelled.places[(k - 2) % PLACES]
        if {left, labelled.places[(k + 2) % PLACES]} == {"G", "O"}:
            good = side_is_left(chart, pixels, k) == (left == "G")
            score.sides["ground" if good else "obstacle"] += 1
    return score


def format_score(name: str, score: Score) -> Iterator[str]:
    """What a score says, as lines of text."""
    p = score.places
    ground, obstacle = (sum(p[label + v] for v in "go?") for label in "GO")
    yield (
        f"{name}: obstacles missed {_share(p['Og'], obstacle)}, unknown "
        f"{_share(p['O?'], obstacle)}; ground called obstacle {_share(p['Go'], ground)}, unknown "
        f"{_share(p['G?'], ground)}"
    )
    if score.sides:
        yield f"  first side is ground {score.sides['ground']} of {score.sides.total()}"
    if score.look_ms:
        middle, slow = np.percentile(score.look_ms, [50, 95])
        yield f"  update and route: median {middle:.0f} ms, 95 % within {slow:.0f} ms"
    if score.outline_ms:
        middle, slow = np.median(score.outline_ms), max(score.outline_ms)
        yield f"  outlines: median {middle:.0f} ms, at most {slow:.0f} ms"


def _share(part: int, whole: int) -> str:
    return f"{part}/{whole} ({part / whole:.0%})" if whole else "0/0"
