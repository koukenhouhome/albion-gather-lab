"""Where a raised thing ends in the picture, pixel by pixel (Issue #188).

Parallax finds the middle and the top of a rock better than its rim. `raised_regions` moves the edge
to where the picture has one, in three steps on the shrunken view:

1. `_cut`: one GrabCut over the whole picture. It learns the colours of what parallax measured as
   raised and as ground, and moves the edge between them.
2. `closed_regions`: the picture alone, without heights, cut into closed regions: watershed from a
   grid of seeds into small patches, then patches that look alike and have no edge between them are
   joined (Felzenszwalb and Huttenlocher's rule).
3. Each region is raised as a whole or not at all, by the share of its pixels that step 1 took in.
   A region that reaches behind the character is judged by what shows of it.

`walked_regions` is the exception: a region the character walked through can be walked on, near its
way. A ramp is measured as raised, and yet the character has just come up it.

`ore_outline` cuts out one ore with its foot at full size, from the detector's box, which holds only
the crystals.

The same picture always gives the same result. Settings were chosen on the 16 frames of `tuned_113`
(docs/trials/2026-12-26-pixel-outline.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_agent.terrain.relief import Floats, Image, Mask

CORE_PIXELS: Final = 4
"""A raised piece without its rim of this width is raised for sure."""
SURE_GROUND_PIXELS: Final = 7
"""The same for ground: its colours are learnt from there."""
RIM_PIXELS: Final = 14
"""What is further from anything raised than this does not belong to it."""
SEED_PIXELS: Final = 50
"""Pixels for sure raised, and for sure ground, needed before colours say anything."""
CUT_ROUNDS: Final = 2
"""More take longer and change little."""
SMALL_PIXELS: Final = 60
"""Smaller pieces of the cut are dropped ..."""
HOLE_PIXELS: Final = 150
"""... and smaller holes in it filled."""

SEED_STEP: Final = 10
"""Pixels between the seeds of the patches."""
JOIN: Final = 20.0
"""How readily patches are joined. 8 and 50 gave about the same score."""
SMALLEST_REGION: Final = 60
"""A region of fewer pixels joins the neighbour most like it."""
LAB_WEIGHTS: Final = (0.6, 1.4, 1.4)
"""Lightness counts less than hue between patches: shade falls across rock and ground alike."""
EDGE_WEIGHT: Final = 0.22
"""How much the edge between two patches counts beside their colours."""
RAISED_SHARE: Final = 0.5
"""A region with more of it cut out than this is raised. 0.35 and 0.65 gave the same score."""
SEEN_SHARE: Final = 0.3
"""What shows of a region must be this much of what shows and what the character hides together."""

WAY_PIXELS: Final = 3
"""The walked strip without its rim of this width is the way itself: beside a rock the rim lies on
the rock."""
WAY_IN_REGION: Final = 30
"""A region with more pixels of the way than this was walked through."""
WAY_REACH: Final = 40.0
"""So far from the way it can be walked on: 120 client pixels. Without a limit one region could join
a ramp with the cliff it leads up."""

ORE_MIN_PX: Final = 40.0
"""Smaller boxes count as this big: a used-up ore is low."""
ORE_ROUNDS: Final = 5
ORE_SIZE: Final = (0.8, 2.6)
"""Area of an ore with its foot over that of the box. Outside this the cut failed: it kept only
what it was given, or ran away over the ground."""

type Box = tuple[float, float, float, float]
"""(x1, y1, x2, y2) in client pixels."""


@dataclass(frozen=True, slots=True)
class Patch:
    """A part of the client area and what belongs to the thing in it."""

    x: int
    y: int
    mask: Mask


def raised_regions(
    colours: Image,
    region: NDArray[np.intp],
    raised: Mask,
    ground: Mask,
    seen: Mask,
    hidden: Mask,
) -> Mask | None:
    """The pixels of a view that belong to something raised; None when too little was measured.

    `region` is what `closed_regions` gave for the same `colours`. `raised` and `ground` are what is
    known roughly, `seen` the pixels that show the terrain and `hidden` those behind the character.
    Pixels in neither (the HUD) are never raised.
    """
    cut = _cut(colours, raised & seen, ground & seen, seen)
    if cut is None:
        return None
    count = int(region.max()) + 1
    shows = np.bincount(region[seen], minlength=count)
    covered = np.bincount(region[hidden], minlength=count)
    taken = np.bincount(region[seen & cut], minlength=count)
    whole = (taken > RAISED_SHARE * shows) & (shows >= SEEN_SHARE * (shows + covered))
    return np.asarray(whole[region] & (seen | hidden), dtype=np.bool_)


def walked_regions(region: NDArray[np.intp], walked: Mask) -> Mask:
    """The pixels near the character's way in the closed regions it leads through."""
    way = np.asarray(
        cv2.erode(walked.astype(np.uint8), np.ones((2 * WAY_PIXELS + 1,) * 2, dtype=np.uint8)) > 0,
        dtype=np.bool_,
    )
    through = np.bincount(region[way], minlength=int(region.max()) + 1) > WAY_IN_REGION
    if not through.any():
        return np.zeros_like(walked)
    far = cv2.distanceTransform((~way).astype(np.uint8), cv2.DIST_L2, 3)
    return np.asarray(through[region] & (far < WAY_REACH), dtype=np.bool_)


def _cut(colours: Image, raised: Mask, ground: Mask, seen: Mask) -> Mask | None:
    core = _narrower(raised, CORE_PIXELS) & seen
    sure = _narrower(ground, SURE_GROUND_PIXELS) & seen
    if core.sum() < SEED_PIXELS or sure.sum() < SEED_PIXELS:
        return None
    lab = _lab(colours)
    # The HUD and the character must not teach their colours: paint them like the ground.
    lab[~seen] = np.median(lab[sure], axis=0).astype(np.uint8)
    marks = np.full(raised.shape, cv2.GC_PR_BGD, dtype=np.uint8)
    marks[raised] = cv2.GC_PR_FGD
    marks[~_wider(raised, RIM_PIXELS)] = cv2.GC_BGD
    marks[core] = cv2.GC_FGD
    marks[~seen] = cv2.GC_BGD
    return _closed(_grab_cut(lab, marks, CUT_ROUNDS) & seen, HOLE_PIXELS)


def closed_regions(colours: Image) -> NDArray[np.intp]:
    """The number of the closed region each pixel belongs to, from 0 without gaps."""
    lab = cv2.cvtColor(colours, cv2.COLOR_BGR2LAB)
    lab = cv2.bilateralFilter(lab, 7, 25, 5).astype(np.float32)
    # OpenCV treats the three channels on their own: the slope of each, both ways.
    across = np.asarray(cv2.Sobel(lab, cv2.CV_32F, 1, 0), dtype=np.float32)
    down = np.asarray(cv2.Sobel(lab, cv2.CV_32F, 0, 1), dtype=np.float32)
    edges = np.asarray(np.sqrt((across**2 + down**2).sum(axis=2)), dtype=np.float32)
    return _joined(_patches(edges), lab, edges)


def _patches(edges: Floats) -> NDArray[np.intp]:
    """Small patches with their borders on the edges: watershed from a grid of seeds, each moved to
    the smoothest place nearby."""
    height, width = edges.shape
    smooth = cv2.GaussianBlur(edges, (0, 0), 1)
    marks = np.zeros((height, width), dtype=np.int32)
    seed, side = 0, SEED_STEP - 2
    for y in range(1, height - SEED_STEP + 2, SEED_STEP):
        for x in range(1, width - SEED_STEP + 2, SEED_STEP):
            row, column = divmod(int(smooth[y : y + side, x : x + side].argmin()), side)
            seed += 1
            marks[y + row, x + column] = seed
    steep = np.clip(edges * 1.2, 0, 255).astype(np.uint8)
    marks = np.asarray(cv2.watershed(cv2.merge([steep] * 3), marks), dtype=np.int32)
    for _ in range(3):  # the lines between patches go to a neighbour
        line = marks <= 0
        near = cv2.dilate(marks.astype(np.float32), np.ones((3, 3), dtype=np.uint8))
        marks[line] = near.astype(np.int32)[line]
    return np.asarray(np.maximum(marks, 1) - 1, dtype=np.intp)


def _joined(patch: NDArray[np.intp], lab: Floats, edges: Floats) -> NDArray[np.intp]:
    count = int(patch.max()) + 1
    flat = patch.ravel()
    size = np.bincount(flat, minlength=count).astype(np.float64)
    sums = [np.bincount(flat, weights=lab[..., i].ravel(), minlength=count) for i in range(3)]
    mean = np.stack(sums, axis=1) / np.maximum(size, 1)[:, None]

    # Every pair of neighbours once, with the mean edge along their common border.
    one = np.concatenate([patch[:, :-1].ravel(), patch[:-1].ravel()])
    other = np.concatenate([patch[:, 1:].ravel(), patch[1:].ravel()])
    edge = np.concatenate(
        [
            np.maximum(edges[:, :-1], edges[:, 1:]).ravel(),
            np.maximum(edges[:-1], edges[1:]).ravel(),
        ]
    )
    border = one != other
    pair = np.minimum(one, other)[border] * count + np.maximum(one, other)[border]
    pairs, which = np.unique(pair, return_inverse=True)
    border_edge = np.bincount(which, weights=edge[border]) / np.bincount(which)
    first, second = np.divmod(pairs, count)
    apart = np.linalg.norm((mean[first] - mean[second]) * np.array(LAB_WEIGHTS), axis=1)
    apart += EDGE_WEIGHT * border_edge
    order = np.argsort(apart, kind="stable")
    neighbours = [
        (float(apart[i]), int(first[i]), int(second[i])) for i in order
    ]  # plain numbers: much faster one by one

    parent = list(range(count))
    sizes: list[float] = size.tolist()
    inner = [0.0] * count
    """The largest difference joined so far inside each region."""

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for difference, a, b in neighbours:
        x, y = root(a), root(b)
        if x != y and difference <= min(
            inner[x] + 100 * JOIN / sizes[x], inner[y] + 100 * JOIN / sizes[y]
        ):
            parent[y] = x
            sizes[x] += sizes[y]
            inner[x] = max(difference, inner[x], inner[y])
    for _, a, b in neighbours:
        x, y = root(a), root(b)
        if x != y and min(sizes[x], sizes[y]) < SMALLEST_REGION:
            parent[y] = x
            sizes[x] += sizes[y]
    _, region = np.unique([root(i) for i in range(count)], return_inverse=True)
    return np.asarray(region[patch], dtype=np.intp)


def ore_outline(pixels: Image, box: Box) -> Patch | None:
    """An ore with its foot in the client picture (BGR); None when it cannot be told from the
    ground (`ORE_SIZE`).

    The ground's colours come from a ring around it. The middle of the crystals and the top of the
    foot right below them are the ore for sure.
    """
    x1, y1, x2, y2 = box
    width, height = max(x2 - x1, ORE_MIN_PX), max(y2 - y1, ORE_MIN_PX)
    foot_x, foot_y = (x1 + x2) / 2, y2
    left, top = int(max(0, foot_x - 2.2 * width)), int(max(0, foot_y - 2 * height))
    right, bottom = int(max(0, foot_x + 2.2 * width)), int(max(0, foot_y + 1.9 * height))
    part = np.ascontiguousarray(pixels[top:bottom, left:right, :3])
    if min(part.shape[:2]) < ORE_MIN_PX:
        return None
    rows, columns = np.mgrid[: part.shape[0], : part.shape[1]]
    x, y = (columns + left - foot_x) / width, (rows + top - foot_y) / height

    def oval(middle: float, wide: float, high: float) -> Mask:
        """`middle` is how far below the bottom of the box; all as shares of the box."""
        return np.asarray((x / wide) ** 2 + ((y - middle) / high) ** 2 <= 1, dtype=np.bool_)

    crystals = np.asarray((abs(x) <= 0.5) & (y >= -1) & (y <= 0), dtype=np.bool_)
    sure = oval(-0.35, 0.3, 0.45) | oval(0.12, 0.4, 0.22)
    marks = np.full(x.shape, cv2.GC_BGD, dtype=np.uint8)
    marks[oval(0.05, 1.25, 1.0)] = cv2.GC_PR_BGD
    marks[crystals | oval(0.15, 0.8, 0.55)] = cv2.GC_PR_FGD
    marks[sure] = cv2.GC_FGD
    lab = np.asarray(cv2.bilateralFilter(_lab(part), 7, 30, 7), dtype=np.uint8)
    found = _closed(_grab_cut(lab, marks, ORE_ROUNDS) | sure, None)

    pieces = np.asarray(cv2.connectedComponents(found.astype(np.uint8))[1], dtype=np.intp)
    held = np.bincount(pieces[sure & found])
    if held.size < 2:
        return None
    held[0] = 0
    whole = (pieces == int(held.argmax())).astype(np.uint8)
    blade = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))  # cuts off blades of grass
    mask = np.asarray((cv2.morphologyEx(whole, cv2.MORPH_OPEN, blade) > 0) | sure, dtype=np.bool_)
    if not ORE_SIZE[0] <= float(mask.sum()) / (width * height) <= ORE_SIZE[1]:
        return None
    return Patch(left, top, mask)


def _lab(colours: Image) -> Image:
    """CIELAB with stronger local contrast in lightness: in the evening light a rock has the sand's
    colour."""
    lab = np.asarray(cv2.cvtColor(colours, cv2.COLOR_BGR2LAB), dtype=np.uint8)
    lab[..., 0] = cv2.createCLAHE(2.0, (8, 8)).apply(lab[..., 0])
    return lab


def _grab_cut(picture: Image, marks: Image, rounds: int) -> Mask:
    cv2.setRNGSeed(0)  # it picks its first colours at random: the same picture, the same edge
    models = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(picture, marks, (0, 0, 0, 0), *models, rounds, cv2.GC_INIT_WITH_MASK)
    return np.asarray((marks == cv2.GC_FGD) | (marks == cv2.GC_PR_FGD), dtype=np.bool_)


def _closed(mask: Mask, largest_hole: int | None) -> Mask:
    """Without specks of fewer than `SMALL_PIXELS` and without holes; larger holes than
    `largest_hole` stay, None fills all."""
    square = np.ones((3, 3), dtype=np.uint8), np.ones((5, 5), dtype=np.uint8)
    smooth = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, square[0])
    smooth = cv2.morphologyEx(smooth, cv2.MORPH_CLOSE, square[1])
    found, tree = cv2.findContours(smooth, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    result = np.zeros_like(smooth)
    if not found:
        return np.asarray(result > 0, dtype=np.bool_)
    outer = [tree[0][i][3] < 0 for i in range(len(found))]
    for i, line in enumerate(found):
        if outer[i] and cv2.contourArea(line) >= SMALL_PIXELS:
            cv2.drawContours(result, found, i, 1, cv2.FILLED)
    for i, line in enumerate(found):
        if not outer[i] and largest_hole is not None and cv2.contourArea(line) > largest_hole:
            cv2.drawContours(result, found, i, 0, cv2.FILLED)
    return np.asarray(result > 0, dtype=np.bool_)


def _wider(mask: Mask, pixels: int) -> Mask:
    side = 2 * pixels + 1
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
    return np.asarray(cv2.dilate(mask.astype(np.uint8), disc) > 0, dtype=np.bool_)


def _narrower(mask: Mask, pixels: int) -> Mask:
    return ~_wider(~mask, pixels)
