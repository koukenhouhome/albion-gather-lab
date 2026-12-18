"""Where the picture changed between two frames: the "observe" part of an input tool (Issue #27).

Decision 3: the grey-level difference of the two frames is averaged over 16x16 blocks; blocks
above a threshold are joined into connected regions (8-neighbourhood), and the largest few are
returned as rectangles in client-area pixels, with the share of changed blocks.

This only describes what happened after an action. It is not the check before a click that the
target is still there (that one lives in `agl_io.input` and is tuned in Issue #25).
"""

from typing import Annotated, Final, Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from agl_contracts import CoordinateSpace
from agl_io.capture import Pixels

BLOCK_PX: Final = 16
BLOCK_THRESHOLD: Final = 8.0
"""Mean absolute grey difference (0-255) above which a block counts as changed; the same scale
and value as the input layer's target check (Issue #6, decision 7)."""
MAX_REGIONS: Final = 8

# ITU-R BT.601 luma weights, in BGRA channel order (as `agl_io.input.frames`).
_GREY_WEIGHTS: Final = np.array([0.114, 0.587, 0.299], dtype=np.float32)


class ChangedRegion(BaseModel):
    """A rectangle in client-area pixels around one connected group of changed blocks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    x: int
    y: int
    width: int
    height: int
    blocks: Annotated[int, Field(ge=1)]
    """How many changed blocks the region joins; regions are ordered by it, largest first."""


class ChangeSummary(BaseModel):
    """How the picture changed from one frame to another."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    from_frame: int
    to_frame: int
    space: Literal[CoordinateSpace.CLIENT_PX] = CoordinateSpace.CLIENT_PX
    """The coordinate space of the regions: client-area pixels, as in screenshots."""
    changed_share: float
    """Changed blocks over all blocks, 0-1."""
    regions: tuple[ChangedRegion, ...]
    """The largest regions, at most `MAX_REGIONS`; empty when nothing changed."""
    more_regions: int = 0
    """Regions left out because only the largest are returned."""


def _grey(pixels: Pixels) -> NDArray[np.float32]:
    return pixels[..., :3].astype(np.float32) @ _GREY_WEIGHTS


def _block_means(diff: NDArray[np.float32], block: int) -> NDArray[np.float32]:
    """Mean of each `block` x `block` square; the squares at the right and bottom edges may be
    smaller and are averaged over the pixels they have."""
    height, width = diff.shape
    rows, cols = -(-height // block), -(-width // block)
    padded = np.zeros((rows * block, cols * block), dtype=np.float32)
    padded[:height, :width] = diff
    counts = np.zeros_like(padded)
    counts[:height, :width] = 1.0
    sums = padded.reshape(rows, block, cols, block).sum(axis=(1, 3))
    sizes = counts.reshape(rows, block, cols, block).sum(axis=(1, 3))
    return sums / sizes


def changed_regions(
    before: Pixels,
    after: Pixels,
    *,
    from_frame: int,
    to_frame: int,
    block: int = BLOCK_PX,
    threshold: float = BLOCK_THRESHOLD,
    max_regions: int = MAX_REGIONS,
) -> ChangeSummary:
    """Compare two frames of the same size; raise `ValueError` if the sizes differ."""
    if before.shape[:2] != after.shape[:2]:
        raise ValueError(
            f"the frames differ in size: {before.shape[1]}x{before.shape[0]} and "
            f"{after.shape[1]}x{after.shape[0]}"
        )
    height, width = before.shape[:2]
    means = _block_means(np.abs(_grey(after) - _grey(before)), block)
    mask = (means > threshold).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    found: list[ChangedRegion] = []
    for label in range(1, count):  # label 0 is the unchanged background
        col, row, cols, rows, blocks = (int(v) for v in stats[label])
        x, y = col * block, row * block
        found.append(
            ChangedRegion(
                x=x,
                y=y,
                width=min(width, (col + cols) * block) - x,
                height=min(height, (row + rows) * block) - y,
                blocks=blocks,
            )
        )
    found.sort(key=lambda region: (-region.blocks, region.y, region.x))
    return ChangeSummary(
        from_frame=from_frame,
        to_frame=to_frame,
        changed_share=round(float(mask.mean()), 4),
        regions=tuple(found[:max_regions]),
        more_regions=max(0, len(found) - max_regions),
    )
