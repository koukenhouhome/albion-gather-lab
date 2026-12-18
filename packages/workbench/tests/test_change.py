"""Where the picture changed after an action (Issue #27, decision 3)."""

from typing import Any

import numpy as np
import pytest

from agl_workbench.change import changed_regions
from agl_workbench.keys import KEYS, KeyName


def picture(height: int = 100, width: int = 200) -> np.ndarray[Any, np.dtype[np.uint8]]:
    pixels = np.full((height, width, 4), 80, dtype=np.uint8)
    pixels[..., 3] = 255
    return pixels


def test_the_same_picture_has_no_change() -> None:
    summary = changed_regions(picture(), picture(), from_frame=1, to_frame=2)
    assert (summary.changed_share, summary.regions, summary.more_regions) == (0.0, (), 0)


def test_regions_are_in_client_pixels_and_largest_first() -> None:
    after = picture()
    after[10:30, 20:60, :3] = 255  # 40x20 at (20, 10): blocks (1..3, 0..1)
    after[70:75, 150:155, :3] = 255  # 5x5 at (150, 70): one block, small but bright
    summary = changed_regions(picture(), after, from_frame=1, to_frame=2)
    big, small = summary.regions
    assert (big.x, big.y, big.width, big.height, big.blocks) == (16, 0, 48, 32, 6)
    assert (small.x, small.y, small.width, small.height, small.blocks) == (144, 64, 16, 16, 1)
    assert summary.changed_share == round(7 / (7 * 13), 4)


def test_blocks_at_the_edge_are_cut_to_the_picture() -> None:
    after = picture()
    after[96:100, 196:200, :3] = 255  # the last 4x4 pixels: a partial block of its own
    (region,) = changed_regions(picture(), after, from_frame=1, to_frame=2).regions
    assert (region.x, region.y, region.width, region.height) == (192, 96, 8, 4)


def test_small_or_faint_changes_are_ignored() -> None:
    after = picture()
    after[..., :3] += 5  # a little brighter everywhere: below the threshold of 8
    after[0:2, 0:2, :3] = 255  # 4 of 256 pixels of a block: mean change about 3
    assert changed_regions(picture(), after, from_frame=1, to_frame=2).regions == ()


def test_only_the_largest_regions_are_listed() -> None:
    before, after = picture(width=400), picture(width=400)
    for i in range(10):
        after[0:8, i * 32 : i * 32 + 8, :3] = 255  # every other block: none touch
    summary = changed_regions(before, after, from_frame=1, to_frame=2, max_regions=8)
    assert (len(summary.regions), summary.more_regions) == (8, 2)


def test_frames_of_different_sizes_are_not_compared() -> None:
    with pytest.raises(ValueError, match="differ in size"):
        changed_regions(picture(), picture(width=100), from_frame=1, to_frame=2)


def test_every_key_name_has_its_own_key_and_pause_is_not_one() -> None:
    names = set(KeyName.__value__.__args__)
    assert names == set(KEYS)
    keys = list(KEYS.values())
    assert len(set(keys)) == len(keys)
    assert all(key.scan_code != 0x45 for key in keys)  # Pause and Num Lock
