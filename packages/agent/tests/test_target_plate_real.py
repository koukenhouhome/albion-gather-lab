"""The target plate on real recordings: sunlit sand is not a target, an attacker is (Issue #126).

Reads `recordings/i106` from `AGL_DATA_ROOT`; skipped where the recordings are not on disk (CI).
"""

import csv
import os
from pathlib import Path

import pytest

from agl_agent.state import ENGAGED, classify_frame, load_frame

ROOT = os.environ.get("AGL_DATA_ROOT")
RECORDINGS = Path(ROOT or ".") / "recordings" / "i106"
SAND = "s22-01"
ATTACKED = "s20-04"
FIRST_TARGET = 14
"""Index of the first frame of `ATTACKED` with the target frame up; it stays up to the end."""


def engaged(segment: str, start: int = 0, step: int = 1) -> list[bool]:
    """Whether each of the segment's frames, every `step`-th from `start`, reads as `engaged`."""
    directory = RECORDINGS / segment
    if not ROOT or not (directory / "frames.csv").is_file():
        pytest.skip(f"recordings/i106/{segment} is not in AGL_DATA_ROOT")
    with (directory / "frames.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))[start::step]
    return [
        ENGAGED in classify_frame(load_frame(directory / r["file"], int(r["frame_id"]))).states
        for r in rows
    ]


def test_sunlit_sand_is_never_a_target() -> None:
    verdicts = engaged(SAND, step=4)
    assert verdicts
    assert not any(verdicts)


def test_every_frame_with_the_attacker_is_engaged() -> None:
    verdicts = engaged(ATTACKED, start=FIRST_TARGET, step=2)
    assert verdicts
    assert all(verdicts)
