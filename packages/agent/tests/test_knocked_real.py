"""The two recorded falls (Issue #212), and pictures around them. Skipped without the recordings."""

import csv
import os
from pathlib import Path

import pytest

from agl_agent.state import load_frame
from agl_agent.state.knocked import knocked_down

ROOT = os.environ.get("AGL_DATA_ROOT")
RECORDINGS = Path(ROOT or ".") / "recordings"

pytestmark = pytest.mark.skipif(
    ROOT is None or not RECORDINGS.is_dir(), reason="AGL_DATA_ROOT has no recordings"
)


@pytest.mark.parametrize(
    ("segment", "number", "down"),
    [
        ("i199/s45-01", 1703, False),
        ("i199/s45-01", 1704, True),
        ("i199/s45-01", 1740, True),
        ("i199/s45-01", 1775, True),
        ("i199/s45-01", 1776, False),
        ("i60/s11-01", 2395, False),
        ("i60/s11-01", 2398, True),
        ("i60/s11-01", 2467, True),
        ("i60/s11-01", 2473, False),
        ("i60/s11-01", 2497, False),
    ],
)
def test_a_fall_is_seen_and_nothing_else(segment: str, number: int, down: bool) -> None:
    index = RECORDINGS / segment / "frames.csv"
    if not index.is_file():
        pytest.skip("this recording is not here")
    with index.open(encoding="utf-8", newline="") as handle:
        file = index.parent / list(csv.DictReader(handle))[number - 1]["file"]
    assert knocked_down(load_frame(file, number)) is down
