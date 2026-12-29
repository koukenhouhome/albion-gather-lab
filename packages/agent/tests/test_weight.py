"""Reading how much the character carries (Issue #218). Real frames: `test_weight_real.py`."""

import numpy as np
import pytest

from agl_agent.state import weight
from agl_agent.state.weight import WEIGHT_RECT, read_line, read_weight
from agl_io.testing import GEOMETRY, make_frame

LINES = dict(weight._lines())  # pyright: ignore[reportPrivateUsage]


def picture(line: np.ndarray, *, yellow: bool = False) -> np.ndarray:
    """A whole frame with the line's text on the plate."""
    image = np.zeros((GEOMETRY.height, GEOMETRY.width, 4), dtype=np.uint8)
    image[..., :3] = (90, 140, 200)
    cut = image[
        WEIGHT_RECT.y : WEIGHT_RECT.y + WEIGHT_RECT.height,
        WEIGHT_RECT.x : WEIGHT_RECT.x + WEIGHT_RECT.width,
    ]
    cut[..., :3] = 30
    cut[..., 1] = np.minimum(line.astype(int) + 30, 255)
    if yellow:
        cut[..., 2] = cut[..., 1]
    return image


@pytest.mark.parametrize("number", sorted(LINES))
@pytest.mark.parametrize("yellow", [True, False])
def test_every_recorded_line_is_read(number: int, yellow: bool) -> None:
    frame = make_frame(1, 1, GEOMETRY, pixels=picture(LINES[number], yellow=yellow))
    assert read_weight(frame) == number


def test_every_figure_has_a_picture() -> None:
    assert set("".join(map(str, LINES))) == set("0123456789")


def test_what_is_no_clear_line_is_unknown() -> None:
    line = LINES[46]
    assert read_line(np.zeros_like(line)) is None
    assert read_line((line * 0.3).astype(np.uint8)) is None  # behind a panel
    noise = np.random.default_rng(3).integers(0, 255, line.shape, dtype=np.uint8)
    assert read_line(noise) is None
    half = line.copy()
    half[:, 3:10] = 0  # a figure is covered
    assert read_line(half) is None
    assert read_weight(make_frame(1, 1, GEOMETRY)) is None
