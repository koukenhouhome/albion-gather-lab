"""Screenshots: exact pixels, original resolution, safe file names."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from agl_io.testing import GEOMETRY, gradient
from agl_workbench import screenshot
from agl_workbench.screenshot import Region, ScreenshotError
from agl_workbench.testing import WorkbenchRig

PNG = b"\x89PNG"
JPEG = b"\xff\xd8\xff"


def decode(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert image is not None
    return image


def test_a_region_is_a_lossless_png_of_exactly_those_pixels(rig: WorkbenchRig) -> None:
    rig.see_game()
    region = Region(x=300, y=40, width=600, height=400)
    shot = rig.workbench.screenshot(region)
    assert shot.data.startswith(PNG)
    expected = gradient(GEOMETRY.height, GEOMETRY.width)[40:440, 300:900, :3]
    np.testing.assert_array_equal(decode(shot.data), expected)
    assert shot.info.region == region
    assert shot.info.space == "client_px"
    assert (shot.info.frame_width, shot.info.frame_height) == (1920, 1080)


def test_the_whole_frame_is_a_jpeg_in_original_resolution(rig: WorkbenchRig) -> None:
    rig.see_game()
    shot = rig.workbench.screenshot()
    assert shot.data.startswith(JPEG)
    assert decode(shot.data).shape == (1080, 1920, 3)


def test_the_format_can_be_chosen(rig: WorkbenchRig) -> None:
    rig.see_game()
    region = Region(x=0, y=0, width=8, height=8)
    assert rig.workbench.screenshot(image_format="png").data.startswith(PNG)
    assert rig.workbench.screenshot(region, image_format="jpeg").data.startswith(JPEG)


def test_the_age_of_the_frame_is_reported(rig: WorkbenchRig) -> None:
    rig.see_game()
    rig.clock.advance(3)
    info = rig.workbench.screenshot().info
    assert info.age_ms == 3000
    assert info.ts.monotonic_ns == rig.clock.now_ns() - 3_000_000_000


def test_an_image_the_api_would_reject_is_refused(
    rig: WorkbenchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(screenshot, "MAX_IMAGE_BYTES", 1000)
    rig.see_game()
    with pytest.raises(ScreenshotError, match="too large"):
        rig.workbench.screenshot(image_format="png")


@pytest.mark.parametrize(
    "region",
    [
        Region(x=1900, y=0, width=21, height=10),
        Region(x=0, y=1080, width=1, height=1),
    ],
)
def test_a_region_outside_the_frame_is_refused(rig: WorkbenchRig, region: Region) -> None:
    rig.see_game()
    with pytest.raises(ScreenshotError, match="1920x1080"):
        rig.workbench.screenshot(region)


def test_a_region_cannot_be_empty_or_negative() -> None:
    with pytest.raises(ValidationError):
        Region(x=-1, y=0, width=10, height=10)
    with pytest.raises(ValidationError):
        Region(x=0, y=0, width=0, height=10)


def test_saving_writes_a_png_even_when_a_jpeg_is_returned(rig: WorkbenchRig) -> None:
    rig.see_game()
    shot = rig.workbench.screenshot(save_as="overview-before")
    assert shot.data.startswith(JPEG)
    assert shot.info.saved_path is not None
    path = Path(shot.info.saved_path)
    assert path.parent == rig.config.screenshot_dir
    assert path.name.endswith("-f0-overview-before.png")
    expected = gradient(GEOMETRY.height, GEOMETRY.width)[..., :3]
    np.testing.assert_array_equal(decode(path.read_bytes()), expected)


@pytest.mark.parametrize("name", ["../x", "a/b", "a\\b", "c:x", "", "X", "a.png", "a" * 65, "a\n"])
def test_a_save_name_cannot_leave_the_directory(rig: WorkbenchRig, name: str) -> None:
    rig.see_game()
    with pytest.raises(ScreenshotError, match="save_as"):
        rig.workbench.screenshot(save_as=name)
    assert not rig.config.screenshot_dir.exists()


def test_without_a_picture_the_reason_is_given(rig: WorkbenchRig) -> None:
    with pytest.raises(ScreenshotError, match="not running"):
        rig.workbench.screenshot()
    rig.open_game()
    with pytest.raises(ScreenshotError, match="capture is starting"):
        rig.workbench.screenshot()
    for window in rig.windows.windows.values():
        window.minimized = True
    with pytest.raises(ScreenshotError, match="minimized"):
        rig.workbench.screenshot()
    rig.windows.windows = {}
    with pytest.raises(ScreenshotError, match="no window yet"):
        rig.workbench.screenshot()
