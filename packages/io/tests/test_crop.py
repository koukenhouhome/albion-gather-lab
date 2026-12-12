"""Cropping a captured image to the client area: both backends publish CLIENT_PX frames."""

import numpy as np

from agl_contracts import ClientGeometry, ScreenPoint
from agl_io.capture import crop_to_client
from agl_io.capture.wgc import window_capture_bounds
from agl_io.testing import FakeSystem, FakeWindow, gradient
from agl_io.window import Rect

# A window whose visible frame starts at (90, 20): 8 px border and a 32 px title bar.
FRAME = Rect(left=90, top=20, right=90 + 136, bottom=20 + 120)
CLIENT = ClientGeometry(origin=ScreenPoint(x=98, y=52), width=120, height=80)


def test_crop_maps_client_pixel_zero_to_its_place_in_the_capture() -> None:
    image = gradient(FRAME.height, FRAME.width)

    pixels = crop_to_client(image, FRAME, CLIENT)

    assert pixels is not None
    assert pixels.shape == (80, 120, 4)
    # Client (0, 0) is image (8, 32); gradient stores x in blue and y in green.
    assert (pixels[0, 0, 0], pixels[0, 0, 1]) == (8, 32)
    assert (pixels[79, 119, 0], pixels[79, 119, 1]) == (127, 111)
    assert np.shares_memory(pixels, image)  # a view; the frame source copies once


def test_crop_from_a_whole_monitor() -> None:
    monitor = Rect(left=-1920, top=0, right=0, bottom=1080)
    client = ClientGeometry(origin=ScreenPoint(x=-1000, y=100), width=640, height=360)

    pixels = crop_to_client(gradient(1080, 1920), monitor, client)

    assert pixels is not None
    assert (pixels[0, 0, 0], pixels[0, 0, 1]) == (920 % 256, 100)


def test_crop_refuses_an_image_of_the_wrong_size() -> None:
    assert crop_to_client(gradient(119, 136), FRAME, CLIENT) is None


def test_crop_refuses_a_client_area_outside_the_capture() -> None:
    partly_off = ClientGeometry(origin=ScreenPoint(x=200, y=52), width=120, height=80)

    assert crop_to_client(gradient(FRAME.height, FRAME.width), FRAME, partly_off) is None


def window_system(frame: Rect | None, outer: Rect | None) -> FakeSystem:
    client = Rect(98, 52, 98 + 120, 52 + 80)
    return FakeSystem(windows={1: FakeWindow(pid=1, client=client, frame=frame, outer=outer)})


def test_wgc_bounds_prefer_the_visible_frame() -> None:
    outer = Rect(83, 20, 83 + 150, 20 + 127)  # with the invisible resize border

    assert window_capture_bounds(window_system(FRAME, outer), 1, 136, 120) == FRAME
    assert window_capture_bounds(window_system(FRAME, outer), 1, 150, 127) == outer


def test_wgc_bounds_of_a_borderless_window_are_the_client_area() -> None:
    client = Rect(98, 52, 98 + 120, 52 + 80)

    assert window_capture_bounds(window_system(None, None), 1, 120, 80) == client


def test_wgc_bounds_unknown_while_resizing() -> None:
    assert window_capture_bounds(window_system(FRAME, None), 1, 300, 200) is None
