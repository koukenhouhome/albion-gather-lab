"""The chat's input line: closed, open, or nobody knows (Issue #210)."""

import numpy as np
import pytest

from agl_agent.state.chat import (
    CHANNEL_RECT,
    FOLDED_RECT,
    HINT_RECT,
    ChatLine,
    chat_line,
    reference,
)
from agl_agent.state.feature import ClientRect
from agl_contracts import ClientGeometry
from agl_io.capture import Pixels
from agl_io.testing import GEOMETRY, make_frame

INK = 25


def scene() -> Pixels:
    return np.full((GEOMETRY.height, GEOMETRY.width, 4), INK, np.uint8)


def put(pixels: Pixels, rect: ClientRect, name: str, seen_through: float = 0.0) -> None:
    """Draw a reference picture, with some of a noisy scene showing through."""
    noise = np.random.default_rng(7).integers(0, 256, (rect.height, rect.width))
    mixed = reference(name) * (1 - seen_through) + noise * seen_through
    pixels[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width, :3] = mixed.round()[
        ..., None
    ]


def judge(pixels: Pixels, geometry: ClientGeometry = GEOMETRY) -> ChatLine:
    return chat_line(make_frame(1, 0, geometry, pixels=pixels))


@pytest.mark.parametrize("seen_through", [0.0, 0.1])
def test_only_the_hint_shows_that_the_line_is_closed(seen_through: float) -> None:
    pixels = scene()
    put(pixels, CHANNEL_RECT, "chat_channel.png", seen_through)
    assert judge(pixels) is ChatLine.OPEN  # nothing typed yet, and the caret is off
    put(pixels, HINT_RECT, "chat_hint.png", seen_through)
    assert judge(pixels) is ChatLine.CLOSED


def test_half_the_hint_is_not_the_hint() -> None:
    pixels = scene()
    put(pixels, CHANNEL_RECT, "chat_channel.png")
    put(pixels, HINT_RECT, "chat_hint.png")
    pixels[HINT_RECT.y : HINT_RECT.y + HINT_RECT.height, HINT_RECT.x : HINT_RECT.x + 49, :3] = INK
    assert judge(pixels) is ChatLine.OPEN


@pytest.mark.parametrize("seen_through", [0.0, 0.1])
def test_the_folded_chat_is_closed(seen_through: float) -> None:
    pixels = scene()
    put(pixels, FOLDED_RECT, "chat_folded.png", seen_through)
    assert judge(pixels) is ChatLine.CLOSED


def test_without_any_of_them_nobody_knows() -> None:
    assert judge(scene()) is ChatLine.UNKNOWN


def test_another_size_is_not_judged() -> None:
    small = GEOMETRY.model_copy(update={"width": 1280, "height": 720})
    assert judge(np.zeros((720, 1280, 4), np.uint8), small) is ChatLine.UNKNOWN
