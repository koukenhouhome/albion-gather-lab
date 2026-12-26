"""What the mouse pointer says lies under it (Issue #201)."""

import numpy as np
import pytest

from agl_agent.policy.pointer import Under, pointer_over, what_is_under

KNOWN = [Under.GROUND, Under.RESOURCE, Under.ENEMY]


@pytest.mark.parametrize("under", KNOWN)
def test_each_of_the_games_pointers_is_told(under: Under) -> None:
    assert what_is_under(pointer_over(under)) is under


@pytest.mark.parametrize("under", KNOWN)
def test_a_pointer_that_is_a_little_or_a_lot_different_is_unknown(under: Under) -> None:
    picture = pointer_over(under)
    assert what_is_under(np.roll(picture, 3, axis=1)) is Under.UNKNOWN
    larger = picture.copy()
    larger[40, 40] = 255
    assert what_is_under(larger) is Under.UNKNOWN


def test_no_pointer_or_an_empty_one_is_unknown() -> None:
    assert what_is_under(None) is Under.UNKNOWN
    assert what_is_under(np.zeros((64, 64, 3), np.uint8)) is Under.UNKNOWN
    assert what_is_under(np.zeros((16, 16, 3), np.uint8)) is Under.UNKNOWN
