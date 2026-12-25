"""The Esc menu on real recordings: a shaded rock is not the menu, an opening menu is (Issue #169).

Reads `recordings/i46`, `i60` and `i142` from `AGL_DATA_ROOT`; skipped where the recordings are not
on disk (CI). The open menu, with the pointer on a line and with a target selected, is covered by
`test_screen_layers_real.py`.
"""

import os
from pathlib import Path

import pytest

from agl_agent.state import OCCLUDED, OPERABLE, classify_frame, load_frame

ROOT = os.environ.get("AGL_DATA_ROOT")
RECORDINGS = Path(ROOT or ".") / "recordings"


def states(file: str) -> tuple[str, ...]:
    path = RECORDINGS / file
    if not ROOT or not path.is_file():
        pytest.skip(f"recordings/{file} is not in AGL_DATA_ROOT")
    return classify_frame(load_frame(path, 1)).states


@pytest.mark.parametrize("number", [432, 440, 450, 456, 470, 490, 510])
def test_a_shaded_rock_is_not_the_menu(number: int) -> None:
    assert states(f"i142/s27-06/s27-06-{number:05d}.png")[-1] == OPERABLE


@pytest.mark.parametrize(
    "file",
    [
        "i46/s6-06/20261220-011758-568-s6-06-0048.png",
        "i60/s11-01/20261220-170351-973-s11-01-3639.png",
        "i60/v4-01/20261222-212933-136-v4-01-0918.png",
    ],
)
def test_the_menu_is_seen_while_it_opens(file: str) -> None:
    assert states(file)[-1] == OCCLUDED
