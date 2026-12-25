"""Reading the numbers on the bars from drawn lines (Issue #135, criteria 1, 2 and 4).

The lines are put together from the characters of the reference lines, so this runs without data;
the numbers in real frames are checked in `test_combat_real.py`.
"""

import itertools

import numpy as np
import pytest
from numpy.typing import NDArray

from agl_agent.state.combat.figures import (
    LINE_SIZE,
    TEXT_CENTRE,
    Figures,
    Line,
    cut_characters,
    read_figures,
    reference_lines,
)
from agl_agent.state.combat.gauge import MAXIMUM_LOOKS, REPAIRED, Bar, GaugeMemory, judge
from agl_contracts import GaugeProblem

CHARACTERS = cut_characters(reference_lines())
FILL = 40
"""The least channel of the red and the blue fill."""


def draw(text: str, *, empty_from: int | None = None, empty: int = 150, shift: int = 0) -> Line:
    """The text centred on a filled bar. From column `empty_from` on the bar is empty and the scene
    shows through with the least channel `empty`."""
    width, height = LINE_SIZE
    line: NDArray[np.float32] = np.full((height, width), FILL, dtype=np.float32)
    if empty_from is not None:
        line[:, empty_from:] = empty
    # Two pixels to each side of the slash and one between figures, as in the game; the pictures
    # have a margin of one pixel on each side.
    pictures = [CHARACTERS[character][0] for character in text]
    gaps = [3 if "/" in pair else 1 for pair in itertools.pairwise(text)]
    total = sum(p.shape[1] - 2 for p in pictures) + sum(gaps)
    x = round(TEXT_CENTRE - total / 2) + shift
    for picture, gap in zip(pictures, [*gaps, 0], strict=True):
        part = np.s_[:, x - 1 : x - 1 + picture.shape[1]]
        line[part] = np.maximum(line[part], np.where(picture > 90, picture, 0))
        x += picture.shape[1] - 2 + gap
    return line.astype(np.uint8)


def bar(text: str, filled: float = 1.0, *, centre: float = TEXT_CENTRE, hole: int = 3) -> Bar:
    """A bar on which `text` was read."""
    return Bar(Figures(text, 0.95, centre, hole), (filled, filled))


@pytest.mark.parametrize(("text", "line"), reference_lines(), ids=[t for t, _ in reference_lines()])
def test_every_reference_line_reads_as_its_text(text: str, line: Line) -> None:
    figures = read_figures(line)
    assert figures is not None
    assert figures.text == text
    assert figures.likeness > 0.9
    assert abs(figures.centre - TEXT_CENTRE) <= 1.5


def test_every_character_has_a_picture() -> None:
    assert set(CHARACTERS) == set("0123456789/")


@pytest.mark.parametrize("text", ["2305/2305", "7/1302", "1846/9075", "0/543", "68/68"])
def test_numbers_never_seen_before_are_read(text: str) -> None:
    figures = read_figures(draw(text))
    assert figures is not None
    assert figures.text == text


@pytest.mark.parametrize("empty", [20, 90, 150], ids=["night", "dusk", "sunlit-sand"])
@pytest.mark.parametrize("text", ["62/543", "130/480", "915/1302"])
def test_the_end_of_the_fill_under_the_text(text: str, empty: int) -> None:
    """The fill ends where the numbers say, and then at every place under the text, which no real
    bar shows. The drawn figures lack the dark outline that sets them off in the game, so against
    bright sand one may be lost, but then the line is unknown and never another number. 62/543 and
    130/480 are the two whose slash the first trial lost (#135)."""
    current, maximum = (int(number) for number in text.split("/"))
    share = current / maximum
    unknown = 0
    for x in range(20, 90):
        gauge = judge(Bar(read_figures(draw(text, empty_from=x, empty=empty)), (share, share)))
        if gauge.known:
            assert (gauge.current, gauge.maximum) == (current, maximum), x
        else:
            unknown += 1
    assert unknown <= (20 if empty == 150 else 0)


def test_a_line_without_text_is_not_read() -> None:
    blank = np.full((LINE_SIZE[1], LINE_SIZE[0]), FILL, dtype=np.uint8)
    assert read_figures(blank) is None
    assert judge(Bar(None, (1.0, 1.0))).problem is GaugeProblem.NOT_READ


def test_a_line_of_another_size_is_refused() -> None:
    with pytest.raises(ValueError, match="a line is"):
        read_figures(np.zeros((13, 50), dtype=np.uint8))


# --- what is believed (criterion 2) -----------------------------------------------------------


def test_a_good_line_gives_both_numbers_and_the_likeness() -> None:
    gauge = judge(bar("2278/2307", 0.98))
    assert (gauge.current, gauge.maximum, gauge.confidence) == (2278, 2307, 0.95)
    assert gauge.problem is None


@pytest.mark.parametrize(
    ("seen", "problem"),
    [
        (bar("62543", 0.114), GaugeProblem.BAD_FORMAT),
        (bar("130480", 0.27), GaugeProblem.BAD_FORMAT),
        (bar("62/", 0.114), GaugeProblem.BAD_FORMAT),
        (bar("1/2/3", 0.5), GaugeProblem.BAD_FORMAT),
        (bar("012/351", 0.03), GaugeProblem.BAD_FORMAT),
        (bar("543/62", 1.0), GaugeProblem.OVER_MAXIMUM),
        (bar("62/543", 0.4), GaugeProblem.BAR_DISAGREES),
        (bar("307/2307", 0.13, centre=TEXT_CENTRE + 4), GaugeProblem.OFF_CENTRE),
        (bar("62/43", 0.114, hole=8), GaugeProblem.HOLE),
    ],
    ids=lambda v: v.figures.text if isinstance(v, Bar) and v.figures else str(v),
)
def test_a_line_that_does_not_add_up_is_unknown(seen: Bar, problem: GaugeProblem) -> None:
    gauge = judge(seen)
    assert (gauge.problem, gauge.current, gauge.maximum) == (problem, None, None)
    assert seen.figures is not None
    assert gauge.text == seen.figures.text


@pytest.mark.parametrize(
    ("text", "filled", "current", "maximum"),
    [("62543", 0.114, 62, 543), ("130480", 0.27, 130, 480)],
)
def test_a_missed_slash_is_repaired_when_the_maximum_is_known(
    text: str, filled: float, current: int, maximum: int
) -> None:
    gauge = judge(bar(text, filled), known_maximum=maximum)
    assert (gauge.current, gauge.maximum) == (current, maximum)
    assert gauge.confidence == round(0.95 * REPAIRED, 3)
    assert judge(bar(text, filled), known_maximum=999).problem is GaugeProblem.BAD_FORMAT
    # Repaired or not, the bar has to agree.
    assert judge(bar(text, 0.9), known_maximum=maximum).problem is GaugeProblem.BAR_DISAGREES


def test_a_creature_without_energy_has_none() -> None:
    gauge = judge(bar("0/0", 0.0))
    assert (gauge.current, gauge.maximum, gauge.problem) == (0, 0, None)


def test_the_end_of_the_fill_under_a_figure_leaves_room() -> None:
    assert judge(Bar(bar("360/480").figures, (0.62, 0.78))).current == 360


# --- the maximum across looks --------------------------------------------------------------------


def test_a_new_maximum_has_to_be_read_several_times() -> None:
    memory = GaugeMemory()
    looks = [memory.look(bar("2307/2307")) for _ in range(MAXIMUM_LOOKS)]
    assert [g.problem for g in looks[:-1]] == [GaugeProblem.NEW_MAXIMUM] * (MAXIMUM_LOOKS - 1)
    assert looks[-1].current == 2307
    assert memory.maximum == 2307


def test_a_maximum_misread_once_is_not_used() -> None:
    memory = GaugeMemory()
    for _ in range(MAXIMUM_LOOKS):
        memory.look(bar("2307/2307"))
    assert memory.look(bar("2307/2387", 0.97)).problem is GaugeProblem.NEW_MAXIMUM
    assert memory.look(bar("2307/2307")).current == 2307
    assert memory.look(bar("2307/2387", 0.97)).problem is GaugeProblem.NEW_MAXIMUM
    assert memory.maximum == 2307


def test_changing_back_to_an_earlier_maximum_counts_at_once() -> None:
    memory = GaugeMemory()
    for text in ("352/352", "319/319"):
        for _ in range(MAXIMUM_LOOKS):
            memory.look(bar(text))
    assert memory.look(bar("352/352")).current == 352
    memory.forget()
    assert memory.look(bar("352/352")).problem is GaugeProblem.NEW_MAXIMUM


def test_the_memory_repairs_with_the_maximum_it_believes() -> None:
    memory = GaugeMemory()
    assert memory.look(bar("62543", 0.114)).problem is GaugeProblem.BAD_FORMAT
    for _ in range(MAXIMUM_LOOKS):
        memory.look(bar("230/543", 0.42))
    assert memory.look(bar("62543", 0.114)).current == 62
