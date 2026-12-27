"""What moves while the character stands, on drawn frames (Issue #208)."""

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from agl_agent.motion import FRAME_SIZE, Shift
from agl_agent.movers import Mover, Movers, MoverWatch, Unknown, Why
from agl_agent.movers.evaluate import Label, evaluate, main, match
from agl_agent.movers.watch import KEEP_S, YIELD_TEXT
from agl_contracts import ClientBox

type Pixels = NDArray[np.uint8]

STANDS = Shift(0.0, 0.0)
TICK_S = 0.25


def _ground() -> Pixels:
    width, height = FRAME_SIZE
    noise = np.random.default_rng(1).integers(90, 130, (height // 8, width // 8, 3), dtype=np.uint8)
    return np.asarray(cv2.resize(noise, FRAME_SIZE), dtype=np.uint8)


GROUND = _ground()


def _frame(*boxes: tuple[int, int, int, int]) -> Pixels:
    """The ground with something dark in each box."""
    frame = GROUND.copy()
    for x1, y1, x2, y2 in boxes:
        frame[y1:y2, x1:x2] = 20
    return frame


def _show(watch: MoverWatch, frames: list[Pixels], start_s: float = 0.0) -> Movers | Unknown:
    answer: Movers | Unknown = Unknown(Why.FIRST_FRAMES)
    for number, frame in enumerate(frames):
        answer = watch.see(frame, STANDS, start_s + number * TICK_S)
    return answer


def _walk(count: int, x: int = 400, step: int = 30) -> list[Pixels]:
    return [_frame((x + i * step, 300, x + 60 + i * step, 400)) for i in range(count)]


def _found(answer: Movers | Unknown) -> tuple[Mover, ...]:
    assert isinstance(answer, Movers)
    return answer.found


def test_something_that_walks_is_boxed_where_it_was_in_the_frame_before_the_newest() -> None:
    (mover,) = _found(_show(MoverWatch(), _walk(8)))
    x = 400 + 6 * 30
    assert mover.box.x2 == pytest.approx(x + 60, abs=6)
    assert mover.box.y1 == pytest.approx(300, abs=6)
    assert mover.box.y2 == pytest.approx(400, abs=6)
    assert mover.confidence == 1.0
    assert mover.idle_s == 0.0


def test_the_box_does_not_grow_with_the_way_it_walks() -> None:
    (mover,) = _found(_show(MoverWatch(), _walk(12, step=60)))
    assert mover.box.x2 - mover.box.x1 < 300  # it has walked 660


def test_the_answer_says_which_frame_it_describes() -> None:
    answer = _show(MoverWatch(), _walk(8))
    assert isinstance(answer, Movers)
    assert answer.at_s == 6 * TICK_S


def test_one_flash_on_the_first_look_is_not_certain() -> None:
    flash = _frame((400, 300, 460, 400))
    (mover,) = _found(_show(MoverWatch(), [GROUND, flash, GROUND]))
    assert mover.confidence == 0.25


def test_nothing_moves_is_an_empty_answer() -> None:
    assert _found(_show(MoverWatch(), [GROUND] * 4)) == ()


def test_a_thing_that_only_appears_is_not_a_mover() -> None:
    """It differs from the frame before, not from the one after."""
    still = _frame((400, 300, 460, 400))
    assert _found(_show(MoverWatch(), [GROUND, GROUND, still, still, still])) == ()


def test_the_first_two_frames_say_nothing() -> None:
    watch = MoverWatch()
    assert watch.see(GROUND, None, 0.0) == Unknown(Why.FIRST_FRAMES)
    assert watch.see(GROUND, STANDS, 0.25) == Unknown(Why.FIRST_FRAMES)
    assert _found(watch.see(GROUND, STANDS, 0.5)) == ()


@pytest.mark.parametrize("shift", [Shift(5.0, 0.0), None])
def test_walking_is_unknown_and_forgets_what_moved(shift: Shift | None) -> None:
    watch = MoverWatch()
    assert _found(_show(watch, _walk(6)))
    assert watch.see(GROUND, shift, 1.5) == Unknown(Why.WALKING)
    assert watch.see(GROUND, STANDS, 1.75) == Unknown(Why.FIRST_FRAMES)
    assert _found(watch.see(GROUND, STANDS, 2.0)) == ()


def test_frames_too_far_apart_are_not_compared() -> None:
    watch = MoverWatch()
    assert _found(_show(watch, _walk(6)))
    assert watch.see(GROUND, STANDS, 5.0) == Unknown(Why.GAP)
    assert watch.see(GROUND, STANDS, 5.25) == Unknown(Why.FIRST_FRAMES)


def test_another_size_is_unknown() -> None:
    small = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert MoverWatch().see(small, STANDS, 0.0) == Unknown(Why.WRONG_SIZE)


def test_the_screens_own_parts_and_the_yield_text_are_not_movers() -> None:
    minimap = (1700, 850, 1760, 910)
    x1, y1, _, _ = YIELD_TEXT
    text = (x1 + 20, y1 + 40, x1 + 80, y1 + 70)
    for box in (minimap, text):
        frames = [_frame(box) if i % 2 else GROUND for i in range(8)]
        assert _found(_show(MoverWatch(), frames)) == (), box


def test_two_things_are_told_apart_and_the_busier_one_comes_first() -> None:
    def both(i: int) -> Pixels:
        busy = (400 + 30 * i, 300, 460 + 30 * i, 400)
        lazy = (1300, 500, 1360, 600 + (20 if i == 5 else 0))
        return _frame(busy, lazy)

    first, second = _found(_show(MoverWatch(), [both(i) for i in range(8)]))
    assert first.box.x1 < 900 < second.box.x1
    assert first.confidence > second.confidence
    assert second.idle_s == pytest.approx(TICK_S)


def test_what_stops_is_kept_for_a_while_then_forgotten() -> None:
    watch = MoverWatch()
    walk = _walk(6)
    assert _found(_show(watch, walk))
    ticks = int(KEEP_S / TICK_S)
    rest = [walk[-1]] * (ticks - 2)
    (mover,) = _found(_show(watch, rest, 6 * TICK_S))
    assert mover.idle_s > 1.0
    late = [walk[-1]] * 5
    assert _found(_show(watch, late, (6 + ticks - 2) * TICK_S)) == ()


def _mover(x: int, y: int, confidence: float = 1.0) -> Mover:
    return Mover(ClientBox(x1=x - 10, y1=y - 10, x2=x + 10, y2=y + 10), confidence, 0.0)


def test_a_result_finds_one_label_and_a_doubtful_one_does_not_count() -> None:
    a = Label(ClientBox(x1=100, y1=100, x2=200, y2=200), "creature")
    b = Label(ClientBox(x1=180, y1=100, x2=300, y2=200), "creature")
    near, both, away = _mover(110, 150), _mover(190, 150), _mover(600, 600)
    assert match([near, both, away], [a, b]) == ([a, b], [away])
    assert match([_mover(110, 150), _mover(120, 150)], [a]) == ([a], [])
    assert match([_mover(150, 150, 0.2), _mover(600, 600, 0.2)], [a]) == ([], [])


def test_a_dataset_is_scored(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "clips.csv").write_text(
        "clip,recording,last_frame,light,used,why_not\n0,r,x,day,1,\n1,r,x,night,1,\n2,r,x,day,0,login\n"
    )
    (tmp_path / "boxes.csv").write_text(
        "clip,x1,y1,x2,y2,kind\n0,560,300,640,400,creature\n0,1300,300,1360,400,creature\n"
        "1,10,300,70,400,unsure\n"
    )
    for name in ("clip00", "clip01"):
        folder = tmp_path / name
        folder.mkdir()
        with (folder / "frames.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["file", "monotonic_ns"])
            for i, frame in enumerate(_walk(8)):
                cv2.imwrite(str(folder / f"{i}.png"), frame)
                writer.writerow([f"{i}.png", int(i * TICK_S * 1e9)])
    score = evaluate(tmp_path)
    assert score.found == {("day", "creature"): 1}
    assert score.labelled["day", "creature"] == 2
    assert (score.false["day"], score.false["night"]) == (0, 1)
    assert main([str(tmp_path), "--misses"]) == 0
    out = capsys.readouterr().out
    assert "creature: 1/2 found (50%)" in out
    assert "clip00 missed creature (1300, 300, 1360, 400)" in out
