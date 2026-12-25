"""`TextReader` reads a picture once, off the caller's thread (Issue #136, criteria 4 and 5)."""

import threading

import numpy as np
import pytest

from agl_agent.nodes.detector import BgrImage
from agl_agent.ocr import OcrGroupMissingError, RecognizedText, TextReader, TextRecognizer
from agl_agent.ocr.testing import FakeTextRecognizer, reading

WAIT_S = 5.0


def picture(value: int, size: tuple[int, int] = (18, 108)) -> BgrImage:
    return np.full((*size, 3), value, dtype=np.uint8)


def by_brightness(image: BgrImage) -> str:
    return f"name-{int(image[0, 0, 0])}"


class HeldRecognizer(FakeTextRecognizer):
    """Reads nothing until it is released, so a test controls what happens meanwhile."""

    def __init__(self) -> None:
        super().__init__(read=by_brightness)
        self.entered = threading.Semaphore(0)
        self.release = threading.Semaphore(0)
        self.threads: set[int] = set()

    def recognize(self, image: BgrImage) -> RecognizedText:
        self.threads.add(threading.get_ident())
        self.entered.release()
        assert self.release.acquire(timeout=WAIT_S)
        return super().recognize(image)


def test_a_new_picture_is_read_once_and_then_answered_from_memory() -> None:
    fake = FakeTextRecognizer(read=by_brightness)
    with TextReader(lambda: fake) as reader:
        assert reader.read(picture(10)) is None
        assert reader.wait_idle(WAIT_S)
        for _ in range(20):
            found = reader.read(picture(10))
            assert found is not None
            assert found.text == "name-10"
    assert len(fake.seen) == 1


def test_a_changed_picture_is_read_and_the_first_is_still_known() -> None:
    fake = FakeTextRecognizer(read=by_brightness)
    with TextReader(lambda: fake) as reader:
        for value in (10, 200, 10, 200):
            reader.read(picture(value))
            assert reader.wait_idle(WAIT_S)
        found = reader.read(picture(200))
        assert found is not None
        assert found.text == "name-200"
    assert len(fake.seen) == 2


def test_small_differences_are_the_same_picture_and_a_changed_stroke_is_not() -> None:
    fake = FakeTextRecognizer(read=by_brightness)
    with TextReader(lambda: fake) as reader:
        reader.read(picture(10))
        assert reader.wait_idle(WAIT_S)
        assert reader.read(picture(12)) is not None
        stroke = picture(10)
        stroke[5, 50:53] = 120  # three pixels of another character
        assert reader.read(stroke) is None
        assert reader.read(picture(10, size=(18, 90))) is None


def test_the_caller_never_waits_and_only_the_newest_picture_queues() -> None:
    held = HeldRecognizer()
    with TextReader(lambda: held) as reader:
        assert reader.read(picture(10)) is None
        assert held.entered.acquire(timeout=WAIT_S)  # 10 is being read now
        for value in (60, 110, 160):  # each replaces the one before
            assert reader.read(picture(value)) is None
        held.release.release(2)
        assert reader.wait_idle(WAIT_S)
        assert [by_brightness(image) for image in held.seen] == ["name-10", "name-160"]
    assert threading.get_ident() not in held.threads


def test_going_back_to_the_picture_being_read_drops_the_queued_one() -> None:
    held = HeldRecognizer()
    with TextReader(lambda: held) as reader:
        reader.read(picture(10))
        assert held.entered.acquire(timeout=WAIT_S)
        reader.read(picture(110))
        reader.read(picture(10))
        held.release.release(2)
        assert reader.wait_idle(WAIT_S)
        assert len(held.seen) == 1


def test_the_picture_is_copied_before_the_caller_reuses_its_buffer() -> None:
    held = HeldRecognizer()
    with TextReader(lambda: held) as reader:
        reader.read(picture(10))
        assert held.entered.acquire(timeout=WAIT_S)
        buffer = picture(110)
        reader.read(buffer)
        buffer[:] = 0
        held.release.release(2)
        assert reader.wait_idle(WAIT_S)
        found = reader.read(picture(110))
        assert found is not None
        assert found.text == "name-110"


def test_a_picture_with_a_known_text_is_never_sent_to_the_recogniser() -> None:
    fake = FakeTextRecognizer(read=by_brightness)
    with TextReader(lambda: fake) as reader:
        reader.remember(picture(10), reading("known"))
        found = reader.read(picture(10))
        assert found is not None
        assert found.text == "known"
    assert fake.seen == []


def test_the_picture_not_seen_for_longest_is_forgotten_first() -> None:
    fake = FakeTextRecognizer(read=by_brightness)
    with TextReader(lambda: fake, max_known=2) as reader:
        reader.remember(picture(10), reading("a"))
        reader.remember(picture(110), reading("b"))
        assert reader.read(picture(10)) is not None
        reader.remember(picture(210), reading("c"))
        assert reader.read(picture(10)) is not None
        assert reader.read(picture(110)) is None


def test_without_the_dependency_group_nothing_is_read_and_nothing_breaks(
    caplog: pytest.LogCaptureFixture,
) -> None:
    loads: list[int] = []

    def missing() -> TextRecognizer:
        loads.append(1)
        raise OcrGroupMissingError("run through `uv run --group ocr`")

    with TextReader(missing) as reader:
        for value in (10, 110, 210):
            assert reader.read(picture(value)) is None
            assert reader.wait_idle(WAIT_S)
        assert reader.error is not None
        assert "--group ocr" in reader.error
        reader.remember(picture(10), reading("known"))
        assert reader.read(picture(10)) is not None
    assert len(loads) == 1  # not tried again on every frame
    assert "cannot read text" in caplog.text


def test_a_picture_that_fails_is_not_tried_again_and_the_next_one_is_read() -> None:
    def read(image: BgrImage) -> str:
        if image[0, 0, 0] == 10:
            raise RuntimeError("inference failed")
        return by_brightness(image)

    fake = FakeTextRecognizer(read=read)
    with TextReader(lambda: fake) as reader:
        for _ in range(3):
            assert reader.read(picture(10)) is None
            assert reader.wait_idle(WAIT_S)
        assert len(fake.seen) == 1
        assert reader.error == "RuntimeError: inference failed"
        reader.read(picture(110))
        assert reader.wait_idle(WAIT_S)
        assert reader.read(picture(110)) is not None
        assert reader.error is None


def test_a_closed_reader_answers_from_memory_only() -> None:
    fake = FakeTextRecognizer(read=by_brightness)
    reader = TextReader(lambda: fake)
    reader.start()
    reader.read(picture(10))
    assert reader.wait_idle(WAIT_S)
    reader.close()
    assert reader.read(picture(10)) is not None
    assert reader.read(picture(110)) is None
    assert len(fake.seen) == 1
