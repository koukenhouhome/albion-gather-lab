"""A fake text recogniser for tests without the `ocr` dependency group (Issue #136)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from agl_agent.nodes.detector import BgrImage
from agl_agent.ocr.recognizer import RecognizedChar, RecognizedText


def reading(text: str, confidence: float = 0.99) -> RecognizedText:
    """A reading as the fake recogniser returns it, every character equally certain."""
    return RecognizedText(
        characters=tuple(RecognizedChar(char, confidence) for char in text),
        model="fake_ocr",
        model_version="1",
    )


@dataclass
class FakeTextRecognizer:
    """Reads every picture with `read` and remembers the pictures it was given."""

    read: Callable[[BgrImage], str] = lambda image: "text"
    model: str = "fake_ocr"
    model_version: str = "1"
    seen: list[BgrImage] = field(default_factory=lambda: [])

    def recognize(self, image: BgrImage) -> RecognizedText:
        self.seen.append(image)
        return reading(self.read(image))
