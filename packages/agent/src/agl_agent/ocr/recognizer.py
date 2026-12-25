"""The text recogniser interface: a small picture of one line of text -> characters (Issue #136).

Plain Python: no ONNX Runtime here, so CI tests everything around the recogniser with a fake one
(`agl_agent.ocr.testing`). The real one is `agl_agent.ocr.ppocr`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from agl_agent.nodes.detector import BgrImage


@dataclass(frozen=True, slots=True)
class RecognizedChar:
    """One entry of the model's character table; a few entries (flags) are two code points."""

    text: str
    confidence: float


@dataclass(frozen=True, slots=True)
class RecognizedText:
    """What one recogniser read in one picture. `characters` is empty when it found no text."""

    characters: tuple[RecognizedChar, ...]
    model: str
    """The model's asset id, e.g. "ppocrv5_mobile_rec"."""
    model_version: str
    """Names the exact weights, e.g. "sha256:da72dc72ca4d"."""

    @property
    def text(self) -> str:
        return "".join(char.text for char in self.characters)

    @property
    def confidence(self) -> float:
        """The least certain character's confidence, 0 without text: a name with one wrong
        character is a wrong name, and an average hides that character (ADR 0015)."""
        return min((char.confidence for char in self.characters), default=0.0)


class TextRecognizer(Protocol):
    """Reads one line of text; the picture holds nothing but that line."""

    @property
    def model(self) -> str: ...

    @property
    def model_version(self) -> str: ...

    def recognize(self, image: BgrImage) -> RecognizedText: ...


type RecognizerFactory = Callable[[], TextRecognizer]
"""Loads a recogniser; it takes about half a second and may fail."""
