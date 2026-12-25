"""Reads a fixed text region only when its picture changes, off the caller's thread (Issue #136).

A perception loop calls `TextReader.read` with the region's picture on every frame. A picture
seen before is answered at once from memory; a new one goes to a worker thread, and the answer is
there on a later call. The caller never waits for the recogniser, so the reader may be used next
to time-critical work (the workbench guard, ADR 0004), though never by it: text takes no part in
deciding whether there is a target or a fight (Issue #127).
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from collections.abc import Callable
from types import TracebackType
from typing import Final, Self

import cv2
import numpy as np

from agl_agent.nodes.detector import BgrImage
from agl_agent.ocr.recognizer import RecognizedText, TextRecognizer

SAME_PICTURE: Final = 40
"""Two pictures of one text differ at most this much in any pixel and channel (0-255).

Measured on the target name plate (docs/trials/2026-12-25-name-ocr.md): the plate is opaque, so
one name gives identical pixels whatever the scene behind it, and two names, even with only two
characters different, differ by more than 100 somewhere."""
MAX_KNOWN: Final = 64
"""Pictures kept; the one not seen for longest goes first."""

_log = logging.getLogger(__name__)

type RecognizerFactory = Callable[[], TextRecognizer]


class TextReader:
    """Reads one region's text; start it with `with TextReader(factory) as reader`."""

    def __init__(
        self,
        factory: RecognizerFactory,
        *,
        same_picture: int = SAME_PICTURE,
        max_known: int = MAX_KNOWN,
    ) -> None:
        """`factory` loads the recogniser; it runs on the worker thread, at the first new
        picture. When it fails, the reader stays usable: it answers from memory only."""
        self._factory = factory
        self._same_picture = same_picture
        self._max_known = max_known
        self._changed = threading.Condition()
        self._known: OrderedDict[int, tuple[BgrImage, RecognizedText | None]] = OrderedDict()
        self._next_key = 0
        self._waiting: BgrImage | None = None
        self._reading: BgrImage | None = None
        self._closed = False
        self._broken = False
        self._error: str | None = None
        self._thread = threading.Thread(target=self._work, name="text-reader", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def close(self, timeout_s: float = 5.0) -> None:
        """Stop the worker; a recognition under way is finished first."""
        with self._changed:
            self._closed = True
            self._waiting = None
            self._changed.notify_all()
        if self._thread.ident is not None:
            self._thread.join(timeout_s)

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def error(self) -> str | None:
        """Why the last picture could not be read, e.g. that the `ocr` group is missing."""
        with self._changed:
            return self._error

    def read(self, image: BgrImage) -> RecognizedText | None:
        """The text in the picture, or None while it is not known (yet).

        Returns at once. Only one picture waits for the worker: a newer one replaces it."""
        with self._changed:
            entry = self._find(image)
            if entry is not None:
                return entry[1]
            if self._closed or self._broken:
                return None
            if self._reading is not None and self._same(self._reading, image):
                self._waiting = None  # back to the picture being read: what waited is outdated
            elif self._waiting is None or not self._same(self._waiting, image):
                self._waiting = image.copy()  # the caller's frame buffer may be reused
                self._changed.notify_all()
            return None

    def remember(self, image: BgrImage, text: RecognizedText) -> None:
        """Teach a picture whose text is known already, e.g. from the monster records."""
        with self._changed:
            self._store(image.copy(), text)

    def wait_idle(self, timeout_s: float) -> bool:
        """Wait until nothing is waiting or being read; False on timeout. For tools and tests."""
        with self._changed:
            return self._changed.wait_for(
                lambda: self._waiting is None and self._reading is None, timeout_s
            )

    def _same(self, a: BgrImage, b: BgrImage) -> bool:
        return a.shape == b.shape and float(cv2.norm(a, b, cv2.NORM_INF)) <= self._same_picture

    def _find(self, image: BgrImage) -> tuple[BgrImage, RecognizedText | None] | None:
        for key in reversed(self._known):  # the latest first: usually the target did not change
            entry = self._known[key]
            if self._same(entry[0], image):
                self._known.move_to_end(key)
                return entry
        return None

    def _store(self, image: BgrImage, text: RecognizedText | None) -> None:
        self._known[self._next_key] = (image, text)
        self._next_key += 1
        while len(self._known) > self._max_known:
            self._known.popitem(last=False)

    def _work(self) -> None:
        recognizer: TextRecognizer | None = None
        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._closed or self._waiting is not None)
                if self._closed or self._waiting is None:
                    return
                image, self._waiting = self._waiting, None
                self._reading = image
            text: RecognizedText | None = None
            error: str | None = None
            try:
                if recognizer is None:
                    recognizer = self._factory()
                text = recognizer.recognize(np.ascontiguousarray(image))
            except Exception as exc:  # whatever goes wrong here must not reach perception
                error = f"{type(exc).__name__}: {exc}"
                _log.warning("cannot read text: %s", error)
            with self._changed:
                self._error = error
                self._reading = None
                if recognizer is None:
                    self._broken = True  # loading failed; it would fail again on every frame
                    self._waiting = None
                else:
                    # A picture that failed is kept too, without text, so it is not tried again.
                    self._store(image, text)
                self._changed.notify_all()
