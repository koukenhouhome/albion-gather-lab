"""Checked readings of names, each picture read once (Issue #127, ADR 0015).

Runs on the archive's own thread: reading a new name takes about 0.2 s, and loading the model half a
second. The name plate is opaque, so a known picture is answered from memory.
"""

import sys
from collections.abc import Callable
from typing import Final

from agl_agent.ocr import CheckedName, TextRecognizer, check_name
from agl_workbench.archive.evidence import Picture

MAX_KNOWN: Final = 128
"""Pictures whose reading is kept; the one not asked for longest goes first."""

type RecognizerFactory = Callable[[], TextRecognizer]


class NameReader:
    """Not thread-safe; `problem` may be read from any thread."""

    def __init__(self, factory: RecognizerFactory | None, no_factory: str = "") -> None:
        """`factory` loads the recogniser at the first `load` or `read`; without one no name is ever
        read, for the reason `no_factory`."""
        self._factory = factory
        self._recognizer: TextRecognizer | None = None
        self._known: list[tuple[Picture, CheckedName | None]] = []
        """The one asked for last at the end."""
        self.problem: str | None = no_factory if factory is None else None
        """Why names cannot be read, or why the last one could not; None while all is well."""

    def load(self) -> bool:
        """Load the recogniser now, so that the first target does not have to wait for it. A model
        that cannot be loaded is not tried again: that would fail the same way every time."""
        factory, self._factory = self._factory, None
        if factory is not None:
            try:
                self._recognizer = factory()
            except Exception as error:  # whatever it is, only the names are missing
                self.problem = f"{type(error).__name__}: {error}"
                print(f"archive: names cannot be read: {self.problem}", file=sys.stderr, flush=True)
        return self._recognizer is not None

    def read(self, picture: Picture) -> CheckedName | None:
        """The name in the picture; None when it cannot be read at all."""
        for index in reversed(range(len(self._known))):
            if self._known[index][0].like(picture):
                self._known.append(self._known.pop(index))
                return self._known[-1][1]
        if not self.load() or self._recognizer is None:
            return None
        name: CheckedName | None = None
        try:
            name = check_name(self._recognizer, picture.pixels)
            self.problem = None
        except Exception as error:
            self.problem = f"{type(error).__name__}: {error}"
            print(f"archive: a name was not read: {self.problem}", file=sys.stderr, flush=True)
        self._known.append((picture, name))  # a failure too, or every look would try again
        del self._known[:-MAX_KNOWN]
        return name
