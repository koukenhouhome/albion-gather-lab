"""Frames the user marked as misjudged on the live page (Issue #79).

The user picks what the screen really was; the frame goes to disk as a lossless PNG and the row to
a table, `<flags root>/<run_id>/f<frame_id>.png` and `flags.csv`. This is raw material: nothing
here touches a dataset. After a review, rows are picked into a tuning set by hand (never into a
holdout set, which must not be used to adjust the elements; ADR 0012, decision 8), so the columns
that `labels.csv` and `index.csv` have too (`file`, `expected`, `note`, `frame_id`,
`captured_local`) carry the same names and formats (`agl_agent.state_eval.labels`).

A frame marked twice has two rows; the later one is the correction. Nothing is ever deleted here:
the size limit of the frames directory (`evidence.clean_up`) does not cover the flags.
"""

import contextlib
import csv
import io
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final

from agl_contracts import LayerResult
from agl_io.capture import Frame
from agl_workbench.evidence import FrameStore
from agl_workbench.recorder import MAX_NOTE_CHARS, NO_TARGET, Targets

FLAGS_FILE: Final = "flags.csv"
FLAG_COLUMNS: Final = (
    "file",
    "run_id",
    "frame_id",
    "captured_local",
    "flagged_local",
    "tree_version",
    "judged",
    "expected",
    "note",
)
UNDECIDED: Final = "unknown"


class FlagError(ValueError):
    """The mark cannot be saved as asked; the message says why. Nothing was written."""


@dataclass(frozen=True, slots=True)
class Flag:
    """One row of `flags.csv`."""

    file: str
    run_id: str
    frame_id: int
    captured_local: str
    """Local wall-clock time without offset, to the millisecond, as in a dataset's `index.csv`."""
    flagged_local: str
    tree_version: int
    judged: str
    """What the tree concluded, from the client layer down, with `unknown` where it stopped."""
    expected: str
    """What the user says it was: a path as in `labels.csv`, or `none`."""
    note: str


def leaf_states(targets: Targets) -> tuple[str, ...]:
    """The state paths a frame can be labelled with: those with no layer below them."""
    return tuple(
        path
        for path in targets.states
        if not any(other.startswith(f"{path}/") for other in targets.states)
    )


def judged_path(path: Sequence[LayerResult]) -> str:
    """The tree's conclusion in the format of `expected`: without the window layer."""
    return "/".join(layer.state or UNDECIDED for layer in path[1:])


def local_text(moment: datetime) -> str:
    return moment.replace(tzinfo=None).isoformat(timespec="milliseconds")


class FlagStore:
    """The marks of one workbench run. Thread-safe."""

    def __init__(self, root: Path, run_id: str, targets: Targets) -> None:
        self.states = leaf_states(targets)
        self._frames = FrameStore(root, run_id)
        self._write_lock = threading.Lock()
        """Held while a PNG and its row are written (some tenths of a second)."""
        self._lock = threading.Lock()
        """Guards `_saved` only, so that `recent` never waits for the disk."""
        self._saved: list[Flag] = []

    @property
    def directory(self) -> Path:
        return self._frames.run_dir

    def recent(self, count: int) -> tuple[Flag, ...]:
        """The last marks of this run, newest first."""
        with self._lock:
            return tuple(reversed(self._saved[-count:]))

    def check(self, expected: str, note: str) -> str:
        """The note as it will be written; `FlagError` when the values cannot be saved."""
        note = " ".join(note.split())  # one line, so that a row is a line
        if expected != NO_TARGET and expected not in self.states:
            raise FlagError("请选择正确的状态")
        if expected == NO_TARGET and not note:
            raise FlagError(f"选 {NO_TARGET} 时要写备注，说明画面是什么")
        if len(note) > MAX_NOTE_CHARS:
            raise FlagError(f"备注最多 {MAX_NOTE_CHARS} 个字")
        return note

    def save(
        self,
        frame: Frame,
        *,
        judged: str,
        tree_version: int,
        captured: datetime,
        flagged: datetime,
        expected: str,
        note: str,
    ) -> Flag:
        """Write the PNG, then its row. Raises `FlagError` or, when the disk refuses, `OSError`;
        a PNG without a row is taken away again."""
        note = self.check(expected, note)
        frame_id = frame.meta.frame_id
        path = self._frames.frame_path(frame_id)
        flag = Flag(
            file=path.name,
            run_id=self._frames.run_id,
            frame_id=frame_id,
            captured_local=local_text(captured),
            flagged_local=local_text(flagged),
            tree_version=tree_version,
            judged=judged,
            expected=expected,
            note=note,
        )
        with self._write_lock:
            new = not path.exists()
            self._frames.save_frame(frame)
            try:
                self._append(flag)
            except OSError:
                if new:
                    path.unlink(missing_ok=True)
                raise
            with self._lock:
                self._saved.append(flag)
        return flag

    def _append(self, flag: Flag) -> None:
        """Add the row, whole or not at all: a cut-off one would swallow the next."""
        table = self.directory / FLAGS_FILE
        size = table.stat().st_size if table.exists() else 0
        text = io.StringIO()
        writer = csv.writer(text, lineterminator="\n")
        if size == 0:
            writer.writerow(FLAG_COLUMNS)
        writer.writerow([getattr(flag, column) for column in FLAG_COLUMNS])
        try:
            append_bytes(table, text.getvalue().encode("utf-8"))
        except OSError:
            with contextlib.suppress(OSError):
                os.truncate(table, size)
            raise


def append_bytes(path: Path, data: bytes) -> None:
    with path.open("ab") as file:
        file.write(data)
