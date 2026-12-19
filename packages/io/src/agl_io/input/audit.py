"""The append-only input audit log (ADR 0004, Issue #6 criterion 6 and decision 8).

One JSON line per `InputAudit` record, in a file per day under `AGL_DATA_ROOT/audit/`. The writer
only ever appends: it opens the file in append mode, writes one whole line and flushes it to disk
before returning, so a crash loses at most the line being written.

A write cut off part-way (e.g. on a full disk) leaves an incomplete last line. Appending after it
would glue the next record onto it and make the day's file unreadable, so the writer refuses to
append, and `check` lets the controller refuse input before sending any (Issue #50).
"""

import datetime
import os
import threading
from pathlib import Path

from agl_contracts import InputAudit, dump_record


def default_audit_dir() -> Path:
    """`AGL_DATA_ROOT/audit` (ADR 0006, 0008: no absolute paths in code)."""
    root = os.environ.get("AGL_DATA_ROOT")
    if not root:
        raise RuntimeError("AGL_DATA_ROOT is not set; it names the data directory (ADR 0006)")
    return Path(root) / "audit"


class AuditLog:
    """Appends audit records to `<directory>/input-YYYYMMDD.jsonl` (local date)."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._lock = threading.Lock()

    def path_for(self, day: datetime.date) -> Path:
        return self._directory / f"input-{day:%Y%m%d}.jsonl"

    def check(self) -> None:
        """Raise `OSError` if today's file cannot be opened for appending (e.g. it is read-only)
        or ends with an incomplete line (see `append`). Free disk space is not checked."""
        with self._lock:
            self._directory.mkdir(parents=True, exist_ok=True)
            path = self.path_for(datetime.date.today())
            with path.open("ab"):  # creates the day's file, writes nothing
                pass
            check_tail(path)

    def append(self, record: InputAudit) -> None:
        """Append one whole line; raise `OSError` instead if the file ends mid-line."""
        line = (dump_record(record) + "\n").encode("utf-8")
        with self._lock:
            self._directory.mkdir(parents=True, exist_ok=True)
            path = self.path_for(datetime.date.today())
            check_tail(path)
            # Binary append mode: every write lands at the end, nothing is ever overwritten.
            with path.open("ab") as file:
                file.write(line)
                file.flush()
                os.fsync(file.fileno())


def check_tail(path: Path) -> None:
    """Raise `OSError` if `path` exists, is not empty and does not end with a newline.

    The same rule as the decision log (`agl_workbench.decisions`, Issue #44): refuse, and let a
    person repair the file, rather than guess which bytes to keep.
    """
    try:
        with path.open("rb") as file:
            if file.seek(0, os.SEEK_END) == 0:
                return
            file.seek(-1, os.SEEK_END)
            last = file.read(1)
    except FileNotFoundError:
        return
    if last != b"\n":
        raise OSError(
            f"{path} ends with an incomplete line (a write was cut off, e.g. on a full disk); "
            "no input is sent until it is repaired: move the text after the last newline out of "
            "the file, keeping it for inspection"
        )


class MemoryAudit:
    """Keeps records in a list; for tests and for callers that forward records elsewhere.

    Set `fail` to make `check` and `append` fail like a full disk or a cut-off last line.
    """

    def __init__(self) -> None:
        self.records: list[InputAudit] = []
        self.fail = False
        self._lock = threading.Lock()

    def check(self) -> None:
        if self.fail:
            raise OSError(28, "No space left on device")

    def append(self, record: InputAudit) -> None:
        if self.fail:
            raise OSError(28, "No space left on device")
        with self._lock:
            self.records.append(record)
