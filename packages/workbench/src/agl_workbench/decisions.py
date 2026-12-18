"""The append-only decision log, and the run id that makes frame ids unambiguous (ADR 0012, #44).

One JSON line per `DecisionRecord`, in a file per day under `AGL_DATA_ROOT/decisions/`, written like
the input audit log: append mode, one whole line, flushed to disk before returning. The workbench
writes the record before it hands the intent to the input layer, so a record that cannot be
written stops the input (ADR 0012, decision 6).
"""

import datetime
import os
import secrets
import threading
from pathlib import Path
from typing import Protocol

from agl_contracts import DecisionRecord, dump_record


class DecisionSink(Protocol):
    """Where decision records go. `append` raises `OSError` when the record was not kept."""

    def append(self, record: DecisionRecord) -> None: ...


class DecisionLog:
    """Appends decision records to `<directory>/decisions-YYYYMMDD.jsonl` (local date)."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._lock = threading.Lock()

    def path_for(self, day: datetime.date) -> Path:
        return path_for(self._directory, day)

    def append(self, record: DecisionRecord) -> None:
        line = (dump_record(record) + "\n").encode("utf-8")
        with self._lock:
            self._directory.mkdir(parents=True, exist_ok=True)
            path = self.path_for(datetime.date.today())
            _check_tail(path)
            with path.open("ab") as file:
                file.write(line)
                file.flush()
                os.fsync(file.fileno())


def _check_tail(path: Path) -> None:
    """Refuse to append after a cut-off last line (e.g. a write that failed on a full disk): the
    new record would be glued onto it and neither could be read. A person repairs the file."""
    try:
        with path.open("rb") as file:
            if file.seek(0, os.SEEK_END) == 0:
                return
            file.seek(-1, os.SEEK_END)
            last = file.read(1)
    except FileNotFoundError:
        return
    if last != b"\n":
        raise OSError(f"{path} ends with an incomplete line; repair it before recording more")


def path_for(directory: Path, day: datetime.date) -> Path:
    """The decision file of `day` in `directory`."""
    return directory / f"decisions-{day:%Y%m%d}.jsonl"


class MemoryDecisions:
    """Keeps records in a list; set `fail` to make `append` fail like a full disk. For tests."""

    def __init__(self) -> None:
        self.records: list[DecisionRecord] = []
        self.fail = False
        self._lock = threading.Lock()

    def append(self, record: DecisionRecord) -> None:
        if self.fail:
            raise OSError(28, "No space left on device")
        with self._lock:
            self.records.append(record)


def new_run_id(now: datetime.datetime | None = None) -> str:
    """A readable id for one workbench run, e.g. "20261218-153012-a3f9" (local time)."""
    moment = now or datetime.datetime.now()
    return f"{moment:%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"
