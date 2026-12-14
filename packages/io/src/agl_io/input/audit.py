"""The append-only input audit log (ADR 0004, Issue #6 criterion 6 and decision 8).

One JSON line per `InputAudit` record, in a file per day under `AGL_DATA_ROOT/audit/`. The writer
only ever appends: it opens the file in append mode, writes one whole line and flushes it to disk
before returning, so a crash loses at most the line being written.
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

    def append(self, record: InputAudit) -> None:
        line = (dump_record(record) + "\n").encode("utf-8")
        with self._lock:
            self._directory.mkdir(parents=True, exist_ok=True)
            # Binary append mode: every write lands at the end, nothing is ever overwritten.
            with self.path_for(datetime.date.today()).open("ab") as file:
                file.write(line)
                file.flush()
                os.fsync(file.fileno())


class MemoryAudit:
    """Keeps records in a list; for tests and for callers that forward records elsewhere."""

    def __init__(self) -> None:
        self.records: list[InputAudit] = []
        self._lock = threading.Lock()

    def append(self, record: InputAudit) -> None:
        with self._lock:
            self.records.append(record)
