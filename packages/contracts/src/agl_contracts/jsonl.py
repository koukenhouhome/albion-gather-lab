"""JSON Lines: one record per line, any mix of record types, read back into the same models."""

from collections.abc import Iterable, Iterator
from pathlib import Path

from pydantic import TypeAdapter

from agl_contracts.records import Record

_RECORD: TypeAdapter[Record] = TypeAdapter(Record)


def dump_record(record: Record) -> str:
    """Serialize one record as a single JSON line (without the newline)."""
    return record.model_dump_json()


def load_record(line: str) -> Record:
    """Parse one JSON line into the model its `record_type` names."""
    return _RECORD.validate_json(line)


def write_jsonl(path: Path, records: Iterable[Record]) -> None:
    """Write records to `path`, one per line, replacing the file."""
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(dump_record(record) + "\n")


def iter_jsonl(path: Path) -> Iterator[Record]:
    """Yield the records in `path`, skipping blank lines."""
    with path.open(encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                yield load_record(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: invalid record") from exc


def read_jsonl(path: Path) -> list[Record]:
    """Read every record in `path`."""
    return list(iter_jsonl(path))
