"""JSON Lines: one record per line, any mix of record types, read back into the same models."""

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Annotated

from pydantic import Field, TypeAdapter

from agl_contracts.combat import AvatarBaseline, HitEvent, HudReading
from agl_contracts.fight import FightAct, FightDecision
from agl_contracts.nodes import NodeObservations
from agl_contracts.records import ActionIntent, Event, FrameMeta, InputAudit
from agl_contracts.state import DecisionRecord, StateSnapshot
from agl_contracts.zone import ZoneReading

type Record = Annotated[
    FrameMeta
    | Event
    | ActionIntent
    | InputAudit
    | StateSnapshot
    | DecisionRecord
    | NodeObservations
    | HudReading
    | HitEvent
    | AvatarBaseline
    | FightDecision
    | FightAct
    | ZoneReading,
    Field(discriminator="record_type"),
]
"""Any record that can appear in a JSONL file."""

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
    # Binary mode so that a decoding error is reported with its line, like any other bad line.
    with path.open("rb") as file:
        for line_no, raw in enumerate(file, start=1):
            if not raw.strip():
                continue
            try:
                record = load_record(raw.decode("utf-8"))
            except ValueError as exc:  # includes UnicodeDecodeError and ValidationError
                raise ValueError(f"{path}:{line_no}: invalid record") from exc
            yield record


def read_jsonl(path: Path) -> list[Record]:
    """Read every record in `path`."""
    return list(iter_jsonl(path))
