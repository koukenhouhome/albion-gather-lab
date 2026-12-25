"""What the decisions page and the frame page read: decisions joined with the audit log (#78).

Both logs are append-only JSONL files, one per local day (`decisions`, `agl_io.input.AuditLog`).
`RecordCache` keeps what it has parsed and reads only the lines appended since, so polling the page
every 2 s does not parse a whole day again. Matching uses `reconcile.match`, the rule of the
`reconcile` command, for both parties (`claude` and `agent`; decision 1 of 2026-12-24), and the
saved files of each decision come from `review.saved_files`, so the page and the two commands
always agree. Nothing here writes a file.

Records carry no wall-clock time, only the monotonic clock and the time since the run started.
The page shows an estimate: the run's start, from its id, plus `session_ns` (decision 3 of
2026-12-24), about a second off.
"""

import datetime
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Final, Literal
from urllib.parse import urlencode

from agl_contracts import (
    AuditKind,
    DecisionKind,
    DecisionRecord,
    InputAudit,
    Issuer,
    Record,
    load_record,
)
from agl_io.input import AuditLog
from agl_workbench import decisions
from agl_workbench.frames import check_id, run_started
from agl_workbench.reconcile import Reconciliation, days, intent_id_of, match
from agl_workbench.review import SavedFile, saved_files

DEFAULT_LIMIT: Final = 200
MAX_LIMIT: Final = 2000
MAX_DAYS: Final = 31
"""The longest date range one page reads."""

Pairing = Literal["matched", "decision_only", "audit_only", "duplicate", "no_input"]


class RecordCache:
    """The records of JSONL files, re-reading only what was appended. Thread-safe.

    A file that shrank or was replaced is read again from the start. A last line without its
    newline (being written) waits for the next read."""

    def __init__(self) -> None:
        self._files: dict[Path, tuple[int, int, int, tuple[Record, ...]]] = {}
        """path -> (file id, bytes parsed, lines parsed, records)."""
        self._lock = threading.Lock()

    def read(self, path: Path) -> tuple[Record, ...]:
        """Raises `ValueError` naming the file and line of a bad record, `OSError` if unreadable."""
        try:
            stat = path.stat()
        except FileNotFoundError:
            return ()
        with self._lock:
            inode, done, lines, records = self._files.get(path, (stat.st_ino, 0, 0, ()))
            if inode != stat.st_ino or stat.st_size < done:
                done, lines, records = 0, 0, ()
            if stat.st_size == done:
                return records
            with path.open("rb") as file:
                file.seek(done)
                chunk = file.read(stat.st_size - done)
            end = chunk.rfind(b"\n") + 1
            line_no = lines + 1
            fresh: list[Record] = []
            for raw in chunk[:end].split(b"\n")[:-1]:
                if raw.strip():
                    try:
                        fresh.append(load_record(raw.decode("utf-8")))
                    except ValueError as exc:
                        raise ValueError(f"{path}:{line_no}: invalid record") from exc
                line_no += 1
            records = records + tuple(fresh)
            self._files[path] = (stat.st_ino, done + end, line_no - 1, records)
            return records


@dataclass(frozen=True, slots=True)
class Filters:
    """The decisions page's filters; they live in the URL's query (Issue #78, criterion 4)."""

    first: datetime.date
    last: datetime.date
    run: str | None = None
    kind: DecisionKind | None = None
    decider: Issuer | None = None
    limit: int = DEFAULT_LIMIT

    @classmethod
    def parse(cls, query: Mapping[str, str], today: datetime.date) -> tuple[Filters, list[str]]:
        """Filters from a query, and what was wrong with it (those parts fall back to defaults).

        Keys: `from`, `to` (YYYY-MM-DD; default today, `to` defaults to `from`), `run`, `kind`
        (a `DecisionKind`), `decider` (`claude` or `agent`) and `limit`."""
        errors: list[str] = []

        def day(key: str, default: datetime.date) -> datetime.date:
            value = query.get(key, "").strip()
            if not value:
                return default
            try:
                return datetime.date.fromisoformat(value)
            except ValueError:
                errors.append(f"{key}={value}：日期要写成 YYYY-MM-DD")
                return default

        first = day("from", today)
        last = day("to", first)
        if last < first:
            errors.append(f"to（{last}）早于 from（{first}），只看 {first}")
            last = first
        if (last - first).days >= MAX_DAYS:
            errors.append(f"一次最多看 {MAX_DAYS} 天，只看到 {first + _days(MAX_DAYS - 1)}")
            last = first + _days(MAX_DAYS - 1)
        run = query.get("run", "").strip() or None
        if run is not None:
            try:
                check_id(run)
            except ValueError:
                errors.append(f"run={run}：不是运行编号")
                run = None
        kind = _enum(DecisionKind, query.get("kind", ""), "kind", errors)
        decider = _enum(Issuer, query.get("decider", ""), "decider", errors)
        limit = DEFAULT_LIMIT
        if raw := query.get("limit", "").strip():
            if raw.isdigit() and 1 <= int(raw) <= MAX_LIMIT:
                limit = int(raw)
            else:
                errors.append(f"limit={raw}：要在 1 到 {MAX_LIMIT} 之间")
        return cls(first, last, run, kind, decider, limit), errors

    def query(self, **changes: object) -> str:
        """This filter as a query string, with `changes` applied (None drops a key)."""
        values: dict[str, object] = {
            "from": self.first.isoformat(),
            "to": self.last.isoformat(),
            "run": self.run,
            "kind": None if self.kind is None else self.kind.value,
            "decider": None if self.decider is None else self.decider.value,
            "limit": None if self.limit == DEFAULT_LIMIT else self.limit,
        }
        values.update(changes)
        return urlencode({k: str(v) for k, v in values.items() if v is not None})

    def includes(self, day: datetime.date) -> bool:
        return self.first <= day <= self.last


def _days(n: int) -> datetime.timedelta:
    return datetime.timedelta(days=n)


def _enum[E: (DecisionKind, Issuer)](
    enum: type[E], value: str, key: str, errors: list[str]
) -> E | None:
    value = value.strip()
    if not value:
        return None
    try:
        return enum(value)
    except ValueError:
        choices = "、".join(member.value for member in enum)
        errors.append(f"{key}={value}：可选 {choices}")
        return None


@dataclass(frozen=True, slots=True)
class Row:
    """One line of the decisions page: a decision, its audit record, or both."""

    day: datetime.date
    order: tuple[int, int, int]
    """Sorts the rows of one day by time: (position of the decision in its file, 0, 0) for a
    decision; (position of the decision of the nearest earlier matched request, 1, position in
    the audit file) for an audit line without one. File order, not the monotonic clock, which
    starts again after a reboot."""
    record: DecisionRecord | None
    audit: InputAudit | None
    pairing: Pairing
    files: tuple[SavedFile, ...] = ()
    """What `review` checks for this decision: snapshot frame, cited frames, clip."""

    @property
    def decider(self) -> Issuer | None:
        if self.record is not None:
            return self.record.decider
        return None if self.audit is None or self.audit.intent is None else self.audit.intent.issuer

    @property
    def wall(self) -> datetime.datetime | None:
        """Estimated local time: the run's start plus the time since (about a second off)."""
        return None if self.record is None else decided_at(self.record)

    @property
    def clip(self) -> SavedFile | None:
        return next((f for f in self.files if f.label == "clip"), None)

    @property
    def snapshot_saved(self) -> bool:
        """Whether the snapshot's frame is on disk (`review` labels it "snapshot frame N")."""
        return any(f.label.startswith("snapshot frame") and f.present for f in self.files)

    def cited_saved(self, frame_id: int) -> bool:
        return any(f.label == f"cited frame {frame_id}" and f.present for f in self.files)

    @property
    def complete(self) -> bool:
        return all(f.present for f in self.files)


@dataclass(frozen=True, slots=True)
class Ledger:
    rows: tuple[Row, ...]
    """Newest first, at most `Filters.limit`."""
    total: int
    """Rows that passed the filters, before the limit."""
    reconciliation: Reconciliation
    """Over the whole date range and the chosen decider, as `reconcile` would report it."""
    notes: tuple[str, ...] = field(default=())


def decided_at(record: DecisionRecord) -> datetime.datetime | None:
    """Estimated local time of a decision; None when its run id does not say when it started."""
    start = run_started(record.snapshot.run_id)
    if start is None:
        return None
    return start + datetime.timedelta(microseconds=record.ts.session_ns // 1000)


class LedgerReader:
    """Reads both logs under one data root through a shared `RecordCache`."""

    def __init__(self, data_root: Path, cache: RecordCache | None = None) -> None:
        self.data_root = data_root
        self.frames_root = data_root / "frames"
        self._audit = AuditLog(data_root / "audit")
        self._decisions_dir = data_root / "decisions"
        self._cache = cache or RecordCache()

    def day(self, day: datetime.date) -> tuple[tuple[Record, ...], tuple[Record, ...]]:
        """(audit records, decision records) of one local day."""
        return (
            self._cache.read(self._audit.path_for(day)),
            self._cache.read(decisions.path_for(self._decisions_dir, day)),
        )

    def last_decision(self, day: datetime.date, decider: Issuer) -> DecisionRecord | None:
        """The newest decision of one party on one day. Raises like `ledger`."""
        for record in reversed(self._cache.read(decisions.path_for(self._decisions_dir, day))):
            if isinstance(record, DecisionRecord) and record.decider is decider:
                return record
        return None

    def ledger(self, filters: Filters) -> Ledger:
        """The rows of the decisions page. Raises `ValueError`/`OSError` like `reconcile`."""
        audits: list[tuple[datetime.date, int, Record]] = []
        records: list[tuple[datetime.date, int, Record]] = []
        for day in days(filters.first, filters.last):
            day_audits, day_records = self.day(day)
            audits.extend((day, i, r) for i, r in enumerate(day_audits))
            records.extend((day, i, r) for i, r in enumerate(day_records))
        result = match(
            (r for _, _, r in audits), (r for _, _, r in records), decider=filters.decider
        )
        by_intent: dict[str, InputAudit] = {}
        for _, _, audit in audits:
            if _is_request(audit, filters.decider):
                assert isinstance(audit, InputAudit)
                by_intent.setdefault(intent_id_of(audit), audit)
        duplicates = set(result.duplicates)
        decisions_only = {r.intent_id for r in result.decisions_only if r.intent_id is not None}
        rows: list[Row] = []
        for day, position, record in records:
            if not isinstance(record, DecisionRecord) or not _wanted(record, filters):
                continue
            audit = None if record.intent_id is None else by_intent.get(record.intent_id)
            rows.append(
                Row(
                    day,
                    (position, 0, 0),
                    record,
                    audit,
                    _pairing(record, duplicates, decisions_only),
                )
            )
        notes: list[str] = []
        audit_only = {id(a) for a in result.audit_only}
        if filters.run is None and filters.kind in (None, DecisionKind.INPUT):
            decided = {
                (day, r.intent_id): position
                for day, position, r in records
                if isinstance(r, DecisionRecord) and r.intent_id is not None
            }
            anchor = (None, -1)  # (day, decision position) of the last matched request
            for day, position, audit in audits:
                if not _is_request(audit, filters.decider):
                    continue
                assert isinstance(audit, InputAudit)
                if anchor[0] != day:
                    anchor = (day, -1)
                found = decided.get((day, intent_id_of(audit)))
                if found is not None:
                    anchor = (day, found)
                elif id(audit) in audit_only:
                    rows.append(Row(day, (anchor[1], 1, position), None, audit, "audit_only"))
        elif result.audit_only:
            notes.append(
                f"审计日志里有 {len(result.audit_only)} 条输入没有决策记录。审计记录不带运行编号，"
                "按运行或非 input 种类筛选时不列出它们"
            )
        rows.sort(key=lambda row: (row.day, row.order), reverse=True)
        # Saved files only for the rows shown: each costs a few stats and a clip index read, and
        # the list is polled every 2 s.
        shown = tuple(
            row
            if row.record is None
            else replace(row, files=saved_files(self.frames_root, row.record))
            for row in rows[: filters.limit]
        )
        return Ledger(shown, len(rows), result, tuple(notes))

    def mentions(self, run_id: str, frame_id: int, last_day: datetime.date) -> list[Mention]:
        """The decisions of `run_id` that refer to `frame_id`, and how, oldest first.

        Reads the days from the run's start to `last_day`, at most `MAX_DAYS` of them."""
        start = run_started(run_id)
        first = start.date() if start is not None else last_day
        first = max(first, last_day - _days(MAX_DAYS - 1))
        found: list[Mention] = []
        for day in days(first, last_day):
            day_audits, day_records = self.day(day)
            by_intent = {
                intent_id_of(a): a
                for a in day_audits
                if isinstance(a, InputAudit) and _is_request(a, None)
            }
            for record in day_records:
                if not isinstance(record, DecisionRecord) or record.snapshot.run_id != run_id:
                    continue
                audit = None if record.intent_id is None else by_intent.get(record.intent_id)
                roles = _roles(record, audit, frame_id, self.frames_root)
                if roles:
                    found.append(Mention(record, audit, tuple(roles)))
        return found


@dataclass(frozen=True, slots=True)
class Mention:
    """A decision that refers to a frame: as its snapshot's frame, cited, before or after."""

    record: DecisionRecord
    audit: InputAudit | None
    roles: tuple[str, ...]


def _roles(
    record: DecisionRecord, audit: InputAudit | None, frame_id: int, frames_root: Path
) -> list[str]:
    roles: list[str] = []
    if record.snapshot.frame is not None and record.snapshot.frame.frame_id == frame_id:
        roles.append("快照的帧")
    if any(ref.frame_id == frame_id for ref in record.frames):
        roles.append("引用的帧")
    if audit is not None and audit.before is not None and audit.before.frame_id == frame_id:
        roles.append("执行前")
    if audit is not None and audit.after is not None and audit.after.frame_id == frame_id:
        roles.append("执行后")
    if record.kind is DecisionKind.NODE_DONE:
        clip = frames_root / record.snapshot.run_id / "clips" / record.decision_id
        if (clip / f"f{frame_id}.jpg").is_file():
            roles.append("片段里的一帧")
    return roles


def _is_request(record: Record, decider: Issuer | None) -> bool:
    return (
        isinstance(record, InputAudit)
        and record.kind is AuditKind.ACTION
        and record.intent is not None
        and (decider is None or record.intent.issuer is decider)
    )


def _wanted(record: DecisionRecord, filters: Filters) -> bool:
    return (
        (filters.run is None or record.snapshot.run_id == filters.run)
        and (filters.kind is None or record.kind is filters.kind)
        and (filters.decider is None or record.decider is filters.decider)
    )


def _pairing(record: DecisionRecord, duplicates: set[str], decisions_only: set[str]) -> Pairing:
    if record.intent_id is None:
        return "no_input"
    if record.intent_id in duplicates:
        return "duplicate"
    if record.intent_id in decisions_only:
        return "decision_only"
    return "matched"
