"""Match input requests in the audit log with the decision log (ADR 0012, decision 6).

    uv run python -m agl_workbench.reconcile --from 2026-12-18 --to 2026-12-19 [--issuer agent]

Every input request Claude made (an `act` or `act_sequence` call, refused ones included) is one
`InputAudit` line of kind `action` whose intent was issued by `claude`, and has exactly one input
`DecisionRecord` with the same `intent_id` (Issue #44, criterion 7). The rule agent's clicks are
the same with `agent` on both sides (Issue #89, criterion 3). The command matches both by default;
an intent issued by one and decided by the other is a mismatch too. This lists what is on one side
only, and intent ids that appear more than once. Exit status: 0 when both sides match, 1 when they
do not, 2 when the files cannot be read.

Both logs have one file per local date. A call made just before midnight can write its decision on
one day and its audit line on the next, so include the neighbouring day when a range ends there.
"""

import argparse
import datetime
import os
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from agl_contracts import AuditKind, DecisionRecord, InputAudit, Issuer, Record, read_jsonl
from agl_io.input import AuditLog
from agl_workbench import decisions


@dataclass(frozen=True, slots=True)
class Reconciliation:
    matched: int
    audit_only: tuple[InputAudit, ...]
    """Claude's input requests without a decision record."""
    decisions_only: tuple[DecisionRecord, ...]
    """Input decisions whose request is not in the audit log."""
    duplicates: tuple[str, ...]
    """Intent ids found more than once on either side."""
    wrong_decider: tuple[str, ...]
    """Intent ids issued by one party (`claude`, `agent`) and recorded as decided by the other
    (Issue #89); only seen when both parties are matched (`decider=None`)."""
    other_decisions: int
    """Decisions without input (wait, node_done, ...); they have no audit line to match."""

    @property
    def clean(self) -> bool:
        return not (self.audit_only or self.decisions_only or self.duplicates or self.wrong_decider)


def days(first: datetime.date, last: datetime.date) -> Iterator[datetime.date]:
    day = first
    while day <= last:
        yield day
        day += datetime.timedelta(days=1)


def reconcile(
    data_root: Path,
    first: datetime.date,
    last: datetime.date,
    *,
    decider: Issuer | None = Issuer.CLAUDE,
) -> Reconciliation:
    """Match the two logs over the days from `first` to `last`, both included.

    Raises `ValueError` when the directory is missing or a log line cannot be read (naming the
    file and line), and `OSError` when a log file cannot be opened. A missing day file is empty."""
    if last < first:
        raise ValueError(f"the range ends ({last}) before it starts ({first})")
    if not data_root.is_dir():
        raise ValueError(f"the data directory {data_root} does not exist")
    audit_log = AuditLog(data_root / "audit")
    audits: list[Record] = []
    records: list[Record] = []
    for day in days(first, last):
        audits.extend(_read(audit_log.path_for(day)))
        records.extend(_read(decisions.path_for(data_root / "decisions", day)))
    return match(audits, records, decider=decider)


def match(
    audits: Iterable[Record], records: Iterable[Record], *, decider: Issuer | None = Issuer.CLAUDE
) -> Reconciliation:
    """Match input requests with input decisions by `intent_id` (the rule `reconcile` applies).

    `decider` keeps the requests that party issued and the decisions it made; None keeps both
    parties (the decisions page, Issue #78). Records of other types are ignored."""
    requests: list[InputAudit] = []
    inputs: list[DecisionRecord] = []
    other = 0
    for record in audits:
        if (
            isinstance(record, InputAudit)
            and record.kind is AuditKind.ACTION
            and record.intent is not None
            and (decider is None or record.intent.issuer is decider)
        ):
            requests.append(record)
    for record in records:
        if isinstance(record, DecisionRecord) and (decider is None or record.decider is decider):
            if record.intent_id is None:
                other += 1
            else:
                inputs.append(record)
    audit_ids = Counter(intent_id_of(record) for record in requests)
    decision_ids = Counter(r.intent_id for r in inputs if r.intent_id is not None)
    duplicates = sorted(
        {i for i, n in audit_ids.items() if n > 1} | {i for i, n in decision_ids.items() if n > 1}
    )
    issued = {intent_id_of(r): r.intent.issuer for r in requests if r.intent is not None}
    decided = {r.intent_id: r.decider for r in inputs if r.intent_id is not None}
    wrong = sorted(i for i in set(issued) & set(decided) if issued[i] is not decided[i])
    return Reconciliation(
        matched=len(set(audit_ids) & set(decision_ids)),
        audit_only=tuple(r for r in requests if intent_id_of(r) not in decision_ids),
        decisions_only=tuple(r for r in inputs if r.intent_id not in audit_ids),
        duplicates=tuple(duplicates),
        wrong_decider=tuple(wrong),
        other_decisions=other,
    )


def intent_id_of(record: InputAudit) -> str:
    """The intent id of an input request collected by `match`."""
    assert record.intent is not None  # only action records with an intent are collected
    return record.intent.intent_id


def _read(path: Path) -> list[Record]:
    return read_jsonl(path) if path.exists() else []


def report(result: Reconciliation) -> str:
    lines = [
        f"matched: {result.matched}",
        f"audit only (input without a decision record): {len(result.audit_only)}",
    ]
    for audit in result.audit_only:
        assert audit.intent is not None
        lines.append(
            f"  {audit.intent.intent_id}  {audit.outcome.value}"
            + (f" ({audit.reason})" if audit.reason else "")
        )
    lines.append(
        f"decisions only (no input request in the audit log): {len(result.decisions_only)}"
    )
    for record in result.decisions_only:
        lines.append(f"  {record.intent_id}  {record.decision_id}  {record.decision}")
    lines.append(f"duplicate intent ids: {len(result.duplicates)}")
    lines.extend(f"  {intent_id}" for intent_id in result.duplicates)
    lines.append(f"issued by one, decided by the other: {len(result.wrong_decider)}")
    lines.extend(f"  {intent_id}" for intent_id in result.wrong_decider)
    lines.append(f"decisions without input (not matched): {result.other_decisions}")
    lines.append(
        "OK: every input request has exactly one decision record" if result.clean else "MISMATCH"
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m agl_workbench.reconcile",
        description="Match input requests in the audit log with the decision log.",
    )
    parser.add_argument(
        "--issuer",
        choices=("all", Issuer.CLAUDE.value, Issuer.AGENT.value),
        default="all",
        help="whose inputs to match (default: both Claude's and the rule agent's)",
    )
    parser.add_argument(
        "--from",
        dest="first",
        type=datetime.date.fromisoformat,
        required=True,
        help="first day, YYYY-MM-DD",
    )
    parser.add_argument(
        "--to",
        dest="last",
        type=datetime.date.fromisoformat,
        help="last day (default: the first day)",
    )
    parser.add_argument(
        "--data-root", type=Path, help="default: the AGL_DATA_ROOT environment variable"
    )
    args = parser.parse_args(argv)
    root: Path | None = args.data_root or (
        Path(os.environ["AGL_DATA_ROOT"]) if os.environ.get("AGL_DATA_ROOT") else None
    )
    if root is None:
        print("error: AGL_DATA_ROOT is not set and --data-root was not given", file=sys.stderr)
        return 2
    first: datetime.date = args.first
    last: datetime.date = args.last or first
    try:
        decider = None if args.issuer == "all" else Issuer(args.issuer)
        result = reconcile(root, first, last, decider=decider)
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"{first} .. {last} in {root}")
    print(report(result))
    return 0 if result.clean else 1


if __name__ == "__main__":
    sys.exit(main())
