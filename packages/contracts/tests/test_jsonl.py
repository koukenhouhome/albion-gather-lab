"""JSON Lines round trip (acceptance criterion 3)."""

import json
from pathlib import Path

import pytest

from agl_contracts import (
    SCHEMA_VERSION,
    ActionIntent,
    ActionSequence,
    Actor,
    AuditKind,
    AuditOutcome,
    ClientGeometry,
    ClientPoint,
    Event,
    FrameMeta,
    FrameRef,
    InputAudit,
    Issuer,
    Key,
    KeyChord,
    KeyDown,
    KeyHold,
    KeyTap,
    KeyUp,
    MouseButton,
    MouseClick,
    MouseDown,
    MouseDrag,
    MouseHold,
    MouseMove,
    MouseUp,
    MouseWheel,
    Record,
    ScreenPoint,
    TimedStep,
    Timestamp,
    dump_record,
    load_record,
    read_jsonl,
    write_jsonl,
)

TS = Timestamp(monotonic_ns=123_456_789_012_345, session_ns=9_876_543_210)
FRAME = FrameRef(frame_id=41)

# One of every record type, and every action type inside an intent.
RECORDS: list[Record] = [
    FrameMeta(
        frame_id=41,
        ts=TS,
        source="fake",
        geometry=ClientGeometry(origin=ScreenPoint(x=-1920, y=0), width=1920, height=1080),
    ),
    Event(event_id="e1", ts=TS, kind="session_started"),
    Event(
        event_id="e2",
        ts=TS,
        kind="region_changed",
        frame=FRAME,
        payload={"region": "minimap", "score": 0.25, "boxes": [[1, 2, 3, 4]], "note": "日本語 ok"},
    ),
    ActionIntent(
        intent_id="i1",
        ts=TS,
        issuer=Issuer.AGENT,
        based_on=FRAME,
        action=MouseMove(to=ClientPoint(x=0, y=0)),
    ),
    ActionIntent(
        intent_id="i2",
        ts=TS,
        issuer=Issuer.CLAUDE,
        based_on=FRAME,
        action=MouseClick(at=ClientPoint(x=960, y=540), button=MouseButton.RIGHT),
    ),
    ActionIntent(
        intent_id="i3",
        ts=TS,
        issuer=Issuer.CLAUDE,
        based_on=FRAME,
        action=KeyTap(scan_code=0x4B, extended=True),
    ),
    ActionIntent(
        intent_id="i4",
        ts=TS,
        issuer=Issuer.AGENT,
        based_on=FRAME,
        action=ActionSequence(
            steps=(
                TimedStep(at_ms=0, action=KeyDown(scan_code=0x11)),
                TimedStep(
                    at_ms=10,
                    action=MouseDrag(start=ClientPoint(x=1, y=2), end=ClientPoint(x=30, y=40)),
                ),
                TimedStep(at_ms=20, action=MouseWheel(at=ClientPoint(x=5, y=5), clicks=-3)),
                TimedStep(at_ms=30, action=MouseHold(at=ClientPoint(x=5, y=5), duration_ms=50)),
                TimedStep(at_ms=40, action=MouseDown(at=ClientPoint(x=5, y=5))),
                TimedStep(at_ms=50, action=MouseUp()),
                TimedStep(at_ms=60, action=KeyHold(scan_code=0x1E, duration_ms=100)),
                TimedStep(
                    at_ms=70, action=KeyChord(keys=(Key(scan_code=0x1D), Key(scan_code=0x1F)))
                ),
                TimedStep(at_ms=500, action=KeyUp(scan_code=0x11)),
            )
        ),
    ),
    InputAudit(
        audit_id="a1",
        ts=TS,
        kind=AuditKind.ACTION,
        outcome=AuditOutcome.REJECTED,
        actor=Actor.CLAUDE,
        before=FRAME,
        reason="rate_limited",
        detail="needs 3 tokens, 1 left",
    ),
]


@pytest.mark.parametrize("record", RECORDS, ids=lambda r: f"{r.record_type}")
def test_each_record_survives_a_line_round_trip(record: Record) -> None:
    line = dump_record(record)

    assert "\n" not in line
    restored = load_record(line)
    assert type(restored) is type(record)
    assert restored == record
    assert dump_record(restored) == line


def test_mixed_file_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"

    write_jsonl(path, RECORDS)

    assert read_jsonl(path) == RECORDS
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(RECORDS)
    for line in lines:
        obj = json.loads(line)
        assert obj["schema_version"] == SCHEMA_VERSION
        assert obj["record_type"] in {"frame", "event", "action_intent", "input_audit"}


def test_file_bytes_survive_a_second_round_trip(tmp_path: Path) -> None:
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"

    write_jsonl(first, RECORDS)
    write_jsonl(second, read_jsonl(first))

    assert first.read_bytes() == second.read_bytes()


def test_blank_lines_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "gaps.jsonl"
    path.write_text("\n" + dump_record(RECORDS[0]) + "\n\n", encoding="utf-8")

    assert read_jsonl(path) == [RECORDS[0]]


@pytest.mark.parametrize(
    "line",
    [
        '{"record_type": "unknown"}',
        dump_record(RECORDS[0]).replace('"schema_version":3', '"schema_version":4'),
        "not json",
    ],
    ids=["unknown-type", "future-version", "not-json"],
)
def test_bad_lines_report_file_and_line(tmp_path: Path, line: str) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(dump_record(RECORDS[0]) + "\n" + line + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"bad\.jsonl:2"):
        read_jsonl(path)


def test_undecodable_line_reports_file_and_line(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    # A UTF-8 sequence cut in the middle, as in a recording truncated mid-write.
    path.write_bytes(dump_record(RECORDS[0]).encode() + b"\n" + b'{"kind": "\xe6\x97"}\n')

    with pytest.raises(ValueError, match=r"bad\.jsonl:2"):
        read_jsonl(path)
