"""JSON Lines round trip (acceptance criterion 3)."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agl_contracts import (
    SCHEMA_VERSION,
    ActionIntent,
    ActionSequence,
    Actor,
    AuditKind,
    AuditOutcome,
    AvatarBaseline,
    ClientBox,
    ClientGeometry,
    ClientPoint,
    DecisionKind,
    DecisionRecord,
    DetectedNode,
    ElementResult,
    Event,
    FrameMeta,
    FrameRef,
    Gauge,
    GaugeProblem,
    HitEvent,
    HudReading,
    InputAudit,
    Issuer,
    Key,
    KeyChord,
    KeyDown,
    KeyHold,
    KeyTap,
    KeyUp,
    LayerResult,
    MouseButton,
    MouseClick,
    MouseDown,
    MouseDrag,
    MouseHold,
    MouseMove,
    MouseUp,
    MouseWheel,
    NodeObservations,
    Observation,
    Record,
    ScreenPoint,
    Situation,
    Source,
    StateSnapshot,
    TargetReading,
    TimedStep,
    Timestamp,
    ZoneReading,
    ZoneSource,
    dump_record,
    load_record,
    read_jsonl,
    write_jsonl,
)

TS = Timestamp(monotonic_ns=123_456_789_012_345, session_ns=9_876_543_210)
FRAME = FrameRef(frame_id=41)
SNAPSHOT = StateSnapshot(
    snapshot_id="20261218-120000-ab12/3",
    run_id="20261218-120000-ab12",
    ts=TS,
    tree_version=1,
    frame=FRAME,
    path=(LayerResult(layer="window", matched=("visible",), state="visible", confidence=1.0),),
    elements=(
        ElementResult(
            state="visible",
            name="window_shown",
            value={"minimized": False, "size": [1920, 1080]},
            confidence=1.0,
            passed=True,
            source=Source(detector="window_probe", version="1"),
        ),
    ),
    observations=(
        Observation(
            name="tin_ore_node",
            value={"box": [10, 20, 30, 40], "tier": 4},
            confidence=0.875,
            source=Source(detector="tin_ore_v2", version="2", frame=FRAME),
        ),
    ),
)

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
        pid=4242,
    ),
    SNAPSHOT,
    DecisionRecord(
        decision_id="d1",
        ts=TS,
        decider=Issuer.CLAUDE,
        kind=DecisionKind.INPUT,
        intent_id="i2",
        snapshot=SNAPSHOT,
        decision="click the tin ore node",
        reason="One node in reach; 日本語 ok.",
        expect="the gathering bar appears",
    ),
    DecisionRecord(
        decision_id="d2",
        ts=TS,
        decider=Issuer.CLAUDE,
        kind=DecisionKind.NODE_DONE,
        snapshot=SNAPSHOT,
        decision="node used up",
        reason="The node sprite is gone in both frames.",
        frames=(FrameRef(frame_id=40), FRAME),
    ),
    NodeObservations(
        ts=TS,
        frame=FRAME,
        width=1920,
        height=1080,
        model="tin_ore_v2",
        model_version="sha256:b6952cec960e",
        min_confidence=0.25,
        inference_ms=8.5,
        nodes=(
            DetectedNode(
                label="ore_t3_tin_available",
                box=ClientBox(x1=100.25, y1=200.5, x2=151.0, y2=256.75),
                confidence=0.875,
            ),
            DetectedNode(
                label="ore_t3_tin_after",
                box=ClientBox(x1=0.0, y1=0.0, x2=1920.0, y2=1080.0),
                confidence=0.25,
            ),
        ),
    ),
    ZoneReading(
        ts=TS,
        frame=FrameRef(frame_id=9),
        detector="zone_line",
        version="1",
        name="Prospector's Hope",
        tier=3,
        confidence=0.97,
        source=ZoneSource.PICTURE,
        text="Prospector's Hope",
    ),
    HudReading(
        ts=TS,
        frame=FrameRef(frame_id=9),
        detector="combat_hud",
        version="1",
        situation=Situation.FIGHTING,
        glow=0.52,
        glow_at=TS,
        redness=30.5,
        flash=False,
        hp=Gauge(current=2278, maximum=2307, confidence=0.96, text="2278/2307"),
        mp=Gauge(confidence=0.0, problem=GaugeProblem.BAD_FORMAT, text="352352"),
        target=TargetReading(
            hp=Gauge(current=62, maximum=543, confidence=0.4, text="62543"),
            mp=Gauge(current=0, maximum=0, confidence=0.7, text="0/0"),
            level=2,
            level_confidence=1.0,
        ),
        read_ms=2.5,
    ),
    HitEvent(
        hit_id="run/hit-1",
        ts=TS,
        frame=FrameRef(frame_id=9),
        before_frame=FrameRef(frame_id=8),
        hp_before=2307,
        hp_after=2278,
        maximum=2307,
        damage=29,
        flash=True,
        target_shown=False,
        target_hp=None,
        confidence=0.96,
    ),
    AvatarBaseline(
        baseline_id="run-f7",
        run_id="run",
        ts=TS,
        frame=FrameRef(frame_id=7),
        taken_at=datetime(2026, 12, 25, 1, 2, 3, tzinfo=timezone(timedelta(hours=9))),
        last_seen_at=datetime(2026, 12, 25, 1, 2, 3, tzinfo=timezone(timedelta(hours=9))),
        redness=27.98,
    ),
]

# Record types per version that introduced them (records.py, SCHEMA_VERSION history).
SINCE_3 = [
    r for r in RECORDS if r.record_type in {"frame", "event", "action_intent", "input_audit"}
]
SINCE_4 = [r for r in RECORDS if r.record_type in {"state_snapshot", "decision"}]
SINCE_5 = [r for r in RECORDS if r.record_type == "node_observations"]
SINCE_7 = [
    r for r in RECORDS if r.record_type in {"hud_reading", "hit", "avatar_baseline", "zone_reading"}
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
        assert obj["record_type"] in {
            "frame",
            "event",
            "action_intent",
            "input_audit",
            "state_snapshot",
            "decision",
            "node_observations",
            "hud_reading",
            "hit",
            "avatar_baseline",
            "zone_reading",
        }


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
        dump_record(RECORDS[0]).replace(
            f'"schema_version":{SCHEMA_VERSION}', f'"schema_version":{SCHEMA_VERSION + 1}'
        ),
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


def with_version(record: Record, version: int) -> str:
    return dump_record(record).replace(
        f'"schema_version":{SCHEMA_VERSION}', f'"schema_version":{version}'
    )


@pytest.mark.parametrize("record", SINCE_3, ids=lambda r: f"{r.record_type}")
@pytest.mark.parametrize("version", [3, 4, 5, 6])
def test_record_types_unchanged_since_3_read_older_versions(record: Record, version: int) -> None:
    """Versions 4 to 7 only added record types (#44, #87), an audit kind and outcome (#39) and
    the optional audit `pid` (#29): older audit logs stay readable."""
    assert load_record(with_version(record, version)).schema_version == version


@pytest.mark.parametrize("record", SINCE_4, ids=lambda r: f"{r.record_type}")
def test_record_types_since_4_read_version_4_not_3(record: Record) -> None:
    assert load_record(with_version(record, 4)).schema_version == 4
    assert load_record(with_version(record, 5)).schema_version == 5
    with pytest.raises(ValueError, match="schema_version"):
        load_record(with_version(record, 3))


@pytest.mark.parametrize("record", SINCE_5, ids=lambda r: f"{r.record_type}")
@pytest.mark.parametrize("version", [3, 4])
def test_node_observations_read_only_version_5_on(record: Record, version: int) -> None:
    assert load_record(with_version(record, 5)).schema_version == 5
    with pytest.raises(ValueError, match="schema_version"):
        load_record(with_version(record, version))


@pytest.mark.parametrize("record", SINCE_7, ids=lambda r: f"{r.record_type}")
def test_combat_records_read_only_version_7_on(record: Record) -> None:
    assert load_record(with_version(record, 7)).schema_version == 7
    with pytest.raises(ValueError, match="schema_version"):
        load_record(with_version(record, 6))


def test_every_record_type_is_in_one_version_group() -> None:
    assert len(SINCE_3) + len(SINCE_4) + len(SINCE_5) + len(SINCE_7) == len(RECORDS)


def test_audit_records_without_a_pid_still_read() -> None:
    """Audit logs written before version 7 have no `pid` (Issue #29)."""
    audit = next(r for r in RECORDS if r.record_type == "input_audit")
    line = with_version(audit, 6).replace(',"pid":4242', "")

    restored = load_record(line)

    assert isinstance(restored, InputAudit)
    assert restored.pid is None
