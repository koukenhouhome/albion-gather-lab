"""Frames, events and action intents (acceptance criterion 1)."""

import pytest
from pydantic import ValidationError

from agl_contracts import (
    SCHEMA_VERSION,
    ActionIntent,
    ClientGeometry,
    ClientPoint,
    CoordinateSpace,
    Event,
    FrameMeta,
    FrameRef,
    Issuer,
    KeyTap,
    MouseButton,
    MouseClick,
    MouseMove,
    ScreenPoint,
    Timestamp,
    client_to_screen,
)

TS = Timestamp(monotonic_ns=1_000_000, session_ns=250)
GEOMETRY = ClientGeometry(origin=ScreenPoint(x=100, y=50), width=1920, height=1080, dpi=192)


def make_frame(**overrides: object) -> FrameMeta:
    fields: dict[str, object] = {
        "frame_id": 7,
        "ts": TS,
        "source": "fake",
        "geometry": GEOMETRY,
    }
    return FrameMeta.model_validate(fields | overrides)


def test_frame_carries_id_times_source_and_geometry() -> None:
    frame = make_frame()

    assert frame.record_type == "frame"
    assert frame.schema_version == SCHEMA_VERSION
    assert (frame.frame_id, frame.ts, frame.source, frame.geometry) == (7, TS, "fake", GEOMETRY)
    assert (frame.width, frame.height) == (1920, 1080)
    assert frame.ref == FrameRef(frame_id=7)


def test_frame_pixels_are_client_area_pixels() -> None:
    frame = make_frame()

    assert frame.space is CoordinateSpace.CLIENT_PX
    # Pixel (0, 0) of the frame is the client area's top-left pixel on screen.
    assert client_to_screen(ClientPoint(x=0, y=0), frame.geometry) == ScreenPoint(x=100, y=50)


@pytest.mark.parametrize(
    "overrides",
    [
        {"frame_id": -1},
        {"geometry": None},
        {"space": "screen_px"},
        {"source": ""},
        {"frame_id": "7"},
        {"frame_id": True},
        {"unknown_field": 1},
    ],
    ids=[
        "negative-id",
        "no-geometry",
        "screen-space",
        "empty-source",
        "str-id",
        "bool-id",
        "extra",
    ],
)
def test_frame_rejects_invalid_fields(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        make_frame(**overrides)


def test_records_are_immutable() -> None:
    frame = make_frame()

    with pytest.raises(ValidationError):
        frame.frame_id = 8


def test_event_payload_must_be_json() -> None:
    event = Event(
        event_id="e1", ts=TS, kind="region_changed", frame=FrameRef(frame_id=7), payload={"a": [1]}
    )

    assert event.payload == {"a": [1]}
    with pytest.raises(ValidationError):
        Event(event_id="e2", ts=TS, kind="x", payload={"a": object()})  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_event_payload_rejects_non_finite_floats(value: float) -> None:
    # JSON cannot hold them; Pydantic would write null and the round trip would change the record.
    with pytest.raises(ValidationError):
        Event(event_id="e1", ts=TS, kind="x", payload={"nested": [value]})


def test_event_frame_is_optional() -> None:
    assert Event(event_id="e1", ts=TS, kind="session_started").frame is None


def test_action_intent_names_issuer_and_frame() -> None:
    intent = ActionIntent(
        intent_id="i1",
        ts=TS,
        issuer=Issuer.CLAUDE,
        based_on=FrameRef(frame_id=7),
        action=MouseClick(at=ClientPoint(x=10, y=20)),
    )

    assert intent.issuer is Issuer.CLAUDE
    assert intent.based_on.frame_id == 7
    assert isinstance(intent.action, MouseClick)
    assert intent.action.button is MouseButton.LEFT


def test_action_intent_requires_the_frame_it_was_based_on() -> None:
    with pytest.raises(ValidationError, match="based_on"):
        ActionIntent.model_validate(
            {
                "intent_id": "i1",
                "ts": TS,
                "issuer": Issuer.AGENT,
                "action": MouseMove(to=ClientPoint(x=0, y=0)),
            }
        )


def test_action_intent_rejects_unknown_issuer() -> None:
    with pytest.raises(ValidationError):
        ActionIntent.model_validate_json(
            '{"intent_id": "i1", "ts": {"monotonic_ns": 1, "session_ns": 0}, "issuer": "player",'
            ' "based_on": {"frame_id": 0},'
            ' "action": {"action_type": "key_tap", "scan_code": 30}}'
        )


@pytest.mark.parametrize("scan_code", [0, 0x100])
def test_key_tap_scan_code_range(scan_code: int) -> None:
    with pytest.raises(ValidationError):
        KeyTap(scan_code=scan_code)


def test_action_json_picks_the_type_from_action_type() -> None:
    intent = ActionIntent.model_validate_json(
        '{"intent_id": "i1", "ts": {"monotonic_ns": 1, "session_ns": 0}, "issuer": "agent",'
        ' "based_on": {"frame_id": 0},'
        ' "action": {"action_type": "key_tap", "scan_code": 30, "extended": false}}'
    )

    assert intent.action == KeyTap(scan_code=30)
