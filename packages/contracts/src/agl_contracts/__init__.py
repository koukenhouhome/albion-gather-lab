"""Shared data contracts: frames, events, action intents, coordinates, timestamps (Issue #4).

Bottom layer (ADR 0002): depends only on basic libraries such as Pydantic, never on other agl
packages.
"""

from agl_contracts.clock import SessionClock, Timestamp
from agl_contracts.coords import (
    ClientGeometry,
    ClientPoint,
    CoordinateSpace,
    CoordinateSpaceError,
    OutsideClientAreaError,
    ScreenPoint,
    client_to_screen,
    screen_to_client,
)
from agl_contracts.jsonl import dump_record, iter_jsonl, load_record, read_jsonl, write_jsonl
from agl_contracts.records import (
    SCHEMA_VERSION,
    Action,
    ActionIntent,
    Event,
    FrameMeta,
    FrameRef,
    Issuer,
    KeyTap,
    MouseButton,
    MouseClick,
    MouseMove,
    Record,
)

__all__ = [
    "SCHEMA_VERSION",
    "Action",
    "ActionIntent",
    "ClientGeometry",
    "ClientPoint",
    "CoordinateSpace",
    "CoordinateSpaceError",
    "Event",
    "FrameMeta",
    "FrameRef",
    "Issuer",
    "KeyTap",
    "MouseButton",
    "MouseClick",
    "MouseMove",
    "OutsideClientAreaError",
    "Record",
    "ScreenPoint",
    "SessionClock",
    "Timestamp",
    "client_to_screen",
    "dump_record",
    "iter_jsonl",
    "load_record",
    "read_jsonl",
    "screen_to_client",
    "write_jsonl",
]
