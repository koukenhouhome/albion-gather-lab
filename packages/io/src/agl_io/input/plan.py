"""Turn an action into a schedule of primitive operations with their times.

Every action, a single one or a timed sequence, becomes a flat list of `Op`s ordered by time. The
controller checks the whole list before sending anything, then executes it op by op, checking the
safety state again before each one.
"""

from dataclasses import dataclass
from typing import Final

from agl_contracts import (
    Action,
    ActionSequence,
    ClientPoint,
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
    StepAction,
)

_MS: Final = 1_000_000
DRAG_STEP_MS: Final = 10
"""Interval between the evenly timed moves of a drag."""


@dataclass(frozen=True, slots=True)
class Move:
    to: ClientPoint


@dataclass(frozen=True, slots=True)
class Click:
    """Move, press and release in one batch."""

    at: ClientPoint
    button: MouseButton


@dataclass(frozen=True, slots=True)
class Press:
    at: ClientPoint
    button: MouseButton


@dataclass(frozen=True, slots=True)
class Release:
    at: ClientPoint | None
    button: MouseButton


@dataclass(frozen=True, slots=True)
class Wheel:
    at: ClientPoint
    clicks: int
    horizontal: bool


@dataclass(frozen=True, slots=True)
class KeyStroke:
    """Press and release in one batch."""

    key: Key


@dataclass(frozen=True, slots=True)
class KeyChange:
    key: Key
    down: bool


@dataclass(frozen=True, slots=True)
class Chord:
    """Press in order, release in reverse, in one batch."""

    keys: tuple[Key, ...]


type OpKind = Move | Click | Press | Release | Wheel | KeyStroke | KeyChange | Chord


@dataclass(frozen=True, slots=True)
class Op:
    offset_ns: int
    """When to run, counted from the start of the action."""
    step: int
    """Index of the step (0 for a single action)."""
    first: bool
    """First op of its step: the moment the step counts against the rate limits."""
    kind: OpKind


def _key(action: KeyTap | KeyDown | KeyUp | KeyHold) -> Key:
    return Key(scan_code=action.scan_code, extended=action.extended)


def _drag(action: MouseDrag) -> list[tuple[int, OpKind]]:
    ops: list[tuple[int, OpKind]] = [(0, Press(action.start, action.button))]
    moves = max(1, action.duration_ms // DRAG_STEP_MS)
    dx, dy = action.end.x - action.start.x, action.end.y - action.start.y
    for i in range(1, moves + 1):
        to = action.start.offset(round(dx * i / moves), round(dy * i / moves))
        ops.append((action.duration_ms * i * _MS // moves, Move(to)))
    ops.append((action.duration_ms * _MS, Release(action.end, action.button)))
    return ops


def _step_ops(action: StepAction) -> list[tuple[int, OpKind]]:
    """The ops of one basic action, with offsets from its own start."""
    match action:
        case MouseMove(to=to):
            return [(0, Move(to))]
        case MouseClick(at=at, button=button):
            return [(0, Click(at, button))]
        case MouseDown(at=at, button=button):
            return [(0, Press(at, button))]
        case MouseUp(at=at, button=button):
            return [(0, Release(at, button))]
        case MouseHold(at=at, button=button, duration_ms=ms):
            return [(0, Press(at, button)), (ms * _MS, Release(at, button))]
        case MouseDrag():
            return _drag(action)
        case MouseWheel(at=at, clicks=clicks, horizontal=horizontal):
            return [(0, Wheel(at, clicks, horizontal))]
        case KeyTap():
            return [(0, KeyStroke(_key(action)))]
        case KeyDown():
            return [(0, KeyChange(_key(action), down=True))]
        case KeyUp():
            return [(0, KeyChange(_key(action), down=False))]
        case KeyHold(duration_ms=ms):
            key = _key(action)
            return [(0, KeyChange(key, down=True)), (ms * _MS, KeyChange(key, down=False))]
        case KeyChord(keys=keys):
            return [(0, Chord(keys))]


def plan(action: Action) -> list[Op]:
    """All ops of `action`, ordered by time; ties keep step order, then op order."""
    steps = (
        [(step.at_ms * _MS, step.action) for step in action.steps]
        if isinstance(action, ActionSequence)
        else [(0, action)]
    )
    ops: list[Op] = []
    for index, (start_ns, step_action) in enumerate(steps):
        for order, (offset_ns, kind) in enumerate(_step_ops(step_action)):
            ops.append(Op(start_ns + offset_ns, index, order == 0, kind))
    # sorted() is stable, so equal times keep the order they were built in.
    return sorted(ops, key=lambda op: op.offset_ns)


def step_count(action: Action) -> int:
    """Tokens the action costs: one per action, one per sequence step (decision 3)."""
    return len(action.steps) if isinstance(action, ActionSequence) else 1


def points(kind: OpKind) -> list[ClientPoint]:
    """Client points the op touches."""
    match kind:
        case Move(to=to):
            return [to]
        case Click(at=at) | Press(at=at) | Wheel(at=at):
            return [at]
        case Release(at=at):
            return [] if at is None else [at]
        case KeyStroke() | KeyChange() | Chord():
            return []


def press_points(kind: OpKind) -> list[ClientPoint]:
    """Points where the op presses a mouse button: these get the pixel check (decision 7)."""
    match kind:
        case Click(at=at) | Press(at=at):
            return [at]
        case _:
            return []


def keys(kind: OpKind) -> list[Key]:
    match kind:
        case KeyStroke(key=key) | KeyChange(key=key):
            return [key]
        case Chord(keys=chord):
            return list(chord)
        case _:
            return []
