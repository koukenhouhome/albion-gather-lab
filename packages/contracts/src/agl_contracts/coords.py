"""Coordinate spaces and typed points.

Every point type belongs to exactly one coordinate space and carries it in its JSON (`space`).
Mixing spaces fails twice: pyright rejects a `ScreenPoint` where a `ClientPoint` is expected,
and at run time model validation, `delta` and the conversion functions raise.

All pixel coordinates are physical pixels. The process is Per-Monitor DPI Aware V2 (ADR 0004),
so Win32 reports physical pixels and converting between spaces is a pure translation; no DPI
scale factor takes part (Issue #4).
"""

from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import Field

from agl_contracts._model import ContractModel

type PositiveInt = Annotated[int, Field(gt=0)]


class CoordinateSpace(StrEnum):
    """The coordinate spaces v0 knows. More (minimap, map) arrive with the agent."""

    SCREEN_PX = "screen_px"
    """Virtual-desktop physical pixels; origin at the primary monitor's top-left (can be < 0)."""
    CLIENT_PX = "client_px"
    """Physical pixels relative to the top-left of the game window's client area."""


class CoordinateSpaceError(TypeError):
    """A value from one coordinate space was used where another space was required."""


class OutsideClientAreaError(ValueError):
    """A point lies outside the game window's client area."""


class _PixelPoint(ContractModel):
    """Base of the point types; each subclass adds a `space` field pinned to one space."""

    x: int
    y: int

    def offset(self, dx: int, dy: int) -> Self:
        """Return the point moved by (dx, dy) pixels, in the same space."""
        return type(self)(x=self.x + dx, y=self.y + dy)

    def delta(self, other: Self) -> tuple[int, int]:
        """Return (dx, dy) from this point to `other`; both must be in the same space."""
        _require_point(other, type(self))
        return (other.x - self.x, other.y - self.y)


class ScreenPoint(_PixelPoint):
    """A point in `CoordinateSpace.SCREEN_PX`."""

    space: Literal[CoordinateSpace.SCREEN_PX] = CoordinateSpace.SCREEN_PX


class ClientPoint(_PixelPoint):
    """A point in `CoordinateSpace.CLIENT_PX`."""

    space: Literal[CoordinateSpace.CLIENT_PX] = CoordinateSpace.CLIENT_PX


class ClientGeometry(ContractModel):
    """Where the game window's client area was on screen at one moment.

    The input layer reads it from Win32 (`ClientToScreen`, `GetClientRect`) right before it sends
    input; this contract only describes the data.
    """

    origin: ScreenPoint
    """Screen position of the client area's top-left pixel, i.e. of `ClientPoint(x=0, y=0)`."""
    width: PositiveInt
    height: PositiveInt
    dpi: PositiveInt | None = None
    """Monitor DPI at the time, for diagnosis only; conversions never use it."""

    def contains(self, point: ClientPoint) -> bool:
        """Whether `point` lies inside the client area."""
        _require_point(point, ClientPoint)
        return 0 <= point.x < self.width and 0 <= point.y < self.height


def client_to_screen(point: ClientPoint, geometry: ClientGeometry) -> ScreenPoint:
    """Convert a client-area point to the screen; raise if it lies outside the client area."""
    if not geometry.contains(point):
        raise OutsideClientAreaError(f"{point!r} is outside the client area {geometry!r}")
    return ScreenPoint(x=geometry.origin.x + point.x, y=geometry.origin.y + point.y)


def screen_to_client(point: ScreenPoint, geometry: ClientGeometry) -> ClientPoint:
    """Convert a screen point to the client area; raise if it lies outside the client area."""
    _require_point(point, ScreenPoint)
    client = ClientPoint(x=point.x - geometry.origin.x, y=point.y - geometry.origin.y)
    if not geometry.contains(client):
        raise OutsideClientAreaError(f"{point!r} is outside the client area {geometry!r}")
    return client


def _require_point(value: object, expected: type[_PixelPoint]) -> None:
    # Exact type, not isinstance: no point type may stand in for another space.
    if type(value) is not expected:
        raise CoordinateSpaceError(f"expected a {expected.__name__}, got {value!r}")
