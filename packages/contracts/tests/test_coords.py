"""Coordinate spaces (acceptance criteria 2 and 4).

The `pyright: ignore[...]` comments below are deliberate: each marks a mix-up that pyright
rejects statically. `reportUnnecessaryTypeIgnoreComment` is an error in this repository, so if
pyright ever stopped catching one of these mix-ups, `npm run verify` would fail.
"""

import pytest
from pydantic import ValidationError

from agl_contracts import (
    ClientGeometry,
    ClientPoint,
    CoordinateSpace,
    CoordinateSpaceError,
    MouseClick,
    OutsideClientAreaError,
    ScreenPoint,
    client_to_screen,
    screen_to_client,
)

GEOMETRY = ClientGeometry(origin=ScreenPoint(x=100, y=50), width=1920, height=1080, dpi=144)


def test_every_point_declares_its_space() -> None:
    assert ScreenPoint(x=-5, y=3).space is CoordinateSpace.SCREEN_PX
    assert ClientPoint(x=5, y=3).space is CoordinateSpace.CLIENT_PX
    assert ScreenPoint(x=1, y=2).model_dump(mode="json") == {"x": 1, "y": 2, "space": "screen_px"}


def test_same_coordinates_in_different_spaces_are_not_equal() -> None:
    assert ScreenPoint(x=1, y=2) != ClientPoint(x=1, y=2)


def test_offset_and_delta_stay_in_one_space() -> None:
    a = ClientPoint(x=10, y=20)

    assert a.offset(5, -5) == ClientPoint(x=15, y=15)
    assert a.delta(ClientPoint(x=13, y=24)) == (3, 4)


def test_delta_across_spaces_raises() -> None:
    with pytest.raises(CoordinateSpaceError):
        ClientPoint(x=1, y=2).delta(ScreenPoint(x=1, y=2))  # pyright: ignore[reportArgumentType]


def test_point_of_another_space_is_rejected_as_a_field() -> None:
    with pytest.raises(ValidationError):
        MouseClick(at=ScreenPoint(x=1, y=2))  # pyright: ignore[reportArgumentType]


def test_json_of_another_space_is_rejected() -> None:
    screen_json = ScreenPoint(x=1, y=2).model_dump_json()

    with pytest.raises(ValidationError):
        ClientPoint.model_validate_json(screen_json)


def test_space_cannot_be_overridden() -> None:
    with pytest.raises(ValidationError):
        ClientPoint(x=1, y=2, space=CoordinateSpace.SCREEN_PX)  # pyright: ignore[reportArgumentType]


def test_client_to_screen_translates_by_client_origin() -> None:
    assert client_to_screen(ClientPoint(x=10, y=20), GEOMETRY) == ScreenPoint(x=110, y=70)


def test_screen_to_client_is_the_inverse() -> None:
    point = ClientPoint(x=1919, y=1079)

    assert screen_to_client(client_to_screen(point, GEOMETRY), GEOMETRY) == point


def test_conversion_ignores_dpi() -> None:
    # Per-Monitor DPI Aware V2 (ADR 0004): everything is physical pixels; dpi is diagnostic only.
    other_dpi = GEOMETRY.model_copy(update={"dpi": 96})

    assert client_to_screen(ClientPoint(x=10, y=20), other_dpi) == ScreenPoint(x=110, y=70)


def test_conversion_works_left_of_the_primary_monitor() -> None:
    geometry = ClientGeometry(origin=ScreenPoint(x=-1920, y=0), width=1280, height=720)

    assert client_to_screen(ClientPoint(x=0, y=0), geometry) == ScreenPoint(x=-1920, y=0)
    assert screen_to_client(ScreenPoint(x=-641, y=0), geometry) == ClientPoint(x=1279, y=0)


@pytest.mark.parametrize(
    "point",
    [
        ClientPoint(x=-1, y=0),
        ClientPoint(x=0, y=-1),
        ClientPoint(x=1920, y=0),
        ClientPoint(x=0, y=1080),
    ],
)
def test_client_point_outside_client_area_raises(point: ClientPoint) -> None:
    assert not GEOMETRY.contains(point)
    with pytest.raises(OutsideClientAreaError):
        client_to_screen(point, GEOMETRY)


def test_screen_point_outside_client_area_raises() -> None:
    with pytest.raises(OutsideClientAreaError):
        screen_to_client(ScreenPoint(x=99, y=50), GEOMETRY)


def test_conversions_reject_points_of_the_wrong_space() -> None:
    with pytest.raises(CoordinateSpaceError):
        client_to_screen(ScreenPoint(x=10, y=20), GEOMETRY)  # pyright: ignore[reportArgumentType]
    with pytest.raises(CoordinateSpaceError):
        screen_to_client(ClientPoint(x=10, y=20), GEOMETRY)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    "kwargs",
    [{"width": 0, "height": 1}, {"width": 1, "height": 0}, {"width": 1, "height": 1, "dpi": 0}],
)
def test_geometry_rejects_empty_or_invalid_sizes(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        ClientGeometry.model_validate({"origin": ScreenPoint(x=0, y=0), **kwargs})
