"""Node observations (Issue #87, criterion 1)."""

from typing import Any

import pytest
from pydantic import ValidationError

from agl_contracts import (
    SCHEMA_VERSION,
    ClientBox,
    ClientPoint,
    CoordinateSpace,
    DetectedNode,
    FrameRef,
    NodeObservations,
    Timestamp,
    dump_record,
    load_record,
)

TS = Timestamp(monotonic_ns=2_000, session_ns=1_000)


def node(confidence: float = 0.9, **box: float) -> DetectedNode:
    corners = {"x1": 10.0, "y1": 20.0, "x2": 60.0, "y2": 80.0} | box
    return DetectedNode(
        label="ore_t3_tin_available", box=ClientBox.model_validate(corners), confidence=confidence
    )


def observations(**overrides: Any) -> NodeObservations:
    fields: dict[str, Any] = {
        "ts": TS,
        "frame": FrameRef(frame_id=7),
        "width": 1920,
        "height": 1080,
        "model": "tin_ore_v2",
        "model_version": "sha256:b6952cec960e",
        "min_confidence": 0.25,
        "inference_ms": 9.0,
        "nodes": (node(0.9), node(0.3)),
    }
    return NodeObservations.model_validate(fields | overrides)


def test_the_record_carries_type_version_frame_and_source() -> None:
    record = observations()

    assert (record.record_type, record.schema_version) == ("node_observations", SCHEMA_VERSION)
    assert record.frame == FrameRef(frame_id=7)
    assert (record.model, record.model_version) == ("tin_ore_v2", "sha256:b6952cec960e")
    assert load_record(dump_record(record)) == record


def test_boxes_declare_the_client_area_coordinate_space() -> None:
    box = node().box

    assert box.space is CoordinateSpace.CLIENT_PX
    assert '"space":"client_px"' in box.model_dump_json()
    with pytest.raises(ValidationError):
        ClientBox.model_validate({"space": "screen_px", "x1": 0, "y1": 0, "x2": 1, "y2": 1})


def test_a_box_has_size_and_a_centre_pixel() -> None:
    box = ClientBox(x1=10.5, y1=20.0, x2=61.5, y2=81.0)

    assert (box.width, box.height) == (51.0, 61.0)
    assert box.center == ClientPoint(x=36, y=50)


@pytest.mark.parametrize(
    "corners",
    [
        {"x1": 5.0, "y1": 0.0, "x2": 5.0, "y2": 1.0},
        {"x1": 0.0, "y1": 9.0, "x2": 1.0, "y2": 3.0},
        {"x1": -1.0, "y1": 0.0, "x2": 1.0, "y2": 1.0},
    ],
    ids=["no-width", "upside-down", "negative"],
)
def test_empty_or_negative_boxes_are_rejected(corners: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        ClientBox.model_validate(corners)


def test_a_box_beyond_the_frame_is_rejected() -> None:
    observations(nodes=(node(x2=1920.0),))  # touching the edge is inside
    with pytest.raises(ValidationError, match="inside the frame"):
        observations(nodes=(node(x2=1920.5),))
    with pytest.raises(ValidationError, match="inside the frame"):
        observations(nodes=(node(y2=1081.0),))


def test_nodes_below_the_floor_are_left_out() -> None:
    with pytest.raises(ValidationError, match="min_confidence"):
        observations(nodes=(node(0.2),))


def test_nodes_are_ordered_by_confidence() -> None:
    with pytest.raises(ValidationError, match="highest first"):
        observations(nodes=(node(0.3), node(0.9)))


def test_a_frame_without_nodes_is_a_valid_observation() -> None:
    assert observations(nodes=()).nodes == ()
