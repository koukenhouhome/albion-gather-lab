"""The live node detection path with a fake detector (Issue #87, criterion 4)."""

from collections.abc import Iterator

import numpy as np
import pytest

from agl_agent.baseline_eval.audit import AuditImage, ClassCounts, ImageBox, Prediction, audit
from agl_agent.nodes import (
    DEFAULT_MIN_CONFIDENCE,
    RawDetection,
    bgra_to_bgr,
    model_version_from_sha256,
    observe_frame,
)
from agl_agent.nodes.compare import (
    TOLERANCE,
    ComparisonRow,
    box_agreement,
    compare_audits,
    format_comparison,
    predictions_of,
    summarise_latency,
)
from agl_agent.nodes.testing import FAKE_NAMES, FakeNodeDetector
from agl_contracts import ClientGeometry, ClientPoint, FrameRef, ScreenPoint, SessionClock
from agl_io.testing import make_frame

GEOMETRY = ClientGeometry(origin=ScreenPoint(x=100, y=50), width=320, height=180)


def clock() -> SessionClock:
    ticks: Iterator[int] = iter(range(1_000, 10**9, 1_000))
    return SessionClock(lambda: next(ticks))


def perf() -> int:
    return 0


def test_the_detector_sees_bgr_pixels_of_the_frame() -> None:
    pixels = np.zeros((180, 320, 4), dtype=np.uint8)
    pixels[10, 20] = (1, 2, 3, 255)  # B, G, R, A
    detector = FakeNodeDetector()

    observe_frame(detector, make_frame(5, 2_000, GEOMETRY, pixels), clock())

    (seen,) = detector.seen
    assert seen.shape == (180, 320, 3)
    assert seen.flags.c_contiguous
    assert tuple(seen[10, 20]) == (1, 2, 3)


def test_bgra_to_bgr_rejects_other_shapes() -> None:
    with pytest.raises(ValueError, match="BGRA"):
        bgra_to_bgr(np.zeros((4, 4, 3), dtype=np.uint8))


def test_boxes_become_client_pixel_nodes_with_frame_and_source() -> None:
    detector = FakeNodeDetector(
        detections=[
            RawDetection(1, 0.4, 10.0, 20.0, 40.0, 60.0),
            RawDetection(0, 0.9, 100.5, 50.25, 151.5, 106.0),
        ],
        model="tin_ore_v2",
        model_version="sha256:b6952cec960e",
    )

    record = observe_frame(detector, make_frame(5, 2_000, GEOMETRY), clock(), perf_ns=perf)

    assert record.frame == FrameRef(frame_id=5)
    assert (record.width, record.height) == (320, 180)
    assert (record.model, record.model_version) == ("tin_ore_v2", "sha256:b6952cec960e")
    assert record.min_confidence == DEFAULT_MIN_CONFIDENCE
    assert record.inference_ms == 0.0
    first, second = record.nodes  # highest confidence first
    assert (first.label, first.confidence) == ("ore_t3_tin_available", 0.9)
    assert (first.box.x1, first.box.y1, first.box.x2, first.box.y2) == (100.5, 50.25, 151.5, 106.0)
    assert first.box.center == ClientPoint(x=126, y=78)
    assert second.label == "ore_t3_tin_after"


def test_boxes_are_clamped_to_the_frame_and_empty_ones_dropped() -> None:
    detector = FakeNodeDetector(
        detections=[
            RawDetection(0, 0.8, -3.0, -1.0, 30.0, 40.0),
            RawDetection(0, 0.7, 300.0, 170.0, 330.5, 181.0),
            RawDetection(0, 0.6, 330.0, 10.0, 340.0, 20.0),  # wholly outside
        ]
    )

    record = observe_frame(detector, make_frame(1, 2_000, GEOMETRY), clock())

    boxes = [(n.box.x1, n.box.y1, n.box.x2, n.box.y2) for n in record.nodes]
    assert boxes == [(0.0, 0.0, 30.0, 40.0), (300.0, 170.0, 320.0, 180.0)]


def test_detections_below_the_floor_are_left_out() -> None:
    class Loose(FakeNodeDetector):
        def detect(self, image: np.ndarray) -> list[RawDetection]:  # ignores its own floor
            return list(self.detections)

    detector = Loose(
        detections=[
            RawDetection(0, 0.24, 1.0, 1.0, 5.0, 5.0),
            RawDetection(0, 0.25, 1.0, 1.0, 5.0, 5.0),
        ]
    )

    record = observe_frame(detector, make_frame(1, 2_000, GEOMETRY), clock())

    assert [n.confidence for n in record.nodes] == [0.25]


def test_a_frame_without_nodes_still_yields_a_record() -> None:
    record = observe_frame(FakeNodeDetector(), make_frame(3, 2_000, GEOMETRY), clock())

    assert record.nodes == ()
    assert record.frame == FrameRef(frame_id=3)


def test_inference_time_covers_the_whole_path() -> None:
    times = iter([1_000_000, 9_500_000])

    record = observe_frame(
        FakeNodeDetector(), make_frame(1, 2_000, GEOMETRY), clock(), perf_ns=lambda: next(times)
    )

    assert record.inference_ms == 8.5


def test_model_version_names_the_weights_by_hash() -> None:
    sha = "b6952cec960e044338d9cdd229b81b44870c6669f21cf32f9f7cefb6b4f5c37d"
    assert model_version_from_sha256(sha) == "sha256:b6952cec960e"


# --- compare (criterion 2's arithmetic) ---------------------------------------------------


def test_observations_turn_back_into_audit_predictions() -> None:
    detector = FakeNodeDetector(detections=[RawDetection(1, 0.5, 1.0, 2.0, 3.0, 4.0)])
    record = observe_frame(detector, make_frame(1, 2_000, GEOMETRY), clock())

    assert predictions_of(record, FAKE_NAMES) == [Prediction(ImageBox(1, 1.0, 2.0, 3.0, 4.0), 0.5)]


def test_identical_predictions_agree_exactly() -> None:
    truth = [ImageBox(0, 0, 0, 10, 10)]
    preds = [
        Prediction(ImageBox(0, 0, 0, 10, 10), 0.9),
        Prediction(ImageBox(1, 50, 50, 60, 60), 0.3),
    ]
    images = [AuditImage("a.png", truth, preds)]
    result = audit(images, [0.25, 0.5], FAKE_NAMES)

    rows = compare_audits(result, result, FAKE_NAMES)

    assert len(rows) == 4
    assert all(r.within(TOLERANCE) for r in rows)
    agreement = box_agreement(images, images)
    assert (agreement.pairs, agreement.unmatched_live, agreement.unmatched_baseline) == (2, 0, 0)
    assert (agreement.min_iou, agreement.max_corner_px, agreement.max_confidence_diff) == (
        1.0,
        0.0,
        0.0,
    )
    assert "+0.000" in format_comparison(rows)


def test_a_lost_detection_shows_as_a_recall_difference() -> None:
    row = ComparisonRow(0.5, "available", ClassCounts(tp=60), ClassCounts(tp=59, fn=1))

    assert row.recall_diff == pytest.approx(-1 / 60)
    assert not row.within(TOLERANCE)
    assert ComparisonRow(0.5, "x", ClassCounts(tp=99, fn=1), ClassCounts(tp=100)).within(0.01)


def test_box_agreement_measures_shifts_and_unmatched_boxes() -> None:
    base = [AuditImage("a.png", [], [Prediction(ImageBox(0, 0, 0, 100, 100), 0.9)])]
    live = [
        AuditImage(
            "a.png",
            [],
            [
                Prediction(ImageBox(0, 1, 0, 100, 100), 0.88),
                Prediction(ImageBox(1, 0, 0, 9, 9), 0.3),
            ],
        )
    ]

    a = box_agreement(base, live)

    assert (a.pairs, a.unmatched_live, a.unmatched_baseline) == (1, 1, 0)
    assert a.min_iou == pytest.approx(0.99)
    assert a.max_corner_px == 1.0
    assert a.max_confidence_diff == pytest.approx(0.02)
    with pytest.raises(ValueError, match="out of step"):
        box_agreement(base, [AuditImage("b.png", [], [])])


def test_latency_summary_uses_the_nearest_rank_percentile() -> None:
    s = summarise_latency([float(v) for v in range(1, 101)])

    assert (s.runs, s.median_ms, s.p95_ms, s.max_ms) == (100, 50.5, 95.0, 100.0)
    assert summarise_latency([7.0]).p95_ms == 7.0
    with pytest.raises(ValueError, match="no timed runs"):
        summarise_latency([])
