"""The V2 baseline audit and report comparison, without Ultralytics or local assets (Issue #33).

These run in CI. The run against the real model is in test_baseline_eval_real.py.
"""

import math
from pathlib import Path

import pytest

from agl_agent.baseline_eval.__main__ import EXIT_UNUSABLE, main
from agl_agent.baseline_eval.audit import (
    AuditImage,
    ImageBox,
    Prediction,
    audit,
    count_matches,
    format_audit,
    iou,
    label_path_for,
    parse_yolo_labels,
)
from agl_agent.baseline_eval.reference import (
    ALL,
    V2_AUDIT,
    V2_VAL_METRICS,
    BoxMetrics,
    audit_mismatches,
    compare_metrics,
    format_metrics,
)
from agl_contracts.assets import DATA_ROOT_ENV

NAMES = {0: "ore_t3_tin_available", 1: "ore_t3_tin_after"}


def box(class_id: int, x: float, y: float, size: float = 10.0) -> ImageBox:
    return ImageBox(class_id, x, y, x + size, y + size)


def pred(class_id: int, x: float, y: float, conf: float) -> Prediction:
    return Prediction(box(class_id, x, y), conf)


def test_iou_of_identical_disjoint_and_half_overlapping_boxes() -> None:
    assert iou(box(0, 0, 0), box(0, 0, 0)) == 1.0
    assert iou(box(0, 0, 0), box(0, 50, 50)) == 0.0
    # Overlap 5x10 = 50, union 150.
    assert iou(box(0, 0, 0), box(0, 5, 0)) == pytest.approx(1 / 3)
    assert iou(ImageBox(0, 1, 1, 1, 1), ImageBox(0, 1, 1, 1, 1)) == 0.0


def test_count_matches_is_class_aware_and_drops_low_confidence() -> None:
    truth = [box(0, 0, 0), box(1, 100, 100)]
    predictions = [
        pred(0, 0, 0, 0.9),  # TP for class 0
        pred(0, 100, 100, 0.9),  # right place, wrong class: FP for 0, class 1 stays FN
        pred(1, 300, 300, 0.3),  # below 0.5: ignored there, FP at 0.25
    ]
    at_half = count_matches(truth, predictions, 0.5)
    assert (at_half[0].tp, at_half[0].fp, at_half[0].fn) == (1, 1, 0)
    assert (at_half[1].tp, at_half[1].fp, at_half[1].fn) == (0, 0, 1)
    at_quarter = count_matches(truth, predictions, 0.25)
    assert (at_quarter[1].tp, at_quarter[1].fp, at_quarter[1].fn) == (0, 1, 1)


def test_count_matches_takes_the_highest_iou_pair_first() -> None:
    truth = [box(0, 0, 0), box(0, 6, 0)]
    # The first prediction overlaps truth 1 best (IoU 1.0) and truth 0 less (IoU 0.25); greedy by
    # IoU gives it to truth 1, leaving truth 0 to the second prediction.
    predictions = [pred(0, 6, 0, 0.9), pred(0, 1, 0, 0.8)]
    counts = count_matches(truth, predictions, 0.5)
    assert (counts[0].tp, counts[0].fp, counts[0].fn) == (2, 0, 0)


def test_count_matches_rejects_overlap_below_the_match_iou() -> None:
    counts = count_matches([box(0, 0, 0)], [pred(0, 5, 0, 0.9)], 0.5)  # IoU 1/3
    assert (counts[0].tp, counts[0].fp, counts[0].fn) == (0, 1, 1)


def test_audit_sums_images_and_lists_every_class_even_at_zero() -> None:
    images = [
        AuditImage("a.png", [box(0, 0, 0)], [pred(0, 0, 0, 0.6)]),
        AuditImage("b.png", [], []),  # a negative sample
        AuditImage("c.png", [box(0, 0, 0)], [pred(0, 0, 0, 0.4)]),
    ]
    result = audit(images, (0.25, 0.5), NAMES)
    assert (result.counts[0.25][0].tp, result.counts[0.25][0].fn) == (2, 0)
    assert (result.counts[0.5][0].tp, result.counts[0.5][0].fn) == (1, 1)
    assert (result.counts[0.5][1].tp, result.counts[0.5][1].fp, result.counts[0.5][1].fn) == (
        0,
        0,
        0,
    )
    table = format_audit(result, NAMES)
    assert "ore_t3_tin_after" in table
    assert "0.50" in table


def test_parse_yolo_labels_converts_normalized_centers_to_pixel_corners() -> None:
    text = "0 0.5 0.5 0.1 0.2\n\n1 0.25 0.75 0.5 0.5\n"
    boxes = parse_yolo_labels(text, 1920, 1080)
    first = boxes[0]
    assert first.class_id == 0
    assert (first.x1, first.y1, first.x2, first.y2) == pytest.approx((864.0, 432.0, 1056.0, 648.0))
    assert boxes[1].class_id == 1
    assert (boxes[1].x1, boxes[1].y2) == (0.0, 1080.0)
    assert parse_yolo_labels("", 1920, 1080) == []
    with pytest.raises(ValueError, match="expected 5 fields"):
        parse_yolo_labels("0 0.5 0.5", 1920, 1080, source="x.txt")


def test_label_path_follows_the_yolo_layout() -> None:
    image = Path("data") / "images" / "val" / "a.png"
    assert label_path_for(image) == Path("data") / "labels" / "val" / "a.txt"
    with pytest.raises(ValueError, match="images"):
        label_path_for(Path("data") / "val" / "a.png")


def test_old_report_reproduced_exactly_has_no_mismatch() -> None:
    rows = compare_metrics(V2_VAL_METRICS)
    assert [r.name for r in rows] == ["ore_t3_tin_available", "ore_t3_tin_after", ALL]
    assert all(r.max_abs_delta == 0 for r in rows)
    assert "> tolerance" not in format_metrics(rows)


def test_metrics_beyond_tolerance_are_flagged() -> None:
    actual = dict(V2_VAL_METRICS)
    actual[ALL] = BoxMetrics(0.953, 0.857, 0.855, 0.669)  # the FP32 result
    rows = compare_metrics(actual)
    assert rows[-1].max_abs_delta == pytest.approx(0.021)
    assert "> tolerance" in format_metrics(rows)


def test_the_tolerance_is_inclusive_despite_float_error() -> None:
    actual = dict(V2_VAL_METRICS)
    actual[ALL] = BoxMetrics(0.953, 0.857, 0.855, 0.658)  # 0.658 - 0.648 = 0.010000000000000009
    assert compare_metrics(actual)[-1].within()
    actual[ALL] = BoxMetrics(0.953, 0.857, 0.855, 0.659)
    assert not compare_metrics(actual)[-1].within()


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_a_non_finite_metric_never_passes(bad: float) -> None:
    actual = dict(V2_VAL_METRICS)
    actual[ALL] = BoxMetrics(0.953, 0.857, 0.855, bad)  # NaN last: plain max() would skip it
    row = compare_metrics(actual)[-1]
    assert not row.within()
    assert "> tolerance" in format_metrics([row])


def test_a_missing_class_is_an_error() -> None:
    with pytest.raises(KeyError, match="ore_t3_tin_after"):
        compare_metrics({k: v for k, v in V2_VAL_METRICS.items() if k != "ore_t3_tin_after"})


def test_audit_mismatches_against_the_old_audit() -> None:
    images: list[AuditImage] = []
    for (threshold, name), (tp, fp, fn) in V2_AUDIT.items():
        if threshold != 0.25:
            continue
        class_id = next(i for i, n in NAMES.items() if n == name)
        truth = [box(class_id, 20 * i, 0) for i in range(tp + fn)]
        # The first `tp` boxes are found at 0.9 except two "after" boxes found only at 0.3,
        # which reproduces after: TP 4 at 0.25 and TP 2 at 0.5.
        confs = [0.3 if name == "ore_t3_tin_after" and i < 2 else 0.9 for i in range(tp)]
        predictions = [pred(class_id, 20 * i, 0, c) for i, c in enumerate(confs)]
        assert fp == 0
        images.append(AuditImage(name, truth, predictions))
    result = audit(images, (0.25, 0.5), NAMES)
    assert audit_mismatches(result, NAMES) == []
    result.counts[0.5][1].fn += 1
    assert audit_mismatches(result, NAMES) == [
        "conf 0.50 ore_t3_tin_after: expected TP/FP/FN (2, 0, 5), got (2, 0, 6)"
    ]


def test_command_without_a_data_root_exits_2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(DATA_ROOT_ENV, raising=False)
    assert main([]) == EXIT_UNUSABLE


def test_command_with_a_missing_data_root_exits_2(tmp_path: Path) -> None:
    assert main(["--data-root", str(tmp_path / "absent")]) == EXIT_UNUSABLE


def test_ultralytics_setup_failure_exits_2(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import agl_agent.baseline_eval.__main__ as cli

    class FakeReport:
        ok = True
        asset_id = "x"

    class FakeAsset:
        path = "x"

    class FakeManifest:
        def get(self, asset_id: str) -> FakeAsset:
            return FakeAsset()

    def broken_setup(config_dir: Path) -> object:
        raise OSError("torch DLL failed to load")

    def fake_load(path: Path) -> FakeManifest:
        return FakeManifest()

    def fake_verify(*args: object, **kwargs: object) -> list[FakeReport]:
        return [FakeReport()]

    monkeypatch.setattr(cli, "load_manifest", fake_load)
    monkeypatch.setattr(cli, "verify_manifest", fake_verify)
    monkeypatch.setattr(cli, "configure_ultralytics", broken_setup)
    assert main(["--data-root", str(tmp_path)]) == EXIT_UNUSABLE
