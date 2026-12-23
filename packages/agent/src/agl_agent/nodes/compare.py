"""Compare the live path with the baseline evaluation, and summarise latencies (Issue #87).

Pure Python, like `baseline_eval.audit`: CI tests it without the `detect` dependency group.
Criterion 2: on the same images and thresholds, the live path's precision and recall per class
are within `TOLERANCE` of the baseline's (the fixed-threshold audit of `baseline_eval`).
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from agl_agent.baseline_eval.audit import (
    AuditImage,
    AuditResult,
    ClassCounts,
    ImageBox,
    Prediction,
    iou,
)
from agl_contracts import NodeObservations

TOLERANCE = 0.01
"""Issue #87, criterion 2: the largest allowed difference of a metric."""


def predictions_of(observations: NodeObservations, names: Mapping[int, str]) -> list[Prediction]:
    """The observed nodes as audit predictions; client pixels are the image's pixels."""
    class_of = {name: class_id for class_id, name in names.items()}
    return [
        Prediction(
            ImageBox(class_of[n.label], n.box.x1, n.box.y1, n.box.x2, n.box.y2), n.confidence
        )
        for n in observations.nodes
    ]


def precision(c: ClassCounts) -> float:
    """TP / (TP + FP); 0.0 when nothing was predicted."""
    return c.tp / (c.tp + c.fp) if c.tp + c.fp else 0.0


def recall(c: ClassCounts) -> float:
    """TP / (TP + FN); 0.0 when there is nothing to find."""
    return c.tp / (c.tp + c.fn) if c.tp + c.fn else 0.0


@dataclass(frozen=True, slots=True)
class ComparisonRow:
    threshold: float
    name: str
    baseline: ClassCounts
    live: ClassCounts

    @property
    def precision_diff(self) -> float:
        return precision(self.live) - precision(self.baseline)

    @property
    def recall_diff(self) -> float:
        return recall(self.live) - recall(self.baseline)

    def within(self, tolerance: float) -> bool:
        # A hair of slack: 0.01 written in binary is not exactly 0.01.
        slack = tolerance + 1e-12
        return abs(self.precision_diff) <= slack and abs(self.recall_diff) <= slack


def compare_audits(
    baseline: AuditResult, live: AuditResult, names: Mapping[int, str]
) -> list[ComparisonRow]:
    """One row per threshold and class, in threshold then class id order."""
    rows: list[ComparisonRow] = []
    for threshold, per_class in baseline.counts.items():
        live_per_class = live.counts.get(threshold, {})
        for class_id in sorted(names):
            rows.append(
                ComparisonRow(
                    threshold,
                    names[class_id],
                    per_class.get(class_id, ClassCounts()),
                    live_per_class.get(class_id, ClassCounts()),
                )
            )
    return rows


@dataclass(frozen=True, slots=True)
class BoxAgreement:
    """How closely the live boxes follow the baseline boxes, image by image."""

    pairs: int
    """Live predictions matched to a same-class baseline prediction (IoU >= 0.5)."""
    unmatched_live: int
    unmatched_baseline: int
    min_iou: float
    """The worst IoU among the matched pairs; 1.0 when there are none."""
    max_corner_px: float
    """The largest corner difference among the matched pairs, in pixels."""
    max_confidence_diff: float


def box_agreement(
    baseline: Sequence[AuditImage], live: Sequence[AuditImage], match_iou: float = 0.5
) -> BoxAgreement:
    """Pair every live prediction with the best same-class baseline prediction of its image."""
    pairs = unmatched_live = unmatched_baseline = 0
    min_iou, max_corner, max_conf = 1.0, 0.0, 0.0
    for base_image, live_image in zip(baseline, live, strict=True):
        if base_image.name != live_image.name:
            raise ValueError(f"images out of step: {base_image.name} vs {live_image.name}")
        taken: set[int] = set()
        for p in live_image.predictions:
            best, best_iou = -1, match_iou
            for i, b in enumerate(base_image.predictions):
                if i in taken or b.box.class_id != p.box.class_id:
                    continue
                overlap = iou(p.box, b.box)
                if overlap >= best_iou:
                    best, best_iou = i, overlap
            if best < 0:
                unmatched_live += 1
                continue
            taken.add(best)
            b = base_image.predictions[best]
            pairs += 1
            min_iou = min(min_iou, best_iou)
            corners = (
                abs(p.box.x1 - b.box.x1),
                abs(p.box.y1 - b.box.y1),
                abs(p.box.x2 - b.box.x2),
                abs(p.box.y2 - b.box.y2),
            )
            max_corner = max(max_corner, *corners)
            max_conf = max(max_conf, abs(p.confidence - b.confidence))
        unmatched_baseline += len(base_image.predictions) - len(taken)
    return BoxAgreement(pairs, unmatched_live, unmatched_baseline, min_iou, max_corner, max_conf)


def format_comparison(rows: Sequence[ComparisonRow]) -> str:
    lines = [
        "Live path vs baseline_eval (fixed-threshold audit, IoU >= 0.5, class-aware)",
        f"{'conf':>6}  {'class':<24}{'baseline TP/FP/FN':>18}{'live TP/FP/FN':>16}"
        f"{'P diff':>9}{'R diff':>9}",
    ]
    for r in rows:
        b, v = r.baseline, r.live
        lines.append(
            f"{r.threshold:>6.2f}  {r.name:<24}{f'{b.tp}/{b.fp}/{b.fn}':>18}"
            f"{f'{v.tp}/{v.fp}/{v.fn}':>16}{r.precision_diff:>+9.3f}{r.recall_diff:>+9.3f}"
        )
    return "\n".join(lines)


def format_agreement(a: BoxAgreement) -> str:
    return (
        f"Boxes: {a.pairs} matched, {a.unmatched_live} only live, "
        f"{a.unmatched_baseline} only baseline; worst IoU {a.min_iou:.4f}, "
        f"largest corner difference {a.max_corner_px:.2f} px, "
        f"largest confidence difference {a.max_confidence_diff:.4f}"
    )


@dataclass(frozen=True, slots=True)
class LatencySummary:
    runs: int
    median_ms: float
    p95_ms: float
    max_ms: float


def summarise_latency(samples_ms: Sequence[float]) -> LatencySummary:
    """Median, 95th percentile (nearest rank) and maximum of the timed runs."""
    if not samples_ms:
        raise ValueError("no timed runs")
    ordered = sorted(samples_ms)
    rank = max(1, -(-95 * len(ordered) // 100))  # ceil(0.95 n), nearest-rank percentile
    return LatencySummary(len(ordered), statistics.median(ordered), ordered[rank - 1], ordered[-1])


def format_latency(label: str, s: LatencySummary) -> str:
    return (
        f"{label}: n={s.runs}, median {s.median_ms:.1f} ms, p95 {s.p95_ms:.1f} ms, "
        f"max {s.max_ms:.1f} ms"
    )
