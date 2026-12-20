"""Fixed-threshold, class-aware detection audit (Issue #33, criterion 3).

Pure Python on purpose: it does not import Ultralytics, so CI tests it without the `detect`
dependency group. Boxes are in the pixel coordinate system of the dataset image (a full
1920x1080 screenshot for tin_ore_state_v2), corners as (x1, y1, x2, y2).

Matching follows the old V2 audit (old repository, spike-013 `audit_validation.py`), rewritten
here: predictions below the confidence threshold are dropped, every same-class pair of truth and
prediction is ranked by IoU, and pairs are taken greedily from the highest IoU down while
IoU >= the match threshold and neither box is matched yet.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

MATCH_IOU = 0.5


@dataclass(frozen=True, slots=True)
class ImageBox:
    """An axis-aligned box in image pixel coordinates (x1, y1) top-left, (x2, y2) bottom-right."""

    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True, slots=True)
class Prediction:
    box: ImageBox
    confidence: float


@dataclass(slots=True)
class ClassCounts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, other: ClassCounts) -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn


@dataclass(frozen=True, slots=True)
class AuditImage:
    """Ground truth and raw predictions (already above a low floor) of one image."""

    name: str
    truth: Sequence[ImageBox]
    predictions: Sequence[Prediction]


@dataclass(slots=True)
class AuditResult:
    """Counts per confidence threshold, then per class id."""

    match_iou: float
    counts: dict[float, dict[int, ClassCounts]] = field(default_factory=lambda: {})


def iou(a: ImageBox, b: ImageBox) -> float:
    """Intersection over union of two boxes; 0.0 when the union is empty."""
    overlap_w = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    overlap_h = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    overlap = overlap_w * overlap_h
    area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    union = area_a + area_b - overlap
    return overlap / union if union > 0 else 0.0


def count_matches(
    truth: Sequence[ImageBox],
    predictions: Sequence[Prediction],
    threshold: float,
    match_iou: float = MATCH_IOU,
) -> dict[int, ClassCounts]:
    """TP, FP and FN per class id for one image at one confidence threshold."""
    kept = [p for p in predictions if p.confidence >= threshold]
    pairs = sorted(
        (
            (iou(t, p.box), ti, pi)
            for ti, t in enumerate(truth)
            for pi, p in enumerate(kept)
            if t.class_id == p.box.class_id
        ),
        reverse=True,
    )
    matched_truth: set[int] = set()
    matched_pred: set[int] = set()
    for overlap, ti, pi in pairs:
        if overlap < match_iou:
            break
        if ti not in matched_truth and pi not in matched_pred:
            matched_truth.add(ti)
            matched_pred.add(pi)
    counts: dict[int, ClassCounts] = {}
    for ti, t in enumerate(truth):
        bucket = counts.setdefault(t.class_id, ClassCounts())
        if ti in matched_truth:
            bucket.tp += 1
        else:
            bucket.fn += 1
    for pi, p in enumerate(kept):
        if pi not in matched_pred:
            counts.setdefault(p.box.class_id, ClassCounts()).fp += 1
    return counts


def audit(
    images: Iterable[AuditImage],
    thresholds: Sequence[float],
    class_ids: Iterable[int],
    match_iou: float = MATCH_IOU,
) -> AuditResult:
    """Sum the per-image counts; every listed class appears in every threshold, even at zero."""
    ids = list(class_ids)
    result = AuditResult(match_iou=match_iou)
    for threshold in thresholds:
        result.counts[threshold] = {class_id: ClassCounts() for class_id in ids}
    for image in images:
        for threshold in thresholds:
            per_class = result.counts[threshold]
            for class_id, counts in count_matches(
                image.truth, image.predictions, threshold, match_iou
            ).items():
                per_class.setdefault(class_id, ClassCounts()).add(counts)
    return result


def parse_yolo_labels(
    text: str, width: int, height: int, *, source: str = "labels"
) -> list[ImageBox]:
    """Parse a YOLO label file (`class cx cy w h`, normalized) into image pixel boxes."""
    boxes: list[ImageBox] = []
    for number, line in enumerate(text.splitlines(), start=1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5:
            raise ValueError(f"{source}:{number}: expected 5 fields, got {len(fields)}")
        class_id = int(fields[0])
        cx, cy, w, h = (float(v) for v in fields[1:])
        boxes.append(
            ImageBox(
                class_id,
                (cx - w / 2) * width,
                (cy - h / 2) * height,
                (cx + w / 2) * width,
                (cy + h / 2) * height,
            )
        )
    return boxes


def label_path_for(image: Path) -> Path:
    """YOLO layout: `.../images/<split>/<name>.png` -> `.../labels/<split>/<name>.txt`."""
    parts = list(image.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    raise ValueError(f"{image} is not under an 'images' directory")


def label_cache_path(dataset: Path, image_dir: str) -> Path:
    """Where Ultralytics caches the parsed labels of `image_dir` (a data.yaml split entry).

    It swaps `images` for `labels` and puts `<label dir>.cache` beside the label directory:
    `images/val` -> `labels/val.cache`, `images` -> `labels.cache`.
    """
    label_dir = label_path_for(dataset / image_dir / "x.png").parent
    return label_dir.with_suffix(".cache")


def format_audit(result: AuditResult, names: Mapping[int, str]) -> str:
    lines = [
        f"Fixed-threshold audit (IoU >= {result.match_iou}, class-aware)",
        f"{'conf':>6}  {'class':<24}{'TP':>4}{'FP':>4}{'FN':>4}",
    ]
    for threshold, per_class in result.counts.items():
        for class_id in sorted(per_class):
            c = per_class[class_id]
            name = names.get(class_id, str(class_id))
            lines.append(f"{threshold:>6.2f}  {name:<24}{c.tp:>4}{c.fp:>4}{c.fn:>4}")
    return "\n".join(lines)
