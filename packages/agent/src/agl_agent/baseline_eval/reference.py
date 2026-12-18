"""The old V2 report this evaluation must reproduce (Issue #33, criteria 2 and 3).

Numbers from the old repository's `experiments/spike-013-tin-ore-v2/RESULT.md`, also in the
model card `docs/models/tin_ore_v2.md`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from agl_agent.baseline_eval.audit import AuditResult

TOLERANCE = 0.01
ALL = "all"


@dataclass(frozen=True, slots=True)
class BoxMetrics:
    precision: float
    recall: float
    map50: float
    map50_95: float

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.precision, self.recall, self.map50, self.map50_95)


METRIC_NAMES = ("P", "R", "mAP50", "mAP50-95")

# Keyed by class name; ALL is the mean over classes as Ultralytics reports it.
V2_VAL_METRICS: Mapping[str, BoxMetrics] = {
    "ore_t3_tin_available": BoxMetrics(0.931, 1.000, 0.995, 0.830),
    "ore_t3_tin_after": BoxMetrics(0.975, 0.714, 0.715, 0.466),
    ALL: BoxMetrics(0.953, 0.857, 0.855, 0.648),
}

# (confidence threshold, class name) -> (TP, FP, FN); IoU >= 0.5, NMS IoU 0.7.
V2_AUDIT: Mapping[tuple[float, str], tuple[int, int, int]] = {
    (0.25, "ore_t3_tin_available"): (9, 0, 0),
    (0.25, "ore_t3_tin_after"): (4, 0, 3),
    (0.50, "ore_t3_tin_available"): (9, 0, 0),
    (0.50, "ore_t3_tin_after"): (2, 0, 5),
}
AUDIT_THRESHOLDS = (0.25, 0.50)


@dataclass(frozen=True, slots=True)
class MetricRow:
    name: str
    actual: BoxMetrics
    expected: BoxMetrics

    @property
    def deltas(self) -> tuple[float, float, float, float]:
        a, e = self.actual, self.expected
        return (
            a.precision - e.precision,
            a.recall - e.recall,
            a.map50 - e.map50,
            a.map50_95 - e.map50_95,
        )

    @property
    def max_abs_delta(self) -> float:
        return max(abs(d) for d in self.deltas)


def compare_metrics(
    actual: Mapping[str, BoxMetrics], expected: Mapping[str, BoxMetrics] = V2_VAL_METRICS
) -> list[MetricRow]:
    """Rows in the order of `expected`; a missing class is an error, not a silent pass."""
    missing = [name for name in expected if name not in actual]
    if missing:
        raise KeyError(f"no metrics for {', '.join(missing)}")
    return [MetricRow(name, actual[name], expected[name]) for name in expected]


def audit_mismatches(
    result: AuditResult,
    names: Mapping[int, str],
    expected: Mapping[tuple[float, str], tuple[int, int, int]] = V2_AUDIT,
) -> list[str]:
    """Differences from the old audit, one line each; empty when it matches exactly."""
    ids = {name: class_id for class_id, name in names.items()}
    problems: list[str] = []
    for (threshold, name), want in expected.items():
        per_class = result.counts.get(threshold)
        counts = per_class.get(ids[name]) if per_class is not None and name in ids else None
        got = (counts.tp, counts.fp, counts.fn) if counts is not None else None
        if got != want:
            problems.append(f"conf {threshold:.2f} {name}: expected TP/FP/FN {want}, got {got}")
    return problems


def format_metrics(rows: list[MetricRow], tolerance: float = TOLERANCE) -> str:
    header = f"{'class':<24}" + "".join(f"{m:>23}" for m in METRIC_NAMES)
    lines = [
        "Validation metrics: actual (old report, delta)",
        header,
    ]
    for row in rows:
        cells = "".join(
            f"{a:>8.3f} ({e:.3f}, {d:+.3f})"
            for a, e, d in zip(
                row.actual.as_tuple(), row.expected.as_tuple(), row.deltas, strict=True
            )
        )
        flag = "" if row.max_abs_delta <= tolerance else "  > tolerance"
        lines.append(f"{row.name:<24}{cells}{flag}")
    return "\n".join(lines)
