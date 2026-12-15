"""Offline report for Issue #25: how often would each change measure wrongly refuse or let through?

Input: session directories written by `agl_io.framesample`, each with a `labels.json` that Claude
or a person writes after looking at the frames:

    {
      "points": {"ore": [812, 247], "ground": [400, 600]},   # client pixels
      "altered": [                                          # when a point's target looked different
        {"point": "ore", "from_s": 61.0, "to_s": null, "what": "gathered"},
        {"point": "ore", "from_s": 130.0, "to_s": 141.0, "what": "inventory open"}
      ],
      "exclude": [{"from_s": 0.0, "to_s": 5.0, "why": "alt-tab"}],   # optional
      "margin_s": 1.0                                       # optional, default 1 s
    }

A point's state at time t is the altered interval it lies in, or "normal". For every interval
(1, 3, 5, 10, 20 s) and every frame i, frame i is paired with the frame closest to t_i + interval,
and each point of that pair becomes

- a negative (should pass) when both frames are normal;
- a positive (should be refused) when the two frames are in different states;
- skipped when either frame is within `margin_s` of a state boundary or an excluded span, or both
  lie in the same altered interval.

For each measure the report gives the threshold that still refuses every positive (just below the
weakest positive), the false-refusal rate of negatives at that threshold per interval, and the
99th percentile of negatives. A threshold between the two satisfies Issue #25 decision 3.
"""

import csv
import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, cast

import cv2
import numpy as np

from agl_contracts import ClientPoint
from agl_io.input.frames import (
    CHANGE_MEASURES,
    ChangeMeasure,
    Grey,
    crop_change,
    grey,
    mean_grey,
    region_box,
)

DEFAULT_INTERVALS_S: Final = (1.0, 3.0, 5.0, 10.0, 20.0)
LABELS_NAME: Final = "labels.json"
_PAIR_TOLERANCE_S: Final = 0.5
_NORMAL: Final = -1


@dataclass(frozen=True, slots=True)
class Span:
    point: str | None
    """None: applies to every point (exclusions)."""
    from_s: float
    to_s: float
    what: str


@dataclass(frozen=True, slots=True)
class Labels:
    points: dict[str, ClientPoint]
    altered: tuple[Span, ...]
    exclude: tuple[Span, ...] = ()
    margin_s: float = 1.0

    def state(self, point: str, t: float) -> int | None:
        """Index of the altered span `point` is in at `t`, `_NORMAL`, or None when `t` is too
        close to a boundary or excluded."""
        for span in self.exclude:
            if span.from_s - self.margin_s <= t <= span.to_s + self.margin_s:
                return None
        for i, span in enumerate(self.altered):
            if span.point != point:
                continue
            if abs(t - span.from_s) < self.margin_s or abs(t - span.to_s) < self.margin_s:
                return None
            if span.from_s < t < span.to_s:
                return i
        return _NORMAL


def _span(raw: object, *, needs_point: bool) -> Span:
    if not isinstance(raw, dict):
        raise ValueError(f"span must be an object: {raw!r}")
    data = cast(dict[str, Any], raw)
    point = data.get("point")
    if needs_point and not isinstance(point, str):
        raise ValueError(f"span needs a point: {data!r}")
    to_s = data.get("to_s")
    return Span(
        point=point if isinstance(point, str) else None,
        from_s=float(data["from_s"]),
        to_s=math.inf if to_s is None else float(to_s),
        what=str(data.get("what", data.get("why", ""))),
    )


def parse_labels(text: str) -> Labels:
    data = cast(dict[str, Any], json.loads(text))
    raw_points = cast(dict[str, Sequence[int]], data["points"])
    points = {name: ClientPoint(x=int(xy[0]), y=int(xy[1])) for name, xy in raw_points.items()}
    altered = tuple(_span(s, needs_point=True) for s in cast(list[object], data.get("altered", [])))
    unknown = {s.point for s in altered} - set(points)
    if unknown:
        raise ValueError(f"altered spans name unknown points: {sorted(str(p) for p in unknown)}")
    exclude = tuple(
        _span(s, needs_point=False) for s in cast(list[object], data.get("exclude", []))
    )
    return Labels(points, altered, exclude, float(data.get("margin_s", 1.0)))


@dataclass(slots=True)
class SampledFrame:
    t_s: float
    file: str
    mean: float
    crops: dict[str, Grey]


def load_session(directory: Path, labels: Labels, size: int) -> list[SampledFrame]:
    """Read every sampled frame once, keeping only what the measures need: the whole-frame mean
    grey and the crop around each labelled point."""
    frames: list[SampledFrame] = []
    with (directory / "frames.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            raw = cv2.imread(str(directory / row["file"]), cv2.IMREAD_COLOR)
            if raw is None:
                raise OSError(f"could not read {directory / row['file']}")
            image = np.asarray(raw, dtype=np.uint8)
            height, width = image.shape[:2]
            crops: dict[str, Grey] = {}
            for name, at in labels.points.items():
                x0, y0, x1, y1 = region_box(at, size, width, height)
                crops[name] = grey(image[y0:y1, x0:x1])
            frames.append(SampledFrame(float(row["t_s"]), row["file"], mean_grey(image), crops))
    return frames


@dataclass(frozen=True, slots=True)
class Sample:
    session: str
    interval_s: float
    point: str
    before: str
    after: str
    changed: bool
    what: str
    scores: dict[ChangeMeasure, float]


def pair_samples(
    session: str,
    frames: Sequence[SampledFrame],
    labels: Labels,
    intervals: Iterable[float] = DEFAULT_INTERVALS_S,
    measures: Sequence[ChangeMeasure] = CHANGE_MEASURES,
) -> list[Sample]:
    times = np.array([f.t_s for f in frames])
    samples: list[Sample] = []
    for interval in intervals:
        for i, a in enumerate(frames):
            j = int(np.argmin(np.abs(times - (a.t_s + interval))))
            if j <= i or abs(times[j] - a.t_s - interval) > _PAIR_TOLERANCE_S:
                continue
            b = frames[j]
            for point in labels.points:
                sa, sb = labels.state(point, a.t_s), labels.state(point, b.t_s)
                if sa is None or sb is None or (sa == sb and sa != _NORMAL):
                    continue
                changed = sa != sb
                what = ""
                if changed:
                    what = labels.altered[sa if sa != _NORMAL else sb].what
                scores: dict[ChangeMeasure, float] = {
                    m: crop_change(m, a.crops[point], b.crops[point], b.mean - a.mean)
                    for m in measures
                }
                samples.append(
                    Sample(session, interval, point, a.file, b.file, changed, what, scores)
                )
    return samples


@dataclass(slots=True)
class MeasureReport:
    measure: ChangeMeasure
    positives: int
    negatives: int
    weakest_positive: float | None
    """Smallest score among the positives: any threshold below it refuses them all."""
    negative_p99: dict[str, float] = field(default_factory=dict[str, float])
    """99th percentile of negatives per interval, and "all" for every interval together."""
    false_refusals_at_zero_miss: dict[str, float] = field(default_factory=dict[str, float])
    """Share of negatives refused at a threshold just below the weakest positive."""
    meets_criteria: bool = False
    """Issue #25 decision 3: no miss and at most 1 % false refusals at every interval."""
    suggested_threshold: float | None = None
    """Midway between the largest per-interval p99 of negatives and the weakest positive."""


def _key(interval: float) -> str:
    return f"{interval:g}s"


def summarize(
    samples: Sequence[Sample], measures: Sequence[ChangeMeasure] = CHANGE_MEASURES
) -> list[MeasureReport]:
    intervals = sorted({s.interval_s for s in samples})
    reports: list[MeasureReport] = []
    for m in measures:
        pos = np.array([s.scores[m] for s in samples if s.changed])
        neg_by = {
            iv: np.array([s.scores[m] for s in samples if not s.changed and s.interval_s == iv])
            for iv in intervals
        }
        neg_all = np.concatenate([v for v in neg_by.values()]) if neg_by else np.array([])
        report = MeasureReport(m, int(pos.size), int(neg_all.size), None)
        for iv, values in [*((_key(iv), v) for iv, v in neg_by.items()), ("all", neg_all)]:
            if values.size:
                report.negative_p99[iv] = round(float(np.percentile(values, 99)), 4)
        if pos.size:
            weakest = float(pos.min())
            report.weakest_positive = round(weakest, 4)
            for iv, values in [*((_key(iv), v) for iv, v in neg_by.items()), ("all", neg_all)]:
                if values.size:
                    rate = float((values >= weakest).mean())
                    report.false_refusals_at_zero_miss[iv] = round(rate, 4)
            worst_p99 = max(
                (float(np.percentile(v, 99)) for v in neg_by.values() if v.size), default=None
            )
            if worst_p99 is not None and worst_p99 < weakest:
                report.meets_criteria = True
                report.suggested_threshold = round((worst_p99 + weakest) / 2, 4)
        reports.append(report)
    return reports


def markdown_table(reports: Sequence[MeasureReport], intervals: Sequence[float]) -> str:
    keys = [_key(iv) for iv in intervals]
    head = ["measure", "positives", "negatives", "weakest positive", *[f"p99 {k}" for k in keys]]
    head += [f"false refusals {k}" for k in keys] + ["meets", "suggested"]
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for r in reports:
        cells = [r.measure, str(r.positives), str(r.negatives), f"{r.weakest_positive}"]
        cells += [f"{r.negative_p99.get(k, '')}" for k in keys]
        cells += [
            f"{100 * r.false_refusals_at_zero_miss[k]:.2f}%"
            if k in r.false_refusals_at_zero_miss
            else ""
            for k in keys
        ]
        cells += ["yes" if r.meets_criteria else "no", f"{r.suggested_threshold}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run_report(
    sessions: Sequence[Path],
    out: Path | None,
    *,
    size: int = 48,
    intervals: Sequence[float] = DEFAULT_INTERVALS_S,
) -> tuple[list[MeasureReport], list[Sample]]:
    """Score every labelled session; write `out` (JSON: reports, worst negatives, weakest
    positives) when given."""
    samples: list[Sample] = []
    for directory in sessions:
        labels = parse_labels((directory / LABELS_NAME).read_text(encoding="utf-8"))
        frames = load_session(directory, labels, size)
        samples += pair_samples(directory.name, frames, labels, intervals)
    reports = summarize(samples)
    if out is not None:
        extremes: dict[str, Any] = {}
        m: ChangeMeasure
        for m in CHANGE_MEASURES:
            neg = sorted((s for s in samples if not s.changed), key=lambda s: -s.scores[m])
            pos = sorted((s for s in samples if s.changed), key=lambda s: s.scores[m])
            extremes[m] = {
                "worst_negatives": [_sample_dict(s) for s in neg[:10]],
                "weakest_positives": [_sample_dict(s) for s in pos[:10]],
            }
        data = {
            "region_px": size,
            "intervals_s": list(intervals),
            "sessions": [d.name for d in sessions],
            "reports": [_report_dict(r) for r in reports],
            "extremes": extremes,
        }
        out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return reports, samples


def _sample_dict(s: Sample) -> dict[str, object]:
    return {
        "session": s.session,
        "interval_s": s.interval_s,
        "point": s.point,
        "before": s.before,
        "after": s.after,
        "what": s.what,
        "scores": {k: round(v, 4) for k, v in s.scores.items()},
    }


def _report_dict(r: MeasureReport) -> dict[str, object]:
    return {
        "measure": r.measure,
        "positives": r.positives,
        "negatives": r.negatives,
        "weakest_positive": r.weakest_positive,
        "negative_p99": r.negative_p99,
        "false_refusals_at_zero_miss": r.false_refusals_at_zero_miss,
        "meets_criteria": r.meets_criteria,
        "suggested_threshold": r.suggested_threshold,
    }
