"""Comparing what the watcher said with the labels (Issue #142, criteria 2 and 3).

Clips with another avatar than the first clip's are scored by themselves (`Part.CHANGED`) and do
not count towards the criteria. Unknown is never right.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from agl_agent.combat_eval.labels import (
    CELLS,
    JUDGED,
    UNREADABLE,
    Clip,
    CombatLabels,
    Hit,
    Shown,
    all_picks,
)
from agl_agent.combat_eval.replay import Replayed
from agl_agent.state_eval.report import wilson
from agl_contracts import Gauge, HitEvent, HudReading

HIT_WINDOW_S: Final = 0.5
"""How far an event may lie from the labelled hit it stands for: two frames of a recording."""
UNKNOWN: Final = "unknown"


@dataclass(frozen=True, slots=True)
class Criteria:
    min_samples: int = 20
    min_accuracy: float = 0.95
    min_hits: int = 30
    min_figures: int = 200
    min_figure_accuracy: float = 0.99


@dataclass(frozen=True, slots=True)
class Judged:
    """One thing the labels and the watcher both speak about."""

    clip: str
    frame_id: int
    what: str
    """A situation, or the bar a number stands on."""
    expected: str
    got: str
    """`UNKNOWN`, for a number followed by the reason."""

    @property
    def right(self) -> bool:
        return self.got == self.expected

    @property
    def unknown(self) -> bool:
        return self.got.startswith(UNKNOWN)


@dataclass(frozen=True, slots=True)
class HitResult:
    hit: Hit
    event: HitEvent | None
    late_s: float = 0.0
    """The event's time minus the label's."""

    @property
    def damage_right(self) -> bool:
        return self.event is not None and self.event.damage == self.hit.damage


@dataclass(frozen=True, slots=True)
class Score:
    """The results of one avatar's clips."""

    situations: tuple[Judged, ...]
    figures: tuple[Judged, ...]
    hits: tuple[HitResult, ...]
    extra: tuple[tuple[str, HitEvent], ...]
    """Events that stand for no labelled hit, with their clip."""
    all_frames: Counter[tuple[str, str]]
    """(expected, got) over every labelled frame, right after a change too."""

    def shortfalls(self, criteria: Criteria) -> list[str]:
        short: list[str] = []
        for shown in JUDGED:
            samples = [j for j in self.situations if j.what == shown]
            right = sum(j.right for j in samples)
            if len(samples) < criteria.min_samples:
                short.append(f"{shown}: {len(samples)} samples < {criteria.min_samples}")
            elif right / len(samples) < criteria.min_accuracy:
                short.append(f"{shown}: {right}/{len(samples)} < {criteria.min_accuracy:.0%}")
        found = sum(h.event is not None for h in self.hits)
        if len(self.hits) < criteria.min_hits:
            short.append(f"hits: {len(self.hits)} < {criteria.min_hits}")
        if found < len(self.hits):
            short.append(f"hits: {len(self.hits) - found} missed")
        right = sum(j.right for j in self.figures)
        if len(self.figures) < criteria.min_figures:
            short.append(f"numbers: {len(self.figures)} < {criteria.min_figures}")
        elif right / len(self.figures) < criteria.min_figure_accuracy:
            short.append(
                f"numbers: {right}/{len(self.figures)} < {criteria.min_figure_accuracy:.0%}"
            )
        return short

    def summary(self) -> dict[str, object]:
        """The counts, for the ledger."""
        return {
            "situations": {
                shown.value: [
                    sum(j.right for j in self.situations if j.what == shown),
                    sum(j.what == shown for j in self.situations),
                ]
                for shown in JUDGED
            },
            "hits_found": [sum(h.event is not None for h in self.hits), len(self.hits)],
            "hits_extra": len(self.extra),
            "numbers": [sum(j.right for j in self.figures), len(self.figures)],
            "numbers_wrong": sum(not j.right and not j.unknown for j in self.figures),
        }


def situation_of(reading: HudReading) -> str:
    return UNKNOWN if reading.situation is None else reading.situation.value


def _gauge(gauge: Gauge | None) -> str:
    if gauge is None:
        return f"{UNKNOWN} (no bar)"
    if not gauge.known:
        return f"{UNKNOWN} ({gauge.problem}, read {gauge.text!r})"
    return f"{gauge.current}/{gauge.maximum}"


def _gauges(reading: HudReading) -> dict[str, Gauge | None]:
    target = reading.target
    return {
        "hp": reading.hp,
        "mp": reading.mp,
        "target_hp": None if target is None else target.hp,
        "target_mp": None if target is None else target.mp,
    }


def match_hits(
    clip: Clip, hits: Sequence[Hit], events: Sequence[HitEvent]
) -> tuple[list[HitResult], list[HitEvent]]:
    """Pair each labelled hit with at most one event within `HIT_WINDOW_S`, the closest pairs first;
    the events left over are the extra ones."""
    at = {frame.frame_id: frame.monotonic_ns for frame in clip.frames}
    pairs = sorted(
        (abs(event.ts.monotonic_ns - at[hit.frame_id]), h, e)
        for h, hit in enumerate(hits)
        for e, event in enumerate(events)
        if abs(event.ts.monotonic_ns - at[hit.frame_id]) <= HIT_WINDOW_S * 1e9
    )
    taken: dict[int, int] = {}
    for _, h, e in pairs:
        if h not in taken and e not in taken.values():
            taken[h] = e
    results = [
        HitResult(hit, None)
        if h not in taken
        else HitResult(
            hit,
            events[taken[h]],
            (events[taken[h]].ts.monotonic_ns - at[hit.frame_id]) / 1e9,
        )
        for h, hit in enumerate(hits)
    ]
    return results, [event for e, event in enumerate(events) if e not in taken.values()]


def score(labels: CombatLabels, replayed: Mapping[str, Replayed], *, changed: bool) -> Score:
    """The clips of the first avatar, or with `changed` those of every other one."""
    names = [name for name in labels.clips if labels.changed(name) is changed]
    stays = [stay for stay in labels.stays if stay.clip in names]
    situations = [
        Judged(
            pick.stay.clip,
            pick.frame.frame_id,
            pick.stay.situation.value,
            pick.stay.situation.value,
            situation_of(replayed[pick.stay.clip].readings[pick.frame.frame_id]),
        )
        for pick in all_picks(stays)
    ]
    figures: list[Judged] = []
    for row in labels.figures:
        if row.clip not in names:
            continue
        gauges = _gauges(replayed[row.clip].readings[row.frame_id])
        figures.extend(
            Judged(row.clip, row.frame_id, cell, row.cells[cell], _gauge(gauges[cell]))
            for cell in CELLS
            if row.cells[cell] not in ("", UNREADABLE)
        )
    hits: list[HitResult] = []
    extra: list[tuple[str, HitEvent]] = []
    for name in names:
        found, left = match_hits(
            labels.clips[name], [h for h in labels.hits if h.clip == name], replayed[name].hits
        )
        hits.extend(found)
        extra.extend((name, event) for event in left)
    all_frames = Counter(
        (stay.situation.value, situation_of(replayed[stay.clip].readings[frame.frame_id]))
        for stay in stays
        if stay.situation is not Shown.UNCLEAR
        for frame in stay.frames
    )
    return Score(tuple(situations), tuple(figures), tuple(hits), tuple(extra), all_frames)


def _share(right: int, total: int) -> str:
    if not total:
        return "0/0"
    low, high = wilson(right, total)
    return f"{right}/{total} = {right / total:.1%} (Wilson 95% {low:.1%}-{high:.1%})"


def _listed(lines: Sequence[str]) -> list[str]:
    return [f"    {line}" for line in lines] or ["    none"]


def format_score(title: str, result: Score) -> str:
    lines = [title, "", "  situation on the picked frames"]
    for shown in JUDGED:
        samples = [j for j in result.situations if j.what == shown]
        unknown = sum(j.unknown for j in samples)
        lines.append(
            f"    {shown:<10} {_share(sum(j.right for j in samples), len(samples))}, "
            f"unknown {unknown}"
        )
    lines.append("  picked frames judged otherwise:")
    lines += _listed(
        [
            f"{j.clip} frame {j.frame_id}: {j.expected}, got {j.got}"
            for j in result.situations
            if not j.right
        ]
    )
    lines.append("  every frame, right after a change too (labelled -> judged: frames):")
    lines += _listed(
        [
            f"{expected} -> {got}: {count}"
            for (expected, got), count in sorted(result.all_frames.items())
        ]
    )
    found = [h for h in result.hits if h.event is not None]
    lines += [
        "",
        f"  hits found {len(found)} of {len(result.hits)}, "
        f"with the right damage {sum(h.damage_right for h in found)}; extra {len(result.extra)}",
        "  missed:",
    ]
    lines += _listed(
        [
            f"{h.hit.clip} frame {h.hit.frame_id}: {h.hit.hp_before} -> {h.hit.hp_after}"
            for h in result.hits
            if h.event is None
        ]
    )
    lines.append("  found with another damage:")
    lines += _listed(
        [
            f"{h.hit.clip} frame {h.hit.frame_id}: {h.hit.damage}, got "
            f"{h.event.damage if h.event and h.event.damage is not None else UNKNOWN}"
            for h in found
            if not h.damage_right
        ]
    )
    lines.append("  extra (nothing was labelled there):")
    lines += _listed(
        [
            f"{clip} frame {event.frame.frame_id}: damage "
            f"{event.damage if event.damage is not None else UNKNOWN}, "
            f"confidence {event.confidence:.2f}"
            for clip, event in result.extra
        ]
    )
    figures = result.figures
    different = len({(j.what, j.expected) for j in figures})
    lines += [
        "",
        f"  numbers {_share(sum(j.right for j in figures), len(figures))}, "
        f"unknown {sum(j.unknown for j in figures)}; {different} different ones",
        "  read wrong without saying unknown:",
    ]
    lines += _listed(
        [
            f"{j.clip} frame {j.frame_id} {j.what}: {j.expected}, got {j.got}"
            for j in figures
            if not j.right and not j.unknown
        ]
    )
    lines.append("  unknown:")
    lines += _listed(
        [
            f"{j.clip} frame {j.frame_id} {j.what}: {j.expected}, {j.got}"
            for j in figures
            if j.unknown
        ]
    )
    return "\n".join(lines)
