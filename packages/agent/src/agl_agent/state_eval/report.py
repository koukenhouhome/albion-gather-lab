"""Scoring the tree per state (ADR 0001, criterion 3; ADR 0012, decision 8; Issue #46).

A state's accuracy counts only the frames that truly are in it: the share of them the tree put in
that state (with the right states above it). Unknown counts as wrong. Each state also needs
enough samples, sessions and visits; the Wilson interval is printed for reference only
(Issue #46, decision 4).
"""

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from agl_agent.state import Layer, Scene
from agl_agent.state_eval.labels import OLDER_LABELS, LabeledFrame

Z_95: Final = 1.959963984540054


@dataclass(frozen=True, slots=True)
class Criteria:
    min_samples: int = 20
    min_sessions: int = 2
    min_visits: int = 4
    min_accuracy: float = 0.95


@dataclass(frozen=True, slots=True)
class Prediction:
    """What the tree said below the window layer."""

    states: tuple[str, ...]
    """The states it went into, from the client layer down."""
    unknown_at: str | None = None
    """The layer it stopped at as unknown; None when it reached a state with no layer below."""
    matched: tuple[str, ...] = ()
    """At `unknown_at`: the states that held there (none, or more than one)."""

    def text(self) -> str:
        parts = list(self.states)
        if self.unknown_at is not None:
            held = f"({'+'.join(self.matched)})" if self.matched else ""
            parts.append(f"unknown{held}")
        return "/".join(parts) if parts else "unknown"


@dataclass(frozen=True, slots=True)
class Target:
    """A state judged from the picture, with the states above it."""

    layer: str
    path: tuple[str, ...]

    @property
    def state(self) -> str:
        return self.path[-1]


def targets(layer: Layer[Scene], above: tuple[str, ...] = ()) -> list[Target]:
    """Every state of `layer` and the layers below it, a layer's states before their children."""
    found = [Target(layer=layer.name, path=(*above, state.name)) for state in layer.states]
    for state in layer.states:
        if state.below is not None:
            found.extend(targets(state.below, (*above, state.name)))
    return found


def wilson(successes: int, trials: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval of a binomial proportion."""
    if trials <= 0:
        raise ValueError("no trials")
    p = successes / trials
    denominator = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denominator
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass(frozen=True, slots=True)
class Outcome:
    frame: LabeledFrame
    prediction: Prediction

    @property
    def exact(self) -> bool:
        """The tree reached exactly the labelled path (or, for `none`, stopped at the top). A label
        older than the layer below its last state (`OLDER_LABELS`) says nothing about that layer."""
        if not self.frame.expected:
            return not self.prediction.states and self.prediction.unknown_at is not None
        expected = self.frame.expected
        reached = self.prediction.states
        if expected in OLDER_LABELS:
            reached = reached[: len(expected)]
        return reached == expected and self.prediction.unknown_at is None


@dataclass(frozen=True, slots=True)
class StateScore:
    target: Target
    samples: int
    sessions: int
    visits: int
    correct: int
    unknown: int
    wrong: int
    confusions: tuple[tuple[str, int], ...]
    """What the misjudged samples were judged as, most frequent first."""
    shortfalls: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.shortfalls

    @property
    def accuracy(self) -> float | None:
        return self.correct / self.samples if self.samples else None

    @property
    def interval(self) -> tuple[float, float] | None:
        return wilson(self.correct, self.samples) if self.samples else None


def score(target: Target, outcomes: Iterable[Outcome], criteria: Criteria) -> StateScore:
    depth = len(target.path)
    samples = [o for o in outcomes if o.frame.counted and o.frame.expected[:depth] == target.path]
    correct = unknown = 0
    confusions: Counter[str] = Counter()
    for outcome in samples:
        got = outcome.prediction.states
        if got[:depth] == target.path:
            correct += 1
            continue
        if len(got) < depth and got == target.path[: len(got)]:
            unknown += 1
        confusions[outcome.prediction.text()] += 1
    n = len(samples)
    sessions = len({o.frame.session for o in samples})
    visits = len({o.frame.visit_key for o in samples})
    shortfalls: list[str] = []
    if n < criteria.min_samples:
        shortfalls.append(f"samples {n} < {criteria.min_samples}")
    if sessions < criteria.min_sessions:
        shortfalls.append(f"sessions {sessions} < {criteria.min_sessions}")
    if visits < criteria.min_visits:
        shortfalls.append(f"visits {visits} < {criteria.min_visits}")
    if n and correct / n < criteria.min_accuracy:
        shortfalls.append(f"accuracy {correct / n:.1%} < {criteria.min_accuracy:.0%}")
    return StateScore(
        target=target,
        samples=n,
        sessions=sessions,
        visits=visits,
        correct=correct,
        unknown=unknown,
        wrong=n - correct - unknown,
        confusions=tuple(confusions.most_common()),
        shortfalls=tuple(shortfalls),
    )


def _percent(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def format_scores(scores: Sequence[StateScore]) -> str:
    header = (
        f"{'layer':<7} {'state':<24} {'n':>3} {'sess':>4} {'visits':>6} {'right':>5} "
        f"{'unknown':>7} {'wrong':>5} {'accuracy':>8}  {'wilson 95%':<15} verdict"
    )
    lines = [header]
    for s in scores:
        interval = s.interval
        bounds = "-" if interval is None else f"{interval[0]:.1%}-{interval[1]:.1%}"
        verdict = "OK" if s.ok else "FAIL " + "; ".join(s.shortfalls)
        lines.append(
            f"{s.target.layer:<7} {'/'.join(s.target.path):<24} {s.samples:>3} {s.sessions:>4} "
            f"{s.visits:>6} {s.correct:>5} {s.unknown:>7} {s.wrong:>5} "
            f"{_percent(s.accuracy):>8}  {bounds:<15} {verdict}"
        )
    return "\n".join(lines)


def format_misjudged(outcomes: Iterable[Outcome]) -> str:
    """Every frame not judged exactly as labelled, counted or not."""
    lines: list[str] = []
    for o in outcomes:
        if o.exact:
            continue
        expected = "/".join(o.frame.expected) or "none (unknown at client)"
        counted = "" if o.frame.counted else "  [not counted]"
        lines.append(
            f"  {o.frame.dataset}/{Path(o.frame.file).name}\n"
            f"      expected {expected}, got {o.prediction.text()}{counted}"
        )
    return "\n".join(lines) if lines else "  none"
