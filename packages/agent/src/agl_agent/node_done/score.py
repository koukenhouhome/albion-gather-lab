"""Run every labelled episode through a fresh tracker and score it (Issue #88, criterion 3).

An episode of a node gathered to 0/9 is right when its tracker says `NodeDone` at or after the
labelled `done_frame` and at most `tolerance_s` later (decision 4). Saying it earlier is a false
positive: the node still had ore. False positives are told apart by what the settling run that
caused them overlapped: a labelled `panel_hidden` interval, or otherwise a pause in gathering
with the node not empty (criterion 3 reports both separately).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from agl_agent.node_done.labels import (
    Episode,
    Interval,
    IntervalKind,
    LabelError,
    NodeDoneLabels,
    Outcome,
)
from agl_agent.node_done.observe import Observed
from agl_agent.node_done.tracker import (
    NodeDone,
    NodeDoneParams,
    NodeDoneTracker,
    Phase,
    RoundEnded,
)
from agl_agent.state import GAME_LAYER, GATHERING
from agl_agent.state_eval.report import wilson

DEFAULT_TOLERANCE_S: Final = 3.0


class Verdict(StrEnum):
    RIGHT = "right"
    EARLY = "early"
    """`NodeDone` before the node was used up: a false positive."""
    LATE = "late"
    """`NodeDone` more than the tolerance after `done_frame`."""
    MISSED = "missed"
    """No `NodeDone` for a node that was used up."""
    FALSE = "false"
    """`NodeDone` for a node that was not used up in the episode: a false positive."""
    QUIET = "quiet"
    """No `NodeDone` for a node that was not used up: right."""


class FalseKind(StrEnum):
    PANEL_HIDDEN = "panel_hidden"
    NOT_EMPTY = "not_empty"


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    episode: Episode
    session: str
    verdict: Verdict
    done: NodeDone | None
    delay_s: float | None
    """From `done_frame` to the event, for episodes with both."""
    round_ends: int
    """How many `RoundEnded` the tracker reported before it finished."""
    false_kind: FalseKind | None

    @property
    def right(self) -> bool:
        return self.verdict in (Verdict.RIGHT, Verdict.QUIET)


def run_episode(
    episode: Episode,
    session: str,
    frames: Sequence[Observed],
    intervals: Iterable[Interval],
    params: NodeDoneParams,
    tolerance_s: float = DEFAULT_TOLERANCE_S,
) -> EpisodeResult:
    """Feed the episode's frames (of its clip, in order) to a tracker started at its first.

    `LabelError` when the tracker gave up waiting before the gathering in the episode began."""
    inside = [
        o
        for o in frames
        if o.snapshot.frame is not None
        and episode.start_frame <= o.snapshot.frame.frame_id <= episode.end_frame
    ]
    if not inside:
        raise ValueError(f"episode {episode.episode} has no observed frames")
    tracker = NodeDoneTracker(inside[0].snapshot.ts.monotonic_ns, params)
    times = {o.nodes.frame.frame_id: o.snapshot.ts.monotonic_ns for o in inside}
    round_ends = 0
    done: NodeDone | None = None
    for observed in inside:
        event = tracker.update(observed.snapshot, observed.nodes)
        if isinstance(event, RoundEnded):
            round_ends += 1
        elif isinstance(event, NodeDone):
            done = event
            break

    if tracker.phase is Phase.GAVE_UP and any(_gathering(o) for o in inside):
        # Scoring it would say "quiet" or "missed" about a node the tracker never followed (#106).
        raise LabelError(
            f"episode {episode.episode}: gathering starts more than {params.start_timeout_s:g} s"
            " after start_frame; start_frame must be the click on this node"
        )

    delay: float | None = None
    false_kind: FalseKind | None = None
    if episode.outcome is Outcome.DONE:
        assert episode.done_frame is not None
        if done is None:
            verdict = Verdict.MISSED
        else:
            delay = (times[done.last_settled.frame_id] - times[episode.done_frame]) / 1e9
            if done.last_settled.frame_id < episode.done_frame:
                verdict = Verdict.EARLY
            elif delay > tolerance_s:
                verdict = Verdict.LATE
            else:
                verdict = Verdict.RIGHT
    else:
        verdict = Verdict.QUIET if done is None else Verdict.FALSE
    if verdict in (Verdict.EARLY, Verdict.FALSE):
        assert done is not None
        false_kind = _false_kind(episode.clip, done, intervals)
    return EpisodeResult(
        episode=episode,
        session=session,
        verdict=verdict,
        done=done,
        delay_s=delay,
        round_ends=round_ends,
        false_kind=false_kind,
    )


def _gathering(observed: Observed) -> bool:
    return any(r.layer == GAME_LAYER and r.state == GATHERING for r in observed.snapshot.path)


def _false_kind(clip: str, done: NodeDone, intervals: Iterable[Interval]) -> FalseKind:
    first, last = done.first_settled.frame_id, done.last_settled.frame_id
    for interval in intervals:
        if (
            interval.kind is IntervalKind.PANEL_HIDDEN
            and interval.clip == clip
            and interval.start_frame <= last
            and first <= interval.end_frame
        ):
            return FalseKind.PANEL_HIDDEN
    return FalseKind.NOT_EMPTY


def run_all(
    labels: NodeDoneLabels,
    observed: Sequence[Observed],
    params: NodeDoneParams,
    tolerance_s: float = DEFAULT_TOLERANCE_S,
) -> list[EpisodeResult]:
    by_clip: dict[str, list[Observed]] = {}
    for o in observed:
        by_clip.setdefault(o.clip, []).append(o)
    results: list[EpisodeResult] = []
    for episode in labels.episodes:
        clip = labels.clips[episode.clip]
        results.append(
            run_episode(
                episode,
                clip.session,
                by_clip.get(episode.clip, []),
                labels.intervals,
                params,
                tolerance_s,
            )
        )
    return results


@dataclass(frozen=True, slots=True)
class Criteria:
    """Issue #88 criterion 3 (#86, decision 3)."""

    min_done: int = 20
    min_sessions: int = 2
    min_accuracy: float = 0.95
    max_false_panel_hidden: int = 0
    max_false_not_empty: int = 0


@dataclass(frozen=True, slots=True)
class Summary:
    episodes: int
    done_episodes: int
    sessions: int
    """Sessions with at least one node gathered to 0/9."""
    right: int
    by_verdict: dict[Verdict, int]
    false_panel_hidden: int
    false_not_empty: int
    round_ends: int
    delays_s: tuple[float, ...]
    """Of the right events."""

    @property
    def accuracy(self) -> float | None:
        return self.right / self.episodes if self.episodes else None

    def shortfalls(self, criteria: Criteria) -> list[str]:
        """Why the results fall short of `criteria`; empty when they meet it."""
        problems: list[str] = []
        if self.done_episodes < criteria.min_done:
            problems.append(f"{self.done_episodes} nodes used up < {criteria.min_done}")
        if self.sessions < criteria.min_sessions:
            problems.append(f"{self.sessions} sessions < {criteria.min_sessions}")
        accuracy = self.accuracy
        if accuracy is None or accuracy < criteria.min_accuracy:
            shown = "n/a" if accuracy is None else f"{accuracy:.1%}"
            problems.append(f"accuracy {shown} < {criteria.min_accuracy:.0%}")
        if self.false_panel_hidden > criteria.max_false_panel_hidden:
            problems.append(f"{self.false_panel_hidden} false positives with the panel hidden")
        if self.false_not_empty > criteria.max_false_not_empty:
            problems.append(f"{self.false_not_empty} false positives with the node not empty")
        return problems


def summarise(results: Sequence[EpisodeResult]) -> Summary:
    counts = {verdict: 0 for verdict in Verdict}
    for result in results:
        counts[result.verdict] += 1
    done = [r for r in results if r.episode.outcome is Outcome.DONE]
    return Summary(
        episodes=len(results),
        done_episodes=len(done),
        sessions=len({r.session for r in done}),
        right=sum(r.right for r in results),
        by_verdict=counts,
        false_panel_hidden=sum(r.false_kind is FalseKind.PANEL_HIDDEN for r in results),
        false_not_empty=sum(r.false_kind is FalseKind.NOT_EMPTY for r in results),
        round_ends=sum(r.round_ends for r in results),
        delays_s=tuple(
            r.delay_s for r in results if r.verdict is Verdict.RIGHT and r.delay_s is not None
        ),
    )


def format_summary(summary: Summary) -> str:
    lines = [
        f"episodes {summary.episodes}: {summary.done_episodes} nodes used up,"
        f" {summary.episodes - summary.done_episodes} not; {summary.sessions} sessions",
    ]
    if summary.episodes:
        low, high = wilson(summary.right, summary.episodes)
        lines.append(
            f"right {summary.right}/{summary.episodes} = {summary.right / summary.episodes:.1%}"
            f"  (Wilson 95% {low:.1%}..{high:.1%})"
        )
    lines.append(
        "verdicts: " + ", ".join(f"{v.value} {n}" for v, n in summary.by_verdict.items() if n)
    )
    lines.append(
        f"false positives: panel hidden {summary.false_panel_hidden},"
        f" node not empty {summary.false_not_empty}"
    )
    lines.append(f"pauses with a live node seen (RoundEnded): {summary.round_ends}")
    if summary.delays_s:
        delays = sorted(summary.delays_s)
        lines.append(
            f"delay after done_frame: median {delays[len(delays) // 2]:.2f} s,"
            f" max {delays[-1]:.2f} s"
        )
    return "\n".join(lines)


def format_results(results: Iterable[EpisodeResult]) -> str:
    rows = ["episode              session  verdict  event frame  delay   confidence  rounds"]
    for r in results:
        frame = "-" if r.done is None else str(r.done.last_settled.frame_id)
        delay = "-" if r.delay_s is None else f"{r.delay_s:+.2f}s"
        confidence = "-" if r.done is None else f"{r.done.confidence:.3f}"
        kind = "" if r.false_kind is None else f"  ({r.false_kind.value})"
        rows.append(
            f"{r.episode.episode:<20} {r.session:<8} {r.verdict.value:<8} {frame:>11}"
            f"  {delay:>6}  {confidence:>10}  {r.round_ends:>6}{kind}"
        )
    return "\n".join(rows)
