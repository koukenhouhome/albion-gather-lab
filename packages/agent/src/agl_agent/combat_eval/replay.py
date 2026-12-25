"""Running the judged code over the clips, in the order they were recorded (Issue #142)."""

from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Final

from agl_agent.combat_eval.labels import Clip, ClipFrame
from agl_agent.state import load_frame
from agl_agent.state.combat import CombatWatcher, KeptBaseline
from agl_contracts import HitEvent, HudReading, Timestamp
from agl_io.capture import Frame

_READERS: Final = 12
_AHEAD: Final = 24
"""Decoded frames waiting at most; a whole one takes 8 MB."""


@dataclass(frozen=True, slots=True)
class Replayed:
    """What the watcher said about one clip."""

    readings: dict[int, HudReading]
    """By frame id."""
    hits: tuple[HitEvent, ...]
    """Each in its last revision."""


def replay(directory: Path, clips: Sequence[Clip]) -> dict[str, Replayed]:
    """One watcher per clip. The avatar baselines go from clip to clip, as the workbench keeps them
    from run to run: after a change of avatar it starts with the old one's."""
    kept: dict[str, KeptBaseline] = {}
    replayed: dict[str, Replayed] = {}
    for clip in clips:
        watcher = CombatWatcher(clip.clip, kept.values())
        readings: dict[int, HudReading] = {}
        hits: dict[str, HitEvent] = {}
        for row, frame in _frames(directory / clip.clip, clip.frames):
            captured = Timestamp(monotonic_ns=row.monotonic_ns, session_ns=row.session_ns)
            seen = watcher.look(frame, row.captured, captured)
            readings[row.frame_id] = seen.reading
            hits.update({hit.hit_id: hit for hit in seen.hits})
            if seen.baseline is not None:
                baseline = seen.baseline.baseline
                kept[baseline.record.baseline_id] = baseline
        replayed[clip.clip] = Replayed(readings, tuple(hits.values()))
    return replayed


def _frames(directory: Path, rows: Sequence[ClipFrame]) -> Iterator[tuple[ClipFrame, Frame]]:
    """The frames in order, decoded a few ahead."""
    waiting: deque[tuple[ClipFrame, Future[Frame]]] = deque()
    left = iter(rows)
    with ThreadPoolExecutor(_READERS) as pool:

        def fill(count: int) -> None:
            for row in islice(left, count):
                waiting.append((row, pool.submit(load_frame, directory / row.file, row.frame_id)))

        fill(_AHEAD)
        while waiting:
            row, frame = waiting.popleft()
            yield row, frame.result()
            fill(1)
