"""Frames that decisions cite, kept on disk so they can be checked later (Issue #55).

ADR 0001 (completion condition 1) checks every `node_done` by looking at the picture around it, and
decision records name frames only by run id and frame id. This module keeps those pictures:

- every frame a decision cites (the snapshot's frame, and the frames `record_decision` names) as a
  lossless PNG: `<frames root>/<run_id>/f<frame_id>.png`;
- for every `node_done`, a short clip of the picture around it, taken from `RecentFrames`, a ring
  of JPEGs at `CLIP_FPS` holding the last `CLIP_BEFORE_S + CLIP_AFTER_S` seconds:
  `<frames root>/<run_id>/clips/<decision_id>/f<frame_id>.jpg` plus `clip.json`, written last,
  which lists the frames with their times relative to the decision.

The ring has a fixed size (CLAUDE.md: no unbounded frame queues): about 50 JPEGs, some 20 MB at
1080p. The frames root has a size limit; `clean_up` deletes whole runs, oldest first, when the root
outgrows it, sparing the current run and runs marked with a `KEEP` file (Issue #55, decision 4).
"""

import json
import os
import re
import shutil
import threading
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from agl_contracts import Timestamp
from agl_io.capture import Frame
from agl_workbench.screenshot import encode

CLIP_FPS: Final = 2
CLIP_BEFORE_S: Final = 20
CLIP_AFTER_S: Final = 5
RING_SIZE: Final = CLIP_FPS * (CLIP_BEFORE_S + CLIP_AFTER_S)
"""Enough for a whole clip: when the wait after a decision ends, its first frames are still kept."""
_MIN_GAP_NS: Final = int(0.9e9 / CLIP_FPS)
"""Frames closer than this to the previous one are skipped, whoever offers them."""
SIZE_LIMIT_BYTES: Final = 20 * 10**9
KEEP_MARKER: Final = "KEEP"
CLIP_INDEX: Final = "clip.json"
RUN_ID: Final = re.compile(r"\d{8}-\d{6}-[0-9a-f]{4}")
"""The names `decisions.new_run_id` gives runs; `clean_up` deletes nothing else."""


@dataclass(frozen=True, slots=True)
class ClipFrame:
    """One frame of the ring: its id, when it was captured, and its JPEG."""

    frame_id: int
    ts: Timestamp
    jpeg: bytes


class RecentFrames:
    """The last `RING_SIZE` frames at about `CLIP_FPS`, as JPEGs. Thread-safe."""

    def __init__(self, size: int = RING_SIZE) -> None:
        self._frames: deque[ClipFrame] = deque(maxlen=size)
        self._lock = threading.Lock()

    def offer(self, frame: Frame) -> bool:
        """Keep `frame` unless it is not newer than the last one or comes too soon after it."""
        meta = frame.meta
        with self._lock:
            last = self._frames[-1] if self._frames else None
        if last is not None and (
            meta.frame_id <= last.frame_id
            or meta.ts.monotonic_ns - last.ts.monotonic_ns < _MIN_GAP_NS
        ):
            return False
        jpeg = encode(frame.pixels, "jpeg")  # outside the lock: about 10 ms at 1080p
        with self._lock:
            newest = self._frames[-1] if self._frames else None
            if newest is not None and (
                meta.frame_id <= newest.frame_id
                or meta.ts.monotonic_ns - newest.ts.monotonic_ns < _MIN_GAP_NS
            ):
                return False  # another caller got there first
            self._frames.append(ClipFrame(meta.frame_id, meta.ts, jpeg))
        return True

    def since(self, monotonic_ns: int) -> tuple[ClipFrame, ...]:
        """The kept frames captured at or after `monotonic_ns`, oldest first."""
        with self._lock:
            return tuple(f for f in self._frames if f.ts.monotonic_ns >= monotonic_ns)

    def between(self, start_ns: int, end_ns: int) -> tuple[ClipFrame, ...]:
        """The kept frames captured from `start_ns` to `end_ns` (both included), oldest first."""
        return tuple(f for f in self.since(start_ns) if f.ts.monotonic_ns <= end_ns)


class FrameStore:
    """The frames of one workbench run under `<root>/<run_id>/`."""

    def __init__(self, root: Path, run_id: str) -> None:
        self.root = root
        self.run_id = run_id
        self._lock = threading.Lock()

    @property
    def run_dir(self) -> Path:
        return self.root / self.run_id

    def frame_path(self, frame_id: int) -> Path:
        return frame_path(self.root, self.run_id, frame_id)

    def clip_dir(self, decision_id: str) -> Path:
        return clip_dir(self.root, self.run_id, decision_id)

    def save_frame(self, frame: Frame) -> Path:
        """Write `frame` as a lossless PNG, unless it is already there. Raises `OSError`."""
        path = self.frame_path(frame.meta.frame_id)
        with self._lock:
            if path.exists():
                return path
        png = encode(frame.pixels, "png")  # about 0.2 s at 1080p; not under the lock
        with self._lock:
            if not path.exists():
                write_whole(path, png)
        return path

    def save_clip(self, decision_id: str, frames: Sequence[ClipFrame], event: Timestamp) -> Path:
        """Write the clip of one decision; `clip.json` last, so its presence means complete."""
        directory = self.clip_dir(decision_id)
        entries: list[dict[str, object]] = []
        for clip_frame in frames:
            name = f"f{clip_frame.frame_id}.jpg"
            write_whole(directory / name, clip_frame.jpeg)
            entries.append(
                {
                    "file": name,
                    "frame_id": clip_frame.frame_id,
                    "monotonic_ns": clip_frame.ts.monotonic_ns,
                    "session_ns": clip_frame.ts.session_ns,
                    "offset_ms": (clip_frame.ts.monotonic_ns - event.monotonic_ns) // 1_000_000,
                }
            )
        index = {
            "run_id": self.run_id,
            "decision_id": decision_id,
            "event_monotonic_ns": event.monotonic_ns,
            "event_session_ns": event.session_ns,
            "fps": CLIP_FPS,
            "frames": entries,
        }
        write_whole(directory / CLIP_INDEX, json.dumps(index, indent=2).encode("utf-8"))
        return directory


def frame_path(root: Path, run_id: str, frame_id: int) -> Path:
    """Where the PNG of frame `frame_id` of run `run_id` is kept."""
    return root / run_id / f"f{frame_id}.png"


def clip_dir(root: Path, run_id: str, decision_id: str) -> Path:
    """Where the clip of decision `decision_id` of run `run_id` is kept."""
    return root / run_id / "clips" / decision_id


def write_whole(path: Path, data: bytes) -> None:
    """Write `data` to a temporary name, then rename it, so a failed write (a full disk) never
    leaves a cut-off file under the real name."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    try:
        with partial.open("wb") as file:
            file.write(data)
        os.replace(partial, path)
    except OSError:
        partial.unlink(missing_ok=True)
        raise


@dataclass(frozen=True, slots=True)
class CleanUp:
    """What `clean_up` found and did."""

    total_bytes: int
    """The size of the frames root before cleaning."""
    removed: tuple[str, ...]
    """Run ids deleted, oldest first."""
    left_bytes: int
    """The size afterwards; above the limit when only spared runs are left."""


def clean_up(root: Path, current_run: str, limit_bytes: int = SIZE_LIMIT_BYTES) -> CleanUp:
    """Delete whole runs, oldest first, until the frames root fits into `limit_bytes`.

    Run ids start with their local start time, so their names sort oldest first. The current run
    and runs whose directory holds a `KEEP` file are never deleted. Raises `OSError` when a run
    cannot be measured or deleted."""
    if not root.is_dir():
        return CleanUp(0, (), 0)
    # Only directories named like a workbench run: anything else in the root is somebody's and
    # counts towards the size, but is never deleted.
    runs = sorted(p for p in root.iterdir() if p.is_dir() and RUN_ID.fullmatch(p.name))
    others = sum(_size(p.rglob("*")) for p in root.iterdir() if p.is_dir() and p not in runs)
    sizes = {run.name: _size(run.rglob("*")) for run in runs}
    total = sum(sizes.values()) + others + _size(p for p in root.iterdir() if p.is_file())
    left = total
    removed: list[str] = []
    for run in runs:
        if left <= limit_bytes:
            break
        if run.name == current_run or (run / KEEP_MARKER).exists():
            continue
        shutil.rmtree(run)
        removed.append(run.name)
        left -= sizes[run.name]
    return CleanUp(total, tuple(removed), left)


def tree_size(root: Path) -> int:
    """The size of every file under `root`; 0 when it does not exist. Raises `OSError`."""
    return _size(root.rglob("*")) if root.is_dir() else 0


def _size(paths: Iterable[Path]) -> int:
    return sum(p.stat().st_size for p in paths if p.is_file())
