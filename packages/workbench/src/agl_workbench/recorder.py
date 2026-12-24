"""Lossless recordings of the game picture, one target state or element at a time (Issue #68).

A recording is research material for one thing the state tree knows (or does not know yet): its
`target` is a state path from the client layer down, as in the holdout sets' `labels.csv`
(`in_game/gathering`), a detection element's name (`gather_bar_rail`), or `none` with a note
saying what the picture shows. The web page, the MCP tools and the command line all start and stop
recordings here, and only one records at a time.

Layout, as the recordings of Issue #60: `<recordings root>/<source>/<session>-<NN>/` with

- `<segment>-<seq>.png`: one lossless PNG per recorded frame (the tree judges colours, so a lossy
  format would change what it measures);
- `frames.csv`: one row per PNG, appended as the PNG is written, so it lists only whole files;
- `recording.json`: written when the recording starts, with `stop_reason` null, and rewritten when
  it ends; `RecordingManifest` is its schema.

Two threads per recording. The sampler takes the newest frame `fps` times a second from the
workbench's own capture (no second capture session) and puts it on a small bounded queue; it also
ends the recording at the duration limit and when free disk space falls below the floor. The
encoder writes the PNGs (about 0.2 s each at 1080p). When the encoder falls behind, the sampler
drops the frame and counts it instead of waiting, so capture never slows down (ADR 0005,
decision 2).
"""

import csv
import queue
import re
import shutil
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Final, Literal, TextIO

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agl_agent.state import GAME_TREE, VISIBLE, Layer, Scene, StateTree
from agl_contracts import LayerResult
from agl_io.capture import Frame
from agl_workbench.evidence import write_whole
from agl_workbench.screenshot import encode
from agl_workbench.status import RecordingStatus, Segment

DEFAULT_FPS: Final = 4
"""Plenty for the holdout sets, which count frames at least 2 s apart (Issue #46)."""
MAX_FPS: Final = 10
DEFAULT_MAX_MINUTES: Final = 20
MAX_MINUTES: Final = 120
DEFAULT_MIN_FREE_GB: Final = 20
DEFAULT_SOURCE: Final = "manual"
NO_TARGET: Final = "none"
QUEUE_SIZE: Final = 3
"""Frames waiting for the encoder; about 25 MB at 1080p. More would only delay the drops."""
DISK_CHECK_S: Final = 5.0
RECORDING_FILE: Final = "recording.json"
FRAMES_FILE: Final = "frames.csv"
FRAME_COLUMNS: Final = ("file", "frame_id", "monotonic_ns", "session_ns", "captured_local")
MAX_NOTE_CHARS: Final = 200
_NAME_PATTERN: Final = r"^[a-z0-9][a-z0-9_-]{0,31}$"
_JOIN_S: Final = 10.0

type TargetKind = Literal["state", "element", "none"]


class RecordingError(ValueError):
    """A recording cannot start or stop as asked; the message says why. Nothing changed."""


class RecordingBusyError(RecordingError):
    """Another recording is running; there is only ever one."""


class StopReason(StrEnum):
    REQUESTED = "requested"
    MAX_DURATION = "max_duration"
    LOW_DISK = "low_disk"
    WORKBENCH_CLOSED = "workbench_closed"
    WRITE_FAILED = "write_failed"


class Via(StrEnum):
    """Which entry point asked; the command line reaches the recorder through MCP."""

    WEB = "web"
    MCP = "mcp"
    CLI = "cli"


@dataclass(frozen=True, slots=True)
class Targets:
    """What a recording may be for: the tree's state paths and element names, and `none`."""

    states: tuple[str, ...]
    elements: tuple[str, ...]

    def kind(self, target: str) -> TargetKind | None:
        if target == NO_TARGET:
            return "none"
        if target in self.states:
            return "state"
        if target in self.elements:
            return "element"
        return None

    def of_path(self, path: Sequence[LayerResult]) -> tuple[str, bool] | None:
        """The target for what the tree concludes (Issue #81): the deepest state it decided, and
        whether it decided every layer it reached. None when there is nothing to name: no picture,
        or the client layer itself is unknown."""
        names: list[str] = []
        for layer in path:
            if layer.state is None:
                break
            names.append(layer.state)
        target = "/".join(names[1:])  # the window layer is not part of a target
        if names[:1] != [VISIBLE] or target not in self.states:
            return None
        return target, len(names) == len(path)


def targets_of(tree: StateTree[Scene]) -> Targets:
    """The states and elements below the window layer's `visible`: the window layer's other
    states have no picture to record."""
    states: list[str] = []
    elements: list[str] = []

    def walk(layer: Layer[Scene], prefix: tuple[str, ...]) -> None:
        for state in layer.states:
            path = (*prefix, state.name)
            states.append("/".join(path))
            elements.extend(e.name for e in state.elements if e.name not in elements)
            if state.below is not None:
                walk(state.below, path)

    for state in tree.root.states:
        if state.name == VISIBLE and state.below is not None:
            walk(state.below, ())
    return Targets(tuple(states), tuple(elements))


TARGETS: Final = targets_of(GAME_TREE)


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


type Name = Annotated[str, Field(pattern=_NAME_PATTERN)]


class RecordingParams(_Model):
    """What a caller asks for. `target` is checked against the tree by `Recorder.start`."""

    target: Annotated[str, Field(min_length=1, max_length=100)]
    session: Name
    """The game session, e.g. `s15`; the holdout sets split by it (Issue #46)."""
    note: Annotated[str | None, Field(max_length=MAX_NOTE_CHARS)] = None
    source: Name = DEFAULT_SOURCE
    fps: Annotated[int, Field(ge=1, le=MAX_FPS)] = DEFAULT_FPS
    max_minutes: Annotated[float, Field(gt=0, le=MAX_MINUTES)] = DEFAULT_MAX_MINUTES
    min_free_gb: Annotated[float, Field(ge=0, le=100_000)] = DEFAULT_MIN_FREE_GB

    @field_validator("note")
    @classmethod
    def _blank_is_none(cls, value: str | None) -> str | None:
        return value.strip() or None if value is not None else None


class Moment(_Model):
    local: str
    """Local wall-clock time with offset, to the millisecond."""
    monotonic_ns: int
    """The workbench's monotonic clock, the one frame timestamps use."""


class RecordingManifest(_Model):
    """`recording.json`: what was recorded, how, by which code, and how it ended."""

    schema_version: Literal[1] = 1
    target: str
    target_kind: TargetKind
    note: str | None
    source: str
    session: str
    segment: str
    fps: int
    max_duration_s: float
    min_free_bytes: int
    started_via: Via
    stopped_via: Via | None
    """Who asked to stop; None when the recording stopped on its own (see `stop_reason`)."""
    run_id: str
    """The workbench run; frame ids in `frames.csv` are unique within it."""
    commit: str
    tree_version: int
    """The state tree the target was chosen from; a later tree may no longer have it."""
    capture_backend: str
    started: Moment
    ended: Moment | None
    stop_reason: StopReason | None
    """None while recording, or when the workbench died before it could write the end."""
    stop_detail: str | None
    frames_written: int
    frames_dropped: int
    """Sampled frames the encoder could not keep up with (or left unwritten after a failure)."""
    samples_without_new_frame: int
    """Samples that found no frame newer than the last one: a frozen or minimized game."""


type _Item = tuple[Frame, datetime]


@dataclass(eq=False)
class _Run:
    params: RecordingParams
    kind: TargetKind
    directory: Path
    segment: str
    via: Via
    started_ns: int
    started_local: datetime
    frames: TextIO
    """`frames.csv`, written by the encoder thread only."""
    queue: queue.Queue[_Item] = field(default_factory=lambda: queue.Queue[_Item](QUEUE_SIZE))
    stop: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    threads: list[threading.Thread] = field(default_factory=list[threading.Thread])
    written: int = 0
    dropped: int = 0
    repeated: int = 0
    last_frame_id: int | None = None
    disk_checked_ns: int = 0
    reason: StopReason | None = None
    detail: str | None = None
    stopped_via: Via | None = None
    ended_ns: int | None = None
    ended_local: datetime | None = None
    finished: bool = False

    @property
    def max_ns(self) -> int:
        return int(self.params.max_minutes * 60e9)

    @property
    def min_free_bytes(self) -> int:
        return int(self.params.min_free_gb * 1e9)


def _local_now() -> datetime:
    return datetime.now().astimezone()


def _disk_free(path: Path) -> int:
    return shutil.disk_usage(path).free


class Recorder:
    """At most one recording at a time, from the workbench's newest frame. Thread-safe."""

    def __init__(
        self,
        root: Path,
        latest: Callable[[], Frame | None],
        *,
        run_id: str,
        commit: str,
        capture_backend: str,
        now_ns: Callable[[], int] = time.monotonic_ns,
        wall: Callable[[], datetime] = _local_now,
        disk_free: Callable[[Path], int] | None = None,
        background: bool = True,
        targets: Targets = TARGETS,
        tree_version: int = GAME_TREE.version,
    ) -> None:
        """`background=False` starts no threads: tests call `tick` and `drain` by hand."""
        self._root = root
        self._latest = latest
        self._run_id = run_id
        self._commit = commit
        self._backend = capture_backend
        self._now_ns = now_ns
        self._wall = wall
        self._disk_free = disk_free or _disk_free
        self._background = background
        self._targets = targets
        self._tree_version = tree_version
        self._lock = threading.Lock()
        self._active: _Run | None = None
        self._last: _Run | None = None

    @property
    def root(self) -> Path:
        return self._root

    @property
    def targets(self) -> Targets:
        return self._targets

    def start(self, params: RecordingParams, via: Via) -> Segment:
        """Start recording; raise `RecordingError` (or `RecordingBusyError`) saying why not."""
        kind = self._targets.kind(params.target)
        if kind is None:
            raise RecordingError(
                f"unknown target {params.target!r} for state tree version {self._tree_version}; "
                f"choose a state ({', '.join(self._targets.states)}), an element "
                f"({', '.join(self._targets.elements)}) or {NO_TARGET!r} with a note"
            )
        if kind == "none" and params.note is None:
            raise RecordingError(f"target {NO_TARGET!r} needs a note saying what is on screen")
        with self._lock:
            if self._active is not None:
                active = self._active
                raise RecordingBusyError(
                    f"already recording {active.params.target!r} as {active.segment} (started "
                    f"via {active.via.value}); stop it first"
                )
            run = self._open(params, kind, via)
            self._active = run
        if self._background:
            for name, loop in (
                ("agl-rec-sample", self._sample_loop),
                ("agl-rec-encode", self._encode_loop),
            ):
                thread = threading.Thread(target=loop, args=(run,), name=name, daemon=True)
                run.threads.append(thread)
                thread.start()
        return self._segment(run)

    def stop(self, via: Via) -> Segment:
        """Stop the recording and wait until its files are complete; raise `RecordingError` when
        nothing records."""
        with self._lock:
            run = self._active
        if run is None:
            raise RecordingError("nothing is recording")
        self._end(run, StopReason.REQUESTED, None, via)
        self._wait(run)
        return self._segment(run)

    def close(self) -> None:
        """Stop a running recording because the workbench shuts down."""
        with self._lock:
            run = self._active
        if run is not None:
            self._end(run, StopReason.WORKBENCH_CLOSED, "the workbench shut down", None)
            self._wait(run)

    def status(self) -> RecordingStatus:
        with self._lock:
            active, last = self._active, self._last
        return RecordingStatus(
            active=None if active is None else self._segment(active),
            last=None if last is None else self._segment(last),
        )

    def last_params(self) -> RecordingParams | None:
        """What the newest recording of this run asked for, to suggest it again."""
        with self._lock:
            run = self._active or self._last
        return None if run is None else run.params

    # --- for tests (background=False) -------------------------------------------------------

    def tick(self) -> None:
        """One sampler step of the running recording."""
        with self._lock:
            run = self._active
        if run is not None:
            self._sample(run)

    def drain(self) -> None:
        """Write every queued frame of the running recording."""
        with self._lock:
            run = self._active
        if run is not None:
            self._drain(run)

    # --- the recording ----------------------------------------------------------------------

    def _open(self, params: RecordingParams, kind: TargetKind, via: Via) -> _Run:
        source_dir = self._root / params.source
        try:
            source_dir.mkdir(parents=True, exist_ok=True)
            free = self._disk_free(source_dir)
        except OSError as error:
            raise RecordingError(f"cannot use {source_dir}: {error}") from error
        if free < params.min_free_gb * 1e9:
            raise RecordingError(
                f"only {free / 1e9:.1f} GB free under {source_dir}, below the floor of "
                f"{params.min_free_gb:g} GB; free some space or lower min_free_gb"
            )
        directory, segment = _new_segment(source_dir, params.session)
        try:
            frames = (directory / FRAMES_FILE).open("w", encoding="utf-8", newline="")
        except OSError as error:
            raise RecordingError(f"cannot write {directory}: {error}") from error
        now = self._now_ns()
        run = _Run(
            params=params,
            kind=kind,
            directory=directory,
            segment=segment,
            via=via,
            started_ns=now,
            started_local=self._wall(),
            frames=frames,
            disk_checked_ns=now,
        )
        try:
            csv.writer(frames).writerow(FRAME_COLUMNS)
            frames.flush()
            self._write_manifest(run)
        except OSError as error:
            frames.close()
            raise RecordingError(f"cannot write {directory}: {error}") from error
        return run

    def _sample_loop(self, run: _Run) -> None:
        period = 1 / run.params.fps
        next_at = time.monotonic()
        while not run.stop.is_set():
            try:
                self._sample(run)
            except Exception as error:  # never leave a recording without its sampler
                self._end(run, StopReason.WRITE_FAILED, f"sampling failed: {error}", None)
                return
            next_at += period
            run.stop.wait(max(0.0, next_at - time.monotonic()))

    def _sample(self, run: _Run) -> None:
        now = self._now_ns()
        if now - run.started_ns >= run.max_ns:
            self._end(run, StopReason.MAX_DURATION, f"reached {run.params.max_minutes:g} min", None)
            return
        if now - run.disk_checked_ns >= DISK_CHECK_S * 1e9:
            run.disk_checked_ns = now
            try:
                free = self._disk_free(run.directory)
            except OSError as error:
                self._end(run, StopReason.WRITE_FAILED, f"cannot read free space: {error}", None)
                return
            if free < run.min_free_bytes:
                self._end(
                    run,
                    StopReason.LOW_DISK,
                    f"{free / 1e9:.1f} GB free, below the floor of {run.params.min_free_gb:g} GB",
                    None,
                )
                return
        frame = self._latest()
        if frame is None or (
            run.last_frame_id is not None and frame.meta.frame_id <= run.last_frame_id
        ):
            with run.lock:
                run.repeated += 1
            return
        run.last_frame_id = frame.meta.frame_id
        age = timedelta(microseconds=max(0, now - frame.meta.ts.monotonic_ns) / 1000)
        try:
            run.queue.put_nowait((frame, self._wall() - age))
        except queue.Full:
            with run.lock:
                run.dropped += 1

    def _encode_loop(self, run: _Run) -> None:
        while True:
            try:
                item = run.queue.get(timeout=0.1)
            except queue.Empty:
                if run.stop.is_set():
                    break
                continue
            if not self._encode(run, item):
                break
        self._finish(run)

    def _drain(self, run: _Run) -> None:
        while True:
            try:
                item = run.queue.get_nowait()
            except queue.Empty:
                return
            if not self._encode(run, item):
                return

    def _encode(self, run: _Run, item: _Item) -> bool:
        frame, captured = item
        meta = frame.meta
        seq = run.written + 1
        name = f"{run.segment}-{seq:05d}.png"
        try:
            write_whole(run.directory / name, encode(frame.pixels, "png"))
            csv.writer(run.frames).writerow(
                (
                    name,
                    meta.frame_id,
                    meta.ts.monotonic_ns,
                    meta.ts.session_ns,
                    captured.isoformat(timespec="milliseconds"),
                )
            )
            run.frames.flush()
        except (OSError, RuntimeError, ValueError) as error:
            self._end(run, StopReason.WRITE_FAILED, f"frame {meta.frame_id}: {error}", None)
            return False
        with run.lock:
            run.written = seq
        return True

    def _end(self, run: _Run, reason: StopReason, detail: str | None, via: Via | None) -> None:
        """Mark the end (the first reason wins) and let the threads wind down."""
        with run.lock:
            if run.reason is None:
                run.reason = reason
                run.detail = detail
                run.stopped_via = via
                run.ended_ns = self._now_ns()
                run.ended_local = self._wall()
        run.stop.set()
        if not self._background:
            self._drain(run)
            self._finish(run)

    def _wait(self, run: _Run) -> None:
        current = threading.current_thread()
        for thread in run.threads:
            if thread is not current:
                thread.join(timeout=_JOIN_S)
        self._finish(run)

    def _finish(self, run: _Run) -> None:
        """Close the files and write the end into `recording.json`. Runs once."""
        with run.lock:
            if run.finished:
                return
            run.finished = True
        left = 0
        while True:
            try:
                run.queue.get_nowait()
            except queue.Empty:
                break
            left += 1
        with run.lock:
            run.dropped += left
        try:
            run.frames.close()
            self._write_manifest(run)
        except OSError as error:
            print(
                f"warning: the end of recording {run.directory} was not written: {error}",
                file=sys.stderr,
                flush=True,
            )
        with self._lock:
            if self._active is run:
                self._active = None
                self._last = run

    def _write_manifest(self, run: _Run) -> None:
        with run.lock:
            manifest = RecordingManifest(
                target=run.params.target,
                target_kind=run.kind,
                note=run.params.note,
                source=run.params.source,
                session=run.params.session,
                segment=run.segment,
                fps=run.params.fps,
                max_duration_s=run.params.max_minutes * 60,
                min_free_bytes=run.min_free_bytes,
                started_via=run.via,
                stopped_via=run.stopped_via,
                run_id=self._run_id,
                commit=self._commit,
                tree_version=self._tree_version,
                capture_backend=self._backend,
                started=_moment(run.started_local, run.started_ns),
                ended=(
                    None
                    if run.ended_local is None or run.ended_ns is None
                    else _moment(run.ended_local, run.ended_ns)
                ),
                stop_reason=run.reason if run.finished else None,
                stop_detail=run.detail if run.finished else None,
                frames_written=run.written,
                frames_dropped=run.dropped,
                samples_without_new_frame=run.repeated,
            )
        data = manifest.model_dump_json(indent=2).encode("utf-8")
        write_whole(run.directory / RECORDING_FILE, data)

    def _segment(self, run: _Run) -> Segment:
        with run.lock:
            end = run.ended_ns if run.ended_ns is not None else self._now_ns()
            return Segment(
                directory=str(run.directory),
                target=run.params.target,
                note=run.params.note,
                source=run.params.source,
                session=run.params.session,
                segment=run.segment,
                fps=run.params.fps,
                max_duration_s=round(run.params.max_minutes * 60),
                started_via=run.via.value,
                elapsed_s=round((end - run.started_ns) / 1e9, 1),
                frames_written=run.written,
                frames_dropped=run.dropped,
                stop_reason=None if run.reason is None else run.reason.value,
                stop_detail=run.detail,
            )


def _moment(local: datetime, monotonic_ns: int) -> Moment:
    return Moment(local=local.isoformat(timespec="milliseconds"), monotonic_ns=monotonic_ns)


def _new_segment(source_dir: Path, session: str) -> tuple[Path, str]:
    """The next `<session>-<NN>` directory under `source_dir`, created here so that two callers
    never get the same one."""
    pattern = re.compile(re.escape(session) + r"-(\d{2,})")
    numbers = [
        int(match.group(1))
        for path in source_dir.iterdir()
        if path.is_dir() and (match := pattern.fullmatch(path.name))
    ]
    number = max(numbers, default=0) + 1
    while True:
        segment = f"{session}-{number:02d}"
        directory = source_dir / segment
        try:
            directory.mkdir()
        except FileExistsError:
            number += 1
            continue
        except OSError as error:
            raise RecordingError(f"cannot create {directory}: {error}") from error
        return directory, segment
