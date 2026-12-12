"""Capture benchmark (Issue #5, acceptance criterion 3).

Two measurements per backend:

- `run_capture`: capture the game window for a while and record every frame received: frame
  rate, frame intervals, frames skipped by the consumer, the backend's own frame age, CPU time,
  and the first and last frame as PNG (evidence for occlusion and the mouse pointer).
- `run_marker_latency`: end-to-end latency on equal terms. The backends' own frame times mean
  different things (DXGI: last present to the desktop; WGC: the compositor's target time, which
  can lie in the future), so a small window of our own flips between black and white and we time
  the flip until the first captured frame that shows it.

Raw data goes to a directory outside the repository (ADR 0006); only summaries are published.
"""

import csv
import json
import os
import platform
import time
import tkinter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any, Final

import cv2
import numpy as np

from agl_contracts import SessionClock
from agl_io.capture import Backend, Frame, FrameSource, open_frame_source
from agl_io.window import GameWindow, WindowSystem, describe_window

DATA_ROOT_ENV: Final = "AGL_DATA_ROOT"
_PROGRESS_EVERY_S: Final = 30.0
_MARKER_SIZE_PX: Final = 400


def default_output_dir(backend: str, label: str, now: datetime | None = None) -> Path:
    """`$AGL_DATA_ROOT/benchmarks/capture/<time>-<backend>-<label>`; raise if the root is unset."""
    root = os.environ.get(DATA_ROOT_ENV)
    if not root:
        raise RuntimeError(f"set {DATA_ROOT_ENV} or pass an output directory")
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    return Path(root) / "benchmarks" / "capture" / f"{stamp}-{backend}-{label}"


def percentiles_ms(values_ns: Sequence[int]) -> dict[str, float] | None:
    """p50, p95, p99, min and max of nanosecond values, in milliseconds; None if empty."""
    if not values_ns:
        return None
    ms = np.asarray(values_ns, dtype=np.float64) / 1e6
    p50, p95, p99 = (float(v) for v in np.percentile(ms, [50, 95, 99]))
    return {
        "p50": round(p50, 3),
        "p95": round(p95, 3),
        "p99": round(p99, 3),
        "min": round(float(ms.min()), 3),
        "max": round(float(ms.max()), 3),
    }


def environment() -> dict[str, str]:
    """Versions that affect capture behaviour."""
    versions = {
        name: metadata.version(name) for name in ("windows-capture", "dxcam", "numpy", "agl-io")
    }
    return {"windows": platform.version(), "python": platform.python_version(), **versions}


def _window_dict(window: GameWindow | None) -> dict[str, Any] | None:
    if window is None:
        return None
    data = asdict(window)
    data["geometry"] = None if window.geometry is None else window.geometry.model_dump(mode="json")
    data["scale"] = window.scale
    return data


def _monitor_dict(system: WindowSystem, hwnd: int) -> dict[str, Any] | None:
    monitor = system.monitor(hwnd)
    return None if monitor is None else asdict(monitor)


def _save_png(path: Path, frame: Frame) -> None:
    if not cv2.imwrite(str(path), frame.pixels[..., :3]):
        raise OSError(f"could not write {path}")


@dataclass(frozen=True, slots=True)
class CaptureRun:
    """Summary of one `run_capture`."""

    backend: str
    label: str
    seconds: float
    frames: int
    fps: float
    skipped_by_consumer: int
    interval_ms: dict[str, float] | None
    backend_age_ms: dict[str, float] | None
    cpu_percent: float
    published: int
    rejected: int
    last_error: str | None
    capture_cursor: bool


def run_capture(
    backend: Backend,
    hwnd: int,
    system: WindowSystem,
    seconds: float,
    out_dir: Path,
    *,
    label: str,
    capture_cursor: bool = False,
    log: Callable[[str], None] = print,
) -> CaptureRun:
    """Capture `hwnd` for `seconds`, write frames.csv, summary.json, first.png and last.png."""
    out_dir.mkdir(parents=True, exist_ok=False)
    clock = SessionClock()
    window_before = describe_window(system, hwnd)
    first: Frame | None = None
    last: Frame | None = None
    intervals: list[int] = []
    ages: list[int] = []
    skipped = 0
    frames = 0
    source: FrameSource = open_frame_source(
        backend, hwnd, system, clock, capture_cursor=capture_cursor
    )
    with (out_dir / "frames.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["frame_id", "monotonic_ns", "session_ns", "present_ns", "width", "height", "origin"]
        )
        cpu_start, wall_start = time.process_time(), time.monotonic()
        next_progress = wall_start + _PROGRESS_EVERY_S
        with source:
            deadline = wall_start + seconds
            while (now := time.monotonic()) < deadline:
                if now >= next_progress:
                    log(f"[{backend}/{label}] {now - wall_start:.0f}s: {frames} frames")
                    next_progress += _PROGRESS_EVERY_S
                frame = source.wait_newer(
                    None if last is None else last.meta.frame_id, min(1.0, deadline - now)
                )
                if frame is None:
                    continue
                meta = frame.meta
                if last is not None:
                    skipped += meta.frame_id - last.meta.frame_id - 1
                    intervals.append(meta.ts.monotonic_ns - last.meta.ts.monotonic_ns)
                if frame.latency_ns is not None:
                    ages.append(frame.latency_ns)
                origin = meta.geometry.origin
                writer.writerow(
                    [
                        meta.frame_id,
                        meta.ts.monotonic_ns,
                        meta.ts.session_ns,
                        frame.present_ns,
                        meta.width,
                        meta.height,
                        f"{origin.x},{origin.y}",
                    ]
                )
                first = first or frame
                last = frame
                frames += 1
            stats = source.stats()
        elapsed = time.monotonic() - wall_start
        cpu = time.process_time() - cpu_start
    if first is not None and last is not None:
        _save_png(out_dir / "first.png", first)
        _save_png(out_dir / "last.png", last)
    run = CaptureRun(
        backend=backend,
        label=label,
        seconds=round(elapsed, 3),
        frames=frames,
        fps=round(frames / elapsed, 2),
        skipped_by_consumer=skipped,
        interval_ms=percentiles_ms(intervals),
        backend_age_ms=percentiles_ms(ages),
        cpu_percent=round(100 * cpu / elapsed, 1),
        published=stats.published,
        rejected=stats.rejected,
        last_error=stats.last_error,
        capture_cursor=capture_cursor,
    )
    summary = {
        "kind": "capture",
        **asdict(run),
        "window_before": _window_dict(window_before),
        "window_after": _window_dict(describe_window(system, hwnd)),
        "monitor": _monitor_dict(system, hwnd),
        "environment": environment(),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return run


@dataclass(frozen=True, slots=True)
class MarkerRun:
    """Summary of one `run_marker_latency`."""

    backend: str
    flips: int
    seen: int
    latency_ms: dict[str, float] | None


def run_marker_latency(
    backend: Backend,
    system: WindowSystem,
    flips: int,
    out_dir: Path,
    *,
    at: tuple[int, int] = (200, 200),
    period: float = 0.25,
    timeout: float = 0.5,
) -> MarkerRun:
    """Flip a marker window between black and white `flips` times; time each flip until the
    first captured frame whose centre pixel shows the new colour.

    `at` is the marker's top-left on screen; put it on the game's monitor, because the
    monitor's refresh rate is part of the latency.
    """
    out_dir.mkdir(parents=True, exist_ok=False)
    root = tkinter.Tk()
    root.title("agl capture latency marker")
    root.geometry(f"{_MARKER_SIZE_PX}x{_MARKER_SIZE_PX}+{at[0]}+{at[1]}")
    root.attributes("-topmost", True)  # pyright: ignore[reportUnknownMemberType]
    root.configure(background="black")
    root.update()
    hwnd = int(root.wm_frame(), 16)
    clock = SessionClock()
    monitor = _monitor_dict(system, hwnd)  # read now: the window is gone when we write it out
    latencies: list[int] = []
    try:
        with open_frame_source(backend, hwnd, system, clock) as source:
            if source.wait_newer(None, 2.0) is None:
                raise RuntimeError(f"{backend} delivered no frame of the marker window")
            white = False
            for _ in range(flips):
                time.sleep(period)
                white = not white
                root.configure(background="white" if white else "black")
                root.update()
                flipped_ns = time.monotonic_ns()
                seen_ns = _wait_for_colour(source, flipped_ns, white, timeout)
                if seen_ns is not None:
                    latencies.append(seen_ns - flipped_ns)
    finally:
        root.destroy()
    run = MarkerRun(
        backend=backend, flips=flips, seen=len(latencies), latency_ms=percentiles_ms(latencies)
    )
    summary = {
        "kind": "marker_latency",
        **asdict(run),
        "at": list(at),
        "monitor": monitor,
        "environment": environment(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "latencies_ns.json").write_text(json.dumps(latencies) + "\n", encoding="utf-8")
    return run


def _wait_for_colour(source: FrameSource, after_ns: int, white: bool, timeout: float) -> int | None:
    """Capture time of the first frame after `after_ns` whose centre is white (or black)."""
    deadline = time.monotonic() + timeout
    last_id: int | None = None
    while (remaining := deadline - time.monotonic()) > 0:
        frame = source.wait_newer(last_id, remaining)
        if frame is None:
            return None
        last_id = frame.meta.frame_id
        if frame.meta.ts.monotonic_ns < after_ns:
            continue
        height, width = frame.pixels.shape[:2]
        centre = int(frame.pixels[height // 2, width // 2, :3].mean())
        if (centre > 200) if white else (centre < 55):
            return frame.meta.ts.monotonic_ns
    return None
