"""Read-only frame sampler for Issue #25: save the newest frame at a fixed interval.

The frame-reference check (ADR 0004, Issue #6 decision 7) compares the frame a decision was based
on with the newest frame. To set its threshold from real data we need many frames of the game at
known times; pairs at any interval (1, 3, 5, 10, 20 s, ...) are formed later, offline, by
`agl_io.framereport`. This only captures: it never sends input.

Output, outside the repository (ADR 0006):

    <out>/frames/000000.png ...   lossless, BGR
    <out>/frames.csv              index, frame_id, t_s (since the first sample), monotonic_ns, file
    <out>/summary.json            settings, counts, window and environment
    <out>/index.csv               path, size, sha256 of every file above (the manifest's unit)
"""

import csv
import hashlib
import json
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Final

import cv2

from agl_io.capture import Frame, FrameSource

DATA_ROOT_ENV: Final = "AGL_DATA_ROOT"
INDEX_NAME: Final = "index.csv"
_STALE_S: Final = 1.0
"""A sample is skipped when the newest frame is older than this (window hidden, capture stalled)."""
_PROGRESS_EVERY: Final = 60


def default_sample_dir(label: str, now: datetime | None = None) -> Path:
    """`$AGL_DATA_ROOT/samples/frame-change/<time>-<label>`; raise if the root is unset."""
    root = os.environ.get(DATA_ROOT_ENV)
    if not root:
        raise RuntimeError(f"set {DATA_ROOT_ENV} or pass an output directory")
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    return Path(root) / "samples" / "frame-change" / f"{stamp}-{label}"


@dataclass(frozen=True, slots=True)
class SampleRun:
    """Summary of one `run_sampling`."""

    label: str
    every_s: float
    seconds: float
    saved: int
    skipped_stale: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_index(directory: Path) -> Path:
    """Write `index.csv`: relative path (forward slashes), size and SHA-256 of every file in
    `directory` except the index itself, sorted by path. Returns the index's path."""
    index = directory / INDEX_NAME
    files = sorted(
        p for p in directory.rglob("*") if p.is_file() and p.resolve() != index.resolve()
    )
    with index.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["path", "size", "sha256"])
        for path in files:
            writer.writerow(
                [path.relative_to(directory).as_posix(), path.stat().st_size, sha256_file(path)]
            )
    return index


def _save_png(path: Path, frame: Frame) -> None:
    if not cv2.imwrite(str(path), frame.pixels[..., :3]):
        raise OSError(f"could not write {path}")


def run_sampling(
    source: FrameSource,
    seconds: float,
    every_s: float,
    out_dir: Path,
    *,
    label: str,
    extra: dict[str, object] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
    log: Callable[[str], None] = print,
) -> SampleRun:
    """Every `every_s` seconds for `seconds`, save the newest frame of the started `source`.

    `extra` is merged into summary.json (window, monitor, environment). Stops early on Ctrl+C;
    what was saved so far is kept and indexed.
    """
    if every_s <= 0 or seconds <= 0:
        raise ValueError("seconds and every_s must be positive")
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=False)
    saved = skipped = 0
    first_ns: int | None = None
    start = monotonic()
    ticks = int(seconds / every_s) + 1
    interrupted = False
    with (out_dir / "frames.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["index", "frame_id", "t_s", "monotonic_ns", "file"])
        try:
            for tick in range(ticks):
                delay = start + tick * every_s - monotonic()
                if delay > 0:
                    sleep(delay)
                frame = source.latest()
                now_ns = int(monotonic() * 1e9)
                if frame is None or now_ns - frame.meta.ts.monotonic_ns > _STALE_S * 1e9:
                    skipped += 1
                    continue
                ts_ns = frame.meta.ts.monotonic_ns
                first_ns = ts_ns if first_ns is None else first_ns
                name = f"frames/{saved:06d}.png"
                _save_png(out_dir / name, frame)
                writer.writerow(
                    [saved, frame.meta.frame_id, f"{(ts_ns - first_ns) / 1e9:.3f}", ts_ns, name]
                )
                saved += 1
                if saved % _PROGRESS_EVERY == 0:
                    log(f"[{label}] {monotonic() - start:.0f} s: {saved} frames saved")
        except KeyboardInterrupt:
            interrupted = True
            log(f"[{label}] interrupted; keeping {saved} frames")
    run = SampleRun(
        label=label,
        every_s=every_s,
        seconds=round(monotonic() - start, 3),
        saved=saved,
        skipped_stale=skipped,
    )
    summary = {"kind": "frame_sample", **asdict(run), "interrupted": interrupted, **(extra or {})}
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_index(out_dir)
    return run
