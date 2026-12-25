"""Building a dataset from recordings, and the pictures it is labelled from (Issue #142).

Nothing here judges a picture: the sheets show the pixels, the frame's number and its time.
"""

import os
import shutil
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Final

import cv2
import numpy as np

from agl_agent.combat_eval.labels import (
    CLIPS_FILE,
    FIGURE_COLUMNS,
    FIGURES_FILE,
    FRAME_COLUMNS,
    FRAMES_FILE,
    HIT_COLUMNS,
    HITS_FILE,
    SITUATION_COLUMNS,
    SITUATIONS_FILE,
    Clip,
    ClipFrame,
    Pick,
    read_clip_rows,
    read_frames,
    write_csv,
)
from agl_agent.node_done.labels import LabelError
from agl_agent.state import load_frame
from agl_agent.state.screen import CALIBRATED_SIZE
from agl_io.capture import Pixels

HUD: Final = (0, 14, 460, 98)
"""x, y, width, height: both name plates, and the icons below the player's that show a mount."""
_CAPTION: Final = 18
_READERS: Final = 12
"""Decoding a PNG releases the interpreter lock, so a few at a time are quicker."""


def build(directory: Path, data_root: Path) -> list[str]:
    """Make the clip directories `clips.csv` names, and label files with only a header.

    Frames are hard links where the disk allows it, so a set costs no space next to its recording.
    A clip or a label file that is already there is left alone. Returns what was done."""
    done: list[str] = []
    for row in read_clip_rows(directory):
        name = row["clip"]
        target = directory / name
        if target.exists():
            done.append(f"{name}: already there")
            continue
        source = _inside(data_root, row["source"])
        frames = _cut(read_frames(source / FRAMES_FILE), row["first_file"], row["last_file"], name)
        for frame in (frames[0], frames[-1]):
            height, width = load_frame(source / frame.file, frame.frame_id).pixels.shape[:2]
            if (width, height) != CALIBRATED_SIZE:
                raise LabelError(
                    f"{name}: {frame.file} is {width}x{height}; the health bars are only read at "
                    f"{CALIBRATED_SIZE[0]}x{CALIBRATED_SIZE[1]}"
                )
        # Under another name until it is complete, so an interrupted copy is not taken for a clip.
        partial = directory / f"{name}.partial"
        partial.mkdir()
        for frame in frames:
            _link(source / frame.file, partial / frame.file)
        write_csv(partial / FRAMES_FILE, FRAME_COLUMNS, [_row(frame) for frame in frames])
        partial.rename(target)
        done.append(f"{name}: {len(frames)} frames of {row['source']}")
    for file, columns in ((SITUATIONS_FILE, SITUATION_COLUMNS), (HITS_FILE, HIT_COLUMNS)):
        if not (directory / file).exists():
            write_csv(directory / file, columns, [])
            done.append(f"{file}: header written")
    return done


def _inside(data_root: Path, source: str) -> Path:
    path = PurePosixPath(source)
    if path.is_absolute() or ".." in path.parts or "\\" in source or ":" in source:
        raise LabelError(f"{CLIPS_FILE}: source {source!r} must be a path below the data directory")
    return data_root / path


def _cut(frames: list[ClipFrame], first: str, last: str, clip: str) -> list[ClipFrame]:
    """The frames from file `first` to file `last`; empty names mean the recording's ends."""
    names = [frame.file for frame in frames]
    for name in (first, last):
        if name and name not in names:
            raise LabelError(f"{CLIPS_FILE}: {name} is not a frame of the source of {clip}")
    start = names.index(first) if first else 0
    end = names.index(last) if last else len(names) - 1
    if end < start:
        raise LabelError(f"{CLIPS_FILE}: last_file of {clip} comes before its first_file")
    return frames[start : end + 1]


def _row(frame: ClipFrame) -> list[object]:
    return [
        frame.file,
        frame.frame_id,
        frame.monotonic_ns,
        frame.session_ns,
        frame.captured.isoformat(timespec="milliseconds"),
    ]


def _link(source: Path, target: Path) -> None:
    try:
        os.link(source, target)
    except OSError:  # another disk, or a file system without links
        shutil.copy2(source, target)


def write_figures_template(directory: Path, chosen: Iterable[Pick]) -> None:
    """`figures.csv` with one row per picked frame and no numbers yet."""
    blank = [""] * (len(FIGURE_COLUMNS) - 2)
    rows = [[pick.stay.clip, pick.frame.frame_id, *blank] for pick in chosen]
    write_csv(directory / FIGURES_FILE, FIGURE_COLUMNS, rows)


def hud_tile(picture: Pixels) -> Pixels:
    x, y, width, height = HUD
    return picture[y : y + height, x : x + width]


def big_hud_tile(picture: Pixels) -> Pixels:
    """Twice the size, for reading numbers."""
    bigger = cv2.resize(hud_tile(picture), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    return np.asarray(bigger, dtype=np.uint8)


def whole_tile(picture: Pixels) -> Pixels:
    """The whole picture, small: the light, the mount, and that no login screen is in the clip."""
    small = cv2.resize(picture, None, fx=0.24, fy=0.24, interpolation=cv2.INTER_AREA)
    return np.asarray(small, dtype=np.uint8)


def draw_sheets(
    directory: Path,
    clip: Clip,
    frames: Sequence[ClipFrame],
    out: Path,
    *,
    cut: Callable[[Pixels], Pixels] = hud_tile,
    columns: int = 3,
    rows: int = 12,
    prefix: str = "",
) -> list[Path]:
    """Draw `frames` of `clip` in reading order, `columns` x `rows` to a picture, each under its
    frame number and its time in the clip."""
    if out.resolve().is_relative_to(directory.resolve()):
        raise LabelError(f"{out} is inside the dataset: a sheet there would change its hash")
    out.mkdir(parents=True, exist_ok=True)
    start = clip.frames[0].monotonic_ns

    def tile(frame: ClipFrame) -> Pixels:
        picture = load_frame(directory / clip.clip / frame.file, frame.frame_id).pixels
        part = cut(np.ascontiguousarray(picture[..., :3]))
        drawn = np.zeros((part.shape[0] + _CAPTION, part.shape[1] + 4, 3), dtype=np.uint8)
        drawn[_CAPTION:, : part.shape[1]] = part
        text = f"{frame.frame_id}   {(frame.monotonic_ns - start) / 1e9:.2f} s"
        cv2.putText(drawn, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return drawn

    written: list[Path] = []
    per_sheet = columns * rows
    with ThreadPoolExecutor(_READERS) as pool:
        for at in range(0, len(frames), per_sheet):
            shown = frames[at : at + per_sheet]
            tiles = list(pool.map(tile, shown))
            tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % columns)
            lines = [np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)]
            # Named after its frames, so a coarse pass and a fine one do not mix.
            span = f"{shown[0].frame_id:07d}-{shown[-1].frame_id:07d}"
            path = out / f"{prefix}{clip.clip}-{span}-{len(shown)}.png"
            ok, data = cv2.imencode(".png", np.vstack(lines))
            if not ok:
                raise OSError(f"cannot encode {path}")
            path.write_bytes(data.tobytes())  # imwrite cannot open every Windows path
            written.append(path)
    return written
