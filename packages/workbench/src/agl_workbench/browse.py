"""What the frame page and the decisions page show (Issue #78); `web` only routes to them.

The frame page (`/frames/<run id>/<frame id>`) shows one saved frame, the decisions that refer to
it, its neighbours among the run's saved frames, and the state tree run again on it next to the
snapshot's own verdict. The decisions page (`/decisions`) lists decisions with their audit records
(`ledger`). Both only read: nothing here writes a file.
"""

import datetime
import threading
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import cv2
import numpy as np
from markupsafe import Markup, escape

from agl_agent.state import GAME_TREE, classify_frame, load_frame
from agl_contracts import DecisionKind, LayerResult
from agl_workbench.frames import (
    Clip,
    RunFrames,
    SavedFrame,
    check_id,
    read_clip_index,
    run_started,
    scan_run,
)
from agl_workbench.ledger import Mention, Row
from agl_workbench.live import UNKNOWN, path_text
from agl_workbench.review import SavedFile

THUMB_WIDTH: Final = 240
_THUMBS_KEPT: Final = 256
"""Thumbnails kept in memory, about 10 KB each."""

NOT_SAVED: Final = (
    "这一帧没有存盘。只有这些会写进 frames 目录：决策引用的帧（快照的帧、record_decision 的 "
    "frames）、node_done 前 20 秒后 5 秒的片段、守卫收回租约时的帧。在实时检测页标记误判的帧写进 "
    "flags 目录。screenshot 的 save_as 存在 "
    "screenshots 目录，执行前后的帧（审计日志的 before、after）一般不存。"
)
NO_RUN: Final = (
    "这次运行没有存过画面，或者它的目录已被容量清理删掉（frames 超过 20 GB 时，工作台启动时按"
    "整次运行删除最旧的，目录里放 KEEP 文件的运行不删）。"
)


@dataclass(frozen=True, slots=True)
class LayerVerdict:
    layer: str
    state: str
    confidence: float | None


def verdict(path: tuple[LayerResult, ...]) -> list[LayerVerdict]:
    return [LayerVerdict(r.layer, r.state or UNKNOWN, r.confidence) for r in path]


@dataclass(frozen=True, slots=True)
class Rerun:
    """The state tree run again on the saved picture (Issue #78, criterion 2)."""

    tree_version: int
    path: str
    layers: list[LayerVerdict]
    lossy: bool
    """Judged from a clip's JPEG, not the lossless PNG."""

    def at(self, layer: str) -> LayerVerdict | None:
        return next((v for v in self.layers if v.layer == layer), None)


def rerun_tree(
    path: Path, frame_id: int, *, lossy: bool = False
) -> tuple[Rerun | None, str | None]:
    """Judge a saved picture with today's tree: the verdict, or None and why there is none."""
    try:
        result = classify_frame(load_frame(path, frame_id))
    except (ValueError, OSError) as failure:
        return None, str(failure)
    return Rerun(GAME_TREE.version, path_text(result.path), verdict(result.path), lossy), None


@dataclass(frozen=True, slots=True)
class Original:
    """The snapshot's own verdict on this frame, from a decision record."""

    decision_id: str
    tree_version: int
    path: str
    layers: list[LayerVerdict]

    def at(self, layer: str) -> LayerVerdict | None:
        """This verdict's state for `layer`, matched by name: tree versions may differ."""
        return next((v for v in self.layers if v.layer == layer), None)


@dataclass(frozen=True, slots=True)
class ClipPlace:
    """Where the frame sits in one clip, for stepping through it frame by frame."""

    clip: Clip
    index: int
    previous: SavedFrame | None
    following: SavedFrame | None

    @property
    def frame(self) -> SavedFrame:
        return self.clip.frames[self.index]


@dataclass(frozen=True, slots=True)
class FrameView:
    run_id: str
    frame_id: int
    run: RunFrames
    saved: SavedFrame | None
    missing: str | None
    """Why the frame cannot be shown; None when it is saved."""
    previous: SavedFrame | None
    following: SavedFrame | None
    clips: list[ClipPlace]
    mentions: list[Mention]
    rerun: Rerun | None
    rerun_error: str | None
    originals: list[Original]

    @property
    def started(self) -> datetime.datetime | None:
        return run_started(self.run_id)

    @property
    def layer_names(self) -> list[str]:
        """The layers either verdict reached, root first: one may go deeper than the other."""
        names: list[str] = []
        verdicts = ([] if self.rerun is None else [self.rerun.layers]) + [
            o.layers for o in self.originals
        ]
        for layers in verdicts:
            for v in layers:
                if v.layer not in names:
                    names.append(v.layer)
        return names


def frame_view(
    frames_root: Path,
    run_id: str,
    frame_id: int,
    mentions: list[Mention],
    flags_root: Path | None = None,
) -> FrameView:
    """Everything the frame page shows. Raises `ValueError` for a bad run id."""
    run = scan_run(frames_root, check_id(run_id), flags_root)
    saved = run.find(frame_id)
    previous, following = run.neighbours(frame_id)
    places: list[ClipPlace] = []
    for clip in run.clips_with(frame_id):
        index = clip.position(frame_id)
        assert index is not None
        places.append(
            ClipPlace(
                clip,
                index,
                clip.frames[index - 1] if index > 0 else None,
                clip.frames[index + 1] if index + 1 < len(clip.frames) else None,
            )
        )
    rerun: Rerun | None = None
    error: str | None = None
    if saved is not None:
        rerun, error = rerun_tree(saved.path, frame_id, lossy=saved.image_format == "jpeg")
    originals = [
        Original(
            m.record.decision_id,
            m.record.snapshot.tree_version,
            path_text(m.record.snapshot.path),
            verdict(m.record.snapshot.path),
        )
        for m in mentions
        if "快照的帧" in m.roles
    ]
    return FrameView(
        run_id=run_id,
        frame_id=frame_id,
        run=run,
        saved=saved,
        missing=None if saved is not None else (NOT_SAVED if run.exists else NO_RUN),
        previous=previous,
        following=following,
        clips=places,
        mentions=mentions,
        rerun=rerun,
        rerun_error=error,
        originals=originals,
    )


@dataclass(frozen=True, slots=True)
class ClipLink:
    """A `node_done` clip on the decisions page: how complete it is, and where it starts."""

    saved: SavedFile
    first_frame: int | None


def clip_link(row: Row) -> ClipLink | None:
    """The clip of a `node_done` row, as `review` judges it, with its first frame to step from."""
    clip = row.clip
    if clip is None or row.record is None or row.record.kind is not DecisionKind.NODE_DONE:
        return None
    first: int | None = None
    if clip.present:
        try:
            ids = [e.frame_id for e in read_clip_index(clip.path / "clip.json")]
            first = min((i for i in ids if i is not None), default=None)
        except ValueError, OSError:
            first = None
    return ClipLink(clip, first)


class Thumbnails:
    """Small JPEGs of saved frames, made on demand and kept in a bounded cache. Thread-safe."""

    def __init__(self, width: int = THUMB_WIDTH, kept: int = _THUMBS_KEPT) -> None:
        self._width = width
        self._kept = kept
        self._cache: OrderedDict[tuple[str, int], bytes] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, path: Path) -> bytes:
        """Raises `OSError` if the file cannot be read, `ValueError` if it cannot be decoded."""
        key = (str(path), path.stat().st_mtime_ns)
        with self._lock:
            if (hit := self._cache.get(key)) is not None:
                self._cache.move_to_end(key)
                return hit
        data = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if image is None:
            raise ValueError(f"cannot decode {path}")
        height, width = image.shape[:2]
        scale = min(1.0, self._width / width)
        small = cv2.resize(
            image,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
        ok, buffer = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            raise ValueError(f"cannot encode a thumbnail of {path}")
        jpeg = buffer.tobytes()
        with self._lock:
            self._cache[key] = jpeg
            while len(self._cache) > self._kept:
                self._cache.popitem(last=False)
        return jpeg


def select(
    name: str,
    choices: list[str],
    chosen: str | None,
    empty: str = "全部",
    texts: Mapping[str, str] | None = None,
) -> Markup:
    """A `<select>` with `chosen` selected; built here because a template cannot put `selected`
    into a tag and stay parseable by Prettier, which formats the templates as HTML. `texts` gives
    the choices' texts where they differ from the values."""
    texts = texts or {}
    options = [f'<option value="">{escape(empty)}</option>']
    for choice in choices:
        mark = " selected" if choice == chosen else ""
        options.append(
            f'<option value="{escape(choice)}"{mark}>{escape(texts.get(choice, choice))}</option>'
        )
    return Markup(f'<select name="{escape(name)}">{"".join(options)}</select>')
