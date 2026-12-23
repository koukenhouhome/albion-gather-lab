"""Saved frames -> what the live loop would see: a state snapshot and node observations each.

The tracker takes exactly what the rule agent will have (Issue #88, criterion 1): the snapshot
the state tree makes of a frame and the node observations `observe_frame` makes of the same
frame (Issue #87). Running the detector over a dataset takes minutes on the GPU, so the pairs
are kept in a JSONL cache named after everything that changes them: the dataset's tree hash, the
state tree's version, the model's version and the confidence floor.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from agl_agent.node_done.labels import Clip
from agl_agent.nodes import (
    DEFAULT_MIN_CONFIDENCE,
    NodeDetector,
    model_version_from_sha256,
    observe_frame,
)
from agl_agent.state import GAME_TREE
from agl_agent.state_eval.classify import classify_frame, load_frame
from agl_contracts import (
    NodeObservations,
    SessionClock,
    StateSnapshot,
    Timestamp,
    iter_jsonl,
    write_jsonl,
)


@dataclass(frozen=True, slots=True)
class Observed:
    """One frame as the live loop would see it."""

    clip: str
    snapshot: StateSnapshot
    nodes: NodeObservations


def observe_clip(directory: Path, clip: Clip, detector: NodeDetector) -> Iterator[Observed]:
    """Run the state tree and the detector on every frame of `clip`, in order."""
    clock = SessionClock()
    for number, saved in enumerate(clip.frames):
        frame = load_frame(directory / clip.clip / saved.file, saved.frame_id)
        result = classify_frame(frame)
        snapshot = StateSnapshot(
            snapshot_id=f"{clip.clip}/{number}",
            run_id=clip.clip,
            ts=Timestamp(monotonic_ns=saved.monotonic_ns, session_ns=saved.session_ns),
            tree_version=GAME_TREE.version,
            frame=frame.meta.ref,
            path=result.path,
            elements=result.elements,
        )
        yield Observed(
            clip=clip.clip, snapshot=snapshot, nodes=observe_frame(detector, frame, clock)
        )


def cache_name(
    dataset: str, sha256: str, model: str, model_version: str, min_confidence: float
) -> str:
    """The cache file's name: changes whenever the dataset, the tree or the detector does."""
    version = model_version.replace(":", "-")
    return (
        f"{dataset}-{sha256[:12]}-tree{GAME_TREE.version}-{model}-{version}"
        f"-min{min_confidence:g}.jsonl"
    )


def default_cache(
    data_root: Path, dataset: str, sha256: str, model: str, model_sha256: str
) -> Path:
    """Where the evaluation keeps the pairs of `dataset` for the live detection settings."""
    name = cache_name(
        dataset, sha256, model, model_version_from_sha256(model_sha256), DEFAULT_MIN_CONFIDENCE
    )
    return data_root / "cache" / "node_done" / name


def read_cache(path: Path) -> list[Observed]:
    """Pairs written by `write_cache`; a broken file raises `ValueError`."""
    records = list(iter_jsonl(path))
    if len(records) % 2:
        raise ValueError(f"{path}: odd number of records")
    pairs: list[Observed] = []
    for snapshot, nodes in zip(records[::2], records[1::2], strict=True):
        if not isinstance(snapshot, StateSnapshot) or not isinstance(nodes, NodeObservations):
            raise ValueError(f"{path}: expected a snapshot then node observations")
        pairs.append(Observed(clip=snapshot.run_id, snapshot=snapshot, nodes=nodes))
    return pairs


def write_cache(path: Path, observed: Iterable[Observed]) -> None:
    """Write through a temporary file, so an interrupted run leaves no half cache behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    write_jsonl(partial, (record for o in observed for record in (o.snapshot, o.nodes)))
    os.replace(partial, path)


def observe_dataset(
    directory: Path,
    clips: Iterable[Clip],
    detector_factory: Callable[[], NodeDetector],
    cache: Path | None,
) -> list[Observed]:
    """Every frame of every clip, from `cache` when it exists, else computed (and cached)."""
    if cache is not None and cache.is_file():
        return read_cache(cache)
    detector = detector_factory()
    observed = [o for clip in clips for o in observe_clip(directory, clip, detector)]
    if cache is not None:
        write_cache(cache, observed)
    return observed
