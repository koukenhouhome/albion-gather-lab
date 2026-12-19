"""List the saved pictures of each "node done" decision, to check them by eye (Issue #55).

    uv run python -m agl_workbench.review --from 2026-12-20 --to 2026-12-21

ADR 0001, completion condition 1: every `node_done` in the decision log must lead to the picture
around it, where a person confirms that the node's icon and gathering bar are gone. For every
`node_done` (with `--all`, every decision) this prints the snapshot's frame, the cited frames and
the clip, each with its path under `AGL_DATA_ROOT/frames` and whether it is there. Exit status: 0
when everything is there, 1 when something is missing, 2 when the files cannot be read.
"""

import argparse
import datetime
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from agl_contracts import DecisionKind, DecisionRecord, read_jsonl
from agl_workbench import decisions
from agl_workbench.evidence import CLIP_INDEX, clip_dir, frame_path
from agl_workbench.reconcile import days


@dataclass(frozen=True, slots=True)
class SavedFile:
    label: str
    path: Path
    present: bool
    note: str = ""


@dataclass(frozen=True, slots=True)
class Entry:
    record: DecisionRecord
    files: tuple[SavedFile, ...]

    @property
    def complete(self) -> bool:
        return all(f.present for f in self.files)


def review(
    data_root: Path, first: datetime.date, last: datetime.date, *, every_kind: bool = False
) -> list[Entry]:
    """The decisions from `first` to `last` (both included) and their saved files.

    Raises `ValueError` when the range or the directory is wrong or a line cannot be read, and
    `OSError` when a file cannot be opened."""
    if last < first:
        raise ValueError(f"the range ends ({last}) before it starts ({first})")
    if not data_root.is_dir():
        raise ValueError(f"the data directory {data_root} does not exist")
    frames_root = data_root / "frames"
    entries: list[Entry] = []
    for day in days(first, last):
        path = decisions.path_for(data_root / "decisions", day)
        if not path.exists():
            continue
        for record in read_jsonl(path):
            if not isinstance(record, DecisionRecord):
                continue
            if not every_kind and record.kind is not DecisionKind.NODE_DONE:
                continue
            entries.append(Entry(record, _files(frames_root, record)))
    return entries


def _files(root: Path, record: DecisionRecord) -> tuple[SavedFile, ...]:
    run_id = record.snapshot.run_id
    files: list[SavedFile] = []
    if record.snapshot.frame is not None:
        files.append(_frame(root, run_id, "snapshot frame", record.snapshot.frame.frame_id))
    for ref in record.frames:
        files.append(_frame(root, run_id, "cited frame", ref.frame_id))
    if record.kind is DecisionKind.NODE_DONE:
        files.append(_clip(clip_dir(root, run_id, record.decision_id)))
    return tuple(files)


def _clip(directory: Path) -> SavedFile:
    """A clip is there when its index is, lists at least one frame, and every listed JPEG is."""
    index = directory / CLIP_INDEX
    if not index.exists():
        return SavedFile("clip", directory, False)
    entries = _clip_entries(index)
    if not entries:
        return SavedFile("clip", directory, False, "no frames")
    absent = [name for name, _ in entries if not (directory / name).is_file()]
    offsets = [offset for _, offset in entries]
    note = f"{len(entries)} frames, {min(offsets) / 1000:+.1f} s .. {max(offsets) / 1000:+.1f} s"
    if absent:
        note += f"; missing files: {', '.join(absent)}"
    return SavedFile("clip", directory, not absent, note)


def _clip_entries(index: Path) -> list[tuple[str, int]]:
    """(file name, offset in ms) of every frame in a clip index; `ValueError` if malformed."""
    try:
        clip = json.loads(index.read_text(encoding="utf-8"))
        entries: list[tuple[str, int]] = []
        for entry in clip["frames"]:
            name, offset = entry["file"], entry["offset_ms"]
            if (
                not isinstance(name, str)
                or not isinstance(offset, int)
                or "/" in name
                or "\\" in name
            ):
                raise TypeError(f"bad entry {entry!r}")
            entries.append((name, offset))
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"{index} is not a valid clip index: {error}") from error
    return entries


def _frame(root: Path, run_id: str, label: str, frame_id: int) -> SavedFile:
    path = frame_path(root, run_id, frame_id)
    return SavedFile(f"{label} {frame_id}", path, path.exists())


def report(entries: Sequence[Entry]) -> str:
    lines: list[str] = []
    for entry in entries:
        record = entry.record
        lines.append(
            f"{record.decision_id}  {record.kind.value}  run {record.snapshot.run_id}  "
            f"{record.decision}"
        )
        for saved in entry.files:
            state = "ok" if saved.present else "MISSING"
            note = f" ({saved.note})" if saved.note else ""
            lines.append(f"  {saved.label}: {saved.path} {state}{note}")
    missing = sum(not e.complete for e in entries)
    lines.append(f"decisions: {len(entries)}, with something missing: {missing}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m agl_workbench.review",
        description="List the saved frames and clips of each node_done decision.",
    )
    parser.add_argument(
        "--from",
        dest="first",
        type=datetime.date.fromisoformat,
        required=True,
        help="first day, YYYY-MM-DD",
    )
    parser.add_argument(
        "--to",
        dest="last",
        type=datetime.date.fromisoformat,
        help="last day (default: the first day)",
    )
    parser.add_argument(
        "--data-root", type=Path, help="default: the AGL_DATA_ROOT environment variable"
    )
    parser.add_argument("--all", action="store_true", help="every decision, not only node_done")
    args = parser.parse_args(argv)
    root: Path | None = args.data_root or (
        Path(os.environ["AGL_DATA_ROOT"]) if os.environ.get("AGL_DATA_ROOT") else None
    )
    if root is None:
        print("error: AGL_DATA_ROOT is not set and --data-root was not given", file=sys.stderr)
        return 2
    first: datetime.date = args.first
    last: datetime.date = args.last or first
    try:
        entries = review(root, first, last, every_kind=args.all)
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"{first} .. {last} in {root}")
    print(report(entries))
    return 0 if all(e.complete for e in entries) else 1


if __name__ == "__main__":
    sys.exit(main())
