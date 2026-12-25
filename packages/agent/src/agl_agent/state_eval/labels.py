"""Reading and checking a holdout dataset's labels (Issue #46, decisions 2 and 3).

A dataset directory holds `index.csv` (written at capture: file, session, time, ...) and
`labels.csv` (written by the reviewer), one row per frame:

    file,expected,counted,visit,labeler,reviewer,note

- `expected`: the states from the client layer down, joined by `/`, e.g. `in_game/operable`;
  `none` for a screen the tree has no state for (it should be judged unknown at the client layer).
  Labels reviewed before tree version 10 (#134) say `in_game/engaged` and stop there: they count
  for `engaged`, not for `selected` or `fighting` below it.
- `counted`: `yes` or `no`; a frame not counted needs a `note` saying why.
- `visit`: one stay on one screen within a session; frames of a visit are close to copies of
  each other, so a visit gives at most `MAX_PER_VISIT` counted frames, `MIN_GAP` apart.
- `labeler` names who labelled the frame, `reviewer` who checked it (empty: not spot-checked).

Session names are shared by all holdout datasets: the same name means the same game session.
"""

import csv
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path, PurePosixPath
from typing import Final

from agl_agent.state import ENGAGED, IN_GAME, Layer, Scene

INDEX_FILE: Final = "index.csv"
LABELS_FILE: Final = "labels.csv"
LABEL_COLUMNS: Final = ("file", "expected", "counted", "visit", "labeler", "reviewer", "note")
NO_STATE: Final = "none"
MAX_PER_VISIT: Final = 5
MIN_GAP: Final = timedelta(seconds=2)


class LabelError(ValueError):
    """A dataset's labels are missing, malformed or break the sampling rule."""


@dataclass(frozen=True, slots=True)
class LabeledFrame:
    dataset: str
    file: str
    """Relative to the dataset directory, as in `index.csv`."""
    frame_id: int
    session: str
    visit: str
    captured: datetime
    expected: tuple[str, ...]
    """From the client layer down; empty when no state of the tree applies."""
    counted: bool
    note: str

    @property
    def visit_key(self) -> tuple[str, str]:
        return (self.session, self.visit)


OLDER_LABELS: Final = frozenset({(IN_GAME, ENGAGED)})
"""Labels that were leaves of the tree when they were reviewed and have a layer below them now."""


def leaf_paths(layer: Layer[Scene]) -> frozenset[tuple[str, ...]]:
    """Every path from `layer` down to a state with no layer below it."""
    paths: set[tuple[str, ...]] = set()
    for state in layer.states:
        if state.below is None:
            paths.add((state.name,))
        else:
            paths.update((state.name, *rest) for rest in leaf_paths(state.below))
    return frozenset(paths)


INDEX_COLUMNS: Final = ("file", "session", "frame_id", "captured_local")


def _read_csv(path: Path, required: Iterable[str]) -> tuple[list[str], list[dict[str, str]]]:
    """Every row as a dict; a missing required column or a row with too few or too many cells
    (e.g. a note with an unquoted comma) is a `LabelError`, not a crash later on."""
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = list(reader.fieldnames or ())
            missing = [name for name in required if name not in columns]
            if missing:
                raise LabelError(f"{path.name}: no column {', '.join(missing)}")
            rows: list[dict[str, str]] = []
            ragged: list[int] = []
            for row in reader:
                if None in row or None in row.values():
                    ragged.append(reader.line_num)
                    continue
                rows.append(dict(row))
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise LabelError(f"cannot read {path}: {exc}") from exc
    if ragged:
        lines = ", ".join(str(n) for n in ragged)
        raise LabelError(
            f"{path.name}: line {lines} must have {len(columns)} cells (quote a cell with a comma)"
        )
    return columns, rows


def _inside(file: str) -> bool:
    """`file` names a file below the dataset directory, so no other set's frame can be scored."""
    path = PurePosixPath(file)
    return (
        bool(file)
        and "\\" not in file
        and not path.is_absolute()
        and ".." not in path.parts
        and ":" not in file
    )


def load_labels(
    dataset: str, directory: Path, allowed: frozenset[tuple[str, ...]]
) -> list[LabeledFrame]:
    """Join `labels.csv` with `index.csv`; raise `LabelError` listing every problem found."""
    _, index_rows = _read_csv(directory / INDEX_FILE, INDEX_COLUMNS)
    columns, label_rows = _read_csv(directory / LABELS_FILE, ())
    if tuple(columns) != LABEL_COLUMNS:
        raise LabelError(
            f"{dataset}/{LABELS_FILE}: columns are {','.join(columns)}; "
            f"expected {','.join(LABEL_COLUMNS)}"
        )
    problems: list[str] = []
    index: dict[str, dict[str, str]] = {}
    for number, row in enumerate(index_rows, start=2):
        if row["file"] in index:
            problems.append(f"{dataset}/{INDEX_FILE} line {number}: {row['file']} is listed twice")
        index[row["file"]] = row
    frames: list[LabeledFrame] = []
    seen: set[str] = set()
    for number, row in enumerate(label_rows, start=2):
        where = f"{dataset}/{LABELS_FILE} line {number}"
        file = row["file"]
        if file in seen:
            problems.append(f"{where}: {file} is labelled twice")
            continue
        seen.add(file)
        if not _inside(file):
            problems.append(f"{where}: {file!r} must be a relative path inside the dataset")
            continue
        captured = index.get(file)
        if captured is None:
            problems.append(f"{where}: {file} is not in {INDEX_FILE}")
            continue
        expected = () if row["expected"] == NO_STATE else tuple(row["expected"].split("/"))
        if expected and expected not in allowed | OLDER_LABELS:
            problems.append(f"{where}: {row['expected']!r} is not a path of the tree")
        if row["counted"] not in ("yes", "no"):
            problems.append(f"{where}: counted must be yes or no, not {row['counted']!r}")
        counted = row["counted"] == "yes"
        if not counted and not row["note"].strip():
            problems.append(f"{where}: a frame not counted needs a note saying why")
        for column in ("visit", "labeler"):
            if not row[column].strip():
                problems.append(f"{where}: {column} is empty")
            elif row[column] != row[column].strip():
                problems.append(f"{where}: {column} {row[column]!r} has surrounding spaces")
        session = captured["session"]
        if not session.strip() or session != session.strip():
            problems.append(f"{dataset}/{INDEX_FILE}: session {session!r} of {file} is not a name")
        try:
            when = datetime.fromisoformat(captured["captured_local"])
            frame_id = int(captured["frame_id"])
        except ValueError as exc:
            problems.append(f"{dataset}/{INDEX_FILE}: bad row for {file}: {exc}")
            continue
        if when.tzinfo is not None:
            problems.append(f"{dataset}/{INDEX_FILE}: captured_local of {file} has a UTC offset")
            continue
        frames.append(
            LabeledFrame(
                dataset=dataset,
                file=file,
                frame_id=frame_id,
                session=session,
                visit=row["visit"],
                captured=when,
                expected=expected,
                counted=counted,
                note=row["note"],
            )
        )
    problems.extend(
        f"{dataset}/{LABELS_FILE}: {file} has no label" for file in index if file not in seen
    )
    if problems:
        raise LabelError("\n".join(problems))
    return frames


def sampling_problems(frames: Iterable[LabeledFrame]) -> list[str]:
    """Where the counted frames break the rule: per visit at most 5, at least 2 s apart."""
    visits: defaultdict[tuple[str, str], list[LabeledFrame]] = defaultdict(list)
    for frame in frames:
        if frame.counted:
            visits[frame.visit_key].append(frame)
    problems: list[str] = []
    for (session, visit), members in sorted(visits.items()):
        if len(members) > MAX_PER_VISIT:
            problems.append(
                f"session {session} visit {visit}: {len(members)} counted frames, "
                f"at most {MAX_PER_VISIT}"
            )
        ordered = sorted(members, key=lambda frame: frame.captured)
        for before, after in pairwise(ordered):
            if after.captured - before.captured < MIN_GAP:
                problems.append(
                    f"session {session} visit {visit}: {Path(after.file).name} is "
                    f"{(after.captured - before.captured).total_seconds():g} s after "
                    f"{Path(before.file).name}, at least {MIN_GAP.total_seconds():g} s"
                )
    return problems
