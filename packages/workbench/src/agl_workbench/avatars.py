"""Where the avatar baselines are kept: files (Issue #134, decision 2).

Each baseline is a pair in `AGL_DATA_ROOT/avatars`: `<baseline_id>.png`, the portrait's square cut
from a frame without loss, and `<baseline_id>.json`, its `AvatarBaseline` record. A new avatar adds
a pair; nothing is deleted, and only `last_seen_at` of a record is ever written again.

They stay files although the archive (`agl_workbench.archive`, #127) has the player's portraits in
the database too: telling a hit must not depend on the database (ADR 0014, decision 4).
"""

import sys
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from pydantic import ValidationError

from agl_agent.state.combat import PORTRAIT_RECT, BaselineChange, KeptBaseline
from agl_contracts import AvatarBaseline
from agl_workbench.evidence import write_whole


class BaselineStore(Protocol):
    def load(self) -> list[KeptBaseline]:
        """Every baseline that can be read, in any order."""
        ...

    def save(self, change: BaselineChange) -> None:
        """Add a new baseline, or write an old one's record again. Raises `OSError`."""
        ...


class AvatarFiles:
    """A `BaselineStore` in a directory."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def load(self) -> list[KeptBaseline]:
        """A pair that cannot be read is left where it is, and named on the console: the watcher
        does without it, or takes a new one."""
        found: list[KeptBaseline] = []
        for file in sorted(self._directory.glob("*.json")):
            try:
                found.append(self._read(file))
            except (OSError, ValueError) as error:  # ValidationError is a ValueError
                print(f"warning: avatar baseline {file} is left out: {error}", file=sys.stderr)
        return found

    def save(self, change: BaselineChange) -> None:
        record = change.baseline.record
        if change.new:
            ok, png = cv2.imencode(".png", change.baseline.portrait)
            if not ok:
                raise OSError(f"cannot encode the portrait of {record.baseline_id}")
            write_whole(self._path(record, ".png"), png.tobytes())
        # The record last: a picture without one is never loaded.
        write_whole(self._path(record, ".json"), record.model_dump_json(indent=2).encode("utf-8"))

    def _path(self, record: AvatarBaseline, suffix: str) -> Path:
        return self._directory / f"{record.baseline_id}{suffix}"

    def _read(self, file: Path) -> KeptBaseline:
        try:
            record = AvatarBaseline.model_validate_json(file.read_bytes())
        except ValidationError as error:
            raise ValueError(f"not a baseline record: {error}") from error
        data = np.frombuffer(file.with_suffix(".png").read_bytes(), dtype=np.uint8)
        portrait = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if portrait is None:
            raise ValueError("its picture cannot be decoded")
        if portrait.shape != (PORTRAIT_RECT.height, PORTRAIT_RECT.width, 3):
            raise ValueError(f"its picture is {portrait.shape}, not the portrait's square")
        return KeptBaseline(record, np.asarray(portrait, dtype=np.uint8))
