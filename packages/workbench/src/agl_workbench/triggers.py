"""When each rule last had its say, from the records on disk (Issue #153).

The rules of gathering and of self-defence are found in the decision log (`decider` is the agent and
`reason` starts with the rule's name), the counterattack rules in the records of their shadow mode.
`RuleHistory` reads every file once, oldest first, and after that only the lines added since; it
keeps one entry per rule and no record. Lines are taken as plain JSON: a page about the past must
not stop working over a record an older version wrote. Nothing here writes a file.
"""

import datetime
import json
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from agl_contracts import Issuer
from agl_workbench.catalog import RULES, Family
from agl_workbench.frames import run_started

GROWING: Final = 2
"""How many of a directory's newest files are looked at again: only today's grows, or yesterday's
around midnight."""


@dataclass(frozen=True, slots=True)
class Trigger:
    at: datetime.datetime | None
    """Local time without a zone; about a second off for a decision, whose record has only the
    time since its run started. None when the run's id does not say when it started."""
    run_id: str
    frame_id: int | None


type _Read = Callable[[Mapping[str, Any]], tuple[str, Trigger] | None]


class RuleHistory:
    """The last trigger of every rule. Thread-safe."""

    def __init__(self, decisions_dir: Path, fights_dir: Path) -> None:
        self._sources: tuple[tuple[Path, str, _Read, tuple[Family, ...]], ...] = (
            (decisions_dir, "decisions-*.jsonl", _decision, ("gather", "defence")),
            (fights_dir, "fights-*.jsonl", _fight, ("fight",)),
        )
        self._lock = threading.Lock()
        self._done: dict[Path, int] = {}
        """File -> bytes read."""
        self._last: dict[tuple[Family, str], Trigger] = {}
        self._unreadable = 0

    def update(self) -> tuple[Mapping[tuple[Family, str], Trigger], str | None]:
        """Read what is new. Returns the last trigger by (family, rule), and what went wrong."""
        problem = None
        with self._lock:
            for directory, pattern, read, families in self._sources:
                try:
                    paths = sorted(directory.glob(pattern))  # the date is in the name
                    for i, path in enumerate(paths):
                        if path not in self._done or i >= len(paths) - GROWING:
                            self._read(path, families, read)
                except OSError as error:
                    problem = f"记录读不出来：{error}"
            if self._unreadable:
                problem = problem or f"有 {self._unreadable} 行记录读不懂，没有算进来"
            return dict(self._last), problem

    def _read(self, path: Path, families: tuple[Family, ...], read: _Read) -> None:
        done = self._done.get(path, 0)
        size = path.stat().st_size
        if size < done:
            done = 0  # replaced by a shorter one: a person repaired it
        if size == done:
            return
        with path.open("rb") as file:
            file.seek(done)
            for line in file:
                if not line.endswith(b"\n"):
                    break  # still being written
                done += len(line)
                self._take(line, families, read)
        self._done[path] = done

    def _take(self, line: bytes, families: tuple[Family, ...], read: _Read) -> None:
        if not line.strip():
            return
        try:
            found = read(json.loads(line))
        except ValueError, KeyError, TypeError, AttributeError:
            self._unreadable += 1
            return
        if found is None:
            return
        for family in families:
            if found[0] in RULES[family]:
                self._last[family, found[0]] = found[1]


def _decision(record: Mapping[str, Any]) -> tuple[str, Trigger] | None:
    if record["record_type"] != "decision" or record["decider"] != Issuer.AGENT.value:
        return None
    snapshot = record["snapshot"]
    run_id = str(snapshot["run_id"])
    started = run_started(run_id)
    since = datetime.timedelta(microseconds=record["ts"]["session_ns"] // 1000)
    at = None if started is None else started + since
    frame = snapshot["frame"]
    rule = str(record["reason"]).partition(":")[0]
    return rule, Trigger(at, run_id, None if frame is None else int(frame["frame_id"]))


def _fight(record: Mapping[str, Any]) -> tuple[str, Trigger] | None:
    if record["record_type"] != "fight_decision":
        return None  # what the player did
    at = datetime.datetime.fromisoformat(record["captured_at"]).astimezone().replace(tzinfo=None)
    frame_id = int(record["reading"]["frame"]["frame_id"])
    return str(record["rule"]), Trigger(at, str(record["run_id"]), frame_id)
