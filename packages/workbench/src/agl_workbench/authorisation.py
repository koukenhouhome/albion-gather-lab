"""The user's authorisation to fight: on which map and for how long (Issue #210).

ADR 0001, decision 7. The user gives it on the web page, or in the conversation with Claude, who
passes on their words.
It names the map the character is on and ends for good when

- its time is up;
- another map is seen, or the login or character screen;
- the map has not been read for `UNREAD_S`: whatever hid it, a lost connection included, nobody
  knows any more where the character is.

Until then an unread map only suspends it: `standing` says so, and nobody starts anything. It is
kept in memory only, so a restarted workbench has none. Giving it is recorded before it counts and
is refused when that fails; its end counts at once, recorded or not.

It is one condition of several. The lock (`agl_workbench.self_defence.RELEASED`) and every limit of
the input layer stay as they are (ADR 0004, decision 5).
"""

import datetime
import os
import secrets
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final, Literal, Protocol

from pydantic import BaseModel, ConfigDict

from agl_workbench.decisions import check_tail

AUTHORISED_MINUTES: Final = 60
MAX_AUTHORISED_MINUTES: Final = 480
MAX_WORDS: Final = 500
UNREAD_S: Final = 5.0

type GivenBy = Literal["web", "conversation"]


class Standing(StrEnum):
    ALLOWED = "allowed"
    SUSPENDED = "suspended"
    """Given, but the map cannot be read right now."""
    NONE = "none"
    """Never given, or ended."""


class End(StrEnum):
    TIME_UP = "time_up"
    OTHER_MAP = "other_map"
    LEFT_GAME = "left_game"
    MAP_UNREAD = "map_unread"
    WITHDRAWN = "withdrawn"
    REPLACED = "replaced"


class AuthorisationError(RuntimeError):
    """It was not given; nothing changed."""


class AuthorisationRecord(BaseModel):
    """One line of the log: an authorisation was given or ended."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    at: datetime.datetime
    run_id: str
    authorisation_id: str
    event: Literal["given", "ended"]
    map: str
    minutes: int
    given_by: GivenBy
    words: str = ""
    """The user's own, when it was given in the conversation."""
    end: End | None = None
    detail: str = ""


class AuthorisationSink(Protocol):
    """Where the records go. `append` raises `OSError` when the record was not kept."""

    def append(self, record: AuthorisationRecord) -> None: ...


class AuthorisationLog:
    """Appends to `<directory>/authorisations-YYYYMMDD.jsonl` (local date), flushed to disk."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def append(self, record: AuthorisationRecord) -> None:
        self._directory.mkdir(parents=True, exist_ok=True)
        path = self._directory / f"authorisations-{record.at:%Y%m%d}.jsonl"
        check_tail(path)
        with path.open("ab") as file:
            file.write((record.model_dump_json() + "\n").encode("utf-8"))
            file.flush()
            os.fsync(file.fileno())


@dataclass(frozen=True, slots=True)
class Authorisation:
    authorisation_id: str
    map: str
    minutes: int
    given_by: GivenBy
    words: str
    given_ns: int

    @property
    def until_ns(self) -> int:
        return self.given_ns + self.minutes * 60_000_000_000


@dataclass(frozen=True, slots=True)
class AuthorisationView:
    """For the status: the one in force, or the last one and how it ended."""

    given: Authorisation
    left_s: float
    end: End | None


class Authorisations:
    """At most one is in force. Any thread may call anything."""

    def __init__(
        self,
        sink: AuthorisationSink,
        *,
        run_id: str,
        now_ns: Callable[[], int] = time.monotonic_ns,
        wall: Callable[[], datetime.datetime] | None = None,
    ) -> None:
        self._sink = sink
        self._run_id = run_id
        self._now_ns = now_ns
        self._wall = wall or _local_now
        self._change = threading.Lock()
        """Held while one is given or ended, records included."""
        self._lock = threading.Lock()
        """Held for moments only: the guard asks for `standing` and must not wait for the disk."""
        self._given: Authorisation | None = None
        self._end: End | None = None
        self._read_ns = 0
        """When the map was last read as the authorised one."""

    def give(
        self, map_name: str, minutes: int, given_by: GivenBy, *, here: str | None, words: str = ""
    ) -> Authorisation:
        """Authorise fighting on `map_name`, which must be where the character is (`here`)."""
        words = words.strip()
        if not 1 <= minutes <= MAX_AUTHORISED_MINUTES:
            raise AuthorisationError(
                f"the time must be 1 to {MAX_AUTHORISED_MINUTES} minutes, not {minutes}"
            )
        if given_by == "conversation" and not words:
            raise AuthorisationError("the user's own words are missing")
        if len(words) > MAX_WORDS:
            raise AuthorisationError(f"the words are longer than {MAX_WORDS} characters")
        if here is None:
            raise AuthorisationError("nobody knows which map the character is on; see the status")
        if map_name != here:
            raise AuthorisationError(f"the character is on {here}, not on {map_name or 'no map'}")
        with self._change:
            now = self._now_ns()
            given = Authorisation(
                secrets.token_hex(4), map_name, minutes, given_by, words, given_ns=now
            )
            try:
                self._sink.append(self._record(given, "given"))
            except OSError as error:
                raise AuthorisationError(f"it could not be recorded ({error})") from error
            before = self._in_force()
            with self._lock:
                self._given, self._end, self._read_ns = given, None, now
            if before is not None:
                self._write_end(before, End.REPLACED, f"by {given.authorisation_id}")
            return given

    def withdraw(self, detail: str = "") -> bool:
        """End the one in force; whether there was one."""
        with self._change:
            return self._finish(End.WITHDRAWN, detail)

    def watch(self, here: str | None, *, left_game: bool = False) -> None:
        """Take in where the character is (None: not known). Called twice a second."""
        with self._change:
            given = self._in_force()
            if given is None:
                return
            now = self._now_ns()
            unread_s = (now - self._read_ns) / 1e9
            if now >= given.until_ns:
                self._finish(End.TIME_UP)
            elif left_game:
                self._finish(End.LEFT_GAME)
            elif here is not None and here != given.map:
                self._finish(End.OTHER_MAP, f"now on {here}")
            elif unread_s > UNREAD_S:  # also when it can be read again: what was between?
                self._finish(End.MAP_UNREAD, f"for {unread_s:.1f} s")
            elif here is not None:
                with self._lock:
                    self._read_ns = now

    def standing(self, here: str | None) -> Standing:
        """Whether fighting is authorised now, with the character on `here`. From memory; it does
        not wait for `watch`."""
        with self._lock:
            given, read_ns = self._given, self._read_ns
            if given is None or self._end is not None:
                return Standing.NONE
        now = self._now_ns()
        if now >= given.until_ns or (here is not None and here != given.map):
            return Standing.NONE
        if (now - read_ns) / 1e9 > UNREAD_S:
            return Standing.NONE
        return Standing.SUSPENDED if here is None else Standing.ALLOWED

    def view(self) -> AuthorisationView | None:
        """The one in force, or the last one of this run; None when none was ever given."""
        with self._lock:
            given, end = self._given, self._end
        if given is None:
            return None
        left = 0.0 if end is not None else max(0.0, (given.until_ns - self._now_ns()) / 1e9)
        return AuthorisationView(given, left, end)

    def _in_force(self) -> Authorisation | None:
        with self._lock:
            return self._given if self._end is None else None

    def _finish(self, end: End, detail: str = "") -> bool:
        given = self._in_force()
        if given is None:
            return False
        with self._lock:
            self._end = end
        self._write_end(given, end, detail)
        return True

    def _write_end(self, given: Authorisation, end: End, detail: str) -> None:
        try:
            self._sink.append(self._record(given, "ended", end, detail))
        except OSError as error:
            print(
                f"warning: the end of authorisation {given.authorisation_id} ({end}) was not "
                f"recorded: {error}",
                file=sys.stderr,
                flush=True,
            )

    def _record(
        self,
        given: Authorisation,
        event: Literal["given", "ended"],
        end: End | None = None,
        detail: str = "",
    ) -> AuthorisationRecord:
        return AuthorisationRecord(
            at=self._wall(),
            run_id=self._run_id,
            authorisation_id=given.authorisation_id,
            event=event,
            map=given.map,
            minutes=given.minutes,
            given_by=given.given_by,
            words=given.words,
            end=end,
            detail=detail,
        )


def _local_now() -> datetime.datetime:
    return datetime.datetime.now().astimezone()
