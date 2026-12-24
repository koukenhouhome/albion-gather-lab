"""The transition watchdog: hand back when the picture stays unsettled for too long (Issue #66).

The state tree judges one frame at a time and keeps no history (ADR 0012), so how long a
transition has lasted is the agent's business. The watchdog is the v0.2 safety floor for running
without Claude (ADR 0001, decision 2, v0.2 condition 2): when the tree keeps saying "unknown",
"loading" or "no picture", or no new frame arrives, for longer than the timeout, it gives the main
loop a `hand_back` decision to record before handing control to the user. Network trouble (the
"Reconnecting..." dim, the stalled black screen after a zone change) shows up as "unknown" and is
covered the same way (#61, option B).

It is plain logic over the snapshots and the monotonic clock the caller passes in; the main loop
(#89) feeds it every new snapshot with `observe`, calls `check` on every turn, and writes the
returned decision to the decision log.

Default timeout (#89, decision 1; first set to 15 s by #66): the usual "longest normal duration
times 1.5 to 2". A reconnect that recovered by itself was "unknown" for up to about 20 s
(`recordings/i88/s18-05`; 6.3 s in `recordings/i46/s6-06`), the fades of normal zone changes at
most 5.5 s, so 30 s covers all of them. A connection that is really gone ends on the login screen
(the stalled black screen of `s6-06` did after 20.3 s), a settled state the main loop hands back
on at once, so the timer only has to catch a picture that stays stuck.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from agl_agent.state import CLIENT_LAYER, LOADING, has_picture
from agl_contracts import (
    DecisionKind,
    DecisionRecord,
    FrameRef,
    Issuer,
    StateSnapshot,
    Timestamp,
)

DEFAULT_TIMEOUT_S: Final = 30.0
RULE: Final = "transition_watchdog"
"""The rule name the decision records carry as their reason (ADR 0012, decision 6)."""


class Cause(StrEnum):
    """Why the picture counts as unsettled."""

    UNKNOWN = "unknown"
    """Some layer of the tree is unknown: black frames, the reconnect dim, spinners."""
    LOADING = "loading"
    NO_PICTURE = "no_picture"
    """The window layer gave no picture: no game window, or it is minimized."""
    NO_FRAME = "no_frame"
    """No new frame arrived: the capture stalled."""


def transition_cause(snapshot: StateSnapshot) -> Cause | None:
    """Why this snapshot is a transition, or None when it is a settled, known state."""
    if snapshot.path[-1].unknown:
        return Cause.UNKNOWN
    if not has_picture(snapshot.states):
        return Cause.NO_PICTURE
    if any(layer.layer == CLIENT_LAYER and layer.state == LOADING for layer in snapshot.path):
        return Cause.LOADING
    return None


@dataclass(frozen=True, slots=True)
class Expiry:
    """The watchdog fired: what was unsettled, since when, and the snapshots it saw."""

    cause: Cause
    since_ns: int
    """Monotonic time the condition began: the first unsettled snapshot, or the last new frame."""
    at: Timestamp
    """When the watchdog fired."""
    timeout_s: float
    first: StateSnapshot | None
    """The first snapshot of the transition; for `NO_FRAME`, the one with the last new frame."""
    last: StateSnapshot | None
    """The latest snapshot seen. None only when no snapshot arrived at all."""

    @property
    def elapsed_s(self) -> float:
        return (self.at.monotonic_ns - self.since_ns) / 1e9

    def hand_back(self, decision_id: str, snapshot: StateSnapshot | None = None) -> DecisionRecord:
        """The `hand_back` decision for the decision log, based on `snapshot` or the last seen."""
        basis = snapshot or self.last
        if basis is None:
            raise ValueError("a hand_back decision needs a snapshot: none was seen")
        frames: list[FrameRef] = []
        for seen in (self.first, basis):
            if seen is not None and seen.frame is not None and seen.frame not in frames:
                frames.append(seen.frame)
        start = "" if not frames else f" since frame {frames[0].frame_id}"
        return DecisionRecord(
            decision_id=decision_id,
            ts=self.at,
            decider=Issuer.AGENT,
            kind=DecisionKind.HAND_BACK,
            snapshot=basis,
            decision="hand back to the user",
            reason=(
                f"{RULE}: {self.cause.value} for {self.elapsed_s:.1f} s{start}, "
                f"timeout {self.timeout_s:g} s"
            ),
            expect="the user takes over",
            frames=tuple(frames),
        )


class TransitionWatchdog:
    """Times unsettled pictures and missing frames; fires once, until the picture settles again.

    Not thread safe: one main loop owns it.
    """

    def __init__(self, started: Timestamp, timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        """`started` is when the agent started watching: missing frames count from there."""
        if timeout_s <= 0:
            raise ValueError("the timeout must be positive")
        self._timeout_ns = round(timeout_s * 1e9)
        self._timeout_s = timeout_s
        self._last: StateSnapshot | None = None
        self._frame_ns = started.monotonic_ns
        self._frame_snapshot: StateSnapshot | None = None
        self._since: StateSnapshot | None = None
        self._fired = False

    @property
    def timeout_s(self) -> float:
        return self._timeout_s

    @property
    def fired(self) -> bool:
        """Whether the watchdog fired and the picture has not settled on a new frame since."""
        return self._fired

    def observe(self, snapshot: StateSnapshot) -> Expiry | None:
        """Take a new snapshot of the tree and check the timers at its time."""
        # Compare with the last frame seen, not the last snapshot's: after a snapshot without a
        # picture, the old frame shown again is not new.
        seen = self._frame_snapshot
        new_frame = snapshot.frame is not None and (seen is None or snapshot.frame != seen.frame)
        if new_frame:
            self._frame_ns = snapshot.ts.monotonic_ns
            self._frame_snapshot = snapshot
        if transition_cause(snapshot) is None:
            self._since = None
            if new_frame:
                self._fired = False
        elif self._since is None:
            self._since = snapshot
        self._last = snapshot
        return self.check(snapshot.ts)

    def check(self, now: Timestamp) -> Expiry | None:
        """Whether a timer ran out by `now`; returns the expiry once, then None until re-armed."""
        if self._fired:
            return None
        now_ns = now.monotonic_ns
        expiry: Expiry | None = None
        # No new frame first: without frames the tree's verdict on the old one is stale anyway.
        # Not while the window gives no picture: that explains the missing frames, and the
        # transition timer names it.
        picture = self._last is None or has_picture(self._last.states)
        if picture and now_ns - self._frame_ns >= self._timeout_ns:
            expiry = Expiry(
                cause=Cause.NO_FRAME,
                since_ns=self._frame_ns,
                at=now,
                timeout_s=self._timeout_s,
                first=self._frame_snapshot,
                last=self._last,
            )
        elif self._since is not None and now_ns - self._since.ts.monotonic_ns >= self._timeout_ns:
            assert self._last is not None
            cause = transition_cause(self._last)
            assert cause is not None
            expiry = Expiry(
                cause=cause,
                since_ns=self._since.ts.monotonic_ns,
                at=now,
                timeout_s=self._timeout_s,
                first=self._since,
                last=self._last,
            )
        if expiry is not None:
            self._fired = True
        return expiry
