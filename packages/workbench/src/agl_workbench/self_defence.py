"""Whether the agent may strike back, and the guard's own watch over a fight (Issue #140).

**Not released.** Self-defence is off unless a start asks for it, and while `RELEASED` is False
asking is refused with the reason: #142 has to show in the game what Q and the space bar do and how
an open chat line looks. `Workbench.start_agent`, the guard and the key press itself each ask
`locked`, so nothing a caller, a setting or an environment variable says can open it.
Setting `RELEASED` is a commit of its own, with the user's consent.

`FightGuard` is the second layer under the agent's own stop rules (ADR 0012, decision 3): it reads
the bars itself on the guard's frames, keeps its own time, and takes no number from the agent.
"""

import datetime
import threading
from typing import Final

from agl_agent.state.combat import CombatWatcher
from agl_contracts import Situation
from agl_io.capture import Frame

RELEASED: Final[bool] = False

NOT_RELEASED: Final = (
    "self-defence is not released yet: what Q, the space bar and an open chat line do in the game "
    "has to be recorded and checked first (#142), and the user has to agree (#140)"
)
NOT_HERE: Final = (
    "self-defence is only allowed in zones on the list (ADR 0001, decision 7), and the player is "
    "not known to be in one; see the status (zone)"
)


class SelfDefenceRefusedError(RuntimeError):
    """Self-defence was asked for and may not run. Nothing was started or sent."""


def locked() -> str | None:
    """Why self-defence cannot run at all; None once it is released."""
    return None if RELEASED else NOT_RELEASED


MIN_HEALTH: Final = 0.5
MAX_FIGHT_S: Final = 30.0
"""For the whole fight, whatever the target (user, 2026-12-25): the agent's own limit starts again
with every creature, this one does not."""
MAX_UNREADABLE_S: Final = 2.0
OVER_S: Final = 2.0
"""Neither a target frame nor a glow for this long: the fight is over."""


class FightGuard:
    """Judges the frames of one lease. Any thread may call `look`."""

    def __init__(self) -> None:
        self._watcher = CombatWatcher("guard")
        self._lock = threading.Lock()
        self._frame_id = -1
        self._since_ns: int | None = None
        """When the present fight was first seen; None outside a fight. Only the end of the fight
        clears it: not another target, not a missing target frame, not a pause in the looks."""
        self._quiet_ns: int | None = None
        """The first of the looks in a row that show the fight as over. Counted from a look, not
        from the last sign of the fight: a pause in the looks shows nothing."""
        self._health_ns = 0
        """The last look with the player's health; the fight's first look before there is one."""

    def look(self, frame: Frame, engaged: bool, now_ns: int) -> str | None:
        """Take in a frame; why the lease has to go, or None. `engaged` is the state tree's word on
        the same frame. May raise: the caller fails closed."""
        with self._lock:
            if frame.meta.frame_id <= self._frame_id:
                return None
            self._frame_id = frame.meta.frame_id
            wall = datetime.datetime.now().astimezone()
            reading = self._watcher.look(frame, wall).reading
            # The tree may not know a picture on which the bars still show the fight.
            signs = (
                engaged
                or reading.situation in (Situation.SELECTED, Situation.FIGHTING)
                or (reading.glow_at is not None and reading.glow_at == reading.ts)
            )
            if self._since_ns is None:
                if not signs:
                    return None
                self._since_ns = self._health_ns = now_ns
            if signs or reading.situation is None:  # without the HUD nobody can say it is over
                self._quiet_ns = None
            elif self._quiet_ns is None:
                self._quiet_ns = now_ns
            elif _s(now_ns - self._quiet_ns) >= OVER_S:
                self._since_ns = self._quiet_ns = None
                return None
            hp = reading.hp
            if hp is not None and hp.current is not None and hp.maximum:
                self._health_ns = now_ns
                if hp.current / hp.maximum < MIN_HEALTH:
                    return f"health {hp.current}/{hp.maximum} is below {MIN_HEALTH:.0%}"
            blind_s = _s(now_ns - self._health_ns)
            if blind_s > MAX_UNREADABLE_S:
                return f"the player's health could not be read for {blind_s:.1f} s"
            lasted_s = _s(now_ns - self._since_ns)
            if self._quiet_ns is None and lasted_s > MAX_FIGHT_S:
                return f"the fight has lasted {lasted_s:.1f} s, more than {MAX_FIGHT_S:g} s"
            return None


def _s(ns: int) -> float:
    return ns / 1e9
