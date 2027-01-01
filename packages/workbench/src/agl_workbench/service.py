"""The workbench: eyes, the input controller, and the few things callers may do with them.

`Workbench` is the boundary `agl_io.input.controller` relies on (Issue #7): the MCP tools and the
web page get this object and nothing else. It can trip the emergency stop. It also starts stopped,
so restarting the workbench does not clear a stop either (decision 6). The one way it clears the
stop is `clear_emergency_stop`, for the separate token-only route of the `clear_stop` command, with
the user's consent and only for the stop it started with or Claude's own (Issue #101); no MCP tool
reaches it.

Input (Issue #27): Claude's actions become `ActionIntent`s issued by `claude` and go through
`InputController.execute` with Claude's lease, which Claude takes and gives back explicitly
(decision 2). Nothing here sends input itself; every call, refused ones included, is audited by
the controller.

State and decisions (Issue #44, ADR 0012 decisions 5 and 6): `get_state` runs the agent's state
tree on the newest frame and pins that frame. Every input call names a snapshot, and the
snapshot's frame is the frame the input is based on. Before the intent reaches the controller a
decision record with the same `intent_id` is written, so refused calls have one too; when it
cannot be written, nothing is sent. Decisions without input go through `record_decision`.

Evidence (Issue #55): the frames decisions cite are written to disk as PNGs, and every `node_done`
also saves a clip of the picture around it from a small ring of recent frames, so completion
condition 1 of ADR 0001 can be checked after the workbench is gone. A frame that cannot be saved
does not stop input (a missing picture makes no input unsafe; a missing decision record would),
but it does stop a `node_done`, whose only purpose is to leave that evidence.

The guard (Issue #56, ADR 0012 decision 3): while Claude holds the lease, a thread looks at the
newest frame every `GUARD_INTERVAL_S` and runs the state tree on it when it is new. When the game
layer reads `engaged` (the target plate is up: attacked, or only a target selected; or, since #134,
the player's portrait glows: in a fight, even while the target plate is missing), it revokes
Claude's lease through the controller, which releases everything held and cuts a running sequence
short; the frame is saved as evidence on a thread of its own, so saving never delays the next
check, and a failure to save is printed to the workbench's console. Claude's next input call is
refused with `engaged` and told to hand back to the user. `acquire_input` makes the same check
before it returns, so a lease taken while the target plate is still up is refused at once instead
of carrying input until the next round. The guard fails closed: when it cannot look (a check
raises, or no frame newer than `GUARD_BLIND_S`) it revokes the lease too, with `guard_error` or
`guard_blind`. It only looks at the newest frame, so it never falls behind, and nothing it raises
ends its thread.

Recording (Issue #68): one `Recorder` takes lossless recordings from the same capture, so the web
page, the MCP tools and the command line share it and only one recording runs at a time. Closing
the workbench ends a running recording first, while frames still arrive.

Diagnosis (Issue #77): the status also says how the last lease ended (from the controller, which
sees every revocation: the guard's, human input, the stop, expiry), whether the audit log can take
records, and how much the frames root holds next to the free disk space. The frames root is
measured at most every `STORAGE_MEASURE_S`, on a thread of its own: walking thousands of files
can take seconds, and the safety strip that polls the status must never wait for it.

Focus (Issue #39): before every input call, if the game is not the foreground window and Claude
holds the lease, the workbench asks the controller to bring it there once (`focus_game`, which
tries `SetForegroundWindow`, then `AttachThreadInput`) and then runs the action as usual; the
controller's own foreground check still decides. When Windows keeps another window in front, or
the game is minimized, it beeps, so the user notices even away from the conversation. The
`focus_game` tool does the same on request. The last attempt shows in the status.

The agent (Issue #29, ADR 0013): the rule agent runs here as a hosted task (`AgentHost`) on the
same controller, so Claude and the agent share one emergency stop, one lease and one audit log.
While the agent holds the lease Claude's `acquire_input` is refused (`lease_held_by_other`);
closing the workbench stops the agent first. Issue #89 added the task itself
(`agl_workbench.agent_task`), started and stopped by `start_agent` and `stop_agent` (the page and
the MCP tools of the same names). The guard watches the agent's lease as it watches Claude's, so
`engaged`, `guard_blind` and `guard_error` take input from either. The agent's decisions are
written by `agent_decision` with `decider=agent`, record first as for Claude; their frames are
saved on threads of their own, a `node_done` clip included (Issue #89, decision 4): the agent does
not stop for five seconds after every node. A failure to save shows in the agent's status and on
the console, and the record stays.

The fast look (Issue #134): a `CombatMonitor` reads the health bars and the portraits from the
newest frame about 20 times a second for the live page and, later, the counterattack rules. The
guard does not use it: the guard judges its own frame with the state tree, whose `engaged` includes
the glow, so nothing that goes wrong in the fast look can weaken it.

The counterattack rules in shadow mode (Issue #139): `FightShadow` gets every look of the fast look
and writes down what the rules would do. All it is given is a file to write to and a way to keep a
frame: no controller, no lease, no port, so it has no way to input.

Self-defence (Issue #140): asked for at the start of a run, and refused while it is locked
(`agl_workbench.self_defence`). For the lease of such a run the guard does not take a target or a
fight as a reason; it judges the fight by its own reading and its own time instead. For Claude's
lease, and for a run without self-defence, nothing changes.

Watching (Issue #67): `peek_state` runs the same tree for the live page and changes nothing that
input depends on: it pins no frame, keeps no snapshot and does not count its frame as seen, so the
page can poll as often as it likes without pushing out the snapshots Claude's input names.

The zone (Issue #92): a `ZoneMonitor` reads the line under the minimap twice a second. `zones`
answers which zone the player is in and whether self-defence is allowed there; both say no when it
cannot tell.

The database (Issue #137, ADR 0014): the workbench is the only writer of the local database. It
hands jobs to `Database.submit`, which never waits and never raises; the database's own thread
does the rest. It is started last and closed last, so nothing before it depends on it.

The archive (Issue #127): with a database, an `ArchiveMonitor` gets every look of the fast look and
stores the creatures met, on its own thread. The guard knows nothing of it, and what it reads (names
included) takes no part in `engaged`.
"""

import contextlib
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Final

from pydantic import ValidationError

from agl_agent.gear.details import read_details
from agl_agent.gear.slots import read_inventory
from agl_agent.ocr import RecognizerFactory, TextRecognizer
from agl_agent.policy import TICK_S, UNKNOWN_TARGET, DefenceParams, GatherParams, TargetVerdict
from agl_agent.state import (
    CHARACTER_SELECT,
    ENGAGED,
    FIGHTING,
    GAME_TREE,
    LOADING,
    LOGIN,
    Classification,
    Scene,
    has_picture,
)
from agl_agent.state.combat import KeptBaseline, Watched
from agl_agent.terrain import MapKeeper
from agl_contracts import (
    Action,
    ActionIntent,
    Actor,
    AuditOutcome,
    DecisionKind,
    DecisionRecord,
    FrameRef,
    HudReading,
    Issuer,
    SessionClock,
    StateSnapshot,
    TargetStanding,
)
from agl_io.capture import Frame
from agl_io.input import (
    ClearResult,
    ConsentClear,
    ExecutionResult,
    FocusResult,
    InputController,
    Lease,
    LeaseDeniedError,
    LeaseEnd,
    PendingRelease,
    Reason,
    SafetyConfig,
)
from agl_io.pointer import read_pointer
from agl_io.window import GameProbe
from agl_workbench.agent_host import AgentHost, AgentOutcome
from agl_workbench.agent_task import (
    MAX_RUN_MINUTES,
    AgentProgress,
    DetectorFactory,
    PointerReader,
    RuleAgentTask,
)
from agl_workbench.archive.known import KnownMonster
from agl_workbench.archive.monitor import ArchiveMonitor
from agl_workbench.authorisation import (
    Authorisations,
    AuthorisationSink,
    GivenBy,
    Standing,
)
from agl_workbench.avatars import AvatarFiles
from agl_workbench.catalog import RunSettings
from agl_workbench.change import changed_regions
from agl_workbench.combat import CombatMonitor
from agl_workbench.db.database import Database, local_now
from agl_workbench.db.records import end_run, start_run
from agl_workbench.decisions import DecisionSink, new_run_id
from agl_workbench.evidence import (
    CLIP_AFTER_S,
    CLIP_BEFORE_S,
    CLIP_FPS,
    SIZE_LIMIT_BYTES,
    FrameStore,
    RecentFrames,
    tree_size,
)
from agl_workbench.eyes import BACKEND, PINNED_FRAMES, Eyes
from agl_workbench.fight_shadow import FightLog, FightShadow
from agl_workbench.gear_round import OBSERVE_MS, GearReport, Look, Sight, not_read, read_worn
from agl_workbench.hands import (
    ActResult,
    DecisionReceipt,
    FocusReport,
    FocusToolResult,
    hint_for,
)
from agl_workbench.keys import name_of
from agl_workbench.nodes_seen import NodeWatch
from agl_workbench.recorder import Recorder, RecordingParams, Via
from agl_workbench.screenshot import ImageFormat, Region, Screenshot, ScreenshotError, take
from agl_workbench.self_defence import (
    GUARD_FRESH_S,
    NOT_AUTHORISED,
    FightGuard,
    SelfDefenceRefusedError,
    locked,
)
from agl_workbench.status import (
    PAUSE_ONLY,
    PAUSE_OR_CONSENT,
    AgentStatus,
    AuthorisationStatus,
    CaptureStatus,
    ConsentClearStatus,
    FocusStatus,
    GameStatus,
    InputStatus,
    LeaseEndStatus,
    PendingReleaseStatus,
    RecordingStatus,
    Segment,
    ServiceStatus,
    StorageStatus,
    WorkbenchStatus,
)
from agl_workbench.terrain_live import TerrainWatch
from agl_workbench.zone_files import ZoneFiles
from agl_workbench.zones import ZoneMonitor

_MAX_DETAIL: Final = 200
_LEFT_GAME: Final = frozenset({LOGIN, CHARACTER_SELECT, LOADING})
"""On these screens the character is not on the authorised map any more, or may come back
elsewhere."""
_NO_LEASE: Final = Lease(lease_id="none", holder=Issuer.CLAUDE)
"""Presented when Claude holds no lease, so the controller refuses and audits the call."""
GUARD_INTERVAL_S: Final = 0.1
"""How often the guard looks at the newest frame while Claude holds the lease (Issue #56)."""
GUARD_BLIND_S: Final = 1.0
"""With no frame newer than this the guard cannot see an attack, so it takes the lease away."""
SNAPSHOTS_KEPT: Final = PINNED_FRAMES
"""How many recent snapshots `act` and `record_decision` can name. As many as pinned frames: a
snapshot whose frame has been pushed out can no longer be the basis of input."""
STORAGE_MEASURE_S: Final = 60
"""How long a measured size of the frames root is shown before it is measured again."""


class AgentUnavailableError(RuntimeError):
    """The agent cannot start: no node detector (the workbench runs without the detect group)."""


class DecisionError(ValueError):
    """An input or decision call that cannot go ahead: a bad snapshot, decision or reason, or a
    decision log that cannot be written. Nothing was sent; the message says what to do."""


@dataclass(frozen=True, slots=True)
class StateView:
    """A snapshot and, when it has one, the frame it was judged from."""

    snapshot: StateSnapshot
    frame: Frame | None


@dataclass(frozen=True, slots=True)
class Peek:
    """One look of the state tree for watching only (Issue #67); nothing refers to it later."""

    probe: GameProbe
    frame: Frame | None
    """The frame the tree judged; None when the window layer had no picture to give."""
    result: Classification
    tree_version: int
    tree_ms: float
    """How long the tree took on this frame, in milliseconds (wall time, not CPU time)."""
    at_ns: int
    """When the look was taken, on the workbench's monotonic clock."""


class Workbench:
    """Observing, the emergency stop, and Claude's input through the controller (Issue #27)."""

    def __init__(
        self,
        eyes: Eyes,
        controller: InputController,
        screenshot_dir: Path,
        decisions: DecisionSink,
        *,
        frames_dir: Path,
        recordings_dir: Path,
        avatars_dir: Path,
        zones_dir: Path,
        authorisations: AuthorisationSink,
        fights_dir: Path | None = None,
        run_id: str | None = None,
        commit: str = "unknown",
        now_ns: Callable[[], int] = time.monotonic_ns,
        sleep: Callable[[float], None] = time.sleep,
        background: bool = True,
        disk_free: Callable[[Path], int] | None = None,
        alert: Callable[[], None] | None = None,
        detector: DetectorFactory | None = None,
        no_detector: str = "the workbench was started without a node detector",
        agent_params: GatherParams | None = None,
        agent_tick_s: float | None = None,
        pointer: PointerReader = read_pointer,
        safety: SafetyConfig | None = None,
        database: Database | None = None,
        recognizer: RecognizerFactory | None = None,
    ) -> None:
        """`background=False` starts no watcher threads; tests drive those by hand.

        `frames_dir` keeps the frames decisions cite, one directory per run (Issue #55);
        `recordings_dir` the recordings (Issue #68); `avatars_dir` the pictures of the player's
        portrait the fast look compares hits with (Issue #134); `zones_dir` the pictures of learned
        zones (Issue #92); `authorisations` keeps when the user allowed fighting (Issue #210);
        `fights_dir` what the counterattack rules would have done, kept nowhere
        without it (Issue #139); `disk_free` replaces the free-space probe of the recorder and the
        status in tests; `alert` the beep when the game cannot be brought to the foreground (Issue
        #39); `detector` loads the agent's node detector, and `no_detector` says why there is none
        (Issue #89); `agent_params` and `agent_tick_s` replace the agent's rules' settings and pace
        in tests; `safety` is what `controller` was made with, only to be shown (Issue #153), the
        defaults when it was made without; `database` is the local database, started and closed with
        the workbench (Issue #137); `recognizer` loads the model that reads the names of creatures
        for the archive, which exists only with a database (Issue #127), and of zones without a
        picture (Issue #92)."""
        self._eyes = eyes
        self._alert = alert or beep
        self._last_focus: tuple[FocusResult, bool, int] | None = None
        """The last focus attempt, whether `act` made it on its own, and when."""
        self._sleep = sleep
        self._session = SessionClock(now_ns)
        self._lease: Lease | None = None
        self._lease_lock = threading.Lock()
        """Held while the lease is taken or given back, so the cached lease is the controller's."""
        self._act_lock = threading.Lock()
        """One input call at a time, observation included, so changes are not mixed up."""
        self._controller = controller
        self._database = database
        self._agent = AgentHost(controller, now_ns=now_ns)
        self._detector = detector
        self._load_recognizer = recognizer
        self._gear_recognizer: TextRecognizer | None = None
        """Reads the details of equipment (Issue #267); loaded at the first `read_gear`. The other
        readers have their own, each for its own thread."""
        self._gear_lock = threading.Lock()
        """One round through the inventory at a time."""
        self._no_detector = no_detector
        self._agent_params = agent_params
        self._agent_tick_s = agent_tick_s
        self._pointer = pointer
        self._safety = safety or SafetyConfig()
        self._node_watch = NodeWatch(now_ns)
        self._agent_task: RuleAgentTask | None = None
        self._defended: tuple[Lease, FightGuard] | None = None
        """The agent's lease under the rules for self-defence, and the guard's watch over it."""
        self._agent_evidence_problem: str | None = None
        """The last failure to save the agent's evidence; None while every save worked."""
        self._screenshot_dir = screenshot_dir
        self._commit = commit
        self._now_ns = now_ns
        self._started_ns = now_ns()
        self._background = background
        self._decisions = decisions
        self._run_id = run_id or new_run_id()
        self._store = FrameStore(frames_dir, self._run_id)
        self._frames_root = frames_dir
        self._disk_free = disk_free or _disk_free
        self._frames_size: tuple[int, int | None] | None = None
        """(measured at, bytes or None if unreadable) of the frames root; `STORAGE_MEASURE_S`."""
        self._measuring: threading.Thread | None = None
        self._storage_lock = threading.Lock()
        self._recent = RecentFrames()
        self._stop_sampling = threading.Event()
        self._sampler: threading.Thread | None = None
        self._guard: threading.Thread | None = None
        self._guarded: tuple[Lease, int] | None = None
        """The lease the guard last looked for and the frame it last judged for it."""
        self._guard_look: tuple[Lease | None, int] | None = None
        """The lease the guard's own rounds last finished a check for (None: nobody's), and when.
        Checks others make when they take a lease do not count: they say nothing of its thread."""
        self._evidence: list[threading.Thread] = []
        """Threads saving frames of revocations; one per revoked lease, joined on close."""
        self._snapshots: OrderedDict[str, tuple[StateSnapshot, Frame | None]] = OrderedDict()
        """Each snapshot with its frame, so the frame can be saved while the snapshot is kept,
        even after newer screenshots pushed it out of the pins."""
        self._next_snapshot = 0
        self._newest_frame: int | None = None
        """The newest frame id this run has seen; decisions may cite only frames up to it."""
        self._snapshot_lock = threading.Lock()
        self._peeked: tuple[GameProbe, int | None, Peek] | None = None
        """The last look of `peek_state`, reused while the probe and the newest frame are the
        same, so several open pages do not run the tree several times on one frame."""
        self._peek_lock = threading.Lock()
        self._recorder = Recorder(
            recordings_dir,
            eyes.latest,
            run_id=self._run_id,
            commit=commit,
            capture_backend=BACKEND,
            now_ns=now_ns,
            background=background,
            disk_free=disk_free,
        )
        self._fight_shadow = FightShadow(
            self._run_id,
            None if fights_dir is None else FightLog(fights_dir, background=background),
            save_frame=self._save_fight_frame,
            target=self.target_verdict,
            map_allowed=self.map_known,
            no_players=self.no_players,
        )
        self._archive = (
            None
            if database is None
            else ArchiveMonitor(
                database,
                recognizer,
                run_id=self._run_id,
                current_map=self._current_map,
                background=background,
            )
        )
        self._terrain = TerrainWatch(
            eyes.latest,
            zone=self._zone_name,
            agent=self._agent_map,
            now_ns=now_ns,
            background=background,
        )
        self._combat = CombatMonitor(
            eyes.latest,
            AvatarFiles(avatars_dir),
            run_id=self._run_id,
            save_frame=self._save_unknown_level,
            watch=(() if self._archive is None else (self._archive.see,)) + (self._see_fight,),
            now_ns=now_ns,
            background=background,
        )
        self._zones = ZoneMonitor(
            eyes.latest,
            ZoneFiles(zones_dir),
            run_id=self._run_id,
            database=database,
            recognizer=recognizer,
            save_frame=self._save_unread_zone,
            now_ns=now_ns,
            after_look=self.mind_authorisation,
        )
        self._authorisations = Authorisations(authorisations, run_id=self._run_id, now_ns=now_ns)

    @property
    def background(self) -> bool:
        """Whether watcher threads run; False in tests, which drive them by hand."""
        return self._background

    @property
    def run_id(self) -> str:
        """This run of the workbench; frame and snapshot ids are unique only within it."""
        return self._run_id

    def now_ns(self) -> int:
        """Now on the workbench's monotonic clock, the one frame timestamps use."""
        return self._now_ns()

    def start(self) -> None:
        """Start watching. The emergency stop is tripped before anyone can call anything."""
        self._controller.start(watchdog=self._background)
        self._controller.emergency_stop(Actor.SYSTEM, "the workbench starts stopped", startup=True)
        if self._background:
            self._eyes.start()
            self._sampler = threading.Thread(target=self._sample_loop, name="agl-clip", daemon=True)
            self._sampler.start()
            self._guard = threading.Thread(target=self._guard_loop, name="agl-guard", daemon=True)
            self._guard.start()
            self._combat.start()
            self._zones.start()
        if self._database is not None:
            self._database.start()
            self._database.submit(
                start_run(
                    self._run_id,
                    local_now(),
                    commit=self._commit,
                    tree_version=GAME_TREE.version,
                    params={"agent": self._agent_params or GatherParams()},
                )
            )
        if self._archive is not None:
            self._archive.start()

    @property
    def database(self) -> Database | None:
        """The local database (Issue #137); `submit` a job to store something."""
        return self._database

    @property
    def combat(self) -> CombatMonitor:
        """The fast look at the health bars and the hits it saw (Issue #134)."""
        return self._combat

    @property
    def terrain(self) -> TerrainWatch:
        """The obstacle map of the live page; it works only while asked (Issue #178)."""
        return self._terrain

    @property
    def fight_shadow(self) -> FightShadow:
        """What the counterattack rules would do; they send nothing (Issue #139)."""
        return self._fight_shadow

    def _save_fight_frame(self, frame: Frame) -> None:
        """Keep the frame a fight of the shadow mode starts or stops on, off the fast look's
        thread."""

        def save() -> None:
            saved, note = self._save_quietly([frame])
            if not saved:
                print(f"warning: a frame of a fight was not saved: {note}", file=sys.stderr)

        saver = threading.Thread(target=save, name="agl-fight-evidence", daemon=True)
        self._evidence.append(saver)
        saver.start()

    def _see_fight(
        self, frame: Frame, seen: Watched, wall: datetime, _: KeptBaseline | None
    ) -> None:
        self._fight_shadow.look(frame, seen.reading, wall)

    def target_verdict(self, frame: Frame | None, reading: HudReading) -> TargetVerdict:
        """The archive's answer to the counterattack rules (Issues #127 and #139), from memory."""
        if self._archive is None or frame is None:
            return UNKNOWN_TARGET
        known = self._archive.identify(frame, reading.target)
        if known is None:
            return UNKNOWN_TARGET
        standing = TargetStanding.CONFIRMED if known.confirmed else TargetStanding.CANDIDATE
        return TargetVerdict(standing, known.name)

    def newest_frame(self) -> Frame | None:
        """The newest frame, only to look at: it is not pinned."""
        return self._eyes.latest()

    def map_known(self) -> bool:
        """Whether anybody knows where the player is. Enough for the shadow mode, which presses
        nothing."""
        return self._zones.current() is not None

    def map_allowed(self) -> bool:
        """Whether the user has authorised fighting where the player is known to be (Issue #210)."""
        return self._authorisations.standing(self._zone_name()) is Standing.ALLOWED

    def may_fight_on(self) -> bool:
        """Whether the agent may strike back now: fighting is authorised, or the time ran out in
        the middle of the fight the guard is watching (Issue #212)."""
        if self.map_allowed():
            return True
        defended = self._defended
        return (
            defended is not None
            and self._controller.holds_lease(defended[0])
            and self._authorisations.may_finish(self._zone_name(), defended[1].since_ns)
        )

    def no_players(self) -> bool:
        """Whether the user said that no player can be attacked where fighting is authorised."""
        return self._authorisations.no_players()

    @property
    def authorisations(self) -> Authorisations:
        """The user's authorisation to fight; `authorise_fighting` gives one."""
        return self._authorisations

    def authorise_fighting(
        self,
        map_name: str,
        minutes: int,
        given_by: GivenBy,
        words: str = "",
        *,
        no_players: bool = False,
    ) -> AuthorisationStatus:
        """The user allows fighting on this map for this long; raises `AuthorisationError` unless
        the character is known to be there. It releases nothing by itself."""
        self._authorisations.give(
            map_name,
            minutes,
            given_by,
            here=self._zone_name(),
            words=words,
            no_players=no_players,
        )
        return self.authorisation_status()

    def withdraw_authorisation(self, detail: str = "") -> bool:
        """End the authorisation; whether there was one. Always safe."""
        return self._authorisations.withdraw(detail)

    def mind_authorisation(self) -> None:
        """End the authorisation when it no longer holds; the zone's thread calls this after every
        look. Should a look fail, the map counts as unread."""
        if self._authorisations.standing(None) is Standing.NONE:
            self._authorisations.watch(None)  # writes down an end nobody has recorded yet
            return
        states = self.peek_state().result.states
        self._authorisations.watch(self._zone_name(), left_game=not _LEFT_GAME.isdisjoint(states))

    def authorisation_status(self) -> AuthorisationStatus:
        view = self._authorisations.view()
        standing = self._authorisations.standing(self._zone_name())
        if view is None:
            return AuthorisationStatus(standing=standing.value)
        given = view.given
        return AuthorisationStatus(
            standing=standing.value,
            map=given.map,
            minutes=given.minutes,
            left_s=round(view.left_s, 1),
            given_by=given.given_by,
            no_players=given.no_players,
            end=None if view.end is None else view.end.value,
        )

    @property
    def archive(self) -> ArchiveMonitor | None:
        """The archive of creatures (Issue #127); `identify` says whether a target is confirmed.
        None without a database: then nothing is confirmed."""
        return self._archive

    @property
    def zones(self) -> ZoneMonitor:
        """Which zone the player is in (Issue #92)."""
        return self._zones

    def zone_name(self) -> str | None:
        """The map the character is on; None when it is not known."""
        return self._zone_name()

    def _zone_name(self) -> str | None:
        zone = self._zones.current()
        return None if zone is None else zone.name

    def _save_unread_zone(self, frame: Frame) -> None:
        """Keep a frame whose zone could not be read, to find out why (Issue #92)."""
        path = self._store.save_frame(frame)
        print(f"zone: a line that cannot be read, frame saved: {path}", flush=True)

    def _current_map(self) -> str | None:
        """The zone's name for the archive, as `ZoneMonitor` writes it to the table `maps`."""
        zone = self._zones.current()
        return None if zone is None else zone.name

    def _save_unknown_level(self, frame: Frame) -> None:
        """Keep a frame whose target has a level nobody has cut a picture of yet (Issue #135)."""
        path = self._store.save_frame(frame)
        print(f"combat: a target of unknown level, frame saved: {path}", flush=True)

    @property
    def agent(self) -> AgentHost:
        """The host of the agent task (Issue #29); `start_agent` and `stop_agent` drive it."""
        return self._agent

    def defend_lease(self, lease: Lease) -> None:
        """Let the guard judge this lease of the agent's by the rules for self-defence (Issue
        #140) instead of taking it at the first target. Raises `SelfDefenceRefusedError` while
        self-defence is locked."""
        if (why := locked()) is not None:
            raise SelfDefenceRefusedError(why)
        if lease.holder is not Issuer.AGENT:
            raise SelfDefenceRefusedError("only the agent defends itself")
        if self._defended is None or self._defended[0] != lease:
            # Asked again for the same lease, a fight's time must go on.
            self._defended = (lease, FightGuard())

    @property
    def clock(self) -> SessionClock:
        """The session clock snapshots and decisions are stamped with."""
        return self._session

    def game_in_front(self) -> bool:
        """Whether the game window is the foreground window (or there is no window to bring)."""
        window = self._eyes.probe().window
        return window is None or window.foreground

    # --- for the page of detections and rules (Issue #153) ---------------------------------------

    @property
    def settings(self) -> RunSettings:
        """The settings this run uses."""
        return RunSettings(
            gather=self._agent_params or GatherParams(),
            fight=self._fight_shadow.params,
            defence=DefenceParams(),  # a run with self-defence takes the defaults
            input=self._safety,
            guard_interval_s=GUARD_INTERVAL_S,
            guard_blind_s=GUARD_BLIND_S,
            agent_tick_s=TICK_S if self._agent_tick_s is None else self._agent_tick_s,
        )

    @property
    def node_watch(self) -> NodeWatch:
        """What the agent's node detector found last; it runs only while the agent does."""
        return self._node_watch

    def known_target(self, reading: HudReading) -> KnownMonster | None:
        """The archived creature that is the target now, or None; from memory."""
        frame = self._eyes.latest()
        if self._archive is None or frame is None:
            return None
        return self._archive.identify(frame, reading.target)

    # --- the agent (Issue #89) -----------------------------------------------------------------

    def start_agent(
        self,
        self_defence: bool = False,
        run_minutes: int | None = None,
        fights_only: bool = False,
    ) -> AgentStatus:
        """Start the rule agent; raises `AgentUnavailableError` without a detector and
        `AgentBusyError` while it runs. It takes the lease itself, once its detector is loaded.

        With `run_minutes` it goes on gathering on the spot for that long (Issue #218), 1 to
        `MAX_RUN_MINUTES`; raises `ValueError` for anything else.

        With `self_defence` it strikes back when attacked (Issue #140); raises
        `SelfDefenceRefusedError`, starting nothing, while that is locked or where it is not
        allowed. With `fights_only` as well it looks for creatures and gathers nothing (Issue #241);
        raises `ValueError` without `self_defence` and `run_minutes`."""
        if fights_only and (not self_defence or run_minutes is None):
            raise ValueError("a run that only fights needs self_defence and run_minutes")
        if run_minutes is not None and not 1 <= run_minutes <= MAX_RUN_MINUTES:
            raise ValueError(f"a run lasts 1 to {MAX_RUN_MINUTES} minutes, not {run_minutes}")
        if self_defence:
            why = locked() or (None if self.map_allowed() else NOT_AUTHORISED)
            if why is not None:
                raise SelfDefenceRefusedError(why)
        if self._detector is None:
            raise AgentUnavailableError(self._no_detector)
        task = RuleAgentTask(
            self,
            self._node_watch.wrap(self._detector),
            self._agent_params,
            tick_s=self._agent_tick_s,
            self_defence=self_defence,
            fights_only=fights_only,
            run_minutes=run_minutes,
            pointer=self._pointer,
        )
        self._agent.start(task)
        self._agent_task = task
        self._agent_evidence_problem = None
        return self.agent_status()

    def _agent_map(self) -> MapKeeper | None:
        """The obstacle map the agent is using right now, for the live page (Issue #183)."""
        task = self._agent_task
        return None if task is None else task.map

    def stop_agent(self, actor: Actor, detail: str = "") -> AgentStatus:
        """Take the lease from the agent and end it; harmless when it does not run."""
        self._agent.stop(actor, detail)
        return self.agent_status()

    def agent_status(self) -> AgentStatus:
        run = self._agent.status()
        task = self._agent_task
        progress = AgentProgress() if task is None else task.progress()
        now = self._now_ns()
        return AgentStatus(
            available=self._detector is not None,
            unavailable_reason=None if self._detector is not None else self._no_detector,
            task=None if run is None else run.task,
            outcome=None if run is None else run.outcome.value,
            reason=None if run is None else run.reason,
            detail="" if run is None else run.detail,
            running=run is not None and run.outcome is AgentOutcome.RUNNING,
            elapsed_s=(
                None if run is None else round(((run.ended_ns or now) - run.started_ns) / 1e9, 1)
            ),
            mode=progress.mode,
            nodes_done=progress.nodes_done,
            self_defence=task is not None and task.self_defence,
            fights_only=task is not None and task.fights_only,
            fights=progress.fights,
            run_minutes=None if task is None else task.run_minutes,
            weight=progress.weight,
            ended_by=progress.ended,
            self_defence_locked=locked(),
            evidence_problem=self._agent_evidence_problem,
        )

    def agent_decision(
        self,
        kind: DecisionKind,
        snapshot_id: str,
        decision: str,
        reason: str,
        *,
        intent_id: str | None = None,
        frames: tuple[int, ...] = (),
        cited: list[Frame] | None = None,
        expect: str | None = None,
    ) -> DecisionRecord:
        """Write one of the agent's decisions (`decider=agent`); raise `DecisionError` if it
        cannot be written, so an input decision's intent is never sent.

        The snapshot's frame and the `cited` frames are saved on a thread of their own; for a
        `node_done` the clip around it too (Issue #89, decision 4)."""
        snapshot, snapshot_frame = self._kept(snapshot_id)
        record = self._record(
            kind,
            snapshot,
            decision,
            reason,
            intent_id=intent_id,
            frames=frames,
            expect=expect,
            decider=Issuer.AGENT,
        )
        if kind is not DecisionKind.INPUT:  # an input's frame is saved after the input
            to_save = ([] if snapshot_frame is None else [snapshot_frame]) + list(cited or [])
            self._save_agent_evidence(record, to_save, clip=kind is DecisionKind.NODE_DONE)
        return record

    def save_agent_frames(self, frames: list[Frame]) -> None:
        """Save frames an agent decision rests on, off the agent's thread."""
        self._save_agent_evidence(None, frames, clip=False)

    def _save_agent_evidence(
        self, record: DecisionRecord | None, frames: list[Frame], *, clip: bool
    ) -> None:
        def save() -> None:
            note: str | None
            if clip and record is not None:
                try:
                    _, note = self._save_node_done(record, frames)
                except DecisionError as error:
                    note = str(error)
            else:
                saved, note = self._save_quietly(frames)
                note = None if saved else note
            if note is not None:
                self._agent_evidence_problem = note
                print(f"warning: agent evidence: {note}", file=sys.stderr, flush=True)

        saver = threading.Thread(target=save, name="agl-agent-evidence", daemon=True)
        self._evidence = [thread for thread in self._evidence if thread.is_alive()]
        self._evidence.append(saver)
        saver.start()

    def close(self) -> None:
        with contextlib.suppress(Exception):  # nothing may keep the rest from shutting down
            self._agent.close()
        with contextlib.suppress(Exception):
            self._recorder.close()
        self._stop_sampling.set()
        self.wait_for_evidence()
        for thread in (self._sampler, self._guard):
            if thread is not None:
                thread.join(timeout=5)
        try:
            self._controller.close()
        finally:
            # After the controller: letting go of held keys never waits for the fast look.
            with contextlib.suppress(Exception):
                self._combat.close()
            with contextlib.suppress(Exception):
                self._terrain.close()
            with contextlib.suppress(Exception):
                self._fight_shadow.close()
            with contextlib.suppress(Exception):
                if self._archive is not None:
                    self._archive.close()
            with contextlib.suppress(Exception):  # before the database, which it writes to
                self._zones.close()
            try:
                self._eyes.close()
            finally:
                if self._database is not None:
                    self._database.submit(end_run(self._run_id, local_now()))
                    self._database.close()

    @property
    def frames_dir(self) -> Path:
        """Where this run's frames and clips go (Issue #55)."""
        return self._store.run_dir

    def sample_clip(self) -> None:
        """Offer the newest frame to the ring of recent frames; it keeps about `CLIP_FPS` a
        second. The sampler thread calls this; tests call it by hand."""
        frame = self._eyes.latest()
        if frame is not None:
            self._recent.offer(frame)

    def _sample_safely(self) -> None:
        """Sample, ignoring a failure: a missing clip frame shows up as a thin clip, which
        node_done reports."""
        with contextlib.suppress(Exception):
            self.sample_clip()

    def _sample_loop(self) -> None:
        while not self._stop_sampling.is_set():
            self._sample_safely()
            self._stop_sampling.wait(1 / CLIP_FPS)

    # --- the guard (Issue #56) -------------------------------------------------------------------

    def guard_round(self) -> Reason | None:
        """One round of the guard's thread, every `GUARD_INTERVAL_S`; tests call it by hand. Like
        `guard_once`, and it shows that the guard is at work (`require_guard`, the status)."""
        return self._guard_once(counts=True)

    def guard_once(self) -> Reason | None:
        """Look once whether Claude may keep the lease; revoke it if not. Never raises.

        Returns why the lease was revoked, or None. For whoever has just taken a lease; the guard's
        thread calls `guard_round`."""
        return self._guard_once(counts=False)

    def _guard_once(self, *, counts: bool) -> Reason | None:
        try:
            with self._lease_lock:
                lease = self._lease
            if lease is None or not self._holds(lease):
                lease = self._agent.lease()  # one lease at a time: Claude's or the agent's
            return self._check_lease(lease, blind_check=True, counts=counts)
        except Exception as error:  # the thread must live; `require_guard` sees that it is blind
            print(f"warning: the guard failed: {type(error).__name__}: {error}", file=sys.stderr)
            return None

    def _holds(self, lease: Lease) -> bool:
        """Whether Claude's lease is held; a question that fails must not keep the guard from the
        agent's lease, which `_check_lease` asks about again and fails closed."""
        try:
            return self._controller.holds_lease(lease)
        except Exception:
            return self._agent.lease() is None

    def guard_has_seen(self, lease: Lease) -> bool:
        """Whether the guard's own rounds have reached this lease."""
        seen = self._guard_look
        return seen is not None and seen[0] == lease

    def require_guard(self, lease: Lease) -> str | None:
        """Before an attack key: None when the guard has looked for this lease within
        `GUARD_FRESH_S`. Else takes the lease away and says why (Issue #140)."""
        seen = self._guard_look
        if seen is not None and seen[0] == lease:
            ago_s = (self._now_ns() - seen[1]) / 1e9
            if ago_s <= GUARD_FRESH_S:
                return None
            why = f"the guard has not looked for {ago_s:.1f} s"
        else:
            why = "the guard has not looked for this lease yet"
        self._controller.revoke_lease(Actor.SYSTEM, why, reason=Reason.GUARD_ERROR, lease=lease)
        return why

    def require_released(self, lease: Lease, broken: ExecutionResult | None = None) -> None:
        """Around an attack key (Issues #140 and #165): with a key that cannot be released, or after
        a press that broke off (`broken`), takes the lease away, so the agent hands back at once,
        even if the next try lets the key go. The input layer keeps trying whoever holds the
        lease."""
        stuck = _pending_release(self._controller.status().pending_release)
        if stuck is not None:
            reason = Reason.RELEASE_PENDING
            why = f"a key could not be released: {', '.join(stuck.keys)}: {stuck.error}"
        elif broken is None:
            return
        elif broken.reason in (None, Reason.SEND_FAILED, Reason.RELEASE_PENDING):
            reason = Reason.RELEASE_PENDING
            why = f"a key could not be released at first: {broken.detail}"
        else:
            reason = broken.reason
            why = f"an attack key broke off: {broken.detail}"
        self._controller.revoke_lease(Actor.SYSTEM, why[:_MAX_DETAIL], reason=reason, lease=lease)

    def wait_for_evidence(self, timeout_s: float = 5.0) -> None:
        """Wait until the frames of revocations so far are on disk (or failed to be saved)."""
        for thread in list(self._evidence):
            thread.join(timeout=timeout_s)
        self._evidence = [thread for thread in self._evidence if thread.is_alive()]

    def _check_lease(
        self, lease: Lease | None, *, blind_check: bool, counts: bool = False
    ) -> Reason | None:
        try:
            if lease is None or not self._controller.holds_lease(lease):
                self._guarded = None
                if counts:
                    self._guard_look = (None, self._now_ns())
                return None
            reason = self._guard_check(lease, blind_check=blind_check)
            if counts:
                self._guard_look = (lease, self._now_ns())
            return reason
        except Exception as error:  # fail closed: a guard that cannot look must not let input on
            if lease is None:
                return None
            detail = f"the guard failed: {type(error).__name__}: {error}"[:_MAX_DETAIL]
            with contextlib.suppress(Exception):
                if self._controller.revoke_lease(
                    Actor.SYSTEM, detail, reason=Reason.GUARD_ERROR, lease=lease
                ):
                    return Reason.GUARD_ERROR
            return None

    def _guard_check(self, lease: Lease, *, blind_check: bool) -> Reason | None:
        frame = self._eyes.latest()
        now = self._now_ns()
        stale = frame is None or now - frame.meta.ts.monotonic_ns > GUARD_BLIND_S * 1_000_000_000
        if stale and not blind_check:
            return None  # nothing to judge yet; the guard thread will revoke if it stays so
        if frame is None or stale:
            age = (
                "no frame"
                if frame is None
                else f"the newest frame ({frame.meta.frame_id}) is "
                f"{(now - frame.meta.ts.monotonic_ns) / 1e9:.1f} s old"
            )
            detail = f"the guard cannot see the game: {age}"
            return self._guard_revoke(lease, Reason.GUARD_BLIND, detail, None)
        frame_id = frame.meta.frame_id
        if self._guarded == (lease, frame_id):
            return None  # judged already; only ever the newest frame, so it cannot fall behind
        self._guarded = (lease, frame_id)
        result = GAME_TREE.classify(Scene(probe=self._eyes.probe(), frame=frame), frame.meta.ref)
        engaged = ENGAGED in result.states
        seen = "fight" if FIGHTING in result.states else "target plate"
        defended = self._defended
        if defended is not None and defended[0] == lease and locked() is None:
            why = defended[1].look(frame, engaged, now)
            if why is None:
                here = self._zone_name()
                standing = self._authorisations.standing(here)
                if self._authorisations.may_finish(here, defended[1].since_ns):
                    pass  # its time is up, but this fight goes on; `look` keeps its length
                elif standing is Standing.NONE:
                    why = "the user's authorisation to fight has ended"
                elif engaged and standing is not Standing.ALLOWED:
                    why = "the map cannot be read, so nobody knows whether fighting is authorised"
            if why is None:
                return None
            seen = f"self-defence ended by the guard: {why};"
        elif not engaged:
            return None
        self._note_frame(frame)
        detail = f"{seen} in frame {frame_id} (run {self._run_id})"
        return self._guard_revoke(lease, Reason.ENGAGED, detail, frame)

    def _guard_revoke(
        self, lease: Lease, reason: Reason, detail: str, frame: Frame | None
    ) -> Reason | None:
        ref = None if frame is None else frame.meta.ref
        if not self._controller.revoke_lease(
            Actor.SYSTEM, detail, reason=reason, lease=lease, frame=ref
        ):
            return None
        if frame is not None:  # after the revocation, and off the guard's path: ~0.2 s at 1080p
            saver = threading.Thread(
                target=self._save_evidence, args=(frame,), name="agl-guard-evidence", daemon=True
            )
            self._evidence.append(saver)
            saver.start()
        return reason

    def _save_evidence(self, frame: Frame) -> None:
        saved, note = self._save_quietly([frame])
        if not saved:
            print(
                f"warning: the frame {frame.meta.frame_id} of an engaged hand-back was not "
                f"saved: {note}",
                file=sys.stderr,
                flush=True,
            )

    def _guard_loop(self) -> None:
        while not self._stop_sampling.wait(GUARD_INTERVAL_S):
            with contextlib.suppress(Exception):  # it never raises; should it, the guard goes on
                self.guard_round()

    def status(self) -> WorkbenchStatus:
        probe = self._eyes.probe()
        window = probe.window
        view = self._eyes.view()
        frame = self._eyes.latest()
        now = self._now_ns()
        return WorkbenchStatus(
            game=GameStatus(
                running=probe.running,
                window_found=window is not None,
                foreground=window is not None and window.foreground,
                minimized=window is not None and window.minimized,
                client_area=None if window is None else window.geometry,
                scale=None if window is None else window.scale,
            ),
            capture=CaptureStatus(
                running=view.running,
                backend=BACKEND,
                fps=_rounded(view.fps),
                latest_frame_id=None if frame is None else frame.meta.frame_id,
                latest_frame_age_ms=(
                    None
                    if frame is None
                    else max(0, (now - frame.meta.ts.monotonic_ns) // 1_000_000)
                ),
                rejected=view.stats.rejected,
                last_error=view.stats.last_error,
            ),
            input=self.input_status(),
            agent=self.agent_status(),
            recording=self._recorder.status(),
            storage=self.storage_status(),
            database=None if self._database is None else self._database.status(),
            archive=None if self._archive is None else self._archive.status(),
            zone=self._zones.status(),
            authorisation=self.authorisation_status(),
            service=ServiceStatus(
                commit=self._commit,
                uptime_s=round((now - self._started_ns) / 1e9, 1),
                pid=os.getpid(),
            ),
        )

    def input_status(self) -> InputStatus:
        """The input part alone. It does not look at the game window, so it cannot fail with it."""
        control = self._controller.status()
        return InputStatus(
            emergency_stopped=control.emergency_stopped,
            clear_stop_with=PAUSE_OR_CONSENT if control.stop_consent_clearable else PAUSE_ONLY,
            stop_cause=None if control.stop_cause is None else str(control.stop_cause),
            last_consent_clear=_consent_clear(
                control.last_consent_clear, control.since_consent_clear_s
            ),
            lease_holder=control.lease_holder,
            lease_left_s=_rounded(control.lease_left_s),
            monitor_alive=control.monitor_alive,
            guard_looked_ago_s=(
                None
                if self._guard_look is None
                else round((self._now_ns() - self._guard_look[1]) / 1e9, 1)
            ),
            since_human_input_s=_rounded(control.since_human_input_s),
            last_lease_end=_lease_end(control.last_lease_end, control.since_lease_end_s),
            audit_problem=self._controller.audit_problem(),
            last_focus=self._focus_status(),
            pending_release=_pending_release(control.pending_release),
        )

    def _focus_status(self) -> FocusStatus | None:
        last = self._last_focus
        if last is None:
            return None
        result, automatic, at_ns = last
        return FocusStatus(
            outcome=result.outcome.value,
            reason=None if result.reason is None else result.reason.value,
            method=None if result.method is None else result.method.value,
            automatic=automatic,
            detail=result.detail,
            ago_s=round((self._now_ns() - at_ns) / 1e9, 1),
        )

    def storage_status(self) -> StorageStatus:
        """The frames root's size (measured at most every `STORAGE_MEASURE_S`) and free space."""
        now = self._now_ns()
        with self._storage_lock:
            cached = self._frames_size
            stale = cached is None or now - cached[0] >= STORAGE_MEASURE_S * 1_000_000_000
            busy = self._measuring is not None and self._measuring.is_alive()
            if stale and not busy and self._background:
                # Off the request path; the last size (or none yet) is shown meanwhile.
                self._measuring = threading.Thread(
                    target=self._measure_frames, name="agl-storage", daemon=True
                )
                self._measuring.start()
        if stale and not self._background:
            self._measure_frames()  # tests: no threads
        with self._storage_lock:
            cached = self._frames_size
        try:
            free: int | None = self._disk_free(_existing(self._frames_root))
        except OSError:
            free = None
        return StorageStatus(
            frames_dir=str(self._frames_root),
            frames_measured_ago_s=(None if cached is None else round((now - cached[0]) / 1e9, 1)),
            frames_bytes=None if cached is None else cached[1],
            frames_limit_bytes=SIZE_LIMIT_BYTES,
            disk_free_bytes=free,
        )

    def _measure_frames(self) -> None:
        started = self._now_ns()
        try:
            size: int | None = tree_size(self._frames_root)
        except OSError:
            size = None
        with self._storage_lock:
            self._frames_size = (started, size)

    def screenshot(
        self,
        region: Region | None = None,
        image_format: ImageFormat | None = None,
        save_as: str | None = None,
    ) -> Screenshot:
        frame = self._eyes.latest()
        if frame is None:
            raise ScreenshotError(self._why_no_frame())
        self._note_frame(frame)
        shot = take(frame, self._now_ns(), self._screenshot_dir, region, image_format, save_as)
        self._eyes.pin(frame)  # Claude may base an action on what it was shown
        return shot

    # --- recording (Issue #68) ------------------------------------------------------------------

    @property
    def recorder(self) -> Recorder:
        """The one recorder; tests drive it by hand, the web page lists its targets."""
        return self._recorder

    def start_recording(self, params: RecordingParams, via: Via) -> Segment:
        """Start a recording; raises `RecordingError` saying why not. Sends no input."""
        return self._recorder.start(params, via)

    def stop_recording(self, via: Via) -> Segment:
        """Stop the recording and wait for its files; raises `RecordingError` if none runs."""
        return self._recorder.stop(via)

    def recording_status(self) -> RecordingStatus:
        return self._recorder.status()

    # --- state (Issue #44) ----------------------------------------------------------------------

    def get_state(self) -> StateView:
        """Run the state tree on the newest frame and keep the snapshot for input and decisions.

        The frame is pinned like a screenshot's. Only a visible window gives the snapshot a frame;
        otherwise it holds the probe results alone and cannot be the basis of input."""
        # Probe first: a window minimized after the probe still yields no picture for the tree,
        # and one restored after it is judged on the next call.
        probe = self._eyes.probe()
        frame = self._eyes.latest()
        ref = None if frame is None else frame.meta.ref
        result = GAME_TREE.classify(Scene(probe=probe, frame=frame), ref)
        used = frame if frame is not None and has_picture(result.states) else None
        if used is not None:
            self._eyes.pin(used)
        self._note_frame(frame)
        with self._snapshot_lock:
            snapshot = StateSnapshot(
                snapshot_id=f"{self._run_id}/{self._next_snapshot}",
                run_id=self._run_id,
                ts=self._session.stamp(),
                tree_version=GAME_TREE.version,
                frame=None if used is None else used.meta.ref,
                path=result.path,
                elements=result.elements,
            )
            self._next_snapshot += 1
            self._snapshots[snapshot.snapshot_id] = (snapshot, used)
            while len(self._snapshots) > SNAPSHOTS_KEPT:
                self._snapshots.popitem(last=False)
        return StateView(snapshot=snapshot, frame=used)

    def peek_state(self) -> Peek:
        """Run the state tree on the newest frame for watching (Issue #67): pins no frame, keeps
        no snapshot and leaves the newest frame Claude has seen alone. Reuses the last look while
        neither the probe nor the newest frame changed."""
        probe = self._eyes.probe()
        frame = self._eyes.latest()
        frame_id = None if frame is None else frame.meta.frame_id
        with self._peek_lock:
            if self._peeked is not None and self._peeked[:2] == (probe, frame_id):
                return self._peeked[2]
            started = time.perf_counter_ns()
            ref = None if frame is None else frame.meta.ref
            result = GAME_TREE.classify(Scene(probe=probe, frame=frame), ref)
            tree_ms = (time.perf_counter_ns() - started) / 1e6
            used = frame if frame is not None and has_picture(result.states) else None
            peek = Peek(
                probe=probe,
                frame=used,
                result=result,
                tree_version=GAME_TREE.version,
                tree_ms=tree_ms,
                at_ns=self._now_ns(),
            )
            self._peeked = (probe, frame_id, peek)
            return peek

    @property
    def last_peek(self) -> Peek | None:
        """The last look of `peek_state`, without looking; None before the first."""
        with self._peek_lock:
            return None if self._peeked is None else self._peeked[2]

    def record_decision(
        self,
        kind: DecisionKind,
        snapshot_id: str,
        decision: str,
        reason: str,
        *,
        frames: tuple[int, ...] = (),
        expect: str | None = None,
    ) -> DecisionReceipt:
        """Record a decision that sends no input (wait, node done, hand back, give up)."""
        if kind is DecisionKind.INPUT:
            raise DecisionError("input decisions are recorded by act and act_sequence")
        latest = self._eyes.latest()
        self._note_frame(latest)
        with self._snapshot_lock:
            newest = self._newest_frame
        unseen = [f for f in frames if newest is None or f > newest]
        if unseen:
            raise DecisionError(
                f"frames {unseen} have not been captured in this run (newest: {newest}); cite "
                "frame ids from get_state or screenshot"
            )
        snapshot, snapshot_frame = self._kept(snapshot_id)
        record = self._build(
            kind, snapshot, decision, reason, intent_id=None, frames=frames, expect=expect
        )
        found, missing = self._find_frames(frames, latest)
        to_save = ([] if snapshot_frame is None else [snapshot_frame]) + found
        clip = None
        if kind is DecisionKind.NODE_DONE:
            if missing:
                raise DecisionError(
                    f"frames {missing} are no longer kept, so they cannot be saved as evidence; "
                    "cite frames of kept snapshots (get_state) or recent screenshots, or call "
                    "get_state now and cite its frame. Nothing was recorded."
                )
            clip, note = self._save_node_done(record, to_save)
            saved = True
            self._write(record)
        else:
            # The record first: on a nearly full disk an optional picture must not take the
            # room the record needs.
            self._write(record)
            saved, note = self._save_quietly(to_save)
            if missing:
                saved = False
                note = _joined(note, f"frames {missing} are no longer kept and were not saved")
        return DecisionReceipt(
            decision_id=record.decision_id,
            kind=kind,
            snapshot_id=snapshot_id,
            run_id=self._run_id,
            frames_saved=saved,
            frames_note=note,
            clip_dir=None if clip is None else str(clip.directory),
            clip_frames_before=None if clip is None else clip.before,
            clip_frames_after=None if clip is None else clip.after,
        )

    def _find_frames(
        self, frame_ids: tuple[int, ...], latest: Frame | None
    ) -> tuple[list[Frame], list[int]]:
        """The cited frames still in memory (kept snapshots, pins, the newest frame), and the ids
        of those that are not."""
        with self._snapshot_lock:
            kept = {f.meta.frame_id: f for _, f in self._snapshots.values() if f is not None}
        if latest is not None:
            kept.setdefault(latest.meta.frame_id, latest)
        found: list[Frame] = []
        missing: list[int] = []
        for frame_id in dict.fromkeys(frame_ids):
            frame = kept.get(frame_id)
            if frame is None:
                frame = self._eyes.frame(FrameRef(frame_id=frame_id))
            if frame is None:
                missing.append(frame_id)
            else:
                found.append(frame)
        return found, missing

    def _save_quietly(self, frames: list[Frame]) -> tuple[bool, str | None]:
        """Save `frames` as PNGs; report a failure instead of raising it.

        Any failure, an encoding error included: after an input this runs once the input has
        been sent, and an exception would tell Claude the input failed."""
        try:
            for frame in frames:
                self._store.save_frame(frame)
        except Exception as error:
            return False, f"frames could not be saved under {self._store.run_dir}: {error}"
        return True, None

    def _save_node_done(
        self, record: DecisionRecord, frames: list[Frame]
    ) -> tuple[_SavedClip, str | None]:
        """Save the cited frames and the clip around the decision: `CLIP_BEFORE_S` before it and
        `CLIP_AFTER_S` after it, waiting for the latter. Raises `DecisionError` if that fails.

        Also returns a note when the clip lacks frames before or after the decision (capture
        stopped, or sampling failed), so Claude can tell the user the evidence is thin."""
        event = record.ts
        deadline = event.monotonic_ns + CLIP_AFTER_S * 1_000_000_000
        self._sample_safely()
        while self._now_ns() < deadline:
            self._sleep(min(1 / CLIP_FPS, (deadline - self._now_ns()) / 1e9))
            self._sample_safely()  # the sampler thread does it too; the ring drops duplicates
        clip = self._recent.between(
            max(0, event.monotonic_ns - CLIP_BEFORE_S * 1_000_000_000), deadline
        )
        before = sum(f.ts.monotonic_ns <= event.monotonic_ns for f in clip)
        saved = _SavedClip(Path(), before, len(clip) - before)
        try:
            for frame in frames:
                self._store.save_frame(frame)
            saved = replace(saved, directory=self._store.save_clip(record.decision_id, clip, event))
        except (OSError, RuntimeError) as error:
            raise DecisionError(
                f"the evidence of this node_done cannot be saved under {self._store.run_dir} "
                f"({error}); nothing was recorded. Tell the user."
            ) from error
        gaps = [
            side for side, count in (("before", saved.before), ("after", saved.after)) if count == 0
        ]
        note = (
            f"the clip has no frames {' or '.join(gaps)} the decision (capture stopped or "
            "sampling failed); only the cited frames show the node. Tell the user."
            if gaps
            else None
        )
        return saved, note

    def _note_frame(self, frame: Frame | None) -> None:
        if frame is None:
            return
        with self._snapshot_lock:
            if self._newest_frame is None or frame.meta.frame_id > self._newest_frame:
                self._newest_frame = frame.meta.frame_id

    def _kept(self, snapshot_id: str) -> tuple[StateSnapshot, Frame | None]:
        """A kept snapshot and its frame."""
        with self._snapshot_lock:
            snapshot = self._snapshots.get(snapshot_id)
        if snapshot is None:
            raise DecisionError(
                f"snapshot {snapshot_id} is unknown or expired (the last {SNAPSHOTS_KEPT} are "
                "kept); call get_state and decide again"
            )
        return snapshot

    def _record(
        self,
        kind: DecisionKind,
        snapshot: StateSnapshot,
        decision: str,
        reason: str,
        *,
        intent_id: str | None,
        frames: tuple[int, ...] = (),
        expect: str | None = None,
        decider: Issuer = Issuer.CLAUDE,
    ) -> DecisionRecord:
        """Build and write one decision record; raise `DecisionError` if either fails."""
        record = self._build(
            kind,
            snapshot,
            decision,
            reason,
            intent_id=intent_id,
            frames=frames,
            expect=expect,
            decider=decider,
        )
        self._write(record)
        return record

    def _build(
        self,
        kind: DecisionKind,
        snapshot: StateSnapshot,
        decision: str,
        reason: str,
        *,
        intent_id: str | None,
        frames: tuple[int, ...] = (),
        expect: str | None = None,
        decider: Issuer = Issuer.CLAUDE,
    ) -> DecisionRecord:
        """A decision record, not yet written; raise `DecisionError` if it is invalid."""
        try:
            record = DecisionRecord(
                decision_id=f"decision-{uuid.uuid4().hex[:12]}",
                ts=self._session.stamp(),
                decider=decider,
                kind=kind,
                intent_id=intent_id,
                snapshot=snapshot,
                decision=decision,
                reason=reason,
                expect=expect,
                frames=tuple(FrameRef(frame_id=frame_id) for frame_id in frames),
            )
        except ValidationError as error:
            raise DecisionError(f"invalid decision: {error}") from error
        return record

    def _write(self, record: DecisionRecord) -> None:
        try:
            self._decisions.append(record)
        except OSError as error:
            raise DecisionError(
                f"the decision log cannot be written ({error}); nothing was sent. Tell the user."
            ) from error

    def emergency_stop(self, actor: Actor, detail: str = "") -> None:
        """Trip the stop. The user's physical key clears it; `clear_emergency_stop` only some."""
        self._controller.emergency_stop(actor, detail[:_MAX_DETAIL])

    def clear_emergency_stop(self, consent: str, reason: str) -> ClearResult:
        """Clear the stop for Claude with the user's consent (Issue #101).

        Only the `clear_stop` route calls this; no MCP tool does. The input controller decides and
        records: see `InputController.clear_with_consent`."""
        return self._controller.clear_with_consent(consent, reason)

    # --- input (Issue #27) ----------------------------------------------------------------------

    def acquire_input(self, duration_s: float | None = None) -> InputStatus:
        """Take the input lease for Claude; raises `LeaseDeniedError` saying why not.

        The guard looks at the newest frame for the new lease before this returns: while the
        target plate is up, or the portrait glows from a fight, the lease is revoked at once and
        refused with `engaged` (Issues #56 and #134)."""
        with self._lease_lock:
            self._lease = self._controller.acquire_lease(Issuer.CLAUDE, duration_s)
            lease = self._lease
        reason = self._check_lease(lease, blind_check=False)
        if reason is not None:
            raise LeaseDeniedError(reason, "taken back at once by the workbench's guard")
        return self.input_status()

    def release_input(self) -> InputStatus:
        """Give Claude's lease back, releasing anything still held. Harmless without one."""
        with self._lease_lock:
            if self._lease is not None:
                self._controller.release_lease(self._lease)
                self._lease = None
        return self.input_status()

    def focus_game(self) -> FocusToolResult:
        """Bring the game to the foreground with Claude's lease (the `focus_game` tool)."""
        with self._act_lock:
            with self._lease_lock:
                lease = self._lease or _NO_LEASE
            report = self._focus(lease, automatic=False)
            return FocusToolResult(**report.model_dump(), input=self.input_status())

    def _focus(self, lease: Lease, *, automatic: bool) -> FocusReport:
        """Ask the controller to focus the game; beep when the user has to do it."""
        result = self._controller.focus_game(lease)
        self._last_focus = (result, automatic, self._now_ns())
        if result.reason in (Reason.FOCUS_FAILED, Reason.GAME_MINIMIZED):
            with contextlib.suppress(Exception):  # a missing sound must not stop anything
                self._alert()
        match result.outcome:
            case (
                AuditOutcome.EXECUTED
                | AuditOutcome.REJECTED
                | AuditOutcome.FAILED
                | AuditOutcome.ABORTED
            ) as outcome:
                pass
            case other:  # focus_game returns no other outcome
                raise AssertionError(f"unexpected outcome {other}")
        reason = None if result.reason is None else result.reason.value
        return FocusReport(
            outcome=outcome,
            reason=reason,
            detail=result.detail,
            hint=hint_for(reason),
            method=None if result.method is None else result.method.value,
            tried=[method.value for method in result.tried],
        )

    def _focus_if_behind(self, lease: Lease) -> FocusReport | None:
        """Focus the game once before an action if it is behind and the lease is held."""
        window = self._eyes.probe().window
        if window is None or window.foreground or not self._controller.holds_lease(lease):
            return None  # the controller refuses the action with the reason itself
        return self._focus(lease, automatic=True)

    def act(
        self,
        action: Action,
        snapshot_id: str,
        decision: str,
        reason: str,
        observe_after_ms: int,
        expect: str | None = None,
    ) -> ActResult:
        """Record the decision, then run one action or timed sequence for Claude, then look at
        what changed. The snapshot's frame is the frame the input is based on.

        Raises `DecisionError`, sending nothing, when the snapshot is unknown or has no frame, or
        the decision record cannot be written. Calls run one after another: a second call waits
        until the first has finished observing.
        """
        with self._act_lock:
            snapshot, frame = self._kept(snapshot_id)
            if snapshot.frame is None or frame is None:
                states = " > ".join(snapshot.states) or "unknown"
                raise DecisionError(
                    f"snapshot {snapshot_id} has no frame (window: {states}), so no input can "
                    "be based on it; ask the user to bring the game window back, then get_state"
                )
            # The lease is taken before the record is written: if it is released or replaced
            # meanwhile, the controller refuses this one instead of running on the new lease.
            with self._lease_lock:
                lease = self._lease or _NO_LEASE
            intent_id = f"claude-{uuid.uuid4().hex[:12]}"
            record = self._record(
                DecisionKind.INPUT, snapshot, decision, reason, intent_id=intent_id, expect=expect
            )
            return self._act(action, lease, intent_id, frame, record, observe_after_ms)

    def read_gear(self) -> GearReport:
        """Open the inventory, read the details of the worn items that give skills, and close it
        again (Issue #267). Every input goes through `act`, so it needs Claude's lease."""
        if not self._gear_lock.acquire(blocking=False):
            return not_read("a round is running already")
        try:
            if self._gear_recognizer is None:
                if self._load_recognizer is None:
                    return not_read("the workbench was started without the text recogniser")
                try:
                    self._gear_recognizer = self._load_recognizer()
                except Exception as error:  # a missing group or model; the workbench goes on
                    return not_read(f"no text recogniser: {type(error).__name__}: {error}")
            recognizer = self._gear_recognizer
            sight = Sight(read_inventory, lambda frame: read_details(frame, recognizer))
            return read_worn(RoundHands(self), sight)
        finally:
            self._gear_lock.release()

    def rest(self, seconds: float) -> None:
        """Wait, in tests without waiting."""
        self._sleep(seconds)

    def _act(
        self,
        action: Action,
        lease: Lease,
        intent_id: str,
        frame: Frame,
        record: DecisionRecord,
        observe_after_ms: int,
    ) -> ActResult:
        based_on = frame.meta.ref
        intent = ActionIntent(
            intent_id=intent_id,
            ts=self._session.stamp(),
            issuer=Issuer.CLAUDE,
            based_on=based_on,
            action=action,
        )
        focus = self._focus_if_behind(lease)
        before = self._eyes.latest()
        result = self._controller.execute(intent, lease)
        after = None
        change = None
        note: str | None = None
        if result.outcome is AuditOutcome.REJECTED:
            note = "nothing was sent"
        else:
            if observe_after_ms > 0:
                self._sleep(observe_after_ms / 1000)
            after = self._eyes.latest()
            self._note_frame(after)
            if before is None or after is None:
                note = "no frame to compare: capture has no picture"
            else:
                try:
                    change = changed_regions(
                        before.pixels,
                        after.pixels,
                        from_frame=before.meta.frame_id,
                        to_frame=after.meta.frame_id,
                    )
                except ValueError as error:
                    note = str(error)
                if after.meta.frame_id == before.meta.frame_id:
                    note = "no newer frame arrived: the picture may be frozen"
        match result.outcome:
            case AuditOutcome.EXECUTED | AuditOutcome.REJECTED | AuditOutcome.ABORTED as outcome:
                pass
            case other:  # execute() returns no other outcome
                raise AssertionError(f"unexpected outcome {other}")
        reason = None if result.reason is None else result.reason.value
        # After the input, so saving adds no delay between the decision and the input.
        frames_saved, frames_note = self._save_quietly([frame])
        return ActResult(
            outcome=outcome,
            reason=reason,
            detail=result.detail,
            hint=hint_for(reason),
            intent_id=result.intent_id,
            decision_id=record.decision_id,
            snapshot_id=record.snapshot.snapshot_id,
            based_on_frame=based_on.frame_id,
            steps_done=result.steps_done,
            before_frame=None if before is None else before.meta.frame_id,
            after_frame=None if after is None else after.meta.frame_id,
            change=change,
            change_note=note,
            frames_saved=frames_saved,
            frames_note=frames_note,
            focus=focus,
            input=self.input_status(),
        )

    def _why_no_frame(self) -> str:
        probe = self._eyes.probe()
        if not probe.running:
            return "no picture: the game is not running"
        if probe.window is None:
            return "no picture: the game has no window yet"
        if probe.window.geometry is None:
            return "no picture: the game window is minimized"
        error = self._eyes.view().stats.last_error
        return f"no picture yet: capture is starting (last error: {error or 'none'})"


def running_commit() -> str:
    """Which code this is, for the status and for evidence in pull requests."""
    try:
        result = subprocess.run(
            ["git", "describe", "--always", "--dirty", "--exclude=*"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except OSError, subprocess.SubprocessError:
        return "unknown"
    return result.stdout.strip() or "unknown"


@dataclass(frozen=True, slots=True)
class _SavedClip:
    directory: Path
    before: int
    after: int


def _joined(first: str | None, second: str) -> str:
    return second if first is None else f"{first}; {second}"


def beep() -> None:
    """The warning sound of Windows (Issue #39); nothing elsewhere."""
    if sys.platform == "win32":
        import winsound

        winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)


def _consent_clear(clear: ConsentClear | None, ago_s: float | None) -> ConsentClearStatus | None:
    if clear is None:
        return None
    return ConsentClearStatus(
        cause=str(clear.cause),
        consent=clear.consent,
        reason=clear.reason,
        ago_s=round(ago_s or 0.0, 1),
    )


def _pending_release(pending: PendingRelease | None) -> PendingReleaseStatus | None:
    if pending is None:
        return None
    return PendingReleaseStatus(
        keys=(*map(name_of, pending.keys), *(f"{button} button" for button in pending.buttons)),
        reason=pending.reason.value,
        error=pending.error,
        for_s=round(pending.for_s, 1),
        tries=pending.tries,
    )


def _lease_end(end: LeaseEnd | None, ago_s: float | None) -> LeaseEndStatus | None:
    if end is None:
        return None
    return LeaseEndStatus(
        holder=end.holder,
        outcome=end.outcome.value,
        reason=end.reason.value,
        actor=end.actor.value,
        detail=end.detail,
        ago_s=round(ago_s or 0.0, 1),
        frame_id=end.frame_id,
    )


def _disk_free(path: Path) -> int:
    return shutil.disk_usage(path).free


def _existing(path: Path) -> Path:
    """`path`, or its nearest parent that exists: the frames root appears with the first frame."""
    while not path.exists() and path.parent != path:
        path = path.parent
    return path


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 1)


class RoundHands:
    """The workbench as the round through the inventory uses it (`gear_round.Hands`)."""

    def __init__(self, workbench: Workbench) -> None:
        self._workbench = workbench

    def look(self) -> Look:
        view = self._workbench.get_state()
        return Look(view.snapshot.snapshot_id, view.snapshot.states, view.frame)

    def act(self, action: Action, look: Look, decision: str, reason: str) -> str | None:
        try:
            result = self._workbench.act(action, look.snapshot_id, decision, reason, OBSERVE_MS)
        except DecisionError as error:
            return str(error)
        if result.outcome is AuditOutcome.EXECUTED:
            return None
        return ": ".join(part for part in (result.reason, result.detail, result.hint) if part)

    def wait(self, seconds: float) -> None:
        self._workbench.rest(seconds)
