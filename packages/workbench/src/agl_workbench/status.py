"""The status snapshot that `get_status` returns and the status page shows (Issue #7, decision 11).

One model for both, so Claude and the user never see different answers. The diagnosis fields of
Issue #77 (how the last lease ended, whether the audit log can be written, the frames' disk use)
are here for the same reason.
"""

from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

from agl_contracts import ClientGeometry, Issuer


class _Status(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class GameStatus(_Status):
    running: bool
    """Whether the game process exists, even without a window yet."""
    window_found: bool
    foreground: bool
    minimized: bool
    client_area: ClientGeometry | None
    """Where the client area is on screen, in physical pixels; None without a visible window."""
    scale: float | None
    """Display scale of the game's monitor, e.g. 1.0 at 100 %."""


class CaptureStatus(_Status):
    running: bool
    backend: str
    fps: float | None
    """Frames received per second over the last two seconds; None when not measured yet."""
    latest_frame_id: int | None
    latest_frame_age_ms: int | None
    rejected: int
    """Frames of the current capture that could not be cropped to the client area."""
    last_error: str | None


class LeaseEndStatus(_Status):
    """How the last lease ended without its holder giving it back (Issue #77)."""

    holder: Issuer
    outcome: str
    """`revoked`, `paused` (human input) or `expired`."""
    reason: str
    """E.g. `engaged`, `guard_blind`, `human_input`, `emergency_stop`, `lease_expired`."""
    actor: str
    detail: str
    ago_s: float
    frame_id: int | None
    """The frame the guard judged, else the newest frame at that moment."""


class FocusStatus(_Status):
    """The last time this workbench brought the game to the foreground, or tried (Issue #39)."""

    outcome: str
    """`executed` (the game is in front), `rejected`, `failed` (Windows kept another window in
    front) or `aborted`."""
    reason: str | None
    method: str | None
    """`set_foreground_window` or `attach_thread_input`; None if it was in front already."""
    automatic: bool
    """Whether `act` did it on its own, rather than the `focus_game` tool."""
    detail: str
    ago_s: float


class ConsentClearStatus(_Status):
    """The last time Claude cleared the stop with the user's consent (Issue #101)."""

    cause: str
    """What had tripped the stop, e.g. `system/startup` or `claude/requested`."""
    consent: str
    """The user's words, as Claude passed them on."""
    reason: str
    ago_s: float


class PendingReleaseStatus(_Status):
    """Keys and mouse buttons that are still down because Windows did not accept their release
    (Issue #165). The input layer keeps trying; meanwhile there is no lease and no input."""

    keys: tuple[str, ...]
    """Key names as the tools take them (`w`), or scan codes (`0x56`); buttons as `left button`."""
    reason: str
    """Why they had to be released, e.g. `human_input`, `requested`."""
    error: str
    for_s: float
    tries: int


PAUSE_ONLY: Final = "physical Pause key, pressed by the user"
PAUSE_OR_CONSENT: Final = "physical Pause key, or clear_stop with the user's consent"


GUARD_SILENT_S: Final = 1.0


class InputStatus(_Status):
    emergency_stopped: bool
    clear_stop_with: Literal[
        "physical Pause key, pressed by the user",
        "physical Pause key, or clear_stop with the user's consent",
    ] = PAUSE_ONLY
    """How the stop that is on can be cleared. No MCP tool and no page does it (Issue #101)."""
    stop_cause: str | None = None
    """What tripped the stop while it is on, e.g. `system/startup`, `claude/requested`,
    `user/hotkey`, `user/requested` (the web button)."""
    last_consent_clear: ConsentClearStatus | None = None
    """The last time the stop was cleared with the user's consent; None if never in this run."""
    lease_holder: Issuer | None
    """Who holds the input lease of this workbench process (leases do not cross processes)."""
    lease_left_s: float | None
    monitor_alive: bool
    """Whether the keyboard and mouse hooks run; without them the Pause key goes unseen."""
    guard_looked_ago_s: float | None = None
    """How long ago the workbench's guard finished a check, with or without a lease to check; None
    before the first. It does so several times a second: more than `GUARD_SILENT_S` means that
    it is stuck or gone (Issue #140)."""
    since_human_input_s: float | None
    last_lease_end: LeaseEndStatus | None
    """None while no lease of this run has been taken away."""
    audit_problem: str | None
    """Why the input audit log cannot be written; None when it can. While set, no lease and no
    input until the log is repaired and the workbench restarted (Issue #50)."""
    last_focus: FocusStatus | None = None
    """The last attempt to bring the game to the foreground; None before the first."""
    pending_release: PendingReleaseStatus | None = None
    """What is still held down against our will; None normally. The user can fix it by pressing
    the key once themselves."""


class StorageStatus(_Status):
    """Disk use of the frames decisions cite (Issue #55) and the room left (Issue #77)."""

    frames_dir: str
    frames_measured_ago_s: float | None
    """When `frames_bytes` was measured; None before the first measurement has finished."""
    frames_bytes: int | None
    """Everything under the frames root; measured at most once a minute, off the request path.
    None before the first measurement or when the root cannot be read."""
    frames_limit_bytes: int
    """Above this, old runs are deleted when the workbench starts."""
    disk_free_bytes: int | None
    """Free space on the drive of the frames root; None if it cannot be read."""


NO_BACKUP_ROOT: Final = "AGL_BACKUP_ROOT is not set"


class DatabaseStatus(_Status):
    """The local database (Issue #137). Nothing else in the workbench depends on it."""

    state: Literal["opening", "ready", "unavailable", "closed"]
    path: str
    schema_version: int | None
    problem: str | None
    """Why the database cannot be used, or the last write that failed; None when all went well."""
    waiting: int
    """Jobs in the queue."""
    dropped: int
    """Jobs refused in this run: the queue was full, or there was no database."""
    failed: int
    """Jobs that ran and failed; their rows are lost."""
    last_backup: str | None
    """The newest backup when this workbench started, the one it made then included."""
    backup_problem: str | None
    """Why the workbench could not back up when it started."""


class ArchiveStatus(_Status):
    """The archive of creatures (Issue #127). Nothing else in the workbench depends on it."""

    confirmed: int
    candidates: int
    encounters: int
    """How many began in this run."""
    names_problem: str | None
    """Why names cannot be read, e.g. that the `ocr` group is not installed: new creatures then stay
    candidates. None while all is well."""
    pictures_full: bool
    """The archive keeps no more pictures; its limit is reached."""
    dropped: int
    """Looks lost because the archive fell behind."""
    problem: str | None
    """The last look that failed; None when none did."""


class ZoneStatus(_Status):
    """Which zone the player is in, read off the line under the minimap (Issue #92)."""

    name: str | None
    """As the game writes it; None while unknown."""
    tier: int | None
    confidence: float
    source: str | None
    """`picture` (like a kept picture) or `ocr` (just learned by the text recogniser)."""
    unknown_because: str | None
    """`not_shown`, `confirming`, `learning`, `not_read`, `too_alike`, `no_ocr`
    (`agl_contracts.ZoneProblem`), or `no_picture`: no new frame lately."""
    text: str
    """What the last look read, believed or not."""
    age_s: float | None
    """How old the frame of the last look is; None before the first."""
    ocr_problem: str | None
    """Why zones without a picture cannot be read; None while they can, or none has come up."""
    problem: str | None
    """The last look's failure; None while the looks work."""


class ServiceStatus(_Status):
    commit: str
    """`git describe` of the running code, or "unknown"."""
    uptime_s: float
    pid: int


class Segment(_Status):
    """One recording, running or finished (Issue #68)."""

    directory: str
    target: str
    note: str | None
    source: str
    session: str
    segment: str
    fps: int
    max_duration_s: int
    started_via: str
    elapsed_s: float
    frames_written: int
    frames_dropped: int
    """Frames the encoder could not keep up with; dropped instead of slowing capture down."""
    stop_reason: str | None
    """None while it records."""
    stop_detail: str | None


class RecordingStatus(_Status):
    active: Segment | None
    """The recording in progress; at most one at a time."""
    last: Segment | None
    """The most recent finished recording of this run, so its stop reason stays visible."""


class AgentStatus(_Status):
    """The rule agent hosted by the workbench (Issue #89, ADR 0013)."""

    available: bool
    """Whether it can start: the workbench loaded with a node detector."""
    unavailable_reason: str | None
    task: str | None
    """The task's name, running or last; None before the first run."""
    outcome: str | None
    """`running`, or how the last run ended: `finished`, `stopped`, `lost_input`, `denied`,
    `crashed`."""
    reason: str | None
    """For `lost_input` and `denied`: why, e.g. `engaged`, `human_input`, `emergency_stop`."""
    detail: str
    running: bool
    elapsed_s: float | None
    """How long the run has lasted, or lasted."""
    mode: str | None
    """The state machine's mode: `seek`, `approach`, `detour`, `gather`, `wait`, `finished`; with
    self-defence also `hold`, `fight`, `settle`; `hands_off` while it waits for the user to let go
    of the keyboard and mouse, `regrowth` while it waits for a node to come back."""
    nodes_done: int
    """Nodes the agent judged used up in this run."""
    self_defence: bool
    """Whether this run may strike back when attacked (Issue #140)."""
    fights_only: bool
    """Whether this run looks for creatures and gathers nothing (Issue #241)."""
    fights: int
    """Fights in this run, one more for every further creature struck back at in one of them; the
    run has a limit."""
    run_minutes: int | None
    """How long this run goes on gathering on the spot; None: until no node is in view."""
    weight: int | None
    """The per cent of what the character can carry, as the run last read it; None when it cannot
    be read."""
    ended_by: str | None
    """Why the agent itself ended the run; starts with the rule's name, e.g. `bag_full`."""
    self_defence_locked: str | None
    """Why no run can be started with self-defence at all; None unless it is locked."""
    evidence_problem: str | None
    """The last failure to save the frames or clip of an agent decision; the record stays."""


class AuthorisationStatus(_Status):
    """The user's authorisation to fight (Issue #210): the one in force, or the last one of this
    run. It is one condition of several: see `agent.self_defence_locked`."""

    standing: Literal["allowed", "suspended", "none"]
    """`suspended`: in force, but the map cannot be read right now."""
    map: str | None = None
    minutes: int | None = None
    left_s: float | None = None
    given_by: Literal["web", "conversation"] | None = None
    no_players: bool = False
    """The user said that no player can be attacked on this map."""
    end: str | None = None
    """How it ended: `time_up`, `other_map`, `left_game`, `map_unread`, `withdrawn`,
    `knocked_down`. None while
    it is in force, and just after its time was up."""


class WorkbenchStatus(_Status):
    game: GameStatus
    capture: CaptureStatus
    input: InputStatus
    agent: AgentStatus
    recording: RecordingStatus
    storage: StorageStatus
    database: DatabaseStatus | None = None
    """None only in tests: `python -m agl_workbench` always has one."""
    zone: ZoneStatus
    authorisation: AuthorisationStatus
    archive: ArchiveStatus | None = None
    """None without a database."""
    service: ServiceStatus


def guard_silent(status: WorkbenchStatus) -> str | None:
    """Why the guard is not at work, for the pages; None while it is, or has only just started."""
    ago = status.input.guard_looked_ago_s
    if ago is None:
        up_s = status.service.uptime_s
        return None if up_s <= GUARD_SILENT_S else f"启动 {up_s:.0f} 秒了还没有检查成功过"
    return None if ago <= GUARD_SILENT_S else f"上次检查在 {ago:.0f} 秒前"


_BUTTONS: Final = {
    "left button": "鼠标左键",
    "right button": "鼠标右键",
    "middle button": "鼠标中键",
}


def stuck_names(pending: PendingReleaseStatus) -> str:
    return "、".join(_BUTTONS.get(key, key.upper()) for key in pending.keys)


def stuck_text(pending: PendingReleaseStatus) -> str:
    """What the pages say about a key that cannot be released (Issue #165)."""
    names = stuck_names(pending)
    return f"{names} 还按着，松不开，请自己按一下 {names}"
