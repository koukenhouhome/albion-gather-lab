"""The status snapshot that `get_status` returns and the status page shows (Issue #7, decision 11).

One model for both, so Claude and the user never see different answers.
"""

from typing import Literal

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


class InputStatus(_Status):
    emergency_stopped: bool
    clear_stop_with: Literal["physical Pause key, pressed by the user"] = (
        "physical Pause key, pressed by the user"
    )
    """The only way to clear the stop. There is no tool, page or request that does it."""
    lease_holder: Issuer | None
    """Who holds the input lease of this workbench process (leases do not cross processes)."""
    lease_left_s: float | None
    monitor_alive: bool
    """Whether the keyboard and mouse hooks run; without them the Pause key goes unseen."""
    since_human_input_s: float | None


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


class WorkbenchStatus(_Status):
    game: GameStatus
    capture: CaptureStatus
    input: InputStatus
    recording: RecordingStatus
    service: ServiceStatus
