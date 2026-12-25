"""Safety settings of the input layer and the limits no setting can raise (Issue #6, decisions 1-8).

Defaults are written here, in code. A `SafetyConfig` may tighten them; it may never raise the rate
above `HARD_RATE_LIMIT_PER_S`, and the controller enforces that cap separately in any case.
"""

from dataclasses import dataclass
from typing import Final

from agl_contracts import MAX_HOLD_MS

HARD_RATE_LIMIT_PER_S: Final = 30
"""Actions per second that no configuration can exceed (decision 3)."""

MAX_LEASE_S: Final = 300.0
"""Longest lease one request may ask for (decision 4)."""

VK_PAUSE: Final = 0x13
VK_END: Final = 0x23


@dataclass(frozen=True, slots=True)
class HotKey:
    """The emergency stop key, as the keyboard hook sees it (decision 1)."""

    vk: int
    """Virtual-key code the hook matches."""
    scan_code: int
    """Scan code the input layer refuses to send, so no program can press the key through it."""
    ctrl: bool = False
    alt: bool = False
    name: str = ""


PAUSE: Final = HotKey(vk=VK_PAUSE, scan_code=0x45, name="Pause")
"""Default emergency stop key; the user confirmed kou-01's keyboard has it (2026-12-15)."""
CTRL_ALT_END: Final = HotKey(vk=VK_END, scan_code=0x4F, ctrl=True, alt=True, name="Ctrl+Alt+End")
"""For keyboards without a Pause key."""


@dataclass(frozen=True, slots=True)
class SafetyConfig:
    """Tunable safety settings. Every default comes from Issue #6's decisions."""

    rate_per_s: float = 10.0
    """Token bucket refill rate (decision 3)."""
    burst: int = 20
    """Token bucket capacity (decision 3)."""
    lease_s: float = 30.0
    """Default lease term; every input renews it (decision 4)."""
    human_quiet_s: float = 2.0
    """A lease is granted only if no human input arrived for this long (decision 2)."""
    hotkey: HotKey = PAUSE
    frame_max_age_s: float = 30.0
    """The frame an intent is based on may be at most this old (decision 7)."""
    latest_frame_max_age_s: float = 0.5
    """The newest frame must be at most this old to compare against (decision 7)."""
    target_region_px: int = 48
    """Side of the square around a target point that must not have changed (decision 7)."""
    target_change_threshold: float = 8.0
    """Largest allowed mean absolute grey-level difference, 0-255 (decision 7)."""
    max_hold_s: float = MAX_HOLD_MS / 1000
    """The watchdog releases a key or button held longer than this (decision 8)."""
    echo_timeout_s: float = 1.0
    """The hook must see our own input within this time, or the stop trips (decision 8)."""
    release_retry_s: float = 0.25
    """How often a release that could not be sent is sent again (Issue #165)."""
    release_timeout_s: float = 10.0
    """The stop trips when a release has failed for this long (Issue #165). As long as a key may
    be held at all; a prompt on the secure desktop, the likeliest cause, is often gone sooner."""
    cursor_settle_s: float = 0.1
    """How long a move may take to reach its target pixel before the action is aborted."""
    focus_settle_s: float = 0.5
    """How long each way of focusing the game may take to make it the foreground window
    (Issue #39)."""
    consent_quiet_s: float = 3.0
    """Clearing the stop with the user's consent needs this long without human input, so the
    user's hands are off the keyboard and mouse (Issue #101)."""

    def __post_init__(self) -> None:
        if not 0 < self.rate_per_s <= HARD_RATE_LIMIT_PER_S:
            raise ValueError(f"rate_per_s must be in (0, {HARD_RATE_LIMIT_PER_S}]")
        if not 1 <= self.burst <= HARD_RATE_LIMIT_PER_S:
            raise ValueError(f"burst must be in [1, {HARD_RATE_LIMIT_PER_S}]")
        if not 0 < self.lease_s <= MAX_LEASE_S:
            raise ValueError(f"lease_s must be in (0, {MAX_LEASE_S}]")
        if self.human_quiet_s < 0 or self.consent_quiet_s < 0 or self.frame_max_age_s <= 0:
            raise ValueError("time limits must be positive")
        if not 0 < self.cursor_settle_s <= 1:
            raise ValueError("cursor_settle_s must be in (0, 1]")
        if not 0 < self.focus_settle_s <= 2:
            raise ValueError("focus_settle_s must be in (0, 2]")
        if not 0 < self.release_retry_s <= 1:
            raise ValueError("release_retry_s must be in (0, 1]")
        if not 0 < self.release_timeout_s <= 10:
            raise ValueError("release_timeout_s must be in (0, 10]")
        if self.latest_frame_max_age_s <= 0 or self.echo_timeout_s <= 0:
            raise ValueError("time limits must be positive")
        if not 0 < self.max_hold_s <= MAX_HOLD_MS / 1000:
            raise ValueError(f"max_hold_s must be in (0, {MAX_HOLD_MS / 1000}]")
        if self.target_region_px < 1 or self.target_change_threshold < 0:
            raise ValueError("target region and threshold must be positive")
