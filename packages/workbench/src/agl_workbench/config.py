"""Where the workbench listens and the secret its MCP endpoint asks for (Issue #7)."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

HOST: Final = "127.0.0.1"
"""Loopback only, and not configurable: nothing on the network may reach the workbench."""
DEFAULT_PORT: Final = 18765
"""Fixed: the MCP proxy, the command-line clients (`record`, `clear_stop`) and
`.claude/launch.json` name it, and holding it is what keeps the workbench to one instance. Two
would each have an emergency stop, and one press of Pause would trip the one and clear the other.

Above 15000 on purpose: kou-01 hands out dynamic ports from 1024 to 15000, and Hyper-V reserves
changing blocks of that range, 8765 among them (measured for Issue #7)."""
TOKEN_ENV: Final = "AGL_WORKBENCH_TOKEN"
MIN_TOKEN_LENGTH: Final = 32
BACKUP_ROOT_ENV: Final = "AGL_BACKUP_ROOT"
RECORDINGS_ROOT_ENV: Final = "AGL_RECORDINGS_ROOT"
"""Where database backups go, best on another disk (Issue #137). Optional."""


class ConfigError(RuntimeError):
    """The workbench cannot start with these settings."""


@dataclass(frozen=True, slots=True)
class WorkbenchConfig:
    token: str = field(repr=False)
    """Bearer token of the MCP endpoint. Kept out of `repr` so it never lands in a log."""
    data_root: Path
    port: int = DEFAULT_PORT
    backup_root: Path | None = None
    """None: the workbench runs, but makes no database backups and says so."""
    recordings_root: Path | None = None
    """Where recordings go instead of the data directory. A recording on the same hard disk as the
    decision log makes keys late: each waits for its record to be on the disk (Issue #141)."""

    def __post_init__(self) -> None:
        if len(self.token) < MIN_TOKEN_LENGTH:
            raise ConfigError(f"{TOKEN_ENV} must have at least {MIN_TOKEN_LENGTH} characters")
        if not all("!" <= char <= "~" for char in self.token):
            raise ConfigError(f"{TOKEN_ENV} must be printable ASCII without spaces")

    @property
    def screenshot_dir(self) -> Path:
        return self.data_root / "screenshots"

    @property
    def audit_dir(self) -> Path:
        return self.data_root / "audit"

    @property
    def owner_marker(self) -> Path:
        """Names the process owning game input (Issue #29, ADR 0013)."""
        return self.data_root / "input-owner.json"

    @property
    def decisions_dir(self) -> Path:
        return self.data_root / "decisions"

    @property
    def fights_dir(self) -> Path:
        """What the counterattack rules would have done, one file a day (Issue #139)."""
        return self.data_root / "fights"

    @property
    def authorisations_dir(self) -> Path:
        """When the user allowed fighting, where and for how long (Issue #210)."""
        return self.data_root / "authorisations"

    @property
    def frames_dir(self) -> Path:
        """Frames cited by decisions and clips around `node_done` (Issue #55)."""
        return self.data_root / "frames"

    @property
    def recordings_dir(self) -> Path:
        """Lossless recordings, one directory per source and segment (Issue #68)."""
        return self.recordings_root or self.data_root / "recordings"

    @property
    def flags_dir(self) -> Path:
        """Frames the user marked as misjudged, one directory per run (Issue #79)."""
        return self.data_root / "flags"

    @property
    def database_dir(self) -> Path:
        """The database and its pictures (Issue #137, ADR 0014)."""
        return self.data_root / "db"

    @property
    def avatars_dir(self) -> Path:
        """The avatar baselines, one picture and one record each (Issue #134)."""
        return self.data_root / "avatars"

    @property
    def zones_dir(self) -> Path:
        """The pictures of the zones the workbench has learned (Issue #92)."""
        return self.data_root / "zones"

    @property
    def hosts(self) -> tuple[str, ...]:
        """The `Host` values a local client sends; anything else is DNS rebinding."""
        return (f"{HOST}:{self.port}", f"localhost:{self.port}")

    @property
    def origins(self) -> tuple[str, ...]:
        """The `Origin` values our own pages send; anything else is another site."""
        return tuple(f"http://{host}" for host in self.hosts)


def config_from_env() -> WorkbenchConfig:
    """Read the token and the data directory; say what to do if one is missing."""
    token = os.environ.get(TOKEN_ENV, "")
    if not token:
        raise ConfigError(
            f"{TOKEN_ENV} is not set. Set it once as a user environment variable, then restart "
            "the terminal and the Claude app (docs/WORKBENCH.md)."
        )
    root = os.environ.get("AGL_DATA_ROOT")
    if not root:
        raise ConfigError("AGL_DATA_ROOT is not set; it names the data directory (ADR 0006)")
    backup = os.environ.get(BACKUP_ROOT_ENV)
    recordings = os.environ.get(RECORDINGS_ROOT_ENV)
    if recordings and not Path(recordings).is_absolute():
        raise ConfigError(f"{RECORDINGS_ROOT_ENV} must be an absolute path, not {recordings}")
    return WorkbenchConfig(
        token=token,
        data_root=Path(root),
        backup_root=Path(backup) if backup else None,
        recordings_root=Path(recordings) if recordings else None,
    )
