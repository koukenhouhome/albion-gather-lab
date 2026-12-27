"""Start the workbench: `uv run python -m agl_workbench` (docs/WORKBENCH.md)."""

import argparse
import contextlib
import socket
import sys
from collections.abc import Sequence
from functools import partial

import uvicorn

from agl_agent.ocr import load_recognizer
from agl_io.input import AuditLog, SafetyConfig
from agl_io.input.win32 import open_input_controller
from agl_io.window import default_system
from agl_workbench.authorisation import AuthorisationLog
from agl_workbench.config import HOST, ConfigError, WorkbenchConfig, config_from_env
from agl_workbench.db.database import Database
from agl_workbench.db.files import DatabaseFiles
from agl_workbench.decisions import DecisionLog
from agl_workbench.detector import node_detector
from agl_workbench.evidence import KEEP_MARKER, SIZE_LIMIT_BYTES, clean_up
from agl_workbench.eyes import Eyes
from agl_workbench.service import Workbench, running_commit
from agl_workbench.web import create_app


def bind(port: int) -> socket.socket:
    """Take the port on loopback, for ourselves alone.

    Done before anything starts, so a second workbench fails without touching hooks or capture.
    Windows lets another program share a port opened with SO_REUSEADDR (uvicorn's default);
    SO_EXCLUSIVEADDRUSE forbids it.
    """
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        listener.bind((HOST, port))
    except OSError as error:
        listener.close()
        raise ConfigError(
            f"cannot listen on {HOST}:{port} ({error}). Either a workbench is already running, "
            "or Windows reserved the port: netsh interface ipv4 show excludedportrange tcp"
        ) from error
    return listener


def open_workbench(config: WorkbenchConfig) -> Workbench:
    """The real workbench: Win32 windows, WGC capture, input hooks, audit and decision logs."""
    eyes = Eyes(default_system())
    safety = SafetyConfig()
    controller = open_input_controller(
        eyes, config=safety, audit=AuditLog(config.audit_dir), owner_marker=config.owner_marker
    )
    detector, no_detector = node_detector(config.data_root)
    if detector is None:
        print(f"agent: cannot start: {no_detector}", flush=True)
    commit = running_commit()
    return Workbench(
        eyes,
        controller,
        config.screenshot_dir,
        DecisionLog(config.decisions_dir),
        frames_dir=config.frames_dir,
        recordings_dir=config.recordings_dir,
        avatars_dir=config.avatars_dir,
        fights_dir=config.fights_dir,
        zones_dir=config.zones_dir,
        authorisations=AuthorisationLog(config.authorisations_dir),
        commit=commit,
        detector=detector,
        no_detector=no_detector,
        safety=safety,
        database=Database(DatabaseFiles(config.database_dir), config.backup_root, commit=commit),
        recognizer=partial(load_recognizer, config.data_root),
    )


def clean_up_frames(config: WorkbenchConfig, run_id: str) -> None:
    """Keep the saved frames under their size limit; say what was deleted (Issue #55)."""
    try:
        result = clean_up(config.frames_dir, run_id)
    except OSError as error:
        print(f"warning: could not clean up {config.frames_dir}: {error}", file=sys.stderr)
        return
    if result.removed:
        print(
            f"frames: deleted {len(result.removed)} old run(s) to stay under "
            f"{SIZE_LIMIT_BYTES / 1e9:.0f} GB: {', '.join(result.removed)}",
            flush=True,
        )
    if result.left_bytes > SIZE_LIMIT_BYTES:
        print(
            f"warning: {config.frames_dir} holds {result.left_bytes / 1e9:.1f} GB, above the "
            f"{SIZE_LIMIT_BYTES / 1e9:.0f} GB limit, in runs marked {KEEP_MARKER}; "
            "move or delete some of them",
            file=sys.stderr,
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agl_workbench", description=__doc__)
    parser.parse_args(argv)
    try:
        config = config_from_env()
        listener = bind(config.port)
    except ConfigError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    with listener:
        workbench = open_workbench(config)
        clean_up_frames(config, workbench.run_id)
        server = uvicorn.Server(
            uvicorn.Config(
                create_app(workbench, config),
                log_level="warning",
                access_log=False,  # the page polls every second
                ws="none",
                server_header=False,
                timeout_graceful_shutdown=3,
            )
        )
        print(f"workbench: http://{HOST}:{config.port}  (Ctrl+C stops it)", flush=True)
        print("It starts with the emergency stop on; press Pause to clear it.", flush=True)
        # uvicorn raises Ctrl+C again after it has shut down cleanly.
        with contextlib.suppress(KeyboardInterrupt):
            server.run(sockets=[listener])
    return 0 if server.started else 1


if __name__ == "__main__":
    sys.exit(main())
