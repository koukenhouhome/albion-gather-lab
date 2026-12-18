"""Start the workbench: `uv run python -m agl_workbench` (docs/WORKBENCH.md)."""

import argparse
import contextlib
import socket
import sys
from collections.abc import Sequence

import uvicorn

from agl_io.input import AuditLog
from agl_io.input.win32 import open_input_controller
from agl_io.window import default_system
from agl_workbench.config import HOST, ConfigError, WorkbenchConfig, config_from_env
from agl_workbench.decisions import DecisionLog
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
    controller = open_input_controller(eyes, audit=AuditLog(config.audit_dir))
    return Workbench(
        eyes,
        controller,
        config.screenshot_dir,
        DecisionLog(config.decisions_dir),
        commit=running_commit(),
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
        server = uvicorn.Server(
            uvicorn.Config(
                create_app(open_workbench(config), config),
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
