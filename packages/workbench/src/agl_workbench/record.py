"""Start, stop and look at recordings from a terminal (Issue #68, decision 2a).

    uv run python -m agl_workbench.record start --target in_game/gathering --session s15
    uv run python -m agl_workbench.record stop
    uv run python -m agl_workbench.record status

A thin client: it calls the running workbench's MCP tools with `AGL_WORKBENCH_TOKEN`, so the web
page, Claude and this command share one recorder, one capture and the one-recording-at-a-time rule.
Without a running workbench it cannot record. Exit codes: 0 done, 1 refused by the workbench (the
reason is printed), 2 the workbench cannot be reached or the token is missing.
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any, Final

from agl_workbench.config import DEFAULT_PORT, HOST, TOKEN_ENV
from agl_workbench.recorder import (
    DEFAULT_FPS,
    DEFAULT_MAX_MINUTES,
    DEFAULT_MIN_FREE_GB,
    DEFAULT_SOURCE,
    NO_TARGET,
)
from agl_workbench.status import RecordingStatus, Segment

URL: Final = f"http://{HOST}:{DEFAULT_PORT}/mcp"
PROTOCOL_VERSION: Final = "2025-06-18"
_TIMEOUT_S: Final = 30.0
"""Stopping waits for the last PNGs to be written, a second or so."""

type Post = Callable[[bytes, dict[str, str]], bytes]
"""Send a JSON-RPC request body with these headers to the MCP endpoint; return the body."""


class Unreachable(RuntimeError):  # noqa: N818 - a state, not an error raised by the server
    """The workbench is not running, or did not answer as an MCP server."""


class TimedOut(Unreachable):
    """The workbench took the request but gave no answer in time; the call may still run."""


class Refused(RuntimeError):  # noqa: N818
    """The workbench answered with a tool error; the message is its reason."""


def post_http(body: bytes, headers: dict[str, str], timeout_s: float = _TIMEOUT_S) -> bytes:
    request = urllib.request.Request(URL, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            data: bytes = response.read()
    except TimeoutError as error:
        raise TimedOut(f"the workbench gave no answer within {timeout_s:g} s") from error
    except urllib.error.HTTPError as error:
        raise Unreachable(f"the workbench answered HTTP {error.code} ({error.reason})") from error
    except (urllib.error.URLError, OSError) as error:
        raise Unreachable(
            f"no workbench at {URL} ({error}); start it with: uv run python -m agl_workbench"
        ) from error
    return data


def call_tool(post: Post, token: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Call one MCP tool; return its structured result or raise `Refused` / `Unreachable`."""
    result = tool_result(post, token, name, arguments)
    if result.get("isError"):
        texts = [c.get("text", "") for c in result.get("content", []) if c.get("type") == "text"]
        raise Refused("; ".join(texts) or "refused without a reason")
    structured: dict[str, Any] = result.get("structuredContent") or {}
    return structured


def tool_result(post: Post, token: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Call one MCP tool; return the whole `CallToolResult` as JSON, a tool error included.

    Raises `Unreachable` when there is no answer an MCP client could read."""
    body = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
    ).encode("utf-8")
    headers = {
        "authorization": f"Bearer {token}",
        "content-type": "application/json",
        "accept": "application/json, text/event-stream",
        "mcp-protocol-version": PROTOCOL_VERSION,
    }
    try:
        reply = json.loads(post(body, headers))
        result: dict[str, Any] = reply["result"]
    except (ValueError, KeyError, TypeError) as error:
        raise Unreachable(
            f"the workbench gave an answer this command cannot read: {error}"
        ) from error
    return result


def describe(segment: Segment) -> str:
    line = (
        f"{segment.source}/{segment.segment} ({segment.target}): {segment.frames_written} frames, "
        f"{segment.frames_dropped} dropped, {segment.elapsed_s:.0f} s at {segment.fps} fps"
    )
    if segment.stop_reason is not None:
        line += f", stopped: {segment.stop_reason}"
        if segment.stop_detail:
            line += f" ({segment.stop_detail})"
    return f"{line}\n  {segment.directory}"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agl_workbench.record",
        description="Record the game picture through the running workbench (Issue #68).",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start", help="start a recording")
    start.add_argument(
        "--target",
        required=True,
        help=f"state path (e.g. in_game/gathering), element name, or {NO_TARGET} with --note",
    )
    start.add_argument("--session", required=True, help="game session, e.g. s15")
    start.add_argument("--note", help="what is on screen; required with --target none")
    start.add_argument("--source", default=DEFAULT_SOURCE, help="collection, e.g. i68")
    start.add_argument("--fps", type=int, default=DEFAULT_FPS)
    start.add_argument("--max-minutes", type=float, default=DEFAULT_MAX_MINUTES)
    start.add_argument("--min-free-gb", type=float, default=DEFAULT_MIN_FREE_GB)
    commands.add_parser("stop", help="stop the recording, whoever started it")
    commands.add_parser("status", help="show the running or the last recording")
    return parser


def main(argv: Sequence[str] | None = None, post: Post = post_http) -> int:
    args = _parser().parse_args(argv)
    token = os.environ.get(TOKEN_ENV, "")
    if not token:
        print(f"error: {TOKEN_ENV} is not set (docs/WORKBENCH.md)", file=sys.stderr)
        return 2
    try:
        match args.command:
            case "start":
                arguments: dict[str, Any] = {
                    "target": args.target,
                    "session": args.session,
                    "source": args.source,
                    "fps": args.fps,
                    "max_minutes": args.max_minutes,
                    "min_free_gb": args.min_free_gb,
                    "via": "cli",
                }
                if args.note is not None:
                    arguments["note"] = args.note
                status = RecordingStatus.model_validate(
                    call_tool(post, token, "start_recording", arguments)
                )
                if status.active is not None:
                    print(f"recording {describe(status.active)}")
            case "stop":
                status = RecordingStatus.model_validate(
                    call_tool(post, token, "stop_recording", {"via": "cli"})
                )
                if status.last is not None:
                    print(f"stopped {describe(status.last)}")
            case _:
                whole = call_tool(post, token, "get_status", {})
                status = RecordingStatus.model_validate(whole.get("recording"))
                if status.active is not None:
                    print(f"recording {describe(status.active)}")
                else:
                    print("not recording")
                    if status.last is not None:
                        print(f"last: {describe(status.last)}")
    except Refused as error:
        print(f"refused: {error}", file=sys.stderr)
        return 1
    except Unreachable as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
