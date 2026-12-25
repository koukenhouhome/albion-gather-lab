"""Wait until Claude may take the input lease (Issue #101, criteria 4 and 6).

    uv run python -m agl_workbench.ready --timeout 180

The `/play` skill runs this instead of asking the user "did you press Pause?" or calling
`acquire_input` while the user is still typing (which in #88 started a useless recording). It asks
the running workbench for `get_status` every `--interval` seconds, through its MCP endpoint with
`AGL_WORKBENCH_TOKEN` like `agl_workbench.record`, and returns once the emergency stop is off and
nobody touched the keyboard or mouse for `--quiet-s` seconds. It prints a line whenever what it
waits for changes. Exit codes: 0 ready, 1 not ready within `--timeout` or not going to be (the
input monitor is down, the audit log cannot be written; the reason is printed), 2 the workbench
cannot be reached or the token is missing.
"""

import argparse
import os
import sys
import time
from collections.abc import Callable, Sequence
from typing import Any, Final

from agl_workbench.config import TOKEN_ENV
from agl_workbench.record import Post, Refused, Unreachable, call_tool, post_http
from agl_workbench.status import PAUSE_ONLY, InputStatus

DEFAULT_TIMEOUT_S: Final = 180.0
DEFAULT_INTERVAL_S: Final = 2.0
DEFAULT_QUIET_S: Final = 3.0


class NotReady(RuntimeError):  # noqa: N818 - a state, not a failure of this command
    """The workbench will not become ready by waiting; the message says why."""


def waiting_for(control: InputStatus, quiet_s: float, *, quiet_only: bool = False) -> str | None:
    """What keeps Claude from taking the lease now, or None if nothing does.

    With `quiet_only`, only the user's hands count: the stop may stay on (before `clear_stop`,
    which needs the same quiet). Raises `NotReady` for what waiting cannot fix."""
    if not control.monitor_alive:
        raise NotReady("the input monitor is not running: restart the workbench")
    if control.audit_problem is not None:
        raise NotReady(f"the input audit log cannot be written: {control.audit_problem}")
    if control.emergency_stopped and not quiet_only:
        how = (
            "press Pause, or consent to clear_stop"
            if control.clear_stop_with != PAUSE_ONLY
            else "press Pause"
        )
        return f"the emergency stop is on (from {control.stop_cause}): {how}"
    stuck = control.pending_release
    if stuck is not None and not quiet_only:
        return f"{', '.join(stuck.keys)} is stuck down: press it once yourself"
    human = control.since_human_input_s
    if human is not None and human < quiet_s:
        return f"hands off the keyboard and mouse ({human:.1f} s since the last input)"
    if (
        not quiet_only
        and control.lease_holder is not None
        and control.lease_holder.value != "claude"
    ):
        return f"the lease is held by {control.lease_holder.value}"
    return None


def wait(
    post: Post,
    token: str,
    *,
    timeout_s: float,
    interval_s: float,
    quiet_s: float,
    quiet_only: bool = False,
    now: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    say: Callable[[str], None] = print,
) -> None:
    """Return when ready; raise `NotReady` (timed out or never) or `Unreachable`."""
    deadline = now() + timeout_s
    last: str | None = None
    while True:
        try:
            status: dict[str, Any] = call_tool(post, token, "get_status", {})
        except Refused as error:
            raise Unreachable(f"get_status was refused: {error}") from error
        reason = waiting_for(
            InputStatus.model_validate(status.get("input")), quiet_s, quiet_only=quiet_only
        )
        if reason is None:
            say(
                "ready: the keyboard and mouse are quiet"
                if quiet_only
                else "ready: the stop is off and the keyboard and mouse are quiet"
            )
            return
        if reason.split(" (")[0] != (last or "").split(" (")[0]:
            say(f"waiting: {reason}")
        last = reason
        if now() + interval_s > deadline:
            raise NotReady(f"not ready after {timeout_s:g} s: {reason}")
        sleep(interval_s)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agl_workbench.ready",
        description="Wait until the stop is off and the user's hands are off (Issue #101).",
    )
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="seconds")
    parser.add_argument("--interval", type=float, default=DEFAULT_INTERVAL_S, help="seconds")
    parser.add_argument("--quiet-s", type=float, default=DEFAULT_QUIET_S, help="seconds")
    parser.add_argument(
        "--quiet-only",
        action="store_true",
        help="wait only for the user's hands, not for the stop (before clear_stop)",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    post: Post = post_http,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.monotonic,
) -> int:
    args = _parser().parse_args(argv)
    token = os.environ.get(TOKEN_ENV, "")
    if not token:
        print(f"error: {TOKEN_ENV} is not set (docs/WORKBENCH.md)", file=sys.stderr)
        return 2
    try:
        wait(
            post,
            token,
            timeout_s=args.timeout,
            interval_s=args.interval,
            quiet_s=args.quiet_s,
            quiet_only=args.quiet_only,
            now=now,
            sleep=sleep,
            say=lambda line: print(line, flush=True),
        )
    except NotReady as error:
        print(f"not ready: {error}", file=sys.stderr)
        return 1
    except Unreachable as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
