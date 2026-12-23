"""Clear the emergency stop with the user's consent, for Claude (Issue #101).

    uv run python -m agl_workbench.clear_stop --consent "同意解除急停" --reason "start /play"

Claude runs this only after the user said, in the session and for this time, that the stop may be
cleared; `--consent` carries the user's own words and goes into the input audit log. It sends `POST
/control/clear-stop` to the running workbench with `AGL_WORKBENCH_TOKEN`. The input controller
decides: it clears only the stop the workbench started with or one Claude tripped with
`emergency_stop`, and only while nobody touched the keyboard or mouse for 3 s (the game window may
be behind, as for the physical key). A stop from the user (Pause, the web button) or the system
needs the physical Pause key. Exit codes: 0 cleared, 1 refused (the reason is printed), 2 the
workbench cannot be reached, the token is missing, or the clearing could not be recorded.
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

URL: Final = f"http://{HOST}:{DEFAULT_PORT}/control/clear-stop"
_TIMEOUT_S: Final = 10.0

type Post = Callable[[bytes, dict[str, str]], tuple[int, bytes]]
"""Send a request body with these headers to the clear-stop route; return status and body."""


class Unreachable(RuntimeError):  # noqa: N818 - a state, not an error raised by the server
    """The workbench is not running, or did not answer as expected."""


def _post_http(body: bytes, headers: dict[str, str]) -> tuple[int, bytes]:
    request = urllib.request.Request(URL, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=_TIMEOUT_S) as response:
            data: bytes = response.read()
            return response.status, data
    except urllib.error.HTTPError as error:
        return error.code, error.read()
    except (urllib.error.URLError, OSError) as error:
        raise Unreachable(
            f"no workbench at {URL} ({error}); start it with: uv run python -m agl_workbench"
        ) from error


def clear(post: Post, token: str, consent: str, reason: str) -> tuple[int, dict[str, Any]]:
    """Send the request; return the HTTP status and the JSON answer, or raise `Unreachable`."""
    body = json.dumps({"consent": consent, "reason": reason}).encode("utf-8")
    headers = {"authorization": f"Bearer {token}", "content-type": "application/json"}
    status, data = post(body, headers)
    if status == 401:
        raise Unreachable(f"the workbench refused the token in {TOKEN_ENV}")
    try:
        answer: Any = json.loads(data)
    except ValueError as error:
        raise Unreachable(f"the workbench answered HTTP {status} without JSON") from error
    if not isinstance(answer, dict):
        raise Unreachable(f"the workbench answered HTTP {status} with {answer!r}")
    return status, dict(answer)  # pyright: ignore[reportUnknownArgumentType]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agl_workbench.clear_stop",
        description="Clear the workbench's emergency stop with the user's consent (Issue #101).",
    )
    parser.add_argument(
        "--consent", required=True, help="the user's consent in this session, in their words"
    )
    parser.add_argument("--reason", required=True, help="why the stop is to be cleared")
    return parser


def main(argv: Sequence[str] | None = None, post: Post = _post_http) -> int:
    args = _parser().parse_args(argv)
    token = os.environ.get(TOKEN_ENV, "")
    if not token:
        print(f"error: {TOKEN_ENV} is not set (docs/WORKBENCH.md)", file=sys.stderr)
        return 2
    try:
        status, answer = clear(post, token, args.consent, args.reason)
    except Unreachable as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if status == 200:
        print(f"cleared: the stop from {answer.get('cause')} is off")
        return 0
    if status == 409:
        print(
            f"refused: {answer.get('reason')}: {answer.get('detail')} "
            f"(stop from {answer.get('cause')})",
            file=sys.stderr,
        )
        return 1
    print(f"error: HTTP {status}: {answer.get('error', answer)}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
