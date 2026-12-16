"""Who may talk to the workbench (Issue #7, decision 5).

Listening on 127.0.0.1 keeps the network out, but not the user's own browser: any web page it
shows can send requests to a local port. So every request is checked for

- `Host`: must be our address. A foreign name that resolves to 127.0.0.1 (DNS rebinding) fails.
- `Origin`: if the browser sent one, it must be our own page (cross-site request forgery).

Programs that are not browsers send no `Origin`. The MCP endpoint therefore also asks for the
token. Both are plain ASGI wrappers: they see a request before any routing does.
"""

import secrets
from typing import Final

from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

_HEADERS: Final = (
    # The page loads nothing from anywhere else and cannot be framed.
    (
        b"content-security-policy",
        b"default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
        b"connect-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'",
    ),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"same-origin"),
    (b"cross-origin-resource-policy", b"same-origin"),
    (b"cache-control", b"no-store"),
)


def _values(scope: Scope, name: bytes) -> list[bytes]:
    headers: list[tuple[bytes, bytes]] = scope["headers"]
    return [value for key, value in headers if key.lower() == name]


class LocalOnly:
    """Refuse requests with a foreign `Host` or `Origin`; add the security headers."""

    def __init__(self, app: ASGIApp, hosts: tuple[str, ...], origins: tuple[str, ...]) -> None:
        self._app = app
        self._hosts = {host.encode("ascii") for host in hosts}
        self._origins = {origin.encode("ascii") for origin in origins}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self._app(scope, receive, send)
            return
        if scope["type"] != "http":
            raise RuntimeError(f"the workbench does not serve {scope['type']} connections")

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                message["headers"] = [*message.get("headers", []), *_HEADERS]
            await send(message)

        hosts = _values(scope, b"host")
        app = self._app
        if len(hosts) != 1 or hosts[0].lower() not in self._hosts:
            app = PlainTextResponse("Misdirected request: wrong Host", 421)
        elif any(origin.lower() not in self._origins for origin in _values(scope, b"origin")):
            app = PlainTextResponse("Forbidden: wrong Origin", 403)
        await app(scope, receive, send_with_headers)


class BearerToken:
    """Let a request through only with `Authorization: Bearer <token>`."""

    def __init__(self, app: ASGIApp, token: str) -> None:
        self._app = app
        self._expected = b"Bearer " + token.encode("ascii")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        given = _values(scope, b"authorization")
        app = self._app
        if len(given) != 1 or not secrets.compare_digest(given[0], self._expected):
            app = PlainTextResponse("Unauthorized", 401, headers={"www-authenticate": "Bearer"})
        await app(scope, receive, send)
