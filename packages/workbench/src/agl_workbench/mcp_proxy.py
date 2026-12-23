"""The workbench's MCP tools over stdio, for Claude Code sessions (Issue #101, decision 5).

    uv run --quiet python -m agl_workbench.mcp_proxy

Claude Code connects a project's MCP servers once, when a session starts, before any hook runs
(verified in Issue #101). An HTTP server that is not up then stays failed until the user reconnects
it in `/mcp`. So `.mcp.json` names this stdio process instead: Claude Code starts it with every
session, and it always connects. It lists the workbench's tools from `build_mcp` (the code of the
checkout it runs in) without running a workbench, and forwards every call to the running workbench
at `http://127.0.0.1:18765/mcp` with `AGL_WORKBENCH_TOKEN`, returning the workbench's answer as it
is. While no workbench answers, a call returns a tool error saying so, and the next call after the
workbench starts goes through: no reconnecting.

It adds nothing to what Claude can do: the tools, their checks and the token are the workbench's.
"""

import os
from typing import Any, Final, cast

import anyio
import anyio.to_thread
from mcp.server import Server
from mcp.server.context import ServerRequestContext
from mcp.server.stdio import stdio_server
from mcp_types import (
    CallToolRequestParams,
    CallToolResult,
    ListToolsResult,
    PaginatedRequestParams,
    TextContent,
    Tool,
)

from agl_workbench.config import TOKEN_ENV
from agl_workbench.mcp_tools import INSTRUCTIONS, SERVER_NAME, build_mcp
from agl_workbench.record import URL, Post, Unreachable, post_http, tool_result
from agl_workbench.service import Workbench

NOT_RUNNING: Final = (
    "The workbench is not running ({error}). Start it (the /play skill does: preview_start "
    "'workbench' in the browser pane, or `uv run python -m agl_workbench` in a terminal) and call "
    "again; this tool works as soon as the workbench answers, without reconnecting."
)


async def workbench_tools() -> list[Tool]:
    """The tools `build_mcp` defines, listed without a workbench behind them."""
    # Listing only reads the tools' names, descriptions and schemas; no tool is called.
    return await build_mcp(cast(Workbench, None)).list_tools()


def build_proxy(tools: list[Tool], post: Post = post_http, token: str | None = None) -> Server:
    """A server that lists `tools` and forwards each call to the workbench through `post`.

    `token` defaults to `AGL_WORKBENCH_TOKEN`, read at each call."""

    async def list_tools(
        ctx: ServerRequestContext[Any], params: PaginatedRequestParams | None
    ) -> ListToolsResult:
        return ListToolsResult(tools=tools)

    async def call_tool(
        ctx: ServerRequestContext[Any], params: CallToolRequestParams
    ) -> CallToolResult:
        secret = os.environ.get(TOKEN_ENV, "") if token is None else token
        if not secret:
            return _error(
                f"{TOKEN_ENV} is not set in Claude Code's environment (docs/WORKBENCH.md)"
            )
        arguments = dict(params.arguments or {})
        try:
            result = await anyio.to_thread.run_sync(
                tool_result, post, secret, params.name, arguments
            )
        except Unreachable as error:
            return _error(NOT_RUNNING.format(error=error))
        try:
            return CallToolResult.model_validate(result)
        except ValueError as error:
            return _error(f"the workbench at {URL} gave an answer the proxy cannot read: {error}")

    return Server(
        SERVER_NAME,
        instructions=INSTRUCTIONS,
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )


def _error(text: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=True)


async def serve() -> None:
    server = build_proxy(await workbench_tools())
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    anyio.run(serve)
