"""The stdio proxy lists the workbench's tools and forwards calls (Issue #101, criterion 3)."""

from typing import Any

import anyio
from fastapi.testclient import TestClient
from mcp import Client
from mcp_types import CallToolResult, TextContent

from agl_contracts import MAX_SEQUENCE_MS
from agl_workbench.mcp_proxy import CALL_TIMEOUT_S, build_proxy, workbench_tools
from agl_workbench.record import Post, TimedOut, Unreachable
from agl_workbench.testing import TOKEN, WorkbenchRig, call_mcp

from .test_stop_boundary import TOOL_CALLS


def through(client: TestClient) -> Post:
    def send(body: bytes, headers: dict[str, str]) -> bytes:
        return client.post("/mcp", content=body, headers=headers).content

    return send


def nowhere(body: bytes, headers: dict[str, str]) -> bytes:
    raise Unreachable("connection refused")


def call(post: Post, name: str, arguments: dict[str, Any], token: str = TOKEN) -> CallToolResult:
    async def go() -> CallToolResult:
        proxy = build_proxy(await workbench_tools(), post, token)
        async with Client(proxy) as client:
            return await client.call_tool(name, arguments)

    return anyio.run(go)


def text(result: CallToolResult) -> str:
    return " ".join(c.text for c in result.content if isinstance(c, TextContent))


def test_it_lists_the_workbenchs_tools_without_a_workbench() -> None:
    async def go() -> set[str]:
        async with Client(build_proxy(await workbench_tools(), nowhere, TOKEN)) as client:
            return {tool.name for tool in (await client.list_tools()).tools}

    assert anyio.run(go) == set(TOOL_CALLS)


def test_a_call_goes_to_the_running_workbench(rig: WorkbenchRig, client: TestClient) -> None:
    result = call(through(client), "get_status", {})

    assert not result.is_error, text(result)
    assert result.structured_content is not None
    assert result.structured_content["input"]["emergency_stopped"] is True
    direct = call_mcp(client, "tools/call", {"name": "get_status"})["structuredContent"]
    assert result.structured_content.keys() == direct.keys()


def test_a_refusal_comes_back_as_the_workbench_gave_it(
    rig: WorkbenchRig, client: TestClient
) -> None:
    result = call(through(client), "acquire_input", {})  # the stop is on

    assert result.is_error
    assert "emergency_stop" in text(result)


def test_without_a_workbench_a_call_says_how_to_start_it() -> None:
    result = call(nowhere, "get_status", {})

    assert result.is_error
    assert "not running" in text(result)
    assert "/play" in text(result)


def test_without_a_token_nothing_is_sent() -> None:
    sent: list[bytes] = []

    def record(body: bytes, headers: dict[str, str]) -> bytes:
        sent.append(body)
        return b"{}"

    result = call(record, "get_status", {}, token="")

    assert result.is_error
    assert "AGL_WORKBENCH_TOKEN" in text(result)
    assert sent == []


def test_a_call_without_an_answer_in_time_is_not_called_not_running() -> None:
    def slow(body: bytes, headers: dict[str, str]) -> bytes:
        raise TimedOut("no answer within 180 s")

    result = call(slow, "act_sequence", {})

    assert result.is_error
    assert "may still be running" in text(result)
    assert "not running" not in text(result)


def test_the_proxy_waits_longer_than_the_longest_sequence() -> None:
    assert CALL_TIMEOUT_S > MAX_SEQUENCE_MS / 1000 + 30
