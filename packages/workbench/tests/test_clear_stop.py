"""Clearing the stop with the user's consent through the workbench (Issue #101, criteria 4 and 5).

The input controller decides (`packages/io/tests/test_input_consent_clear.py`); here: the route is
token-only and refuses browsers, the command's exit codes, and what the status and the safety
strip show.
"""

from typing import Any

import pytest
from fastapi.testclient import TestClient

from agl_contracts import Actor, AuditKind, AuditOutcome
from agl_workbench import clear_stop
from agl_workbench.config import TOKEN_ENV
from agl_workbench.status import PAUSE_ONLY, PAUSE_OR_CONSENT
from agl_workbench.testing import BASE_URL, TOKEN, WorkbenchRig, call_mcp

CONSENT = "同意解除急停"
BODY = {"consent": CONSENT, "reason": "start /play"}
AUTH = {"authorization": f"Bearer {TOKEN}"}


def stopped(rig: WorkbenchRig) -> bool:
    return rig.workbench.status().input.emergency_stopped


def post(client: TestClient, body: Any = BODY, headers: dict[str, str] | None = None) -> Any:
    return client.post("/control/clear-stop", json=body, headers=AUTH | (headers or {}))


# --- the route ---------------------------------------------------------------------------------


def test_the_startup_stop_is_cleared_with_consent(rig: WorkbenchRig, client: TestClient) -> None:
    rig.see_game()
    status = rig.workbench.status().input
    assert (status.stop_cause, status.clear_stop_with) == ("system/startup", PAUSE_OR_CONSENT)

    answer = post(client)

    assert answer.status_code == 200, answer.text
    assert answer.json() | {"detail": ""} == {
        "outcome": "cleared",
        "reason": "consent",
        "detail": "",
        "cause": "system/startup",
        "emergency_stopped": False,
    }
    assert not stopped(rig)
    last = rig.workbench.status().input.last_consent_clear
    assert last is not None
    assert (last.cause, last.consent, last.reason) == ("system/startup", CONSENT, "start /play")
    (record,) = [r for r in rig.audit.records if r.outcome is AuditOutcome.CLEARED]
    assert (record.kind, record.actor) == (AuditKind.EMERGENCY_STOP, Actor.CLAUDE)
    assert repr(CONSENT) in record.detail


def test_claudes_stop_is_cleared_with_consent(rig: WorkbenchRig, client: TestClient) -> None:
    rig.see_game()
    rig.monitor.press_hotkey()
    rig.clock.advance(3)  # the key press is human input
    call_mcp(client, "tools/call", {"name": "emergency_stop", "arguments": {"reason": "done"}})
    assert rig.workbench.status().input.stop_cause == "claude/requested"

    assert post(client).status_code == 200
    assert not stopped(rig)


def test_the_users_stop_is_refused(rig: WorkbenchRig, client: TestClient) -> None:
    rig.see_game()
    rig.monitor.press_hotkey()
    rig.monitor.press_hotkey()  # cleared and stopped again by the user
    rig.clock.advance(5)
    assert rig.workbench.status().input.clear_stop_with == PAUSE_ONLY

    answer = post(client)

    assert answer.status_code == 409
    assert (answer.json()["reason"], answer.json()["cause"]) == ("not_clearable", "user/hotkey")
    assert answer.json()["emergency_stopped"] is True
    assert stopped(rig)


def test_the_web_buttons_stop_is_refused(rig: WorkbenchRig, client: TestClient) -> None:
    rig.see_game()
    client.post("/emergency-stop", follow_redirects=False)  # on top of the startup stop

    assert post(client).json()["cause"] == "user/requested"
    assert stopped(rig)


def test_the_game_may_be_behind_claudes_window(rig: WorkbenchRig, client: TestClient) -> None:
    rig.see_game()
    rig.windows.foreground = None  # the user typed the consent in Claude's window

    assert post(client).status_code == 200
    assert not stopped(rig)


def test_without_the_token_nothing_happens(rig: WorkbenchRig, client: TestClient) -> None:
    rig.see_game()
    answer = client.post("/control/clear-stop", json=BODY)
    assert answer.status_code == 401
    assert stopped(rig)
    assert not any(
        r.kind is AuditKind.EMERGENCY_STOP and r.actor is Actor.CLAUDE for r in rig.audit.records
    )


def test_a_browser_may_not_clear_the_stop(rig: WorkbenchRig, client: TestClient) -> None:
    rig.see_game()
    answer = post(client, headers={"origin": BASE_URL})  # even our own page, even with the token
    assert answer.status_code == 403
    assert stopped(rig)


@pytest.mark.parametrize(
    "body",
    [{}, {"consent": CONSENT}, {"consent": 1, "reason": "x"}, ["consent"], "text"],
)
def test_a_request_without_both_texts_is_refused(
    rig: WorkbenchRig, client: TestClient, body: Any
) -> None:
    rig.see_game()
    assert post(client, body).status_code == 422
    assert stopped(rig)


def test_only_post(rig: WorkbenchRig, client: TestClient) -> None:
    assert client.get("/control/clear-stop", headers=AUTH).status_code == 405
    assert stopped(rig)


def test_a_clearing_that_cannot_be_recorded_keeps_the_stop(
    rig: WorkbenchRig, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.see_game()

    def full(record: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(rig.audit, "append", full)
    answer = post(client)
    assert answer.status_code == 503
    assert stopped(rig)


# --- the safety strip --------------------------------------------------------------------------


def test_the_strip_says_who_may_clear_the_stop_and_who_did(
    rig: WorkbenchRig, client: TestClient
) -> None:
    rig.see_game()
    strip = client.get("/status/strip").text
    assert "已急停（工作台启动），按 Pause 解除，或经你同意由 Claude 解除" in strip

    post(client)

    strip = client.get("/status/strip").text
    assert "急停由 Claude 经你同意解除" in strip
    assert CONSENT in strip
    assert "急停由 Claude 经你同意解除" in client.get("/").text  # the diagnosis too

    rig.workbench.emergency_stop(Actor.CLAUDE, "done")
    rig.monitor.press_hotkey()  # the user's key: the consent clearing is no longer the story
    assert "经你同意" not in client.get("/status/strip").text


# --- the command -------------------------------------------------------------------------------


def through(client: TestClient) -> clear_stop.Post:
    def send(body: bytes, headers: dict[str, str]) -> tuple[int, bytes]:
        answer = client.post("/control/clear-stop", content=body, headers=headers)
        return answer.status_code, answer.content

    return send


def unreachable(body: bytes, headers: dict[str, str]) -> tuple[int, bytes]:
    raise clear_stop.Unreachable("no workbench")


def run(client: TestClient | None, monkeypatch: pytest.MonkeyPatch, token: str = TOKEN) -> int:
    monkeypatch.setenv(TOKEN_ENV, token)
    send = unreachable if client is None else through(client)
    return clear_stop.main(["--consent", CONSENT, "--reason", "start /play"], send)


def test_the_command_clears_and_says_so(
    rig: WorkbenchRig,
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rig.see_game()
    assert run(client, monkeypatch) == 0
    assert "cleared" in capsys.readouterr().out
    assert not stopped(rig)


def test_the_command_reports_a_refusal(
    rig: WorkbenchRig,
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rig.see_game()
    rig.monitor.human()  # the user is typing

    assert run(client, monkeypatch) == 1
    assert "human_input" in capsys.readouterr().err
    assert stopped(rig)


def test_the_command_without_a_workbench_or_token(
    rig: WorkbenchRig, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.see_game()
    assert run(None, monkeypatch) == 2
    assert run(client, monkeypatch, token="wrong") == 2
    monkeypatch.delenv(TOKEN_ENV)
    assert clear_stop.main(["--consent", CONSENT, "--reason", "x"], through(client)) == 2
    assert stopped(rig)
