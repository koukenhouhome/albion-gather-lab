"""The user's authorisation to fight: one map, one stretch of time (Issue #210)."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agl_agent.state import CHARACTER_SELECT, LOADING, LOGIN
from agl_agent.zone.testing import draw_zone
from agl_contracts import Actor
from agl_workbench.authorisation import (
    MAX_AUTHORISED_MINUTES,
    MAX_FALLS,
    UNREAD_S,
    UNWATCHED_S,
    AuthorisationError,
    AuthorisationLog,
    AuthorisationRecord,
    Authorisations,
    End,
    Standing,
)
from agl_workbench.testing import BASE_URL, RUN_ID, WorkbenchRig, call_mcp

HOPE, GROUND = "Prospector's Hope", "Fractured Ground"
WORDS = "可以在这张图打怪，一小时"


class Sink:
    def __init__(self) -> None:
        self.records: list[AuthorisationRecord] = []
        self.fail = False

    def append(self, record: AuthorisationRecord) -> None:
        if self.fail:
            raise OSError(28, "No space left on device")
        self.records.append(record)


class Clock:
    def __init__(self) -> None:
        self.now = 10**12

    def __call__(self) -> int:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += round(seconds * 1e9)


@pytest.fixture
def sink() -> Sink:
    return Sink()


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def held(sink: Sink, clock: Clock) -> Authorisations:
    return Authorisations(sink, run_id=RUN_ID, now_ns=clock)


def give(held: Authorisations, minutes: int = 60, here: str | None = HOPE) -> None:
    held.give(HOPE, minutes, "conversation", here=here, words=WORDS)


def watch(held: Authorisations, clock: Clock, here: str | None, seconds: float) -> None:
    for _ in range(round(seconds / 0.5)):
        clock.advance(0.5)
        held.watch(here)


def ends(sink: Sink) -> list[End | None]:
    return [record.end for record in sink.records if record.event == "ended"]


# --- giving it ------------------------------------------------------------------------------------


def test_nothing_is_authorised_unless_given(held: Authorisations) -> None:
    assert (held.standing(HOPE), held.view()) == (Standing.NONE, None)


def test_it_holds_on_its_map_only(held: Authorisations, sink: Sink) -> None:
    give(held)
    assert held.standing(HOPE) is Standing.ALLOWED
    assert held.standing(None) is Standing.SUSPENDED
    assert held.standing(GROUND) is Standing.NONE
    (record,) = sink.records
    assert (record.event, record.map, record.minutes) == ("given", HOPE, 60)
    assert (record.given_by, record.words, record.run_id) == ("conversation", WORDS, RUN_ID)


@pytest.mark.parametrize(
    ("minutes", "here", "words", "why"),
    [
        (60, None, WORDS, "nobody knows"),
        (60, GROUND, WORDS, "is on Fractured Ground"),
        (0, HOPE, WORDS, "minutes"),
        (MAX_AUTHORISED_MINUTES + 1, HOPE, WORDS, "minutes"),
        (60, HOPE, " ", "own words"),
        (60, HOPE, "x" * 501, "longer"),
    ],
)
def test_what_is_refused(
    held: Authorisations, sink: Sink, minutes: int, here: str | None, words: str, why: str
) -> None:
    with pytest.raises(AuthorisationError, match=why):
        held.give(HOPE, minutes, "conversation", here=here, words=words)
    assert held.standing(HOPE) is Standing.NONE
    assert sink.records == []


def test_what_cannot_be_recorded_is_not_given(held: Authorisations, sink: Sink) -> None:
    sink.fail = True
    with pytest.raises(AuthorisationError, match="recorded"):
        give(held)
    assert held.standing(HOPE) is Standing.NONE


def test_a_new_one_replaces_the_old(held: Authorisations, sink: Sink, clock: Clock) -> None:
    give(held, 1)
    give(held, 10)
    watch(held, clock, HOPE, 90)
    assert held.standing(HOPE) is Standing.ALLOWED
    assert ends(sink) == [End.REPLACED]


# --- its end --------------------------------------------------------------------------------------


def test_the_time_is_up(held: Authorisations, sink: Sink, clock: Clock) -> None:
    give(held, 1)
    watch(held, clock, HOPE, 59.5)
    assert held.standing(HOPE) is Standing.ALLOWED
    clock.advance(0.5)
    assert held.standing(HOPE) is Standing.NONE, "without waiting for the next look"
    held.watch(HOPE)
    assert ends(sink) == [End.TIME_UP]


def test_another_map_ends_it_for_good(held: Authorisations, sink: Sink) -> None:
    give(held)
    held.watch(GROUND)
    held.watch(HOPE)
    assert held.standing(HOPE) is Standing.NONE
    assert ends(sink) == [End.OTHER_MAP]


def test_leaving_the_game_ends_it_for_good(held: Authorisations, sink: Sink) -> None:
    give(held)
    held.watch(None, left_game=True)
    held.watch(HOPE)
    assert held.standing(HOPE) is Standing.NONE
    assert ends(sink) == [End.LEFT_GAME]


def test_a_short_gap_only_suspends_it(held: Authorisations, sink: Sink, clock: Clock) -> None:
    give(held)
    for _ in range(3):
        watch(held, clock, None, UNREAD_S - 0.5)
        assert held.standing(None) is Standing.SUSPENDED
        watch(held, clock, HOPE, 0.5)
        assert held.standing(HOPE) is Standing.ALLOWED
    assert ends(sink) == []


def test_a_lost_connection_that_comes_back_only_suspends_it(
    held: Authorisations, sink: Sink, clock: Clock
) -> None:
    """The longest one seen that came back took about 7 s (Issue #220)."""
    give(held)
    watch(held, clock, None, 10)
    assert held.standing(None) is Standing.SUSPENDED  # nothing is begun meanwhile
    watch(held, clock, HOPE, 0.5)
    assert held.standing(HOPE) is Standing.ALLOWED
    watch(held, clock, None, 10)
    held.watch("Steppe Cross")
    assert ends(sink) == [End.OTHER_MAP]


def test_a_long_gap_ends_it_for_good(held: Authorisations, sink: Sink, clock: Clock) -> None:
    give(held)
    watch(held, clock, None, UNREAD_S + 0.5)
    held.watch(HOPE)
    assert held.standing(HOPE) is Standing.NONE
    assert ends(sink) == [End.MAP_UNREAD]


def test_a_hanging_watcher_ends_it_too(held: Authorisations, sink: Sink, clock: Clock) -> None:
    """Nobody saw what was between: the map being readable again does not bring it back."""
    give(held)
    clock.advance(UNWATCHED_S + 1)
    assert held.standing(HOPE) is Standing.NONE
    held.watch(HOPE)
    assert held.standing(HOPE) is Standing.NONE
    assert ends(sink) == [End.MAP_UNREAD]


def test_an_end_that_cannot_be_recorded_counts(
    held: Authorisations, sink: Sink, capsys: pytest.CaptureFixture[str]
) -> None:
    give(held)
    sink.fail = True
    assert held.withdraw()
    assert held.standing(HOPE) is Standing.NONE
    assert "was not recorded" in capsys.readouterr().err
    assert not held.withdraw(), "there is none any more"


def test_the_log_is_one_line_each(tmp_path: Path, clock: Clock) -> None:
    held = Authorisations(AuthorisationLog(tmp_path / "log"), run_id=RUN_ID, now_ns=clock)
    give(held)
    held.withdraw("enough")
    (file,) = (tmp_path / "log").iterdir()
    given, ended = (json.loads(line) for line in file.read_text("utf-8").splitlines())
    assert (given["event"], given["words"]) == ("given", WORDS)
    assert (ended["event"], ended["end"], ended["detail"]) == ("ended", "withdrawn", "enough")
    assert given["authorisation_id"] == ended["authorisation_id"]


# --- in the workbench -----------------------------------------------------------------------------


def look(rig: WorkbenchRig, name: str | None, times: int = 3) -> None:
    """What the zone's thread does twice a second."""
    for _ in range(times):
        rig.clock.advance(0.5)
        rig.push(pixels=draw_zone(name))
        rig.workbench.zones.look_once()
        rig.workbench.mind_authorisation()


def standing(rig: WorkbenchRig) -> str:
    return rig.workbench.status().authorisation.standing


# --- knocked down, players, and a fight at the end of the time (#212) -----------------------------


def test_the_fifth_fall_ends_it_and_a_new_one_counts_afresh(
    held: Authorisations, sink: Sink
) -> None:
    assert held.fell() == 0  # none in force
    give(held)
    for number in range(1, MAX_FALLS):
        assert held.fell() == number
        assert held.standing(HOPE) is Standing.ALLOWED
    held.fell()
    assert (held.standing(HOPE), ends(sink)) == (Standing.NONE, [End.KNOCKED_DOWN])
    give(held)
    assert held.fell() == 1


def test_only_a_fight_that_began_in_time_may_go_on_after_it(
    held: Authorisations, clock: Clock
) -> None:
    before = clock.now
    give(held, 1)
    began = clock.now + 10**9
    assert not held.may_finish(HOPE, began)  # the time is not up: `standing` answers
    watch(held, clock, HOPE, 61)
    assert held.may_finish(HOPE, began)
    assert not held.may_finish(HOPE, None)
    assert not held.may_finish(HOPE, clock.now)
    assert not held.may_finish(HOPE, before - 1)
    assert not held.may_finish(GROUND, began)
    assert not held.may_finish(None, began)


def test_no_other_end_lets_a_fight_go_on(held: Authorisations, clock: Clock) -> None:
    give(held, 1)
    began = clock.now
    held.withdraw()
    clock.advance(61)
    assert not held.may_finish(HOPE, began)


def test_withdrawn_after_the_time_it_lets_no_fight_go_on(
    held: Authorisations, sink: Sink, clock: Clock
) -> None:
    """The button said that nothing was authorised, and the agent fought on (Issue #233)."""
    give(held, 1)
    began = clock.now + 10**9
    watch(held, clock, HOPE, 61)
    assert held.may_finish(HOPE, began)
    assert held.withdraw()
    assert not held.may_finish(HOPE, began)
    assert ends(sink) == [End.TIME_UP, End.WITHDRAWN]
    assert not held.withdraw()  # once is enough


def test_falls_in_the_last_fight_count_too(held: Authorisations, sink: Sink, clock: Clock) -> None:
    give(held, 1)
    began = clock.now + 10**9
    watch(held, clock, HOPE, 61)
    for _ in range(MAX_FALLS):
        assert held.may_finish(HOPE, began)
        held.fell()
    assert not held.may_finish(HOPE, began)
    assert ends(sink) == [End.TIME_UP, End.KNOCKED_DOWN]


@pytest.mark.parametrize("state", [LOGIN, CHARACTER_SELECT, LOADING])
def test_a_picture_from_outside_the_game_ends_it(
    rig: WorkbenchRig, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    rig.see_game()
    look(rig, HOPE)
    rig.workbench.authorise_fighting(HOPE, 60, "web")
    look(rig, HOPE)
    assert standing(rig) == "allowed"
    seen = SimpleNamespace(result=SimpleNamespace(states=("visible", state)))
    monkeypatch.setattr(rig.workbench, "peek_state", lambda: seen)
    rig.workbench.mind_authorisation()
    assert rig.workbench.authorisation_status().end == "left_game"


def test_that_no_player_can_be_attacked_is_said_and_recorded(
    held: Authorisations, sink: Sink
) -> None:
    give(held)
    assert not held.no_players()
    held.give(HOPE, 60, "web", here=HOPE, no_players=True)
    assert held.no_players()
    assert [r.no_players for r in sink.records if r.event == "given"] == [False, True]


def test_the_page_passes_on_that_no_player_can_be_attacked(
    client: TestClient, rig: WorkbenchRig
) -> None:
    rig.see_game()
    look(rig, HOPE)
    token = client.get("/").text.split('"X-AGL-CSRF": "')[1].split('"')[0]
    answer = client.post(
        "/authorisation/give",
        data={"map": HOPE, "minutes": "30", "no_players": "1"},
        headers={"origin": BASE_URL, "x-agl-csrf": token, "hx-request": "true"},
    )
    assert answer.status_code == 200
    assert rig.workbench.no_players()
    assert "30 分钟，不能打玩家的地图" in client.get("/status").text


def give_on_page(client: TestClient, name: str, minutes: str, **headers: str) -> tuple[int, str]:
    token = client.get("/").text.split('"X-AGL-CSRF": "')[1].split('"')[0]
    answer = client.post(
        "/authorisation/give",
        data={"map": name, "minutes": minutes},
        headers={"origin": BASE_URL, "x-agl-csrf": token, "hx-request": "true", **headers},
    )
    return answer.status_code, answer.text


def test_given_on_the_page_it_lasts_until_the_map_changes(
    client: TestClient, rig: WorkbenchRig
) -> None:
    rig.see_game()
    assert "打怪授权：没有" in client.get("/").text
    look(rig, HOPE)
    assert 'value="Prospector&#39;s Hope"' in client.get("/").text
    code, text = give_on_page(client, HOPE, "30")
    assert (code, "已授权" in text) == (200, True)
    assert rig.workbench.map_allowed()
    assert (
        "30 分钟，可能有能攻击的玩家，只打认识的怪，在网页给的，还剩 30 分钟"
        in client.get("/status").text
    )
    look(rig, None, 2)
    assert (standing(rig), rig.workbench.map_allowed()) == ("suspended", False)
    assert "现在读不出地图名" in client.get("/status").text
    look(rig, GROUND)
    look(rig, HOPE)
    assert not rig.workbench.map_allowed()
    assert "已失效：换了地图" in client.get("/status").text


@pytest.mark.parametrize(
    ("name", "minutes", "code"),
    [(GROUND, "60", 409), (HOPE, "0", 422), (HOPE, "9999", 422), (HOPE, "²", 422), (HOPE, "", 422)],
)
def test_the_page_refuses(
    client: TestClient, rig: WorkbenchRig, name: str, minutes: str, code: int
) -> None:
    rig.see_game()
    look(rig, HOPE)
    assert give_on_page(client, name, minutes)[0] == code
    assert standing(rig) == "none"


def test_another_site_cannot_authorise(client: TestClient, rig: WorkbenchRig) -> None:
    rig.see_game()
    look(rig, HOPE)
    assert give_on_page(client, HOPE, "60", **{"x-agl-csrf": "wrong"})[0] == 403
    assert standing(rig) == "none"


def test_claude_passes_on_the_users_words(client: TestClient, rig: WorkbenchRig) -> None:
    rig.see_game()
    look(rig, HOPE)
    asked = {"name": "authorise_fighting", "arguments": {"map": HOPE, "words": WORDS}}
    given = call_mcp(client, "tools/call", asked)
    assert not given.get("isError")
    status = rig.workbench.status().authorisation
    assert (status.standing, status.minutes, status.given_by) == ("allowed", 60, "conversation")
    asked["arguments"] = {"map": HOPE, "words": " "}
    assert call_mcp(client, "tools/call", asked)["isError"]
    call_mcp(client, "tools/call", {"name": "withdraw_authorisation", "arguments": {}})
    assert standing(rig) == "none"


def test_it_starts_nothing_and_an_emergency_stop_stays(
    client: TestClient, rig: WorkbenchRig
) -> None:
    rig.see_game()
    look(rig, HOPE)
    rig.workbench.emergency_stop(Actor.USER, "test")
    assert give_on_page(client, HOPE, "60")[0] == 200
    status = rig.workbench.status()
    assert status.input.emergency_stopped
    assert not status.agent.running
    assert status.input.lease_holder is None


def test_the_button_withdraws_without_a_page_token(client: TestClient, rig: WorkbenchRig) -> None:
    rig.see_game()
    look(rig, HOPE)
    give_on_page(client, HOPE, "60")
    answer = client.post("/authorisation/withdraw", headers={"origin": BASE_URL})
    assert "已撤回" in answer.text
    assert standing(rig) == "none"
