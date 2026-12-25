"""The table of what the counterattack rules would have done next to what the player did, and the
rules on recorded fights (Issue #139, criterion 3).

`data/fights/*.csv` hold what the fast look and the skill bar read, look by look, in six recorded
fights; the pictures stay in `AGL_DATA_ROOT`. `file` is the picture's number in the recording, `ms`
the time since the first row; an empty cell was not there, `?` could not be read. Every target
counts as confirmed and the map as allowed: that is what the replay assumes.
`test_the_pictures_still_read_the_same` runs one of them from its pictures and is skipped where they
are not on disk (CI).
"""

import csv
import datetime
import os
from itertools import pairwise
from pathlib import Path

import pytest

from agl_agent.policy import FightParams, FightRule, TargetVerdict
from agl_agent.state.combat import SkillBarLook
from agl_contracts import (
    FightKey,
    FrameRef,
    Gauge,
    GaugeProblem,
    HudReading,
    Situation,
    TargetReading,
    TargetStanding,
    Timestamp,
    dump_record,
)
from agl_workbench.fight_report import Fight, fights, main, replay, table
from agl_workbench.fight_shadow import FightRecord, FightShadow, path_for

DATA = Path(__file__).parent / "data" / "fights"
START = datetime.datetime(2026, 12, 25, 20, 0, tzinfo=datetime.UTC)
ROOT = os.environ.get("AGL_DATA_ROOT")
CONFIRMED = TargetVerdict(TargetStanding.CONFIRMED)


def gauge(text: str) -> Gauge:
    if text == "?":
        return Gauge(confidence=0.0, problem=GaugeProblem.NOT_READ)
    current, maximum = (int(number) for number in text.split("/"))
    return Gauge(current=current, maximum=maximum, confidence=0.9)


def run(
    name: str,
    *,
    verdict: TargetVerdict = CONFIRMED,
    map_allowed: bool = True,
    params: FightParams | None = None,
) -> list[FightRecord]:
    """The rules on a recorded fight's readings."""
    shadow = FightShadow(
        name,
        target=lambda _frame, _reading: verdict,
        map_allowed=lambda: map_allowed,
        params=params,
    )
    records: list[FightRecord] = []
    with (DATA / f"{name}.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            ms = int(row["ms"])
            ts = Timestamp(monotonic_ns=(100_000 + ms) * 10**6, session_ns=ms * 10**6)
            target = None
            if row["target_hp"]:
                level = int(row["level"]) if row["level"] else None
                target = TargetReading(
                    hp=gauge(row["target_hp"]),
                    mp=gauge(row["target_mp"]),
                    level=level,
                    level_confidence=0.0 if level is None else 1.0,
                )
            reading = HudReading(
                ts=ts,
                frame=FrameRef(frame_id=int(row["file"])),
                detector="combat_hud",
                version="1",
                situation=Situation(row["situation"]) if row["situation"] else None,
                glow_at=ts if row["glow"] == "1" else None,
                hp=gauge(row["hp"]) if row["hp"] else None,
                mp=gauge(row["mp"]) if row["mp"] else None,
                target=target,
            )
            bar = SkillBarLook(
                None if row["q_ready"] == "" else row["q_ready"] == "1", row["busy"] or None
            )
            records += shadow.judge(reading, bar, START + datetime.timedelta(milliseconds=ms))
    return records


def only(records: list[FightRecord]) -> Fight:
    (fight,) = fights(records)
    return fight


def turns(fight: Fight) -> list[tuple[int, FightRule]]:
    """(frame, rule) of everything but attacks and waits."""
    quiet = {
        FightRule.ATTACK_Q,
        FightRule.ATTACK_BASIC,
        FightRule.WAIT_EFFECT,
        FightRule.WAIT_BUSY,
        FightRule.WAIT_TARGET,
    }
    return [
        (d.reading.frame.frame_id, FightRule(d.rule))
        for d in fight.decisions
        if d.rule not in quiet
    ]


# --- recorded fights -----------------------------------------------------------------------------

FIGHTS = {
    # The player strikes, runs into something else for 10 s and ends it with an area skill.
    "i106-s24-22": [(137, FightRule.FIGHT_START), (203, FightRule.FIGHT_OVER)],
    # The target frame is gone for a look; the Esc menu is open for two.
    "i46-s4-04": [(131, FightRule.FIGHT_START), (152, FightRule.FIGHT_OVER)],
    # Several attackers and a player who does nothing: half the health is gone after 16.5 s, all of
    # it 20 s later.
    "i60-s11-01": [
        (2252, FightRule.FIGHT_START),
        (2318, FightRule.FIGHT_LOW_HP),
        (2405, FightRule.FIGHT_OVER),
    ],
    # Three creatures one after another, the second one before and after the third.
    "i60-s14-03": [
        (823, FightRule.FIGHT_START),
        (849, FightRule.FIGHT_START),
        (857, FightRule.FIGHT_START),
        (963, FightRule.FIGHT_OVER),
    ],
    # Two poachers at once, with basic attacks only: the player needed 35 s and more than half of
    # the health.
    "i60-s14-04": [
        (691, FightRule.FIGHT_START),
        (812, FightRule.FIGHT_TOO_LONG),
        (845, FightRule.FIGHT_OVER),
    ],
    # An arsonist, a groundhog in the target frame in between, and the connection drops: the HUD
    # goes dark behind "Reconnecting...".
    "i60-s14-04-disconnect": [
        (885, FightRule.FIGHT_START),
        (905, FightRule.FIGHT_START),
        (952, FightRule.FIGHT_UNREADABLE),
    ],
}


@pytest.mark.parametrize("name", FIGHTS)
def test_the_rules_on_a_recorded_fight(name: str) -> None:
    fight = only(run(name))
    assert turns(fight) == FIGHTS[name]
    assert fight.wrong_attacks(FightParams()) == []
    times = [attack.reading.ts.monotonic_ns / 1e9 for attack in fight.attacks]
    assert len(times) >= 5
    assert all(later - earlier >= 0.7 for earlier, later in pairwise(times))


@pytest.mark.parametrize("name", FIGHTS)
@pytest.mark.parametrize("standing", [TargetStanding.CANDIDATE, TargetStanding.UNKNOWN])
def test_a_target_that_is_not_confirmed_is_never_struck(
    name: str, standing: TargetStanding
) -> None:
    fight = only(run(name, verdict=TargetVerdict(standing)))
    assert fight.attacks == []
    assert fight.stop is not None
    assert fight.stop.rule == FightRule.FIGHT_UNKNOWN_TARGET


@pytest.mark.parametrize("name", FIGHTS)
def test_on_a_map_that_is_not_allowed_nobody_is_struck(name: str) -> None:
    fight = only(run(name, map_allowed=False))
    assert fight.attacks == []
    assert fight.stop is not None
    assert fight.stop.rule == FightRule.FIGHT_MAP_NOT_ALLOWED


def test_an_open_menu_and_a_cast_hold_the_attack_back() -> None:
    fight = only(run("i46-s4-04"))
    waits = [d for d in fight.decisions if d.rule == FightRule.WAIT_BUSY]
    assert [(d.reading.frame.frame_id, d.reason.split(": ", 1)[1]) for d in waits] == [
        (136, "a panel is open (esc_menu_box)"),
        (144, "a cast bar is up"),
        (147, "a cast bar is up"),
    ]


def test_q_gives_way_to_the_basic_attack_while_it_cools_down() -> None:
    fight = only(run("i106-s24-22"))
    keys = {a.reading.frame.frame_id: a.key for a in fight.attacks}
    assert keys[191] is FightKey.SKILL_Q
    assert keys[195] is FightKey.SPACE  # the player has just used it


# --- the table -------------------------------------------------------------------------------


def test_one_row_a_fight() -> None:
    header, _, row = table(fights(run("i106-s24-22")), FightParams()).splitlines()
    assert header.count("|") == row.count("|")
    assert [cell.strip() for cell in row.strip("|").split("|")][2:] == [
        "171 hp (level 3)",
        "19 + 1",
        "2, 4",
        "+0.0 s / +0.3 s",
        "10.5 s",
        "-",
        "0",
    ]


def test_an_attack_that_breaks_the_conditions_is_counted() -> None:
    """The check looks at the records alone, so it also finds what the rules should not have
    let through."""
    records = run("i60-s11-01")
    fight = only(records)
    stop, attack = fight.stop, fight.attacks[0]
    assert stop is not None
    after_the_stop = attack.model_copy(update={"reading": stop.reading})
    candidate = attack.model_copy(update={"standing": TargetStanding.CANDIDATE})
    wrong = only([*records, after_the_stop, candidate]).wrong_attacks(FightParams())
    assert wrong == [after_the_stop, candidate]


# --- the command -----------------------------------------------------------------------------


def write(directory: Path, records: list[FightRecord]) -> None:
    fights_dir = directory / "fights"
    fights_dir.mkdir()
    day = records[0].captured_at.astimezone().date()
    text = "".join(dump_record(record) + "\n" for record in records)
    path_for(fights_dir, day).write_text(text, encoding="utf-8")


def days(records: list[FightRecord]) -> list[str]:
    day = records[0].captured_at.astimezone().date()
    return ["--from", str(day), "--to", str(day + datetime.timedelta(days=1))]


def test_the_command_reads_what_the_shadow_mode_wrote(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    records = run("i60-s11-01")
    write(tmp_path, records)
    command = [*days(records), "--data-root", str(tmp_path)]
    assert main([*command, "--details"]) == 0
    printed = capsys.readouterr().out
    assert "fight_low_hp +16.5 s" in printed
    assert "own health 1137/2305 is below 50%" in printed
    assert main([*command, "--run", "another"]) == 2


def test_the_command_fails_on_a_wrong_attack(tmp_path: Path) -> None:
    records = run("i106-s24-22")
    attack = only(records).attacks[0]
    wrong = attack.model_copy(update={"standing": TargetStanding.UNKNOWN})
    write(tmp_path, [*records, wrong])
    assert main([*days(records), "--data-root", str(tmp_path)]) == 1


def test_the_command_says_when_there_is_nothing_to_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--from", "2026-12-25", "--data-root", str(tmp_path)]) == 2
    assert "there is no fight in it" in capsys.readouterr().err
    assert main(["--recording", "i1/s1", "--data-root", str(tmp_path)]) == 2
    assert "frames.csv" in capsys.readouterr().err


def test_the_pictures_still_read_the_same() -> None:
    recordings = Path(ROOT or ".") / "recordings"
    if not ROOT or not (recordings / "i106" / "s24-22" / "frames.csv").is_file():
        pytest.skip("recordings/i106/s24-22 is not in AGL_DATA_ROOT")
    records = list(replay(recordings, "i106/s24-22", files=(119, 206)))
    fight = only(records)
    assert turns(fight) == FIGHTS["i106-s24-22"]
    sample = only(run("i106-s24-22"))
    assert [(a.key, a.reading.frame) for a in fight.attacks] == [
        (a.key, a.reading.frame) for a in sample.attacks
    ]
    assert [(a.kind, a.amount) for a in fight.acts] == [(a.kind, a.amount) for a in sample.acts]
