"""From looks to records: when a creature is new, known, confirmed or merged (Issue #127, criteria
7, 9, 10 and 11). Every row of the table "读数互相矛盾时" in the Issue has a test here."""

from collections.abc import Callable
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from agl_agent.ocr import TextRecognizer
from agl_agent.ocr.testing import FakeTextRecognizer
from agl_workbench.archive.evidence import Look
from agl_workbench.archive.testing import (
    PLAYER,
    ArchiveRig,
    LookMaker,
    draw_name,
    read_drawn,
)
from agl_workbench.archive.tracker import GONE_S, STABLE_LOOKS
from agl_workbench.db.records import utc_text
from agl_workbench.db.testing import MOMENT, DatabaseRig

NAMES = ("偷猎者", "黑斑羚", "美洲狮", "瘦削的采集者", "瘦削的拾荒者")
READS = read_drawn({name: name for name in NAMES})
SECOND = 20
"""Looks in a second."""
MONSTERS = "SELECT monster_id, name, tier, status, merged_into FROM monsters ORDER BY monster_id"
VERSIONS = (
    "SELECT monster_id, max_hp, max_mp, portrait_id IS NOT NULL FROM monster_versions "
    "ORDER BY version_id"
)


@pytest.fixture
def archive(tmp_path: Path) -> ArchiveRig:
    return ArchiveRig(DatabaseRig(tmp_path))


def meet(
    archive: ArchiveRig,
    looks: LookMaker,
    *kinds: Callable[[], Look],
    count: int = SECOND,
    recognizer: TextRecognizer | None = READS,
) -> None:
    """One run: `count` looks at each of `kinds` in turn, then nothing for long enough."""
    archivist = archive.archivist(looks, recognizer)
    for kind in kinds:
        for _ in range(count):
            archivist.look(kind())
    for _ in range(round(GONE_S * SECOND) + 1):
        archivist.look(looks.quiet())
    archivist.close()


def another_day(run_id: str = "r2", days: int = 1) -> LookMaker:
    return LookMaker(run_id, MOMENT + timedelta(days=days))


# --- the example in the Issue ---------------------------------------------------------------------


def test_a_creature_is_confirmed_by_itself_and_then_only_seen_again(archive: ArchiveRig) -> None:
    first = LookMaker()
    meet(archive, first, first.target)
    assert archive.db.query(MONSTERS) == [(1, "偷猎者", 3, "confirmed", None)]
    assert archive.db.query(VERSIONS) == [(1, 480, 138, 1)]
    times = "SELECT first_seen_at, last_seen_at FROM monsters"
    before = archive.db.query(times)

    second = another_day()
    meet(archive, second, second.target)
    assert archive.db.query(MONSTERS) == [(1, "偷猎者", 3, "confirmed", None)]
    assert len(archive.db.query(VERSIONS)) == 1
    ((first_seen, last_seen),) = archive.db.query(times)
    assert first_seen == before[0][0]
    assert str(last_seen) > utc_text(MOMENT + timedelta(days=1))
    assert archive.db.query("SELECT run_id, monster_id FROM encounters ORDER BY encounter_id") == [
        ("r1", 1),
        ("r2", 1),
    ]
    assert archive.db.query("SELECT kind, count(*) FROM images GROUP BY kind ORDER BY kind") == [
        ("monster_portrait", 1),
        ("name", 1),
        ("player_portrait", 1),
    ]


# --- readings that contradict each other ----------------------------------------------------------


def test_a_name_with_a_wrong_character_belongs_to_the_known_creature(archive: ArchiveRig) -> None:
    first, second = LookMaker(), another_day()
    meet(archive, first, first.target)
    wrong = read_drawn({"偷猪者": "偷猪者"})
    meet(archive, second, lambda: second.target("偷猪者"), recognizer=wrong)
    assert archive.db.query(MONSTERS) == [(1, "偷猎者", 3, "confirmed", None)]
    assert archive.db.query(
        "SELECT DISTINCT name_raw, monster_id FROM observations WHERE run_id = 'r2' "
        "AND subject = 'target' AND name_raw IS NOT NULL"
    ) == [("偷猪者", 1)], "the raw reading is kept"


@pytest.mark.parametrize(
    ("why", "values"),
    [
        ("other maxima", {"max_hp": 343, "hp": 343}),
        ("another level", {"tier": 2}),
        ("another portrait", {"portrait": 99}),
    ],
)
def test_a_similar_name_is_another_creature_when_anything_else_differs(
    archive: ArchiveRig, why: str, values: dict[str, Any]
) -> None:
    looks = LookMaker()
    meet(archive, looks, lambda: looks.target("瘦削的拾荒者"))
    later = another_day()
    meet(archive, later, lambda: later.target("瘦削的采集者", **values))
    names = [row[1] for row in archive.db.query(MONSTERS)]
    assert names == ["瘦削的拾荒者", "瘦削的采集者"], why


def test_other_maxima_are_a_new_version_of_the_same_creature(archive: ArchiveRig) -> None:
    first, second = LookMaker(), another_day()
    meet(archive, first, first.target)
    meet(archive, second, lambda: second.target(hp=500, max_hp=500))
    assert archive.db.query(MONSTERS) == [(1, "偷猎者", 3, "confirmed", None)]
    assert archive.db.query(VERSIONS) == [(1, 480, 138, 1), (1, 500, 138, 1)]


def test_another_portrait_is_a_new_version_too(archive: ArchiveRig) -> None:
    first, second = LookMaker(), another_day()
    meet(archive, first, first.target)
    meet(archive, second, lambda: second.target(portrait=99))
    assert archive.db.query(VERSIONS) == [(1, 480, 138, 1), (1, 480, 138, 1)]


def test_the_same_name_with_another_level_is_another_creature(archive: ArchiveRig) -> None:
    first, second = LookMaker(), another_day()
    meet(archive, first, first.target)
    meet(archive, second, lambda: second.target(tier=2))
    assert archive.db.query(MONSTERS) == [
        (1, "偷猎者", 3, "confirmed", None),
        (2, "偷猎者", 2, "confirmed", None),
    ]


def test_a_name_that_reads_differently_when_shifted_stays_a_candidate(archive: ArchiveRig) -> None:
    looks, texts = LookMaker(), iter(["偷猎者", "偷猪者"] * 20)
    unsure = FakeTextRecognizer(read=lambda _: next(texts))
    meet(archive, looks, looks.target, recognizer=unsure)
    assert archive.db.query(MONSTERS) == [(1, None, 3, "candidate", None)]
    ((picture, raw),) = archive.db.query(
        "SELECT DISTINCT path, name_raw FROM monsters JOIN images i ON i.image_id = name_image_id "
        "JOIN observations USING (monster_id) WHERE name_raw IS NOT NULL"
    )
    assert (archive.db.files.images / str(picture)).is_file(), "kept for a better reading"
    assert raw == "偷猎者"

    better = another_day()
    meet(archive, better, better.target)
    assert archive.db.query(MONSTERS) == [(1, "偷猎者", 3, "confirmed", None)], "the same plate"


def test_a_missed_character_shows_in_the_width(archive: ArchiveRig) -> None:
    looks = LookMaker()
    meet(archive, looks, looks.target, recognizer=read_drawn({"偷猎者": "偷者"}))
    assert archive.db.query(MONSTERS) == [(1, None, 3, "candidate", None)]


def test_a_changed_target_begins_a_new_encounter(archive: ArchiveRig) -> None:
    looks = LookMaker()
    meet(
        archive,
        looks,
        looks.target,
        lambda: looks.target("黑斑羚", tier=2, hp=543, max_hp=543, mp=68, max_mp=68, portrait=20),
    )
    assert archive.db.query(
        "SELECT name, outcome, last_frame_id - first_frame_id + 1 FROM encounters "
        "JOIN monsters USING (monster_id) ORDER BY encounter_id"
    ) == [("偷猎者", "target_changed", SECOND), ("黑斑羚", "target_gone", SECOND)]


def test_one_odd_look_does_not_break_an_encounter(archive: ArchiveRig) -> None:
    looks = LookMaker()
    archivist = archive.archivist(looks, READS)
    for number in range(SECOND):
        archivist.look(looks.target("黑斑羚" if number == 10 else "偷猎者"))
    archivist.close()
    assert archive.db.query("SELECT count(*) FROM encounters") == [(1,)]
    assert archive.db.query(MONSTERS) == [(1, "偷猎者", 3, "confirmed", None)]


# --- candidates and doubles -----------------------------------------------------------------------


def test_without_text_recognition_candidates_wait_for_their_name(archive: ArchiveRig) -> None:
    for days in range(2):
        looks = another_day(f"r{days}", days)
        meet(archive, looks, looks.target, recognizer=None)
        assert archive.db.query(MONSTERS) == [(1, None, 3, "candidate", None)], "one, not two"
    named = another_day("r9", 9)
    meet(archive, named, named.target)
    assert archive.db.query(MONSTERS) == [(1, "偷猎者", 3, "confirmed", None)]
    assert archive.db.query("SELECT DISTINCT monster_id FROM encounters") == [(1,)]


def test_a_level_nobody_knows_yet_leaves_a_candidate(archive: ArchiveRig) -> None:
    first, second = LookMaker(), another_day()
    slow = 4 * SECOND  # incomplete evidence is waited for a while
    meet(archive, first, lambda: first.target(tier=None), count=slow)
    assert archive.db.query(MONSTERS) == [(1, "偷猎者", None, "candidate", None)]
    meet(archive, second, second.target)
    assert archive.db.query(MONSTERS) == [(1, "偷猎者", 3, "confirmed", None)]


def test_a_second_record_of_one_creature_is_marked_merged_and_kept(archive: ArchiveRig) -> None:
    """An uncertain reading of a plate drawn a little differently, then a certain one."""
    first, second = LookMaker(), another_day()
    texts = iter(["偷猪者", "偷者"] * 20)
    meet(
        archive,
        first,
        lambda: first.target("偷猪者"),
        recognizer=FakeTextRecognizer(read=lambda _: next(texts)),
    )
    meet(archive, second, second.target)
    assert archive.db.query(MONSTERS) == [
        (1, None, 3, "merged", 2),
        (2, "偷猎者", 3, "confirmed", None),
    ]
    again = another_day("r3", 3)
    meet(archive, again, lambda: again.target("偷猪者"), recognizer=None)
    assert archive.db.query("SELECT monster_id FROM encounters WHERE run_id = 'r3'") == [(2,)]


def unsteady(*texts: str) -> TextRecognizer:
    reads = iter(texts * 20)
    return FakeTextRecognizer(read=lambda _: next(reads))


def meet_red(
    archive: ArchiveRig, looks: LookMaker, name: str, recognizer: TextRecognizer | None = READS
) -> None:
    """An encounter in which the portrait is never at rest."""
    archivist = archive.archivist(looks, recognizer)
    for number in range(4 * SECOND):
        archivist.look(looks.target(name, portrait=number))
    archivist.close()


def test_a_candidate_whose_portrait_nobody_has_seen_is_not_merged(archive: ArchiveRig) -> None:
    """Otherwise its plate would count as the confirmed creature's."""
    first, second = LookMaker(), another_day()
    meet_red(archive, first, "偷猪者", unsteady("偷猪者", "偷者"))
    meet(archive, second, second.target)
    assert archive.db.query(MONSTERS) == [
        (1, None, 3, "candidate", None),
        (2, "偷猎者", 3, "confirmed", None),
    ]


def test_a_similar_name_without_a_portrait_waits(archive: ArchiveRig) -> None:
    """Neither the known creature nor a new one, until the portrait tells."""
    first, second, third = LookMaker(), another_day(), another_day("r3", 2)
    meet(archive, first, first.target)
    reads = read_drawn({"偷猪者": "偷猪者"})
    meet_red(archive, second, "偷猪者", reads)
    assert archive.db.query(MONSTERS) == [(1, "偷猎者", 3, "confirmed", None)]
    assert archive.db.query("SELECT monster_id FROM encounters WHERE run_id = 'r2'") == [(None,)]
    meet(archive, third, lambda: third.target("偷猪者", portrait=99), recognizer=reads)
    assert archive.db.query(MONSTERS)[1:] == [(2, "偷猪者", 3, "confirmed", None)]
    assert archive.db.query("SELECT monster_id FROM encounters WHERE run_id = 'r2'") == [(2,)]


def test_a_nameless_candidate_does_not_take_a_misread_name(archive: ArchiveRig) -> None:
    first, second, third = LookMaker(), another_day(), another_day("r3", 2)
    meet(archive, first, lambda: first.target("偷猪者"), recognizer=None)
    meet(archive, second, second.target)
    meet(
        archive,
        third,
        lambda: third.target("偷猪者"),
        recognizer=read_drawn({"偷猪者": "偷猪者"}),
    )
    assert archive.db.query(MONSTERS) == [
        (1, None, 3, "merged", 2),
        (2, "偷猎者", 3, "confirmed", None),
    ]


def test_a_covered_name_never_makes_a_confirmed_creature(archive: ArchiveRig) -> None:
    looks = LookMaker()
    whole = draw_name("瘦削的拾荒者")
    whole[:, 56:] = (174, 204, 233)
    archivist = archive.archivist(looks, FakeTextRecognizer(read=lambda _: "瘦削的"))
    for _ in range(SECOND):
        archivist.look(replace(looks.target(), name=whole))
    archivist.close()
    assert archive.db.query(MONSTERS) == [(1, None, 3, "candidate", None)]


# --- how much it takes ----------------------------------------------------------------------------


def test_too_few_looks_find_a_creature_but_never_add_one(archive: ArchiveRig) -> None:
    short = LookMaker()
    meet(archive, short, short.target, count=STABLE_LOOKS - 1)
    assert archive.db.query(MONSTERS) == []
    assert archive.db.query("SELECT monster_id, outcome FROM encounters") == [(None, "target_gone")]
    known, glimpse = another_day(), another_day("r3", 2)
    meet(archive, known, known.target)
    meet(archive, glimpse, glimpse.target, count=STABLE_LOOKS - 1)
    assert archive.db.query("SELECT DISTINCT monster_id FROM encounters") == [(1,)], "the first too"


def test_a_reading_that_stays_the_same_is_stored_twice_a_second(archive: ArchiveRig) -> None:
    looks = LookMaker()
    meet(archive, looks, looks.target, count=10 * SECOND)
    ((rows,),) = archive.db.query("SELECT count(*) FROM observations WHERE subject = 'target'")
    assert rows == 20


def test_a_red_portrait_is_never_kept(archive: ArchiveRig) -> None:
    looks = LookMaker()
    archivist = archive.archivist(looks, READS)
    for number in range(3 * SECOND):
        archivist.look(looks.target(red=number % 20 < 8))  # a hit a second, red for 0.4 s
    archivist.close()
    ((count,),) = archive.db.query("SELECT count(*) FROM images WHERE kind = 'monster_portrait'")
    assert count == 1
    assert archive.db.query(VERSIONS) == [(1, 480, 138, 1)]


def test_a_portrait_seen_at_rest_later_completes_the_version(archive: ArchiveRig) -> None:
    first, second = LookMaker(), another_day()
    archivist = archive.archivist(first, READS)
    for number in range(SECOND):
        archivist.look(first.target(portrait=number))  # never the same twice: fading all the time
    archivist.close()
    assert archive.db.query(VERSIONS) == [(1, 480, 138, 0)]
    meet(archive, second, second.target)
    assert archive.db.query(VERSIONS) == [(1, 480, 138, 1)]


def test_pictures_that_differ_by_rounding_are_the_same(archive: ArchiveRig) -> None:
    """The game's portraits at rest differ by 1 now and then (`recordings/i60/s11-01`)."""
    for days in range(3):
        looks = another_day(f"r{days}", days)
        meet(archive, looks, lambda looks=looks, days=days: looks.target(noise=days % 2))
    assert archive.db.query(MONSTERS) == [(1, "偷猎者", 3, "confirmed", None)]
    assert archive.db.query(VERSIONS) == [(1, 480, 138, 1)]
    ((count,),) = archive.db.query("SELECT count(*) FROM images WHERE kind <> 'player_portrait'")
    assert count == 2


def test_two_portraits_in_one_encounter_are_two_versions(archive: ArchiveRig) -> None:
    looks = LookMaker()
    archivist = archive.archivist(looks, READS)
    for number in range(6 * SECOND):
        archivist.look(looks.target(portrait=10 if number < 2 * SECOND else 99))
    archivist.close()
    assert archive.db.query(VERSIONS) == [(1, 480, 138, 1), (1, 480, 138, 1)]
    starts = archive.db.query("SELECT DISTINCT first_seen_at FROM monster_versions")
    assert len(starts) == 2


def test_the_number_of_pictures_is_limited(tmp_path: Path) -> None:
    archive, looks = ArchiveRig(DatabaseRig(tmp_path), max_images=1), LookMaker()
    meet(archive, looks, looks.target)
    assert archive.db.query("SELECT count(*) FROM images") == [(1,)]
    assert archive.store.full
    assert archive.db.query(MONSTERS) == [(1, "偷猎者", 3, "confirmed", None)], "rows go on"


# --- the encounter --------------------------------------------------------------------------------


def fight(archive: ArchiveRig, *looks: Look) -> tuple[object, ...]:
    maker_run = looks[0].reading.frame
    assert maker_run is not None
    archivist = archive.archivist(LookMaker(), READS)
    for look in looks:
        archivist.look(look)
    archivist.close()
    (row,) = archive.db.query(
        "SELECT outcome, attacked_us, damage_taken, attacks_made, first_blow FROM encounters"
    )
    return row


def test_who_struck_first_and_how_it_ended(archive: ArchiveRig) -> None:
    looks = LookMaker()
    gone = [looks.target() for _ in range(5)] + [looks.target(damage=29)]
    gone += [looks.target(hp=300, damage=29), looks.target(hp=0)]
    gone += [looks.quiet() for _ in range(round(GONE_S * SECOND) + 1)]
    assert fight(archive, *gone) == ("defeated", 1, 58, 2, "target")


def test_it_struck_first_although_the_damage_was_read_later(archive: ArchiveRig) -> None:
    looks = LookMaker()
    (hit,) = looks.target(damage=29).hits
    unread = hit.model_copy(update={"hp_after": None, "damage": None, "flash": True})
    row = fight(
        archive,
        looks.target(),
        replace(looks.target(), hits=(unread,)),
        replace(looks.target(), hits=(hit.model_copy(update={"revision": 2}),)),
        looks.target(hp=400),
        *(looks.quiet() for _ in range(round(GONE_S * SECOND) + 1)),
    )
    assert row == ("target_gone", 1, 29, 1, "target")


def test_we_struck_first(archive: ArchiveRig) -> None:
    looks = LookMaker()
    row = fight(
        archive,
        *(looks.target() for _ in range(5)),
        looks.target(hp=400),
        looks.target(hp=400, damage=29),
        *(looks.quiet() for _ in range(round(GONE_S * SECOND) + 1)),
    )
    assert row == ("target_gone", 1, 29, 1, "us")


def test_a_hit_after_the_target_frame_went_away_does_not_count(archive: ArchiveRig) -> None:
    looks = LookMaker()
    row = fight(
        archive,
        *(looks.target() for _ in range(5)),
        looks.quiet(damage=33),
        *(looks.quiet() for _ in range(round(GONE_S * SECOND) + 1)),
    )
    assert row == ("target_gone", 0, 0, 0, None)


def test_a_hit_just_before_the_target_frame_counts(archive: ArchiveRig) -> None:
    looks = LookMaker()
    row = fight(
        archive,
        looks.quiet(damage=33),
        *(looks.target() for _ in range(5)),
        *(looks.quiet() for _ in range(round(GONE_S * SECOND) + 1)),
    )
    assert row == ("target_gone", 1, 33, 0, "target")


def test_nobody_knows_who_began_a_fight_that_was_on_already(archive: ArchiveRig) -> None:
    looks = LookMaker()
    row = fight(archive, *(looks.target(hp=300 - n, damage=29 * (n == 3)) for n in range(6)))
    assert row == ("cut_off", 1, 29, 5, None)


def test_a_peaceful_encounter_and_its_map(archive: ArchiveRig) -> None:
    archive.add_map("Fractured Ground")
    looks = LookMaker()
    archivist = archive.archivist(looks, READS, current_map=lambda: "Fractured Ground")
    for _ in range(SECOND):
        archivist.look(looks.target())
    for _ in range(round(GONE_S * SECOND) + 1):
        archivist.look(looks.quiet())
    assert archive.db.query(
        "SELECT maps.name, attacked_us, damage_taken, first_blow FROM encounters "
        "JOIN maps USING (map_id)"
    ) == [("Fractured Ground", 0, 0, None)]


def test_a_map_nobody_has_written_yet_is_added(archive: ArchiveRig) -> None:
    looks = LookMaker()
    archivist = archive.archivist(looks, READS, current_map=lambda: "Steppe Cross")
    for _ in range(SECOND):
        archivist.look(looks.target())
    archivist.close()
    assert archive.db.query("SELECT maps.name, tier FROM encounters JOIN maps USING (map_id)") == [
        ("Steppe Cross", None)
    ]


def test_a_pause_of_the_capture_ends_the_encounter(archive: ArchiveRig) -> None:
    looks = LookMaker()
    archivist = archive.archivist(looks, READS)
    for _ in range(2):
        for _ in range(SECOND):
            archivist.look(looks.target())
        looks.wait(600)
    archivist.close()
    assert archive.db.query("SELECT count(*) FROM encounters") == [(2,)]


# --- twice ----------------------------------------------------------------------------------------


def test_the_same_looks_twice_change_nothing(archive: ArchiveRig) -> None:
    def run() -> None:
        looks = LookMaker()
        meet(archive, looks, looks.target, lambda: looks.target("黑斑羚", tier=2, portrait=20))

    run()
    once = archive.db.content()
    run()
    assert archive.db.content() == once


def test_a_recording_of_an_encounter_archived_live_adds_nothing(archive: ArchiveRig) -> None:
    live = LookMaker()
    meet(archive, live, live.target, count=SECOND)
    once = archive.db.content()
    recorded = LookMaker(frame=105)  # it began a little later
    archivist = archive.archivist(recorded, READS)
    for _ in range(SECOND // 2):
        archivist.look(recorded.target())
    archivist.close()
    assert archive.db.content() == once


# --- the player (criterion 11) --------------------------------------------------------------------


def test_the_players_versions_go_to_and_fro_without_new_rows(archive: ArchiveRig) -> None:
    looks = LookMaker()
    own = FakeTextRecognizer(read=lambda _: PLAYER)
    archivist = archive.archivist(looks, own)
    for max_mp in (352, 319, 352, 319):
        for _ in range(SECOND):
            archivist.look(looks.quiet(max_mp=max_mp))
    versions = "SELECT max_hp, max_mp, first_seen_at, last_seen_at FROM character_versions"
    rows = archive.db.query(versions)
    assert [row[:2] for row in rows] == [(2307, 352), (2307, 319)]
    assert all(str(row[3]) > str(row[2]) for row in rows), "seen again later"
    assert archive.db.query("SELECT name FROM characters") == [(PLAYER,)]
    for _ in range(SECOND):
        archivist.look(looks.quiet(avatar=90))
    assert len(archive.db.query(versions)) == 3, "another avatar"
    assert archive.db.query(
        "SELECT count(DISTINCT portrait_id), min(character_id) FROM observations "
        "WHERE subject = 'self'"
    ) == [(2, 1)]


def test_the_player_gets_the_name_once_it_can_be_read(archive: ArchiveRig) -> None:
    for days, recognizer in enumerate([None, FakeTextRecognizer(read=lambda _: PLAYER), None]):
        looks = another_day(f"r{days}", days)
        archivist = archive.archivist(looks, recognizer)
        for _ in range(SECOND):
            archivist.look(looks.quiet())
    assert archive.db.query("SELECT name FROM characters") == [(PLAYER,)]


def test_drawn_names_look_like_the_games() -> None:
    assert draw_name("偷猎者").shape == (22, 112, 3)
