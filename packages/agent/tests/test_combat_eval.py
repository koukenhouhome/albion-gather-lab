"""Labelling recordings of fights and scoring the health bar reading on them (Issue #142).

The recordings are drawn (`agl_agent.state.combat.testing`), so all of this runs in CI. They say
nothing about how well real frames are read: that is what the holdout set is for.
"""

import csv
import json
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from itertools import pairwise
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

import agl_agent.combat_eval.__main__ as cli
from agl_agent.combat_eval.labels import (
    CLIP_COLUMNS,
    FIGURE_COLUMNS,
    HIT_COLUMNS,
    SITUATION_COLUMNS,
    Clip,
    ClipFrame,
    Hit,
    Shown,
    Stay,
    all_picks,
    coverage,
    load_clips,
    load_labels,
    load_situations,
    picks,
)
from agl_agent.combat_eval.ledger import LedgerError, committed_code, entries, ledger_path
from agl_agent.combat_eval.replay import replay
from agl_agent.combat_eval.score import Criteria, match_hits, score
from agl_agent.combat_eval.sheets import build, draw_sheets
from agl_agent.node_done.labels import LabelError
from agl_agent.state.combat.testing import draw_hud
from agl_contracts import FrameRef, HitEvent, Timestamp
from agl_contracts.assets import format_listing, scan_tree, tree_hash

START = datetime(2026, 12, 26, 12, 0, tzinfo=timezone(timedelta(hours=9)))
TARGET = {"target_hp": "171/171"}
FIGHT = TARGET | {"glow": True}

# A segment: how many frames (4 a second) show what. Frame i of a segment has id 100 + 10 i.
QUIET: tuple[int, dict[str, Any]] = (16, {})
SELECTED = (14, TARGET)
FIRST_BLOOD = (8, FIGHT)
HURT = (12, FIGHT | {"hp": "2278/2307"})
HURT_AGAIN = (10, FIGHT | {"hp": "2249/2307"})
STORY: Sequence[tuple[int, dict[str, Any]]] = (QUIET, SELECTED, FIRST_BLOOD, HURT, HURT_AGAIN)
SITUATIONS = (
    ("100", "no_target", "no", "", "no", ""),
    ("260", "selected", "yes", "scavenger", "no", ""),
    ("400", "fighting", "yes", "scavenger", "no", ""),
)
HITS = (("480", "2307", "2278", ""), ("600", "2278", "2249", ""))


def write(path: Path, columns: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


def record(directory: Path, start: datetime, avatar: tuple[int, int, int] | None) -> None:
    """A recording as the workbench writes it."""
    directory.mkdir(parents=True)
    rows: list[list[object]] = []
    look: dict[str, Any] = {} if avatar is None else {"avatar": avatar}
    for count, shown in STORY:
        _, data = cv2.imencode(".png", draw_hud(**shown, **look)[..., :3])
        for _ in range(count):
            i = len(rows)
            (directory / f"f{i:03d}.png").write_bytes(data.tobytes())
            at = start + timedelta(seconds=i / 4)
            ns = round(start.timestamp() * 1e9) + i * 250_000_000
            rows.append([f"f{i:03d}.png", 100 + 10 * i, ns, ns, at.isoformat()])
    write(
        directory / "frames.csv",
        ("file", "frame_id", "monotonic_ns", "session_ns", "captured_local"),
        rows,
    )


@pytest.fixture(scope="module")
def data_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("data")
    record(root / "recordings" / "i1" / "s1-01", START, None)
    record(root / "recordings" / "i1" / "s2-01", START + timedelta(hours=1), (60, 160, 60))
    return root


CLIPS = (
    ("c1", "s1", "recordings/i1/s1-01", "", "", "day", "old", ""),
    ("c2", "s2", "recordings/i1/s2-01", "", "", "night", "new", ""),
)


@pytest.fixture
def dataset(data_root: Path, tmp_path: Path) -> Path:
    """A labelled set of both recordings, the numbers read off the story."""
    directory = tmp_path / "set"
    directory.mkdir()
    write(directory / "clips.csv", CLIP_COLUMNS, CLIPS)
    build(directory, data_root)
    label(directory)
    return directory


def label(directory: Path, situations: Sequence[Sequence[str]] = SITUATIONS) -> None:
    clips = ("c1", "c2")
    write(
        directory / "situations.csv",
        SITUATION_COLUMNS,
        [(clip, *row) for clip in clips for row in situations],
    )
    write(directory / "hits.csv", HIT_COLUMNS, [(clip, *row) for clip in clips for row in HITS])
    _, stays = load_situations(directory)
    write(
        directory / "figures.csv",
        FIGURE_COLUMNS,
        [numbers(p.stay, p.frame) for p in all_picks(stays)],
    )


def numbers(stay: Stay, frame: ClipFrame) -> tuple[object, ...]:
    hp = "2307/2307"
    for at, _, after, _ in HITS:
        if frame.frame_id >= int(at):
            hp = f"{after}/2307"
    target = ("171/171", "71/71") if stay.target else ("", "")
    return (stay.clip, frame.frame_id, hp, "352/352", *target, "")


def clip_frames(count: int, step_s: float = 0.25) -> tuple[ClipFrame, ...]:
    return tuple(
        ClipFrame(f"{i}.png", i, round(i * step_s * 1e9), 0, START + timedelta(seconds=i * step_s))
        for i in range(count)
    )


def stay(count: int, situation: Shown = Shown.FIGHTING) -> Stay:
    return Stay("c", situation, True, "x", False, clip_frames(count))


# --- which frames count ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("frames", "expected"),
    [
        (4, []),  # 0.75 s: nothing after the first second
        (5, [4]),
        (12, [4]),  # up to 2.75 s: no room for a second one
        (13, [4, 12]),
        (21, [4, 12, 20]),
        (201, [4, 53, 102, 151, 200]),  # 50 s: five, spread over all of it
    ],
)
def test_picks_are_spread_and_skip_the_first_second(frames: int, expected: list[int]) -> None:
    assert [pick.frame.frame_id for pick in picks(stay(frames))] == expected


def test_picks_keep_their_distance_when_frames_were_dropped() -> None:
    frames = tuple(f for f in clip_frames(60) if not 8 <= f.frame_id <= 18)
    chosen = picks(Stay("c", Shown.SELECTED, True, "x", False, frames))
    times = [pick.frame.monotonic_ns / 1e9 for pick in chosen]
    assert len(times) >= 2
    assert all(b - a >= 2.0 for a, b in pairwise(times))


def test_hidden_and_unclear_frames_are_never_picked() -> None:
    assert picks(stay(80, Shown.HIDDEN)) == picks(stay(80, Shown.UNCLEAR)) == []


# --- building and labelling ----------------------------------------------------------------------


def test_build_cuts_the_recording_and_leaves_existing_clips_alone(
    data_root: Path, tmp_path: Path
) -> None:
    row = ("c1", "s1", "recordings/i1/s1-01", "f010.png", "f019.png", "day", "old", "")
    write(tmp_path / "clips.csv", CLIP_COLUMNS, [row])
    assert "10 frames" in build(tmp_path, data_root)[0]
    assert [f.file for f in load_clips(tmp_path)["c1"].frames][::9] == ["f010.png", "f019.png"]
    assert len(list((tmp_path / "c1").glob("*.png"))) == 10
    (tmp_path / "hits.csv").write_text("mine", encoding="utf-8")
    assert build(tmp_path, data_root) == ["c1: already there"]
    assert (tmp_path / "hits.csv").read_text(encoding="utf-8") == "mine"


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (("c", "s", "../x", "", "", "day", "a", ""), "below the data directory"),
        (("c", "s", "recordings/i1/s1-01", "no.png", "", "day", "a", ""), "not a frame"),
        (("c", "s", "recordings/i1/s1-01", "f005.png", "f001.png", "day", "a", ""), "before its"),
        (("c", "s", "recordings/i1/s1-01", "", "", "noon", "a", ""), "lighting"),
        (("../c", "s", "recordings/i1/s1-01", "", "", "day", "a", ""), "invalid"),
    ],
)
def test_bad_clip_rows_are_refused(
    data_root: Path, tmp_path: Path, row: Sequence[str], message: str
) -> None:
    write(tmp_path / "clips.csv", CLIP_COLUMNS, [row])
    with pytest.raises(LabelError, match=message):
        build(tmp_path, data_root)


def test_a_recording_of_another_size_is_refused(data_root: Path, tmp_path: Path) -> None:
    root = tmp_path / "root"
    big = root / "recordings" / "big"
    big.mkdir(parents=True)
    _, data = cv2.imencode(".png", np.zeros((2160, 3840, 3), np.uint8))
    (big / "a.png").write_bytes(data.tobytes())
    columns = ("file", "frame_id", "monotonic_ns", "session_ns", "captured_local")
    write(big / "frames.csv", columns, [("a.png", 1, 1, 1, START.isoformat())])
    row = ("c", "s", "recordings/big", "", "", "day", "a", "")
    write(tmp_path / "clips.csv", CLIP_COLUMNS, [row])
    with pytest.raises(LabelError, match="3840x2160"):
        build(tmp_path, root)
    assert not (tmp_path / "c").exists()


def test_every_problem_in_the_labels_is_listed(dataset: Path) -> None:
    write(
        dataset / "situations.csv",
        SITUATION_COLUMNS,
        [
            ("c1", "110", "no_target", "yes", "x", "no", ""),
            ("c1", "260", "selected", "no", "", "maybe", ""),
            ("c1", "261", "fighting", "yes", "", "no", ""),
            ("c2", "100", "unclear", "no", "", "no", ""),
            ("c9", "100", "asleep", "no", "", "no", ""),
        ],
    )
    with pytest.raises(LabelError) as caught:
        load_labels(dataset)
    for part in (
        "no_target cannot have a target",
        "first row of c1 must start at 100",
        "selected needs a target",
        "mounted must be yes or no",
        "261 is not a frame",
        "name the creature",
        "unclear needs a note",
        "'c9' is not in clips.csv",
        "'asleep' is unknown",
    ):
        assert part in str(caught.value)


def test_figures_must_be_exactly_the_picked_frames(dataset: Path) -> None:
    rows = list(csv.reader((dataset / "figures.csv").open(encoding="utf-8")))[1:]
    dropped = rows.pop(0)
    rows[0][2] = "2308/2307"
    rows[1][3] = "352"
    rows.append(["c1", "100", "2307/2307", "352/352", "", "", ""])
    write(dataset / "figures.csv", FIGURE_COLUMNS, rows)
    with pytest.raises(LabelError) as caught:
        load_labels(dataset)
    for part in (
        f"picked frame {dropped[1]} of c1 is missing",
        "above its maximum",
        "not current/maximum",
        "frame 100 is not a picked frame",
    ):
        assert part in str(caught.value)


def test_clips_must_be_in_the_order_they_were_recorded(dataset: Path) -> None:
    write(dataset / "clips.csv", CLIP_COLUMNS, CLIPS[::-1])
    with pytest.raises(LabelError, match="recorded before"):
        load_clips(dataset)


def test_a_missing_picture_and_a_hit_on_the_first_frame_are_problems(dataset: Path) -> None:
    write(dataset / "hits.csv", HIT_COLUMNS, [("c1", "100", "9", "8", "")])
    with pytest.raises(LabelError, match="start the clip earlier"):
        load_labels(dataset)
    (dataset / "c2" / "f003.png").unlink()
    with pytest.raises(LabelError, match=r"c2/f003\.png is listed"):
        load_labels(dataset)


def test_coverage_counts_the_first_avatar_apart(dataset: Path) -> None:
    counted = {what: count for what, count, _ in coverage(load_labels(dataset))}
    assert counted["sessions"] == 2
    assert counted["day clips"] == counted["night clips"] == 1
    assert counted["hits"] == 2
    assert counted["creatures that struck"] == 1
    assert counted["times only selected"] == 1
    assert counted["other avatar: only selected"] == 1
    assert counted["other avatar: struck in a fight"] == 1
    assert counted["target lost in a fight"] == 0


def test_a_target_lost_in_a_fight_is_counted(dataset: Path) -> None:
    label(dataset, [*SITUATIONS, ("500", "fighting", "no", "", "no", "")])
    counted = {what: count for what, count, _ in coverage(load_labels(dataset))}
    assert counted["target lost in a fight"] == 1


def test_sheets_never_go_into_the_dataset(dataset: Path, tmp_path: Path) -> None:
    clip = load_clips(dataset)["c1"]
    with pytest.raises(LabelError, match="inside the dataset"):
        draw_sheets(dataset, clip, clip.frames, dataset / "sheets")
    written = draw_sheets(dataset, clip, clip.frames[:7], tmp_path / "out", columns=2, rows=2)
    assert [path.name for path in written] == [
        "c1-0000100-0000130-4.png",
        "c1-0000140-0000160-3.png",
    ]


# --- scoring -------------------------------------------------------------------------------------


def test_a_drawn_fight_is_scored_as_labelled(dataset: Path) -> None:
    labels = load_labels(dataset)
    replayed = replay(dataset, list(labels.clips.values()))
    for changed in (False, True):
        result = score(labels, replayed, changed=changed)
        assert result.situations
        assert all(j.right for j in result.situations)
        assert all(j.right for j in result.figures)
        assert [h.damage_right for h in result.hits] == [True, True]
        assert result.extra == ()
        # The second look with the glow makes it a fight: right after the change it is still off.
        assert result.all_frames[("fighting", "selected")] == 1


def test_wrong_labels_show_as_misses_extras_and_misread_numbers(dataset: Path) -> None:
    write(
        dataset / "hits.csv",
        HIT_COLUMNS,
        [("c1", "480", "2307", "2270", ""), ("c1", "120", "9", "8", "")],
    )
    text = (dataset / "figures.csv").read_text(encoding="utf-8")
    (dataset / "figures.csv").write_text(text.replace("352/352", "351/352", 1), encoding="utf-8")
    labels = load_labels(dataset)
    result = score(labels, replay(dataset, list(labels.clips.values())), changed=False)
    assert [(h.event is not None, h.damage_right) for h in result.hits] == [
        (True, False),
        (False, False),
    ]
    assert [event.frame.frame_id for _, event in result.extra] == [600]
    assert [(j.expected, j.got) for j in result.figures if not j.right] == [("351/352", "352/352")]
    short = result.shortfalls(Criteria(min_samples=1, min_hits=2, min_figures=1))
    assert any("1 missed" in s for s in short)
    assert any(s.startswith("numbers") for s in short)


def event(at_s: float, damage: int = 5) -> HitEvent:
    ns = round(at_s * 1e9)
    return HitEvent(
        hit_id=f"h{ns}",
        ts=Timestamp(monotonic_ns=ns, session_ns=ns),
        frame=FrameRef(frame_id=round(at_s * 4)),
        before_frame=FrameRef(frame_id=0),
        hp_before=100,
        hp_after=100 - damage,
        maximum=100,
        damage=damage,
        flash=None,
        target_shown=False,
        target_hp=None,
        confidence=0.9,
    )


def test_each_hit_takes_the_closest_event_and_each_event_one_hit() -> None:
    clip = Clip("c", "s", "day", "a", clip_frames(40))
    hits = [Hit("c", 8, 100, 95), Hit("c", 10, 95, 90), Hit("c", 30, 90, 85)]
    late, exact = event(2.25), event(2.5)
    found, extra = match_hits(clip, hits, [late, exact, event(8.25)])
    assert [r.event for r in found] == [late, exact, None]
    assert found[0].late_s == pytest.approx(0.25)
    assert len(extra) == 1  # 0.75 s from the third hit


# --- the command ---------------------------------------------------------------------------------


def manifest(tmp_path: Path, data_root: Path, purpose: str) -> Path:
    """An asset manifest listing the set as `combat`, which lies in the data directory."""
    tree = scan_tree(data_root / "datasets" / "combat")
    listing = tmp_path / "assets" / "datasets" / "combat.files.tsv"
    listing.parent.mkdir(parents=True, exist_ok=True)
    listing.write_text(format_listing(tree), encoding="utf-8", newline="\n")
    path = tmp_path / "assets" / "manifest.toml"
    path.write_text(
        f"""schema_version = 1

[[assets]]
id = "combat"
kind = "dataset"
description = "drawn"
purpose = "{purpose}"
path = "datasets/combat"
files = {len(tree)}
size = {sum(entry.size for entry in tree)}
sha256 = "{tree_hash(tree)}"
file_list = "assets/datasets/combat.files.tsv"
""",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def root(dataset: Path, tmp_path: Path) -> Path:
    """A data directory that holds the labelled set."""
    root = tmp_path / "root"
    (root / "datasets").mkdir(parents=True)
    dataset.rename(root / "datasets" / "combat")
    return root


def always_enough(_labels: object) -> list[tuple[str, int, int]]:
    return [("everything", 1, 1)]


def a_commit(_repository: Path) -> str:
    return "c0ffee"


def run(root: Path, manifest_path: Path, *command: str) -> int:
    return cli.main(["--data-root", str(root), "--manifest", str(manifest_path), *command])


@pytest.fixture
def large_enough(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "coverage", always_enough)
    monkeypatch.setattr(cli, "committed_code", a_commit)


@pytest.mark.usefixtures("large_enough")
def test_a_holdout_set_is_evaluated_once(
    root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = manifest(tmp_path, root, "holdout_test")
    assert run(root, path, "run", "combat") == cli.EXIT_FALLS_SHORT  # too few samples
    out = capsys.readouterr().out
    assert "commit c0ffee" in out
    assert "hits found 2 of 2" in out
    first, last = entries(ledger_path(root, "combat"))
    assert (first["event"], first["run"], first["commit"]) == ("started", 1, "c0ffee")
    assert (last["event"], last["met"]) == ("finished", False)
    saved = ledger_path(root, "combat").with_name(str(last["report"]))
    assert "hits found 2 of 2" in saved.read_text(encoding="utf-8")

    assert run(root, path, "run", "combat") == cli.EXIT_UNUSABLE
    assert "evaluated once" in capsys.readouterr().err
    assert len(entries(ledger_path(root, "combat"))) == 2

    assert run(root, path, "run", "combat", "--again", "崩溃") == cli.EXIT_FALLS_SHORT
    assert "NOT THE FIRST RUN" in capsys.readouterr().out
    again = entries(ledger_path(root, "combat"))[2]
    assert (again["run"], again["again"]) == (2, "崩溃")


@pytest.mark.usefixtures("large_enough")
def test_a_run_that_breaks_off_is_on_record(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: object) -> None:
        raise OSError("disk gone")

    monkeypatch.setattr(cli, "replay", broken)
    path = manifest(tmp_path, root, "holdout_test")
    assert run(root, path, "run", "combat") == cli.EXIT_UNUSABLE
    assert [entry["event"] for entry in entries(ledger_path(root, "combat"))] == ["started"]
    assert run(root, path, "run", "combat") == cli.EXIT_UNUSABLE


@pytest.mark.usefixtures("large_enough")
def test_only_holdout_sets_are_run_and_only_others_rehearsed(
    root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    directory = str(root / "datasets" / "combat")
    path = manifest(tmp_path, root, "training")
    assert run(root, path, "run", "combat") == cli.EXIT_UNUSABLE
    assert "not a holdout test set" in capsys.readouterr().err
    assert run(root, path, "rehearse", directory) == cli.EXIT_FALLS_SHORT
    assert "REHEARSAL" in capsys.readouterr().out
    path = manifest(tmp_path, root, "holdout_test")
    assert run(root, path, "rehearse", directory) == cli.EXIT_UNUSABLE
    assert "evaluated once" in capsys.readouterr().err
    path.write_text("schema_version = 1\nassets = []\n", encoding="utf-8")  # not registered yet
    assert run(root, path, "rehearse", directory) == cli.EXIT_UNUSABLE
    assert "evaluated once" in capsys.readouterr().err
    path = manifest(tmp_path, root, "holdout_test")
    assert run(root, path, "run", "other") == cli.EXIT_UNUSABLE
    assert not ledger_path(root, "combat").exists()


def test_a_set_that_lacks_something_keeps_its_one_run(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "committed_code", a_commit)
    path = manifest(tmp_path, root, "holdout_test")
    assert run(root, path, "run", "combat") == cli.EXIT_FALLS_SHORT
    assert "still unused" in capsys.readouterr().out
    assert run(root, path, "check", str(root / "datasets" / "combat")) == cli.EXIT_FALLS_SHORT
    assert not ledger_path(root, "combat").exists()


@pytest.mark.usefixtures("large_enough")
def test_changed_labels_are_refused(root: Path, tmp_path: Path) -> None:
    path = manifest(tmp_path, root, "holdout_test")
    with (root / "datasets" / "combat" / "hits.csv").open("a", encoding="utf-8") as handle:
        handle.write("c1,300,9,8,\n")
    assert run(root, path, "run", "combat") == cli.EXIT_UNUSABLE
    assert not ledger_path(root, "combat").exists()


def test_pick_writes_the_frames_to_read_once(root: Path, tmp_path: Path) -> None:
    directory = root / "datasets" / "combat"
    (directory / "figures.csv").unlink()
    path = manifest(tmp_path, root, "training")
    assert run(root, path, "pick", str(directory)) == cli.EXIT_OK
    rows = list(csv.DictReader((directory / "figures.csv").open(encoding="utf-8")))
    assert [row["frame"] for row in rows if row["clip"] == "c1"][:2] == ["140", "250"]
    assert list((root / "staging" / "combat_labels" / "combat").glob("figures-c1-*.png"))
    assert run(root, path, "pick", str(directory)) == cli.EXIT_UNUSABLE  # never written over
    assert run(root, path, "sheets", str(directory), "--clip", "c1", "--every", "8") == cli.EXIT_OK
    assert run(root, path, "sheets", str(directory), "--clip", "c7") == cli.EXIT_UNUSABLE


def test_the_ledger_wants_a_clean_commit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    with pytest.raises(LedgerError, match="cannot ask git"):
        committed_code(tmp_path / "nowhere")
    ledger = tmp_path / "x.jsonl"
    ledger.write_text(json.dumps({"event": "started"}) + "\n{", encoding="utf-8")
    with pytest.raises(LedgerError, match="damaged"):
        entries(ledger)
