"""The per-state evaluation command (Issue #46, criterion 2).

These run in CI on synthetic frames and labels; the run on the real holdout sets is in
`test_state_eval_real.py`.
"""

import csv
import math
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pytest

import agl_agent.state_eval.__main__ as cli
from agl_agent.state import GAME_TREE, VISIBLE, Layer, Scene, load_frame
from agl_agent.state_eval.labels import (
    INDEX_FILE,
    LABEL_COLUMNS,
    LABELS_FILE,
    LabeledFrame,
    LabelError,
    leaf_paths,
    load_labels,
    sampling_problems,
)
from agl_agent.state_eval.report import (
    Criteria,
    Outcome,
    Prediction,
    Target,
    format_misjudged,
    score,
    targets,
    wilson,
)
from agl_contracts.assets import DATA_ROOT_ENV

DEEP_RED = (20, 20, 110)  # BGR of the login banner


def screen_layer() -> Layer[Scene]:
    visible = next(s for s in GAME_TREE.root.states if s.name == VISIBLE)
    assert visible.below is not None
    return visible.below


ALLOWED = leaf_paths(screen_layer())


def frame(
    expected: tuple[str, ...],
    *,
    session: str = "s1",
    visit: str = "v1",
    second: int = 0,
    counted: bool = True,
    name: str = "f",
) -> LabeledFrame:
    return LabeledFrame(
        dataset="d",
        file=f"images/{name}.png",
        frame_id=1,
        session=session,
        visit=visit,
        captured=datetime(2026, 12, 19, 1, 0, second),
        expected=expected,
        counted=counted,
        note="",
    )


# --- the tree's paths and targets ---------------------------------------------------------


def test_leaf_paths_cover_every_screen_state() -> None:
    assert ("login",) in ALLOWED
    assert ("in_game", "operable") in ALLOWED
    assert ("in_game", "engaged", "selected") in ALLOWED
    assert ("in_game", "engaged", "fighting") in ALLOWED
    assert ("in_game", "engaged") not in ALLOWED  # but see OLDER_LABELS
    assert ("in_game",) not in ALLOWED  # in game always has a game-layer state below


def test_targets_list_client_states_before_game_states() -> None:
    names = [t.path for t in targets(screen_layer())]
    assert names[:4] == [("login",), ("character_select",), ("loading",), ("in_game",)]
    assert ("in_game", "engaged") in names
    assert ("in_game", "channeling") in names
    assert names[-2:] == [("in_game", "engaged", "selected"), ("in_game", "engaged", "fighting")]
    assert len(names) == 11


# --- scoring --------------------------------------------------------------------------------


def test_wilson_matches_known_values() -> None:
    low, high = wilson(20, 20)
    assert math.isclose(low, 0.8389, abs_tol=1e-4)
    assert high == 1.0
    low, _ = wilson(19, 20)
    assert math.isclose(low, 0.7639, abs_tol=1e-4)
    with pytest.raises(ValueError, match="no trials"):
        wilson(0, 0)


def test_unknown_counts_as_wrong_and_shortfalls_are_named() -> None:
    target = Target(layer="game", path=("in_game", "operable"))
    expected = ("in_game", "operable")
    outcomes = [
        Outcome(frame(expected, name="a"), Prediction(states=expected)),
        Outcome(
            frame(expected, name="b"),
            Prediction(states=("in_game",), unknown_at="game", matched=("operable", "gathering")),
        ),
        Outcome(frame(expected, name="c"), Prediction(states=("in_game", "gathering"))),
        Outcome(frame(expected, name="d", counted=False), Prediction(states=expected)),
        Outcome(frame(("in_game", "gathering"), name="e"), Prediction(states=expected)),
    ]
    result = score(target, outcomes, Criteria())
    assert (result.samples, result.correct, result.unknown, result.wrong) == (3, 1, 1, 1)
    assert dict(result.confusions) == {
        "in_game/unknown(operable+gathering)": 1,
        "in_game/gathering": 1,
    }
    assert not result.ok
    assert any(s.startswith("samples 3 < 20") for s in result.shortfalls)
    assert any(s.startswith("accuracy 33.3%") for s in result.shortfalls)


def test_a_parent_state_counts_its_children_and_ignores_their_mistakes() -> None:
    target = Target(layer="client", path=("in_game",))
    outcomes = [
        Outcome(
            frame(("in_game", "operable"), session=f"s{i % 2}", visit=f"v{i % 4}", name=f"{i}"),
            Prediction(states=("in_game", "gathering")),
        )
        for i in range(20)
    ]
    result = score(target, outcomes, Criteria())
    assert (result.samples, result.correct, result.sessions, result.visits) == (20, 20, 2, 4)
    assert result.ok


def test_misjudged_lists_frames_with_no_state_that_the_tree_put_in_one() -> None:
    outcomes = [
        Outcome(frame((), name="black"), Prediction(states=(), unknown_at="client")),
        Outcome(frame((), name="spinner"), Prediction(states=("loading",))),
    ]
    text = format_misjudged(outcomes)
    assert "spinner" in text
    assert "black" not in text


def test_an_engaged_label_from_before_the_combat_layer_counts_for_engaged_only() -> None:
    engaged = ("in_game", "engaged")
    old = Outcome(frame(engaged, name="old"), Prediction(states=(*engaged, "fighting")))
    wrong = Outcome(frame(engaged, name="wrong"), Prediction(states=("in_game", "operable")))
    assert old.exact
    assert not wrong.exact
    assert format_misjudged([old]) == "  none"
    assert score(Target("game", engaged), [old, wrong], Criteria()).correct == 1
    assert score(Target("combat", (*engaged, "fighting")), [old, wrong], Criteria()).samples == 0


# --- labels ---------------------------------------------------------------------------------


def write_dataset(directory: Path, labels: list[dict[str, str]], times: list[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / INDEX_FILE).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file", "session", "frame_id", "captured_local"])
        for row, when in zip(labels, times, strict=True):
            writer.writerow([row["file"], row.get("session", "s1"), "7", when])
    with (directory / LABELS_FILE).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list[str](LABEL_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(labels)


def label(file: str, expected: str, **extra: str) -> dict[str, str]:
    return {
        "file": file,
        "expected": expected,
        "counted": "yes",
        "visit": "v1",
        "labeler": "claude",
        "reviewer": "",
        "note": "",
    } | extra


def test_labels_join_the_index(tmp_path: Path) -> None:
    write_dataset(
        tmp_path,
        [label("a.png", "in_game/operable"), label("b.png", "none", counted="no", note="spinner")],
        ["2026-12-19T01:00:00", "2026-12-19T01:00:05"],
    )
    frames = load_labels("d", tmp_path, ALLOWED)
    assert [f.expected for f in frames] == [("in_game", "operable"), ()]
    assert frames[0].session == "s1"
    assert frames[0].frame_id == 7
    assert not frames[1].counted


def test_labels_older_than_the_combat_layer_still_load(tmp_path: Path) -> None:
    write_dataset(tmp_path, [label("a.png", "in_game/engaged")], ["2026-12-19T01:00:00"])
    (loaded,) = load_labels("d", tmp_path, ALLOWED)
    assert loaded.expected == ("in_game", "engaged")


def test_bad_labels_are_all_reported(tmp_path: Path) -> None:
    write_dataset(
        tmp_path,
        [
            label("a.png", "in_game"),
            label("b.png", "login", counted="maybe"),
            label("c.png", "login", counted="no"),
            label("d.png", "login", visit=" "),
        ],
        ["2026-12-19T01:00:00"] * 4,
    )
    with pytest.raises(LabelError) as caught:
        load_labels("d", tmp_path, ALLOWED)
    message = str(caught.value)
    assert "'in_game' is not a path of the tree" in message
    assert "counted must be yes or no" in message
    assert "needs a note" in message
    assert "visit is empty" in message


def test_unlabelled_and_unknown_files_are_reported(tmp_path: Path) -> None:
    write_dataset(tmp_path, [label("a.png", "login")], ["2026-12-19T01:00:00"])
    with (tmp_path / INDEX_FILE).open("a", encoding="utf-8", newline="") as handle:
        handle.write("extra.png,s1,8,2026-12-19T01:00:09\n")
    with (tmp_path / LABELS_FILE).open("a", encoding="utf-8", newline="") as handle:
        handle.write("ghost.png,login,yes,v1,claude,,\n")
    with pytest.raises(LabelError) as caught:
        load_labels("d", tmp_path, ALLOWED)
    assert "ghost.png is not in index.csv" in str(caught.value)
    assert "extra.png has no label" in str(caught.value)


def test_ragged_rows_and_missing_index_columns_are_label_errors(tmp_path: Path) -> None:
    write_dataset(tmp_path, [label("a.png", "login")], ["2026-12-19T01:00:00"])
    with (tmp_path / LABELS_FILE).open("a", encoding="utf-8", newline="") as handle:
        handle.write("b.png,login,yes,v1\n")  # too few cells
        handle.write("c.png,login,yes,v1,claude,,a note, with a comma\n")  # too many
    with pytest.raises(LabelError, match="line 3, 4 must have 7 cells"):
        load_labels("d", tmp_path, ALLOWED)
    (tmp_path / INDEX_FILE).write_text("file,session\na.png,s1\n", encoding="utf-8")
    with pytest.raises(LabelError, match="no column frame_id, captured_local"):
        load_labels("d", tmp_path, ALLOWED)


def test_paths_outside_the_dataset_and_bad_ids_are_label_errors(tmp_path: Path) -> None:
    rows = [
        label("../tune/a.png", "login"),
        label("b.png", "login", visit="v1 "),
        label("c.png", "login", session=""),
        label("d.png", "login", visit="v3"),
    ]
    write_dataset(
        tmp_path,
        rows,
        [
            "2026-12-19T01:00:00",
            "2026-12-19T01:00:05",
            "2026-12-19T01:00:10",
            "2026-12-19T01:00:15+00:00",
        ],
    )
    with (tmp_path / INDEX_FILE).open("a", encoding="utf-8", newline="") as handle:
        handle.write("b.png,s2,9,2026-12-19T01:00:20\n")
    with pytest.raises(LabelError) as caught:
        load_labels("d", tmp_path, ALLOWED)
    message = str(caught.value)
    assert "'../tune/a.png' must be a relative path inside the dataset" in message
    assert "visit 'v1 ' has surrounding spaces" in message
    assert "session '' of c.png is not a name" in message
    assert "captured_local of d.png has a UTC offset" in message
    assert "b.png is listed twice" in message


def test_an_empty_frame_file_cannot_be_decoded(tmp_path: Path) -> None:
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="cannot decode"):
        load_frame(empty, 1)


def test_wrong_columns_are_rejected(tmp_path: Path) -> None:
    write_dataset(tmp_path, [label("a.png", "login")], ["2026-12-19T01:00:00"])
    (tmp_path / LABELS_FILE).write_text("file,label\na.png,login\n", encoding="utf-8")
    with pytest.raises(LabelError, match="columns"):
        load_labels("d", tmp_path, ALLOWED)


def test_sampling_rule_caps_a_visit_and_spaces_its_frames() -> None:
    too_many = [frame(("login",), second=3 * i, name=f"m{i}") for i in range(6)]
    too_close = [
        frame(("login",), visit="v2", second=0, name="c0"),
        frame(("login",), visit="v2", second=1, name="c1"),
        frame(("login",), visit="v2", second=1, name="c2", counted=False),
    ]
    problems = sampling_problems(too_many + too_close)
    assert problems == [
        "session s1 visit v1: 6 counted frames, at most 5",
        "session s1 visit v2: c1.png is 1 s after c0.png, at least 2 s",
    ]
    assert sampling_problems(too_many[:5]) == []


# --- the command ----------------------------------------------------------------------------

MANIFEST = """schema_version = 1

[[assets]]
id = "{id}"
kind = "dataset"
description = "test"
purpose = "{purpose}"
path = "datasets/{id}"
files = 1
size = 1
sha256 = "{sha}"
file_list = "assets/datasets/{id}.files.tsv"
"""


class OkReport:
    ok = True
    asset_id = "x"


def command_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, purpose: str = "holdout_test"
) -> tuple[Path, Path]:
    """A data root with one holdout dataset and a manifest; the hash check is faked."""
    data_root = tmp_path / "data"
    manifest = tmp_path / "repo" / "assets" / "manifest.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(MANIFEST.format(id="hold", purpose=purpose, sha="0" * 64), encoding="utf-8")

    def fake_verify(*args: object, **kwargs: object) -> list[OkReport]:
        return [OkReport()]

    monkeypatch.setattr(cli, "verify_manifest", fake_verify)
    return data_root, manifest


def save_png(path: Path, login: bool) -> None:
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    if login:
        image[330:410, 790:1130] = DEEP_RED
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    encoded.tofile(path)


def test_command_scores_each_state_and_exits_1_when_short(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data_root, manifest = command_setup(tmp_path, monkeypatch)
    directory = data_root / "datasets" / "hold"
    rows = [
        label("images/login-1.png", "login"),
        label("images/login-2.png", "login"),
        label("images/black.png", "none"),
        label("images/missed.png", "in_game/operable", visit="v2"),
    ]
    write_dataset(
        directory,
        rows,
        [
            "2026-12-19T01:00:00",
            "2026-12-19T01:00:03",
            "2026-12-19T01:00:06",
            "2026-12-19T01:00:09",
        ],
    )
    save_png(directory / "images/login-1.png", login=True)
    save_png(directory / "images/login-2.png", login=True)
    save_png(directory / "images/black.png", login=False)
    save_png(directory / "images/missed.png", login=False)

    code = cli.main(
        ["--data-root", str(data_root), "--manifest", str(manifest), "--dataset", "hold"]
    )
    out = capsys.readouterr().out
    assert code == cli.EXIT_FALLS_SHORT
    login_row = next(line for line in out.splitlines() if line.startswith("client  login "))
    assert login_row.split()[2:8] == ["2", "1", "1", "2", "0", "0"]
    operable_row = next(line for line in out.splitlines() if "in_game/operable" in line)
    assert operable_row.split()[2:8] == ["1", "1", "1", "0", "1", "0"]
    assert "missed.png" in out
    assert "black.png" not in out
    assert "FALLS SHORT" in out


def test_command_refuses_a_dataset_that_is_not_a_holdout_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root, manifest = command_setup(tmp_path, monkeypatch, purpose="training")
    data_root.mkdir()
    args = ["--data-root", str(data_root), "--manifest", str(manifest), "--dataset", "hold"]
    assert cli.main(args) == cli.EXIT_UNUSABLE


def test_command_refuses_counted_frames_that_break_the_sampling_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data_root, manifest = command_setup(tmp_path, monkeypatch)
    write_dataset(
        data_root / "datasets" / "hold",
        [label("a.png", "login"), label("b.png", "login")],
        ["2026-12-19T01:00:00", "2026-12-19T01:00:01"],
    )
    args = ["--data-root", str(data_root), "--manifest", str(manifest), "--dataset", "hold"]
    assert cli.main(args) == cli.EXIT_UNUSABLE
    assert "sampling rule" in capsys.readouterr().err


def test_command_without_a_data_root_exits_2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(DATA_ROOT_ENV, raising=False)
    assert cli.main([]) == cli.EXIT_UNUSABLE


def test_command_with_an_unknown_dataset_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root, manifest = command_setup(tmp_path, monkeypatch)
    data_root.mkdir()
    args = ["--data-root", str(data_root), "--manifest", str(manifest), "--dataset", "nope"]
    assert cli.main(args) == cli.EXIT_UNUSABLE
