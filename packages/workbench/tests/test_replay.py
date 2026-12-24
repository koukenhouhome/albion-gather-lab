"""Replaying Claude's decisions through the rule agent (Issue #90).

`data/replay-v01-demo.jsonl` holds the six decisions of the v0.1 demo (#41, run
20261223-082120-3d84) with what the agent is shown for each: snapshots and node observations, no
pictures, so CI compares the targets too. Written with:

    uv run --group detect python -m agl_workbench.replay --from 2026-12-23
        --run 20261223-082120-3d84 --save-sample packages/workbench/tests/data/replay-v01-demo.jsonl

Write it again when the state tree, the model or the record schema changes what it holds;
`test_replay_real.py` tells when it no longer matches the saved pictures.
"""

import datetime
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from agl_agent.nodes import NodeDetector, RawDetection
from agl_agent.nodes.testing import FakeNodeDetector
from agl_contracts import (
    ClientPoint,
    DecisionKind,
    DecisionRecord,
    FrameRef,
    InputAudit,
    Issuer,
    KeyTap,
    write_jsonl,
)
from agl_workbench.evidence import clip_dir, frame_path
from agl_workbench.replay import (
    KNOWN_DIFFERENCES,
    Case,
    KnownDifference,
    Outcome,
    ReplayError,
    load_cases,
    main,
    read_sample,
    replay,
    write_sample,
)

SAMPLE = Path(__file__).parent / "data" / "replay-v01-demo.jsonl"
DAY = datetime.date(2026, 12, 23)
FIRST_CLICK = "decision-0b960b883597"
SECOND_CLICK = "decision-c81faeec3557"
FIRST_DONE = "decision-d5b9d81991b6"
SECOND_DONE = "decision-7e1affaf650e"


@pytest.fixture(scope="module")
def cases() -> Mapping[str, Case]:
    return {case.record.decision_id: case for case in read_sample(SAMPLE)}


def edited(record: DecisionRecord, **update: object) -> DecisionRecord:
    return DecisionRecord.model_validate(record.model_dump() | update)


# --- the v0.1 demo (criterion 2) ---------------------------------------------------------------


def test_the_demo_agrees_except_for_the_known_difference(cases: Mapping[str, Case]) -> None:
    outcomes = {name: replay(case).outcome for name, case in cases.items()}
    assert len(outcomes) == 6
    assert outcomes.pop(FIRST_CLICK) is Outcome.KNOWN
    assert set(outcomes.values()) == {Outcome.AGREES}


def test_every_known_difference_is_in_the_sample(cases: Mapping[str, Case]) -> None:
    assert set(KNOWN_DIFFERENCES) <= set(cases)


def test_the_known_difference_is_still_reported_with_its_reason(
    cases: Mapping[str, Case],
) -> None:
    verdict = replay(cases[FIRST_CLICK])
    assert "214 px from the character" in verdict.why  # the agent's node is the nearer one
    assert "Claude's click 307 px" in verdict.why
    assert KNOWN_DIFFERENCES[FIRST_CLICK].reason in verdict.why


# --- the comparison ----------------------------------------------------------------------------


def test_a_difference_that_is_not_known_differs(cases: Mapping[str, Case]) -> None:
    assert replay(cases[FIRST_CLICK], known={}).outcome is Outcome.DIFFERS


def test_another_difference_than_the_known_one_differs(cases: Mapping[str, Case]) -> None:
    case = cases[FIRST_CLICK]
    look = case.looks[0]
    # Without the node 214 px away the agent picks another one; without any it does not click.
    others = tuple(n for n in look.nodes.nodes if n.box.center != ClientPoint(x=906, y=677))
    assert len(others) == len(look.nodes.nodes) - 1
    farthest = tuple(n for n in others if n.box.center.x > 1300)
    for nodes in (farthest, ()):
        changed = replace(look, nodes=look.nodes.model_copy(update={"nodes": nodes}))
        assert replay(replace(case, looks=(changed,))).outcome is Outcome.DIFFERS


GONE = KnownDifference(ClientPoint(x=1, y=1), "no longer true")


def test_a_known_difference_that_is_gone_must_be_removed(cases: Mapping[str, Case]) -> None:
    verdict = replay(cases[SECOND_CLICK], known={SECOND_CLICK: GONE})
    assert verdict.outcome is Outcome.OUT_OF_DATE
    assert SECOND_CLICK in verdict.why


def test_the_agent_not_clicking_differs(cases: Mapping[str, Case]) -> None:
    case = cases[SECOND_CLICK]
    look = case.looks[0]
    empty = replace(look, nodes=look.nodes.model_copy(update={"nodes": ()}))
    verdict = replay(replace(case, looks=(empty,)))
    assert verdict.outcome is Outcome.DIFFERS
    assert verdict.agent == "wait [confirm_no_nodes]"


def test_a_node_not_used_up_by_the_end_of_the_clip_differs(cases: Mapping[str, Case]) -> None:
    case = cases[FIRST_DONE]
    gathering = tuple(look for look in case.looks if look.nodes.frame.frame_id <= 6190)
    verdict = replay(replace(case, looks=gathering))
    assert verdict.outcome is Outcome.DIFFERS
    assert "does not judge the node used up" in verdict.why


def test_used_up_while_claude_still_saw_it_gathered_differs(cases: Mapping[str, Case]) -> None:
    case = cases[FIRST_DONE]
    # The agent judges it at frame 6253; say Claude's first cited frame came after that.
    later = edited(case.record, frames=(FrameRef(frame_id=6506), FrameRef(frame_id=6719)))
    verdict = replay(replace(case, record=later))
    assert verdict.outcome is Outcome.DIFFERS
    assert "too early" in verdict.why


def test_the_node_before_in_the_same_clip_is_passed_over(cases: Mapping[str, Case]) -> None:
    before, case = cases[FIRST_DONE], cases[SECOND_DONE]
    # Node 1's looks, up to where the agent judges it used up, moved to just before node 2's clip.
    start = case.looks[0].snapshot.ts.monotonic_ns
    tail = [look for look in before.looks if look.nodes.frame.frame_id <= 6253]
    shift = start - tail[-1].snapshot.ts.monotonic_ns - 500_000_000
    moved = tuple(
        replace(
            look,
            snapshot=look.snapshot.model_copy(
                update={
                    "ts": look.snapshot.ts.model_copy(
                        update={"monotonic_ns": look.snapshot.ts.monotonic_ns + shift}
                    )
                }
            ),
        )
        for look in tail
    )
    verdict = replay(replace(case, looks=(*moved, *case.looks)))
    assert verdict.outcome is Outcome.AGREES
    assert "frame 8319" in verdict.agent


def test_other_decisions_and_other_input_are_not_compared(cases: Mapping[str, Case]) -> None:
    done, click = cases[FIRST_DONE], cases[SECOND_CLICK]
    wait = edited(done.record, kind=DecisionKind.WAIT, frames=())
    assert replay(Case(wait)).outcome is Outcome.SKIPPED

    assert click.request is not None
    assert click.request.intent is not None
    intent = click.request.intent.model_copy(update={"action": KeyTap(scan_code=30)})
    key = click.request.model_copy(update={"intent": intent})
    assert replay(Case(click.record, key)).outcome is Outcome.SKIPPED


# --- reading the logs and pictures ---------------------------------------------------------------


@pytest.fixture
def data_root(tmp_path: Path, cases: Mapping[str, Case]) -> Path:
    """One click and one node_done of the demo as the workbench keeps them, with blank pictures,
    and a decision of the agent's own."""
    click, done = cases[SECOND_CLICK], cases[FIRST_DONE]
    assert click.request is not None
    for name in ("audit", "decisions"):
        (tmp_path / name).mkdir()
    own = edited(done.record, decision_id="decision-agent", decider=Issuer.AGENT)
    write_jsonl(
        tmp_path / "decisions" / "decisions-20261223.jsonl", [click.record, done.record, own]
    )
    write_jsonl(tmp_path / "audit" / "input-20261223.jsonl", [click.request])

    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    root, run = tmp_path / "frames", click.record.snapshot.run_id
    picture = frame_path(root, run, 7465)
    clip = clip_dir(root, run, FIRST_DONE)
    clip.mkdir(parents=True)
    cv2.imwrite(str(picture), blank)
    for frame_id in (6000, 6031):
        cv2.imwrite(str(clip / f"f{frame_id}.jpg"), blank)
    (clip / "clip.json").write_text(
        '{"frames": [{"file": "f6000.jpg", "frame_id": 6000, "offset_ms": -500},'
        ' {"file": "f6031.jpg", "frame_id": 6031, "offset_ms": 500}]}',
        encoding="utf-8",
    )
    return tmp_path


NODE = RawDetection(class_id=0, confidence=0.9, x1=1158, y1=366, x2=1197, y2=411)


def fake_detector(_data_root: Path, _manifest: Path) -> NodeDetector:
    return FakeNodeDetector([NODE])


def test_cases_are_read_from_the_logs_and_pictures(data_root: Path) -> None:
    click, done = load_cases(data_root, DAY, DAY, FakeNodeDetector([NODE]))

    assert click.record.decision_id == SECOND_CLICK
    assert click.looks[0].snapshot == click.record.snapshot  # judged on the recorded snapshot
    assert replay(click).outcome is Outcome.AGREES

    assert done.record.decision_id == FIRST_DONE  # the agent's own decision is left out
    [look] = done.looks  # the frame after the decision is left out
    assert look.snapshot.frame == FrameRef(frame_id=6000)
    assert look.snapshot.ts.monotonic_ns == done.record.ts.monotonic_ns - 500_000_000


def test_only_the_run_asked_for(data_root: Path) -> None:
    assert load_cases(data_root, DAY, DAY, FakeNodeDetector(), run_id="20261223-000000-0000") == []


@pytest.mark.parametrize(
    ("gone", "outcome"),
    [
        ("frames/20261223-082120-3d84/f7465.png", "no saved frame"),
        ("frames/20261223-082120-3d84/clips/decision-d5b9d81991b6/clip.json", "no clip"),
        ("frames/20261223-082120-3d84/clips/decision-d5b9d81991b6/f6000.jpg", "no saved frame"),
        ("audit/input-20261223.jsonl", "no audit line"),
    ],
)
def test_what_is_missing_is_reported_and_fails(
    data_root: Path, gone: str, outcome: str, capsys: pytest.CaptureFixture[str]
) -> None:
    (data_root / gone).unlink()
    assert main(["--from", "2026-12-23", "--data-root", str(data_root)], fake_detector) == 1
    out = capsys.readouterr().out
    assert "MISSING" in out
    assert outcome in out


# --- samples and the command ---------------------------------------------------------------------


def test_a_sample_reads_back_the_same(tmp_path: Path, cases: Mapping[str, Case]) -> None:
    path = tmp_path / "sample.jsonl"
    write_sample(path, cases.values())
    assert read_sample(path) == list(cases.values())


def test_a_case_with_something_missing_is_not_sampled(
    tmp_path: Path, cases: Mapping[str, Case]
) -> None:
    path = tmp_path / "sample.jsonl"
    broken = replace(cases[FIRST_DONE], missing="no clip")
    with pytest.raises(ValueError, match="no clip"):
        write_sample(path, [broken])
    assert not path.exists()


def test_broken_samples_are_refused(tmp_path: Path, cases: Mapping[str, Case]) -> None:
    done, click = cases[FIRST_DONE], cases[SECOND_CLICK]
    look = done.looks[0]
    path = tmp_path / "sample.jsonl"
    request = click.request
    assert isinstance(request, InputAudit)
    for records, message in (
        ([look.snapshot], "starts with state_snapshot"),
        ([done.record, look.nodes], "unexpected node_observations"),
        ([done.record, look.snapshot], "no node observations"),
        ([done.record], "has no frames"),
        ([click.record, request], "has no frames"),
        ([click.record], "has no input request"),
    ):
        write_jsonl(path, records)
        with pytest.raises(ValueError, match=message):
            read_sample(path)


def test_the_command_on_the_sample(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--sample", str(SAMPLE)]) == 0
    assert "agrees: 5, differs (known): 1" in capsys.readouterr().out


def test_the_command_fails_on_a_new_difference(
    data_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Blank clip pictures: the agent cannot judge the node used up.
    assert main(["--from", "2026-12-23", "--data-root", str(data_root)], fake_detector) == 1
    assert "agrees: 1, DIFFERS: 1" in capsys.readouterr().out


def test_the_command_that_cannot_run_exits_2(
    data_root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_detector(_data_root: Path, _manifest: Path) -> NodeDetector:
        raise ReplayError("no detect group")

    day = ["--from", "2026-12-23"]
    root = ["--data-root", str(data_root)]
    assert main([*day, *root], no_detector) == 2
    assert main([*day, "--to", "2026-12-22", *root], fake_detector) == 2
    assert main([*day, *root, "--run", "20261223-000000-0000"], fake_detector) == 2
    assert "nothing to compare" in capsys.readouterr().err
    monkeypatch.delenv("AGL_DATA_ROOT", raising=False)
    assert main(day, fake_detector) == 2
    assert "AGL_DATA_ROOT is not set" in capsys.readouterr().err
