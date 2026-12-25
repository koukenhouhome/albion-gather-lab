"""The frame page and the decisions page (Issue #78), by acceptance criterion."""

import datetime
import os
import re
from pathlib import Path
from urllib.parse import parse_qsl

import numpy as np
import pytest
from fastapi.testclient import TestClient

from agl_agent.state import GAME_TREE
from agl_contracts import (
    ClientPoint,
    DecisionKind,
    DecisionRecord,
    Issuer,
    MouseClick,
    dump_record,
)
from agl_io.input import AuditLog
from agl_io.testing import GEOMETRY
from agl_workbench.decisions import DecisionLog
from agl_workbench.evidence import frame_path
from agl_workbench.frames import SAFE_ID, check_id, read_clip_index, run_started, scan_run
from agl_workbench.ledger import Filters, LedgerReader, RecordCache
from agl_workbench.reconcile import reconcile
from agl_workbench.review import review
from agl_workbench.testing import RUN_ID, WorkbenchRig, ready_to_act

CLICK = MouseClick(at=ClientPoint(x=960, y=540))
TODAY = datetime.date.today()


def solid(value: int) -> np.ndarray:
    image = np.full((GEOMETRY.height, GEOMETRY.width, 4), value, dtype=np.uint8)
    image[..., 3] = 255
    return image


def play(rig: WorkbenchRig, seconds: float, value: int = 50) -> None:
    """A frame every half second, sampled into the clip ring."""
    for _ in range(int(seconds * 2)):
        rig.clock.advance(0.5)
        rig.push(pixels=solid(value))
        rig.workbench.sample_clip()


def save_logs(rig: WorkbenchRig) -> None:
    """Write what the run recorded where the pages read it, as the real logs would have."""
    decisions = DecisionLog(rig.config.decisions_dir)
    for record in rig.decisions.records:
        decisions.append(record)
    audit = AuditLog(rig.config.audit_dir)
    for record in rig.audit.records:
        audit.append(record)


def acted(rig: WorkbenchRig) -> tuple[DecisionRecord, int]:
    """One click and one wait by Claude; returns the click's record and its snapshot frame."""
    snapshot_id = ready_to_act(rig)
    rig.workbench.act(CLICK, snapshot_id, "click the node", "one node in reach", 0, "it gathers")
    rig.workbench.record_decision(DecisionKind.WAIT, snapshot_id, "wait for the bar", "filling")
    record = rig.decisions.records[0]
    assert record.snapshot.frame is not None
    return record, record.snapshot.frame.frame_id


def with_node_done(rig: WorkbenchRig) -> DecisionRecord:
    rig.see_game()
    play(rig, 3)
    view = rig.workbench.get_state()
    assert view.frame is not None
    rig.live = True
    rig.workbench.record_decision(
        DecisionKind.NODE_DONE,
        view.snapshot.snapshot_id,
        "node used up",
        "The node icon and the gathering bar are gone.",
        frames=(view.frame.meta.frame_id,),
    )
    rig.live = False
    return rig.decisions.records[-1]


# --- criterion 1: the frame page ---------------------------------------------------------------


def test_a_saved_frame_shows_its_picture_decisions_and_neighbours(
    rig: WorkbenchRig, client: TestClient
) -> None:
    _record, frame_id = acted(rig)
    save_logs(rig)
    page = client.get(f"/frames/{RUN_ID}/{frame_id}")
    assert page.status_code == 200
    html = page.text
    assert f'src="/frames/{RUN_ID}/{frame_id}/image"' in html
    assert "click the node" in html
    assert "快照的帧" in html
    image = client.get(f"/frames/{RUN_ID}/{frame_id}/image")
    assert image.headers["content-type"] == "image/png"
    assert image.content == frame_path(rig.config.frames_dir, RUN_ID, frame_id).read_bytes()
    assert "immutable" in image.headers["cache-control"]
    thumb = client.get(f"/frames/{RUN_ID}/{frame_id}/thumb.jpg")
    assert thumb.headers["content-type"] == "image/jpeg"


def test_neighbours_are_the_nearest_saved_frames(rig: WorkbenchRig, tmp_path: Path) -> None:
    run = tmp_path / RUN_ID
    run.mkdir()
    for frame_id in (3, 10, 42):
        (run / f"f{frame_id}.png").write_bytes(b"png")
    frames = scan_run(tmp_path, RUN_ID)
    assert [f.frame_id for f in frames.frames] == [3, 10, 42]
    assert [f and f.frame_id for f in frames.neighbours(10)] == [3, 42]
    assert [f and f.frame_id for f in frames.neighbours(11)] == [10, 42]  # need not be saved
    assert [f and f.frame_id for f in frames.neighbours(3)] == [None, 10]


def test_a_frame_that_was_not_saved_is_explained_not_an_error(
    rig: WorkbenchRig, client: TestClient
) -> None:
    _, frame_id = acted(rig)
    save_logs(rig)
    page = client.get(f"/frames/{RUN_ID}/{frame_id + 1}")
    assert page.status_code == 200
    assert "这一帧没有存盘" in page.text
    assert f'href="/frames/{RUN_ID}/{frame_id}"' in page.text  # the nearest saved one
    assert client.get(f"/frames/{RUN_ID}/{frame_id + 1}/image").status_code == 404
    gone = client.get("/frames/20200101-000000-abcd/5")
    assert gone.status_code == 200
    assert "这次运行没有存过画面" in gone.text


@pytest.mark.parametrize("bad", ["..", "a.b", "-x", "x" * 65])
def test_ids_from_urls_cannot_reach_other_files(bad: str) -> None:
    assert not SAFE_ID.fullmatch(bad)
    with pytest.raises(ValueError, match="not a valid id"):
        check_id(bad)


def test_a_bad_run_id_in_the_url_is_not_found(client: TestClient) -> None:
    assert client.get("/frames/a.b/1").status_code == 404
    assert client.get("/frames/a.b/1/image").status_code == 404


# --- criterion 2: the state tree run again, next to the snapshot's verdict ----------------------


def test_the_frame_page_runs_the_tree_again_and_shows_the_snapshots_verdict(
    rig: WorkbenchRig, client: TestClient
) -> None:
    record, frame_id = acted(rig)
    save_logs(rig)
    html = client.get(f"/frames/{RUN_ID}/{frame_id}").text
    assert f"用状态树版本 {GAME_TREE.version} 重跑" in html
    assert f"当时的快照（版本 {record.snapshot.tree_version}，{record.decision_id}）" in html
    for layer in record.snapshot.path:
        assert f'<th scope="row">{layer.layer}</th>' in html


# --- criteria 3, 4 and 9: the decisions page ----------------------------------------------------


def test_the_decisions_page_lists_input_and_other_decisions_with_their_results(
    rig: WorkbenchRig, client: TestClient
) -> None:
    record, frame_id = acted(rig)
    save_logs(rig)
    html = client.get("/decisions").text
    for text in ("click the node", "one node in reach", "预期：it gathers", "wait for the bar"):
        assert text in html
    assert "executed" in html
    assert "不发输入" in html
    assert f'src="/frames/{RUN_ID}/{frame_id}/thumb.jpg"' in html
    audit = next(r for r in rig.audit.records if r.intent is not None)
    assert audit.before is not None
    assert f'href="/frames/{RUN_ID}/{audit.before.frame_id}"' in html
    assert record.intent_id is not None
    assert record.intent_id in html


def test_a_refused_input_shows_its_reason(rig: WorkbenchRig, client: TestClient) -> None:
    snapshot_id = ready_to_act(rig)
    rig.workbench.release_input()
    rig.workbench.act(CLICK, snapshot_id, "click without a lease", "testing", 0)
    save_logs(rig)
    html = client.get("/decisions").text
    assert "rejected" in html
    assert "（no_lease）" in html


def test_filters_live_in_the_url(rig: WorkbenchRig, client: TestClient) -> None:
    acted(rig)
    save_logs(rig)
    assert "wait for the bar" not in client.get("/decisions?kind=input").text
    assert "click the node" not in client.get("/decisions?kind=wait").text
    assert "click the node" not in client.get("/decisions?run=20200101-000000-abcd").text
    assert "click the node" in client.get(f"/decisions?run={RUN_ID}").text
    yesterday = (TODAY - datetime.timedelta(days=1)).isoformat()
    assert "click the node" not in client.get(f"/decisions?from={yesterday}").text
    bad = client.get("/decisions?kind=dance&from=nope").text
    assert "kind=dance" in bad
    assert "from=nope" in bad
    assert "click the node" in bad  # the bad parts fall back to the defaults


def test_filters_parse_and_print_their_query() -> None:
    filters, errors = Filters.parse(
        {"from": "2026-12-20", "to": "2026-12-21", "kind": "node_done", "decider": "agent"},
        TODAY,
    )
    assert errors == []
    assert (filters.kind, filters.decider) == (DecisionKind.NODE_DONE, Issuer.AGENT)
    again, _ = Filters.parse(dict(parse_qsl(filters.query())), TODAY)
    assert again == filters
    long, errors = Filters.parse({"from": "2026-01-01", "to": "2026-12-31"}, TODAY)
    assert (long.last - long.first).days == 30
    assert errors


def one_sided(rig: WorkbenchRig) -> tuple[str, str]:
    """Add an audit line without a decision and a decision without an audit line; their ids."""
    record, _ = acted(rig)
    save_logs(rig)
    audit = next(r for r in rig.audit.records if r.intent is not None)
    assert audit.intent is not None
    lonely_audit = audit.model_copy(
        update={
            "audit_id": "audit-lonely",
            "intent": audit.intent.model_copy(update={"intent_id": "claude-audit-only"}),
        }
    )
    AuditLog(rig.config.audit_dir).append(lonely_audit)
    lonely_decision = record.model_copy(
        update={"decision_id": "decision-lonely", "intent_id": "claude-decision-only"}
    )
    DecisionLog(rig.config.decisions_dir).append(lonely_decision)
    return "claude-audit-only", "claude-decision-only"


def test_intents_on_one_side_only_are_marked_as_reconcile_finds_them(
    rig: WorkbenchRig, client: TestClient
) -> None:
    audit_only, decision_only = one_sided(rig)
    html = client.get("/decisions").text
    assert "只在审计日志里有 1 条" in html
    assert "只在决策记录里有 1 条" in html
    assert html.count('class="pairing-audit_only"') == 1
    assert html.count('class="pairing-decision_only"') == 1
    assert audit_only in html
    assert decision_only in html

    root = rig.config.data_root
    expected = reconcile(root, TODAY, TODAY)
    shown = LedgerReader(root).ledger(Filters(TODAY, TODAY, decider=Issuer.CLAUDE))
    assert shown.reconciliation == expected
    shown_audit_only = {
        r.audit.intent.intent_id
        for r in shown.rows
        if r.pairing == "audit_only" and r.audit is not None and r.audit.intent is not None
    }
    assert shown_audit_only == {
        a.intent.intent_id for a in expected.audit_only if a.intent is not None
    }
    shown_decisions_only = {
        r.record.intent_id for r in shown.rows if r.pairing == "decision_only" and r.record
    }
    assert shown_decisions_only == {d.intent_id for d in expected.decisions_only}


def agent_records(rig: WorkbenchRig) -> None:
    """An input and a wait by the rule agent, written next to Claude's."""
    record, _ = acted(rig)
    save_logs(rig)
    audit = next(r for r in rig.audit.records if r.intent is not None)
    assert audit.intent is not None
    AuditLog(rig.config.audit_dir).append(
        audit.model_copy(
            update={
                "audit_id": "audit-agent",
                "intent": audit.intent.model_copy(
                    update={"intent_id": "agent-1", "issuer": Issuer.AGENT}
                ),
            }
        )
    )
    log = DecisionLog(rig.config.decisions_dir)
    log.append(
        record.model_copy(
            update={
                "decision_id": "decision-agent-1",
                "decider": Issuer.AGENT,
                "intent_id": "agent-1",
                "decision": "agent clicks",
                "reason": "rule gather_nearest",
            }
        )
    )
    log.append(
        record.model_copy(
            update={
                "decision_id": "decision-agent-2",
                "decider": Issuer.AGENT,
                "kind": DecisionKind.WAIT,
                "intent_id": None,
                "decision": "agent waits",
                "reason": "rule bar_filling",
            }
        )
    )


def test_the_overview_shows_the_agents_last_decision(rig: WorkbenchRig, client: TestClient) -> None:
    agent_records(rig)
    html = client.get("/status").text
    assert re.search(r"最近一条决策（约 [\d:]+）：agent waits，rule bar_filling", html)
    assert "agent clicks" not in html


def test_the_decider_is_shown_and_can_be_filtered(rig: WorkbenchRig, client: TestClient) -> None:
    agent_records(rig)
    both = client.get("/decisions").text
    assert 'class="decider decider-agent"' in both
    assert 'class="decider decider-claude"' in both
    assert "对上 2 条" in both  # Claude's and the agent's inputs both matched

    agent = client.get("/decisions?decider=agent").text
    assert "agent clicks" in agent
    assert "agent waits" in agent
    assert "click the node" not in agent
    assert "对上 1 条" in agent

    claude = client.get("/decisions?decider=claude").text
    assert "agent clicks" not in claude
    assert "click the node" in claude
    reconciled = reconcile(rig.config.data_root, TODAY, TODAY)
    assert f"对上 {reconciled.matched} 条" in claude


# --- criterion 5: node_done clips -----------------------------------------------------------------


def test_a_node_done_shows_its_clip_as_review_does_and_steps_through_it(
    rig: WorkbenchRig, client: TestClient
) -> None:
    record = with_node_done(rig)
    save_logs(rig)
    (entry,) = review(rig.config.data_root, TODAY, TODAY)
    clip = next(f for f in entry.files if f.label == "clip")
    html = client.get("/decisions?kind=node_done").text
    assert f"片段：齐全（{clip.note}）" in html

    entries = read_clip_index(clip.path / "clip.json")
    ids = sorted(e.frame_id for e in entries if e.frame_id is not None)
    assert f'href="/frames/{RUN_ID}/{ids[0]}"' in html  # 逐帧翻看 starts at the first frame
    first = client.get(f"/frames/{RUN_ID}/{ids[0]}").text
    assert f"片段 {record.decision_id}：第 1 / {len(ids)} 帧" in first
    assert re.search(rf'rel="next"\s+href="/frames/{RUN_ID}/{ids[1]}"', first)
    last = client.get(f"/frames/{RUN_ID}/{ids[-1]}").text
    assert f"第 {len(ids)} / {len(ids)} 帧" in last


def test_a_clip_with_a_missing_file_is_shown_incomplete(
    rig: WorkbenchRig, client: TestClient
) -> None:
    with_node_done(rig)
    save_logs(rig)
    (entry,) = review(rig.config.data_root, TODAY, TODAY)
    clip = next(f for f in entry.files if f.label == "clip")
    next(clip.path.glob("*.jpg")).unlink()
    assert "片段：不齐" in client.get("/decisions?kind=node_done").text


def test_a_broken_clip_index_is_reported_on_the_frame_page(
    rig: WorkbenchRig, client: TestClient
) -> None:
    with_node_done(rig)
    save_logs(rig)
    (entry,) = review(rig.config.data_root, TODAY, TODAY)
    clip = next(f for f in entry.files if f.label == "clip")
    (clip.path / "clip.json").write_text("{", encoding="utf-8")
    frame_id = entry.record.frames[0].frame_id
    page = client.get(f"/frames/{RUN_ID}/{frame_id}")
    assert page.status_code == 200
    assert "片段索引读不了" in page.text


# --- criterion 6: polling, read only ----------------------------------------------------------


def test_todays_list_polls_every_2_s_and_an_old_one_does_not(client: TestClient) -> None:
    today = client.get("/decisions").text
    assert 'hx-trigger="every 2s"' in today
    assert 'hx-get="/decisions/rows?' in today
    old = client.get("/decisions?from=2020-01-01").text
    assert 'hx-trigger="every 2s"' not in old
    rows = client.get("/decisions/rows").text
    assert "<html" not in rows


def test_the_pages_write_no_file(rig: WorkbenchRig, client: TestClient) -> None:
    record, frame_id = acted(rig)
    save_logs(rig)
    before = snapshot_tree(rig.config.data_root)
    for path in (
        "/decisions",
        "/decisions/rows",
        f"/frames/{RUN_ID}/{frame_id}",
        f"/frames/{RUN_ID}/{frame_id}/image",
        f"/frames/{RUN_ID}/{frame_id}/thumb.jpg",
        f"/frames/{RUN_ID}/{frame_id + 7}",
    ):
        assert client.get(path).status_code in (200, 404)
    assert snapshot_tree(rig.config.data_root) == before
    assert record.decision_id


def snapshot_tree(root: Path) -> dict[str, tuple[int, int]]:
    return {
        str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in root.rglob("*")
        if p.is_file()
    }


def test_the_cache_reads_only_appended_lines(rig: WorkbenchRig, tmp_path: Path) -> None:
    record, _ = acted(rig)
    path = tmp_path / "decisions.jsonl"
    path.write_text(dump_record(record) + "\n", encoding="utf-8")
    cache = RecordCache()
    assert len(cache.read(path)) == 1
    with path.open("a", encoding="utf-8") as file:
        file.write(dump_record(rig.decisions.records[1]) + "\n")
        file.write(dump_record(record)[:20])  # a line still being written
    assert len(cache.read(path)) == 2
    with path.open("a", encoding="utf-8") as file:
        file.write(dump_record(record)[20:] + "\n")
    assert len(cache.read(path)) == 3
    path.write_text(dump_record(record) + "\n", encoding="utf-8")  # replaced: read again
    os.utime(path)
    assert len(cache.read(path)) == 1
    with path.open("a", encoding="utf-8") as file:
        file.write("not json\n")
    with pytest.raises(ValueError, match=r"decisions.jsonl:2"):
        cache.read(path)


def test_a_bad_log_line_is_shown_not_a_500(rig: WorkbenchRig, client: TestClient) -> None:
    acted(rig)
    save_logs(rig)
    with DecisionLog(rig.config.decisions_dir).path_for(TODAY).open("a") as file:
        file.write("garbage\n")
    page = client.get("/decisions")
    assert page.status_code == 200
    assert "读不了决策记录或审计日志" in page.text


# --- criterion 7: frame ids elsewhere link to the frame page -----------------------------------


def test_the_live_timeline_links_its_frames(rig: WorkbenchRig, client: TestClient) -> None:
    rig.see_game()
    html = client.get("/live/state").text
    frame = rig.eyes.latest()
    assert frame is not None
    assert f'href="/frames/{RUN_ID}/{frame.meta.frame_id}"' in html


def test_the_last_lease_taken_links_its_frame(rig: WorkbenchRig, client: TestClient) -> None:
    ready_to_act(rig)
    frame = rig.eyes.latest()
    assert frame is not None
    rig.monitor.human()
    html = client.get("/status").text
    assert f'<a href="/frames/{RUN_ID}/{frame.meta.frame_id}">看这一帧</a>' in html


# --- the wall clock estimate (decision 3 of 2026-12-24) ------------------------------------------


def test_rows_estimate_the_local_time_from_the_run_id(rig: WorkbenchRig) -> None:
    record, _ = acted(rig)
    save_logs(rig)
    rows = LedgerReader(rig.config.data_root).ledger(Filters(TODAY, TODAY)).rows
    row = next(r for r in rows if r.record == record)
    started = run_started(RUN_ID)
    assert started is not None
    assert started == datetime.datetime(2026, 12, 18, 12, 0, 0)
    assert row.wall == started + datetime.timedelta(microseconds=record.ts.session_ns // 1000)
    assert run_started("manual-archive") is None


def test_rows_are_newest_first(rig: WorkbenchRig) -> None:
    acted(rig)
    save_logs(rig)
    rows = LedgerReader(rig.config.data_root).ledger(Filters(TODAY, TODAY)).rows
    decisions = [r.record.decision for r in rows if r.record is not None]
    assert decisions == ["wait for the bar", "click the node"]


# --- code review at /pr ----------------------------------------------------------------------


def test_rows_keep_file_order_when_the_clock_restarts(rig: WorkbenchRig) -> None:
    """After a reboot the monotonic clock starts near zero again: order by the files instead."""
    record, _ = acted(rig)
    later = record.model_copy(
        update={
            "decision_id": "decision-after-reboot",
            "intent_id": None,
            "kind": DecisionKind.WAIT,
            "decision": "after the reboot",
            "ts": record.ts.model_copy(update={"monotonic_ns": 1, "session_ns": 1}),
        }
    )
    rig.decisions.records.append(later)
    save_logs(rig)
    rows = LedgerReader(rig.config.data_root).ledger(Filters(TODAY, TODAY)).rows
    decisions = [r.record.decision for r in rows if r.record is not None]
    assert decisions == ["after the reboot", "wait for the bar", "click the node"]


def test_an_audit_line_without_a_decision_sits_after_the_last_matched_one(
    rig: WorkbenchRig,
) -> None:
    one_sided(rig)
    rows = LedgerReader(rig.config.data_root).ledger(Filters(TODAY, TODAY)).rows
    # newest first: the lonely decision (written last), the wait, the lonely audit line (right
    # after the click's request in the audit file), then the click
    assert [r.pairing for r in rows] == ["decision_only", "no_input", "audit_only", "matched"]


def test_saved_files_are_checked_only_for_the_rows_shown(rig: WorkbenchRig) -> None:
    acted(rig)
    save_logs(rig)
    ledger = LedgerReader(rig.config.data_root).ledger(Filters(TODAY, TODAY, limit=1))
    assert ledger.total == 2
    (row,) = ledger.rows
    assert row.files  # the shown row still has its files
