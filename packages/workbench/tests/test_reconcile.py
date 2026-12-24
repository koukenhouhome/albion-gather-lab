"""The reconciliation command (Issue #44, criterion 7)."""

import datetime
from pathlib import Path

import pytest

from agl_contracts import (
    SCHEMA_VERSION,
    Actor,
    AuditKind,
    AuditOutcome,
    ClientPoint,
    DecisionKind,
    InputAudit,
    Issuer,
    MouseClick,
    dump_record,
)
from agl_io.input import AuditLog
from agl_workbench.decisions import DecisionLog
from agl_workbench.reconcile import main, reconcile
from agl_workbench.testing import WorkbenchRig, ready_to_act

TODAY = datetime.date.today()


def click(rig: WorkbenchRig, snapshot_id: str, x: int = 960) -> None:
    rig.workbench.act(MouseClick(at=ClientPoint(x=x, y=540)), snapshot_id, "click", "test", 0)


def write_logs(rig: WorkbenchRig, root: Path) -> None:
    """What the real workbench would have written: the rig's records in the two log files."""
    audit, decisions = AuditLog(root / "audit"), DecisionLog(root / "decisions")
    for record in rig.audit.records:
        audit.append(record)
    for decision in rig.decisions.records:
        decisions.append(decision)


@pytest.fixture
def worked(rig: WorkbenchRig) -> WorkbenchRig:
    """Two clicks (one executed, one refused), a wait, and the agent's own input and decision."""
    snapshot_id = ready_to_act(rig)
    click(rig, snapshot_id)
    click(rig, snapshot_id, x=5000)  # refused: outside the client area
    rig.workbench.record_decision(DecisionKind.WAIT, snapshot_id, "wait", "bar filling")
    claude_action = next(r for r in rig.audit.records if r.kind is AuditKind.ACTION)
    assert claude_action.intent is not None
    agent_intent = claude_action.intent.model_copy(
        update={"intent_id": "agent-1", "issuer": Issuer.AGENT}
    )
    rig.audit.append(
        claude_action.model_copy(
            update={"audit_id": "x1", "intent": agent_intent, "actor": Actor.AGENT}
        )
    )
    claude_decision = rig.decisions.records[0]
    rig.decisions.append(
        claude_decision.model_copy(
            update={"decision_id": "decision-a1", "intent_id": "agent-1", "decider": Issuer.AGENT}
        )
    )
    return rig


def test_matching_logs_reconcile_cleanly(worked: WorkbenchRig, tmp_path: Path) -> None:
    write_logs(worked, tmp_path)
    both = reconcile(tmp_path, TODAY, TODAY, decider=None)
    assert (both.matched, both.other_decisions, both.clean) == (3, 1, True)
    result = reconcile(tmp_path, TODAY, TODAY)  # Claude's alone, by default
    assert (result.matched, result.other_decisions, result.clean) == (2, 1, True)


def test_the_agents_input_needs_its_own_record(worked: WorkbenchRig, tmp_path: Path) -> None:
    # Issue #89, criterion 3: the agent's clicks are matched like Claude's.
    agent_record = worked.decisions.records.pop()
    assert agent_record.decider is Issuer.AGENT
    write_logs(worked, tmp_path)

    result = reconcile(tmp_path, TODAY, TODAY, decider=None)
    assert [r.intent.intent_id for r in result.audit_only if r.intent] == ["agent-1"]
    assert not result.clean
    assert reconcile(tmp_path, TODAY, TODAY, decider=Issuer.CLAUDE).clean
    agent_only = reconcile(tmp_path, TODAY, TODAY, decider=Issuer.AGENT)
    assert (agent_only.matched, len(agent_only.audit_only)) == (0, 1)


def test_an_input_decided_by_the_other_side_is_reported(
    worked: WorkbenchRig, tmp_path: Path
) -> None:
    agent_record = worked.decisions.records.pop()
    worked.decisions.append(agent_record.model_copy(update={"decider": Issuer.CLAUDE}))
    write_logs(worked, tmp_path)
    result = reconcile(tmp_path, TODAY, TODAY, decider=None)
    assert result.wrong_decider == ("agent-1",)
    assert not result.clean


def test_each_side_lists_what_the_other_lacks(worked: WorkbenchRig, tmp_path: Path) -> None:
    executed, refused = worked.decisions.records[:2]
    worked.decisions.records.remove(executed)  # its input went out without a record
    lost = next(
        r
        for r in worked.audit.records
        if r.intent is not None and r.intent.intent_id == refused.intent_id
    )
    worked.audit.records.remove(lost)  # a record whose request never reached the log
    write_logs(worked, tmp_path)

    result = reconcile(tmp_path, TODAY, TODAY)

    assert result.matched == 0
    assert [r.intent.intent_id for r in result.audit_only if r.intent] == [executed.intent_id]
    assert [r.intent_id for r in result.decisions_only] == [refused.intent_id]
    assert not result.clean


def test_a_duplicate_intent_id_is_reported(worked: WorkbenchRig, tmp_path: Path) -> None:
    worked.decisions.records.append(worked.decisions.records[0])
    write_logs(worked, tmp_path)
    result = reconcile(tmp_path, TODAY, TODAY)
    assert result.duplicates == (worked.decisions.records[0].intent_id,)
    assert not result.clean


def test_only_days_in_the_range_count(worked: WorkbenchRig, tmp_path: Path) -> None:
    write_logs(worked, tmp_path)
    yesterday = TODAY - datetime.timedelta(days=1)
    assert reconcile(tmp_path, yesterday, yesterday).matched == 0
    assert reconcile(tmp_path, yesterday, TODAY).matched == 2
    with pytest.raises(ValueError, match="before it starts"):
        reconcile(tmp_path, TODAY, yesterday)


def test_old_version_3_audit_lines_are_read(tmp_path: Path, rig: WorkbenchRig) -> None:
    snapshot_id = ready_to_act(rig)
    click(rig, snapshot_id)
    (action,) = [r for r in rig.audit.records if r.kind is AuditKind.ACTION]
    path = AuditLog(tmp_path / "audit").path_for(TODAY)
    path.parent.mkdir(parents=True)
    path.write_text(
        dump_record(action).replace(f'"schema_version":{SCHEMA_VERSION}', '"schema_version":3')
        + "\n"
    )
    for decision in rig.decisions.records:
        DecisionLog(tmp_path / "decisions").append(decision)
    assert reconcile(tmp_path, TODAY, TODAY).clean


def test_the_command_reports_and_exits_by_result(
    worked: WorkbenchRig, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_logs(worked, tmp_path)
    day = TODAY.isoformat()
    assert main(["--from", day, "--data-root", str(tmp_path)]) == 0
    assert "OK" in capsys.readouterr().out

    audit_log = AuditLog(tmp_path / "audit")
    extra = worked.audit.records[-1]
    assert isinstance(extra, InputAudit)
    audit_log.append(
        extra.model_copy(
            update={
                "audit_id": "x2",
                "actor": Actor.CLAUDE,
                "outcome": AuditOutcome.REJECTED,
                "intent": None
                if extra.intent is None
                else extra.intent.model_copy(
                    update={"intent_id": "claude-ghost", "issuer": Issuer.CLAUDE}
                ),
            }
        )
    )
    assert main(["--from", day, "--to", day, "--data-root", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "claude-ghost" in out
    assert "MISMATCH" in out


def test_unreadable_logs_and_a_missing_root_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AGL_DATA_ROOT", raising=False)
    assert main(["--from", TODAY.isoformat()]) == 2
    missing = str(tmp_path / "typo")
    assert main(["--from", TODAY.isoformat(), "--data-root", missing]) == 2
    assert "does not exist" in capsys.readouterr().err
    path = AuditLog(tmp_path / "audit").path_for(TODAY)
    path.parent.mkdir(parents=True)
    path.write_text("not json\n")
    assert main(["--from", TODAY.isoformat(), "--data-root", str(tmp_path)]) == 2
    assert ":1: invalid record" in capsys.readouterr().err
